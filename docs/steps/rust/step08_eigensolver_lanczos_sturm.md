# Step 8: Real Eigenvalue Extraction — Certified Multi-Shift Block Lanczos & Sturm Verification (Rust)

**NASTRAN DMAP Modules:** `READ` (Real Eigenvalue Analysis Driver), `REIGL` (Lanczos Eigensolver), `DCMP` (Symmetric Decomposition), `FBS` (Forward-Backward Substitution)  
**DOF Transformation:** `a`-set $\rightarrow$ `h`-set (Modal coordinates, $n_{\text{modes}}$)  
**Matrices Produced:** `LAMA` ($\lambda_i$, `extraction_order`, `is_rigid_body`, `is_negative_eig`, `residuals`), `PHIA` ($\Phi_a$), certified Sturm inertia counts (`sturm_low_count`, `sturm_high_count`, `sturm_status`); all sparse factors and symbolic trees are dropped before Step 9  
**Rust Implementation:**  
- Sparse Multi-Shift Block Lanczos (`n_a > dense_threshold`): [`sparse_step8_multi_shift_lanczos`](../../../rust/crates/nastran-linalg/src/multi_shift.rs) (`nastran-linalg/src/multi_shift.rs`)  
- Mass structure, DGKS & Stage 2 LOBPCG diagnostics: [`lanczos.rs`](../../../rust/crates/nastran-linalg/src/lanczos.rs) (`nastran-linalg/src/lanczos.rs`)  
- Sparse direct factorizers: [`FaerSpdCholesky`](../../../rust/crates/nastran-linalg/src/faer_spd.rs) (`faer_spd.rs`) & [`MultifrontalLdlt`](../../../rust/crates/nastran-linalg/src/multifrontal_ldlt.rs) (`multifrontal_ldlt.rs`)  
- Dense oracle path (`n_a <= dense_threshold`): [`dense_step8_solve`](../../../rust/crates/nastran-linalg/src/dense_solvers.rs) (`nastran-linalg/src/dense_solvers.rs`)  
**Python Reference Version:** [Step 8 (Python)](../python/step08_eigensolver_lanczos_sturm.md)

---

## 1. What Happens in This Step (and Why)

Step 8 solves the generalized symmetric eigenvalue problem on the `a`-set:

$$(K_{aa} - \lambda M_{aa}) \phi_a = 0, \qquad \lambda_i = \omega_i^2 = (2\pi f_i)^2$$

for all eigenpairs matching the user's `EIGRL` request (`V1`, `V2` in Hz, `ND` root count, `MAXSET` block width). In production runs, Step 8 accounts for **>96% of total solve time and peak heap memory**.

The orchestrator selects between two mathematically unified paths based on `config.dense_threshold` (default `500`):

- **Dense Path (`n_a <= dense_threshold` — `dense_step8_solve`)**: Performs exact equilibrated `null(K) ∩ null(M)` checks, exact Schur-complement / QR condensation of massless DOFs, equilibrated shift-invert Cholesky (`dense_generalized_eigh_shift_invert`) to prevent $\epsilon \lambda_{\max}$ pollution on slender structures, and dense Bunch–Kaufman `lblt` Sturm inertia (`dense_sturm_count_lblt`). Dense factorizations use one thread whatever their size, because some results of `faer`'s threaded versions depend on the number of threads.
- **Sparse Production Path (`n_a > dense_threshold` — `sparse_step8_multi_shift_lanczos`)**: Runs a **Certified Multi-Shift Thick-Restart Block Lanczos** solver built from scratch on pure-Rust sparse direct solvers:
  1. **`FaerSpdCholesky` (`SpdFactor`)**: Fast supernodal/simplicial Cholesky with `node-METIS` ordering, `u32` end-to-end indexing (transparently widening to `usize` only if factor nonzeros exceed `i32::MAX` $\approx 2.15\times 10^9$ = 17.18 GB), and pre-allocation `MemoryBudgetEstimate` checks. Solves run in parallel over separate branches of the elimination tree ([`tree_solve.rs`](../../../rust/crates/nastran-linalg/src/tree_solve.rs)), with the same result for any number of threads.
  2. **`MultifrontalLdlt` (`IndefiniteFactor`)**: Pure-Rust Duff–Reid delayed-pivot multifrontal $L B L^T$ (threshold $u = 0.01$, blocked BLAS-3 frontal updates via `faer` SIMD GEMM). Rather than perturbing small/indefinite pivots (which destroys Sylvester's Law of Inertia!), unstable columns are **delayed** into parent supernodes, producing **certified exact Sylvester inertia** `(n_pos, n_neg, n_zero)` at any interior or upper shift $\sigma$. Independent branches of the elimination tree are eliminated in parallel, with the same result for any number of threads. That keeps more fronts in memory at once, so the memory estimate of a stored factor grows with the number of threads.
  3. **Strict single-factor memory discipline**: Only **one** numeric sparse factor is ever live in memory at any instant; each factor is explicitly dropped via `engine.reclaim_spd_sym(fac)` before factoring the next shift (reclaiming `FaerSymbolic` when SPD).

---

## 2. How Each Sub-Phase Works in Rust (Sparse Path)

### 2.1 Per-Node Mass Structure Analysis & `m`-Set Storage Optimization

With lumped mass (`COUPMASS <= 0`), rotational DOFs carry zero mass, so $M_{aa}$ is positive semi-definite. Before factoring anything, `analyze_mass_structure` scans `M_aa` in $O(\text{nnz})$ grouped by structural node (`node_block_id`) to compute:
- An exact mass rank bound (`mass_info.rank_bound`), and
- Whether $\operatorname{null}(M_{aa})$ is **purely coordinate-aligned** (`coord_aligned_null`).

Why per-node equilibrated block rank matters: a `CONM2` with a nonzero CG offset and zero rotary inertia ($I = 0$) has **nonzero entries in all 6 rows**, yet its $6\times 6$ block only has rank 3 — so its nullspace is *not* coordinate-aligned! Checking each node's $k\times k$ block rank catches this in $O(\text{nnz})$:

```rust
// rust/crates/nastran-linalg/src/lanczos.rs
for dofs in blocks.values() {
    if dofs.len() == 1 {
        exact_rank += 1;
        continue;
    }
    let blk = extract_dense_principal_block(m_aa, dofs);
    if let Ok((evals, _, _)) = equilibrated_eigh(blk.as_ref()) {
        let emax = evals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let r = evals.iter().filter(|&&v| v > 1e-12 * emax).count();
        exact_rank += r;
        if r < dofs.len() {
            // Nonzero rows inside this block are linearly dependent (e.g. offset CONM2 with I=0)
            coord_aligned = false;
        }
    } // ...
}
```

When `coord_aligned_null == true` and `m_indices.len() < na`, the Lanczos basis (`Q`, `A Q`, locked `q_blocks`) is stored **only on the active `m`-set** (`n_store = m_indices.len()`), cutting Lanczos vector memory in half on lumped-mass shells while still solving the full `na`-DOF sparse factor $K_\sigma$ and recovering the exact massless `z`-set DOFs during purification (`return_full = true`).

### 2.2 Phase A — Lower Endpoint $\sigma_{\text{low}}$, Two-Stage `9137` Mechanism Diagnosis & Indefinite Ladder

If `V2 > 0`, the count $\nu(V_2)$ is probed first, with or without `ND`. Every shift then looks for at most the modes that exist below `V2`, instead of running on for `ND` modes that are not there.

- **Case 1 (`V1 > 0`)**: Factors `S (K_aa - sigma_v1 M_aa) S` directly with `MultifrontalLdlt` (`engine.probe_sturm_count`) to obtain the exact lower inertia count $\nu_{\text{low}} = \nu(\sigma_{\text{low}})$.
- **Case 2 (`V1 == None` or `V1 <= 0`)**: Computes a unit-invariant negative shift $\sigma_{\text{base}} < 0$ from per-DOF diagonal Rayleigh quotients $\min(K_{ii}/M_{ii})$ scaled by mesh size, floored by $10^{-15} \cdot \text{mean\_diag\_ratio}(K, M)$ (total stiffness over total mass on mass-bearing DOFs — avoiding blow-up from rounding-level $10^{-27}$ residual masses that would make $\max(K_{ii}/M_{ii})$ huge and hide the lowest modes!), and attempts fast **Stage 1 `FaerSpdCholesky`**:
  - If Cholesky succeeds, $K_\sigma$ is strictly SPD $\implies \nu(\sigma_{\text{low}}) = 0$ is **certified** and no massless mechanism exists!
  - If Cholesky fails, **Stage 2 (`stage2_lobpcg_diagnose`)** runs 6 steps of preconditioned block LOBPCG ($b=4$) using regularized `FaerRegLdlt` ($\delta = \sqrt{\epsilon}$) targeting both the most-negative and smallest-$|\mu|$ eigenvalues of $S K_\sigma S$. Each candidate vector $x = S y$ is tested with scale-invariant Rayleigh ratios $(\rho_K, \rho_M)$ using `|diag| -> row_max -> 1.0` denominators:
    - $\rho_K \le 10^{-11}$ and $\rho_M \le 10^{-12} \implies$ **true massless mechanism** in $\operatorname{null}(K) \cap \operatorname{null}(M)$ $\rightarrow$ `USER FATAL MESSAGE 9137` naming up to 8 dominant DOFs!
    - $x^T K x / x^T M x < 0 \implies$ **genuinely indefinite stiffness** ($E < 0$ / geometric pre-stress) $\rightarrow$ walks a $\times 10$ negative shift ladder to find an SPD shift below the negative spectrum (or falls back to `MultifrontalLdlt`).

```rust
// rust/crates/nastran-linalg/src/multi_shift.rs
match diag {
    Stage2Diagnosis::MasslessMechanism(dofs) => {
        return Err(NastranError::fatal_9137(format!(
            "Massless mechanism detected in null(K) ∩ null(M) (DOFs: {dofs}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ."
        )));
    }
    Stage2Diagnosis::IndefiniteStiffness { min_rayleigh_lam } => {
        let mut s_lad = (2.0 * min_rayleigh_lam).min(sigma_try * 10.0) - 1.0;
        for _ in 0..12 {
            if token.is_cancelled() { return Err(NastranError::Cancelled); }
            if let Ok((f, sv)) = try_spd(&mut engine, s_lad) { /* certified SPD shift! */ }
            s_lad *= 10.0;
        }
    }
    // ...
}
```

### 2.3 Phase B — Thick-Restart Block Lanczos & Global Cross-Shift Locking (`GlobalLockedPool`)

At each shift $\sigma$, `run_single_shift_lanczos` applies the equilibrated shift-invert operator $y = S (S K_\sigma S)^{-1} S M v$ with block width $b = \min(\text{MAXSET}, \text{rank\_bound})$ (default `MAXSET = 7`), deterministic `DetRng` (`splitmix64`) starting blocks, double-pass DGKS $M$-orthogonalization against all previous blocks at once (`orthogonalize` in [`par_mat.rs`](../../../rust/crates/nastran-linalg/src/par_mat.rs)), and deflation-triggered fresh random blocks when invariant subspaces collapse.

The active basis (`Basis`) holds only $Q$ and $A Q$, in one allocation each, and restarts rotate them in place. $M Q$ is not stored: `MassOp` multiplies by $M$ again when a product is needed. The projected matrix $H = Q^T M A Q$ grows with each new block. Once the basis is large enough for the missing modes, the search projects and tests for convergence every four steps.

Found modes are taken out of every solve result $A Q$ as well as out of the basis. $A$ scales round-off along a found mode by its $\theta = 1/(\lambda - \sigma)$, which for rigid-body modes is some $10^8$ times the $\theta$ of the wanted modes. Left in, that round-off keeps residuals above the $10^{-8}$ tolerance and brings found modes back. For the same reason the first shift projects after three steps already. If it finds modes whose $\theta$ is more than $10^6$ times all others, it locks them and starts over without them, because the solves so far are inaccurate for the other modes. No number of rigid-body modes is assumed (`rigid_body_modes_do_not_slow_down_the_other_modes`). A thick restart continues from the $b$ main directions of all scaled residuals, since the residuals of nearly converged vectors are mostly round-off.

A search stops at its step limit (at most 220), unless its pace so far would find the last missing modes within 40 more steps (`a_nearly_finished_search_passes_its_step_limit`).

If two full projections in a row lock nothing, the search discards its basis and continues once from a fresh random block before it gives up on the shift. This finds the remaining copies of eigenvalues repeated more than $b$ times, such as the rigid-body modes of several loose parts, without extra shifts (`many_zero_modes_do_not_need_extra_shifts`). Shifts that search a counted interval ask for exactly the modes missing from it, since a larger goal could never be met.

If the first shift stops short of the wanted number of modes, further shifts follow. Their position is a guess, from a mode that has not converged or from the mode density, and modes on both sides of a shift converge, the closest first. Stopping at the wanted number could therefore leave gaps below the shift. Its Sturm count tells how many modes are still missing there, and the search ends only when it has found them all. If far more modes than wanted are missing below the shift, `next_shift` first moves it down (`a_shift_that_is_too_high_leaves_no_gaps`).

Whenever Ritz pairs converge, `GlobalLockedPool::try_lock_candidates` merges them into the cross-shift `f64` locked subspace with **principal-angle deduplication ($\sin\theta \ge 10^{-6}\text{ rad}$)** so adjacent shifts can never inject duplicate "ghost" modes:

```rust
// rust/crates/nastran-linalg/src/multi_shift.rs
// Double-pass DGKS orthogonalization against global pool + already accepted in batch
let mut against = self.views(0);
against.extend(accepted_q.iter().map(|q| q.as_ref()));
orthogonalize(&mut v, &mut mv, &against, 2, &|v| mass.apply(v));

let sin_theta = m2_perp.max(0.0).sqrt();
// Principal-angle deduplication gate: reject ghost re-entries (< 1e-6 rad)
if sin_theta < PRINCIPAL_ANGLE_DEDUP_SIN || m2_perp <= 1e-13 * e2_perp * m_scale {
    continue;
}
// ...
// Purify newly accepted vectors into full `na` via one batched FBS (recovers exact z-set!)
let (_, x_full_opt) = fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, mq_new.as_ref(), true)?;
```

After all shifts complete, `pool.global_rayleigh_ritz(k_aa, m_aa)` solves the small dense projected problem $(X^T K X) c = \lambda (X^T M X) c$ over all purified locked vectors to produce globally $M$-orthonormal modes sorted ascending.

### 2.4 Phase C — Certified Upper Sturm Probe, Bisection & Multiplicity > `b` Restarts

To mathematically **prove** no eigenvalues were missed (especially high-multiplicity degenerate clusters where multiplicity exceeds block size $b$, such as two disconnected free bodies with 12 rigid-body modes when `MAXSET = 7`!):

1. Places $\sigma_{\text{high}}$ at the midpoint between $\lambda_{\text{last}}$ and the next guard eigenvalue (or at $\sigma_{V2}$ when `V2` governs).
2. Calls `engine.count_only(sigma_high, 1.0)`, which computes the inertia with `MultifrontalLdlt` but does not store the factor, as the count is almost always the expected one. If $\sigma_{\text{high}}$ happens to land on an exact eigenvalue (`inertia() == None`), drops the factor and tries up to 2 tiny nudges ($\pm 10^{-5} \max(|\sigma|, 1)$).
3. Compares `n_found` in $(\sigma_{\text{low}}, \sigma_{\text{high}}]$ against `n_expected = nu_high - nu_low`.
4. If `n_found < n_expected`, pushes `(sigma_low, sigma_high, nu_low, nu_high)` onto `suspect_queue` and runs **up to 4 Sturm bisections** to bracket the exact interval containing the missing modes — reusing the last certified midpoint factor for a zero-waste Lanczos restart! If at most 60 modes are missing and some lie on each side of a midpoint, the bisection stops there and one search looks for all of them.

```rust
// rust/crates/nastran-linalg/src/multi_shift.rs
let found_left  = rr_lams.iter().filter(|&&l| l > a && l <= s_mid).count();
let exp_left    = nu_mid.saturating_sub(nu_a);
let found_right = rr_lams.iter().filter(|&&l| l > s_mid && l <= b_hi).count();
let exp_right   = nu_b.saturating_sub(nu_mid);

restart_fac = Some((s_mid, fac_mid, sv_mid));
if exp_left > found_left && exp_right > found_right {
    suspect_queue.push_back((s_mid, b_hi, nu_mid, nu_b));
    b_hi = s_mid; nu_b = nu_mid;
} else if exp_left > found_left {
    b_hi = s_mid; nu_b = nu_mid;
} else if exp_right > found_right {
    a = s_mid; nu_a = nu_mid;
}
```

### 2.5 Phase D — Shift-Invert Residual Refinement, Component RB Split & Honest Certification

Before returning `ReadOutput`:
1. **Shift-invert refinement (`shift_invert_rayleigh_ritz`)**: Standard $K$-projection can leave an absolute error proportional to $\|K\|$ that swamps soft low-frequency modes when the locked pool spans many decades of stiffness. Whenever any selected elastic mode fails `fails_elastic_gate` (`global > 1e-13 && mode_rel > 1e-6`), the solver runs up to `MAX_REFINEMENTS = 4` rounds of shift-inverted Rayleigh–Ritz / block inverse iteration using `graded_generalized_eigh`, where low modes sit at the *top* of the $\theta = 1/(\lambda - \sigma)$ spectrum.
2. **Per-component rigid-body vs. mechanism separation (`ComponentRbBasis` + `split_rigid_body_modes`)**: Classifies zero-strain modes (`has_no_strain`: $|\phi^T K \phi| / \sum |K_{ii}| \phi_i^2 \le 10^{-11}$) against the rigid-body kinematic subspace $D_a$ **per connected component** *before* slicing to `ND`, ensuring `ND` never ambiguously splits a rigid-body cluster.
3. **Honest `SturmStatus` & hard residual acceptance gates**:
   - Returns `SturmStatus::Verified` **only** when both endpoints have exact unperturbed inertia, `n_found_interval == nu_high - nu_low`, and (when `ND` is requested without `V2`) all `ND` modes were actually found (`n_short == None`).
   - Rejects any mode with `global_res > 1e-6` or elastic `mode_rel > 1e-6` (`USER FATAL MESSAGE 2101 (READ)`) rather than silently publishing inaccurate modes.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 8 Handles It |
| :--- | :--- | :--- |
| **Massless mechanism in $\operatorname{null}(K) \cap \operatorname{null}(M)$** (e.g., free torsion with $I_{xx}=0$, or unattached `SPOINT`) | $K_\sigma = K - \sigma M$ is singular for *every* shift $\sigma$; naive solvers crash with opaque Cholesky errors or return garbage `NaN` modes. | Fast $O(n_a)$ zero-row screen + Stage 2 preconditioned LOBPCG (`stage2_lobpcg_diagnose`) detects $(\rho_K \le 10^{-11}, \rho_M \le 10^{-12})$ and raises `USER FATAL MESSAGE 9137` listing up to 8 offending DOFs. |
| **Offset `CONM2` with $I = 0$ (non-coordinate-aligned $\operatorname{null}(M)$)** | Assuming `m_row_max > 0` means full rank on that node causes `m`-set optimization to drop coupled null vectors and corrupt modes. | `analyze_mass_structure` checks exact equilibrated per-node block rank; when `r < dofs.len()`, sets `coord_aligned_null = false` and runs full-`na` Lanczos safely. |
| **Multiplicity $> b$ degenerate clusters** (e.g., 2 disconnected free-free bodies = 12 RB modes with `MAXSET = 7`) | A single block-Lanczos pass of width $b=7$ cannot resolve >7 identical eigenvalues simultaneously. | Certified upper Sturm check detects `n_found < n_expected`, bisects to the cluster, and triggers interior restarts with fresh random blocks until all 12 modes are locked and verified (`certified_multi_shift_recovers_multiplicity_12_cluster_with_small_block_width`). |
| **Shift $\sigma$ landing dead-on an exact eigenvalue** | Factorization hits a zero pivot, invalidating Sylvester's Law of Inertia. | `MultifrontalLdlt` returns `inertia() == None` (never silently perturbing a pivot and claiming `VERIFIED`!). `probe_sturm_count` drops the factor and tries up to 2 tiny nudges before downgrading to `SturmStatus::Uncertified`. |
| **Short extraction (`found < ND` despite interval Sturm consistency)** | Reporting `VERIFIED` when only 267 of 300 requested modes were extracted misleads the user into thinking all 300 were found. | `n_short` check explicitly forces `SturmStatus::Uncertified` with `"short: found X of ND=Y modes"` even when the narrower interval itself is Sturm-consistent. |
| **Extreme stiffness dynamic range (slender beams / shells + rigid springs)** | Standard $K$-projection Rayleigh–Ritz pollutes low bending modes by $O(\epsilon \|K\|)$. | Dense path uses `dense_generalized_eigh_shift_invert`; sparse path detects `fails_elastic_gate` and runs up to 4 rounds of `shift_invert_rayleigh_ritz` with `graded_generalized_eigh`. |
| **Huge factor $> 2.15 \times 10^9$ nonzeros (17.18 GB) or memory-budget exceeded** | `u32` index overflow or sudden OS OOM kill. | `FaerSymbolic::analyze` catches `FaerError::IndexOverflow` and transparently widens to `SymbolicCholesky<usize>`. Both factorizers check `memory_budget_bytes` *before* allocating numeric values and return `NastranError::MemoryBudgetExceeded`. |
| **Rounding-level residual diagonal masses ($\sim 10^{-27}$)** | Flooring $|\sigma_{\text{base}}|$ by $10^{-15} \max(K_{ii}/M_{ii})$ blows up $|\sigma_{\text{base}}|$ by $10^{27}\times$, pushing the shift far below the physical spectrum and hiding the lowest modes. | Floors $|\sigma_{\text{base}}|$ using `mean_diag_ratio` ($\sum K_{ii} / \sum M_{ii}$ over mass-bearing DOFs), where tiny $10^{-27}$ rounding masses have negligible weight. |
| **Zero-mass model (`tr(M) == 0`) or empty `V1..V2` band** | Division by zero or false fatal error when a band genuinely contains 0 modes. | Zero-mass model fails cleanly with `FATAL 2101 (READ)`. An empty `V1..V2` band returns 0 modes with `SturmStatus::Verified` ($\nu(V_2) - \nu(V_1) = 0$), while failing if 0 modes were found without Sturm certification. |

---

**Navigation:** [← Step 7: SUPORT / RBMG](./step07_suport_rbmg.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 9 — Normalization & Modal Properties →](./step09_normalization_modal_props.md) | [Python Reference](../python/step08_eigensolver_lanczos_sturm.md)
