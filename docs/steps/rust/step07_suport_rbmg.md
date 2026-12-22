# Step 7: Rigid-Body / Support Processing (`SUPORT` & `RBMG1`–`RBMG4`) (Rust)

**NASTRAN DMAP Modules:** `RBMG1`, `RBMG2`, `RBMG3`, `RBMG4` (Rigid-Body Matrix Generators)  
**DOF Sets Used:** `a = r ∪ l` (`r` = `SUPORT` rigid-body reference DOFs, `l` = leftover elastic DOFs)  
**Matrices Produced:** Rigid-body transformation `DM` ($n_l \times n_r$), strain-energy grounding error `X` ($n_r \times n_r$), rigid-body mass `MR` ($n_r \times n_r$); numeric factor is dropped before Step 8 while returning `FaerSymbolic` for zero-cost reuse  
**Rust Implementation:** [`step7_rigid_body_support`](../../../rust/crates/nastran-sol103/src/rbmg.rs) (`nastran-sol103/src/rbmg.rs`)  
**Python Reference Version:** [Step 7 (Python)](../python/step07_suport_rbmg.md)

---

## 1. What Happens in This Step (and Why)

On unconstrained (free-free) aerospace, marine, or automotive structures, engineers optionally specify **statically determinate reference DOFs** (`SUPORT` / `SUPORT1`, the `r`-set) to verify that the finite-element model exhibits **stress-free rigid-body motion** — i.e., no accidental grounding springs, bad `MPC`s, or malformed elements are resisting free translation/rotation.

Partitioning the `a`-set into `r` (`SUPORT`) and `l` (leftover elastic DOFs):

1. **`RBMG1` — Partition**: Splits $K_{aa}, M_{aa}$ into $(K_{ll}, K_{rl}, K_{rr})$ and $(M_{ll}, M_{rl}, M_{rr})$.
2. **`RBMG2` — Rigid-body transformation `DM`**: Solves $K_{ll} D_M = -K_{lr}$ for the static displacement of the `l`-set under unit displacements of each `r`-set DOF. If `r` fails to restrain all rigid-body motions, $K_{ll}$ is singular!
3. **`RBMG3` — Grounding error check `X`**: Computes the reaction stiffness matrix at the `r`-set:
   $$X = K_{rr} + K_{rl} D_M$$
   and evaluates the mesh-scale-normalized `grounding_ratio` $\varepsilon$ (`EPSILON_LIMIT = 1e-15`). A truly free-free structure with statically determinate `SUPORT` satisfies $\varepsilon < 10^{-15}$ (stress-free rigid-body motion) without mistaking fine-mesh round-off for artificial grounding.
4. **`RBMG4` — Rigid-body mass matrix `MR`**: Computes $M_R = M_{rr} + M_{rl} D_M + D_M^T M_{lr} + D_M^T M_{ll} D_M$ (which reproduces the structure's rigid-body inertia at the `SUPORT` DOFs).

> **Important:** Like commercial NASTRAN SOL 103, `SUPORT` does **not** remove `r`-set DOFs from Step 8's eigensolve — Step 8 still solves the full `a`-set $(K_{aa}, M_{aa})$ using shift-and-invert so all rigid-body modes appear at $\lambda \approx 0$.

### Why the Rust Sparse Path Is Special

On a 500k–1M DOF model, running a separate METIS/AMD symbolic ordering just for $K_{ll}$ in Step 7 would double symbolic analysis time and peak memory. Instead, before Step 7 begins, `solve_steps5_to_12` builds **one shared** `UnionSymPattern` ($K_{aa} \cup M_{aa}$) and **one shared** `FaerSymbolic` ordering for both Step 7 and Step 8! Step 7 embeds equilibrated $K_{ll}$ inside that exact sparsity pattern via:

$$\tilde{K}_{\text{eq}} = \operatorname{blkdiag}(S_l K_{ll} S_l,\; I_{rr})$$

After solving for `DM` and verifying conditioning via **sparse Hager–Higham 1-norm condition estimation**, Step 7 drops the numeric factor (`L`) and returns the exact `FaerSymbolic` object back to Step 8 (`fac.into_symbolic()`) — so Step 8 pays **zero** second `analyze()` cost and peak memory never holds both factors at once!

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Dense vs. Sparse Path & Shared Symbolic Reuse

```rust
// rust/crates/nastran-sol103/src/rbmg.rs
let dm: Mat<f64> = if na <= dense_threshold || union_opt.is_none() || symbolic_opt.is_none() {
    let k_ll = sym_csc_to_dense(&k_ll_sp);
    let k_rl = k_rl_sp.to_dense();
    let (kll_eigs, _, _) = equilibrated_eigh(k_ll.as_ref())?;
    let kll_scale = kll_eigs.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-300);
    let kll_min = kll_eigs.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
    if kll_min <= SINGULAR_EIG_RATIO * kll_scale {
        return Err(NastranError::fatal_module(
            "RBMG2",
            "Supported elastic stiffness K_ll is singular — SUPORT (r-set) is under-determined and does not restrain all rigid-body motions.",
        ));
    }
    dense_sym_solve(k_ll.as_ref(), (-k_rl.transpose()).as_ref())
} else {
    // Sparse path: factor K_tilde = blkdiag(K_ll_eq, I_rr) inside Step 8's union pattern!
    let union = union_opt.unwrap();
    let k_tilde_eq = union.build_rbmg_tilde(&smp.k_aa, &is_r_dof, Some(&s_vec));
    let sym_taken = symbolic_opt.take().unwrap();
    // ...
    match FaerSpdCholesky::factorize(sym_taken, &k_tilde_eq, par, memory_budget_bytes) {
        Ok(fac) => {
            let rcond = hager_higham_rcond(&k_tilde_eq, |m| fac.solve_in_place(m), &is_r_dof);
            if rcond <= SINGULAR_RCOND {
                return Err(NastranError::fatal_module(
                    "RBMG2",
                    format!("Supported elastic stiffness K_ll is singular (Hager-Higham rcond={rcond:.2e} <= {SINGULAR_RCOND:.0e}) ..."),
                ));
            }
            fac.solve_in_place(rhs_full.as_mut())?;
            // Drop numeric Step 7 factor values and hand exact FaerSymbolic back to Step 8!
            *symbolic_opt = Some(fac.into_symbolic());
        }
        Err(NastranError::MemoryBudgetExceeded { .. }) => { /* propagate budget error */ }
        Err(_) => {
            // Indefinite or singular K_ll: factor with certified delayed-pivot MultifrontalLdlt!
            let mf_sym = MultifrontalSymbolic::analyze(&k_tilde_eq, stats.ordering)?;
            let mf_fac = MultifrontalLdlt::factorize(&mf_sym, &k_tilde_eq, par, memory_budget_bytes)?;
            if mf_fac.inertia().is_none() { /* FATAL RBMG2 */ }
            let rcond = hager_higham_rcond(&k_tilde_eq, |m| mf_fac.solve_in_place(m), &is_r_dof);
            if rcond <= SINGULAR_RCOND { /* FATAL RBMG2 */ }
            mf_fac.solve_in_place(rhs_full.as_mut())?;
            drop(mf_fac);
            drop(mf_sym);
            *symbolic_opt = Some(FaerSymbolic::analyze(&k_tilde_eq, stats.ordering)?);
        }
    }
    // Unscale rhs_full back into dm_out (nl x nr)
};
```

### 2.2 Sparse Hager–Higham 1-Norm Condition Estimation

On a 500k-DOF sparse matrix, computing `equilibrated_eigh(K_ll)` is impossible ($O(n^3)$). Instead, `hager_higham_rcond` estimates $\operatorname{rcond}(A) = (\|A\|_1 \|A^{-1}\|_1)^{-1}$ in at most 5 sparse triangular solves (`solve_in_place`) restricted strictly to the `l`-set DOFs (`!is_r_dof[i]`). Because mesh refinement alone lowers `rcond` as $n^{-4}$ on slender beams (e.g., $4\times 10^{-12}$ at 400 elements, $2\times 10^{-16}$ at 3,000 elements) while truly singular models stay below $3\times 10^{-17}$, the sparse singularity cutoff sits at `SINGULAR_RCOND = 1e-16` (`SINGULAR_EIG_RATIO = 1e-15` on the dense path).

### 2.3 Per-Component Redundancy Bound, `RBMG3` & `RBMG4`

A single rigid body in 3D has at most 6 independent rigid-body modes, so `nr > 6` is always redundant on a connected structure. However, an assembly with $c$ disconnected free bodies legitimately has up to $6c$ `SUPORT` DOFs! Step 7 therefore counts the graph connected components of `k_aa` (`count_connected_components(&smp.k_aa).max(1)`) and enforces `nr <= 6 * n_components`:

```rust
// rust/crates/nastran-sol103/src/rbmg.rs
let n_components = count_connected_components(&smp.k_aa).max(1);
let max_nonredundant_r = 6 * n_components;
// ...
let (passed, status_msg) = if nr > max_nonredundant_r {
    (false, format!("FAIL (redundant SUPORT: {nr} > {max_nonredundant_r} DOFs; ε = {max_epsilon:.3e})"))
} else if max_epsilon < EPSILON_LIMIT {
    (true, format!("PASS (ε = {max_epsilon:.3e} < {EPSILON_LIMIT:.0e} — stress-free rigid-body modes)"))
} else {
    (false, format!("FAIL (ε = {max_epsilon:.3e} >= {EPSILON_LIMIT:.0e} — over-constrained or grounded!)"))
};
```

Notice `RBMG3` (`k_rl_sp.spmv_dense`) and `RBMG4` (`m_rl_sp.spmv_dense`, `m_ll_sp.spmv_dense`) operate directly on the sparse blocks without ever forming dense $n_l \times n_l$ matrices.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 7 Handles It |
| :--- | :--- | :--- |
| **No `SUPORT` cards (`r_in_a.is_empty()`)** | Unnecessary work or spurious failure. | Fast-path returns `active: false, passed: true` with `"Inactive (no SUPORT DOFs; a-set = l-set)"`. |
| **All `a`-set DOFs placed in `SUPORT` (`l_in_a.is_empty()`)** | $K_{ll}$ is $0 \times 0$, causing empty-matrix panics in Cholesky / Hager–Higham. | Returns cleanly with `active: false, passed: false` and an explicit warning (`"l-set is empty ... RBMG skipped"`). |
| **Under-determined `SUPORT` (e.g., only 5 DOFs on a 3D free body, or collinear 6 DOFs)** | $K_{ll}$ still contains an unrestrained rigid-body mode and is singular; conversely, a too-loose `rcond` threshold (`1e-11`) falsely rejects valid fine-mesh beams ($4\times 10^{-12}$ at 400 elements). | Dense path checks `equilibrated_eigh` (`<= SINGULAR_EIG_RATIO = 1e-15`); sparse path checks Cholesky failure → `MultifrontalLdlt` inertia → Hager–Higham `rcond <= SINGULAR_RCOND = 1e-16`, aborting with `USER FATAL MESSAGE (RBMG2)` while accepting valid fine meshes cleanly. |
| **Indefinite $K_{ll}$ (e.g. negative-stiffness spring or pre-stress test)** | `FaerSpdCholesky` rejects negative pivots even when $K_{ll}$ is nonsingular! | Falls back to delayed-pivot `MultifrontalLdlt`, verifies full-rank inertia (`inertia().is_some()`) and Hager–Higham `rcond > 1e-11`, solves accurately, and re-creates `FaerSymbolic` for Step 8. |
| **Over-constrained / redundant `SUPORT` (e.g. 7 DOFs on a single body, or `SUPORT` + grounding `SPC`)** | Straining the redundant support produces nonzero reaction $X$ (or `nr > 6 * n_components`). | Marks `rbmg.passed = false` with an explicit `FAIL` verdict (non-fatal, matching NASTRAN so the engineer still receives modes and diagnostics). |
| **Disconnected multi-body free-free assembly ($c$ bodies, $6c$ `SUPORT` DOFs)** | Hardcoded `nr > 6` falsely fails valid multi-body `SUPORT` decks. | Computes `max_nonredundant_r = 6 * count_connected_components(&smp.k_aa).max(1)`. |
| **Memory budget exceeded during `RBMG2` factorization** | Silent OOM crash before Step 8 even starts. | `FaerSpdCholesky` / `MultifrontalLdlt` check `memory_budget_bytes` before allocating and return structured `NastranError::MemoryBudgetExceeded { module: "RBMG2", .. }`. |

---

**Navigation:** [← Step 6: Guyan Reduction](./step06_guyan_reduction.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 8 — Real Eigenvalue Extraction →](./step08_eigensolver_lanczos_sturm.md) | [Python Reference](../python/step07_suport_rbmg.md)
