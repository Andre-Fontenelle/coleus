# Step 4: Multi-Point Constraint (MPC) Elimination (Rust)

**NASTRAN DMAP Modules:** `MCE1` (MPC Equation Solver), `MCE2` (MPC Matrix Reduction)  
**DOF Transformation:** `g`-set $\rightarrow$ `n`-set (`g = m ∪ n`)  
**Matrices Produced:** Sparse `G_m` (`Csc`, $n_m \times n_n$), `K_nn` (`SymCsc<u32>`), `M_nn` (`SymCsc<u32>`); `K_gg` and `M_gg` are consumed and dropped immediately  
**Rust Implementation:** [`sparse_mce_eliminate`](../../../rust/crates/nastran-linalg/src/mce.rs) (`nastran-linalg/src/mce.rs`)  
**Python Reference Version:** [Step 4 (Python)](../python/step04_mpc_elimination.md)

---

## 1. What Happens in This Step (and Why)

Explicit `MPC` cards plus the `RBE2`/`RBE3` equations expanded in Step 1 define the homogeneous linear constraint system:

$$R_{mg} u_g = 0 \iff R_{mm} u_m + R_{mn} u_n = 0$$

Solving for the dependent `m`-set DOFs yields $u_m = G_m u_n$ with $G_m = -R_{mm}^{-1} R_{mn}$, and substituting $u_g = \begin{bmatrix} I_n \\ G_m \end{bmatrix} u_n$ into potential and kinetic energy produces the exact symmetric congruence:

$$K_{nn} = \bar{K}_{nn} + K_{nm} G_m + G_m^T K_{mn} + G_m^T K_{mm} G_m$$
$$M_{nn} = \bar{M}_{nn} + M_{nm} G_m + G_m^T M_{mn} + G_m^T M_{mm} G_m$$

A naive dense implementation (like `sol103_beam.py`) allocates an $n_m \times n_m$ dense matrix for $R_{mm}$ and dense $n_n \times n_n$ matrices for $K_{nn}, M_{nn}$ — which explodes immediately on models with thousands of `RBE2` spider DOFs or 1M-DOF meshes. The Rust implementation avoids dense global allocation entirely using three key techniques:

1. **Zero-copy fast path when $n_m = 0$**: Moves `k_gg` and `m_gg` directly into `k_nn` and `m_nn` with zero copies.
2. **BFS Connected-Component Clustering (`MCE1`)**: Real-world models have hundreds or thousands of independent `RBE2`/`RBE3`/MPC groups. `sparse_mce_eliminate` runs a bipartite BFS over rows and columns of $R_{mm}$ to decompose $R_{mm}$ into independent coupled clusters and solves every cluster in parallel via `rayon` using `faer`'s partial-pivoting LU + SVD conditioning check.
3. **Partitioned Sparse Congruence (`MCE2`) + Drop-As-You-Go**: `congruence_reduce_sym` touches **only** the `m`-adjacent columns of `G_m` (nonzero columns `active_cols`), uses ordered `BTreeMap` accumulators so summation order is deterministic across runs (never dependent on `HashMap` hash seeds!), and takes ownership of `k_gg` and `m_gg`, dropping `k_gg` *before* even starting the reduction of `m_gg` to cut peak memory.

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Scale-Invariant Row Normalization & Bipartite BFS Clustering (`MCE1`)

Every MPC row is first divided by its largest $|c_k|$ (`row_max`) so wildly different user equation scalings (`1e6` vs. `1e-6`, or tiny `1e-13` coefficients) never distort LU pivot ratios or SVD singular values. Then bipartite BFS partitions $R_{mm}$ into disjoint square clusters:

```rust
// rust/crates/nastran-linalg/src/mce.rs
for start_r in 0..nm {
    if row_vis[start_r] { continue; }
    let mut c_rows = Vec::new();
    let mut c_cols = Vec::new();
    row_vis[start_r] = true;
    q_row.push_back(start_r);

    while !q_row.is_empty() || !q_col.is_empty() {
        while let Some(r) = q_row.pop_front() {
            c_rows.push(r);
            for &(c, _) in &r_mm_rows[r] {
                if !col_vis[c] { col_vis[c] = true; q_col.push_back(c); }
            }
        }
        while let Some(c) = q_col.pop_front() {
            c_cols.push(c);
            for &r in &col_to_rows[c] {
                if !row_vis[r] { row_vis[r] = true; q_row.push_back(r); }
            }
        }
    }
    c_rows.sort_unstable();
    c_cols.sort_unstable();
    if c_rows.len() != c_cols.len() {
        return Err(NastranError::fatal_2101(
            "MCE1",
            "MPC dependent coefficient matrix R_mm is structurally singular (non-square cluster) — check for redundant or conflicting MPC equations.",
        ));
    }
    clusters.push((c_rows, c_cols));
}
```

Each cluster of size $k \times k$ is then solved in parallel with `rayon`:
- Checks LU diagonal pivot ratio `u_min <= 1e-12 * u_max`.
- For small/medium clusters ($k \le 256$), also verifies the full singular value ratio `smin <= 1e-12 * smax` via `thin_svd()` — catching pathological ill-conditioned triangular systems that LU diagonal pivots alone can miss!
- Solves `lu.solve(&rhs)` against only the unique `n`-set columns referenced by that cluster, assembling sparse triplets into `g_m: Csc`.

```rust
// rust/crates/nastran-linalg/src/mce.rs
let lu = r_mm_blk.partial_piv_lu();
// ... compute u_min, u_max from lu.U() diagonal
let singular_lu = u_max <= 0.0 || u_min <= 1e-12 * u_max;
let singular_svd = if !singular_lu && k <= 256 {
    let svd = r_mm_blk.thin_svd().map_err(|_| {
        NastranError::fatal_2101("MCE1", "SVD failed while conditioning R_mm cluster.")
    })?;
    let s = svd.S().column_vector();
    let smax = s[0].abs();
    let smin = s[k - 1].abs();
    smax <= 0.0 || smin <= 1e-12 * smax
} else {
    false
};
if singular_lu || singular_svd {
    return Err(NastranError::fatal_2101(
        "MCE1",
        "MPC dependent coefficient matrix R_mm is singular or linearly dependent — check for redundant or conflicting MPC equations.",
    ));
}
```

### 2.2 Sparse Partitioned Congruence & Immediate Drop (`MCE2`)

`congruence_reduce_sym` partitions `a_gg` into lower-triangular $\bar{A}_{nn}$, rectangular $A_{mn}$, and lower-triangular $A_{mm}$ via `partition_sym_csc`. Only columns `j` where `G_m[:, j]` is non-empty (`active_cols`) contribute to the three update terms:
1. **Cross term $C + C^T$ where $C = A_{nm} G_m$**: Folded directly into lower-triangular triplets (doubling the diagonal when `i == j`, transposing into `(j, i)` when `i < j`).
2. **Quadratic term $G_m^T A_{mm} G_m$**: Precomputes sparse columns $W_{:,k} = A_{mm} G_{m,:,\text{active}[k]}$ in `BTreeMap<u32, f64>`, then uses an inverted row map `m_row_to_active` to compute only nonzero dot products for `ci_idx >= cj_idx` — avoiding $O(|\text{active}|^2)$ work on disjoint MPC groups!

```rust
// rust/crates/nastran-linalg/src/mce.rs
let k_nn = congruence_reduce_sym(&k_gg, &n_indices, &m_indices, &g_m);
drop(k_gg); // Release K_gg before allocating M_nn!
let m_nn = congruence_reduce_sym(&m_gg, &n_indices, &m_indices, &g_m);
drop(m_gg); // Release M_gg immediately!
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 4 Handles It |
| :--- | :--- | :--- |
| **No MPCs and no `RBE2`/`RBE3` (`nm == 0`)** | Unnecessary copying of multi-hundred-MB `K_gg`/`M_gg`. | Fast-path returns `k_gg` and `m_gg` moved unchanged with an empty `0 x nn` `Csc`. |
| **Chained or cyclic MPCs (e.g., `u1 + u2 = 0` and `u2 + u1 = 0`)** | Passes Step 1's distinct-dependent-DOF check, yet makes $R_{mm}$ singular; unguarded solve injects `Inf`/`NaN` into `K_nn`. | BFS groups coupled equations into one cluster; non-square clusters fail structurally, and singular/near-singular clusters fail LU pivot + SVD checks (`1e-12`) with `USER FATAL MESSAGE 2101 (MCE1)`. |
| **Wildly disparate MPC row scales (`1e6` vs. `1e-6`, or `1e-13`)** | Unscaled `cond(R_mm)` falsely flags valid constraints as singular. | Every MPC row is normalized by `row_max` before partitioning $R_{mm}$ and $R_{mn}$; row scaling cancels algebraically in $G_m = -R_{mm}^{-1} R_{mn}$. |
| **Single-term MPC (`c * u_m = 0`)** | `nrhs == 0` (no `n`-set columns touched by the cluster). | After validating nonsingularity of `R_mm`, returns empty triplets (`G_m` row is identically zero), locking $u_m = 0$ cleanly. |
| **Hash-order nondeterminism in sparse triple products** | Using `HashMap` to accumulate $W = A_{mm} G_m$ and $G_m^T W$ changes floating-point addition order between processes due to randomized SipHash seeds. | Uses `BTreeMap` explicitly for `w_cols` and `acc` so `K_nn` and `M_nn` are deterministic run-to-run. |
| **Large dense MPC cliques ($\ge 500$ independent DOFs)** | Severe fill-in during Step 8 sparse factorization. | Emits `USER WARNING (MCE2)` noting the exact MPC index and independent DOF count. |
| **Multi-subcase `EMA`/`MCE` reuse** | Re-running `EMG`/`EMA`/`MCE` for every subcase wastes time when only `SPC` or `METHOD` changes. | `run_sol103_deck_inner` groups subcases by `(mpc_sid, coupmass > 0, wtmass, k6rot)`, runs Steps 1–4 once per group, and moves (instead of cloning) `k_nn`/`m_nn` into the last subcase in the group. |

---

**Navigation:** [← Step 3: Assembly & GPWG](./step03_assembly_and_gpwg.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 5 — GPSP & SPC Elimination →](./step05_gpsp_and_spc.md) | [Python Reference](../python/step04_mpc_elimination.md)
