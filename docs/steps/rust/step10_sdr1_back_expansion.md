# Step 10: Primary Data Recovery — Eigenvector Back-Expansion (`SDR1`) (Rust)

**NASTRAN DMAP Module:** `SDR1` (Structural Data Recovery — Phase 1)  
**DOF Transformation:** `a`-set $\rightarrow$ `f`-set $\rightarrow$ `n`-set $\rightarrow$ `g`-set (exact reverse of Steps 6, 5, and 4)  
**Outputs Produced:** `phi_f` ($n_f \times n_{\text{modes}}$, passed to Step 11 for `OQG1`), and contiguous column-major `phi_g_col_major` ($n_g \times n_{\text{modes}}$) ready for zero-copy export  
**Rust Implementation:** [`solve_steps5_to_12` (Step 10)](../../../rust/crates/nastran-sol103/src/lib.rs#L796-L848) (`nastran-sol103/src/lib.rs`)  
**Python Reference Version:** [Step 10 (Python)](../python/step10_sdr1_back_expansion.md)

---

## 1. What Happens in This Step (and Why)

Step 8 and Step 9 produced normalized mode shapes $\Phi_a$ only on the reduced `a`-set. To recover full nodal displacements at every `GRID` and `SPOINT` (including omitted Guyan DOFs, SPC-constrained DOFs, and MPC / `RBE2` / `RBE3` dependent DOFs), `SDR1` unwinds the entire reduction chain in strict reverse order:

1. **`a` $\rightarrow$ `f` (Reverse Step 6 — Guyan `OMIT` recovery)**:
   $$\Phi_o = G_o \Phi_a, \qquad \Phi_f = \operatorname{merge}(\Phi_a, \Phi_o)$$
   Drops `phi_a_norm` immediately once scattered into `phi_f`.
2. **`f` $\rightarrow$ `n` (Reverse Step 5 — Homogeneous `SPC` / `AUTOSPC` recovery)**:
   $$\Phi_s = 0, \qquad \Phi_n = \operatorname{merge}(\Phi_f, 0)$$
   (Note: `phi_f` is kept alive briefly for Step 11.1's `OQG1` SPC reaction calculation $Q_s = K_{sf}\Phi_f - M_{sf}\Phi_f\Lambda$, then immediately dropped inside Step 11.1.)
3. **`n` $\rightarrow$ `g` (Reverse Step 4 — Sparse `MPC` / `RBE2` / `RBE3` recovery)**:
   $$\Phi_m = G_m \Phi_n, \qquad \Phi_g = \operatorname{merge}(\Phi_n, \Phi_m)$$
   Uses sparse-dense `g_m.spmv_dense` (never converting `G_m` to dense!) and immediately drops `phi_n`.

### Zero-Copy Column-Major Assembly (Phase 5 Memory Optimization)

Downstream NPY (`fortran_order = True`), flat binary (`NRS103FB`), `.op2`, and `.f06` writers all read mode shapes mode-by-mode (column-major). Rather than allocating a `faer::Mat<f64>` and then copying it into a second `Vec<f64>` at export time (which would waste 800 MB at 1M DOFs × 100 modes!), Step 10 assembles `phi_g_col_major: Vec<f64>` **directly** and exposes a zero-copy `faer::MatRef::from_column_major_slice` view to Step 11!

---

## 2. How Step 10 Works in Rust

```rust
// rust/crates/nastran-sol103/src/lib.rs
// 1. a -> f: Phi_o = G_o * Phi_a
let nf = sce.f_in_n.len();
let mut phi_f = Mat::<f64>::zeros(nf, n_modes);
for (a_loc, &f_loc) in smp.a_in_f.iter().enumerate() {
    for m in 0..n_modes {
        phi_f[(f_loc, m)] = phi_a_norm[(a_loc, m)];
    }
}
if !smp.o_in_f.is_empty() && n_modes > 0 {
    let phi_o = &smp.g_o * &phi_a_norm;
    for (o_loc, &f_loc) in smp.o_in_f.iter().enumerate() {
        for m in 0..n_modes {
            phi_f[(f_loc, m)] = phi_o[(o_loc, m)];
        }
    }
}
drop(phi_a_norm);

// 2. f -> n: Phi_s = 0
let nn = uset.n_set.len();
let mut phi_n = Mat::<f64>::zeros(nn, n_modes);
for (f_loc, &n_loc) in sce.f_in_n.iter().enumerate() {
    for m in 0..n_modes {
        phi_n[(n_loc, m)] = phi_f[(f_loc, m)];
    }
}

// 3. n -> g: Phi_m = G_m * Phi_n
// Assemble directly into the contiguous column-major export buffer!
let ng = uset.ng;
let mut phi_g_col_major = vec![0.0f64; ng * n_modes];
for (n_loc, &g) in uset.n_set.iter().enumerate() {
    for m in 0..n_modes {
        phi_g_col_major[m * ng + g.as_usize()] = phi_n[(n_loc, m)];
    }
}
if !uset.m_set.is_empty() && n_modes > 0 {
    let mut phi_m = Mat::<f64>::zeros(uset.m_set.len(), n_modes);
    g_m.spmv_dense(phi_n.as_ref(), phi_m.as_mut());
    for (m_loc, &g) in uset.m_set.iter().enumerate() {
        for m in 0..n_modes {
            phi_g_col_major[m * ng + g.as_usize()] = phi_m[(m_loc, m)];
        }
    }
}
drop(phi_n);
let phi_g = faer::MatRef::from_column_major_slice(&phi_g_col_major, ng, n_modes);
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 10 Handles It |
| :--- | :--- | :--- |
| **Chained MPCs, `RBE2`, and `RBE3` dependent DOFs** | Recovering equations row-by-row in input order fails on chained MPCs. | Uses the already-solved sparse $G_m = -R_{mm}^{-1} R_{mn}$ from Step 4 (`g_m.spmv_dense`), guaranteeing $R_{mg} \Phi_g = 0$ to machine precision ($\sim 10^{-15}$) across arbitrary chains and rigid spiders. |
| **Rotated `CD` coordinate systems on `GRID`s** | Confusing Basic vs. `CD` displacement frames during back-expansion. | Because every matrix from Step 2 through Step 9 lives in each grid's `CD` frame, $\Phi_g$ naturally emerges in each grid's exact output (`CD`) frame — matching NASTRAN `.f06` and `.op2` conventions. (3D visualization converts to Basic on demand in Step 12 via `grid_t_cd`.) |
| **`SPOINT`s participating in `SPC`, `MPC`, or `CBEAM` warping** | Indexing by `gid * 6 + comp` crashes on 1-DOF `SPOINT`s. | Scatters using `uset.n_set`, `uset.m_set`, and `GIdx` directly, handling `GRID`s and `SPOINT`s identically. |
| **Zero modes (`n_modes == 0`) or empty `o`-set / `m`-set** | Matmul on 0-column matrices can panic in some BLAS wrappers. | Explicitly guards `G_o * Phi_a` and `G_m * Phi_n` with `!o_in_f.is_empty() && n_modes > 0` and `!m_set.is_empty() && n_modes > 0`. |
| **Post-Step-8 memory spike on 1M-DOF models** | Keeping `phi_a_norm`, `phi_f`, `phi_n`, `phi_g` (`Mat`), and `phi_g_col_major` (`Vec`) alive together uses 5× mode memory (~4 GB at 100 modes). | Drops `phi_a_norm` right after `a -> f`, drops `phi_n` right after `n -> g`, and builds `phi_g_col_major` directly as a `Vec<f64>` viewed via `MatRef::from_column_major_slice`. |

---

**Navigation:** [← Step 9: Normalization & Modal Properties](./step09_normalization_modal_props.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 11 — Secondary Data Recovery (SDR2) →](./step11_sdr2_forces_and_meffmass.md) | [Python Reference](../python/step10_sdr1_back_expansion.md)
