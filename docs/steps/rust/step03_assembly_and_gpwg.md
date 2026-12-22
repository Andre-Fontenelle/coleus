# Step 3: Global Sparse Assembly (`EMA`) & Grid Point Weight Generator (`GPWG`) (Rust)

**NASTRAN DMAP Modules:** `EMA` (Element Matrix Assembler), `GPWG` (Grid Point Weight Generator)  
**Matrices Produced:** `KGG` ($K_{gg}$), `MGG` ($M_{gg}$) as lower-triangular `SymCsc<u32>`; `D_g` ($n_g \times 6$), `V_M = M_{gg} D_g` ($n_g \times 6$), `M_0` ($6 \times 6$), CG, and principal inertias  
**Rust Implementation:**  
- Batched deterministic parallel `EMA`: [`assemble_batched_ema`](../../../rust/crates/nastran-linalg/src/assembly.rs) (`nastran-linalg/src/assembly.rs`)  
- `GPWG` & exact $\Psi$-shift: [`compute_gpwg`](../../../rust/crates/nastran-sol103/src/gpwg.rs), [`GpwgResult::shift_reference_point`](../../../rust/crates/nastran-sol103/src/gpwg.rs) (`nastran-sol103/src/gpwg.rs`)  
**Python Reference Version:** [Step 3 (Python)](../python/step03_assembly_and_gpwg.md)

---

## 1. What Happens in This Step (and Why)

At 1,000,000 DOFs, dense $n_g \times n_g$ matrices are impossible (8 TB each!), and even keeping all element matrices in memory simultaneously wastes gigabytes. Step 3 solves three production-scale challenges simultaneously:

1. **Symbolic-then-Batched Parallel `EMA` (`SymCsc<u32>`)**:
   - Builds the canonical lower-triangular compressed sparse column (`SymCsc<u32>`) sparsity pattern first, guaranteeing an **explicit diagonal entry on every DOF `0..ng`** so downstream shifting ($K - \sigma M$) and Step 5 (`GPSP`) run in $O(1)$ per column without structural reallocation.
   - Evaluates elements in **~64 MB element-ID batches** (Phase A: parallel `rayon` `EMG`), then scatters contributions into disjoint contiguous column slices in **strict ascending element-ID order** (Phase B: 100% safe Rust `split_at_mut`, zero atomics, zero locks).
   - Because every matrix entry sums element contributions in the exact same ascending element-ID sequence regardless of thread count, **$K_{gg}$ and $M_{gg}$ are bitwise identical on 1, 4, 8, or 64 threads**.
2. **`WTMASS` Scaling & Exact `GPWG` Mass Properties**:
   - During `EMA`, element mass matrices are scaled by `PARAM,WTMASS` as they scatter into $M_{gg}$.
   - `GPWG` builds the rigid-body kinematic matrix $D_g$ ($n_g \times 6$) about `PARAM,GRDPNT`, transformed into every grid's displacement (`CD`) frame (with `SPOINT` rows identically zero), computes $V_M = M_{gg} D_g$ via 6 sparse mat-vecs, and divides `WTMASS` back out when forming the $6\times 6$ rigid-body mass matrix $M_0 = D_g^T (V_M / \text{WTMASS})$ so total mass, CG, and principal inertias are reported in **input weight/mass units** (matching MSC Nastran `GPWG`).
3. **Drop-As-You-Go Memory Discipline (`V_M` & $\Psi$-Shift)**:
   - Retaining $V_M = M_{gg} D_g$ (only $6 n_g \times 8\text{ B} = 48\text{ MB}$ at 1M DOFs!) allows Step 11 (`MEFFMASS`) to compute modal participation $\Gamma = \Phi_g^T V_M$ **after $M_{gg}$ has been dropped in Step 4**.
   - Even better: in multi-subcase decks where subcase 2 changes `PARAM,GRDPNT` while reusing $(K_{nn}, M_{nn})$, `GpwgResult::shift_reference_point` updates $D_g$, $V_M$, and $M_0$ to the new reference point using the exact $6\times 6$ rigid-body shift matrix $\Psi(\Delta)$ **without keeping $M_{gg}$ in RAM**.

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Bitwise-Deterministic Two-Phase Batched `EMA`

In [`assembly.rs`](../../../rust/crates/nastran-linalg/src/assembly.rs), each batch computes element matrices in parallel, indexes which elements touch each global column in ascending element order, splits `k_values` and `m_values` into disjoint mutable column-block slices along `col_ptr` boundaries, and scatters in parallel:

```rust
// rust/crates/nastran-linalg/src/assembly.rs
for batch_start in (0..element_dofs.len()).step_by(batch_len) {
    let batch_end = (batch_start + batch_len).min(element_dofs.len());

    // Phase A: parallel EMG evaluation for this batch.
    let batch_evals: Vec<ElemEval> = (batch_start..batch_end)
        .into_par_iter()
        .map(&eval_elem)
        .collect::<Result<Vec<_>, E>>()?;

    // Record per-column touches in strict ascending element-ID order.
    let mut col_touches: Vec<Vec<(u32, u16)>> = vec![Vec::new(); ng];
    for (local_e, ev) in batch_evals.iter().enumerate() {
        for (local_b, &dof_b) in ev.dofs.iter().enumerate() {
            col_touches[dof_b as usize].push((local_e as u32, local_b as u16));
        }
    }

    // Split k_values and m_values into disjoint column-range slices (100% safe Rust).
    // ...
    k_slices
        .into_par_iter()
        .for_each(|(start_col, end_col, k_chunk, m_chunk)| {
            let base_offset = col_ptr[start_col] as usize;
            for j in start_col..end_col {
                let touches = &col_touches[j];
                if touches.is_empty() { continue; }
                let c_start = col_ptr[j] as usize;
                let c_end = col_ptr[j + 1] as usize;
                let rows = &row_idx[c_start..c_end];
                let k_col = &mut k_chunk[(c_start - base_offset)..(c_end - base_offset)];
                let m_col = &mut m_chunk[(c_start - base_offset)..(c_end - base_offset)];

                // Strict ascending element-ID order -> bitwise identical across thread counts!
                for &(local_e, local_b) in touches {
                    let ev = &batch_evals[local_e as usize];
                    let d = ev.dofs.len();
                    let b = local_b as usize;
                    for a in 0..d {
                        let row = ev.dofs[a];
                        if (row as usize) < j { continue; }
                        let slot = rows.binary_search(&row)
                            .expect("EMA symbolic pattern missing assembled entry");
                        if !ev.k_local_flat.is_empty() {
                            k_col[slot] += ev.k_local_flat[a * d + b];
                        }
                        if !ev.m_local_flat.is_empty() {
                            m_col[slot] += wtmass * ev.m_local_flat[a * d + b];
                        }
                    }
                }
            }
        });
}
```

### 2.2 `GPWG` with Rotated `CD` Frames and `SPOINT`s

For each `GRID` $i$ at Basic position $\mathbf{x}_i$, let $\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_{\text{ref}}$. The rigid-body displacement block in Basic is:

$$D_{i,\text{basic}} = \begin{bmatrix} I_3 & -[\mathbf{r}_i]_\times \\ 0 & I_3 \end{bmatrix}$$

When `geom.grid_has_rotated_cd[i]` is `true`, `compute_gpwg` transforms both the translational and rotational 3-row blocks into the grid's `CD` frame via $T_{cd}^T$ (since $\mathbf{u}_{\text{basic}} = T_{cd} \mathbf{u}_{cd} \implies \mathbf{u}_{cd} = T_{cd}^T \mathbf{u}_{\text{basic}}$). Rows belonging to `SPOINT`s remain identically zero because scalar DOFs do not participate in 3D rigid-body kinematics:

```rust
// rust/crates/nastran-sol103/src/gpwg.rs
// 6 SpMVs: V_M = M_gg * D_g (WTMASS-scaled, retained for Step 11 MEFFMASS!)
let mut v_m = Mat::<f64>::zeros(ng, 6);
m_gg.spmv_dense(d_g.as_ref(), v_m.as_mut());

// M_0 = D_g^T * (V_M / wtmass) in input weight/mass units per MSC Nastran GPWG
let inv_wt = 1.0 / model.params.wtmass;
let m0_mat = symmetrize_dense((d_g.transpose() * &v_m).as_ref());
let mut m0 = [[0.0f64; 6]; 6];
for i in 0..6 {
    for j in 0..6 {
        m0[i][j] = m0_mat[(i, j)] * inv_wt;
    }
}
```

From $M_0$, `finalize_gpwg_from_m0` extracts:
- Total mass $m = \frac{1}{3}(M_{0,00} + M_{0,11} + M_{0,22})$
- CG offset from reference point: $\mathbf{r}_{\text{cg}} = [M_{0,15}/m,\; M_{0,23}/m,\; M_{0,04}/m]^T$ (guarded by `total_mass > 1e-15`)
- Inertia tensor about CG via parallel-axis shift: $I_{\text{cg}} = M_{0,3:6,3:6} - m [\mathbf{r}_{\text{cg}}]_\times^T [\mathbf{r}_{\text{cg}}]_\times$
- Principal inertias via `faer`'s `self_adjoint_eigen(Side::Lower)` on $I_{\text{cg}}$.

### 2.3 Exact Multi-Subcase `GRDPNT` Shift Without Retaining `M_gg`

When a deck has multiple subcases sharing $(K_{nn}, M_{nn})$ but overriding `PARAM,GRDPNT`, shifting the reference point by $\boldsymbol{\Delta} = \mathbf{x}_{\text{ref}}' - \mathbf{x}_{\text{ref}}$ satisfies $D_g' = D_g \Psi(\boldsymbol{\Delta})$ where $\Psi(\boldsymbol{\Delta}) = \begin{bmatrix} I_3 & [\boldsymbol{\Delta}]_\times \\ 0 & I_3 \end{bmatrix}$. Therefore $V_M' = M_{gg} D_g' = V_M \Psi$ and $M_0' = \Psi^T M_0 \Psi$ — completely exact without ever re-assembling or keeping $M_{gg}$!

```rust
// rust/crates/nastran-sol103/src/gpwg.rs
let dx = skew3(delta);
let mut psi = Mat::<f64>::identity(6, 6);
for a in 0..3 {
    for b in 0..3 {
        psi[(a, 3 + b)] = dx[a][b];
    }
}
let d_g_new = &self.d_g * &psi;
let v_m_new = &self.v_m * &psi;
let m0_new_mat = symmetrize_dense((psi.transpose() * &m0_old * &psi).as_ref());
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 3 Handles It |
| :--- | :--- | :--- |
| **Non-deterministic parallel floating-point summation** | Thread-race scatter order causes last-bit drift across runs or thread counts, making regressions hard to diagnose and occasionally flipping degenerate mode orientations. | Phase B gathers per-column touches in strict ascending element-ID order and scatters into disjoint column slices — verified bitwise-identical across 1, 4, and 8 threads (`batched_ema_is_bitwise_identical_across_thread_counts`). |
| **Zero-mass model (`total_mass <= 1e-15`)** | Dividing `M_0` off-diagonals by `total_mass` produces `NaN`/`Inf` in CG and crashes principal-inertia eigensolve. | `finalize_gpwg_from_m0` guards `if total_mass > 1e-15`, returning `cg = ref_point` and `I_cg = M_{0,3:6,3:6}` cleanly. |
| **Invalid `PARAM,GRDPNT`** | `GRDPNT < -1` or a `GRDPNT` ID that matches no `GRID` would panic or silently default to origin. | `resolve_grdpnt` accepts `0` (Basic origin), `-1` (skip printing in OFP, still compute `V_M` about origin for Step 11 `MEFFMASS`!), or a valid `GRID` ID; anything else raises `USER FATAL MESSAGE 2101 (GPWG)`. |
| **Grids with rotated `CD` frames (`CORD2R`/`C`/`S`)** | Computing `D_g` in Basic coordinates without rotating by $T_{cd}^T$ breaks `GPWG` total mass, CG, and Step 11 `MEFFMASS`! | `compute_gpwg` transforms every rotated grid's $6\times 6$ rigid-body block by $\operatorname{blkdiag}(T_{cd}^T, T_{cd}^T)$ before multiplying by $M_{gg}$. |
| **Subcase `GRDPNT` override with `M_gg` already dropped** | Either forces retaining $M_{gg}$ across subcases (wasting GBs of RAM) or produces stale `GPWG`/`MEFFMASS`. | `run_sol103_deck_inner` detects `sc.params.grdpnt != base_grdpnt` and invokes `GpwgResult::shift_reference_point` (recording `psi_transformed_grdpnt = true` on `SubcaseResult`). |
| **Unattached / isolated DOFs (missing diagonals)** | Sparse shift $K - \sigma M$ or Step 5 `GPSP` fails if a column lacks a diagonal entry. | Symbolic assembly initializes every column `j` with `vec![j as u32]` so every diagonal slot is guaranteed present even on empty/unconnected models. |

---

**Navigation:** [← Step 2: Element Matrices](./step02_element_matrices.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 4 — MPC Elimination →](./step04_mpc_elimination.md) | [Python Reference](../python/step03_assembly_and_gpwg.md)
