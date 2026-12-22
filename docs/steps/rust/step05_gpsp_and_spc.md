# Step 5: Grid Point Singularity Check (`GPSP` / `AUTOSPC`) & SPC Elimination (`SCE1`) (Rust)

**NASTRAN DMAP Modules:** `GPSP` (Grid Point Singularity Processor), `SCE1` (Single-Point Constraint Eliminator)  
**DOF Transformation:** `n`-set $\rightarrow$ `f`-set (`n = s ∪ f`, where `s = sb ∪ sg`)  
**Matrices Produced:** `K_ff`, `M_ff` (`SymCsc<u32>`); `K_sf`, `M_sf` (`Csc`, retained for Step 11 `OQG1` SPC reaction forces); `K_nn` and `M_nn` are consumed and dropped immediately  
**Rust Implementation:** [`step5_gpsp_and_sce1`](../../../rust/crates/nastran-sol103/src/gpsp_sce.rs) (`nastran-sol103/src/gpsp_sce.rs`)  
**Python Reference Version:** [Step 5 (Python)](../python/step05_gpsp_and_spc.md)

---

## 1. What Happens in This Step (and Why)

After Step 4 eliminates MPCs, the `n`-set stiffness matrix $K_{nn}$ can still contain **local nodal singularities** — for instance, rotational DOFs (`R1, R2, R3`) on pure solid (`CHEXA`/`CTETRA`) grids, uncoupled drilling rotations on flat shells when `PARAM,K6ROT = 0`, unattached `SPOINT`s, or pure pin-jointed truss nodes. Leaving uncoupled zero-stiffness DOFs in the free `f`-set causes singular factorizations or spurious zero modes in Step 8.

Step 5 performs two operations directly on the sparse `SymCsc<u32>` matrices in $O(\text{nnz})$ time:

1. **Parallel `GPSP` / `AUTOSPC` Sweep**:
   - **Per-`GRID` $3\times 3$ blocks**: In parallel across all grids via `rayon`, extracts the un-SPC'd principal $3\times 3$ translational (`T1..T3`) and $3\times 3$ rotational (`R1..R3`) diagonal blocks directly from sparse `k_nn` (`extract_dense_principal_block`) and solves each tiny $k \times k$ ($k \le 3$) symmetric eigenproblem with `faer`. Any eigenvalue satisfying $\lambda_{\max} = 0$ or $|\lambda_i| / \lambda_{\max} < \text{EPZERO}$ (default `1e-8`) is flagged in the **Grid Point Singularity Table (`GPST`)**.
   - **Per-`SPOINT` $1\times 1$ diagonals**: In parallel across all scalar points, extracts the $1\times 1$ diagonal stiffness entry and flags any `SPOINT` with $|K_{ii}| = 0$.
   - **Deterministic `AUTOSPC` application**: Collects parallel findings in original grid/SPOINT order, enforces NASTRAN precedence rules (`SUPORT` conflict → fatal, `OMIT` → reclassified with warning, free → auto-constrained into `sg`), and logs every single entry in `autospc_dofs` and `warnings`.
2. **$O(\text{nnz})$ `SCE1` Partitioning + Drop-As-You-Go**:
   - Partitions `k_nn` and `m_nn` into `(k_ff, k_sf, _k_ss)` and `(m_ff, m_sf, _m_ss)` via `partition_sym_csc`.
   - Drops `k_nn` *before* partitioning `m_nn`, and drops `m_nn` immediately after. The $s\times s$ blocks `k_ss` and `m_ss` are discarded immediately (homogeneous SPCs satisfy $u_s = 0$), while the thin coupling blocks `k_sf` and `m_sf` are kept for Step 11 modal SPC reaction force recovery ($Q_s = (K_{sf} - \lambda M_{sf}) \Phi_f$).

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Parallel `GPSP` with 2D Nullspace Deduplication & Skewed-Singularity Alerts

When a grid block has a **2D nullspace** (e.g., a space truss rod aligned with a grid axis leaves *two* perpendicular translational directions singular, or a shell node lacks two rotational stiffnesses), both null eigenvectors can have comparable components along the same coordinate axis. Without tracking `chosen_in_block`, naive `argmax(|u|)` can pick the same DOF twice and leave the second singular direction unpinned!

Furthermore, when a singular eigenvector is **not aligned** with the grid's `CD` axes (`max_align < 0.99`, such as a beam tilted along `(1, 1, 1)` with zero torsion $J = 0$), pinning a single `CD` axis couples with and stiffens real bending modes. The Rust kernel flags this explicitly with `[SKEWED SINGULARITY]`:

```rust
// rust/crates/nastran-sol103/src/gpsp_sce.rs
let k_blk = extract_dense_principal_block(&k_nn, &n_ids);
let Ok(eig) = k_blk.self_adjoint_eigen(Side::Lower) else {
    continue;
};
let s = eig.S().column_vector();
let u = eig.U();
let k = active.len();
let max_eig = (0..k).map(|i| s[i].abs()).fold(0.0f64, f64::max);

let mut chosen_in_block: HashSet<usize> = HashSet::new();
for idx_ev in 0..k {
    let ev = s[idx_ev];
    let ratio = if max_eig == 0.0 { 0.0 } else { ev.abs() / max_eig };
    if max_eig == 0.0 || ratio < epzero {
        let mut ranked: Vec<usize> = (0..k).collect();
        ranked.sort_by(|&a, &b| u[(b, idx_ev)].abs().total_cmp(&u[(a, idx_ev)].abs()));
        let max_align = u[(ranked[0], idx_ev)].abs();
        // Deduplicate 2-D nullspaces so two null vectors never collide on the same DOF
        let dom = ranked
            .iter()
            .copied()
            .find(|i| !chosen_in_block.contains(i))
            .unwrap_or(ranked[0]);
        chosen_in_block.insert(dom);
        let (comp, g_idx, _) = active[dom];
        let skew_note = if max_eig > 0.0 && max_align < 0.99 {
            format!(
                " [SKEWED SINGULARITY: axis alignment {max_align:.3} < 0.99 — pinning global {} may couple with and stiffen/alter non-aligned modes]",
                DOF_LABELS[(comp - 1) as usize]
            )
        } else {
            String::new()
        };
        found.push(GpspFinding { id: gid, comp, g_idx, ratio, is_spoint: false, skew_note });
    }
}
```

### 2.2 `SPOINT` Singularity Sweep & `AUTOSPC` Precedence Rules

Scalar points (`SPOINT`) have only a single DOF and no $3\times 3$ rotational/translational block. A second parallel sweep checks each un-SPC'd `SPOINT`'s $1\times 1$ diagonal stiffness entry (`blk[(0, 0)].abs() == 0.0`). Then, sequentially (preserving deterministic grid + SPOINT ordering), `AUTOSPC` enforces set precedence:

```rust
// rust/crates/nastran-sol103/src/gpsp_sce.rs
for f in all_findings {
    autospc_dofs.push((f.id, f.comp, f.ratio));
    if model.params.autospc {
        let lbl = if f.is_spoint {
            format!("S{}", f.id)
        } else {
            format!("G{}:{}", f.id, DOF_LABELS[(f.comp - 1) as usize])
        };
        if r_user_flags.contains(&f.g_idx) {
            return Err(NastranError::fatal_module(
                "GPSP/AUTOSPC",
                format!(
                    "DOF {lbl} is assigned to SUPORT (r-set) but is singular (stiffness ratio {:.2e} < EPZERO={epzero:.1e}). AUTOSPC cannot silently override SUPORT — remove the singular DOF from SUPORT or fix model stiffness.",
                    f.ratio
                ),
            ));
        }
        if o_user_flags.contains(&f.g_idx) {
            warnings.push(format!(
                "USER WARNING (GPSP/AUTOSPC): Singular OMIT (o-set) DOF {lbl} (ratio {:.2e}) was reclassified into s-set.{}",
                f.ratio, f.skew_note
            ));
        } else {
            warnings.push(format!(
                "USER WARNING (GPSP/AUTOSPC): Free (f-set) DOF {lbl} (ratio {:.2e} < EPZERO={epzero:.1e}) was auto-constrained into s-set.{}",
                f.ratio, f.skew_note
            ));
        }
        s_global_flags.insert(f.g_idx);
    }
}
```

### 2.3 $O(\text{nnz})$ Partitioning (`SCE1`) and Drop-As-You-Go

```rust
// rust/crates/nastran-sol103/src/gpsp_sce.rs
let (k_ff, k_sf, _k_ss) = partition_sym_csc(&k_nn, &f_in_n, &s_in_n);
drop(k_nn);
let (m_ff, m_sf, _m_ss) = partition_sym_csc(&m_nn, &f_in_n, &s_in_n);
drop(m_nn);
```

Because `s_global` and `f_global` preserve ascending `n_set` order, `partition_sym_csc` performs a single linear pass over the lower-triangular CSC columns with no sorting needed.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 5 Handles It |
| :--- | :--- | :--- |
| **Singular DOF assigned to `SUPORT` (`r`-set)** | Silently auto-constraining a `SUPORT` DOF into `s`-set turns a free rigid-body reference into a grounded boundary condition, destroying rigid-body modes! | Immediately aborts with `USER FATAL MESSAGE (GPSP/AUTOSPC)` naming the exact DOF and ratio. |
| **Singular DOF assigned to `OMIT` (`o`-set)** | Leaving a singular DOF in `o`-set makes $K_{oo}$ singular in Step 6 (`SMP1`). | When `PARAM,AUTOSPC,YES`, reclassifies the singular `o`-set DOF into `s`-set and emits an explicit `USER WARNING (GPSP/AUTOSPC)`. |
| **2D / 3D nodal nullspace (e.g., solid-only `GRID` rotations `R1, R2, R3`)** | All three rotational eigenvalues are `0.0` (`max_eig == 0.0`); naive `argmax` could pick `R1` three times and leave `R2, R3` unconstrained. | `chosen_in_block` ensures each singular mode selects a distinct remaining DOF in the block (`R1`, then `R2`, then `R3`). |
| **Skewed singularity on a tilted beam/rod** | Pinning a `CD`-aligned DOF (`R1`) when the true null vector lies along `(1, 1, 1)` stiffens real bending modes. | Detects `max_align < 0.99` and appends `[SKEWED SINGULARITY: axis alignment ...]` to the warning so the analyst knows immediately. |
| **Unconnected `SPOINT` (e.g., `CBEAM` warping DOF or dangling `SPOINT` card)** | Zero stiffness on the scalar DOF causes singular factorization in Step 8. | Dedicated parallel `SPOINT` sweep checks $|K_{ii}| = 0$ and records `S<id>` in `autospc_dofs` (auto-constraining when `AUTOSPC=YES`). |
| **`PARAM,AUTOSPC,NO`** | Analyst wants diagnostics without mutating boundary conditions. | Still runs full `GPSP` and populates `autospc_dofs` (`GPST` table in `.f06`), but does not insert flagged DOFs into `s_global_flags`. |
| **User SPC already constrains part of a 3×3 block** | Running `GPSP` on already-constrained DOFs would falsely flag user-pinned DOFs. | Only DOFs in `n_set` and not in `s_global_flags` enter `active` for each $k \times k$ block ($k \in \{1, 2, 3\}$). |

---

**Navigation:** [← Step 4: MPC Elimination](./step04_mpc_elimination.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 6 — Guyan Reduction →](./step06_guyan_reduction.md) | [Python Reference](../python/step05_gpsp_and_spc.md)
