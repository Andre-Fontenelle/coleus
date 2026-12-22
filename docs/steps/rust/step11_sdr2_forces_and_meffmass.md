# Step 11: Secondary Data Recovery — SPC Forces, Element Forces/Stresses & Effective Mass (`SDR2`) (Rust)

**NASTRAN DMAP Modules:** `SDR2` (Structural Data Recovery — Phase 2), `GPF` / `OQG1` (SPC Reaction Forces), `OEF1` (Element Forces), `OES1` (Element Stresses), `MEFFMASS` (Modal Participation & Effective Mass)  
**Outputs Produced:** `q_g_col_major` ($n_g \times n_{\text{modes}}$), `element_forces` (`OEF1`), `element_stresses` (`OES1`), `participation` ($n_{\text{modes}} \times 6$), `effective_mass` ($n_{\text{modes}} \times 6$)  
**Rust Implementation:**  
- Step 11 orchestrator: [`solve_steps5_to_12` (Step 11)](../../../rust/crates/nastran-sol103/src/lib.rs#L851-L921) (`nastran-sol103/src/lib.rs`)  
- Multi-mode parallel element recovery: [`recover_element_modes`](../../../rust/crates/nastran-elements/src/dispatch.rs#L287-L312) (`nastran-elements/src/dispatch.rs`)  
**Python Reference Version:** [Step 11 (Python)](../python/step11_sdr2_forces_and_meffmass.md)

---

## 1. What Happens in This Step (and Why)

With full `g`-set eigenvectors $\Phi_g$ in hand, Step 11 recovers the three engineering quantities analysts actually inspect — while **never needing `K_gg`, `M_gg`, or cached element matrices in RAM** (all of which were dropped back in Steps 2–5!):

1. **Modal SPC Reaction Forces (`OQG1`)**:
   At constrained `s`-set DOFs ($u_s = 0$), dynamic equilibrium $(K_{nn} - \lambda_i M_{nn}) \phi_{n,i} = \begin{bmatrix} 0 \\ q_{s,i} \end{bmatrix}$ gives:
   $$Q_{s,i} = K_{sf} \phi_{f,i} - \lambda_i M_{sf} \phi_{f,i}$$
   Notice why retaining only the thin rectangular coupling blocks `sce.k_sf` and `sce.m_sf` in Step 5 pays off: `OQG1` requires only two tiny sparse-dense products (`k_sf * phi_f` and `m_sf * phi_f`), after which `phi_f` is dropped immediately!
2. **On-the-Fly Parallel Element Forces (`OEF1`) & Stresses (`OES1`)**:
   Re-evaluates element recovery operators **in parallel across all elements with `rayon`** (`recover_element_modes`), hoisting per-element geometry/Jacobian/constitutive setup **once per element across all modes** for shells and solids (including re-condensing QM6 incompatible modes on `CHEXA8`!):
   - **`OEF1` (`element_forces`)**:
     - `CBAR` / `CBEAM`: 12 local end forces/moments (14 with Vlasov warping `SA`/`SB`)
     - `CROD` / `CONROD`: `[axial_force, torque]` (2 values)
     - `CBUSH`: 6 element-frame spring forces/moments
     - `CELAS1` / `CELAS2`: 1 scalar spring force $k(u_1 - u_2)$
   - **`OES1` (`element_stresses`)**:
     - `CQUAD4` / `CTRIA3` with `PSHELL`: $[\sigma_x, \sigma_y, \tau_{xy}]$ at bottom fiber `Z1` and top fiber `Z2` (6 values)
     - `CQUAD4` / `CTRIA3` with `PCOMP`: $[\sigma_1, \sigma_2, \tau_{12}]$ in material axes for every ply ($3 \times n_{\text{plies}}$ values)
     - `CHEXA` / `CPENTA` / `CTETRA`: 6 centroid Cauchy stress components $[\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \tau_{xy}, \tau_{yz}, \tau_{zx}]$ in Basic coordinates
3. **Modal Participation Factors & Effective Mass (`MEFFMASS`) from Saved `V_M`**:
   Using Step 3's precomputed $V_M = M_{gg} D_g$ ($n_g \times 6$, `WTMASS`-scaled) — even though $M_{gg}$ was dropped back in Step 4! — a single tiny BLAS-3 GEMM computes the modal excitation matrix $L = \Phi_g^T V_M$ ($n_{\text{modes}} \times 6$):
   $$\Gamma_{m,d} = \frac{L_{m,d}}{M_{hh,mm}}, \qquad M_{\text{eff},m,d} = \frac{L_{m,d}^2}{M_{hh,mm}}$$
   Dividing by $M_{hh,mm}$ (`gen_mass[m]`) makes $M_{\text{eff},m,d}$ **100% invariant under `NORM=MASS`, `NORM=MAX`, and `NORM=POINT`**!

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 `OQG1` Modal SPC Reaction Forces (with Immediate `phi_f` Drop)

```rust
// rust/crates/nastran-sol103/src/lib.rs
let mut q_g_col_major = vec![0.0f64; ng * n_modes];
let ns = sce.s_in_n.len();
if ns > 0 && n_modes > 0 {
    let mut ksf_phi = Mat::<f64>::zeros(ns, n_modes);
    let mut msf_phi = Mat::<f64>::zeros(ns, n_modes);
    sce.k_sf.spmv_dense(phi_f.as_ref(), ksf_phi.as_mut());
    sce.m_sf.spmv_dense(phi_f.as_ref(), msf_phi.as_mut());
    drop(phi_f);
    for m in 0..n_modes {
        let lam = read_out.eigenvalues[m];
        let col_off = m * ng;
        for (s_loc, &g) in sce.s_global.iter().enumerate() {
            q_g_col_major[col_off + g.as_usize()] =
                ksf_phi[(s_loc, m)] - msf_phi[(s_loc, m)] * lam;
        }
    }
}
```

### 2.2 Parallel Multi-Mode Element Force & Stress Recovery (`OEF1` / `OES1`)

```rust
// rust/crates/nastran-sol103/src/lib.rs
let elem_list = collect_elements(model)?;
let recovered: Vec<(u32, OutputKind, Vec<f64>)> = elem_list
    .par_iter()
    .filter(|(_, er)| output_kind(*er) != OutputKind::None)
    .map(|&(eid, er)| -> Result<(u32, OutputKind, Vec<f64>), NastranError> {
        let dofs = element_dofs(model, uset, er)?;
        let nd = dofs.len();
        let mut u_modes = vec![0.0f64; nd * n_modes];
        for m in 0..n_modes {
            for (k, g) in dofs.iter().enumerate() {
                u_modes[m * nd + k] = phi_g[(g.as_usize(), m)];
            }
        }
        let out = recover_element_modes(model, geom, uset, er, &u_modes, n_modes)?;
        Ok((eid, output_kind(er), out))
    })
    .collect::<Result<Vec<_>, NastranError>>()?;
```

Inside `recover_element_modes` (`nastran-elements/src/dispatch.rs`), shells (`CQUAD4`, `CTRIA3`) and solids (`CHEXA`, `CPENTA`, `CTETRA`) build their local frame, Jacobian inverse, strain-displacement operator $B$, and (for `CHEXA8`) QM6 condensation matrix `-kaa^{-1} kau` **once per element** and apply them across all `n_modes` displacement columns in a tight loop — bitwise identical to single-mode recovery but an order of magnitude faster on 100–300 mode runs.

### 2.3 Normalization-Invariant `MEFFMASS` Without Retaining `M_gg`

```rust
// rust/crates/nastran-sol103/src/lib.rs
let mut participation_row_major = vec![0.0f64; n_modes * 6];
let mut effective_mass_row_major = vec![0.0f64; n_modes * 6];
if n_modes > 0 {
    let l_mat = phi_g.transpose() * &gpwg.v_m; // n_modes x 6
    for m in 0..n_modes {
        let gm = gen_mass[m];
        if gm > 0.0 {
            for d in 0..6 {
                let l_md = l_mat[(m, d)];
                participation_row_major[m * 6 + d] = l_md / gm;
                effective_mass_row_major[m * 6 + d] = (l_md * l_md) / gm;
            }
        }
    }
}
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 11 Handles It |
| :--- | :--- | :--- |
| **Free-free model with no SPCs (`ns == 0`)** | Empty `k_sf`/`m_sf` SpMVs fail or waste time. | Skips `OQG1` SpMVs cleanly; `q_g_col_major` remains all zeros (matching physical zero reactions on free boundaries). |
| **Consistent mass + SPCs (`M_sf != 0`)** | Computing static-only reactions $Q_s = K_{sf} \Phi_f$ misses the dynamic inertial coupling $-\lambda M_{sf} \Phi_f$ and violates equilibrium! | Includes the exact dynamic term `ksf_phi - msf_phi * lam` using `sce.m_sf` retained from Step 5. |
| **`CHEXA8` QM6 incompatible modes during stress recovery** | Evaluating centroid stress using only the 8 corner shape functions misses the 9 condensed incompatible bending modes and severely underpredicts bending stress! | `csolid_stresses_modes` re-condenses $a = -K_{aa}^{-1} K_{au} u$ and includes the incompatible strain contribution $G a$ in the centroid stress. |
| **`NORM = MAX` or `NORM = POINT` `MEFFMASS` scaling** | Computing $L_{m,d}^2$ without dividing by $M_{hh,mm}$ scales effective mass arbitrarily by the mode amplitude! | Explicitly computes $\Gamma_{m,d} = L_{m,d} / M_{hh,mm}$ and $M_{\text{eff},m,d} = L_{m,d}^2 / M_{hh,mm}$, guarded by `if gm > 0.0` against zero-mass modes. |
| **`PARAM,GRDPNT,-1` (GPWG printing suppressed)** | Skipping `compute_gpwg` when `GRDPNT = -1` would destroy `V_M` and break `MEFFMASS`! | Step 3 still computes `V_M` about the Basic origin when `GRDPNT = -1` (only Step 12 suppresses printing the GPWG block), so `MEFFMASS` stays exact. |
| **Multi-subcase `GRDPNT` override** | Rotational effective mass (`R1, R2, R3`) depends on the reference point `GRDPNT`. | Because Step 3 shifted `gpwg.v_m` via the exact $\Psi(\Delta)$ matrix for that subcase, `phi_g.transpose() * &gpwg.v_m` automatically yields exact rotational effective mass about the subcase's `GRDPNT`. |
| **Pure mass elements (`CONM2`) in `SDR2`** | Trying to compute stresses/forces on a rigid mass element. | `output_kind(ElemRef::Conm2(_)) == OutputKind::None` filters `CONM2` out cleanly before parallel recovery. |

---

**Navigation:** [← Step 10: SDR1 Back-Expansion](./step10_sdr1_back_expansion.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 12 — Output File Processing (OFP & Exporters) →](./step12_ofp_output.md) | [Python Reference](../python/step11_sdr2_forces_and_meffmass.md)
