# Step 2: Element Stiffness & Mass Matrix Generation (Rust)

**NASTRAN DMAP Module:** `EMG` (Element Matrix Generator)  
**Inputs:** `Model`, `ResolvedGeometry` (Basic coords & $T_{cd}$ frames), `USetTable`  
**Outputs:** On-demand per-element `(k_e, m_e)` in each grid's displacement (`CD`) frame — streamed into Step 3 (`EMA`) in bounded memory batches (never materialized all at once)  
**Rust Implementation:**  
- Element registry & dispatch: [`collect_elements`](../../../rust/crates/nastran-elements/src/dispatch.rs), [`eval_element`](../../../rust/crates/nastran-elements/src/dispatch.rs), [`element_quality_warnings`](../../../rust/crates/nastran-elements/src/dispatch.rs) (`nastran-elements/src/dispatch.rs`)  
- 1D & scalar kernels: [`cbar.rs`](../../../rust/crates/nastran-elements/src/cbar.rs), [`conm2.rs`](../../../rust/crates/nastran-elements/src/conm2.rs), [`line.rs`](../../../rust/crates/nastran-elements/src/line.rs) (`CBAR`, `CBEAM`, `CROD`/`CONROD`, `CELAS1`/`CELAS2`, `CBUSH`, `CONM2`)  
- 2D shell kernels: [`shell.rs`](../../../rust/crates/nastran-elements/src/shell.rs) (`CQUAD4` MITC4, `CTRIA3` MITC3, `PSHELL`/`PCOMP`)  
- 3D solid kernels: [`solid.rs`](../../../rust/crates/nastran-elements/src/solid.rs) (`CHEXA` 8/20, `CPENTA` 6/15, `CTETRA` 4/10)  
**Python Reference Version:** [Step 2 (Python)](../python/step02_element_matrices.md)

---

## 1. What Happens in This Step (and Why)

Whereas the educational Python solver only handled `CBAR` + `CONM2` and stored every dense element matrix in a Python list, the production Rust `nastran-elements` crate supports a full structural element library **and** is strictly **matrix-free / streaming**:

1. **Deterministic Element Registry (`collect_elements`)**: Collects all elements across every type (`CBAR`, `CONM2`, `CBEAM`, `CROD`, `CELAS`, `CBUSH`, `CQUAD4`, `CTRIA3`, `CSolid`), sorts them by ascending external element ID (`eid`), and rejects duplicate IDs among the structural elements, among the `CONM2`, and among the rigid elements. IDs may be shared between these three kinds, as in MSC Nastran.
2. **Coordinate-Frame Block Transformation**: Every element builds its local stiffness $k_{\text{loc}}$ and mass $m_{\text{loc}}$ in its natural/element frame, then transforms them into its attached grids' displacement (`CD`) frames via a single congruence:
   $$k_{cd} = T^T k_{\text{loc}} T, \qquad m_{cd} = T^T m_{\text{loc}} T, \qquad T = \operatorname{blkdiag}(R_e) \, L(\text{offset}) \, \operatorname{blkdiag}(T_{cd})$$
   Grouping offsets (`WA`/`WB`, shell warping rigid links, `CBUSH` spring offsets) into $T$ guarantees **exact rigid-body invariance**: a rigid displacement field produces zero strain energy to machine precision.
3. **On-Demand Evaluation in Batches**: `EMG` is invoked inside Step 3's batched `rayon` closure (`assemble_batched_ema`), so at 1M DOFs only ~64 MB of element matrices ever exist in memory at once. In Step 11 (`SDR2`), elements are re-evaluated on the fly in parallel for force/stress recovery without caching `k_e` across the entire solve.

---

## 2. Element Formulations & Rust Implementation

### 2.1 1D Line & Scalar Elements (`CBAR`, `CBEAM`, `CROD`, `CELAS`, `CBUSH`, `CONM2`)

- **`CBAR` / `CBEAM`** ([`cbar.rs`](../../../rust/crates/nastran-elements/src/cbar.rs), [`line.rs`](../../../rust/crates/nastran-elements/src/line.rs)):
  - Supports Euler–Bernoulli and Timoshenko shear deformation (`K1`, `K2`), coupled unsymmetric cross-sections (`I12 != 0` via $2\times 2$ shear-flexibility blocks), rigid end offsets (`WA`, `WB`), neutral-axis/shear-center/NSM CG offsets, `CBEAM` Vlasov warping (`SA`/`SB` `SPOINT`s — expanding from 12 to 14 DOFs with Hermite-consistent torsional mass when `COUPMASS > 0`), and end pin flags (`PA`/`PB`) statically condensed at the element level:
  ```rust
  // rust/crates/nastran-elements/src/line.rs
  // Releasing a component without stiffness (e.g. torsion with J = 0) changes nothing.
  drop.retain(|&i| (0..n).any(|j| k_loc.at(i, j) != 0.0));
  if !drop.is_empty() {
      drop.sort_unstable();
      let keep: Vec<usize> = (0..n).filter(|i| !drop.contains(i)).collect();
      let tc = condensation_transform(&k_loc, &keep, &drop).ok_or_else(|| {
          NastranError::fatal_2101(
              "EMG",
              format!("{card} {}: pin flags PA/PB release a mechanism (singular released block).", el.eid),
          )
      })?;
      // Condense both k_loc and m_loc consistently via tc^T (...) tc
  }
  ```
- **`CONM2`** ([`conm2.rs`](../../../rust/crates/nastran-elements/src/conm2.rs)):
  - Stack-allocated $6\times 6$ mass matrix with exact Steiner parallel-axis coupling for CG offset $\mathbf{r}$ in `CID` coordinates:
    $$M_{\text{cid}} = \begin{bmatrix} m I_3 & -m [\mathbf{r}]_\times \\ m [\mathbf{r}]_\times & I_{\text{cg}} + m [\mathbf{r}]_\times^T [\mathbf{r}]_\times \end{bmatrix}$$
  - Supports arbitrary `CID` frames (including `CID = -1` Basic coordinates handled during BDF parsing) and transforms cleanly into the grid's `CD` displacement frame: `M_basic = R_cid * M_cid * R_cid^T`, then `M_cd = T_cd^T * M_basic * T_cd`.
- **`CROD`/`CONROD`**, **`CELAS1`/`CELAS2`**, **`CBUSH`**:
  - `CROD` provides axial ($EA/L$) and torsional ($GJ/L$) stiffness plus lumped or consistent translational mass.
  - `CELAS` connects 1 DOF (to ground) or 2 distinct DOFs (including `SPOINT`s); self-connection (`d1 == d2`) is rejected as `FATAL 2101 (EMG)`.
  - `CBUSH` supports 6-DOF diagonal stiffness/mass (`PBUSH` `K`, `M`) in its element/orientation frame (`OCID` or vector) with exact offset transport.

### 2.2 2D Shells & Composites (`CQUAD4`, `CTRIA3`, `PSHELL`, `PCOMP`)

Implemented in [`shell.rs`](../../../rust/crates/nastran-elements/src/shell.rs):

- **Shear-locking-free bending & incompatible membrane modes**: `CQUAD4` uses **MITC4** (Mixed Interpolation of Tensorial Components) transverse shear interpolation plus Wilson/Taylor **incompatible membrane modes** (preventing in-plane shear locking on coarse bending meshes) and the same four modes for the curvatures, coupled through $B$; `CTRIA3` uses **MITC3** with **Lyly–Stenberg stabilization** ($f = t^2 / (t^2 + \alpha h^2)$, $\alpha = 0.1$) to prevent locking in thin plates.
- **Drilling stiffness (`PARAM,K6ROT`)**: Adds Hughes–Brezzi drilling stabilization $\gamma = (K6ROT / 100) \cdot 10^{-3} A_{33}$ coupling $\theta_z$ to in-plane rotation $\frac{1}{2}(\partial v/\partial x - \partial u/\partial y)$ so coplanar shells have no singular drilling DOFs while remaining invariant under rigid-body rotations.
- **Warping & `ZOFFS` offset ordering**:
  1. Non-planar `CQUAD4`s are projected onto their mean plane and connected to their physical grid points via rigid links $\mathbf{w}_i = -h_i \mathbf{n}$ (exact rigid-body invariance).
  2. `ZOFFS` shifts the section ABD matrices from the mid-surface to the reference plane: $B' = B + z_0 A$, $D' = D + 2 z_0 B + z_0^2 A$, and is carried into **both** consistent and lumped (`COUPMASS <= 0`) shell mass matrices (along with `PCOMP` $Z_0$) so offset shell CG and rotary coupling remain exact.
- **Composites (`PCOMP` + `MAT8`) & `PSHELL` `MID2`**: Integrates ply-by-ply stiffness and through-thickness mass moments $(\mu_0, \mu_1, \mu_2)$ so unsymmetric laminates and `ZOFFS` couple translational and rotational inertia; `PSHELL` bending stress recovery uses `MID2` when specified.
- **Anisotropic shells (`MAT2`)**: $G$ is used as given for `MID1`, `MID2` and plies. It may have zero stiffness in some directions, but not negative. As `MID3`, `G11`, `G12` and `G22` are the transverse shear moduli $[\tau_{zx}, \tau_{yz}]$, and the other terms must be zero.
- **Laminate transverse shear**: `laminate_shear` takes the shear stress through the plies from equilibrium, $S_i(z) = \int_z Q_{ii} z\,dz$ about the neutral plane, and the stiffness from its energy, $F_{ij} = \int \frac{S_i S_j}{(EI)_i (EI)_j} (G^{-1})_{ij}\,dz$. Plies carry shear in series, so a soft core governs. A single material gives $\frac{5}{6} G t$.
- **Residual bending flexibility (`CQUAD4`)**: `q4_shear_stiffness` puts MacNeal's correction in series with the transverse shear, $(K_s^{-1} + Z)^{-1}$, on the four MITC4 tying modes. The average shear along each direction gets $L^2 / 12 D$ (on a rectangle). The difference between opposite edges, which carries twist, gets `TWIST_SHARE` = 0.025 of it, with the side across in place of $L$. One element then bends as a cantilever beam, and coarse meshes match MSC ([comparison](../../msc_sol103_comparison.md)).
- **Kirchhoff transverse-shear limit**: When `PSHELL` leaves `MID3` blank (or a `PCOMP` ply lacks `G1Z`/`G2Z`, or is of `MAT2`, which has no transverse shear moduli), the section is rigid in shear. `CQUAD4` keeps only the residual bending flexibility, and `CTRIA3` the thin limit of its stabilization. This prevents both shear locking on `CTRIA3` and round-off amplification on fine `CQUAD4` plates.

```rust
// rust/crates/nastran-elements/src/shell.rs, q4_shear_stiffness
if d_natural > 0.0 {
    z[dir] = 1.0 / (3.0 * area * d_natural);
    z[2 + dir] = 3.0 * TWIST_SHARE * side2(1 - dir) / side2(dir) * z[dir];
}
```

### 2.3 3D Isoparametric Solids (`CHEXA` 8/20, `CPENTA` 6/15, `CTETRA` 4/10)

Implemented in [`solid.rs`](../../../rust/crates/nastran-elements/src/solid.rs):

- **`CHEXA8` with QM6 incompatible modes**: Full $2\times 2\times 2$ Gauss integration augmented with 9 Taylor–Beresford–Wilson incompatible bubble modes ($1-\xi^2, 1-\eta^2, 1-\zeta^2$ per displacement component), evaluated with the centroid Jacobian $J_0$ and scaled by $\det(J_0)/\det(J)$ so the patch test passes on distorted meshes. The 9 massless internal modes are condensed at the element level (`k -= kua * kaa^{-1} * kua^T`) — giving accurate bending behavior with **zero hourglass modes**.
- **Anisotropic material (`MAT9`)**: The $6 \times 6$ matrix, in the order $xx, yy, zz, xy, yz, zx$, is turned from the axes of the `PSOLID` `CORDM` to Basic, $C = T^T C_{mat} T$. For a cylindrical or spherical `CORDM` this is done at every integration point. Stresses stay in Basic.
- **HRZ diagonal mass lumping (`COUPMASS <= 0`)**: On quadratic serendipity elements (`CHEXA20`, `CPENTA15`, `CTETRA10`), naive row-sum mass lumping produces **negative corner masses**, destroying positive semi-definiteness of $M_{gg}$! The Rust solver strictly uses **Hinton–Rock–Zienkiewicz (HRZ) diagonal scaling**, scaling the positive diagonal of the consistent mass matrix so total element mass is conserved exactly:

```rust
// rust/crates/nastran-elements/src/solid.rs
if coupmass > 0 {
    for a in 0..nn {
        for b in 0..nn {
            for q in 0..3 {
                m.set(3 * a + q, 3 * b + q, mc.at(a, b));
            }
        }
    }
} else {
    // HRZ: scale consistent diagonal to the total mass (always >= 0, never negative corners!).
    let total: f64 = mc.data.iter().sum();
    let diag: f64 = (0..nn).map(|a| mc.at(a, a)).sum();
    for a in 0..nn {
        let ma = if diag > 0.0 { total * mc.at(a, a) / diag } else { 0.0 };
        for q in 0..3 {
            m.set(3 * a + q, 3 * a + q, ma);
        }
    }
}
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 2 Handles It |
| :--- | :--- | :--- |
| **Inverted or distorted solid elements ($\det J \le 0$)** | Produces negative stiffness eigenvalues or `NaN` during inversion, while rejecting mildly distorted corners that still have positive interior Jacobians breaks valid curved meshes. | `check_jacobians` rejects any element with $\det J \le 10^{-12} \cdot \text{scale}^3$ at **any stiffness integration point, mass integration point, or stress centroid** (`USER FATAL MESSAGE 2101 (EMG)`), while a non-positive Jacobian at a corner node emits a non-fatal warning in `solid_quality_warnings`. |
| **Misplaced mid-side nodes on quadratic solids (`CHEXA20`/`CTETRA10`/`CPENTA15`)** | Excessive distortion degrades accuracy or causes singular Jacobians near quarter-points. | `element_quality_warnings` (`solid_quality_warnings`) emits non-fatal diagnostics whenever mid-side nodes deviate significantly from edge midpoints. |
| **Negative corner masses in quadratic solid lumping** | Row-sum lumping gives negative nodal masses on `CHEXA20`/`CTETRA10`, making $M_{aa}$ indefinite and breaking Lanczos / Sturm inertia. | Uses **HRZ diagonal scaling** (`solid_mass`), which is strictly non-negative and conserves exact translational mass. |
| **`CBAR`/`CBEAM` zero length, underflowing $L^3$, or collinear orientation vector $\mathbf{v}$** | Division by zero or singular local frame `[ex, ey, ez]`. | `cbar_frame` checks `!l.is_finite() \|\| l <= 0.0`, `!l3.is_finite() \|\| l3 <= 0.0`, `v_norm <= 0.0`, and `ez_norm <= 1e-6 * v_norm`, returning `FATAL 2101 (EMG)`. |
| **Unsymmetric `PBAR`/`PBEAM` with invalid $I_{12}$ ($I_1 I_2 < I_{12}^2$)** | Indefinite bending stiffness tensor $D$ gives spurious negative eigenvalues. | `coupled_bending` explicitly checks `i1 >= 0 && i2 >= 0 && i1 * i2 >= i12 * i12` before inverting the $2\times 2$ Timoshenko block. |
| **Pin flags `PA`/`PB` creating an internal mechanism** | Releasing both ends in torsion or creating a hinge chain produces a singular released sub-block $K_{dd}$. | `condensation_transform` detects singular released blocks and aborts with `FATAL 2101 (EMG)`; releasing a DOF that already has zero stiffness (e.g. $J = 0$) is cleanly ignored. |
| **Incompressible solid (`nu >= 0.5`) or invalid `MAT8` (`1 - nu12*nu21 <= 0`)** | Division by zero or negative Lamé bulk modulus in $C_{\text{iso}}$ / $Q$. | Rejected with `FATAL 2101 (EMG)` inside `solid_local` and `shell_mat`. |
| **Anisotropic solid (`MAT9`) with a blank `CORDM`** | Codes disagree on the default axes: Altair OptiStruct documents the basic system, Autodesk Nastran the element system. | Uses the basic system and warns (`element_quality_warnings`). `CORDM = -1` (element system) is rejected as not implemented. The MSC default was not checked in its guide. |
| **`MAT9` that is not positive definite** | Negative or singular stiffness. | Rejected with `FATAL 2101 (EMG)`. |
| **Shells with variable corner thicknesses** | Silently dropping corner thicknesses or failing on `PCOMP` where corner thickness doesn't apply. | `PSHELL` averages corner thicknesses and emits a warning (`element_quality_warnings`); `PCOMP` ignores corner thicknesses with an explicit warning. |
| **Duplicate element IDs** (a `CONM2` or rigid element may share one with an element of another kind, as in MSC) | Corrupts element force/stress maps and nondeterministic assembly order. | `collect_elements` rejects a collision within each of the three kinds as `FATAL 2101 (IFP)`. Only structural elements have forces and stresses, so the maps stay unambiguous. |

---

**Navigation:** [← Step 1: Input & USET](./step01_input_and_uset.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 3 — Assembly & GPWG →](./step03_assembly_and_gpwg.md) | [Python Reference](../python/step02_element_matrices.md)
