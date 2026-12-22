# Step 3: Global Matrix Assembly & Grid Point Weight Generator

**NASTRAN DMAP Modules:** `EMA` (Element Matrix Assembler), `GPWG` (Grid Point Weight Generator)  
**DOF Set:** `g`-set ($n_g \times n_g$)  
**Matrices Produced:** `KGG` ($K_{gg}$), `MGG` ($M_{gg}$), `D_g` ($n_g \times 6$), `M0` ($6 \times 6$), `I_CG` ($3 \times 3$)  
**Implementation:** [`step3_assemble_global_and_gpwg`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

### 1.1 Global Matrix Assembly (`EMA`)
Every element's global stiffness $k_e^{\text{global}}$ and mass $m_e^{\text{global}}$ from Step 2 are scatter-added into the global $n_g \times n_g$ matrices using the element's `g`-set DOF connectivity indices:

$$K_{gg} = \sum_{e} L_e^T \, k_e^{\text{global}} \, L_e, \qquad M_{gg} = w_m \sum_{e} L_e^T \, m_e^{\text{global}} \, L_e$$

where $w_m = \text{PARAM,WTMASS}$ converts input weight units into consistent mass units (e.g. $w_m = 1/386.09$ when modeling in $\text{lbf}$-$\text{in}$-$\text{s}$, or $w_m = 1.0$ in SI $\text{N}$-$\text{m}$-$\text{kg}$-$\text{s}$).

```python
for rec in elements:
    idx = np.ix_(rec.dof_indices, rec.dof_indices)
    K_gg[idx] += rec.k_global
    M_gg[idx] += model.wtmass * rec.m_global

K_gg = symmetrize(K_gg)
M_gg = symmetrize(M_gg)
```

### 1.2 Rigid-Body Transformation Matrix ($D_g$) & `GPWG`
To verify total model mass, center of gravity (CG), and principal inertias *before* any constraints or eigensolvers run, `GPWG` constructs the $n_g \times 6$ **Rigid-Body Transformation Matrix** $D_g$ about reference point $\mathbf{x}_{\text{ref}}$ (selected by `PARAM,GRDPNT`).

For each grid $i$ at lever arm $\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_{\text{ref}}$, small rigid-body kinematics $\mathbf{u}_i = \mathbf{u}_{\text{ref}} + \boldsymbol{\theta}_{\text{ref}} \times \mathbf{r}_i$ gives the $6 \times 6$ block:

$$D_{g,i} = \begin{bmatrix} I_3 & -[\mathbf{r}_i]_\times \\ 0 & I_3 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 & 0 & r_z & -r_y \\ 0 & 1 & 0 & -r_z & 0 & r_x \\ 0 & 0 & 1 & r_y & -r_x & 0 \\ 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 & 1 \end{bmatrix}$$

> **Physical intuition (why `-1` appears in $D_g$):** For a beam along $+x$ ($r_x = L > 0$), rotating $+1\text{ rad}$ about $+y$ (`R2`) curls $+x$ into $-z$ by the right-hand rule ($\hat{\mathbf{j}} \times \hat{\mathbf{i}} = -\hat{\mathbf{k}}$), producing $D_g[\text{T3}, \text{R2}] = -L$, while rotating about $+z$ (`R3`) moves $+x$ into $+y$ ($+L$).

Next, `GPWG` condenses the **input-unit** mass/weight matrix $M_{\text{GPWG}} = M_{gg} / w_m$ onto the 6 rigid-body modes:

$$M_0 = \frac{1}{w_m} D_g^T M_{gg} D_g = \begin{bmatrix} m I_3 & -m [\mathbf{r}_{\text{CG}}]_\times \\ +m [\mathbf{r}_{\text{CG}}]_\times & I_{\text{ref}} \end{bmatrix}$$

From the upper-right $3 \times 3$ static-moment block $-m[\mathbf{r}_{\text{CG}}]_\times$:
- $M_0[1, 5] = m \, c_x$, $\; M_0[2, 3] = m \, c_y$, $\; M_0[0, 4] = m \, c_z$
- $\mathbf{x}_{\text{CG}} = \mathbf{x}_{\text{ref}} + \mathbf{r}_{\text{CG}}$

Finally, the parallel-axis theorem shifts the $3 \times 3$ rotational inertia block from $\mathbf{x}_{\text{ref}}$ to the CG, and `scipy.linalg.eigvalsh` extracts the three principal inertias:

$$I_{\text{CG}} = M_{0,rr} - m \, [\mathbf{r}_{\text{CG}}]_\times^T [\mathbf{r}_{\text{CG}}]_\times$$

```python
# MSC Nastran GPWG reports weight/mass in original input units (dividing out PARAM,WTMASS)
M_gpwg = M_gg / model.wtmass
M0 = symmetrize(D_g.T @ M_gpwg @ D_g)
total_mass = float(np.trace(M0[:3, :3]) / 3.0)

if total_mass > 1e-15:
    r_cg = np.array([M0[1, 5], M0[2, 3], M0[0, 4]], dtype=float) / total_mass
    cg = ref + r_cg
else:
    r_cg = np.zeros(3, dtype=float)
    cg = ref.copy()

rx_cg = skew3(r_cg)
I_cg = symmetrize(M0[3:, 3:] - total_mass * (rx_cg.T @ rx_cg))
principal_inertias = la.eigvalsh(I_cg)
```

---

## 2. Checks Performed & Why Each One Matters

### Check 3.1 — `PARAM,GRDPNT` Validation (`0`, `-1`, or Existing Grid ID)
- **Why (Round 1 M4):** If a user sets `GRDPNT = 99` on a 2-grid beam, a naive lookup `next(g for g in grids if g.gid == 99)` crashes with an unhandled `StopIteration`. Validating `GRDPNT` explicitly raises `USER FATAL MESSAGE (GPWG)` for invalid IDs while supporting MSC NASTRAN's `GRDPNT = 0` (basic origin) and `GRDPNT = -1` (suppress GPWG output in `.f06`, while still computing `D_g` about the origin for Step 11 `MEFFMASS` and Step 8 rigid-body kinematics).

```python
if model.grdpnt in (0, -1):
    ref = np.zeros(3, dtype=float)
else:
    grid_match = next((g.xyz for g in model.grids if g.gid == model.grdpnt), None)
    if grid_match is None:
        raise ValueError(
            f"USER FATAL MESSAGE (GPWG): PARAM,GRDPNT={model.grdpnt} does not match any GRID ID (use 0 for basic origin)."
        )
    ref = np.asarray(grid_match, dtype=float)
```

### Check 3.2 — Dividing Out `PARAM,WTMASS` for `GPWG` & Dynamic Unit Labels
- **Why (Round 1 M4 & Round 3 M4):** In MSC NASTRAN, `MGG` is scaled by `WTMASS` (mass units), whereas `GPWG` intentionally divides out `WTMASS` so engineers can check total model **weight** in their input units (e.g. `10.0 lbf` when `WTMASS = 1/386.09`). Meanwhile, `server.py` switches Step 3's unit label from `"kg"` to `"input units"` whenever `|wtmass - 1.0| >= 1e-12` so weight is never mislabeled as `"kg"`.

### Check 3.3 — Zero-Mass Guard Before CG Division
- **Why:** If a model temporarily has `total_mass <= 1e-15`, dividing the static moment by `total_mass` would produce `NaN`/`Inf` in `cg` and `I_cg`. Falling back to `r_cg = 0` keeps GPWG finite (Step 8 will then properly raise the zero-mass fatal error).

---

## 3. Edge Cases Covered

| Edge Case | What Happens | How Step 3 Handles It |
|---|---|---|
| **Non-zero `GRDPNT` (e.g. `GRDPNT = 2`)** | Reference point moves to Grid 2; `M0` changes, but `total_mass`, `cg`, and `I_cg` must be invariant! | Subtracting `ref = grid_2.xyz` shifts `M0` properly; parallel-axis reduction back to CG recovers identical `cg` and `I_cg` to $10^{-16}$. |
| **Offset `CONM2` with asymmetric inertias** | `M_gg` has off-diagonal translational-rotational coupling | `D_g.T @ M_gpwg @ D_g` automatically includes both the `CONM2` offset and element lever arms via matrix congruence. |
| **Downstream reuse of `D_g`** | Needed in both Step 8 and Step 11 | Passed into Step 8 (`D_a = D_g[a_global]`) for kinematic rigid-body verification (Round 5 M2) and into Step 11 for modal participation factors $\Gamma = \Phi_g^T M_{gg} D_g$. |

---

**Navigation:** [← Step 2: Element Matrices](./step02_element_matrices.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 4 — MPC Elimination →](./step04_mpc_elimination.md)
