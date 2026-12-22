# Step 4: Multi-Point Constraint (MPC) Elimination

**NASTRAN DMAP Modules:** `MCE1` (MPC Equation Solver), `MCE2` (MPC Matrix Reduction)  
**DOF Transformation:** `g`-set $\rightarrow$ `n`-set (`g = m ∪ n`)  
**Matrices Produced:** `RG` ($R_{mg}$), `GM` ($G_m$), `KNN` ($K_{nn}$), `MNN` ($M_{nn}$)  
**Implementation:** [`step4_eliminate_mpcs`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Multi-Point Constraints (`MPC` cards, or rigid elements `RBE2`/`RBE3` which NASTRAN internally converts into MPCs) enforce linear algebraic relationships between multiple DOFs:

$$R_{mg} u_g = 0$$

Partitioning $u_g$ into the dependent **`m`-set** (first term of each MPC equation) and independent **`n`-set** (all remaining DOFs):

$$R_{mm} u_m + R_{mn} u_n = 0$$

### 1.1 Solving for the MPC Transformation Matrix (`MCE1`)
Because $R_{mm}$ is square ($n_m \times n_m$) and nonsingular for a valid set of independent MPCs, `MCE1` factors $R_{mm}$ via LU decomposition with partial pivoting (`scipy.linalg.lu_factor` / `lu_solve`) and solves for $G_m$:

$$u_m = G_m u_n, \qquad G_m = -R_{mm}^{-1} R_{mn}$$

Notice this works seamlessly even for **chained / coupled MPCs** (where the dependent DOF of MPC #1 appears as an independent term in MPC #2), because $R_{mm}$ is solved as a full coupled linear system rather than row-by-row!

### 1.2 Symmetric Congruence Reduction (`MCE2`)
The full `g`-set displacement is now parameterized purely by $u_n$:

$$u_g = \begin{bmatrix} u_n \\ u_m \end{bmatrix} = \begin{bmatrix} I_n \\ G_m \end{bmatrix} u_n = T_{gn} u_n$$

Substituting into potential energy $\frac{1}{2} u_g^T K_{gg} u_g$ and kinetic energy $\frac{1}{2} \dot{u}_g^T M_{gg} \dot{u}_g$ yields the reduced `n`-set stiffness and mass matrices:

$$K_{nn} = \bar{K}_{nn} + K_{nm} G_m + G_m^T K_{mn} + G_m^T K_{mm} G_m$$
$$M_{nn} = \bar{M}_{nn} + M_{nm} G_m + G_m^T M_{mn} + G_m^T M_{mm} G_m$$

Because this is an exact congruence transformation ($T_{gn}^T K_{gg} T_{gn}$), **symmetry and positive semi-definiteness are strictly preserved**, and no approximation is introduced!

```python
K_nn = symmetrize(K_nn_bar + K_nm @ G_m + G_m.T @ K_mn + G_m.T @ K_mm @ G_m)
M_nn = symmetrize(M_nn_bar + M_nm @ G_m + G_m.T @ M_mn + G_m.T @ M_mm @ G_m)
```

---

## 2. Checks Performed & Why Each One Matters

### Check 4.1 — Row Normalization Before Singularity & Conditioning Check (Scale Invariance!)
- **Why (Round 5 M1):** Every homogeneous MPC equation $\sum_k c_k u_k = 0$ represents the exact same geometric constraint if multiplied by any nonzero scalar $\alpha$.
  - Without row normalization, two completely independent equations (`1e6 * u_1 + 1e6 * u_2 = 0` and `1e-6 * u_3 - 1e-6 * u_4 = 0`) give `cond(R_mm) = 1e12` and trigger a false singular-matrix error!
  - Similarly, using an absolute pivot floor like `max(max(u_diag), 1.0)` falsely rejects a single valid MPC written with tiny coefficients `1e-13`.
- **Fix:** Normalize every row of $R_{mg}$ by its largest $|c_k|$ *before* partitioning $[R_{mm}, R_{mn}]$ and running LU. Row scaling cancels out identically in $G_m = -R_{mm}^{-1} R_{mn}$ while making LU pivoting and condition checks 100% scale-invariant:

```python
# MCE1: Row-normalize homogeneous MPC equations for scale-invariance, partition R_mg = [R_mm, R_mn],
# and solve R_mm G_m = -R_mn via SciPy LU (row scaling leaves G_m mathematically identical!)
row_scales = np.max(np.abs(R_mg), axis=1)
if np.any(row_scales <= 0.0):
    raise ValueError(
        "USER FATAL MESSAGE 2101 (MCE1): An MPC equation has all zero coefficients."
    )
R_mg_norm = R_mg / row_scales[:, np.newaxis]
R_mm = R_mg_norm[:, uset.m_set]
R_mn = R_mg_norm[:, uset.n_set]
lu_mat, piv = la.lu_factor(R_mm)
u_diag = np.abs(np.diag(lu_mat))
u_max = float(np.max(u_diag)) if u_diag.size > 0 else 0.0
if u_max <= 0.0 or np.any(u_diag <= 1e-12 * u_max) or float(np.linalg.cond(R_mm)) > 1e12:
    raise ValueError(
        "USER FATAL MESSAGE 2101 (MCE1): MPC dependent coefficient matrix R_mm is singular "
        "or linearly dependent — check for redundant or conflicting MPC equations."
    )
G_m = la.lu_solve((lu_mat, piv), -R_mn)
```

### Check 4.2 — Redundant / Cyclic MPC Detection (`USER FATAL MESSAGE 2101`)
- **Why (Round 1 M5):** Two equations like `u(G2:T1) + u(G1:T1) = 0` (dependent `G2:T1`) and `u(G1:T1) + u(G2:T1) = 0` (dependent `G1:T1`) pass Step 1's distinct-dependent-DOF check, yet produce a singular $2\times 2$ matrix $R_{mm} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}$. Without checking LU pivots and `cond(R_mm)`, `lu_solve` produces `Inf`/`NaN` that crashes far downstream inside Step 8! Catching it immediately in `MCE1` reports the exact NASTRAN `USER FATAL MESSAGE 2101 (MCE1)`.

---

## 3. Edge Cases Covered

| Edge Case | Physical/Numerical Consequence | How Step 4 Handles It |
|---|---|---|
| **No MPCs (`nm == 0`)** | Fast path with `n`-set = `g`-set | Returns `K_nn = K_gg.copy()`, `M_nn = M_gg.copy()`, empty `R_mg`/`G_m`. |
| **Chained MPCs (`u_3 = u_2`, `u_2 = u_1`)** | $R_{mm}$ is non-diagonal triangular/coupled | Full LU solve `lu_solve((lu_mat, piv), -R_mn)` resolves arbitrary chains to $10^{-16}$. |
| **Wildly different row scales (`1e6` & `1e-6`, or `1e-13`)** | Unscaled `cond(R_mm)` falsely flags singularity | Row-normalized $R_{mg}$ makes `cond(R_mm) = O(1)` and keeps $G_m$ exact. |
| **Single-term MPC (`c * u_m = 0`)** | Equivalent to locking $u_m = 0$ via MPC | $R_{mn} = 0 \implies G_m = 0$; $u_m$ is eliminated identically to zero. |
| **MPC blocking a rigid-body mode (Case 3)** | `u_x2 + u_x1 = 0` forbids rigid axial translation while allowing antisymmetric axial stretch | Naturally removes the axial rigid-body mode while preserving the exact axial stretch frequency ($1304.68\text{ Hz}$). |

---

**Navigation:** [← Step 3: Assembly & GPWG](./step03_assembly_and_gpwg.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 5 — GPSP & SPC Elimination →](./step05_gpsp_and_spc.md)
