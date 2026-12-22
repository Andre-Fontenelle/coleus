# Step 2: Element Stiffness & Mass Matrix Generation

**NASTRAN DMAP Module:** `EMG` (Element Matrix Generator)  
**Outputs:** Local & global element stiffness (`KELM`: $k_e^{\text{local}}, k_e^{\text{global}}$), mass (`MELM`: $m_e^{\text{local}}, m_e^{\text{global}}$), and coordinate transformations $T_e$  
**Implementation:** [`step2_generate_element_matrices`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

In `EMG`, NASTRAN loops over every finite element in the model (`CBAR`, `CONM2`, etc.) and builds its individual stiffness matrix $k_e$ and mass matrix $m_e$ in the element's local coordinate frame, then rotates them into the global Basic Coordinate System via the orthogonal transformation $T_e$:

$$k_e^{\text{global}} = T_e^T \, k_e^{\text{local}} \, T_e, \qquad m_e^{\text{global}} = T_e^T \, m_e^{\text{local}} \, T_e$$

### 1.1 `CBAR` Local Coordinate Frame & Transformation ($T_e$)
A 3D beam connecting Grid A ($\mathbf{x}_a$) to Grid B ($\mathbf{x}_b$) defines its axial unit vector $\mathbf{e}_x = (\mathbf{x}_b - \mathbf{x}_a) / L$. To orient the cross-section's bending planes (`Iz = I1` in local $xy$, `Iy = I2` in local $xz$), NASTRAN uses the user-supplied orientation vector $\mathbf{v}$:

$$\mathbf{e}_z = \frac{\mathbf{e}_x \times \mathbf{v}}{\|\mathbf{e}_x \times \mathbf{v}\|}, \qquad \mathbf{e}_y = \mathbf{e}_z \times \mathbf{e}_x, \qquad R_e = \begin{bmatrix} \mathbf{e}_x^T \\ \mathbf{e}_y^T \\ \mathbf{e}_z^T \end{bmatrix}$$

Because each node has 3 translations and 3 rotations, the $12 \times 12$ element rotation matrix is block-diagonal: $T_e = \operatorname{blkdiag}(R_e, R_e, R_e, R_e)$.

### 1.2 `CBAR` Local Stiffness Matrix ($12 \times 12$)
Euler–Bernoulli beam theory decouples the 12 local DOFs `[ux1, uy1, uz1, rx1, ry1, rz1, ux2, uy2, uz2, rx2, ry2, rz2]` into 4 independent sub-blocks:
- **Axial** `(0, 6)`: $\frac{EA}{L}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$
- **Torsion** `(3, 9)`: $\frac{GJ}{L}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$ with $G = \frac{E}{2(1+\nu)}$
- **Bending in local $xy$-plane** `(1, 5, 7, 11)` using right-hand rule $\theta_z = +\frac{du_y}{dx}$
- **Bending in local $xz$-plane** `(2, 4, 8, 10)` using right-hand rule $\theta_y = -\frac{du_z}{dx}$ (**note the sign flip on the $6L$ off-diagonal terms!**)

```python
# Bending in local xy-plane: [uy1=1, rz1=5, uy2=7, rz2=11], theta_z = +du_y/dx
xy = [1, 5, 7, 11]
k[np.ix_(xy, xy)] = (E * Iz / L**3) * np.array([
    [ 12.0,    6.0 * L,  -12.0,    6.0 * L],
    [  6.0 * L, 4.0 * L**2, -6.0 * L, 2.0 * L**2],
    [-12.0,   -6.0 * L,   12.0,   -6.0 * L],
    [  6.0 * L, 2.0 * L**2, -6.0 * L, 4.0 * L**2],
])

# Bending in local xz-plane: [uz1=2, ry1=4, uz2=8, ry2=10], theta_y = -du_z/dx
xz = [2, 4, 8, 10]
k[np.ix_(xz, xz)] = (E * Iy / L**3) * np.array([
    [ 12.0,   -6.0 * L,  -12.0,   -6.0 * L],
    [ -6.0 * L, 4.0 * L**2,  6.0 * L, 2.0 * L**2],
    [-12.0,    6.0 * L,   12.0,    6.0 * L],
    [ -6.0 * L, 2.0 * L**2,  6.0 * L, 4.0 * L**2],
])
```

### 1.3 `CBAR` Local Mass Matrix: Lumped vs. Consistent (`PARAM,COUPMASS`)
- **Lumped mass (`PARAM,COUPMASS <= 0`, MSC NASTRAN default `-1`):** Places $\frac{1}{2}\rho A L$ on each end's 3 translational DOFs `(0,1,2, 6,7,8)` and **zero** on rotational DOFs. The resulting mass matrix is diagonal and positive **semi-definite**.
- **Consistent / coupled mass (`PARAM,COUPMASS > 0`, e.g. `+1`):** Integrates $\int_0^L \rho A N(x)^T N(x)\,dx$ using exact linear axial/torsion and cubic Hermite bending shape functions, plus torsional rotary inertia $\rho (I_y + I_z) L / 6 \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ (CBEAM-style, ensuring strictly positive-definite mass on every DOF when $\rho > 0$).

```python
if coupmass <= 0:
    # NASTRAN default lumped mass (PARAM,COUPMASS <= 0): half beam mass on each node's translational DOFs
    for idx in (0, 1, 2, 6, 7, 8):
        m[idx, idx] = 0.5 * total_mass
    return m
```

### 1.4 `CONM2` Concentrated Rigid-Body Mass Matrix ($6 \times 6$)
A `CONM2` attaches mass $m$, inertia tensor $I_{\text{CG}}$ (with NASTRAN's negative off-diagonal product-of-inertia convention $I_{ij} = -\int x_i x_j\,dm$), and CG offset vector $\mathbf{r} = (x_1, x_2, x_3)$ from its grid point. From rigid-body kinetic energy $T = \frac{1}{2} m \|\dot{\mathbf{u}} + \boldsymbol{\omega} \times \mathbf{r}\|^2 + \frac{1}{2}\boldsymbol{\omega}^T I_{\text{CG}} \boldsymbol{\omega}$ using the skew-symmetric cross-product matrix $[\mathbf{r}]_\times$:

$$M_{\text{CONM2}} = \begin{bmatrix} m I_3 & -m [\mathbf{r}]_\times \\ +m [\mathbf{r}]_\times & I_{\text{CG}} + m [\mathbf{r}]_\times^T [\mathbf{r}]_\times \end{bmatrix}$$

```python
def _conm2_mass_matrix(cm: Conm2) -> np.ndarray:
    m = cm.m
    rx = skew3(np.asarray(cm.offset, dtype=float))
    I_cg = np.array([
        [ cm.Ixx, -cm.Iyx, -cm.Izx],
        [-cm.Iyx,  cm.Iyy, -cm.Izy],
        [-cm.Izx, -cm.Izy,  cm.Izz],
    ], dtype=float)
    M = np.zeros((6, 6), dtype=float)
    M[:3, :3] = m * np.eye(3)
    M[:3, 3:] = -m * rx
    M[3:, :3] = m * rx
    M[3:, 3:] = I_cg + m * (rx.T @ rx)
    return M
```

---

## 2. Checks Performed & Why Each One Matters

### Check 2.1 — Scale-Invariant Collinearity Check on Orientation Vector $\mathbf{v}$
- **Why:** If $\mathbf{v}$ is zero or parallel to the beam axis $\mathbf{e}_x$, then $\mathbf{e}_x \times \mathbf{v} = \mathbf{0}$ and the cross-section plane is undefined.
- **Subtle trap (Round 4 Low 2):** Comparing $\|\mathbf{e}_x \times \mathbf{v}\| \le 10^{-12}$ *without* dividing by $\|\mathbf{v}\|$ falsely rejects a perfectly perpendicular tiny vector `(0, 1e-13, 0)` while accepting an almost-collinear giant vector `(1e9, 1e-4, 0)` (only $10^{-13}\text{ rad}$ off the beam axis!). Comparing against `1e-6 * v_norm` checks the actual angle $\sin\theta \le 10^{-6}$ regardless of vector length:

```python
v_arr = np.asarray(v_vec, dtype=float)
v_norm = float(np.linalg.norm(v_arr))
if v_norm <= 0.0:
    raise ValueError("CBAR orientation vector v must be non-zero.")
ez_raw = np.cross(ex, v_arr)
ez_norm = float(np.linalg.norm(ez_raw))
if ez_norm <= 1e-6 * v_norm:
    raise ValueError("CBAR orientation vector v is collinear with beam axis.")
```

### Check 2.2 — Element Length $L^3$ Underflow & Shear Modulus $G$ Guard
- **Why (Round 2 M1):** Computing `E * Iz / L**3` on an ultra-short beam (`L = 1e-120`) causes `L**3` to underflow to `0.0` in IEEE-754 double precision, raising a raw `ZeroDivisionError`. Similarly, `Mat1.G = E / (2*(1 + nu))` divides by zero at `nu = -1.0`. Both are guarded explicitly with clear `ValueError` messages.

```python
L3 = L**3
if not np.isfinite(L3) or L3 <= 0.0:
    raise ValueError(f"Invalid CBAR element length L={L}: L^3 underflowed or is non-positive.")
```

### Check 2.3 — Exact Symmetry Enforcement After Rotation
- **Why:** Floating-point rounding in `T_e.T @ k_loc @ T_e` can introduce $O(10^{-16})$ asymmetry. Wrapping in `symmetrize(A) = 0.5 * (A + A.T)` guarantees every downstream symmetric eigensolver and `LDL^T` factorization sees exact symmetry.

### Check 2.4 — Consistent Rectangular Torsion Formula ($J$)
- **Why (Round 1 L1):** Both `sol103_beam.py` and `server.py` share `rectangular_torsion_J(b, h)` using Roark's symmetric Saint-Venant formula $J = a b^3 \left(\frac{1}{3} - 0.21\frac{b}{a}\left(1 - \frac{(b/a)^4}{12}\right)\right)$ ($a = \max(b,h),\, b = \min(b,h)$), so swapping $b \leftrightarrow h$ gives the exact same $J$ and CLI/server torsion frequencies match identically.

---

## 3. Edge Cases Covered

| Edge Case | Physical/Numerical Consequence | How Step 2 Handles It |
|---|---|---|
| **`PARAM,COUPMASS = 0`** | MSC NASTRAN treats `<= 0` as lumped mass, `> 0` as consistent | Checked via `if coupmass <= 0:` (Round 5 M6). |
| **Sign convention in `xz` bending** | Wrong sign on `-6L` breaks rigid-body rotation equilibrium ($K D_g \ne 0$) | Exact $\theta_y = -du_z/dx$ signs verified by $\|K_{gg} D_g\| / \|K_{gg}\| \sim 10^{-17}$ on arbitrary 3D rotated beams. |
| **Offset `CONM2` with products of inertia** | Wrong off-diagonal signs make $M$ asymmetric or non-PSD | Matches analytical kinetic energy $T$ identically; verified symmetric and PD. |
| **Zero density ($\rho = 0$)** | Massless beam connecting concentrated `CONM2` end masses (Cases 1–3) | `_cbar_local_mass` returns an exact zero $12 \times 12$ matrix immediately. |

---

## FAQ

### Q: For a simple beam, what is the difference in natural frequencies and mode shapes between `PARAM,COUPMASS,-1` (lumped) and `PARAM,COUPMASS,+1` (consistent)?

For a uniform cantilever beam ($L = 1.0\text{ m}$, $b = 40\text{ mm}$, $h = 20\text{ mm}$, steel $E = 210\text{ GPa}$, $\nu = 0.3$, $\rho = 7850\text{ kg/m}^3$, no `CONM2` end masses), here is how both formulations compare against the **exact continuous Euler–Bernoulli beam** solution across mesh refinement:

| Mesh ($N_{\text{elem}}$) | Formulation | 1st $xz$-Bend (Exact: `16.71 Hz`) | 2nd $xz$-Bend (Exact: `104.72 Hz`) | 3rd $xz$-Bend (Exact: `293.22 Hz`) | 1st Torsion (Exact: `594.3 Hz`) | Total Dynamic Modes | Mode-Shape MAC (Lumped vs. Consistent, Modes 1–3) |
|---:|---|---:|---:|---:|---:|---:|---|
| **2** | `COUPMASS = -1` (Lumped) | `15.00 Hz` (-10.2%) | `77.27 Hz` (-26.2%) | *(none)* | *(none)* | **6** | `0.9999`, `0.872` |
| **2** | `COUPMASS = +1` (Consistent) | `16.72 Hz` (+0.06%) | `105.61 Hz` (+0.85%) | `357.19 Hz` (+21.8%) | `609.7 Hz` (+2.6%) | **12** | — |
| **4** | `COUPMASS = -1` (Lumped) | `16.24 Hz` (-2.8%) | `95.48 Hz` (-8.8%) | `252.85 Hz` (-13.8%) | *(none)* | **12** | `1.0000`, `0.987`, `0.908` |
| **4** | `COUPMASS = +1` (Consistent) | `16.71 Hz` (+0.00%) | `104.84 Hz` (+0.11%) | `295.49 Hz` (+0.77%) | `598.2 Hz` (+0.66%) | **24** | — |
| **12** | `COUPMASS = -1` (Lumped) | `16.66 Hz` (-0.30%) | `103.58 Hz` (-1.09%) | `287.99 Hz` (-1.78%) | *(none)* | **36** | `1.0000`, `0.9998`, `0.9984` |
| **12** | `COUPMASS = +1` (Consistent) | `16.71 Hz` (+0.00%) | `104.72 Hz` (+0.00%) | `293.26 Hz` (+0.01%) | `594.8 Hz` (+0.08%) | **72** | — |

#### 1. Differences in Natural Frequencies
- **Direction of convergence (Upper vs. Lower Bound):**
  - **`COUPMASS = +1` (Consistent)** uses the exact same cubic Hermite displacement shape functions for kinetic energy as for strain energy. By the **Rayleigh–Ritz theorem**, its frequencies are guaranteed to converge **from above** (slightly stiff upper bound) and converge much faster ($O(h^4)$) on coarse meshes — already hitting **+0.06%** on Mode 1 with just 2 elements!
  - **`COUPMASS = -1` (Lumped)** concentrates half of each element's mass at each end node. Because pushing mass outward toward the ends overestimates kinetic energy for bending deflections (and omits off-diagonal inertial coupling), lumped mass typically converges **from below** (underestimating frequencies, e.g. `-8.8%` on the 2nd bending mode with 4 elements) and needs a finer mesh to match the same accuracy.
- **Mesh refinement:** For bending and axial modes, **both formulations converge to the exact same analytical frequencies** as you increase the number of elements (by $N = 12$, both are within `< 1.8%` even on the 3rd bending mode).

#### 2. Differences in Mode Shapes & Active Dynamic Modes
- **Bending & axial mode shapes:** On coarse meshes ($N = 2$–$4$), higher bending modes show mild shape distortion under lumped mass (MAC `0.87`–`0.91` on the highest resolved mode), while Mode 1 is already almost identical (`MAC > 0.9998`). By $N = 12$, all low-order bending and axial mode shapes are virtually indistinguishable (`MAC > 0.998`).
- **Missing rotational / torsional modes under `COUPMASS = -1`:** Because lumped `CBAR` mass puts **zero inertia on `R1, R2, R3`**, a beam without `CONM2` rotary inertia has **half as many dynamic modes** (`12` vs `24` at $N=4$) and **zero torsional vibration modes**! On a *free-free* beam with no `CONM2` rotary inertia, `COUPMASS = -1` even creates a **massless torsional mechanism** (`USER FATAL MESSAGE 9137` in Step 8), whereas `COUPMASS = +1` carries distributed torsional inertia $\rho(I_y + I_z)L/6$ and captures every torsional mode cleanly (`594.8 Hz` vs. exact `594.3 Hz`).

#### 3. Visual Comparison (4-Element Cantilever, 2nd $xz$-Bending Mode & Step 2 `MELM`)

**`PARAM,COUPMASS,-1` (Lumped Mass):** Mode 3 drops to `95.48 Hz` (-8.8% below exact `104.72 Hz`), and `MELM` has only 6 diagonal translational entries (`nnz = 6`, all zeros on `R1–R3`):

![Lumped mass Mode 3 and MELM matrix](../../images/step02_coupmass_lumped.png)

**`PARAM,COUPMASS,+1` (Consistent Mass):** Mode 3 lands at `104.84 Hz` (+0.11% of exact `104.72 Hz`), and `MELM` has all 40 coupled Hermite translational/rotational and torsional inertia terms (`nnz = 40`):

![Consistent mass Mode 3 and MELM matrix](../../images/step02_coupmass_consistent.png)

---

**Navigation:** [← Step 1: Input & USET](./step01_input_and_uset.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 3 — Assembly & GPWG →](./step03_assembly_and_gpwg.md)
