# Technical Review of NASTRAN SOL 103 (Normal Modes Analysis)

This document provides a comprehensive technical review of how **NASTRAN** (MSC Nastran / Simcenter Nastran) executes **SOL 103 (Real Eigenvalue / Normal Modes Analysis)**. It details the governing mathematics, the complete degree-of-freedom (DOF) set reduction pipeline, every intermediate matrix and DMAP module involved, and the numerical algorithms employed from raw bulk data input to final `.f06` output.

Each section is numbered (**Step 1** through **Step 12**) to correspond directly to the production Rust solver in [`rust/`](../rust/) and the accompanying Python reference implementation [`sol103_beam.py`](../sol103_beam.py).

### Step-by-Step Deep-Dive Guides (Checks, Edge Cases & Code Excerpts)
For an in-depth walkthrough of every numerical check, failure mode, edge case, and verbatim code excerpt, see the per-step guides for the **production Rust solver** in [`steps/rust/`](steps/rust/) (and the legacy educational Python reference guides in [`steps/python/`](steps/python/)):

| Step | Production Rust Guide | Python Reference Guide | DMAP Modules |
|---:|---|---|---|
| 1 | [Step 1 — Input Processing, Geometry, Rigid Expansion & USET](steps/rust/step01_input_and_uset.md) | [Python](steps/python/step01_input_and_uset.md) | `IFP`, `GP1`–`GP4`, `TA1` |
| 2 | [Step 2 — Element Stiffness & Mass Matrix Generation](steps/rust/step02_element_matrices.md) | [Python](steps/python/step02_element_matrices.md) | `EMG` |
| 3 | [Step 3 — Global Sparse Assembly & Grid Point Weight Generator](steps/rust/step03_assembly_and_gpwg.md) | [Python](steps/python/step03_assembly_and_gpwg.md) | `EMA`, `GPWG` |
| 4 | [Step 4 — Multi-Point Constraint (MPC) Elimination](steps/rust/step04_mpc_elimination.md) | [Python](steps/python/step04_mpc_elimination.md) | `MCE1`, `MCE2` |
| 5 | [Step 5 — Grid Point Singularity Check (GPSP / AUTOSPC) & SPC Elimination](steps/rust/step05_gpsp_and_spc.md) | [Python](steps/python/step05_gpsp_and_spc.md) | `GPSP`, `SCE1` |
| 6 | [Step 6 — Static Condensation / Guyan Reduction (OMIT)](steps/rust/step06_guyan_reduction.md) | [Python](steps/python/step06_guyan_reduction.md) | `SMP1`, `SMP2` |
| 7 | [Step 7 — Rigid-Body / Support Processing (SUPORT)](steps/rust/step07_suport_rbmg.md) | [Python](steps/python/step07_suport_rbmg.md) | `RBMG1`–`RBMG4` |
| 8 | [Step 8 — Real Eigenvalue Extraction (Multi-Shift Block Lanczos & Sturm)](steps/rust/step08_eigensolver_lanczos_sturm.md) | [Python](steps/python/step08_eigensolver_lanczos_sturm.md) | `READ`, `REIGL`, `DCMP`, `FBS` |
| 9 | [Step 9 — Eigenvector Normalization & Generalized Modal Properties](steps/rust/step09_normalization_modal_props.md) | [Python](steps/python/step09_normalization_modal_props.md) | `READ`, `MODERS` |
| 10 | [Step 10 — Primary Data Recovery: Eigenvector Back-Expansion](steps/rust/step10_sdr1_back_expansion.md) | [Python](steps/python/step10_sdr1_back_expansion.md) | `SDR1` |
| 11 | [Step 11 — Secondary Data Recovery: SPC Forces, Element Forces/Stresses & Effective Mass](steps/rust/step11_sdr2_forces_and_meffmass.md) | [Python](steps/python/step11_sdr2_forces_and_meffmass.md) | `SDR2`, `GPF`, `MEFFMASS` |
| 12 | [Step 12 — Output File Processing (OFP, Multi-Format Exporters & 3D Streams)](steps/rust/step12_ofp_output.md) | [Python](steps/python/step12_ofp_output.md) | `OFP` |

---

## Governing Problem & Architectural Overview

SOL 103 solves the undamped, unforced structural equations of motion:

$$[M]\{\ddot{u}(t)\} + [K]\{u(t)\} = \{0\}$$

Assuming harmonic motion $\{u(t)\} = \{\phi\} e^{i\omega t}$, this reduces to the **generalized real symmetric eigenvalue problem**:

$$\bigl([K] - \lambda [M]\bigr)\{\phi\} = \{0\}, \qquad \lambda = \omega^2 = (2\pi f)^2$$

where:
- $[K]$ is the symmetric, positive semi-definite (free-free) or positive definite (constrained) structural stiffness matrix,
- $[M]$ is the symmetric, positive semi-definite or positive definite structural mass matrix,
- $\lambda_i = \omega_i^2$ is the $i$-th real eigenvalue (circular frequency squared, $\text{rad}^2/\text{s}^2$),
- $f_i = \omega_i / (2\pi)$ is the $i$-th natural frequency in Hz (cycles/s), and
- $\{\phi_i\}$ is the $i$-th real eigenvector (normal mode shape).

Under the hood, NASTRAN executes SOL 103 as a **DMAP (Direct Matrix Abstraction Program)** sequence (`SEMODES` / `MODES`), which orchestrates modular matrix operations along a strict **DOF set reduction hierarchy** and then expands the modal solution back to full physical coordinates.

### NASTRAN DOF Set Reduction & Recovery Pipeline

```text
  g-set (Global: all GRID & SPOINT DOFs in global displacement frame)
    │
    ├─── [Step 4: MCE1 / MCE2] ──► m-set (MPC / RBE2 / RBE3 dependent DOFs eliminated via u_m = G_m u_n)
    ▼
  n-set (Independent DOFs after MPC elimination: g = n ∪ m)
    │
    ├─── [Step 5: GPSP / SCE1] ──► s-set (SPC, SPC1, GRID PS, and AUTOSPC constrained DOFs: u_s = 0)
    ▼
  f-set (Free structural DOFs: n = f ∪ s)
    │
    ├─── [Step 6: SMP1 / SMP2] ──► o-set (Omitted DOFs condensed via Guyan reduction: u_o = G_o u_a)
    ▼
  a-set (Analysis set: f = a ∪ o)
    │
    ├─── [Step 7: RBMG1–RBMG4] ──► r-set (Optional SUPORT reference DOFs for rigid-body check: u_l = D u_r)
    ▼
  l-set (Leftover elastic DOFs: a = l ∪ r; if no SUPORT, l = a)
    │
    ═══► [Step 8 & 9: READ / REIGL / MODERS] ──► Eigenvalue extraction (LAMA, PHIA) & h-set (modal coords)
    │
    ═══► [Step 10: SDR1] ──► Back-expansion: PHIA ─► PHIF (via G_o) ─► PHIN (insert 0) ─► PHIG (via G_m)
    │
    ═══► [Step 11 & 12: SDR2 / GPF / OFP] ──► SPC forces, Element forces/stresses, Effective Mass, .f06
```

### Summary of Intermediate Matrices & Data Blocks

| Step | DMAP Module(s) | Matrix / Data Block | Dimensions | Description |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `IFP`, `GP1`–`GP4`, `TA1` | `USET`, `BGPDT`, `CSTM` | $n_g$ | DOF set classification bitmask, basic grid coordinates, coordinate transformation tables |
| 2 | `EMG` | `KELM`, `MELM` ($k_e, m_e, T_e$) | $n_e \times n_e$ | Local & global element stiffness and mass matrices (`CBAR`, `CONM2`, etc.) |
| 3 | `EMA`, `GPWG` | `KGG`, `MGG`, $M_0$ | $n_g \times n_g$, $6 \times 6$ | Assembled global stiffness & mass matrices; rigid-body mass/inertia tensor about `GRDPNT` |
| 4 | `MCE1`, `MCE2` | `RG`, `GM`, `KNN`, `MNN` | $n_m \times n_g$, $n_m \times n_n$, $n_n \times n_n$ | MPC constraint equations, transformation matrix $G_m$, reduced $n$-set stiffness & mass |
| 5 | `GPSP`, `SCE1` | `GPST`, `KFF`, `MFF`, `KFS`, `KSF`, `MSF` | $n_f \times n_f$, $n_s \times n_f$ | Grid point singularity table; free-set matrices and SPC coupling partitions |
| 6 | `SMP1`, `SMP2` | `GO`, `KOO`, `KAA`, `MAA` | $n_o \times n_a$, $n_a \times n_a$ | Guyan static condensation matrix $G_o$ and condensed analysis-set stiffness & mass |
| 7 | `RBMG1`–`RBMG4` | `KLL`, `KLR`, `KRR`, `DM`, `MR`, `X` | $n_l \times n_r$, $n_r \times n_r$ | Rigid-body transformation $D$, rigid-body mass $m_r$, equilibrium check matrix $X$ |
| 8 | `READ` (`REIGL`, `DCMP`, `FBS`) | $K_\sigma$, $L$, $D$, $Q_m$, $T_m$, `LAMA`, `PHIA` | $n_a \times n_a$, $n_a \times m$, $m \times m$, $n_a \times n_{\text{modes}}$ | Shifted matrix, Bunch–Kaufman factors, Lanczos vectors, tridiagonal matrix, eigenvalues & $a$-set modes |
| 9 | `READ`, `MODERS` | `MHH`, `KHH`, normalized `PHIA` | $n_{\text{modes}} \times n_{\text{modes}}$ | Generalized modal mass & stiffness matrices; normalized eigenvectors |
| 10 | `SDR1` | `PHIO`, `PHIF`, `PHIN`, `PHIM`, `PHIG` | $n_g \times n_{\text{modes}}$ | Expanded eigenvectors across $o, f, n, m,$ and full $g$-set |
| 11 | `SDR2`, `GPF`, `MEFFMASS` | `QG` (`OQG1`), `OEF1`, $\Gamma$, `MEFFMASS` | $n_s \times n_{\text{modes}}$, $n_{\text{modes}} \times 6$ | Modal SPC reaction forces, element nodal forces, modal participation & effective mass |
| 12 | `OFP` | `LAMA`, `OUGV1`, `.f06` / `.op2` | — | Formatted tabular eigenvalue summary and real eigenvector reports |

---

## Step 1: Input File Processing, Geometry, Coordinate Systems & DOF Mapping

**DMAP Modules:** `IFP` (Input File Processor), `GP1`–`GP4` (Geometry Processors 1–4), `TA1` (Table Assembler 1)

### Operations Performed
1. **Input Parsing (`IFP`):** Reads the Executive Control (`SOL 103`), Case Control (`METHOD`, `SPC`, `MPC`, `DISP`, `SPCFORCES`, `ELFORCE`, `MEFFMASS`), and Bulk Data entries (`GRID`, `CORD2R/C/S`, `CBAR`/`CBEAM`, `PBAR`, `MAT1`, `CONM2`, `SPC`/`SPC1`, `MPC`, `ASET`/`OMIT`, `SUPORT`, `EIGRL`/`EIGR`, `PARAM`).
2. **Coordinate Transformation (`GP1`):** Converts all grid point locations from their input coordinate systems (`CP`) into the **Basic Coordinate System** (`BGPDT`), and builds the $3 \times 3$ orthogonal direction-cosine matrices `CSTM` mapping each grid point's output/displacement coordinate system (`CD`) to the basic system.
3. **Element Connectivity & Tables (`GP2`, `TA1`):** Maps external Grid IDs to internal sequential indices (often reordered internally for matrix bandwidth/fill-in minimization via AMD or METIS) and builds Element Connection and Property Tables (`ECT`, `EPT`, `MPT`).
4. **DOF Set Classification (`GP4`):** Assigns 6 structural DOFs per `GRID` (`T1, T2, T3, R1, R2, R3`, i.e., $u_x, u_y, u_z, \theta_x, \theta_y, \theta_z$) plus 1 DOF per `SPOINT`, forming the global **$g$-set** of size $n_g$. Populates the `USET` bitmask classifying every DOF into the mutually exclusive sets $m, s, o, r, l$ and their unions $n, f, a, g$.

---

## Step 2: Element Stiffness & Mass Matrix Generation

**DMAP Module:** `EMG` (Element Matrix Generator)

### Operations Performed
For every structural and mass element in the model, `EMG` computes the element stiffness matrix $k_e^{\text{local}}$ and element mass matrix $m_e^{\text{local}}$ in the element's local coordinate frame, then transforms them into the global displacement coordinate system ($g$-set coordinates).

### 1. 3D Euler–Bernoulli Beam Element (`CBAR`)
A `CBAR` connects Grid $A$ and Grid $B$ of length $L = \|\mathbf{x}_B - \mathbf{x}_A\|$ with cross-sectional properties $(A, I_z, I_y, J)$ and material $(E, G, \rho)$. Using the element axis $\hat{\mathbf{e}}_x = (\mathbf{x}_B - \mathbf{x}_A)/L$ and orientation vector $\mathbf{v}$:

$$\hat{\mathbf{e}}_z = \frac{\hat{\mathbf{e}}_x \times \mathbf{v}}{\|\hat{\mathbf{e}}_x \times \mathbf{v}\|}, \qquad \hat{\mathbf{e}}_y = \hat{\mathbf{e}}_z \times \hat{\mathbf{e}}_x, \qquad R_e = \begin{bmatrix} \hat{\mathbf{e}}_x^T \\ \hat{\mathbf{e}}_y^T \\ \hat{\mathbf{e}}_z^T \end{bmatrix}$$

With local nodal DOF ordering $u_e^{\text{local}} = [u_{x1}, u_{y1}, u_{z1}, \theta_{x1}, \theta_{y1}, \theta_{z1},\; u_{x2}, u_{y2}, u_{z2}, \theta_{x2}, \theta_{y2}, \theta_{z2}]^T$, the four decoupled local stiffness submatrices are:

- **Axial** ($u_{x1}, u_{x2}$):
  $$k_{\text{axial}} = \frac{EA}{L}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$$
- **Torsion** ($\theta_{x1}, \theta_{x2}$):
  $$k_{\text{torsion}} = \frac{GJ}{L}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$$
- **Bending in local $xy$-plane** ($u_{y1}, \theta_{z1}, u_{y2}, \theta_{z2}$, where $\theta_z = +du_y/dx$):
  $$k_{xy} = \frac{EI_z}{L^3}\begin{bmatrix} 12 & 6L & -12 & 6L \\ 6L & 4L^2 & -6L & 2L^2 \\ -12 & -6L & 12 & -6L \\ 6L & 2L^2 & -6L & 4L^2 \end{bmatrix}$$
- **Bending in local $xz$-plane** ($u_{z1}, \theta_{y1}, u_{z2}, \theta_{y2}$, where $\theta_y = -du_z/dx$ by the right-hand rule):
  $$k_{xz} = \frac{EI_y}{L^3}\begin{bmatrix} 12 & -6L & -12 & -6L \\ -6L & 4L^2 & 6L & 2L^2 \\ -12 & 6L & 12 & 6L \\ -6L & 2L^2 & 6L & 4L^2 \end{bmatrix}$$

*(Note: When `PBAR` transverse shear factors $K_1, K_2$ are supplied, NASTRAN replaces the Euler–Bernoulli factors with Timoshenko shear-flexible coefficients using $\Phi_y = \frac{12 E I_z}{K_1 G A L^2}$ and $\Phi_z = \frac{12 E I_y}{K_2 G A L^2}$.)*

For the **beam element mass matrix**, NASTRAN supports two formulations controlled by `PARAM,COUPMASS`:
- **Lumped Mass (`COUPMASS = -1`, NASTRAN default):** Places $\frac{1}{2}\rho A L$ on each translational DOF ($u_x, u_y, u_z$) at both ends (zero rotational mass unless rotary inertia is explicitly requested).
- **Coupled / Consistent Mass (`COUPMASS = 1`):** Derived from the same linear (axial/torsion) and cubic Hermite (bending) shape functions $\int_0^L \rho A N^T N\,dx$, producing coupled translational and rotational inertia blocks (e.g., $\frac{\rho A L}{420}[156, 22L, \dots]$ for bending). *(Note: In MSC Nastran, `CBAR` omits torsional rotary inertia even with `COUPMASS=1`, whereas `CBEAM` includes the polar torsional mass $\frac{\rho(I_y + I_z)L}{6}\begin{bmatrix}2 & 1 \\ 1 & 2\end{bmatrix}$; `sol103_beam.py` includes this exact `CBEAM` torsional inertia term.)*

### 2. Concentrated Mass Element (`CONM2`)
A `CONM2` at Grid $G$ defines translational mass $m$, CG offset vector $\mathbf{r} = [x_1, x_2, x_3]^T$ from Grid $G$ to the mass center of gravity, and inertia tensor $\mathbf{I}_{CG}$ about the CG. Using the skew-symmetric cross-product matrix $[\mathbf{r}]_\times$, the $6 \times 6$ grid-point mass matrix is:

$$m_{\text{CONM2}} = \begin{bmatrix} m I_3 & -m [\mathbf{r}]_\times \\ m [\mathbf{r}]_\times & \mathbf{I}_{CG} + m [\mathbf{r}]_\times^T [\mathbf{r}]_\times \end{bmatrix}, \qquad [\mathbf{r}]_\times = \begin{bmatrix} 0 & -x_3 & x_2 \\ x_3 & 0 & -x_1 \\ -x_2 & x_1 & 0 \end{bmatrix}$$

### 3. Global Coordinate Transformation
Using the block-diagonal transformation $T_e = \operatorname{blkdiag}(R_e, R_e, R_e, R_e) \in \mathbb{R}^{12 \times 12}$ (and any grid displacement-frame rotations `CSTM`):

$$k_e^{(g)} = T_e^T \, k_e^{\text{local}} \, T_e, \qquad m_e^{(g)} = T_e^T \, m_e^{\text{local}} \, T_e$$

**Intermediate Matrices Produced:** `KELM` ($k_e^{(g)}$), `MELM` ($m_e^{(g)}$), and element-to-DOF dictionaries `KDICT`, `MDICT`.

---

## Step 3: Global Matrix Assembly & Grid Point Weight Generator

**DMAP Modules:** `EMA` (Element Matrix Assembler), `GPWG` (Grid Point Weight Generator)

### 1. Global Assembly (`EMA`)
`EMA` performs the direct stiffness scatter-add of all element matrices into the global $g$-set matrices using each element's DOF connectivity mapping $\mathcal{L}_e$:

$$K_{gg} = \sum_{e} \mathcal{L}_e^T \, k_e^{(g)} \, \mathcal{L}_e, \qquad M_{gg} = w_m \sum_{e} \mathcal{L}_e^T \, m_e^{(g)} \, \mathcal{L}_e$$

where $w_m$ is `PARAM,WTMASS` (default $1.0$; set to $1/g$ when inputs are in weight units such as $\text{lbf}$). NASTRAN stores `KGG` and `MGG` in sparse column-compressed / packed symmetric format.

### 2. Grid Point Weight Generator (`GPWG`)
When `PARAM,GRDPNT` is set (e.g., `GRDPNT,0` for basic origin), `GPWG` computes the model's rigid-body mass properties directly from `MGG`:
1. Constructs the $n_g \times 6$ rigid-body kinematic transformation matrix $D_g$, whose $6 \times 6$ block for Grid $i$ at offset $\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_{\text{ref}}$ from the reference point is:
   $$D_{g,i} = \begin{bmatrix} I_3 & -[\mathbf{r}_i]_\times \\ 0 & I_3 \end{bmatrix}$$
2. Computes the $6 \times 6$ rigid-body mass/weight matrix about the reference point in original input units (dividing out `PARAM,WTMASS`, matching MSC Nastran `GPWG`):
   $$M_0 = D_g^T \left(\frac{M_{gg}}{w_m}\right) D_g = \begin{bmatrix} M_{tt} & M_{tr} \\ M_{rt} & M_{rr} \end{bmatrix}$$
3. Solves for the total mass, principal mass axes $S$ (via $3 \times 3$ eigendecomposition of $M_{tt}$), center of gravity $\mathbf{x}_{CG}$ from the off-diagonal $M_{tr}$ static moments, shifts $M_{rr}$ to the CG via the parallel-axis theorem to obtain $I(S)$, and diagonalizes $I(S)$ to obtain principal inertias $I(Q)$ and principal axes $Q$.

**Intermediate Matrices Produced:** `KGG` ($K_{gg}$), `MGG` ($M_{gg}$), and `GPWG` $6 \times 6$ rigid-body mass tensor $M_0$.

---

## Step 4: Multi-Point Constraint (MPC) Elimination

**DMAP Modules:** `MCE1` (Multipoint Constraint Eliminator 1), `MCE2` (Multipoint Constraint Eliminator 2)

### Mathematical Formulation
Multi-point constraints (`MPC`, `RBE2`, `RBE3`, rigid links) impose linear homogeneous relationships among global DOFs:

$$[R_{mg}]\{u_g\} = \{0\}$$

The $g$-set is partitioned into dependent ($m$-set, size $n_m$) and independent ($n$-set, size $n_n = n_g - n_m$) DOFs:

$$[R_{mm}]\{u_m\} + [R_{mn}]\{u_n\} = \{0\}$$

### Algorithms (`MCE1` & `MCE2`)
1. **`MCE1` (Solve for Transformation Matrix $G_m$):**
   Factors the square, nonsingular matrix $R_{mm}$ via sparse LU decomposition (with partial pivoting) and solves for the $n_m \times n_n$ multipoint transformation matrix $G_m$:
   $$G_m = -R_{mm}^{-1} R_{mn} \quad \Longrightarrow \quad \{u_m\} = [G_m]\{u_n\}, \qquad \{u_g\} = \begin{bmatrix} I_n \\ G_m \end{bmatrix}\{u_n\}$$
2. **`MCE2` (Congruence Reduction to $n$-set):**
   Partitions `KGG` and `MGG` symmetrically into $(n, m)$ subblocks:
   $$K_{gg} = \begin{bmatrix} \bar{K}_{nn} & K_{nm} \\ K_{mn} & K_{mm} \end{bmatrix}, \qquad M_{gg} = \begin{bmatrix} \bar{M}_{nn} & M_{nm} \\ M_{mn} & M_{mm} \end{bmatrix}$$
   Applying virtual work / congruence transformation $T_{gn}^T (\cdot) T_{gn}$ yields the symmetric $n$-set matrices:
   $$K_{nn} = \bar{K}_{nn} + K_{nm} G_m + G_m^T K_{mn} + G_m^T K_{mm} G_m$$
   $$M_{nn} = \bar{M}_{nn} + M_{nm} G_m + G_m^T M_{mn} + G_m^T M_{mm} G_m$$

*(If no MPCs or rigid elements exist, $m = \emptyset$, $n = g$, and $K_{nn} = K_{gg}, M_{nn} = M_{gg}$.)*

**Intermediate Matrices Produced:** `RG` ($R_{mg}$), `GM` ($G_m$), `KNN` ($K_{nn}$), `MNN` ($M_{nn}$).

---

## Step 5: Grid Point Singularity Check (`AUTOSPC`) & Single-Point Constraint Elimination

**DMAP Modules:** `GPSP` (Grid Point Singularity Processor), `SCE1` (Single-Point Constraint Eliminator)

### 1. Grid Point Singularity Detection (`GPSP` / `AUTOSPC`)
Before removing boundary conditions, NASTRAN checks for unconstrained massless/unstiffened DOFs (such as drilling rotations on flat shell elements or zero stiffness along an unattached DOF):
- For each grid point, `GPSP` extracts the $3 \times 3$ translational diagonal block $K_{tt,i}$ and the $3 \times 3$ rotational diagonal block $K_{rr,i}$ of $K_{nn}$ (after checking user `SPC`s).
- Performs a $3 \times 3$ symmetric eigendecomposition (Jacobi / analytic cubic) on each block, computing stiffness ratio $r_k = \mu_k / \mu_{\max}$.
- Any DOF with $r_k < \text{EPZERO}$ (default $10^{-8}$) or identically zero diagonal is recorded in the **Grid Point Singularity Table (`GPST`)**.
- When `PARAM,AUTOSPC,YES` is active (default in SOL 103), singular DOFs are automatically added to the $s_g$ subset of the $s$-set.

### 2. Single-Point Constraint Elimination (`SCE1`)
The $s$-set collects all user-defined boundary conditions (`SPC`, `SPC1`, permanent `GRID` PS constraints $s_b$) and automatic singularity constraints ($s_g$). Partitioning $n = f \cup s$:

$$K_{nn} = \begin{bmatrix} K_{ff} & K_{fs} \\ K_{sf} & K_{ss} \end{bmatrix}, \qquad M_{nn} = \begin{bmatrix} M_{ff} & M_{fs} \\ M_{sf} & M_{ss} \end{bmatrix}$$

In normal modes analysis (SOL 103), all SPCs are homogeneous ($\{u_s\} = \{0\}$), so the $f$-set equations of motion are simply the upper-left partition:

$$\bigl(K_{ff} - \lambda M_{ff}\bigr)\{\phi_f\} = \{0\}$$

The off-diagonal coupling matrices $K_{sf}$ and $M_{sf}$ are preserved on disk for Step 11 SPC reaction force recovery.

**Intermediate Matrices Produced:** `GPST`, `KFF` ($K_{ff}$), `MFF` ($M_{ff}$), `KFS`, `KSF`, `KSS`, `MSF`.

---

## Step 6: Static Condensation / Guyan Reduction

**DMAP Modules:** `SMP1` (Structural Matrix Partitioner 1), `SMP2` (Structural Matrix Partitioner 2)

### Mathematical Formulation
When the user designates omitted DOFs (`OMIT`/`OMIT1`) or explicitly selects retained master DOFs (`ASET`/`ASET1`), NASTRAN partitions $f = a \cup o$:

$$\begin{bmatrix} \bar{K}_{aa} & K_{ao} \\ K_{oa} & K_{oo} \end{bmatrix} \begin{bmatrix} u_a \\ u_o \end{bmatrix} - \lambda \begin{bmatrix} \bar{M}_{aa} & M_{ao} \\ M_{oa} & M_{oo} \end{bmatrix} \begin{bmatrix} u_a \\ u_o \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

**Guyan reduction** approximates the dynamic relationship by neglecting inertial forces on the $o$-set DOFs ($\lambda (M_{oa} u_a + M_{oo} u_o) \approx 0$):

$$K_{oo} u_o + K_{oa} u_a = 0 \quad \Longrightarrow \quad u_o = G_o u_a, \qquad G_o = -K_{oo}^{-1} K_{oa}$$

Note that if the $o$-set DOFs are truly **massless** ($M_{oo} = 0, M_{oa} = 0$), Guyan reduction is **mathematically exact** — it introduces zero approximation error and eliminates the infinite eigenvalues associated with zero-mass DOFs!

### Algorithms (`SMP1` & `SMP2`)
1. **`SMP1`:** Computes the symmetric $L D L^T$ (or Cholesky) factorization of $K_{oo}$, solves $K_{oo} G_o = -K_{oa}$ by forward/backward substitution (`FBS`), and forms the statically condensed stiffness matrix:
   $$K_{aa} = \bar{K}_{aa} + K_{ao} G_o$$
2. **`SMP2`:** Performs the consistent congruence transformation on the mass matrix so kinetic energy $T = \frac{1}{2}\dot{u}_f^T M_{ff} \dot{u}_f = \frac{1}{2}\dot{u}_a^T M_{aa} \dot{u}_a$ is preserved:
   $$M_{aa} = \bar{M}_{aa} + M_{ao} G_o + G_o^T M_{oa} + G_o^T M_{oo} G_o$$

*(Note: For very large models, NASTRAN also offers **Generalized Dynamic Reduction (GDR)** and **Automated Component Mode Synthesis (ACMS / Craig–Bampton)**, which augment $G_o$ with fixed-interface component normal modes $q$-set to retain high-frequency interior dynamics accurately. If no `OMIT`/`ASET` entries are provided, $o = \emptyset$, $a = f$, and $K_{aa} = K_{ff}, M_{aa} = M_{ff}$.)*

**Intermediate Matrices Produced:** `GO` ($G_o$), `KOO`, `KAA` ($K_{aa}$), `MAA` ($M_{aa}$).

---

## Step 7: Rigid-Body / Support Processing (`SUPORT`)

**DMAP Modules:** `RBMG1`, `RBMG2`, `RBMG3`, `RBMG4` (Rigid-Body Matrix Generators 1–4)

### Operations & Algorithms
When the user supplies a statically determinate support set (`SUPORT` / `SUPORT1`, defining the **$r$-set**, typically 6 DOFs for an unconstrained 3D structure), NASTRAN partitions $a = l \cup r$:

1. **`RBMG1`:** Partitions $K_{aa}$ and $M_{aa}$ into $(l, r)$ blocks: $K_{ll}, K_{lr}, K_{rl}, K_{rr}$ and $M_{ll}, M_{lr}, M_{rl}, M_{rr}$.
2. **`RBMG2`:** Factors the supported elastic stiffness matrix $K_{ll} = L_{ll} D_{ll} L_{ll}^T$ (which is now symmetric positive definite because rigid-body motions are removed by holding $u_r = 0$).
3. **`RBMG3`:** Solves for the **rigid-body transformation matrix** $D$ (`DM`):
   $$K_{ll} D = -K_{lr} \quad \Longrightarrow \quad u_l = D u_r$$
   Computes the **rigid-body strain-energy check matrix** $X$:
   $$X = K_{rr} + K_{rl} D$$
   For a physically valid, stress-free rigid-body mode, $X$ must vanish ($X \approx 0$); non-zero entries indicate spurious grounding or over-constraint (reported by NASTRAN as the rigid-body check ratio `EPSILON`).
4. **`RBMG4`:** Computes the reduced $n_r \times n_r$ **rigid-body mass matrix** $m_r$ (`MR`):
   $$m_r = M_{rr} + M_{rl} D + D^T M_{lr} + D^T M_{ll} D$$

With the modern Lanczos eigensolver (`EIGRL`), `SUPORT` is optional and acts as a **diagnostic grounding/strain-energy check** (`X ≈ 0`) rather than overwriting Lanczos's numerically extracted rigid-body eigenvectors (legacy `GIV`/`INV` solvers used `DM` to deflate and replace rigid-body modes directly). `SUPORT` also remains essential for inertia-relief and Craig–Bampton workflows.

**Intermediate Matrices Produced:** `KLL`, `KLR`, `KRR`, `DM` ($D$), `MR` ($m_r$), `X`.

---

## Step 8: Real Eigenvalue Extraction

**DMAP Modules:** `READ` (Real Eigenvalue Analysis Driver), `REIGL` (Block Lanczos Driver), `DCMP` (Symmetric Decomposition), `FBS` (Forward/Backward Substitution)

### Problem Statement
Solve the $a$-set generalized symmetric eigenvalue problem:

$$\bigl(K_{aa} - \lambda M_{aa}\bigr)\phi_a = 0$$

for all eigenpairs $(\lambda_i, \phi_i)$ lying in the requested frequency band $[V_1, V_2]$ (or the lowest `ND` modes specified on the `EIGRL` Bulk Data card).

### Primary NASTRAN Algorithm: Shift-and-Invert Lanczos (`EIGRL`)

The **Shift-and-Invert Lanczos method** (MSC Nastran's default and industry workhorse, based on Grimes, Lewis & Simon) combines sparse direct factorization, Sturm-sequence root counting, and Krylov subspace projection:

#### 8.1 Spectral Transformation (Shift-and-Invert)
Given a real shift $\sigma \in \mathbb{R}$ (not equal to an eigenvalue; for free-free models with $\lambda = 0$, the initial shift is negative, $\sigma < 0$, so the shifted operator is nonsingular!), rewrite the eigenproblem as:

$$(K_{aa} - \sigma M_{aa})\phi = (\lambda - \sigma) M_{aa} \phi \quad \Longleftrightarrow \quad \underbrace{(K_{aa} - \sigma M_{aa})^{-1} M_{aa}}_{A_\sigma} \phi = \theta \phi, \qquad \theta = \frac{1}{\lambda - \sigma}$$

Eigenvalues $\lambda$ closest to $\sigma$ are mapped to the **largest, most widely separated** eigenvalues $\theta$ of $A_\sigma$, which is precisely where Lanczos converges fastest! Moreover, $A_\sigma$ is self-adjoint (symmetric) with respect to the $M_{aa}$-inner product $\langle u, v \rangle_M = u^T M_{aa} v$.

#### 8.2 Sparse Reordering & Symmetric Indefinite Factorization (`DCMP`)
NASTRAN forms $K_\sigma = K_{aa} - \sigma M_{aa}$, computes a fill-reducing permutation $P$ (Minimum Degree / Nested Dissection), and performs a symmetric indefinite **Bunch–Kaufman $L D L^T$ factorization**:

$$P K_\sigma P^T = L D L^T$$

where $L$ is unit lower-triangular and $D$ is block-diagonal with $1 \times 1$ and $2 \times 2$ symmetric pivots. Using $2 \times 2$ pivoting guarantees numerical stability even when $\sigma$ sits in the interior of the spectrum and $K_\sigma$ is strongly indefinite.

#### 8.3 Sturm Sequence Check (Sylvester's Law of Inertia)
By **Sylvester's Law of Inertia**, when $M_{aa}$ is positive definite (or positive semi-definite on the active subspace), the inertia of $K_\sigma = K_{aa} - \sigma M_{aa}$ equals the inertia of $D$. Specifically, the **number of negative eigenvalues of $D$** equals the exact number of generalized eigenvalues strictly less than $\sigma$:

$$\nu(\sigma) = \#\{\lambda_i < \sigma\} = \text{neg}(D)$$

For each $1 \times 1$ block $d_{kk}$, it contributes $1$ if $d_{kk} < 0$; for each $2 \times 2$ block $D_2 = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$, if $\det(D_2) < 0$ it contributes exactly $1$ negative eigenvalue, and if $\det(D_2) > 0$ and $a+c < 0$ it contributes $2$.

The Sturm count between two shifts $\sigma_1 < \sigma_2$, $\nu(\sigma_2) - \nu(\sigma_1)$, tells commercial NASTRAN's `REIGL` the **exact number of modes** inside $[\sigma_1, \sigma_2]$, guaranteeing that no mode is missed across its trust intervals and driving NASTRAN's automatic multi-shift strategy. *(In `sol103_beam.py`, a single negative shift $\sigma < 0$ is paired with tight Sturm band verification checks at the lower and upper bounds of the extracted modes to verify zero missed roots without re-shifting.)*

#### 8.4 Lanczos Three-Term Recurrence, `FBS`, Reorthogonalization & Block/Restart Handling
Starting from an $M$-normalized vector $q_1$ ($q_1^T M_{aa} q_1 = 1$, $q_0 = 0, \beta_0 = 0$), step $j = 1, \dots, m$ computes:

1. **Operator Application via `FBS`:** Solve $K_\sigma w_j = M_{aa} q_j$ using forward/backward substitution on $P^T L D L^T P$.
2. **Projection:** $\alpha_j = q_j^T M_{aa} w_j$.
3. **Three-Term Recurrence:** $r_j = w_j - \alpha_j q_j - \beta_{j-1} q_{j-1}$.
4. **$M$-Reorthogonalization:** Finite-precision roundoff causes rapid loss of $M$-orthogonality among Lanczos vectors, creating spurious ("ghost") eigenvalues. NASTRAN uses **selective / partial (or full) $M$-reorthogonalization** (two-pass Modified Gram–Schmidt against converged Ritz vectors or all prior $q_1, \dots, q_j$):
   $$r_j \leftarrow r_j - \sum_{k=1}^{j} (q_k^T M_{aa} r_j) q_k$$
5. **Normalization & Multiplicity / Breakdown Handling:** $\beta_j = \sqrt{r_j^T M_{aa} r_j}$.
   - In **Block Lanczos** (NASTRAN's default block size is $b = 7$, specifically chosen to capture all 6 rigid-body modes simultaneously in one block!), $q_j$ is an $n_a \times b$ block and $T_m$ is block-tridiagonal.
   - In **Implicitly Restarted Lanczos** (such as ARPACK, invoked via `scipy.sparse.linalg.eigsh` in `sol103_beam.py`), invariant subspaces and degenerate multiplicities are handled via implicit QR restarts and orthogonalization into the complement of already-converged Ritz vectors.

After $m$ steps, the basis $Q_m = [q_1, \dots, q_m]$ satisfies $Q_m^T M_{aa} Q_m = I_m$ and projects $A_\sigma$ onto a small $m \times m$ symmetric tridiagonal matrix:

$$T_m = Q_m^T M_{aa} A_\sigma Q_m = \begin{bmatrix} \alpha_1 & \beta_1 & & \\ \beta_1 & \alpha_2 & \ddots & \\ & \ddots & \ddots & \beta_{m-1} \\ & & \beta_{m-1} & \alpha_m \end{bmatrix}$$

#### 8.5 Tridiagonal Eigensolver (Implicit QL with Wilkinson Shifts) & Convergence Check
The small symmetric tridiagonal eigenproblem $T_m S = S \Theta$ is solved to machine precision via the **Implicit QL (or QR) algorithm with Wilkinson shifts** (complexity $O(m^2)$ for eigenvalues only, $O(m^3)$ when accumulating eigenvectors $S$):
- Eigenvalues map back via $\lambda_i = \sigma + 1/\theta_i$, and Ritz eigenvectors are recovered via $\phi_{a,i} = Q_m s_i$. Applying **Rayleigh quotient refinement** $\lambda_i = (\phi_{a,i}^T K_{aa} \phi_{a,i}) / (\phi_{a,i}^T M_{aa} \phi_{a,i})$ eliminates catastrophic cancellation in $\sigma + 1/\theta_i$ for rigid-body modes ($\lambda \approx 0$) and guarantees exact consistency between eigenvalues and generalized stiffness.
- Convergence is verified using the Lanczos residual estimate $\beta_m |s_{m,i}| / |\theta_i|$ and explicit eigenpair residual $\|K_{aa}\phi_{a,i} - \lambda_i M_{aa}\phi_{a,i}\|$.
- Any zero-mass (infinite-frequency) DOFs map to $\theta = 0$ and are automatically filtered out.
- If the desired frequency band $[V_1, V_2]$ or mode count `ND` is not yet fully satisfied according to the Sturm counts, commercial NASTRAN chooses a new shift $\sigma_{\text{next}}$ and repeats until every trust interval is verified complete (whereas our compact educational script `sol103_beam.py` uses one shift and reports the band Sturm verdict directly).

### Alternative NASTRAN SOL 103 Eigensolvers (`EIGR` / `ACMS`)
For completeness, NASTRAN also supports other eigenvalue extraction algorithms:
- **Givens / Modified Givens (`GIV`, `MGIV`):** Dense transformation methods that reduce the entire system via Cholesky/Householder tridiagonalization and QR; practical only for small models ($n_a \lesssim 500$).
- **Householder / Modified Householder (`HOU`, `MHOU`):** Similar full-matrix dense transformation methods; superseded by Lanczos.
- **Inverse Power / Enhanced Inverse Power (`INV`, `SINV`):** Tracking methods that iterate on one eigenvalue at a time with shifts and sweeping; slower than Lanczos for many modes.
- **Automated Component Mode Synthesis (`ACMS`):** Automatically partitions multi-million-DOF models into thousands of subdomains via graph partitioning (METIS), performs Craig–Bampton modal reduction on each component, and runs Lanczos on the compact assembled modal system.

**Intermediate Matrices Produced:** $K_\sigma$, $L$, $D$, $Q_m$, $T_m$, `LAMA` (eigenvalue summary table), `PHIA` ($\Phi_a \in \mathbb{R}^{n_a \times n_{\text{modes}}}$).

---

## Step 9: Eigenvector Normalization & Generalized Modal Properties

**DMAP Modules:** `READ`, `MODERS` (Modal Matrix Processing)

### Operations Performed
Eigenvectors are unique only up to a scalar multiplier. NASTRAN normalizes each mode $\phi_{a,i}$ according to the `NORM` field on `EIGRL` (or `EIGR`):

1. **Mass Normalization (`NORM = MASS`, NASTRAN default):**
   $$\tilde{\phi}_{a,i} = \frac{\phi_{a,i}}{\sqrt{\phi_{a,i}^T M_{aa} \phi_{a,i}}} \quad \Longrightarrow \quad m_i = \tilde{\phi}_{a,i}^T M_{aa} \tilde{\phi}_{a,i} = 1.0, \qquad k_i = \tilde{\phi}_{a,i}^T K_{aa} \tilde{\phi}_{a,i} = \lambda_i = \omega_i^2$$
2. **Maximum Component Normalization (`NORM = MAX`):**
   $$\tilde{\phi}_{a,i} = \frac{\phi_{a,i}}{\max_k |\phi_{a,i}^{(k)}|} \quad \Longrightarrow \quad \|\tilde{\phi}_{a,i}\|_\infty = 1.0$$
   *(with generalized mass $m_i = \tilde{\phi}_{a,i}^T M_{aa} \tilde{\phi}_{a,i}$ and generalized stiffness $k_i = \tilde{\phi}_{a,i}^T K_{aa} \tilde{\phi}_{a,i} = \lambda_i m_i$).*
3. **Point Normalization (`NORM = POINT`):** Scales so a user-specified grid/component equals $1.0$.

NASTRAN then assembles the diagonal **generalized modal matrices** (in the modal **$h$-set**):

$$M_{hh} = \Phi_a^T M_{aa} \Phi_a = \operatorname{diag}(m_1, \dots, m_r), \qquad K_{hh} = \Phi_a^T K_{aa} \Phi_a = \operatorname{diag}(k_1, \dots, k_r)$$

Checking $\max_{i \neq j} |(\Phi_a^T M_{aa} \Phi_a)_{ij}| \approx 0$ serves as an essential quality verification of modal orthogonality.

**Intermediate Matrices Produced:** Normalized `PHIA` ($\Phi_a$), `MHH` ($M_{hh}$), `KHH` ($K_{hh}$).

---

## Step 10: Data Recovery — Eigenvector Back-Expansion

**DMAP Module:** `SDR1` (Stress/Solution Data Recovery 1)

### Operations Performed
`SDR1` reverses the exact reduction chain of Steps 4–6 to expand the $a$-set eigenvectors $\Phi_a$ back into the full physical $g$-set eigenvectors $\Phi_g$ (`PHIG`):

1. **Guyan Expansion ($a \to f$):** Recovers omitted DOFs using `GO` saved in Step 6:
   $$\Phi_o = G_o \Phi_a, \qquad \Phi_f = \operatorname{merge}(\Phi_a, \Phi_o)$$
2. **SPC Re-Insertion ($f \to n$):** Inserts zero modal displacements at all constrained $s$-set DOFs:
   $$\Phi_s = 0, \qquad \Phi_n = \operatorname{merge}(\Phi_f, \Phi_s)$$
3. **MPC Expansion ($n \to g$):** Recovers dependent $m$-set DOFs using `GM` saved in Step 4:
   $$\Phi_m = G_m \Phi_n, \qquad \Phi_g = \operatorname{merge}(\Phi_n, \Phi_m)$$

**Intermediate Matrices Produced:** `PHIO`, `PHIF`, `PHIN`, `PHIM`, `PHIG` ($\Phi_g \in \mathbb{R}^{n_g \times n_{\text{modes}}}$).

---

## Step 11: Secondary Data Recovery — SPC Forces, Element Forces & Modal Effective Mass

**DMAP Modules:** `SDR2` (Stress Data Recovery 2), `GPF` (Grid Point Forces), `MEFFMASS`

### Operations Performed
Using the full $g$-set eigenvectors $\Phi_g$ and eigenvalues $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_r)$:

1. **Modal SPC Reaction Forces (`OQG1`):**
   Evaluates the single-point constraint reaction forces required to maintain each mode shape:
   $$Q_s = K_{sf} \Phi_f - M_{sf} \Phi_f \Lambda$$
   (placed into the $s$-set entries of $Q_g$, with zeros elsewhere).
2. **Element Modal Forces & Stresses (`OEF1`, `OES1`):**
   For each element $e$, extracts its nodal modal displacements $\Phi_{g,e}$, transforms into the element local frame $u_e^{\text{local}} = T_e \Phi_{g,e}$, and computes local **element nodal forces/moments** (applied by the nodes onto the element):
   $$f_e^{\text{local}} = k_e^{\text{local}} \, u_e^{\text{local}}$$
   Commercial NASTRAN's `OEF1` converts these nodal forces into engineering beam internal force resultants (flipping End-A signs so axial tension is $+P$ at both ends, alongside shears $V_y, V_z$, torque $T$, and bending moments $M_y, M_z$) and computes element stresses/strains (`OES1`). *(Note: `sol103_beam.py` outputs the raw local nodal forces $f_e^{\text{local}} = k_e^{\text{local}} u_e^{\text{local}}$ directly.)*
3. **Modal Participation Factors & Modal Effective Mass (`MEFFMASS`):**
   Using the rigid-body transformation $D_g$ from Step 3, computes the $n_{\text{modes}} \times 6$ modal participation factor matrix $\Gamma$ and **Modal Effective Mass** for each mode $i$ and rigid-body direction $d \in \{T1, T2, T3, R1, R2, R3\}$:
   $$\Gamma_{i,d} = \frac{\phi_{g,i}^T M_{gg} d_{g,d}}{m_i}, \qquad M_{\text{eff}, i, d} = \frac{\bigl(\phi_{g,i}^T M_{gg} d_{g,d}\bigr)^2}{m_i}$$
   When **no Guyan reduction (`OMIT`) is active** and **$M_{ff}$ is nonsingular** (no massless free DOFs, so $\Phi_f \Phi_f^T = M_{ff}^{-1}$ across all $n_f$ modes), summing modal effective masses across all $n_f$ modes in direction $d$ (with $\phi_s = 0$) satisfies the exact completeness identity:
   $$\sum_{i=1}^{n_f} M_{\text{eff}, i, d} = \operatorname{diag}\!\Bigl((M_{ff} D_f + M_{fs} D_s)^T M_{ff}^{-1} (M_{ff} D_f + M_{fs} D_s)\Bigr)_d$$
   in `WTMASS`-scaled mass units (provided rigid-body motions satisfy any active `MPC` equations; with Guyan `OMIT` on massive DOFs, the reduced basis spans only the $n_a$-dimensional Guyan subspace so the sum deviates slightly). For lumped mass ($M_{fs} = 0$) or unconstrained models, this simplifies to $\operatorname{diag}(D_f^T M_{ff} D_f)_d$; for consistent mass (`COUPMASS=+1`) with SPCs, the support-coupling term $M_{fs} D_s$ contributes additional effective mass. Dividing by total structural mass `WTMASS` $\cdot \operatorname{diag}(M_0)$ yields dimensionless **Modal Effective Mass Fractions** matching MSC NASTRAN's convention (note that mass attached directly to `SPC`-fixed grids sits in the denominator and cannot participate, so a base-fixed structure with mass at the boundary caps below 100% even when all dynamic modes are extracted).

**Intermediate Matrices Produced:** `QG` (`OQG1`), `OEF1`, `OES1`, `MEFFMASS`.

---

## Step 12: Output File Processing

**DMAP Module:** `OFP` (Output File Processor)

### Operations Performed
`OFP` formats the recovered data blocks into human-readable tables in the `.f06` output file (and binary `.op2` / `.h5` databases for post-processors):
- **Grid Point Weight Generator (`GPWG`)** summary (reference point, $M_0$, total mass, CG, principal inertias).
- **Real Eigenvalues Table (`LAMA`):** Mode No., Extraction Order, Eigenvalue ($\lambda$), Radians ($\omega$), Cycles ($f$ in Hz), Generalized Mass ($m_i$), and Generalized Stiffness ($k_i$).
- **Real Eigenvectors (`OUGV1`):** For each mode, the 6-DOF displacement vector `(T1, T2, T3, R1, R2, R3)` at every Grid Point.
- **SPC Forces (`OQG1`), Element Forces (`OEF1`), and Modal Effective Mass Fractions (`MEFFMASS`).**

---

## Reference Problem & Analytical Benchmark (`sol103_beam.py`)

The accompanying Python implementation [`sol103_beam.py`](../sol103_beam.py) implements the **core 12-step SOL 103 pipeline** for 3D beam (`CBAR`/`CBEAM`) and concentrated-mass (`CONM2`) models using **NumPy** (`numpy.ndarray` for all matrices, vectors, and DOF-set partitioning) and **SciPy** (`scipy.linalg.lu_factor`/`lu_solve` for `MCE1`, `scipy.linalg.eigh` for `GPWG`/`GPSP` and full-spectrum generalized solves, `scipy.linalg.solve` for `SMP1`/`RBMG`, `scipy.linalg.ldl` for Bunch–Kaufman `DCMP` and Sturm sequence band verification, and `scipy.sparse.linalg.eigsh` for ARPACK Shift-and-Invert Lanczos — noting that ARPACK uses SuperLU internally for shift-invert solves while `scipy.linalg.ldl` performs the Sturm sequence check). Advanced commercial NASTRAN features discussed in the review for completeness (`CORD2x`, `SPOINT`, Timoshenko shear, `OES1`, `QMG`/`GPF`, `NORM=POINT`, and binary `.op2`/`.h5` writers) are intentionally left out of the compact beam solver.

It solves and validates three configurations of a **3D beam element (`CBAR`) with a concentrated mass (`CONM2`) on each end**:

### Case 1: Free-Free 3D Beam with Equal End Masses & Rotary Inertia (`CBAR` + 2 `CONM2` + `SUPORT`)
A massless Euler–Bernoulli beam of length $L$, modulus $E$, shear modulus $G$, area $A$, distinct bending inertias $I_z \neq I_y$, and torsional constant $J$, carrying identical rigid end bodies (mass $m$, rotary inertias $I_{xx}, I_{yy}, I_{zz}$) at Grid 1 ($x=0$) and Grid 2 ($x=L$). This 12-DOF system has **6 rigid-body modes** ($\omega = 0$) and **6 distinct elastic modes** with exact closed-form analytical natural frequencies:

| Mode Type | Closed-Form Analytical Circular Frequency $\omega$ | Exact Mode Shape Pattern $[u_1, \theta_1, u_2, \theta_2]$ |
| :--- | :--- | :--- |
| 6 Rigid-Body Modes (T1–T3, R1–R3) | $\omega = 0$ | Rigid translation / rotation |
| Symmetric Bending ($xy$-plane) | $\omega = \sqrt{\dfrac{2 E I_z}{I_{zz} L}}$ | $u_{y1}=u_{y2}=0,\;\theta_{z1}=-\theta_{z2}$ |
| Symmetric Bending ($xz$-plane) | $\omega = \sqrt{\dfrac{2 E I_y}{I_{yy} L}}$ | $u_{z1}=u_{z2}=0,\;\theta_{y1}=-\theta_{y2}$ |
| Torsion (about $x$-axis) | $\omega = \sqrt{\dfrac{2 G J}{I_{xx} L}}$ | $\theta_{x1} = -\theta_{x2}$ |
| Antisymmetric S-Bending ($xy$-plane) | $\omega = \sqrt{\dfrac{24 E I_z}{m L^3} + \dfrac{6 E I_z}{I_{zz} L}}$ | $u_{y1}=-u_{y2}=\frac{2}{m},\;\theta_{z1}=\theta_{z2}=\frac{L}{I_{zz}}$ |
| Antisymmetric S-Bending ($xz$-plane) | $\omega = \sqrt{\dfrac{24 E I_y}{m L^3} + \dfrac{6 E I_y}{I_{yy} L}}$ | $u_{z1}=-u_{z2}=\frac{2}{m},\;\theta_{y1}=\theta_{y2}=-\frac{L}{I_{yy}}$ |
| Axial Stretch (along $x$-axis) | $\omega = \sqrt{\dfrac{2 E A}{m L}}$ | $u_{x1} = -u_{x2}$ |

### Case 2: Cantilever Beam with Point Masses on Each End (`SPC` + Guyan Reduction `OMIT` + `SDR1` / `SDR2`)
Constrains Grid 1 completely via `SPC` (Step 5: `SCE1`), uses pure point masses ($I_{xx}=I_{yy}=I_{zz}=0$), and condenses out the massless rotational DOFs at Grid 2 via Guyan reduction (`OMIT`, Step 6: `SMP1`/`SMP2`). Verifies the exact cantilever frequencies $\omega_{xy} = \sqrt{3EI_z/(mL^3)}$, $\omega_{xz} = \sqrt{3EI_y/(mL^3)}$, $\omega_{\text{axial}} = \sqrt{EA/(mL)}$, exact `SDR1` tip slope recovery ($\theta_{z2} = \frac{3}{2L}u_{y2}$, $\theta_{y2} = -\frac{3}{2L}u_{z2}$), and exact `SDR2` root reaction forces/moments.

### Case 3: Free-Free Beam with End Masses + `MPC` (`MCE1`/`MCE2` + `SCE1` + `SDR1`)
Applies a multi-point constraint $u_{x1} + u_{x2} = 0$ (eliminating the axial rigid-body mode via `MCE1`/`MCE2`) and planar `SPC`s (`T3, R1, R2`), verifying exact `MCE1`/`MCE2` reduction, `READ` eigenvalue extraction, and `SDR1` MPC back-expansion $\Phi_m = G_m \Phi_n$ against exact analytical axial and planar bending frequencies.
