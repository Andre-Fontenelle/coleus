# Implementation Plan: Commercial-Grade Rust SOL 103 Core Solver

This document defines the architecture, sparse numerical translation, memory/threading strategy, and phased roadmap to build a **commercial-grade NASTRAN SOL 103 core solver in Rust** capable of scaling to **1,000,000 DOFs on consumer hardware (16–32 GB RAM, 8–16 CPU cores)**, developed on macOS and deployed on Windows and Linux via a Python interface layer (`PyO3` + `maturin`).

It strictly preserves the **12-step NASTRAN DMAP workflow** documented in [`NASTRAN_SOL103_REVIEW.md`](NASTRAN_SOL103_REVIEW.md) and [`docs/`](docs/), as well as every hardened numerical invariant established in [`sol103_beam.py`](sol103_beam.py) and verified by [`tests/`](tests/).

---

## Locked Architectural Decisions

1. **Repository Layout:** The Rust Cargo workspace lives inside this repository under `rust/`, paired with a root `pyproject.toml` (`maturin`) so `maturin develop` installs the compiled Python extension (`_nastran_rs`) directly into `.venv` alongside [`server.py`](server.py) and [`sol103_beam.py`](sol103_beam.py).
2. **Sparse Direct Solver Backends (Split SPD vs. Indefinite Contract):**
   Because `faer` 0.24's sparse `intranode_lblt` pivots only within supernodes (no delayed pivots to parent supernodes), exposes no public inertia API, and ships AMD ordering only, the sparse direct solver interface is split into two explicit traits:
   - **`SpdFactor` (Cholesky $L L^T$):** Used for base shifts below the spectrum ($\sigma < \lambda_{\min}$, where $K_\sigma$ is SPD and inertia is trivially $(n, 0, 0)$) and for `RBMG2` ($K_{ll}$). Backed in **Phase 1** by **pure-Rust `faer` supernodal Cholesky** (exact pinned version behind our trait) paired with a **node-compressed fill-reducing ordering** passed via `SymmetricOrdering::Custom` — either vendored **METIS 5.x** (Apache-2.0, plain C99 via `cc`) or pure-Rust **geometric Nested Dissection** (decided by the Phase 0 SuiteSparse benchmark spike).
   - **`IndefiniteFactor` (Threshold-Pivoted $L D L^T$ with Delayed Pivots & Certified Inertia):** Required in **Phase 2** for interior shifts ($\sigma > \lambda_1$) and multi-shift Sturm sequence certification. Exposes `inertia() -> Option<Inertia>`, returning `None` (`UNCERTIFIED`) whenever any pivot is perturbed or regularized. Backed by **MUMPS** (CeCILL-C; exposes `INFOG(12)` negative pivots, `ICNTL(24)`/`ICNTL(28)` null-pivot detection, `ICNTL(25)` null-space basis, built-in METIS/SCOTCH/PORD orderings, and sequential out-of-core `ICNTL(22)`) — or **SPRAL SSIDS** (BSD-3) on Linux/macOS.
   - **Optional Commercial / Platform Accelerators:** **Intel oneMKL PARDISO** is strictly optional and **x86-64 Windows/Linux only** (Intel dropped macOS in oneMKL 2024.0 and has no Apple Silicon build), run with pivot perturbation disabled (`iparm(10) = 0`), `iparm(21) = 1`, and `iparm(14) > 0 => UNCERTIFIED`. **Panua PARDISO** is bring-your-own-license (BYOL) only and never bundled.

---

## 1. Repository Layout & Dual-Mode Design

A core tension exists between the educational explorer ([`server.py`](server.py), which inspects intermediate matrices like `KGG`, `GM`, `KFF`, `GO`, $L$, $D$) and a 1M-DOF commercial solver (where retaining intermediate matrices in RAM immediately OOMs a 16–32 GB machine).

The Rust core resolves this via two execution profiles sharing the same solver pipeline:

| Profile | Target Scale | Memory Behavior | Intended Consumer |
| :--- | :--- | :--- | :--- |
| **`SolveMode::Production`** (default) | Up to 1,000,000+ DOFs | **Drop-as-you-go ownership:** `KGG` dropped after Step 4; `MGG` dropped after Step 3 (keeping only 48 MB $V_M = M_{gg} D_g$); `KNN`/`MNN` dropped after Step 5 (unless multi-subcase); `K_ll` factor dropped before Step 8; old $L D L^T$ factor dropped before next Lanczos shift. | CLI, batch Python scripting, large-model binary visualizer streaming |
| **`SolveMode::Diagnostic`** (educational) | Small/medium models ($\le$ ~500–20k DOFs) | Snapshots requested intermediate blocks into an optional `DiagnosticRecorder`. For small models ($\le 500$ DOFs), dense `faer` `lblt` (or [`sol103_beam.py`](sol103_beam.py)) supplies `(P, L, D)` inspection matrices matching [`server.py`](server.py). | Existing Three.js educational inspector in [`server.py`](server.py) |

### Repository Directory Structure (Consolidated Workspace)

```text
nastran-solver2/
├── pyproject.toml                  # maturin PEP 517 build config pointing at rust/crates/nastran-py
├── sol103_beam.py                  # Golden Python reference oracle (differential testing & small dense inspector)
├── server.py                       # FastAPI backend (selects Python or Rust core)
├── web/                            # Three.js interactive frontend
├── docs/                           # Step 1–12 NASTRAN SOL 103 technical guides
├── tests/                          # Existing pytest suite + backend-parametrized parity harness
├── NASTRAN_SOL103_REVIEW.md        # Master technical review
├── RUST_SOL103_IMPLEMENTATION_PLAN.md
└── rust/                           # Rust Cargo Workspace
    ├── Cargo.toml                  # Workspace manifest (exact pinned `faer`, no `nalgebra`, no premature `ffi`)
    ├── Cargo.lock
    └── crates/
        ├── nastran-core/           # SoA mesh tables, typed set indices (GIdx..AIdx), USET, CORD2x, ScratchStore, Errors
        ├── nastran-bdf/            # BDF parser (IFP) -> produces nastran_core::Model
        ├── nastran-elements/       # Element library (EMG / EMA scatter / SDR2), stack arrays (no nalgebra)
        ├── nastran-linalg/         # SymCsc(u32), Factor(usize), SpGEMM, SpdFactor/IndefiniteFactor, Thick-Restart Block Lanczos
        ├── nastran-sol103/         # 12-Step DMAP orchestrator (Steps 1–12) + OFP (.f06) & binary/NPY/OP2 writers
        ├── nastran-py/             # PyO3 + rust-numpy bindings exposing `_nastran_rs` (thin frontend)
        └── nastran-cli/            # Standalone CLI binary composing `nastran-bdf` + `nastran-sol103` (thin frontend)
```

*(Note: `nastran-sol103` does **not** depend on `nastran-bdf` — it consumes `nastran_core::Model` directly so Python callers and `server.py` never pull in the BDF parser. `nastran-ffi` is deferred until a non-Python C ABI consumer exists; HDF5 output is written on the Python side via `h5py` rather than statically linking C HDF5.)*

### Workspace Dependency Graph

```mermaid
flowchart TD
    subgraph Frontends["Thin Interfaces"]
        PY["nastran-py (PyO3 + maturin)<br/>Contiguous NumPy outputs + server.py adapter"]
        CLI["nastran-cli<br/>Batch CLI (.bdf -> .f06 / binary / .op2)"]
    end

    subgraph CoreEngine["Rust Core Crates (rust/crates/*)"]
        BDF["nastran-bdf<br/>BDF Parser (IFP) -> Model"]
        SOL["nastran-sol103<br/>12-Step DMAP Orchestrator + OFP/Binary IO"]
        ELM["nastran-elements<br/>Element Kernels (EMG / EMA / SDR2)"]
        LA["nastran-linalg<br/>SymCsc, SpGEMM, Thick-Restart Block Lanczos"]
        CORE["nastran-core<br/>Model SoA, Typed Set Indices, USET, CORD2x, ScratchStore"]
    end

    subgraph Backends["Split Sparse Direct Solver Backends"]
        SPD["SpdFactor (Phase 1 Default)<br/>faer supernodal LLT + Custom Node-Compressed ND/METIS"]
        IND["IndefiniteFactor (Phase 2 Required)<br/>MUMPS (delayed pivots, INFOG(12) inertia, ICNTL(24/25), OOC)"]
        OPT["Optional x86-64 Win/Linux Feature<br/>oneMKL PARDISO (iparm(10)=0, iparm(14) guard) / Panua BYOL"]
    end

    PY --> SOL
    PY --> BDF
    CLI --> BDF
    CLI --> SOL
    BDF --> CORE
    SOL --> ELM
    SOL --> LA
    SOL --> CORE
    ELM --> CORE
    LA --> CORE
    LA --> SPD
    LA --> IND
    LA -.-> OPT
```

### Key Crate Responsibilities

1. **`nastran-core`**
   - Compact **Struct-of-Arrays (SoA)** model storage (`GridTable`, `CoordTable`, `MaterialTable`, `PropertyTable`) using `u32` internal sequential IDs (~36 bytes/grid vs. ~200+ bytes in Python).
   - **Typed index newtypes** (`GIdx`, `NIdx`, `FIdx`, `AIdx`, `LIdx`, `RIdx`) with explicit partition maps to eliminate cross-set indexing bugs at compile time.
   - NASTRAN `USET` bitmask (`bitflags`) classifying every DOF into `m, s (sb/sg), o, r, l` and unions `n, f, a, g`.
   - `CORD2R/C/S` coordinate transforms (`GP1`) with **standard MSC Nastran singularity fallback**: grids on the $z$-axis of a `CORD2C` ($r = 0$) or poles of a `CORD2S` ($\theta \in \{0, \pi\}$) emit a warning and fall back to the **basic rectangular displacement coordinate system** (never fatally aborting valid axisymmetric meshes).
   - `CancellationToken`, `ProgressSink`, `DeterminismConfig`, and `NastranError::Fatal(code, msg)` preserving standard NASTRAN error prefixes (`USER FATAL MESSAGE 9137`, `USER FATAL MESSAGE 2101`, `(GPSP/AUTOSPC)`, `(READ)`).
   - `ScratchStore`: **strictly for sequentially streamed objects** (locked eigenvectors across shifts, `GM`/`GO` panels, output streams) — never used for OS-paged random-access factorization.

2. **`nastran-bdf`**
   - Memory-mapped (`memmap2`) streaming parser (serial-first for simplicity and >300 MB/s throughput, negligible next to factorization time) supporting NASTRAN Executive Control, Case Control (`SUBCASE`, `METHOD`, `SPC`, `MPC`, `DISP`, `SPCFORCES`, `ELFORCE`, `MEFFMASS`, `PARAM` precedence), and Bulk Data in small-field (8-char), large-field (16-char `*`), and free-field (comma) formats, implicit exponents (`1.0-5`, `1.-5`, `D`), `+`/`*`/blank continuations, `$` comments, `SPCADD`/`MPCADD`, `ENDDATA`, and relative/cycle-checked `INCLUDE` files.

3. **`nastran-elements`**
   - Static/enum-dispatched element kernels using stack-allocated fixed-size arrays/slices (no `nalgebra`, no per-element heap churn).
   - Unified `ElementKernel` contract supporting both 6-DOF `GRID`s and 1-DOF `SPOINT`s (needed for `CBEAM` 7th warping DOF):
     - `dof_connectivity()` → symbolic sparsity & precomputed scatter map for `EMA`
     - `stiffness_local()` & `mass_local(coupmass)` → `EMG`
     - `transform_to_global(cstm)` → element frame + grid `CD` frame rotations
     - `recover_forces_and_stresses(u_global)` → `SDR2` (`OEF1`, `OES1`)

4. **`nastran-linalg`**
   - **Canonical sparse index contract** (matching `faer::sparse::Index`):
     - Assembled upper-triangle `SymCsc<f64, u32>` and rectangular `Csc<f64, u32>` (`u32` column pointers + `u32` row indices; `nnz << 4.29e9` for 1M DOFs).
     - Sparse factors use `usize` throughout (avoiding 32-bit overflow when fill-in `nnz(L) > 2^31 - 1`), with checked conversions to `i32`/`i64` strictly at C/Fortran FFI boundaries.
   - Precomputed **`K`/`M` union sparsity pattern** so $K_\sigma = K_{aa} - \sigma M_{aa}$ updates values in-place on a fixed symbolic structure analyzed once per run.
   - Parallel symbolic + numeric **SpGEMM** and single symmetric congruence product $T^T K T$.
   - Split `SpdFactor` and `IndefiniteFactor` traits + `ShiftInvertOperator` abstraction + **Thick-Restart Block Lanczos (`REIGL`)** engine.

5. **`nastran-sol103`**
   - Pure orchestration of Steps 1–12 with explicit ownership transfer (`move` semantics), optional multi-`SUBCASE` reuse of `KNN`/`MNN`, buffered `.f06` formatting (`OFP`), and flat binary / NPY / `.op2` writers.

6. **`nastran-py` & `nastran-cli`**
   - `PyO3` + `maturin` (`abi3-py310`, `rust-numpy`) allocating exported arrays as **contiguous column-major `Vec<f64>`** (avoiding `faer::Mat` SIMD-padded column strides during `into_pyarray`), releasing the GIL via `py.allow_threads` and polling `py.check_signals()` at phase/Lanczos-step boundaries.

---

## 2. Faithful 12-Step Sparse Translation (`sol103_beam.py` → Rust)

Every step preserves the mathematical semantics and edge-case defenses in `docs/step01–step12.md` and `tests/test_round1–5_bucket1.py`, while replacing dense $O(n^2)$/$O(n^3)$ operations with sparse $O(\text{nnz})$ algorithms suitable for 1M DOFs.

| Step | DMAP Modules | Current Dense Approach (`sol103_beam.py`) | Commercial 1M-DOF Sparse Rust Implementation | Key Edge Cases Preserved |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `IFP`, `GP1`–`GP4`, `TA1` | Python dataclasses + dicts; `USetTable` lists of indices | Streaming `mmap` BDF parser (`nastran-bdf`) or Python model builder; SoA tables; `CORD2R/C/S` → `BGPDT` & `CSTM`; compact `USET` bitmask + typed index maps | Reject conflicting `MPC`/`SPC`/`OMIT`/`SUPORT` cleanly; `CORD2C`/`CORD2S` axis/pole fallback to basic rectangular `CD` + warning; `SPOINT` support; `nu <= -1` & zero-length guards |
| **2** | `EMG` | Python loop storing dense `ElementRecord` objects | **Matrix-free / streaming `EMG`:** compute $k_e, m_e$ on-the-fly in parallel chunks during `EMA` and `SDR2` (never materialize all $k_e, m_e$ in RAM at 1M DOFs; cache only in `Diagnostic` mode) | Scale-invariant `CBAR` collinearity check; `COUPMASS <= 0` lumped vs. `> 0` consistent; exact `CONM2` offset Steiner inertia; Timoshenko shear $K_1, K_2$ |
| **3** | `EMA`, `GPWG` | Dense scatter-add into `KGG`, `MGG`; dense $n_g \times 6$ `D_g` | **Deterministic parallel sparse `EMA`:** (1) Symbolic pass builds upper-triangle `SymCsc<f64, u32>` pattern + precomputed element-to-`nnz` scatter map; (2) Row-owner parallel `rayon` pass summing each entry in **element-ID order** (bitwise identical across thread counts, zero COO spike). **`GPWG`:** computes $V_M = M_{gg} D_g$ ($n_g \times 6$, 48 MB at 1M DOFs) via 6 SpMVs and $M_0 = D_g^T (V_M / w_m)$. **Save $V_M$ for Step 11 `MEFFMASS` and drop `MGG` after Step 4** (or Step 3 if $m = \emptyset$)! | `PARAM,WTMASS` divided out in `GPWG` (original input units); `GRDPNT = -1` skips `GPWG` (still computes $V_M$ only if `MEFFMASS` requested); $6 \times 6$ principal mass axes $S$, CG, parallel-axis shift to $I(S)$, principal inertias $I(Q)$ |
| **4** | `MCE1`, `MCE2` | Dense `lu_factor(R_mm)` + 4-block dense congruence | **`MCE1`:** Decompose $R_{mm}$ into connected components via BFS; solve each independent `MPC`/`RBE2`/`RBE3` cluster in parallel at **$O(c^3)$ dense / $O(\text{nnz}_c)$ sparse** with per-cluster equilibrated condition estimation. Build `RBE2`/`RBE3` $G_m$ in Basic and transform to each grid's `CD` frame. **`MCE2`:** Single symmetric triple product $K_{nn} = T^T K_{gg} T$ where $T = [I_n; G_m]$; emit clique-size warning (with `RBE` ID) above threshold. **Drop `KGG` & `MGG`**; spill `GM` to `ScratchStore` if large. *(Defer `RIGID=LAGRAN` until Phase 2 `IndefiniteFactor` is proven.)* | Scale-invariant equilibration on $R_{mm}$ before rank/singularity rejection; tiny MPC coefficients handled without unit distortion |
| **5** | `GPSP`, `SCE1` | Dense slicing of $3 \times 3$ blocks + dense partition `KFF`, `KSF` | **`GPSP`:** Parallel `rayon` sweep extracting each grid's $3 \times 3$ translational & rotational diagonal blocks directly from `KNN` sparse rows; analytic/Jacobi $3 \times 3$ symmetric eigensolve (`epzero = 1e-8`). **`SCE1`:** Linear-time $O(\text{nnz})$ partition into `KFF`, `MFF`, `KSF`, `MSF`. **Drop `KNN`, `MNN`** (unless multi-`SUBCASE`); **keep tiny `KSF`/`MSF` in RAM** | `AUTOSPC` never constrains `SUPORT` DOFs; warns if an `OMIT` DOF is reclassified to `s_g`; deduplicates 2D nullspaces & warns on skewed diagonal blocks; emits full `GPST` table |
| **6** | `SMP1`, `SMP2` | Dense `la.solve(K_oo, -K_oa)` | Pass-through ($O(0)$) when $o = \emptyset$ (standard for 1M-DOF Lanczos). When $o \ne \emptyset$: in `Production` mode, enforce a **hard budget cutoff on $n_o \cdot n_a$** (fatal error recommending Lanczos without `OMIT` or future ACMS/CMS) because $G_o = -K_{oo}^{-1} K_{oa}$ and $M_{aa}$ are generally dense; never form dense $G_o$ for large $n_a$. Drop `KFF`, `MFF`; store `GO` until Step 10 | Empty $a$-set fatal error; singular $K_{oo}$ fatal error; exact condensation when $o$-set is massless; preserves `AUTOSPC`-reclassifies-`OMIT` warning |
| **7** | `RBMG1`–`RBMG4` | Dense `la.solve(K_ll, -K_lr)` | Exact NASTRAN `RBMG2`–`RBMG4` when `SUPORT` ($r$-set) is active: **performs one full sparse `SpdFactor` factorization of $K_{ll}$** (same time & RAM as one Lanczos shift), solves $n_r \le 6$ RHS for `DM`, computes exact Schur complement `X` $= K_{rr} + K_{rl} D$, `EPSILON`, and `MR`, and **immediately drops the $K_{ll}$ factor before Step 8** so two factors never coexist. *(Optional separate factorization-free `PARAM,GROUNDCHECK` computes $D_g^T K_{gg} D_g$ independently.)* | Handles empty $l$-set (`n_l == 0`), singular $K_{ll}$ fatal (`RBMG2`), redundant `SUPORT` ($n_r > 6$), and exact rigid-body strain-energy ratio `EPSILON` pass/fail check (`test_r1_h3`) |
| **8** | `READ`, `REIGL`, `DCMP`, `FBS` | Dense equilibrated `eigh(M_aa)` + `eigsh` / `eigh` + single-shift dense `ldl` Sturm check | **Thick-Restart Multi-Shift Block Lanczos ($b_{\max} = 7$, adaptive $b_k \le \operatorname{rank}$)** with Ritz-vector purification, certified Sylvester Sturm trust intervals, and two-stage scale-invariant `9137` detection (detailed in Section 3) | Exact `USER FATAL MESSAGE 9137`; zero $\operatorname{null}(M)$ Rayleigh contamination (`test_c1_lanczos_flywheel`); adaptive $b_k$ when $\operatorname{rank}(M) < 7$ (`test_r1_h1`); RB-noise shift guard; Rayleigh refinement; explicit negative eigenvalues; degenerate cluster Sturm certification; small-model dense fallback ($n_a \le 500$) |
| **9** | `READ`, `MODERS` | Dense `Phi_a.T @ M_aa @ Phi_a` | Sparse-dense product $W = M_{aa} \Phi_a$ ($n_a \times n_{\text{modes}}$), followed by small BLAS `GEMM` $\Phi_a^T W$. Supports `NORM = MASS`, `MAX`, and `POINT` | Exact generalized mass/stiffness consistency; off-diagonal $M$-orthogonality diagnostic |
| **10** | `SDR1` | Dense matrix merges & `G_m @ Phi_n` | Sparse-dense back-expansion ($\Phi_o = G_o \Phi_a$, zero-insert $\Phi_s$, $\Phi_m = G_m \Phi_n$) loaded sequentially from `ScratchStore` in mode chunks if $n_{\text{modes}}$ is large | Exact reversal of Steps 4–6; zero copy when $o = \emptyset$ or $m = \emptyset$ |
| **11** | `SDR2`, `GPF`, `MEFFMASS` | Dense `K_sf @ Phi_f`, element loop, dense `M_gg @ D_g` | **SPC Forces (`OQG1`):** Sparse-dense $Q_s = K_{sf}\Phi_f - M_{sf}\Phi_f\Lambda$ (using in-RAM `KSF`/`MSF`). **Element Forces/Stresses (`OEF1`/`OES1`):** Parallel `rayon` loop recomputing $k_e^{\text{local}} T_e \Phi_{g,e}$ (no stored `KELM`). **`MEFFMASS`:** Tiny dense dot products $\Gamma = \Phi_g^T V_M / m_i$ using the 48 MB $V_M = M_{gg} D_g$ saved in Step 3 (`MGG` already dropped!) | Exact `MEFFMASS` sum rule for both lumped and consistent mass; `WTMASS`-scaled denominator matching MSC Nastran; raw local forces & engineering resultants |
| **12** | `OFP` | Python string formatting | Buffered `BufWriter` `.f06` output + flat binary / NPY / `.op2` writers (HDF5 written in Python via `h5py`) | Identical `.f06` section layout (`GPWG`, `LAMA`, `OUGV1`, `OQG1`, `OEF1`, `MEFFMASS`) + non-blocking binary streaming for 1M-DOF outputs |

---

## 3. Deep Dive: Scaling Step 8 (`READ` / `REIGL`) to 1,000,000 DOFs

In [`sol103_beam.py`](sol103_beam.py), Step 8 runs dense `la.eigh(M_eq)` to identify $\operatorname{null}(M_{aa})$ and condense massless DOFs via a dense Schur complement. At $n_a = 10^6$, dense `eigh(M_aa)` is impossible ($O(n^3)$). Our sparse `REIGL` design achieves identical mathematical guarantees in $O(\text{nnz})$:

### 3.1 Semi-Definite Mass Matrices ($M_{aa} \succeq 0$) & Ritz-Vector Purification
Vectors in $\operatorname{null}(M_{aa})$ have zero $M$-norm, so $M$-inner-product reorthogonalization is blind to $\operatorname{null}(M_{aa})$ components re-injected by finite-precision `FBS` roundoff (the exact failure mode of `test_c1_lanczos_flywheel_unconverged_certified_as_verified`). To prevent Rayleigh-quotient contamination without forming dense Schur complements:
1. **Range-purified start block:** Initialize $Q_1 \leftarrow M\text{-orthonormalize}(A_\sigma R)$ so the starting block lies in $\operatorname{Range}(A_\sigma)$.
2. **Ritz-vector purification (Ericsson–Ruhe / Nour-Omid–Parlett):** Before computing Rayleigh quotients, apply one extra `FBS` to every converged Ritz block:
   $$x_i \leftarrow \frac{1}{\theta_i} A_\sigma (Q_m s_i)$$
   For any coordinate-aligned massless DOF block $z$ ($M_{zz} = 0, M_{zm} = 0$), applying $A_\sigma = (K_{aa} - \sigma M_{aa})^{-1} M_{aa}$ automatically enforces the **exact static condensation constraint** $K_{zz} x_z + K_{zm} x_m = 0$ to machine precision without ever forming $G_z$ or factoring $K_{zz}$ separately!
3. **Mode-relative residual & contamination gate:** Accept a mode only if the **mode-relative residual** $\|K_{aa}\phi_i - \lambda_i M_{aa}\phi_i\| / (|\lambda_i|\,\|M_{aa}\phi_i\|) \le 10^{-6}$ (never Frobenius-normalized!) and the $\operatorname{null}(M)$ $K$-energy contamination ratio is negligible.
4. **Adaptive block size & rank-revealing $M$-orthonormalization:**
   - Default block size is **$b = 7$** — mathematically grounded in Grimes, Lewis & Simon (SIMAX 1994) and MSC Nastran because unconstrained 3D models possess a **multiplicity-6 degenerate rigid-body cluster** at $\lambda = 0$ ($\theta = -1/\sigma$), requiring $b \ge 6$ to capture all 6 rigid-body modes in a single block without relying on roundoff/deflation restarts, with $b = 7$ ($6 + 1$) also maximizing Level-3 BLAS and I/O efficiency.
   - Use **rank-revealing $M$-orthonormalization** (pivoted Cholesky-QR / SVQB with deflation) and shrink $b_k \le \min(7, \operatorname{rank})$ cleanly when $\operatorname{rank}(M_{aa}) < 7$ (`test_r1_h1`).
   - For coordinate-aligned lumped mass, the finite-spectrum dimension is exact (`count(M_row != 0)`). For general congruence-reduced $M_{aa}$ above the dense threshold ($n_a > 500$), cap the Krylov dimension conservatively and refuse full-spectrum requests cleanly.

### 3.2 Equilibration & Two-Stage Scale-Invariant `USER FATAL MESSAGE 9137` Detection
1. **Diagonal congruence equilibration (with zero-diagonal guard):** Compute $s_i = 1/\sqrt{d_i}$ where $d_i = |K_{ii}| + |\sigma||M_{ii}|$ if positive, falling back to $\max_j(|K_{ij}| + |\sigma||M_{ij}|)$ (`row_max`) or `1.0` if identically zero (porting [`sol103_beam.py`](sol103_beam.py) L73–94 so zero-diagonal rows never divide by zero). Congruence $S K_\sigma S$ preserves exact Sylvester inertia; every `FBS` solves $S K_\sigma S y = S b$ and unscales $x = S y$.
2. **Two-stage `9137` detection (never decided from raw pivot magnitude alone):**
   - *Stage 1 (Candidate generation):* Factor the base shift ($\sigma < 0$) using **`SpdFactor` (Cholesky)**. For PSD $K, M$ and $\sigma < 0$, $K_\sigma$ is SPD iff no massless mechanism exists. Cholesky success certifies zero mechanisms immediately at zero extra cost! Cholesky breakdown (or MUMPS `ICNTL(24)` null-pivot detection on indefinite runs) maps to a *candidate* rather than surfacing a raw backend error (`test_r1_h2`).
   - *Stage 2 (Scale-invariant Rayleigh confirmation):* Generate candidate null vectors via a few steps of inverse iteration on a positively regularized factor (`faer` `LdltRegularization` with all signs `+` and tiny $\delta$, or MUMPS `ICNTL(25)`). Raise `USER FATAL MESSAGE 9137` **only if both equilibrated Rayleigh ratios hold**:
     $$\rho_K = \frac{x^T K_{aa} x}{x^T |\operatorname{diag} K_{aa}| x} \le 10^{-11} \qquad \text{AND} \qquad \rho_M = \frac{x^T M_{aa} x}{x^T |\operatorname{diag} M_{aa}| x} \le 10^{-12}$$
     Reporting dominant DOF labels via the exact `>= 0.25 * max(|x|)` rule preserves both `test_r1_h2` (catches true mechanisms) and `test_r4_c1` (zero false positives on $L/h = 3000$, $\kappa(K) \sim 10^{13}$ slender beams).

### 3.3 Thick-Restart Multi-Shift Block Lanczos & Certified Sturm Trust Intervals
- **Orthogonalization & bounded memory:** Use **Thick-Restart Block Lanczos** with a bounded active basis size $m_{\max}$ derived from `MemoryBudgetGuard`, **full DGKS two-pass $M$-reorthogonalization** inside the active basis, and external $M$-orthogonalization against converged **locked vectors** (streamed sequentially from `ScratchStore` when mode counts are high).
- **Shift placement & probe budget:** Port [`sol103_beam.py`](sol103_beam.py)'s relative gap ($\ge 10^{-5}$ from all Ritz estimates), midpoint placement, and RB-noise `safe_cap` / 10×-growth rules, bounded by an explicit **factorization probe budget** so a pathological model never loops silently.
- **Certified trust intervals & recovery of missed roots:**
  - Every Sturm endpoint $\nu(\sigma_k)$ must come from an unperturbed, delayed-pivot `IndefiniteFactor` (`inertia() -> Some(...)`) or SPD Cholesky ($\nu = 0$). If any pivot was perturbed/regularized (e.g., MKL PARDISO `iparm(14) > 0`) or the probe budget is exhausted, the run reports **`UNCERTIFIED`**, never `VERIFIED`.
  - When $\nu(\sigma_{k+1}) - \nu(\sigma_k)$ exceeds the converged modes in $(\sigma_k, \sigma_{k+1})$ (including clusters of multiplicity $> b$, such as cyclic-symmetric rotors), bisect only to localize the gap and **restart Block Lanczos at an interior shift with a fresh random block $M$-deflated against all locked vectors** until every root in the trust interval is certified.
- **Refinement & small-model fast path:** Finish with Rayleigh quotient refinement and scale-invariant rigid-body / negative-eigenvalue classification. Keep a dense `faer` symmetric generalized eigensolver fallback for $n_a \le 500$.

---

## 4. Realistic Memory Budget, Out-of-Core Scope & Threading

### Complete Peak RAM Budget at 1,000,000 DOFs

Accounting for **all concurrently live allocations** during Step 8 (with `MGG` dropped after Step 3/4, `K_ll` dropped before Step 8, and `KSF`/`MSF` kept in RAM):

| Live Structure at Peak | 1M-DOF Shell (167k `CQUAD4`, 100 modes) | 1M-DOF 3D Solid (333k `CTETRA10`, 100 modes) | Notes / Scaling with Mode Count $n_d$ |
| :--- | :---: | :---: | :--- |
| Mesh SoA + `USET` + $V_M$ + `KSF`/`MSF` | ~0.25 GB | ~0.35 GB | `MGG` dropped after Step 3; $V_M = M_{gg}D_g$ is only 48 MB |
| `K_aa` + `M_aa` + $K_\sigma$ values (union pattern) | ~1.2 GB | ~1.5 GB | `K` and `M` live for Rayleigh quotients & residuals |
| **Sparse Factor $L$ (ND/METIS ordering)** | **2.0 – 5.0 GB** | **10.0 – 24.0 GB** | Dominant term; requires node-compressed ND/METIS |
| Supernodal / Multifrontal Front Workspace | 0.5 – 1.0 GB | 1.0 – 4.0 GB | Scales as $f^2 \cdot 8$ B per concurrent subtree |
| Active Lanczos Basis $Q$ + $M Q$ Cache ($m_{\max} \le 128$) | ~2.0 GB | ~2.0 GB | Bounded via thick restart (`MemoryBudgetGuard`) |
| Locked Eigenvectors ($n_d \times 8$ MB) | 0.8 GB (100 modes) | 0.8 GB (100 modes) | **Scales linearly:** 1000 NVH modes = 8.0 GB (streamable via `ScratchStore`) |
| **Realistic In-Core Peak RAM** | **~7 – 10 GB** | **~16 – 33+ GB** | `MCE2` transient (2–3× `nnz(K)`) & Step 7 `K_ll` factor run sequentially, never concurrently with Step 8 |

### Explicit Consumer-Hardware Targets & Out-of-Core Honesty

- **1M-DOF shell models ($\le 300$ modes):** Fits comfortably in-core on **16 GB RAM** (~7–12 GB peak).
- **1M-DOF 3D solid models ($\le 100$ modes):** Fits in-core on **32 GB RAM** (depending on aspect ratio and ND/METIS separator size).
- **1M-DOF 3D solids on 16 GB RAM, or $> 300$ modes (NVH):** **Explicitly out of scope for in-core Phases 1–3.** OS-paged `memmap2` is *not* a valid out-of-core factorization strategy (random panel updates cause page-fault thrashing, and even sequential OOC `FBS` on a 20 GB factor reads ~1.6 TB/shift). Real support for that regime comes from **MUMPS sequential OOC (`ICNTL(22)`)** in Phase 2+ and future **Automated Component Mode Synthesis (`ACMS` / AMLS)** on the post-Phase 5 roadmap.
- **`MemoryBudgetGuard`:** Uses the **exact symbolic `nnz(L)` and supernode sizes** from `analyze()` plus a delayed-pivot headroom multiplier (MUMPS `ICNTL(14)`-style) checked against OS/cgroup-aware memory limits (`vm_statistics64` on macOS, `MEMORYSTATUSEX` on Windows, `MemAvailable` + cgroup v2 `memory.max` on Linux), aborting cleanly with a diagnostic before OS swap thrashing.

### Threading & Reproducibility Contract

- **Deterministic parallel `EMA`:** Precompute an element-to-`nnz` scatter map, partition by row owner, and accumulate each matrix entry in deterministic **element-ID order**. This guarantees bitwise-identical $K$ and $M$ across 1, 8, and 16 threads (preventing ulp flips near `GPSP` `EPZERO`) and eliminates thread-local COO RAM spikes.
- **Zero thread-pool contention:** `faer` already runs on `rayon`, so Phase 1 has a single shared thread pool (`SolveConfig::num_threads`, defaulting to physical cores). Inside [`server.py`](server.py), wrap Rust calls with `threadpoolctl` to cap NumPy's OpenBLAS/MKL threads; optional OpenMP/MKL builds set `OMP_WAIT_POLICY=PASSIVE` to prevent `KMP_BLOCKTIME` spin-wait stealing.
- **Reproducibility contract:**
  1. **Bitwise reproducible** for the same compiled binary, same thread count, and fixed seed (`103`).
  2. **Tolerance reproducible** across different thread counts and OS/ISAs (Apple Silicon FMA vs. x86 AVX2 vs. SSE2), with degenerate mode clusters compared via **principal angles between subspaces**.

---

## 5. Phased Implementation Roadmap

### Phase 0: Backend Spike, `rust/` Workspace & Re-Specced Parity Harness
**Goal:** Validate sparse factorization scaling on real 3D structural matrices *before* locking Phase 1–2 dependencies, establish the 6-crate workspace under `rust/`, and set up cross-platform native CI.
- [ ] **Go/No-Go Backend Spike (First Task):** Benchmark public SuiteSparse structural stiffness matrices (`audikw_1`, `ldoor`, `inline_1`, `Emilia_923`, `Fault_639`) with diagonal mass and shifted interior indefinite variants. Measure `nnz(L)`, factorization time, peak RSS, 7-RHS `FBS` time, and inertia correctness against MUMPS for: `faer`-AMD, `faer` + node-compressed METIS `Custom`, `faer` + geometric ND `Custom`, and MUMPS. Lock the Phase 1 ordering choice on measured numbers.
- [ ] Initialize the consolidated Cargo workspace under `rust/` (`nastran-core`, `nastran-bdf`, `nastran-elements`, `nastran-linalg`, `nastran-sol103`, `nastran-py`, `nastran-cli`; pin `faer` to an exact version).
- [ ] Add root `pyproject.toml` (`maturin`, `abi3-py310`, `PyO3`, `rust-numpy`) building directly into `.venv`.
- [ ] Set up **native** GitHub Actions CI matrix (`macos-latest` ARM64, `ubuntu-latest` x86_64, `windows-latest` MSVC x86_64 — no `cargo-zigbuild` for Windows MSVC) plus `cargo-deny` license auditing (allowlist: MIT, Apache-2.0, BSD-2/3; CeCILL-C tracked explicitly for MUMPS).
- [ ] **Re-spec the pytest parity harness:** Define a shared `Sol103ResultView` protocol and split [`tests/`](tests/) into:
  1. *Backend-parametrized invariant tests* (`backend ∈ {python, rust}`),
  2. *Python-only implementation tests* (monkeypatched `eigsh`, frontend JS, doc checks), and
  3. *Rust `fault-injection` feature tests* replacing the `eigsh` saboteurs.

### Phase 1: Core 12-Step Sparse SOL 103 MVP (`CBAR` + `CONM2`, `SpdFactor` on `faer`)
**Goal:** Achieve full numerical and behavioral parity with [`sol103_beam.py`](sol103_beam.py) across all 12 steps using the sparse architecture, node-compressed `Custom` ordering, and pure-Rust `faer` supernodal Cholesky.
- [ ] **`nastran-core`:** SoA model tables, typed set indices (`GIdx..AIdx`), `USET` bitmask, `CORD2R/C/S` (`GP1` with standard MSC axis/pole fallback to basic rectangular + warning), `DiagnosticRecorder`, `CancellationToken`.
- [ ] **`nastran-elements`:** `CBAR` (Euler–Bernoulli + Timoshenko shear $K_1, K_2$, lumped & consistent mass, scale-invariant collinearity guard) and `CONM2` (CG offset Steiner inertia), supporting `SPOINT`s in `dof_connectivity()`.
- [ ] **`nastran-linalg`:** `SymCsc<f64, u32>`, `K`/`M` union pattern, deterministic row-owner scatter-map `EMA`, single triple-product `SpGEMM` ($T^T K T$), `FaerSpdCholesky` + `Custom` node-compressed ordering, dense `faer` `lblt`/`eigh` for $n_a \le 500$, and single-shift Block Lanczos with Ritz-vector purification + two-stage `9137` detection.
- [ ] **`nastran-sol103`:** Full Steps 1–12 (`GPWG` saving $V_M$ and dropping `MGG`, `MCE1/2`, `GPSP/SCE1`, `SMP1/2` with budget guard, exact `RBMG1-4` dropping $K_{ll}$ before Step 8, `READ`, `MODERS`, `SDR1`, `SDR2`/`MEFFMASS`, `OFP`).
- [ ] **Exit Gate:** All 3 analytical verification cases in [`sol103_beam.py`](sol103_beam.py), 100% of backend-parametrized invariant tests from `tests/test_round1..5_bucket1.py` (under backward-error, RB-count, and principal-angle subspace criteria), and all Rust `fault-injection` Sturm tests pass.

### Phase 2: Certified Multi-Shift Block Lanczos, `IndefiniteFactor` (MUMPS) & BDF Parser
**Goal:** Unlock certified interior multi-shift modal extraction on 3D solids and real NASTRAN `.bdf` ingestion.
- [ ] Integrate **MUMPS** behind `IndefiniteFactor` (with `INFOG(12)` certified inertia, `ICNTL(24)`/`ICNTL(25)` null-pivot detection, `ICNTL(14)` headroom, and optional `ICNTL(22)` OOC; document Windows MSVC Fortran toolchain via `ifx`/MinGW ABI in CI). Optionally add x86-64 Windows/Linux `oneMKL PARDISO` (`iparm(10) = 0`, `iparm(14) > 0 => UNCERTIFIED`, LP64/ILP64 `mkl_rt`).
- [ ] Upgrade Step 8 `REIGL` to **Thick-Restart Multi-Shift Block Lanczos ($b_{\max} = 7$, adaptive $b_k$)** with DGKS two-pass reorthogonalization, sequentially streamed locked-vector deflation (`ScratchStore`), interior-shift restarts for missed Sturm clusters/multiplicity $> b$, and probe budgeting.
- [ ] Implement `nastran-bdf`: full small/large/free-field deck parser (`1.0-5` implicit exponents, `D`, `+`/`*`/blank continuations, `INCLUDE`, `SPCADD`/`MPCADD`, `PARAM` precedence, multi-`SUBCASE` support keeping `KNN`/`MNN` alive when `subcases.len() > 1`).
- [ ] **Exit Gate:** Certified multi-shift Sturm extraction on a **$\ge$ 250k-DOF 3D solid stiffness** (SuiteSparse matrix or synthetic `CHEXA8` block) with interior shifts placed between known eigenvalues, a forced degenerate cluster of multiplicity 12, and measured peak RSS within 10% of the `MemoryBudgetGuard` symbolic estimate.

### Phase 3: Commercial Element Library & Rigid Constraints
**Goal:** Expand to industrial aerospace, automotive, and mechanical structural models without element-formulation numerical traps.
- [ ] **1D Enhancements:** `CBEAM` (rigid-link `WA`/`WB` offsets on both $K$ and $M$, element-level `PA`/`PB` pin-flag condensation, shear-center vs. neutral-axis & mass CG offsets, 7th warping `SPOINT` DOF), `CROD`/`CONROD`, `CELAS1/2`, `CBUSH`.
- [ ] **Rigid & Multi-Point Elements:** `RBE2` and `RBE3` formulated in Basic and transformed to each grid's `CD` frame (tested on cylindrical/spherical `CD`), with clique-size warnings; optional `RIGID=LAGRAN` gated on `IndefiniteFactor`.
- [ ] **2D Shell Elements:**
  - `CQUAD4` (MITC4 with **warping rigid-offset correction** for exact zero-energy RB modes, and a documented `K6ROT` drilling stiffness policy tested against curved-shell `AUTOSPC`/`9137`).
  - `CTRIA3` (Mindlin-compatible formulation avoiding CST in-plane locking and DKT/Mindlin mismatch).
  - `PSHELL` and `PCOMP` (full $A, B, D$ unsymmetric layup coupling, `Z0`/`ZOFFS`, transverse shear from `G1Z`/`G2Z` with blank = rigid in shear per MSC, `NSM` & layer density), plus `OES1` stress recovery.
- [ ] **3D Solid Elements:**
  - `CHEXA8` using **incompatible modes (QM6/EAS) + B-bar** (shear & volumetric locking free, **zero hourglass modes**); `CHEXA20`; `CPENTA6`/`CPENTA15`.
  - `CTETRA10` using **HRZ diagonal mass lumping** (never row-sum, which produces negative corner masses $\int N_{\text{corner}}\,dV = -V/120 < 0$) + mid-node Jacobian checks; `CTETRA4` supported for legacy meshes but excluded from coarse-mesh accuracy gates.
- [ ] **Exit Gate:** Pass **NAFEMS Free Vibration Benchmarks** (`FV2`, `FV4`, `FV12`, `FV15`, `FV16`, `FV22`, `FV32`, `FV41`, `FV52`) on the official NAFEMS reference meshes and target tolerances (and pass element patch + relative zero-energy RB tests $< 10^{-12} \|k_e\|$).

### Phase 4: `server.py` Integration, Binary Streaming & Output Formats
**Goal:** Connect `nastran-py` seamlessly to [`server.py`](server.py) and external post-processors without Python/JSON memory blowups.
- [ ] Wire `_nastran_rs` into [`server.py`](server.py) behind a backend selector, limiting NumPy BLAS threads via `threadpoolctl` during Rust execution and preserving `Diagnostic` mode (dense `faer` `lblt` or `sol103_beam.py`) for small educational models ($\le 500$ DOFs).
- [ ] Add packed binary streaming (`Float32Array`/`Uint32Array` mesh + mode shapes) for the Three.js visualizer so `Production` mode never hits `server.py`'s `.tolist()` JSON serialization path.
- [ ] Expose phase-boundary progress and `CancellationToken` (`py.allow_threads` + `py.check_signals()`), documenting that individual `faer`/MUMPS numeric factor calls are atomic.
- [ ] Write `.f06`, flat binary/NPY, and `.op2` (validated against `pyNastran`) from Rust; write HDF5 on the Python side via `h5py`.

### Phase 5: 1M-DOF Stress Testing, Optimization & Cross-Platform Release
**Goal:** Verify consumer-hardware ceilings and ship clean cross-platform wheels.
- [ ] **Consumer-Hardware 1M-DOF Benchmarks:**
  - 1M-DOF thin-walled shell (`CQUAD4`, $\le 300$ modes) within **16 GB RAM** peak RSS.
  - 1M-DOF 3D solid (`CTETRA10`/`CHEXA8`, $\le 100$ modes) within **32 GB RAM** in-core (and verify clean `MemoryBudgetGuard` trigger / MUMPS OOC behavior on 16 GB).
- [ ] **Profiling:** Flamegraph (`cargo flamegraph` / macOS Instruments) `EMA`, `SpMV`, `FBS`, and `SDR2`; tune `rayon` chunking and cache locality.
- [ ] **Release Packaging:** Automated native wheel builds (`manylinux`, `win_amd64` MSVC, `macosx_arm64`/`x86_64`) via GitHub Actions + `maturin`; optional `libloading` for x86-64 `mkl_rt` (explicit LP64/ILP64 + threading-layer config).

---

## 6. Verification & Quality Assurance Matrix

| Test Layer | Scope | Acceptance Criteria |
| :--- | :--- | :--- |
| **Unit & Property Tests (`cargo test`)** | Coordinate transforms (`CORD2C`/`CORD2S` axis/pole fallback), element symmetry/PSD, patch tests, `USET` typed indices, `SpGEMM`, Sylvester inertia | Every element passes patch tests and 6 zero-energy rigid-body modes **relative to $\|k_e\|$** ($\|k_e \phi_{\text{rb}}\| / (\|k_e\| \|\phi_{\text{rb}}\|) < 10^{-12}$); `SymCsc` invariants verified in debug builds |
| **Golden Parity Suite (`pytest`)** | Backend-parametrized invariants from `tests/test_round1..5_bucket1.py` + 3 analytical cases in `sol103_beam.py` + Rust `fault-injection` Sturm tests | Elastic modes satisfy backward-error bound $|\lambda_R - \lambda_P| \le c\,\epsilon\,(\|K\| + |\lambda|\|M\|)$ with $\phi^T M \phi = 1$; exact RB count & classification; degenerate clusters verified by principal angles; exact `9137` / `AUTOSPC` / `WTMASS` / `MEFFMASS` / `RBMG` invariants |
| **NAFEMS Validation** | `CBAR`/`CBEAM`, `CQUAD4`/`CTRIA3`/`PCOMP`, `CHEXA8`/`CHEXA20`/`CTETRA10`, `RBE2`/`RBE3` | Match published NAFEMS reference targets on the official NAFEMS reference meshes |
| **Memory, Concurrency & Determinism Audits** | 100k → 1M DOF synthetic shell & 3D solid meshes + SuiteSparse spike matrices | Peak RSS within 10% of symbolic `MemoryBudgetGuard` prediction; bitwise-identical $K, M$ across 1 vs. 8 vs. 16 threads; tolerance & principal-angle reproducibility across macOS ARM, Linux x86-64, and Windows MSVC |
