# Implementation Plan: Commercial-Grade Rust SOL 103 Core Solver

This document defines the architecture, sparse numerical translation, memory/threading strategy, and phased roadmap to build a **commercial-grade NASTRAN SOL 103 core solver in Rust** capable of scaling to **1,000,000 DOFs on consumer hardware (16–32 GB RAM, 8–16 CPU cores)**, developed on macOS and deployed on Windows and Linux via a Python interface layer (`PyO3` + `maturin`).

It strictly preserves the **12-step NASTRAN DMAP workflow** documented in [`NASTRAN_SOL103_REVIEW.md`](NASTRAN_SOL103_REVIEW.md) and [`docs/`](docs/), as well as every hardened numerical invariant established in [`sol103_beam.py`](sol103_beam.py) and verified by [`tests/`](tests/).

---

## Locked Architectural Decisions

1. **Repository Layout:** The Rust Cargo workspace lives inside this repository under `rust/`, paired with a root `pyproject.toml` (`maturin`) so `maturin develop` installs the compiled Python extension (`_nastran_rs`) directly into `.venv` alongside [`server.py`](server.py) and [`sol103_beam.py`](sol103_beam.py).
2. **Sparse Direct Solver Backends (Split SPD vs. Indefinite Contract & Clean Core Wheel):**
   Because `faer` 0.24's sparse `intranode_lblt` pivots only within supernodes (no delayed pivots to parent supernodes), exposes no public inertia API, and ships AMD ordering only, the sparse direct solver interface is split into two explicit traits:
   - **`SpdFactor` (Cholesky $L L^T$ — Phase 1 Core Wheel):** Used for base shifts below the spectrum ($\sigma < \lambda_{\min}$, where $K_\sigma$ is SPD and inertia is $(n, 0, 0)$) and for SPD `RBMG2` ($K_{ll}$). Backed by **pinned pure-Rust `faer` supernodal Cholesky** paired with a **node-compressed fill-reducing ordering** passed via `SymmetricOrdering::Custom` — vendored **METIS 5.x** (Apache-2.0, plain C99 via `cc`) or pure-Rust **geometric Nested Dissection** (locked by the Phase 0 SuiteSparse spike). For $n_a > 500$, **Phase 1 certifies lower Sturm endpoints only (`LOWER_CERTIFIED`)**; `V1 > 0` bands and upper Sturm certification are dense-only ($n_a \le 500$) until `IndefiniteFactor` lands.
   - **`IndefiniteFactor` (Threshold-Pivoted $L D L^T$ with Delayed Pivots & Certified Inertia — Phase 2):** Required for interior shifts ($\sigma > \lambda_1$), `V1 > 0` bands, indefinite $K_{ll}$, and full `VERIFIED` multi-shift Sturm certification. Exposes `inertia() -> Option<Inertia>`, returning `None` (`UNCERTIFIED`) whenever any pivot is perturbed or regularized.
     - **Core wheel stays pure Rust + C (METIS).** **MUMPS** (CeCILL-C; `INFOG(12)` inertia, `ICNTL(24/25)` null-pivot/null-space, `ICNTL(22)` sequential OOC) ships as a **separate optional plugin wheel (`nastran-rs-mumps`)** built sequential (`libseq`, no OpenMP, `faer` C-ABI BLAS shim or single-threaded BLAS; MinGW-w64 DLL or `ifx` on Windows MSVC) and loaded via a versioned C-ABI trait (`libloading`).
     - In parallel, Phase 2 scopes an **in-house delayed-pivot multifrontal $L D L^T$** (Duff–Reid threshold pivoting reusing `faer`'s symbolic supernodal tree + dense LBLT/GEMM kernels) as the single-toolchain, zero-Fortran commercial path.
   - **Optional Platform / Commercial Accelerators:** **Intel oneMKL PARDISO** is strictly optional and **x86-64 Windows/Linux only** (Intel dropped macOS in 2024.0; no Apple Silicon build), run with pivot perturbation disabled (`iparm(10) = 0`), `iparm(21) = 1`, and `iparm(14) > 0 => UNCERTIFIED`. **Panua PARDISO** is bring-your-own-license (BYOL) only and never bundled.

---

## 1. Repository Layout & Dual-Mode Design

A core tension exists between the educational explorer ([`server.py`](server.py), which inspects intermediate matrices like `KGG`, `GM`, `KFF`, `GO`, $L$, $D$) and a 1M-DOF commercial solver (where retaining intermediate matrices in RAM immediately OOMs a 16–32 GB machine).

The Rust core resolves this via two execution profiles sharing the same solver pipeline:

| Profile | Target Scale | Memory Behavior | Intended Consumer |
| :--- | :--- | :--- | :--- |
| **`SolveMode::Production`** (default) | Up to 1,000,000+ DOFs | **Drop-as-you-go ownership:** `KGG` and `MGG` dropped after `MCE2` (or `MGG` after `GPWG` when $m = \emptyset$, keeping only 48 MB $V_M = M_{gg} D_g$); `KNN`/`MNN` dropped after Step 5 (unless multi-subcase); `K_ll` factor dropped before Step 8; Step 8 factor dropped before Step 9. | CLI, batch Python scripting, large-model binary visualizer streaming |
| **`SolveMode::Diagnostic`** (educational) | Small/medium models ($\le$ ~500–20k DOFs) | Snapshots requested intermediate blocks into an optional `DiagnosticRecorder`. For small models ($\le 500$ DOFs), dense `faer` `lblt` (or [`sol103_beam.py`](sol103_beam.py)) supplies `(P, L, D)` inspection matrices matching [`server.py`](server.py). | Existing Three.js educational inspector in [`server.py`](server.py) |

### Repository Directory Structure

```text
nastran-solver2/
├── pyproject.toml                  # maturin PEP 517 build config pointing at rust/crates/nastran-py
├── sol103_beam.py                  # Golden Python reference oracle (differential testing & small dense inspector)
├── server.py                       # FastAPI backend (selects Python or Rust core; serializes Rust solves)
├── web/                            # Three.js interactive frontend
├── docs/                           # Step 1–12 NASTRAN SOL 103 technical guides
├── tests/                          # Existing pytest suite + backend-parametrized parity harness
├── NASTRAN_SOL103_REVIEW.md        # Master technical review
├── RUST_SOL103_IMPLEMENTATION_PLAN.md
└── rust/                           # Rust Cargo Workspace (pure Rust + C METIS core)
    ├── Cargo.toml                  # Workspace manifest (exact pinned `faer` & `pyo3`, no `nalgebra`, no `ffi`)
    ├── Cargo.lock
    └── crates/
        ├── nastran-core/           # SoA mesh tables, typed set indices (GIdx..AIdx), USET, CORD2x, ScratchStore, Errors
        ├── nastran-bdf/            # BDF parser (IFP) -> produces nastran_core::Model
        ├── nastran-elements/       # Element library (EMG / batched EMA / SDR2), stack arrays
        ├── nastran-linalg/         # SymCsc, SpGEMM, SpdFactor/IndefiniteFactor, Thick-Restart Block Lanczos
        ├── nastran-sol103/         # 12-Step DMAP orchestrator (Steps 1–12) + OFP (.f06) & binary/NPY/OP2 writers
        ├── nastran-py/             # PyO3 + rust-numpy bindings exposing `_nastran_rs` (thin frontend)
        └── nastran-cli/            # Standalone CLI binary composing `nastran-bdf` + `nastran-sol103` (thin frontend)
```

*(Note: `nastran-sol103` does **not** depend on `nastran-bdf` — it consumes `nastran_core::Model` directly so Python callers never pull in the BDF parser. `nastran-ffi` is deferred until a non-Python C ABI consumer exists; HDF5 output is written on the Python side via `h5py`.)*

### Workspace Dependency Graph

```mermaid
flowchart TD
    subgraph Frontends["Thin Interfaces"]
        PY["nastran-py (PyO3 + maturin)<br/>Contiguous NumPy outputs + server.py adapter"]
        CLI["nastran-cli<br/>Batch CLI (.bdf -> .f06 / binary / .op2)"]
    end

    subgraph CoreEngine["Core Wheel (Pure Rust + C METIS)"]
        BDF["nastran-bdf<br/>BDF Parser (IFP) -> Model"]
        SOL["nastran-sol103<br/>12-Step DMAP Orchestrator + OFP/Binary IO"]
        ELM["nastran-elements<br/>Element Kernels (EMG / Batched EMA / SDR2)"]
        LA["nastran-linalg<br/>SymCsc, SpGEMM, Thick-Restart Block Lanczos"]
        CORE["nastran-core<br/>Model SoA, Typed Set Indices, USET, CORD2x, ScratchStore"]
    end

    subgraph Backends["Split Sparse Direct Solver Backends"]
        SPD["SpdFactor (Phase 1 Core)<br/>faer supernodal LLT + Custom Node-Compressed ND/METIS"]
        IND["IndefiniteFactor (Phase 2 Plugin / In-House)<br/>Optional nastran-rs-mumps wheel (libloading) OR<br/>In-house delayed-pivot multifrontal LDL^T"]
        OPT["Optional x86-64 Win/Linux Plugin<br/>oneMKL PARDISO (iparm(10)=0, iparm(14) guard) / Panua BYOL"]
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
    LA -.-> IND
    LA -.-> OPT
```

### Key Crate Responsibilities

1. **`nastran-core`**
   - Compact **Struct-of-Arrays (SoA)** model storage (`GridTable`, `CoordTable`, `MaterialTable`, `PropertyTable`) using `u32` internal sequential IDs (~36 bytes/grid vs. ~200+ bytes in Python).
   - **Typed index newtypes** (`GIdx`, `NIdx`, `FIdx`, `AIdx`, `LIdx`, `RIdx`) built exclusively from `USET` (never `6 * grid_idx`, so `SPOINT`s integrate cleanly).
   - NASTRAN `USET` bitmask (`bitflags`) classifying every DOF into `m, s (sb/sg), o, r, l` and unions `n, f, a, g`.
   - `CORD2R/C/S` coordinate transforms (`GP1`):
     - On the $z$-axis of a `CORD2C` ($r = 0$), fall back to the **basic rectangular displacement frame** per **Autodesk Nastran QRG (`CORD2C` Remark 8)**. Apply the same fallback to `CORD2S` poles ($\theta \in \{0, \pi\}$) as an explicitly documented assumption.
     - Because a fallback on a rotated `CORD2C`/`CORD2S` silently redirects local components onto Basic axes, **emit a warning listing every referencing `SPC`/`SPC1`/`MPC`/`SUPORT`/`OMIT`/`ASET` and output request** on the fallback grid, and expose an opt-in **strict-fatal mode** (`strict_coord_singularity`).
   - `CancellationToken`, `ProgressSink`, `DeterminismConfig`, and `NastranError::Fatal(code, msg)` preserving standard NASTRAN error prefixes (`USER FATAL MESSAGE 9137`, `USER FATAL MESSAGE 2101`, `(GPSP/AUTOSPC)`, `(READ)`).
   - `ScratchStore`: **strictly for sequentially streamed objects** (`f64` locked eigenvectors across shifts, `GM`/`GO` panels, output streams) — never `f32` for locked vectors and never OS-paged random-access factorization.

2. **`nastran-bdf`**
   - Memory-mapped (`memmap2`) serial streaming parser (>300 MB/s, negligible next to factorization time) supporting NASTRAN Executive Control, Case Control (`SUBCASE`, `METHOD`, `SPC`, `MPC`, `DISP`, `SPCFORCES`, `ELFORCE`, `MEFFMASS`, `PARAM` precedence), and Bulk Data in small-field (8-char), large-field (16-char `*`), and free-field (comma) formats, implicit exponents (`1.0-5`, `1.-5`, `D`), `+`/`*`/blank continuations, `$` comments, `SPCADD`/`MPCADD`, `ENDDATA`, and relative/cycle-checked `INCLUDE` files.

3. **`nastran-elements`**
   - Static/enum-dispatched element kernels using stack-allocated fixed-size arrays/slices (no `nalgebra`, no per-element heap churn).
   - Unified `ElementKernel` contract supporting both 6-DOF `GRID`s and 1-DOF `SPOINT`s (needed for `CBEAM` 7th warping DOF).

4. **`nastran-linalg`**
   - **Canonical sparse index contract** (aligned with `faer::sparse::Index`, finalized in the Phase 0 spike):
     - Assembled matrices use `SymCsc<f64, u32>` / `Csc<f64, u32>`.
     - Verify in Phase 0 whether `faer`'s `SymbolicSupernodalCholesky<I>` requires matching the input matrix's `I`. If so, use **`u32` end-to-end** with a checked `len_val() < u32::MAX` guard (`u32::MAX` nonzeros $\approx 34.3$ GB in `f64` values alone, already above 32 GB consumer RAM) to avoid a ~0.5 GB `usize` pattern copy; otherwise widen factors to `usize`. Perform checked `i32`/`i64` conversions strictly at C/Fortran FFI boundaries.
   - Precomputed **`K`/`M` union sparsity pattern** so $K_\sigma = K_{aa} - \sigma M_{aa}$ (and Step 7's $\tilde{K}$) update values in-place on a single symbolic analysis per run.
   - Split `SpdFactor` and `IndefiniteFactor` traits + `ShiftInvertOperator` + **Thick-Restart Block Lanczos (`REIGL`)**.

5. **`nastran-sol103` & Thin Frontends (`nastran-py`, `nastran-cli`)**
   - Pure orchestration of Steps 1–12 with explicit ownership transfer (`move` semantics), multi-`SUBCASE` grouping, buffered `.f06` (`OFP`), and flat binary / NPY / `.op2` writers.
   - `nastran-py` pins `PyO3` explicitly (targeting its exact GIL-release API, `detach` / `allow_threads`), builds `abi3-py310` wheels for standard CPython 3.10+ (explicitly declaring free-threaded `3.13t`/`3.14t` unsupported until `abi3t` in 3.15+ or dedicated `cp313t`/`cp314t` wheels), exports contiguous column-major `Vec<f64>` NumPy buffers, and owns its per-call `rayon` thread pool.

---

## 2. Faithful 12-Step Sparse Translation (`sol103_beam.py` → Rust)

Every step preserves the mathematical semantics and edge-case defenses in `docs/step01–step12.md` and `tests/test_round1–5_bucket1.py`, while replacing dense $O(n^2)$/$O(n^3)$ operations with sparse $O(\text{nnz})$ algorithms suitable for 1M DOFs.

| Step | DMAP Modules | Current Dense Approach (`sol103_beam.py`) | Commercial 1M-DOF Sparse Rust Implementation | Key Edge Cases Preserved |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `IFP`, `GP1`–`GP4`, `TA1` | Python dataclasses + dicts; `USetTable` lists of indices | Streaming `mmap` BDF parser or Python model builder; SoA tables; `CORD2R/C/S` → `BGPDT` & `CSTM`; compact `USET` bitmask + typed index maps (`GIdx..AIdx`) | Reject conflicting `MPC`/`SPC`/`OMIT`/`SUPORT` cleanly; `CORD2C`/`CORD2S` axis/pole Basic fallback + exhaustive referencing-card warning + opt-in strict-fatal mode; `SPOINT` support; `nu <= -1` & zero-length guards |
| **2** | `EMG` | Python loop storing dense `ElementRecord` objects | **Batched matrix-free `EMG`:** compute $k_e, m_e$ in fixed ~64 MB element-ID batches inside Step 3 `EMA` and on-the-fly during Step 11 `SDR2` (single evaluation per element, never materializing all $k_e, m_e$ in RAM; cache only in `Diagnostic` mode) | Scale-invariant `CBAR` collinearity check; `COUPMASS <= 0` lumped vs. `> 0` consistent; exact `CONM2` offset Steiner inertia; Timoshenko shear $K_1, K_2$ |
| **3** | `EMA`, `GPWG` | Dense scatter-add into `KGG`, `MGG`; dense $n_g \times 6$ `D_g` | **Batched two-phase deterministic parallel `EMA`:** sort elements by ID into ~64 MB batches; for each batch (a) compute $k_e, m_e$ in parallel into the batch buffer, (b) scatter in parallel by column owner in element-ID order (finding slots via binary search — zero persistent 0.6 GB scatter map, single evaluation per element, bitwise identical across thread counts). *(Alternative: deterministic greedy element coloring.)* **`GPWG`:** computes $V_M = M_{gg} D_g$ ($n_g \times 6$, 48 MB; zero rows for `SPOINT`s) via 6 SpMVs and $M_0 = D_g^T (V_M / w_m)$. **Drop `MGG` after `GPWG` if $m = \emptyset$; otherwise drop `MGG` after `MCE2` in Step 4.** | `PARAM,WTMASS` divided out in `GPWG`; `GRDPNT = -1` skips `GPWG` (computing $V_M$ only if `MEFFMASS` requested); `GRDPNT` changes across subcases transform $V_M' = V_M \Psi$, $M_0' = \Psi^T M_0 \Psi$ without `MGG` |
| **4** | `MCE1`, `MCE2` | Dense `lu_factor(R_mm)` + 4-block dense congruence | **`MCE1`:** BFS-decompose $R_{mm}$ into independent clusters; solve each in parallel at $O(c^3)$ dense / $O(\text{nnz}_c)$ sparse with per-cluster equilibrated condition estimation. Build `RBE2`/`RBE3` $G_m$ in Basic and transform to each grid's `CD` frame. **`MCE2` (partitioned in-place on upper `SymCsc`):** compact out $m$-rows/cols into $K_{nn}^{(0)}$, then accumulate $K_{nn} \mathrel{+}= C + C^T + G_m^T K_{mm} G_m$ ($C = K_{nm} G_m$) touching only $m$-adjacent columns (no full expansion or 2× transient; switch to full $T^T K T$ only when $n_m/n$ is large). Emit clique-size warning (with `RBE` ID) above threshold. **Drop `KGG` & `MGG`**; spill `GM` to `ScratchStore` if large. *(Multi-subcase decks group by `(MPC, SPC, METHOD)` and re-run fast `EMA` per distinct `MPC` group.)* | Scale-invariant equilibration on $R_{mm}$; tiny MPC coefficients handled without unit distortion; defer `RIGID=LAGRAN` until `IndefiniteFactor` lands |
| **5** | `GPSP`, `SCE1` | Dense slicing of $3 \times 3$ blocks + dense partition `KFF`, `KSF` | **`GPSP`:** Parallel `rayon` sweep extracting each grid's $3 \times 3$ translational/rotational diagonal blocks (and each `SPOINT`'s $1 \times 1$ diagonal) directly from `KNN`; analytic/Jacobi $3 \times 3$ eigensolve (`epzero = 1e-8`). **`SCE1`:** $O(\text{nnz})$ partition into `KFF`, `MFF`, `KSF`, `MSF`. **Drop `KNN`, `MNN`** (unless reused by next subcase); **keep tiny `KSF`/`MSF` in RAM** | `AUTOSPC` never constrains `SUPORT` DOFs; catches unstiffened `SPOINT`s ($C_w = 0$); warns on `OMIT` reclassification; deduplicates 2D nullspaces & warns on skewed blocks; emits full `GPST` |
| **6** | `SMP1`, `SMP2` | Dense `la.solve(K_oo, -K_oa)` | Pass-through when $o = \emptyset$. When $o \ne \emptyset$: in `Production` mode enforce a **hard budget cutoff on $n_o \cdot n_a$** (fatal message advising Lanczos without `OMIT` or future ACMS/CMS) since $G_o = -K_{oo}^{-1} K_{oa}$ and $M_{aa}$ are generally dense. Drop `KFF`, `MFF`; store `GO` until Step 10 | Empty $a$-set fatal; singular $K_{oo}$ fatal; exact condensation when $o$-set is massless; preserves `AUTOSPC`-reclassifies-`OMIT` warning |
| **7** | `RBMG1`–`RBMG4` | Dense `la.solve(K_ll, -K_lr)` | Exact NASTRAN `RBMG2`–`RBMG4` when `SUPORT` is active: **factor $\tilde{K} = \begin{bmatrix}K_{ll} & 0 \\ 0 & I_{rr}\end{bmatrix}$ directly inside the Step 8 $K_\sigma$ union symbolic pattern** (zeroing $r$ off-diagonals and setting $r$ diagonals to `1.0` — zero second `analyze()`, identical memory footprint!). Test `RBMG2` singularity via a **Hager–Higham 1-norm condition estimate ($\le 10^{-11}$)** on equilibrated $K_{ll}$ (if $K_{ll}$ is indefinite in Phase 1, report `RBMG: indefinite K_ll requires IndefiniteFactor` rather than misdiagnosing singularity!). Solve $n_r$ RHS with zero $r$-entries for `DM`, compute exact Schur complement `X` $= K_{rr} + K_{rl} D$, `EPSILON`, and `MR`, and **drop the $\tilde{K}$ factor before Step 8**. *(Optional separate factorization-free `PARAM,GROUNDCHECK` computes $D_g^T K_{gg} D_g$.)* | Handles empty $l$-set (`n_l == 0`), singular $K_{ll}$ fatal (`RBMG2`), per-component redundant `SUPORT` check ($n_r > 6 \times n_{\text{components}}$, preserving `test_r1_h3` while supporting multi-body models), and exact `EPSILON` check |
| **8** | `READ`, `REIGL`, `DCMP`, `FBS` | Dense equilibrated `eigh(M_aa)` + `eigsh` / `eigh` + single-shift dense `ldl` Sturm check | **Thick-Restart Multi-Shift Block Lanczos ($b_{\max} = \text{MAXSET}$, default 7, adaptive $b_k$)** with $m$-set storage optimization for coordinate-aligned lumped mass, Ritz purification + small Rayleigh–Ritz projection, two-stage `9137` + indefinite-K handling, and Sturm trust intervals (`LOWER_CERTIFIED` in Phase 1 $n_a > 500$; `VERIFIED` in Phase 2) — detailed in Section 3. **Drop the Step 8 factor before Step 9.** | Exact `9137` (including zero-row `SPOINT` & `RBE2`-coupled cases); zero $\operatorname{null}(M)$ contamination (`test_c1_lanczos_flywheel`); adaptive $b_k$ (`test_r1_h1`); offset `CONM2` rank; RB-only global residual / elastic mode-relative residual; negative $\lambda$; disconnected/degenerate clusters; dense fallback ($n_a \le 500$) |
| **9** | `READ`, `MODERS` | Dense `Phi_a.T @ M_aa @ Phi_a` | Sparse-dense $W = M_{aa} \Phi_a$ ($n_a \times n_{\text{modes}}$) + small BLAS `GEMM` $\Phi_a^T W$ (run **after** Step 8 factor is dropped). Supports `NORM = MASS`, `MAX`, and `POINT` | Exact generalized mass/stiffness consistency; off-diagonal $M$-orthogonality diagnostic |
| **10** | `SDR1` | Dense matrix merges & `G_m @ Phi_n` | Sparse-dense back-expansion ($\Phi_o = G_o \Phi_a$, zero-insert $\Phi_s$, $\Phi_m = G_m \Phi_n$) loaded sequentially from `ScratchStore` in mode chunks if $n_{\text{modes}}$ is large | Exact reversal of Steps 4–6; zero copy when $o = \emptyset$ or $m = \emptyset$ |
| **11** | `SDR2`, `GPF`, `MEFFMASS` | Dense `K_sf @ Phi_f`, element loop, dense `M_gg @ D_g` | **SPC Forces (`OQG1`):** Sparse-dense $Q_s = K_{sf}\Phi_f - M_{sf}\Phi_f\Lambda$ (in-RAM `KSF`/`MSF`). **Element Forces/Stresses (`OEF1`/`OES1`):** Parallel `rayon` loop recomputing $k_e^{\text{local}} T_e \Phi_{g,e}$ (re-condensing QM6/EAS internal modes for solids). **`MEFFMASS`:** Tiny dense dot products $\Gamma = \Phi_g^T V_M / m_i$ using the 48 MB $V_M = M_{gg} D_g$ saved in Step 3 | Exact `MEFFMASS` sum rule for both lumped and consistent mass; `WTMASS`-scaled denominator; raw local forces & engineering resultants |
| **12** | `OFP` | Python string formatting | Buffered `BufWriter` `.f06` output + flat binary / NPY / `.op2` writers (HDF5 written in Python via `h5py`) | Identical `.f06` section layout (`GPWG`, `LAMA`, `OUGV1`, `OQG1`, `OEF1`, `MEFFMASS`) + non-blocking binary streaming |

---

## 3. Deep Dive: Scaling Step 8 (`READ` / `REIGL`) to 1,000,000 DOFs

### 3.1 Semi-Definite Mass Matrices ($M_{aa} \succeq 0$), $m$-Set Storage Optimization & Ritz Purification
1. **Per-node-block rank & coordinate-alignment detection (never `count(M_row != 0)`):**
   - A `CONM2` with offset $\mathbf{r} \ne 0$ and zero inertias produces 6 nonzero rows but **rank 3**. Therefore, whenever $M_{aa}$ is grid-block-diagonal (lumped mass, `CONM2`, no MPC fill), compute exact $\operatorname{rank}(M_{aa}) = \sum_i \operatorname{rank}_{\text{eq}}(M_{6\times 6, i})$ in $O(n)$ and classify $\operatorname{null}(M)$ as coordinate-aligned iff every block's nullspace is coordinate-aligned. Otherwise treat nonzero-row count as an upper bound only and refuse full-spectrum requests for $n_a > 500$.
2. **Coordinate-aligned massless DOFs ($m$-set Lanczos storage optimization):**
   - When $\operatorname{null}(M)$ is coordinate-aligned ($M = \operatorname{blkdiag}(M_{mm}, 0)$), store Lanczos basis vectors $Q$ and $M Q$ on the **$m$-set only** ($n_m \times m_{\max}$), zero-padding the $z$-entries on `FBS` input and extracting the $m$-entries on output (recovering $x_z$ in one final `FBS`). This is algebraically identical to exact Schur condensation $(K_{\text{eff}} - \sigma M_{mm})^{-1} M_{mm}$ without forming $G_z$, and cuts Lanczos basis RAM and DGKS FLOPs by **~2×** on lumped shells ($n_m \approx n_a / 2$).
3. **Rotated / general $\operatorname{null}(M)$ purification + mandatory final Rayleigh–Ritz:**
   - Initialize $Q_1 \leftarrow M\text{-orthonormalize}(A_\sigma R)$. Before evaluating Rayleigh quotients on converged Ritz blocks, apply **Ritz-vector purification** $X = A_\sigma (Q_m S) \Theta^{-1}$ (one extra `FBS`).
   - Because purification degrades $M$-orthogonality inside tight or degenerate clusters by $O(\|r\|/\text{gap})$, follow purification with a **mandatory small dense $b \times b$ Rayleigh–Ritz projection**: solve $(X^T K_{aa} X) c = \lambda (X^T M_{aa} X) c$ and set $\Phi = X c$.
4. **Rigid-body-safe acceptance gate (matching [`sol103_beam.py`](sol103_beam.py) L1393–1416):**
   - Classify rigid-body modes first. Gate **every** mode on the global backward-error residual $\|K\phi - \lambda M\phi\| / \bigl((\|K\|_F + |\lambda|\|M\|_F)\|\phi\|\bigr)$, and gate **only elastic modes (`~is_rigid_body`)** on the mode-relative residual $\|K\phi - \lambda M\phi\| / (|\lambda|\|M\phi\|) \le 10^{-6}$ (never dividing by $\lambda_{\text{RB}} \approx 10^{-8}$!) plus a $\operatorname{null}(M)$ $K$-energy contamination check.
5. **Block size & rank-revealing $M$-orthonormalization:**
   - Expose `MAXSET` (default **$b = 7$**, MSC default — Krylov multiplicity requires $b \ge 6$ to capture all 6 degenerate rigid-body modes at $\theta = -1/\sigma$ in one pass; benchmark 7 vs. 8 RHS in Phase 0). Use pivoted Cholesky-QR / SVQB with adaptive shrinking $b_k \le \min(\text{MAXSET}, \operatorname{rank})$ when $\operatorname{rank}(M_{aa}) < b$.

### 3.2 Equilibration, Two-Stage `USER FATAL MESSAGE 9137` & Indefinite-$K$ Handling
1. **Diagonal congruence equilibration:** Compute $s_i = 1/\sqrt{d_i}$ using the fallback chain $|K_{ii}| + |\sigma||M_{ii}| \to \text{row\_max} \to 1.0$. Congruence $S K_\sigma S$ preserves exact Sylvester inertia; every `FBS` solves $S K_\sigma S y = S b$ and unscales $x = S y$.
2. **Stage 1 (Base-shift Cholesky + floating-point screening + indefinite exit):**
   - Factor the base shift ($\sigma < 0$) with `SpdFactor` (Cholesky).
   - *On Cholesky success:* Roundoff can make a zero-mechanism pivot slightly positive, so run a cheap mechanism screen: flag a candidate if the equilibrated pivot ratio $\min_j d_j / (K_\sigma^{eq})_{jj} \le 10^3 n \epsilon$ or if any converged $\theta > 10^6 |1/\sigma|$, and route candidates to Stage 2.
   - *On Cholesky breakdown:*
     1. Run Stage 2 to check for a true massless mechanism.
     2. If Stage 2 finds no mechanism, run [`sol103_beam.py`](sol103_beam.py)'s $\times 10$ $|\sigma|$ ladder (using Cholesky success as the test for $\nu = 0$, under the probe cap).
     3. If the ladder exhausts, push $\sigma$ below a Gershgorin lower bound on the spectrum so negative modes stay on the SPD path.
     4. Only if that also fails, report `FATAL (READ): indefinite K_aa requires IndefiniteFactor (Phase 2)` — never an unhandled backend error.
3. **Stage 2 (Regularized LOBPCG confirmation — zero `0/0 = NaN` & zero negative-pivot corruption):**
   - Factor $S K_\sigma S$ with `faer` `LdltRegularization` using **`signs = None`** (sign `0`, so real negative pivots are left intact rather than flipped to `+delta`) and $\delta = \sqrt{\epsilon}$ (or MUMPS `ICNTL(24/25)`), used strictly as a **preconditioner for 2–3 LOBPCG steps** on the smallest eigenpairs of $S K_\sigma S$.
   - Evaluate candidate eigenvectors $x$ with Python's exact `|diag| -> row_max -> 1` fallback denominators (preventing `0/0 = NaN` on uncoupled zero rows like unstiffened `SPOINT`s and diagonal-scaling false positives after `RBE2` congruence):
     - If $\lambda_{\min}(S K_\sigma S) \ll 0$ with $x^T M_{aa} x > 0$: genuine **indefinite $K$** (not a mechanism).
     - Raise `USER FATAL MESSAGE 9137` iff **both** equilibrated Rayleigh ratios satisfy $\rho_K \le 10^{-11}$ and $\rho_M \le 10^{-12}$, reporting dominant DOFs with `>= 0.25 * max(|x|)`.

### 3.3 Thick-Restart Multi-Shift Block Lanczos & Sturm Certification
- **Arrowhead + block-tridiagonal projection (Wu–Simon / Stathopoulos):** Thick restart bounds the active basis at $m_{\max}$ (from `MemoryBudgetGuard`), turns the projected matrix $T$ into **arrowhead + block-tridiagonal**, fully orthogonalizes the first new block against the kept Ritz block, and runs **full DGKS two-pass $M$-reorthogonalization** inside the active basis.
- **Cross-shift locking:** Locked eigenvectors are stored strictly in **`f64`** (never `f32`), double-DGKS orthogonalized against the active basis (caching $M\Phi_{\text{locked}}$ or streaming from `ScratchStore`), and deduplicated against ghost re-entries at new shifts by **principal angle ($\ge 10^{-6}$ rad)**.
- **Sturm status vocabulary & recovery of multiplicity $> b$:**
  - Three explicit statuses in `Sol103ResultView`: **`VERIFIED`** (both endpoints from `SpdFactor` or an unperturbed, delayed-pivot `IndefiniteFactor`), **`LOWER_CERTIFIED`** (Phase 1 $n_a > 500$: $\nu(\sigma) = 0$ proven by Cholesky; upper endpoint uncertified), and **`UNCERTIFIED`** (any pivot perturbed/regularized, e.g., MKL `iparm(14) > 0`, or probe budget exhausted).
  - Any Sturm count mismatch in $(\sigma_k, \sigma_{k+1})$ — including **disconnected multi-body rigid-body multiplicity $> 6$ (e.g., 12)** and **cyclic-symmetric clusters $> b$** — triggers bisection to localize followed by a **normal-path Lanczos restart at an interior shift with a fresh random block $M$-deflated against all locked vectors**.
  - Port [`sol103_beam.py`](sol103_beam.py)'s relative shift-gap ($\ge 10^{-5}$), midpoint, and RB-noise `safe_cap` rules under a strict factorization probe cap. Dense `faer` fallback applies for $n_a \le 500$.

---

## 4. Realistic Memory Budget, Out-of-Core Scope & Threading

### Complete Peak RAM Budget at 1,000,000 DOFs

Accounting for **all live allocations during Step 8** (with `KGG`/`MGG` dropped after `MCE2`, `K_ll` dropped before Step 8, and Step 8 factor dropped before Step 9):

| Live Structure at Step 8 Peak | 1M-DOF Shell (`CQUAD4`, 100 modes) | 1M-DOF 3D Solid (`CTETRA10`, 100 modes) | Notes / Scaling |
| :--- | :---: | :---: | :--- |
| Mesh SoA + `USET` + $V_M$ + `KSF`/`MSF` + Python/FastAPI RSS | ~0.55 GB | ~0.65 GB | `MGG` dropped after `MCE2`; $V_M = 48$ MB; Python/FastAPI ~0.3 GB |
| `K_aa` + `M_aa` + $K_\sigma$ values + `faer` permuted copy | ~1.8 GB | ~2.3 GB | `u32` end-to-end avoids +0.5 GB `usize` pattern copy (verify in Phase 0) |
| **Sparse Factor $L$ (ND/METIS ordering)** | **2.0 – 5.0 GB** | **10.0 – 24.0 GB** | Dominant term; requires node-compressed ND/METIS |
| Supernodal / Multifrontal Front Workspace | 0.5 – 1.0 GB | 1.0 – 4.0 GB | Scales as $f^2 \cdot 8$ B per concurrent subtree |
| Active Lanczos Basis $Q$ + $M Q$ ($m_{\max} \le 128$) | ~1.0 GB *(lumped $m$-set)* / ~2.0 GB | ~2.0 GB | $m$-set storage halves $Q$ on lumped shells |
| Locked Eigenvectors $\Phi_{\text{locked}}$ + $M\Phi_{\text{locked}}$ (`f64`) | 1.6 GB (100 modes) | 1.6 GB (100 modes) | **Scales linearly:** 300 modes = 4.8 GB (streamable via `ScratchStore`) |
| **Realistic In-Core Peak RAM** | **~7.5 – 11.5 GB** | **~17 – 34+ GB** | METIS transient (0.3–0.6 GB), Step 7 $\tilde{K}$, and post-Step-8 $W$/$\Phi_g$/export (3 × $n_d \times 8$ MB) run sequentially, never concurrently with Step 8 factor |

### Explicit Consumer-Hardware Targets & `MemoryBudgetGuard`

- **1M-DOF shell models ($\le 100$ modes):** Fits in-core on **16 GB RAM** (~7.5–11.5 GB peak). **300 modes** on 16 GB requires `ScratchStore` sequential streaming of locked vectors (or 32 GB in-core).
- **1M-DOF 3D solid models ($\le 100$ modes):** Fits in-core on **32 GB RAM** (aspect-ratio/ordering dependent).
- **1M-DOF 3D solids on 16 GB RAM, or $> 300$ modes (NVH):** **Out of scope for in-core Phases 1–3.** OS-paged `memmap2` is prohibited for factorization; real support comes from **MUMPS sequential OOC (`ICNTL(22)`)** via the optional plugin wheel and post-Phase 5 **AMLS/ACMS**.
- **`MemoryBudgetGuard`:** Uses `faer`'s exact `SymbolicSupernodalCholesky::len_val()` + `factorize_supernodal_numeric_llt_scratch()` (and MUMPS `INFOG(16/17)` + `ICNTL(14)` headroom) checked against OS/cgroup memory limits. **Memory gates in CI are measured via a counting global allocator** (+ MUMPS `INFOG(18/19)` post-factor) on factor+workspace, not OS RSS (which is distorted by glibc per-thread arenas and macOS compressed memory).

### Threading & Reproducibility Contract

- **Deterministic batched `EMA`:** Fixed ~64 MB element-ID batches → parallel `EMG` → column-owner scatter in element-ID order (bitwise identical $K, M$ across any thread count, single evaluation per element, zero persistent scatter map).
- **Rust-owned threading (no `threadpoolctl`):** Each Rust solve builds a scoped `rayon` pool sized to `SolveConfig::num_threads` (defaulting to physical cores). The optional MUMPS plugin runs sequential (`libseq`, no OpenMP) with a `faer` C-ABI BLAS shim so fronts share `rayon`. Inside [`server.py`](server.py), a **single worker lock** serializes concurrent FastAPI Rust solves so thread pools never oversubscribe.
- **Reproducibility contract:** Bitwise reproducible for `(same binary, same thread_count, seed = 103)`; tolerance-reproducible across thread counts and OS/ISAs (FMA vs. SSE2), with degenerate subspaces compared by principal angles.

---

## 5. Phased Implementation Roadmap

### Phase 0: Backend Spike, `rust/` Workspace & Re-Specced Parity Harness
**Goal:** Validate 3D sparse factorization, `faer` index types, and RHS block width *before* writing Phase 1 solver code; establish native CI and the split parity harness.
- [ ] **Go/No-Go Backend Spike (First Task):** Benchmark public SuiteSparse structural matrices (`bcsstk36`, `hood`, `inline_1`, `ldoor`, `Fault_639`, plus synthetic 3D solid & shell meshes; `audikw_1`/`Emilia_923` & MUMPS comparison deferred to 32 GB runner / Phase 2 MUMPS plugin) with diagonal mass and shifted interior indefinite variants. Measured `nnz(L)`, factor time, counting-allocator peak bytes (`+1.1%`–`+2.1%` vs symbolic estimate), **7-vs-8 RHS `FBS` time**, and verified **`faer`'s `SymbolicSupernodalCholesky<I>` index-type requirement** (`u32` end-to-end up to `i32::MAX` = 17.18 GiB with automatic `usize` fallback). **Locked `node-METIS` (`metis-sys`, vendored C99 Apache-2.0)** — full report in [`docs/phase0_backend_spike_report.md`](docs/phase0_backend_spike_report.md).
- [x] Initialize the Cargo workspace under `rust/` (exact pinned `faer = "=0.24.4"`, `pyo3 = "=0.30.1"`, `numpy = "=0.30.0"`, no `nalgebra`, no `nastran-ffi`, `nastran-sol103 ⊄ nastran-bdf`).
- [x] Add root `pyproject.toml` (`maturin`, `abi3-py310` for CPython 3.10+; verified **`rust-numpy` under `abi3`** locally and wired into CI; declared free-threaded `3.13t`/`3.14t` unsupported until `abi3t` or dedicated wheels).
- [x] Set up **native** GitHub Actions CI (`macos-latest` ARM64, `ubuntu-latest` x86_64, `windows-latest` MSVC x86_64) + `cargo-deny` (`rust/deny.toml`) + **wheel-content license audit** (`scripts/audit_wheel_licenses.py`).
- [x] **Re-spec the pytest parity harness:** Shared `Sol103ResultView` protocol (including `LOWER_CERTIFIED` status in `tests/parity.py`); split [`tests/`](tests/) via `tests/conftest.py` markers into backend-parametrized invariants (`parity`), Python-only implementation tests (`python_only`), and Rust ABI / `fault-injection` feature tests (`rust_only` + `cargo test --features fault-injection`).

### Phase 1: Core 12-Step Sparse SOL 103 MVP (`CBAR` + `CONM2`, `SpdFactor` on `faer`)
**Goal:** Full 12-step sparse parity with [`sol103_beam.py`](sol103_beam.py) on both small dense-oracle models and 2k–50k DOF sparse models.
- [x] **`nastran-core`:** SoA tables, typed `USET` indices (`GIdx..AIdx`), `CORD2R/C/S` (`GP1` with Autodesk-documented `CORD2C` Basic fallback + `CORD2S` assumed fallback, exhaustive referencing-card warnings, strict-fatal mode, rotated-`CORD2C` tests), `DiagnosticRecorder`, `CancellationToken`.
- [x] **`nastran-elements`:** `CBAR` (Euler–Bernoulli + Timoshenko shear $K_1, K_2$, lumped & consistent mass, collinearity guard) and `CONM2` (CG offset Steiner inertia), supporting `SPOINT`s in `dof_connectivity()`.
- [x] **`nastran-linalg`:** Batched two-phase deterministic `EMA`, partitioned in-place `MCE2`, `K`/`M` union pattern, `FaerSpdCholesky` + node-compressed `Custom` ordering, dense `faer` `lblt`/equilibrated shift-invert `eigh` for $n_a \le 500$, and single-shift Thick-Restart Block Lanczos with per-node-block rank, $m$-set storage optimization, Ritz purification + small Rayleigh–Ritz, per-component RB-safe residuals, and two-stage `9137` + indefinite-$K$ ladder.
- [x] **`nastran-sol103`:** Full Steps 1–12 (`GPWG` saving $V_M$; `MGG` dropped after `MCE2` or `GPWG` if $m=\emptyset$; `GPSP` handling $1\times 1$ `SPOINT`s; `SMP1` budget cutoff; exact `RBMG1-4` reusing Step 8 symbolic pattern via $\begin{bmatrix}K_{ll}&0\\0&I_{rr}\end{bmatrix}$ + Hager–Higham condition estimate + per-component RB redundancy; Step 8 factor dropped before Step 9; `OFP`).
- [x] **Exit Gate:**
  1. All 3 analytical verification cases in [`sol103_beam.py`](sol103_beam.py), 100% of backend-parametrized invariant tests from `tests/test_round1..5_bucket1.py`, and all Rust `fault-injection` tests pass (`64 passed, 0 failed` under `pytest --backend=both`, `23 passed` under `cargo test --workspace --all-features`).
  2. **Generated sparse-path suite (`tests/test_phase1_exit_gate.py`: 2.4k-DOF chain + 16.2k-DOF 3D frame + forced `dense_threshold = 0` cross-checked against dense oracle):** passes lumped & rotated $\operatorname{null}(M)$, offset `CONM2`, MPC clusters, 12-fold RB cluster (two free bodies), planted mechanism, uncoupled zero-row `SPOINT`, `RBE2`-coupled mechanism, negative-$\lambda$ model, sparse `RBMG`, and `LOWER_CERTIFIED` status coverage.

### Phase 2: Certified Multi-Shift Block Lanczos, `IndefiniteFactor` Plugin & BDF Parser
**Goal:** Certified interior multi-shift Sturm extraction on 3D solids and real NASTRAN `.bdf` ingestion while keeping the core wheel clean.
- [x] Build the optional **`nastran-rs-mumps` plugin wheel** behind a versioned C-ABI `IndefiniteFactor` trait (`libloading` in `nastran-linalg/src/plugin_abi.rs`, standalone crate `rust/plugins/nastran-rs-mumps/` excluded from core workspace, sequential `libseq` FFI with zero OpenMP, `faer` C-ABI Fortran BLAS shim `dgemm_`/`dsyrk_`/`dtrsm_`/`dgemv_`, wheel-content audit). In parallel, shipped the in-house pure-Rust Duff–Reid delayed-pivot multifrontal $L B L^T$ (`MultifrontalLdlt` in `nastran-linalg/src/multifrontal_ldlt.rs`) over `faer`'s supernodal symbolic tree + zero-copy triangular BLAS-3 GEMM.
- [x] Upgrade Step 8 `REIGL` to full **Thick-Restart Multi-Shift Block Lanczos** (`nastran-linalg/src/multi_shift.rs`: `SpdFactor` + `IndefiniteFactor`, `f64` cross-shift locking with double-DGKS + principal-angle deduplication $\sin\theta \ge 10^{-6}$, `V1 > 0` / `[V1, V2]` interior bands, Sturm-triggered bisection & interior-shift restarts for clusters & disconnected RB multiplicity $> b$, strict probe cap; plus `IndefiniteFactor` fallback in `RBMG`).
- [x] Implement `nastran-bdf`: memory-mapped (`memmap2`) small/large/free-field deck parser (`1.0-5`, `D`, `+`/`*`/blank continuations, relative cycle-checked `INCLUDE`, `SPCADD`/`MPCADD`, Case Control > Bulk `PARAM` precedence, multi-`SUBCASE` grouping by `(MPC, SPC, METHOD)` in `nastran-sol103::run_sol103_deck` with `EMA` rerun per distinct `MPC` group and exact $\Psi$-transformed `GRDPNT` without retaining `M_gg`; exposed in `nastran-cli` and `_nastran_rs.run_bdf_file`/`run_bdf_str`).
- [x] **Exit Gate:** Certified multi-shift Sturm (`VERIFIED`) on a **253,737-DOF genuine 3D `CHEXA8` solid** (`11×11×700`, `nnz(L)=119.7M`, lowest 8 modes in `14.46s` with `1.22e-18` residual + interior `[V1, V2]` band in `14.20s` `VERIFIED`), interior-shift `MultifrontalLdlt` counting-allocator peak **`1053.1 MiB` vs `1047.9 MiB` predicted (`+0.50%`, well within ±10%)**, forced multiplicity-12 degenerate cluster (`MAXSET=4`) recovered 12/12 `VERIFIED`, dynamic `libloading` C-ABI v1 plugin verified, core `abi3-py310` wheel license audit `[PASS]`, `30` Rust workspace tests + `68` pytest (`--backend=both`) passing.

### Phase 3: Commercial Element Library & Rigid Constraints
**Goal:** Industrial element formulations free of locking, hourglassing, negative lumped mass, and rigid-body pollution.
- [x] **1D Enhancements** (`nastran-elements/src/line.rs`): `CBEAM` (rigid-link `WA`/`WB` offsets on $K$ and $M$ given in each grid's `CD` frame, element-level `PA`/`PB` pin-flag static condensation, neutral-axis (`N1/N2`) and mass-CG (`M1/M2`) offsets, principal-axis rotation for `I12`, Vlasov warping via 7th `SPOINT` DOFs `SA`/`SB` with Hermite-consistent torsional inertia when `COUPMASS>0`), `CROD`/`CONROD` (axial + torsion), `CELAS1/2` (grid or `SPOINT`), `CBUSH` (`CID`, orientation vector, or Basic for coincident grids; spring location `S`). `PBEAM` uses the A/B end average and warns on taper; `OFFT` other than `GGG` → `NotImplemented`.
- [x] **Rigid & Multi-Point Elements** (`nastran-core/src/rigid.rs`): `RBE2` and `RBE3` built in Basic and transformed to each grid's `CD` frame (unit tests on rotated cylindrical/spherical `CD`, plus an end-to-end eigenvalue-invariance test across all element types). `RBE3` uses a weighted least-squares fit with rotational weights scaled by $L_c^2$ and is fatal if a `REFC` component is undetermined (for example, collinear masters). Clique-size warnings appear above 500 grids. `RIGID=LAGRAN` is accepted with a warning and solved by exact elimination, which gives identical eigenpairs for linear SOL 103. Lagrange augmentation is not implemented.
- [x] **2D Shell Elements** (`nastran-elements/src/shell.rs`):
  - `CQUAD4`: MITC4 with a **warping rigid-offset correction** (corner nodes linked rigidly to the mean plane) and **Hughes–Brezzi `K6ROT`** penalty $\gamma = (\mathrm{K6ROT}/100)\cdot 10^{-3} A_{33}$ on $\theta_z - \tfrac12(\partial_x v - \partial_y u)$ (zero rigid-rotation energy). **Order:** `ZOFFS` enters the section ($A, B', D'$) on the mean plane, and the warping link then maps the mean plane to the grids. **Offset mass:** consistent mass integrates the through-thickness moments $\mu_0, \mu_1, \mu_2$ about the reference plane, so `ZOFFS` couples translations and rotations. Lumped mass (`COUPMASS≤0`) is translational only and ignores the offset.
  - `CTRIA3`: **MITC3** with **Lyly–Stenberg** shear stabilization $t^2/(t^2+0.1h^2)$, validated on the FV16 thin-plate triangle case.
  - `PSHELL` & `PCOMP` (+ `MAT8`): full $A, B', D'$ unsymmetric layup. **Sign convention:** with $z_0$ the mid-surface position relative to the reference plane, $B' = B + z_0 A$ and $D' = D + 2 z_0 B + z_0^2 A$. This is equivalent to the formula written earlier in this plan with $z_0 \to -z_0$, and the ZOFFS/`PCOMP` equivalence test checks it. Transverse shear comes from `G1Z`/`G2Z`, and blank means rigid in shear via a $10^3\cdot 12 D_{max}/A$ penalty. Also supported: `NSM` and layer density. `OES1` stresses are recovered at `Z1`/`Z2` for `PSHELL` and per ply in material axes for `PCOMP`. `MID4` → `NotImplemented`.
- [x] **3D Solid Elements** (`nastran-elements/src/solid.rs`):
  - `CHEXA8`: **Taylor–Beresford–Wilson QM6 ($J_0$-scaled, 9 incompatible modes)**, not combined with B-bar. The modes are condensed at element level and recovered again during stress recovery. **Zero hourglass modes** were verified as exactly 6 zero eigenvalues, and the element passes a distorted 8-element patch test. `CHEXA20`, `CPENTA6`/`CPENTA15`.
  - `CTETRA10`: **HRZ diagonal mass lumping** (all positive) plus Jacobian-sign and midside-offset (>25%) quality warnings. `CTETRA4` is supported. The minimum quadrature (collapsed Gauss $n=2$) integrates the element volume exactly, and the uniform-strain energy test guards this. CTETRA4 and CPENTA6 lock in bending and are kept out of the coarse-mesh gates.
- [x] **Exit Gate** (`rust/crates/nastran-cli/tests/phase3_exit_gate.rs`, 12 tests, plus `nastran-elements`/`nastran-core` unit tests). Meshes are generated programmatically. The official NAFEMS R0015 decks are not redistributable, so targets come from the published reference values.
  1. **NAFEMS FV2** (pin-ended double cross, `CBEAM`): all 16 modes within 1%.
  2. **NAFEMS FV12** (free thin square plate, `CQUAD4` 16×16): 6 modes within 2% of NAFEMS. At 32×32, lumped and consistent mass converge to the exact Leissa thin-plate values within 0.6%. The NAFEMS targets sit about 0.3–1% above the converged thin-plate solution.
  3. **NAFEMS FV16** (cantilevered thin square plate): `CQUAD4` within 2%, with mode 1 within 0.3% of exact at 32×32. The **thin-plate triangle case** uses `CTRIA3` 20×20 and is within 3%.
  4. **NAFEMS FV32** (cantilevered tapered membrane, `CQUAD4` 16×8): 6 modes within 1.5%.
  5. **FV4, FV15, FV22, FV41, FV52 are not gated** because no target values could be confirmed from a citable source (and FV52 attributions conflict between sources). Analytical checks replace them:
     - Exact dilatational modes of a roller-constrained box for all 6 solid topologies (0.001–0.23%).
     - Free-free solid-bar bending/torsion cross-checks: quadratic solids agree within 1.5%, and all agree with Euler–Bernoulli beam theory (which has no rotary inertia) within 4%.
     - `CBEAM` warping torsion vs the Vlasov closed form (0.3%).
     - Closed-form `CROD`/`CELAS`/`CBUSH` checks.
     - `ZOFFS` free-plate invariance and isotropic-`PCOMP` ≡ `PSHELL`.
     - `CD`-frame invariance with `RBE2`/`RBE3`.
     - A BDF round trip of every Phase 3 card.
     These should be upgraded to real NAFEMS gates once licensed R0015 targets are available.
  6. **Patch & RB tests:** MITC4 membrane + constant-curvature patch, QM6 distorted patch, and rigid-body residuals $< 10^{-12}\|k_e\|$ for every element type, including warped/offset shells and offset/pinned `CBEAM`.

### Phase 4: `server.py` Integration, Binary Streaming & Output Formats
**Goal:** Seamless FastAPI/Three.js integration with zero Python/JSON memory blowups and clean thread isolation.
- [x] Wire `_nastran_rs` into [`server.py`](server.py) behind a backend selector, serializing Rust solves through a **single worker lock** (no `threadpoolctl`), preserving `Diagnostic` mode for small educational models ($\le 500$ DOFs), and adding a **dual-mode 300–700 DOF CI test** checking shared invariants across dense and sparse paths.
  - `SolveRequest.backend` (`"python"` default | `"rust"`), `solve_mode` (`auto` | `diagnostic` | `production`; `auto` = Diagnostic iff $n_g \le 500$) and `dense_threshold`. `/api/backends` reports availability; the explorer header has a backend selector. The Python backend keeps its 40-element UI limit; Rust beams go up to 20,000 elements.
  - Every Rust call (`/api/solve` and `/api/rust/jobs`) runs under one `threading.Lock` (`RUST_SOLVE_LOCK`). Each solve owns its per-call rayon pool. A test that instruments `run_sol103` and fires 4 concurrent requests measures peak concurrency = 1.
  - **Diagnostic mode, honest scope:** the Rust eigen-solution (dense path, `SolveMode::Diagnostic`) is returned under `payload["rust"]` with a `dual_check` (mode count, RB count, max elastic $\Delta\lambda/\lambda$). The intermediate-matrix inspector (`KGG`, `GM`, `KFF`, `GO`, $L$, $D$, ...) still comes from `sol103_beam.py` (`diagnostic_source`). The Rust `DiagnosticRecorder` does not yet export matrices to Python.
  - Dual-mode gate (`tests/test_phase4_server.py::test_p4_dual_mode_300_to_700_dof_shared_invariants`, 366 and 606 DOFs): Python oracle vs Rust dense vs Rust forced-sparse agree on mode count, 6 RB modes, elastic $\lambda$ (rtol $10^{-8}$), residual $\le 10^{-6}$, $M$-orthogonality $\le 10^{-8}$, generalized mass/stiffness, mode shapes ($\cos\ge 1-10^{-10}$) and Sturm status. It also checks that the server picks Diagnostic at 366 DOFs and Production at 606. CI now installs `fastapi`/`httpx`/`h5py` so these tests run instead of skipping.
  - **Bug found and fixed by this gate (Phase 2 code, `nastran-linalg/src/multi_shift.rs`):** with `ND` set and no `V2`, the sparse multi-shift path could lock fewer than `ND` modes (seed-dependent: 7, 9, 11 or 12 of 14 on 40–150-element beams). It still reported `VERIFIED`, because the upper Sturm probe was placed just above the highest mode found. A bounded upward march now runs before certification. It uses a new `ShiftFocus::Upward` that locks only $\lambda \ge$ the highest locked mode, because modes far below a shift are only accurate to about `ritz_tol`$\cdot|\sigma|/\lambda$. If the Sturm count at the march shift already covers `ND`, the shortfall is a gap, and Phase C's bisection restarts recover it. Sweep result: 0 of 120 solves short (5 beam sizes × free/clamped × 12 seeds), down from 7 before the fix.
- [x] Add packed binary streaming (`Float32Array`/`Uint32Array`) for Three.js so `Production` mode never touches `server.py`'s `.tolist()` JSON path.
  - Rust `nastran-sol103/src/viz.rs` builds display topology: `CBAR`/`CBEAM`/`CROD`, two-grid `CBUSH`/`CELAS` and `RBE2`/`RBE3` spokes as lines; shells, plus solid faces owned by exactly one solid (the exterior skin; corner nodes of quadratic solids), as triangles. Each result carries an `OutputGeometry`: grid IDs, Basic XYZ, `T_cd`, g-set offsets.
  - `mesh.bin` is a `u32[5]` header (`"NRVM"`, version, counts), then `f32` positions, `u32` lines and `u32` triangles. `modes/{k}.bin` holds `f32` Basic-frame translations $T_{cd}\,[T1,T2,T3]$. Bytes come from Rust as `PyBytes` (`mesh_bytes()`, `mode_bytes(k)`) and go out as `application/octet-stream`. The Production JSON summary is $O(n_\text{modes})$ (tested under 20 kB for 2,406 DOFs).
  - Browser side: `web/js/binaryStream.js` gives zero-copy typed-array views, and `web/production.html` + `web/js/productionApp.js` runs BDF job → progress/cancel → animated mode shapes. Checked manually in the browser pane on a 294-DOF shell deck. Tests check byte layout and values against `grid_xyz_basic`/`phi_g`, plus invariance of the Basic-frame translations under rotated `CD` frames.
- [x] Expose phase-boundary progress & `CancellationToken` (using pinned `PyO3`'s GIL release + `check_signals()`, documenting that individual numeric factor calls are atomic).
  - `nastran-core`: `ProgressEvent { step, phase, detail, fraction }`, `ProgressSink` (a blanket impl for `Fn(ProgressEvent) + Sync`) and `NoProgress`. `nastran-sol103`: `run_sol103_with_progress` / `run_sol103_deck_with_progress`. Every DMAP step 1–12 emits an event and then polls the token. Fractions are monotone across subcases. A factorization, SpMV batch or Lanczos block step is never interrupted midway; it finishes, then the next boundary stops the run.
  - `_nastran_rs`: `CancellationToken`, the `SolveCancelled` exception, and `progress=` / `cancel_token=` on `run_sol103` / `run_bdf_file` / `run_bdf_str`. The solve runs on a scoped worker thread. The calling thread waits with the GIL released (`py.detach`) and wakes every 50 ms to deliver events to the Python callback **on the calling thread** and to call `check_signals()`. A pending Ctrl-C, a raising callback, or a `cancel()` from any thread cancels the token. Python callbacks are therefore asynchronous by ≤ 50 ms, so the worker may pass a few more boundaries before it stops.
  - `server.py` `/api/rust/jobs` (POST, GET, `/cancel`) shows queued/running/done/error/cancelled with the last 50 events. Tests cover cancel while queued behind the lock, cancel while running, parse errors, and the pure-Rust cancel-at-Step-6 test.
- [x] Write `.f06`, flat binary/NPY, and `.op2` (validated against `pyNastran`) from Rust; write HDF5 on the Python side via `h5py`.
  - `nastran-sol103/src/output/`: `write_f06` (OFP summary + full `OUGV1` table for every grid/SPOINT), `npy.rs` (v1.0, `phi_g`/`q_g` written Fortran-order with no transpose copy; element tables flattened to `eids`/`offsets`/`values`), and `flatbin.rs` (`NRS103FB` self-describing container; reader `nastran_io.read_flat_binary`).
  - `op2.rs`: MSC-style 32-bit little-endian file with `LAMA` per subcase plus multi-subcase `OUGV1` (`TCODE=7`) and `OQG1` (`TCODE=3`), GRID and SPOINT rows. Exposed in `nastran-cli` (`--f06/--op2/--npy/--bin/--progress`), as `RustSol103Result.write_*`, as `_nastran_rs.write_op2_subcases`, and as `/api/rust/runs/{id}/download/{f06,op2,bin,npz,h5}`.
  - **pyNastran validation** (`tests/test_phase4_outputs.py`): pyNastran 1.4.1 reads the Rust file. Eigenvalues, radians, cycles, generalized mass/stiffness, eigenvectors, SPC forces, node IDs/grid types and subcase IDs match to `f32` precision. Caveats: pyNastran 1.4.1 pins `numpy<2`, so CI installs it `--no-deps` and the test shims `np.in1d`/`np.chararray`. Element tables (`OEF1`/`OES1`) and geometry tables (`GEOM1`, ...) are **not** written to `.op2`; element results are available in NPY/flat-binary/HDF5.
  - HDF5: `nastran_io.write_hdf5` / `read_hdf5` (h5py, `/subcase_<id>/...`, element tables as per-eid datasets). It round-trips exactly. `nastran_io.py` is a repo-level module like `server.py`, not part of the wheel.
- [x] **Exit Gate** (Phase 4 has no numeric gate in this plan; verified instead):
  1. `cargo test --workspace --release --exclude nastran-py` passes, including `nastran-cli/tests/phase4_outputs.rs` (5 tests: progress covers steps 1–12 with monotone fractions, cancel mid-run, exterior-skin topology + packing, `CD`-frame invariance of the Basic stream, framing of the f06/NPY/flat-binary/op2 writers) and the new NPY/OP2 unit tests. `--all-features` also passes, and `cargo check -p nastran-py` is clean.
  2. `pytest --backend=both`: **88 passed** (the 68 earlier tests + 6 in `test_phase4_outputs.py` + 14 in `test_phase4_server.py`), with `_nastran_rs` rebuilt via `maturin develop --release`.
  3. Not done in this phase: Windows/Linux CI runs of the new tests (only macOS ARM was run locally), and Rust-side export of Diagnostic intermediate matrices.

### Phase 5: 1M-DOF Stress Testing, Optimization & Cross-Platform Release
**Goal:** Verify consumer-hardware ceilings and ship clean cross-platform core + optional plugin wheels.
- [ ] **Consumer-Hardware 1M-DOF Benchmarks:** *(partly done: harness, scaled measurements, exact 1M factor estimates and projections. The full 1M runs and both RAM targets are **not met / not verified**. Full report: [`docs/phase5_benchmark_report.md`](docs/phase5_benchmark_report.md).)*
  - 1M-DOF thin-walled shell (`CQUAD4`, $\le 100$ modes in-core; 300 modes with streamed locked vectors) within **16 GB RAM**.
  - 1M-DOF 3D solid (`CTETRA10`/`CHEXA8`, $\le 100$ modes) within **32 GB RAM** in-core (and verify clean `MemoryBudgetGuard` / MUMPS OOC behavior on 16 GB).
  - **Harness:** `rust/tools/phase5-bench` generates a thin-walled `CQUAD4` cylinder or a 1:1:4 `CHEXA8`/`CTETRA10` block and runs the full 12-step `run_sol103`. It reports counting-allocator peaks per DMAP step and bitwise result digests. With `--budget-mib 1`, `MemoryBudgetGuard` reports the exact Step 7/8 factor estimate without factoring.
  - **Dev machine:** Apple M1, 8 GB RAM, 8 cores, with about 6 GB of swap already used by other apps. A full 1M run cannot be done here. Measured full runs: shell 62k and 124k DOF (100 modes, `VERIFIED`, 29.8 s / 73.7 s, Step 8 peak 0.80 / 1.59 GiB); `CHEXA8` and `CTETRA10` at 37.8k DOF (100 modes, `VERIFIED`, 109 s / 59 s, 0.73 GiB); shell 62k with 300 modes (267/300 found, gap-free, reported `UNCERTIFIED (short)`). A 250k shell run (about 3.2 GiB) was paged out by existing swap pressure and stopped; it is not reported.
  - **Measured exact 1M factor + workspace (symbolic estimate, Steps 1–7 run for real):** shell 998,784 DOF = **3.06 GiB** (plan: 2–5 GB); `CHEXA8` 1,069,200 DOF = **19.7 GiB**; `CTETRA10` 1,069,200 DOF = **20.1 GiB** (plan: 10–24 GB). Steps 1–7 peak at 1M: 2.2 GiB (shell, GPSP/SCE1 transient) and 3.9–4.1 GiB (solids).
  - **Extrapolated Step 8 peaks at 1M** (factor estimate + Lanczos/pool part linear in n, measured at 10.4 KiB/DOF for the shell and 14.2 KiB/DOF for the solids): shell with 100 modes ≈ **13.2 GiB** (fits 16 GB, little headroom; above the 7.5–11.5 GB budget because of Lanczos workspace). Shell with 300 modes ≈ 19–20 GiB: **does not fit 16 GB**, and `ScratchStore` streaming is not implemented. Solid with 100 modes ≈ **34–35 GiB**: **does not fit 32 GB** until the Lanczos basis storage is reduced (Q/MQ/AQ plus `hstack` copies, about 6 × n × 160 doubles) or MUMPS OOC is used.
  - `MemoryBudgetGuard` rejects cleanly before allocating, with the estimate in the error (verified at 1M for all three models with an explicit budget). Gap: `memory_budget_bytes = None` is documented as auto-detect, but no OS/cgroup limit is read, so `None` means no guard. MUMPS OOC was not exercised (no MUMPS build available locally).
  - **Bugs found by these meshes and fixed** (regression tests added):
    1. Lumped `CQUAD4`/`CTRIA3` mass leaked ~1e-37 round-off into rotational DOFs for any element outside the Basic XY plane. The cause was routing the lumped mass through the warping-offset link. The dense path returned 0 Hz modes; the sparse path returned 0 modes as `VERIFIED`, failed, or hung.
    2. Short ND results were certified `VERIFIED` (74 of 100 modes on a 62k cylinder). The cause was the upward-march span floor (`min K_ii/M_ii`, ~3e4× too large on thin shells) and the skip-if-Sturm-covers-ND shortcut. Fixes: a density-based march step, always running the march Lanczos, and `UNCERTIFIED (short)` whenever fewer than min(ND, mass rank) modes are returned.
  - **Open:** `MultifrontalLdlt` can leave root columns uneliminated (`pos + neg < n`), so it refuses to certify and wastes march probes (likely why 300 modes stop at 267).
- [x] **Profiling:** Flamegraph (`cargo flamegraph` / macOS Instruments) batched `EMA`, `SpMV`, `FBS`, and `SDR2`.
  - Done with macOS `sample` on a symbolized release build (`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`). `cargo flamegraph` needs root dtrace and was not used.
  - **SpMV:** `SymCsc::spmv_dense` was 40% of Step 8. `M_aa` keeps the `K_aa` pattern, so a lumped diagonal mass paid for ~27 stored zeros per column, using bounds-checked strided indexing on one thread. It now runs per-RHS-column contiguous passes, skips exact zeros, and runs columns in parallel. Step 8 is 10–45% faster.
  - **SDR2:** stress recovery rebuilt the full shell/solid element matrices for every mode. `recover_element_modes` sets up each element once; SDR2 is 7–15× faster.
  - **Memory:** post-Step-8 peak is 30–40% lower (no `phi_a` clone, intermediates dropped early, `Φ_g` built in the export buffer).
  - **FBS** (~25% of Step 8) and **EMA** (0.2–0.5 s at 38k–125k, 3.7 s at 1M shell) showed no clear hotspot and were left unchanged.
  - All optimizations give **bitwise-identical** eigenvalues, `Φ_g`, stresses, modal quantities and SPC forces against `HEAD` (FNV digests on hexa8, tetra10, XY plate at 1 and 4 threads, and a consistent-mass plate).
  - Follow-ups: Lanczos basis memory (contiguous basis without `hstack`), DGKS small-GEMM batching, and the GPSP/SCE1 1M transient (2.2 GiB peak against 0.87 GiB live).
- [ ] **Release Packaging:** Native GitHub Actions wheel builds (`manylinux`, `win_amd64` MSVC, `macosx_arm64`/`x86_64`) for the pure-Rust+METIS core wheel and the optional `nastran-rs-mumps` plugin wheel; optional x86-64 `mkl_rt` dynamic loader with explicit LP64/ILP64 + threading-layer config. *(Workflows written; **never run**: not pushed, and GitHub Actions cannot be verified locally.)*
  - `.github/workflows/release-wheels.yml` (on `workflow_dispatch` and `v*` tags; artifacts only, no publishing): core `abi3-py310` wheels for manylinux_2_28 x86_64, win_amd64 (MSVC), macosx arm64 (`macos-14`) and x86_64 (`macos-15-intel`), plus an sdist. Each wheel goes through the license audit, then is installed and tested with `pytest --backend=both`.
  - Plugin wheel job (`continue-on-error` until a first green run): Linux manylinux_2_28 and macOS arm64/x86_64. `scripts/build_mumps_seq.sh` builds sequential MUMPS 5.7.3 (PORD, no OpenMP, `-fPIC`, static) plus static reference BLAS/LAPACK. The plugin links with `system-mumps,export-blas-shim`, so the shim's routines take precedence. auditwheel/delocate vendor the gfortran runtime, followed by the `--allow-mumps-plugin` audit and `scripts/plugin_smoke_test.py` (load through the C-ABI loader, `VERIFIED`, matches the built-in factor).
  - Risks not checked: the `system-mumps` path has never been compiled against a real MUMPS. `DmumpsStrucC` in `mumps_ffi.rs` is a hand-written *subset* of `DMUMPS_STRUC_C`; if it is shorter than the real 5.7.3 struct, MUMPS will write past it. It should be generated from `dmumps_c.h` (bindgen). The plugin's maturin `cffi` binding mode, the MUMPS make targets and the runner labels are untested.
  - Windows plugin wheel: not built (needs a Fortran toolchain decision for MSVC: Intel ifx or MinGW). `mkl_rt` loader: not started (lower priority).

---

## 6. Verification & Quality Assurance Matrix

| Test Layer | Scope | Acceptance Criteria |
| :--- | :--- | :--- |
| **Unit & Property Tests (`cargo test`)** | `CORD2C`/`CORD2S` rotated fallback + strict mode, element symmetry/PSD/patch tests, `USET` typed indices + `SPOINT`, batched `EMA`, partitioned `MCE2`, Sylvester inertia | Patch tests pass; 6 zero-energy RB modes satisfy $\|k_e \phi_{\text{rb}}\| / (\|k_e\| \|\phi_{\text{rb}}\|) < 10^{-12}$; `SymCsc` invariants checked in debug builds |
| **Golden & Sparse Parity Suite (`pytest`)** | Backend-parametrized invariants (`tests/test_round1..5_bucket1.py`), 3 analytical cases, 2k–50k DOF sparse-path suite, 300–700 DOF dual-mode test, Rust `fault-injection` Sturm tests | Elastic modes satisfy $|\lambda_R - \lambda_P| \le c\,\epsilon\,(\|K\| + |\lambda|\|M\|)$ with $\phi^T M \phi = 1$ and mode-relative residual $\le 10^{-6}$; exact RB count & classification; degenerate clusters verified by principal angles; exact `9137` / `AUTOSPC` / `WTMASS` / `MEFFMASS` / `RBMG` invariants |
| **NAFEMS Validation** | `CBAR`/`CBEAM`, `CQUAD4`/`CTRIA3`/`PCOMP`, `CHEXA8`/`CHEXA20`/`CTETRA10`, `RBE2`/`RBE3` | Match published NAFEMS reference targets on official NAFEMS reference meshes |
| **Memory, Concurrency & Determinism Audits** | Phase 0 SuiteSparse spike + 250k–1M DOF shell & 3D solid runs | Counting-allocator factor+workspace peak within 10% of symbolic prediction; bitwise-identical $K, M$ across 1 vs. 8 vs. 16 threads; tolerance & principal-angle reproducibility across macOS ARM, Linux x86-64, and Windows MSVC |
