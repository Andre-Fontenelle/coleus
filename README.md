# coleus

A Rust-accelerated **NASTRAN SOL 103 (Real Eigenvalues / Normal Modes)** solver with Python bindings (`coleus`), a memory-mapped BDF parser, and multi-format result exporters.

## Overview

`coleus` implements the full 12-step NASTRAN SOL 103 pipeline (input & USET partitioning, element matrices, GPWG mass properties, MPC/rigid-element elimination, GPSP/AUTOSPC & SPC elimination, Guyan reduction, SUPORT/RBMG checks, dense or sparse multi-shift Lanczos eigensolver with Sturm sequence verification, modal normalization, SDR1 back-expansion, SDR2 forces/stresses/effective mass, and OFP output) in Rust, powered by [`faer`](https://crates.io/crates/faer) and vendored Apache-2.0 METIS ordering.

The repository contains:

- **`coleus`** (`python/coleus`): the Python package. Its compiled part, `coleus._core` (`rust/crates/nastran-py`), is a PyO3 + `rust-numpy` extension (`abi3-py310` for CPython 3.10+).
- **`coleus.io`**: Python I/O helpers for HDF5 export/import (`h5py`) and zero-copy memory-mapped readers for the flat binary container and `.npy` directories.
- **`nastran-cli`** (`rust/crates/nastran-cli`): standalone native command-line runner.
- **`sol103_beam.py`** & **`server.py`**: NumPy/SciPy reference implementation and interactive FastAPI + Three.js web explorer.

---

## Installation

```bash
python -m pip install coleus
```

This needs CPython 3.10 or newer, and also installs NumPy. Free-threaded builds (`3.13t`, `3.14t`) are not supported yet.

| Platform | What `pip` installs |
| :--- | :--- |
| **Linux x86-64**, glibc 2.28 or newer (Ubuntu 20.04, Debian 10, RHEL 8, ...) | Prebuilt wheel |
| **Windows x86-64** | Prebuilt wheel |
| **macOS**, Linux ARM, Alpine and others | Builds from source, which needs [Rust and a C compiler](#building-from-source) and takes a few minutes |

To also read and write HDF5 files with `coleus.io`, which needs `h5py`:

```bash
python -m pip install "coleus[io]"
```

### Quick Start

```python
import coleus

subcases = coleus.run_bdf_file("model.bdf")   # one entry per SUBCASE
print(subcases[0].result.frequencies_hz)

coleus.viewer.show(subcases)                  # the mode shapes in the browser, until Ctrl-C
```

### Verify the Installation

```bash
python -c "import coleus; print(coleus.backend_info())"
```

Expected output includes `coleus`, version, `abi3-py310`, `metis_enabled: True`, and the built-in Rust output formats (`['f06', 'npy', 'binary', 'op2']`).

### Package Layout

Everything is in one package:

- **`coleus`**: read and solve decks (`run_bdf_file`, `read_bdf_file`, ...).
- **`coleus.io`**: HDF5 export and import, and readers for the flat binary and `.npy` output.
- **`coleus.viewer`**: the interactive viewer.

`coleus._core` is the compiled extension. Use it through `coleus`, as its contents can change.

---

## Reading a `.bdf` File and Solving SOL 103 in Python

The `coleus` module provides two entry points for NASTRAN BDF decks:

- **`coleus.run_bdf_file(path, ...)`** — parses a `.bdf` / `.dat` file from disk (`path: str`, e.g. `str(Path(...))`) using memory-mapped I/O (`memmap2`), resolving relative `INCLUDE` directives automatically.
- **`coleus.run_bdf_str(content, base_dir=None, ...)`** — parses an in-memory BDF string (pass `base_dir` if the deck contains relative `INCLUDE` lines).

Both functions release the Python GIL during parsing and solving, support small-field (8-char), large-field (16-char `*`), and free-field (`,`) Bulk Data cards, and return a `list[SubcaseResult]` (one entry per `SUBCASE`, or a single subcase if the deck has no explicit `SUBCASE` blocks).

### Minimal Example

```python
from pathlib import Path
import coleus

# 1. Read and solve a .bdf file on disk
subcases = coleus.run_bdf_file("model.bdf")

# Or solve an in-memory BDF string:
# subcases = coleus.run_bdf_str(bdf_text, base_dir=".")

for sc in subcases:
    res = sc.result
    print(f"SUBCASE {sc.subcase_id} ({sc.label}): {res.n_modes} modes")
    print(f"  Solver:       {res.solver_used}")
    print(f"  Sturm status: {res.sturm_status} ({res.sturm_detail})")
    print(f"  Total mass:   {res.total_mass_input_units:.6g}")
    for i, (lam, hz, rb) in enumerate(
        zip(res.eigenvalues, res.frequencies_hz, res.is_rigid_body), start=1
    ):
        tag = " [RB]" if rb else ""
        print(f"  Mode {i:2d}: lambda = {lam:12.4e}  f = {hz:10.4f} Hz{tag}")
```

### Solver Options

Both `run_bdf_file` and `run_bdf_str` accept optional keyword arguments:

| Argument | Default | Description |
| :--- | :--- | :--- |
| `dense_threshold` | `500` | Use the dense eigensolver when the reduced a-set size is `<= dense_threshold`; otherwise use sparse multi-shift Lanczos. Set `0` to force the sparse path. |
| `num_threads` | `None` | Number of Rayon worker threads for the solve (`None` uses all available logical CPUs). |
| `seed` | `103` | Random seed for Lanczos starting blocks (ensures deterministic runs). |
| `strict_coord_singularity` | `False` | Treat singular coordinate-system / rigid-element edge cases as fatal errors instead of warnings. |
| `max_sturm_probes` | `24` | Maximum number of Sturm sequence verification probes during multi-shift Lanczos. |
| `progress` | `None` | Optional callback `progress(step: int, phase: str, detail: str, fraction: float)`. |
| `cancel_token` | `None` | Optional `coleus.CancellationToken` for cooperative cancellation. |
| `verbose` | `False` | Print the stage of the solve, the modes found so far and the time of each stage. |

With `verbose=True`, the last line is updated in place while the solver works. In a file or notebook, a new line appears at most every 10 seconds instead. `run_sol103` and `Model.solve` have it too.

```text
✓ Build the matrices                         0.4 s
✓ Constraints and reduction                  0.2 s
● Find the modes  1.8 s  25 %  13 of 50 modes found, shift 1, iteration 9
```

### Progress Callbacks and Cancellation

The solver runs on a Rust worker thread with the GIL released. Progress callbacks are safely delivered on the calling Python thread, and `Ctrl-C` (`KeyboardInterrupt`) or `CancellationToken.cancel()` stops the solve cleanly at the next phase boundary or Lanczos iteration. A factorization that has started is always finished first:

```python
import threading
import coleus

token = coleus.CancellationToken()

def on_progress(step: int, phase: str, detail: str, fraction: float) -> None:
    print(f"[{fraction * 100:5.1f}%] Step {step:2d} ({phase}): {detail}")

# Optional: cancel from another thread (e.g. a timeout)
timer = threading.Timer(60.0, token.cancel)
timer.start()

try:
    subcases = coleus.run_bdf_file(
        "large_model.bdf",
        num_threads=8,
        progress=on_progress,
        cancel_token=token,
    )
except coleus.SolveCancelled:
    print("Solve was cancelled.")
finally:
    timer.cancel()
```

For a large model, nearly all of the time goes to step 8, the search for the modes. With the sparse solver, `detail` then tells how far it is, such as `43 of 100 modes found, shift 2, iteration 17`. `fraction` follows the number of modes found. How many shifts are needed is not known in advance, so it does not predict the remaining time. The total is left out while it is unknown, which can happen with `V2`.

### Programmatic Model Solving (`run_sol103`)

If you construct a `NastranModel` in Python using `sol103_beam.py` (instead of reading a `.bdf` file), you can solve it directly with `coleus.run_sol103(py_model, ...)`, which returns a single `Sol103Result` (same result API as `sc.result` below).

---

## Extracting SOL 103 Results in All Available Formats

`coleus` supports **7 result extraction formats** covering direct NumPy post-processing, classic NASTRAN toolchains, zero-copy memory mapping, archival HDF5 storage, and 3D WebGL/Three.js visualization:

| Format | Precision | Multi-Subcase | Element Forces / Stresses | How to Extract / Write | How to Read Back |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **1. In-memory NumPy arrays** | `float64` | Per `sc.result` | Yes (`dict[eid, ndarray]`) | Properties on `Sol103Result` | Direct NumPy arrays |
| **2. NASTRAN `.f06` text** | Formatted text | One file / subcase | Summary only | `res.write_f06(path)` / `res.f06_text` | Any text editor / parser |
| **3. NASTRAN `.op2` binary** | `float32` | Single or multi-subcase | No (`LAMA`, `OUGV1`, `OQG1`) | `res.write_op2(path)` / `coleus.write_op2_subcases(path, subcases)` | `pyNastran.op2.op2.OP2` or NASTRAN post-processors |
| **4. NumPy `.npy` directory** | `float64` | One dir / subcase | Yes (CSR-flattened `oef_*`, `oes_*`) | `res.write_npy(dir_path)` | `np.load(..., mmap_mode="r")` / `coleus.io.read_npy_dir` |
| **5. Flat binary (`NRS103FB`)** | `float64` | One file / subcase | Yes (CSR-flattened `oef_*`, `oes_*`) | `res.write_binary(path)` | `coleus.io.read_flat_binary` (memory-mapped) |
| **6. HDF5 (`.h5`)** | `float64` | Single or multi-subcase | Yes (`/element_forces/<eid>`, `/element_stresses/<eid>`) | `coleus.io.write_hdf5(subcases, path)` | `coleus.io.read_hdf5` / `h5py.File` |
| **7. Packed 3D viz buffers** | `float32` | Per `sc.result` | N/A (geometry & mode displacements) | `res.mesh_bytes()` / `res.mode_bytes(mode)` | `struct` + `np.frombuffer` / Three.js `Float32Array` |

Below is a complete guide to every format. All examples assume you have solved a BDF file:

```python
import coleus
import numpy as np

subcases = coleus.run_bdf_file("model.bdf")
sc = subcases[0]
res = sc.result
```

---

### 1. In-Memory NumPy Arrays & Python Attributes

Every `SubcaseResult` exposes:

- `sc.subcase_id: int` — NASTRAN `SUBCASE` ID
- `sc.label: str` — `LABEL` string from Case Control
- `sc.ema_reused: bool` — `True` if stiffness/mass assembly (`K_nn`, `M_nn`) was reused from a prior subcase with identical `(MPC, COUPMASS, WTMASS)`
- `sc.psi_transformed_grdpnt: bool` — `True` if `GRDPNT` was shifted via the exact $\Psi$ transform
- `sc.result: Sol103Result` — the full SOL 103 result object

#### `Sol103Result` Attribute Reference

| Category | Attribute | Type / Shape | Description |
| :--- | :--- | :--- | :--- |
| **Eigenvalues** | `eigenvalues` | `ndarray[(n_modes,), float64]` | $\lambda_i = \omega_i^2$ ($\text{rad}^2/\text{s}^2$), sorted ascending |
| | `radians` | `ndarray[(n_modes,), float64]` | Angular frequencies $\omega_i$ (rad/s) |
| | `frequencies_hz` | `ndarray[(n_modes,), float64]` | Natural frequencies $f_i$ (Hz) |
| | `extraction_order` | `ndarray[(n_modes,), uintp]` | 1-based extraction order |
| | `gen_mass` | `ndarray[(n_modes,), float64]` | Generalized modal masses $\phi_i^T M_{aa} \phi_i$ |
| | `gen_stiff` | `ndarray[(n_modes,), float64]` | Generalized modal stiffnesses $\phi_i^T K_{aa} \phi_i$ |
| | `residuals` | `ndarray[(n_modes,), float64]` | Backward-error eigenpair residuals |
| | `is_rigid_body` | `ndarray[(n_modes,), bool]` | Rigid-body mode classification mask |
| | `is_negative_eig` | `ndarray[(n_modes,), bool]` | Genuinely negative non-rigid-body eigenvalue mask |
| **Mode Shapes & SPC Forces** | `phi_g` | `ndarray[(n_g_dofs, n_modes), float64]` | Full g-set eigenvectors in each grid's output (`CD`) frame |
| | `q_g` | `ndarray[(n_g_dofs, n_modes), float64]` | Full g-set modal SPC reaction forces |
| | `g_dof_map` | `ndarray[(n_g_dofs, 3), int64]` | Row map `(external_id, comp, is_spoint)` for `phi_g` / `q_g` |
| | `grid_ids` | `ndarray[(n_grids,), uint32]` | External `GRID` IDs in internal order |
| | `grid_xyz_basic` | `ndarray[(n_grids, 3), float64]` | Grid coordinates in Basic frame |
| **Element Recovery** | `element_forces` | `dict[int, ndarray[(n_comp, n_modes), float64]]` | `OEF1` modal forces by element ID (`CBAR`/`CBEAM`: 12 local end forces or 14 with warping; `CROD`: `[axial, torque]`; `CBUSH`: 6 element-frame forces; `CELAS`: 1) |
| | `element_stresses` | `dict[int, ndarray[(n_comp, n_modes), float64]]` | `OES1` modal stresses by element ID (`PSHELL`: `[sx, sy, txy]` at `Z1`, `Z2` = 6 rows; `PCOMP`: `[s1, s2, t12]` per ply; solids: 6 centroid stresses in Basic) |
| **Mass & Participation** | `participation` | `ndarray[(n_modes, 6), float64]` | Modal participation factors (`T1, T2, T3, R1, R2, R3`) |
| | `effective_mass` | `ndarray[(n_modes, 6), float64]` | Modal effective masses (`MEFFMASS`, `WTMASS`-scaled) |
| | `total_mass_input_units` | `float` | GPWG total mass/weight in input units (`WTMASS` divided out) |
| | `wtmass` | `float` | `PARAM,WTMASS`: multiply `total_mass_input_units` or `gpwg_m0` by it to compare with `effective_mass` |
| | `gpwg_cg` | `ndarray[(3,), float64]` | Center of gravity in Basic coordinates |
| | `gpwg_m0` | `ndarray[(6, 6), float64]` | 6x6 GPWG rigid-body mass matrix at reference point |
| | `gpwg_principal_inertias` | `ndarray[(3,), float64]` | Principal mass moments of inertia |
| **Diagnostics & Metadata** | `n_modes`, `n_g_dofs` | `int` | Mode count and g-set DOF count |
| | `title`, `backend_name` | `str` | Model title and `"rust"` |
| | `solver_used`, `shift_used` | `str`, `float` | Step 8 solver label and final shift $\sigma$ |
| | `max_m_ortho_err` | `float` | Max off-diagonal $M$-orthogonality error |
| | `sturm_status`, `sturm_detail` | `str`, `str` | `"VERIFIED"`, `"LOWER_CERTIFIED"`, or `"UNCERTIFIED"` |
| | `sturm_low_count`, `sturm_high_count` | `int`, `int \| None` | Sturm inertia counts at interval bounds |
| | `autospc_dofs` | `list[tuple[int, int, float]]` | `(gid, comp, stiffness_ratio)` entries constrained by `AUTOSPC` |
| | `rbmg_active`, `rbmg_passed`, `rbmg_max_epsilon`, `rbmg_status_msg` | `bool`, `bool`, `float`, `str` | Step 7 `SUPORT` / RBMG check results |
| | `warnings` | `list[str]` | Diagnostic warnings emitted across Steps 1–12 |
| | `f06_text` | `str` | Step 12 OFP `.f06` text summary |

#### Example: Extracting Mode Shapes, Reactions, and Element Forces for a Specific Grid/Element

```python
# Natural frequencies and generalized mass
freqs = res.frequencies_hz
gen_mass = res.gen_mass

# Extract mode shape [T1, T2, T3, R1, R2, R3] at GRID 3 for Mode 1 (index 0)
gmap = res.g_dof_map  # columns: [external_id, component (1..6), is_spoint (0 or 1)]
grid3_rows = (gmap[:, 0] == 3) & (gmap[:, 2] == 0)
mode1_grid3 = res.phi_g[grid3_rows, 0]
print("Mode 1 displacements at GRID 3 (CD frame):", mode1_grid3)

# Extract SPC reaction forces at GRID 1 for Mode 1
grid1_rows = (gmap[:, 0] == 1) & (gmap[:, 2] == 0)
spc_reactions_mode1 = res.q_g[grid1_rows, 0]

# Extract modal element forces (OEF1) and stresses (OES1)
for eid, forces in sorted(res.element_forces.items()):
    print(f"Element {eid} forces shape: {forces.shape}")  # (n_comp, n_modes)

for eid, stresses in sorted(res.element_stresses.items()):
    print(f"Element {eid} stresses shape: {stresses.shape}")  # (n_comp, n_modes)

# Cumulative modal effective mass fraction (T1, T2, T3)
meff_sum = res.effective_mass.sum(axis=0)
print("Total effective mass (T1..R3):", meff_sum)
```

---

### 2. NASTRAN `.f06` Text Report

`res.write_f06(path)` writes the full NASTRAN-style `.f06` report: any solver warnings, the Step 12 OFP summary (GPWG, eigenvalue table `R E A L   E I G E N V A L U E S`, Sturm/RBMG diagnostics, effective mass), and the complete `R E A L   E I G E N V E C T O R S` table for every mode and every `GRID`/`SPOINT` (in each grid's output `CD` frame).

```python
# Write one .f06 file per subcase
for sc in subcases:
    sc.result.write_f06(f"results_sc{sc.subcase_id}.f06")

# Or access the OFP summary text directly in memory
print(subcases[0].result.f06_text)
```

---

### 3. NASTRAN `.op2` Binary File (MSC 32-bit, pyNastran-Compatible)

`coleus` writes standard 32-bit little-endian Fortran-unformatted `.op2` files containing:

- **`LAMA`** — real eigenvalue summary table (`mode`, `extraction_order`, `eigenvalues`, `radians`, `cycles`, `generalized_mass`, `generalized_stiffness`)
- **`OUGV1`** — real eigenvectors for every `GRID` (`T1..R3`) and `SPOINT` in each grid's output (`CD`) frame
- **`OQG1`** — modal SPC reaction forces (`GRID` + `SPOINT`)

> **Notes:**
> - Like NASTRAN's default `PARAM,POST,-1`, numeric payloads in `.op2` are single precision (`float32`).
> - Element tables (`OEF1` / `OES1`) and geometry tables (`GEOM1`, …) are not written to `.op2`; use **NPY**, **Flat Binary**, or **HDF5** when you need double-precision (`float64`) arrays or element forces/stresses.

```python
# Single subcase -> .op2
subcases[0].result.write_op2("single_subcase.op2", subcase_id=subcases[0].subcase_id)

# All subcases combined into one .op2 file
coleus.write_op2_subcases("all_subcases.op2", subcases)
```

#### Reading `.op2` Back with `pyNastran`

```python
from pyNastran.op2.op2 import OP2

op2 = OP2(debug=False)
op2.read_op2("all_subcases.op2", build_dataframe=False)

# Inspect eigenvalues, eigenvectors, and SPC forces for SUBCASE 1
for title, lama in op2.eigenvalues.items():
    print(title, lama.cycles)

eigvecs_sc1 = op2.eigenvectors[1]   # shape: (n_modes, n_points, 6)
spc_sc1 = op2.spc_forces[1]         # shape: (n_modes, n_points, 6)
```

*(If you use `pyNastran==1.4.1` with NumPy 2.x, shim `np.in1d = np.isin` and `np.chararray = np.char.chararray` before importing `OP2`; see [tests/test_phase4_outputs.py](https://github.com/Andre-Fontenelle/coleus/blob/main/tests/test_phase4_outputs.py).)*

---

### 4. NumPy `.npy` Directory (Memory-Mappable, Double Precision)

`res.write_npy(dir_path)` creates `dir_path` (if needed) and writes 22 standard NumPy `.npy` v1.0 files in full double precision (`float64` / `int64` / `uint32` / `bool`):

- Modal vectors: `eigenvalues`, `radians`, `frequencies_hz`, `extraction_order`, `gen_mass`, `gen_stiff`, `residuals`, `is_rigid_body`, `is_negative_eig`
- Matrices & DOF/geometry tables: `phi_g` (Fortran column-major, zero-copy write), `q_g` (Fortran column-major), `g_dof_map`, `participation`, `effective_mass`, `grid_ids`, `grid_xyz_basic`
- Flattened element tables: `oef_eids`, `oef_offsets`, `oef_values` (element forces) and `oes_eids`, `oes_offsets`, `oes_values` (element stresses)

```python
import numpy as np
import coleus

# Write one .npy file per result array
written_paths = res.write_npy("out_npy")

# Read individual arrays with standard NumPy (memory-mapped)
freqs = np.load("out_npy/frequencies_hz.npy", mmap_mode="r")
phi_g = np.load("out_npy/phi_g.npy", mmap_mode="r")  # shape (n_g_dofs, n_modes), F-order

# Or load the entire directory as memory-mapped read-only arrays
arrays = coleus.io.read_npy_dir("out_npy")

# Unpack element forces (OEF1) for element index k
n_modes = len(arrays["eigenvalues"])
eids = arrays["oef_eids"]
offsets = arrays["oef_offsets"]
values = arrays["oef_values"]
for k, eid in enumerate(eids):
    blk = values[offsets[k] : offsets[k + 1]]
    elem_force_mat = blk.reshape(n_modes, -1).T  # shape: (n_comp, n_modes)
```

---

### 5. Flat Self-Describing Binary Container (`NRS103FB`)

`res.write_binary(path)` packs the exact same 22 arrays as the `.npy` writer into a single compact, self-describing, 8-byte-aligned little-endian file (`magic = b"NRS103FB"`, `version = 1`). This avoids creating dozens of files while still allowing zero-copy `mmap` reads into NumPy via `coleus.io.read_flat_binary`:

```python
import coleus

# Write single flat binary file (per subcase)
res.write_binary("subcase_1.bin")

# Zero-copy memory-mapped read back into NumPy arrays
data = coleus.io.read_flat_binary("subcase_1.bin")
print("Frequencies (Hz):", data["frequencies_hz"])
print("phi_g shape & F-order:", data["phi_g"].shape, data["phi_g"].flags.f_contiguous)

# Unpack element stresses (OES1) the same way as NPY
n_modes = len(data["eigenvalues"])
for k, eid in enumerate(data["oes_eids"]):
    s0, s1 = data["oes_offsets"][k], data["oes_offsets"][k + 1]
    stress_mat = data["oes_values"][s0:s1].reshape(n_modes, -1).T  # (n_comp, n_modes)
```

---

### 6. HDF5 (`.h5`, Multi-Subcase, Compressed, Double Precision)

HDF5 output is implemented on the Python side in `coleus.io` using `h5py` (so the core Rust wheel never links `libhdf5`). Install `h5py` with `pip install "coleus[io]"` or `pip install h5py`.

`coleus.io.write_hdf5` accepts:
- a `list[SubcaseResult]` directly from `run_bdf_file` / `run_bdf_str`,
- a single `Sol103Result` (stored under `/subcase_1`), or
- any iterable of `(subcase_id, Sol103Result)` pairs.

**HDF5 Hierarchy:**
```text
results.h5
├── attrs: format="coleus SOL 103 results", version=1
└── /subcase_<id>
    ├── attrs: title, sturm_status, sturm_detail, solver_used, shift_used,
    │          max_m_ortho_err, total_mass_input_units, n_modes, n_g_dofs
    ├── datasets: eigenvalues, radians, frequencies_hz, extraction_order,
    │             gen_mass, gen_stiff, residuals, is_rigid_body, is_negative_eig,
    │             phi_g, q_g, g_dof_map, participation, effective_mass,
    │             grid_ids, grid_xyz_basic
    ├── /element_forces/<eid>     # shape: (n_comp, n_modes)
    └── /element_stresses/<eid>   # shape: (n_comp, n_modes)
```

```python
import h5py
import coleus

# Write all subcases with gzip compression (applied to datasets with >= 1024 elements)
coleus.io.write_hdf5(subcases, "results.h5", compression="gzip")

# Read everything back into plain Python dicts + NumPy arrays
loaded = coleus.io.read_hdf5("results.h5")
sc1 = loaded[1]
print(sc1["title"], sc1["sturm_status"], sc1["frequencies_hz"])
print("Element forces keys:", list(sc1["element_forces"].keys()))

# Or inspect selectively with h5py directly (lazy slicing without loading full file)
with h5py.File("results.h5", "r") as f:
    freqs = f["subcase_1/frequencies_hz"][:]
    mode1 = f["subcase_1/phi_g"][:, 0]
```

---

### 7. Packed 3D Visualization Binary Buffers (`mesh_bytes` / `mode_bytes`)

For interactive 3D rendering (used by the Three.js frontend in `web/`), `Sol103Result` exports flat little-endian binary buffers directly from Rust without JSON conversion:

- **`res.mesh_bytes() -> bytes`**:
  - 20-byte header: 5 little-endian `uint32` values `[magic ("NRVM"), version (1), n_nodes, n_line_idx, n_tri_idx]`
  - `positions`: `float32[3 * n_nodes]` — undeformed grid coordinates in the Basic frame
  - `lines`: `uint32[n_line_idx]` — pairs of 0-based node indices for 1D elements and rigid spokes
  - `tris`: `uint32[n_tri_idx]` — triples of 0-based node indices for shell faces and exterior solid skins
- **`res.mode_bytes(mode: int) -> bytes`**:
  - `float32[3 * n_grids]` — Basic-frame translational displacements `[dx, dy, dz]` per grid for 0-based `mode` (already transformed from each grid's `CD` frame via $T_{cd}$).

```python
import struct
import numpy as np

mesh_buf = res.mesh_bytes()
magic, version, n_nodes, n_line_idx, n_tri_idx = struct.unpack_from("<5I", mesh_buf, 0)
assert magic == int.from_bytes(b"NRVM", "little") and version == 1

offset = 20
positions = np.frombuffer(mesh_buf, dtype="<f4", count=3 * n_nodes, offset=offset).reshape(n_nodes, 3)
offset += 12 * n_nodes
lines = np.frombuffer(mesh_buf, dtype="<u4", count=n_line_idx, offset=offset).reshape(-1, 2)
offset += 4 * n_line_idx
tris = np.frombuffer(mesh_buf, dtype="<u4", count=n_tri_idx, offset=offset).reshape(-1, 3)

# Basic-frame translational displacements for Mode 1 (0-based index 0)
mode0_disp = np.frombuffer(res.mode_bytes(0), dtype="<f4").reshape(n_nodes, 3)
deformed_positions = positions + 0.1 * mode0_disp
```

---

## Interactive Viewer (`coleus.viewer`)

The wheel includes a browser-based viewer for `.bdf` models and for the Rust solver's results. It needs no extra packages and works offline.

```python
import coleus

coleus.viewer.show("wing.bdf")                       # the model only, without solving it
coleus.viewer.show(coleus.run_bdf_file("wing.bdf"))  # with its modes; both block until Ctrl-C

viewer = coleus.viewer.show(results, block=False)    # returns at once
print(viewer.url)
viewer.close()
```

`show` takes the path of a `.bdf` file, one `Sol103Result`, or the list from `run_bdf_file` / `run_bdf_str`. It serves on a free port of `127.0.0.1` and opens the browser (`open_browser=False` to skip that).

Given a `.bdf` file, the viewer shows the model without anything that needs modes. The deck can be for any solution and does not have to be ready to run. The model checks list undefined grids, properties and materials, unconnected grids, and the cards that are not shown, along with the mass properties. For a model in memory, pass `coleus.read_bdf_str(text)`.

The **Solve** and **Solve settings** buttons are there until the model is solved. These commands (Cmd+K) do the same and more. For results passed in from Python, they solve the same subcases again with the same solver options, and the results in Python stay as they are:

- **Solve for modes (SOL 103)** solves the deck with its constraints and `EIGRL`, and shows the modes. Without an `EIGRL` card it finds the 10 lowest. If it takes more than a second, a panel shows the stage of the solve, the number of modes found so far and the time each stage took, with a button to cancel. Click its title to fold it.
- **Solve settings** lists the number of modes, frequency range, title and the `PARAM`s `WTMASS`, `COUPMASS`, `AUTOSPC`, `K6ROT` and `GRDPNT`. Changes apply to all subcases from the next solve on. They last while the viewer runs, and the file is never changed.
- **Edit property**, **Edit material** and **Edit element** find a card by its ID and list its values, such as `T`, `E`, `RHO` or `ZOFFS`. Properties and `CONROD`s list those of their materials too, and can refer to another material of the file. Changed values count from the next solve on, like the settings, and show the original next to them. A change to a material applies to everything that uses it. The grids and coordinate systems of an element cannot be changed.
- **Add property** and **Add material** create a card, blank or as a copy of another one, and go on to its values. A new material can be chosen as the `MID` of a property. New cards exist only in the viewer and are not written to the file.
- **Assign property** gives a property to all elements of another one, or to those with the IDs you type, such as `1-50, 77`. IDs without an element are pointed out. For a single element, choose it as the `PID` in **Edit element**, or click the property ID in the panel of the selected element. The material IDs there can be changed the same way, for that element only or for all with its property. The "Edit" button beside a card in that panel, or on the row of a property under Groups, lists its values.
- **Undo last change** (Cmd+Z) and **Redo** (Cmd+Shift+Z) go through the changes one by one.
- **Changes and solves** opens a panel with every difference from the file, each with a reset, and every solve so far. "Modified: 3 changes" under the title opens it too. Click a solve to go back to its settings and results. The nominal solve, with the values of the file, has a green frame. Results that `Model.solve` found with `settings`, and those of a sweep point, come with these as changes from the file. The modes of the solve on screen are listed beside the most similar ones of the nominal solve, with the change in frequency and the MAC. Without a nominal solve, they are compared with the first one. While the panel is open and the colors are set to **Nodal line**, the model has the nodal line of every solve, each in a color of its own that the list and the legend show too. Each solve takes part with the mode that is most like the one on screen, and has no line if none is (MAC below 0.5). Modes with equal frequencies can come out as any mix of each other, so such a mode of another solve is turned to match the one on screen; if only the solve on screen has them, there is no line, and the legend says so. At most nine lines are drawn, with the nominal solve and the latest ones first. The viewer keeps up to 2 GB of results; beyond that, the oldest solves keep their frequencies and MAC but have to be solved again to be shown.
- **Copy changes** copies the changes as Python code that reads the file and solves it with them. With `block=False`, `viewer.settings` has them too, for `Model.solve`. Otherwise the code is printed when you stop the viewer with Ctrl-C, if there are changes.
- **Reload file** reads the file again after you edit it, and drops the changes and all solves, after asking. It is only there for a model opened from a file.

The page is headed by the `TITLE` of the deck or, without one, by the name of its file.

From Python, `coleus.read_bdf_file("wing.bdf").solve({"modes": 20, "cards": {"MAT1 1": {"E": 7e10}}})` does the same.

`python -m coleus.viewer wing.bdf` solves a deck and shows it, or shows only the model if it cannot be solved. `--no-solve` skips the solve. Given a folder from `save_sweep`, it opens that sweep.

### Material sweeps

To see how the modes change with one or two material properties, give their ranges. Far fewer full solves than points are needed:

```python
model = coleus.read_bdf_file("wing.bdf")
sweep = model.sweep({"MAT1 1": {"E": (7e9, 7e11), "G": (2.6e9, 2.6e11)}}, points=9)

sweep.frequencies_hz                               # (9, 9, number of modes)
result = sweep.result(4, 7)                        # the normal result of one point
coleus.viewer.show(sweep)                         # frequencies, sensitivities and mode shapes
coleus.viewer.save_sweep(sweep, "wing_sweep")     # to open again with show("wing_sweep")
```

See [docs/reduced_basis_sweep.md](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/reduced_basis_sweep.md) for the options, method, accuracy and limits.

### Using the viewer

With results, the viewer has all of these:

- **Mode**: pick it from the list, or step with the arrow buttons or Ctrl+Left / Ctrl+Right (Cmd on a Mac).
- **Commands**: press Cmd+K (Ctrl+K on Windows and Linux) for a list of commands, and type to filter it. Type an ID to select that grid or element and zoom in on it (`12`, `grid 12`, `CQUAD4 12`), the ID of a property or material to edit it (`PSHELL 3`), or `mode 7` to go to a mode. The mode overview and model checks open from here.
- **Mode overview**: all modes in one table, with their frequency and effective mass as a percentage of the model's, per mode or as a running total. Rotations are about the `GRDPNT` reference point. Click a row to show that mode.
- **Model checks**: solver warnings, total mass, center of gravity, inertia matrix (about the center of gravity, in basic axes) and the directions `AUTOSPC` fixed, grouped and marked on the model. A grid without stiffness in a translation is listed as loose, as it often lacks a connection.
- **Section cut** (from the commands): hides the model on one side of a plane across X, Y or Z, which a slider moves. The plane goes through the undeformed model, so the same part stays visible as it moves. Clicks and ID labels only reach what is left.
- **Shape**: undeformed, deformed or animated; the amplitude is the peak displacement as a percentage of the model's bounding-box diagonal.
- **Color**: by group, by displacement X/Y/Z (basic system) or magnitude, or by strain energy as a percentage of the mode's total. While animated, displacement and strain energy colors follow the motion on a scale fixed at its peak. For X, Y and Z, **Flat (+/−)** has one color per sign, and **Nodal line** shows the model in light gray with a line where that displacement is zero, supports included. "Find element" in the strain energy legend selects the element with the highest value and zooms in on it.
- **Groups**: color, opacity and visibility per element type or per property ID. Click a group to hide or show it, drag across it to set its opacity, and click its color to change it. The rest of the model fades while the pointer is on a row. With more than 20 properties, those on the same type of card share a row, which controls them all; its arrow lists them. While coloring by strain energy, each row shows the group's share of the mode's total in place of its number of elements.
- **Click** a grid for its coordinates in CP and basic, or an element for its grids, property and material values. A grid under the pointer wins over the element; zoom in to click elements of a dense mesh.
- **Copy image** puts a picture of the model, its labels and the legend on the clipboard, with a transparent background and a caption with the model, mode and frequency. **Save GIF** downloads one cycle of the motion, in the same way. The command **Picture options** turns the caption off, or a dark background on.

Beams are drawn from grid to grid without their offsets, and solids by their corner nodes. Masses, grounded springs and zero-length elements are markers. Springs that only connect scalar points have no position and are not drawn.

The same data is available from Python. It is built on the first call and costs nothing during a solve:

- `res.element_strain_energy()`: `(n_elements, n_modes)` array of `0.5 u_e^T K_e u_e`, rows ordered as `res.element_ids`, `NaN` for `CONM2`, `RBE2`, `RBAR` and `RBE3`. For elastic modes each column sums to `gen_stiff / 2`.
- `res.element_info(eid)`: type, property ID, grids, and the element, property and material values.

---

## Complete End-to-End Example Script

The script below creates a multi-subcase SOL 103 `.bdf` file, solves it from Python, and exports the results in **every** supported format:

```python
from pathlib import Path
import coleus

DECK = """SOL 103
CEND
TITLE = Cantilever and Free-Free Beam Example
DISP = ALL
SPCFORCES = ALL
ELFORCE = ALL
MEFFMASS = ALL
SUBCASE 1
  LABEL = Clamped
  METHOD = 1
  SPC = 1
SUBCASE 2
  LABEL = Free-Free
  METHOD = 2
BEGIN BULK
EIGRL,1,,,6
EIGRL,2,,,10
MAT1,1,2.1+11,,0.3,7850.
PBAR,1,1,1.-3,1.-7,2.-7,3.-7
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,2.,0.,0.
CONM2,91,3,,2.,,,,
,0.1,,0.1,,,0.1
CONM2,92,1,,2.,,,,
,0.1,,0.1,,,0.1
CBAR,10,1,1,2,0.,1.,0.
CBAR,11,1,2,3,0.,1.,0.
SPC1,1,123456,1
ENDDATA
"""

out_dir = Path("sol103_out")
out_dir.mkdir(exist_ok=True)

bdf_path = out_dir / "beam.bdf"
bdf_path.write_text(DECK)

# Read and solve the .bdf file
subcases = coleus.run_bdf_file(str(bdf_path))

# 1. In-memory NumPy access
for sc in subcases:
    r = sc.result
    print(f"SUBCASE {sc.subcase_id} ({sc.label}): Hz = {r.frequencies_hz.round(3)}")

    # 2. .f06 text report (per subcase)
    r.write_f06(out_dir / f"beam_sc{sc.subcase_id}.f06")

    # 4. NumPy .npy directory (per subcase)
    r.write_npy(out_dir / f"npy_sc{sc.subcase_id}")

    # 5. Flat binary container NRS103FB (per subcase)
    r.write_binary(out_dir / f"beam_sc{sc.subcase_id}.bin")

    # 7. Packed 3D mesh & first mode binary buffers
    (out_dir / f"mesh_sc{sc.subcase_id}.nrvm").write_bytes(r.mesh_bytes())
    (out_dir / f"mode0_sc{sc.subcase_id}.f32").write_bytes(r.mode_bytes(0))

# 3. Multi-subcase .op2 binary file
coleus.write_op2_subcases(out_dir / "beam.op2", subcases)

# 6. Multi-subcase HDF5 file (requires h5py)
coleus.io.write_hdf5(subcases, out_dir / "beam.h5", compression="gzip")
```

---

## Supported NASTRAN BDF Features

- **Deck structure**: Executive Control (`SOL 103`), Case Control (`TITLE`, `SUBCASE`, `LABEL`, `METHOD`, `SPC`, `MPC`, `SUPORT1`, `DISP`, `SPCFORCES`, `ELFORCE`, `STRESS`/`ELSTRESS`, `MEFFMASS`, `RIGID`, global and subcase `PARAM` overrides), `INCLUDE` directives (relative, cycle-checked), and small-field (8-char), large-field (16-char `*`), and free-field (`,`) Bulk Data with NASTRAN implicit exponent floats (`1.0-5`, `1.-5`, `1.5D-4`).
- **Geometry & coordinate systems**: `GRID` (including `PS`), `SPOINT` (with `THRU`), `CORD2R`, `CORD2C`, `CORD2S`.
- **Materials**: `MAT1`, `MAT2` (shells), `MAT8` (shells), `MAT9` (solids, with `CORDM` of the `PSOLID` blank, `0` or a coordinate system, but not `-1`). `MID4` of the `PSHELL` is not supported. Material fields for temperature, damping and strength are ignored.
- **Elements & properties**:
  - 0D / springs / bushings / masses: `CONM2` (including `CID=-1`), `PELAS`/`CELAS1`/`CELAS2`, `PBUSH`/`CBUSH`
  - 1D rods, bars & beams: `PROD`/`CROD`/`CONROD`, `PBAR`/`CBAR`, `PBEAM`/`CBEAM`
  - 2D shells & composites: `PSHELL`/`PCOMP` with `CQUAD4` and `CTRIA3`
  - 3D solids: `PSOLID` with `CHEXA` (8/20), `CPENTA` (6/15), `CTETRA` (4/10)
  - Rigid elements: `RBE2`, `RBAR` (independent DOFs at one end or split between both), `RBE3`
- **Constraints, reduction & eigensolver**: `SPC`, `SPC1` (`THRU`), `SPCADD`, `MPC`, `MPCADD`, `OMIT`, `OMIT1` (`THRU`), `SUPORT`, `SUPORT1`, `EIGRL`.
- **Parameters (`PARAM`)**: `AUTOSPC`, `EPZERO`, `GRDPNT`, `WTMASS`, `COUPMASS`, `K6ROT`.

---

## Building from Source

| Component | Requirement |
| :--- | :--- |
| **Rust** | `rustc` / `cargo` `>= 1.85` (Rust 2024 edition) |
| **C compiler** | For the vendored METIS (`metis-sys`): Xcode Command Line Tools on macOS, `gcc` / `build-essential` on Linux, or MSVC Build Tools on Windows |

`pip` gets everything else, including `maturin`. Clone the repository, then create and activate a virtual environment:

```bash
git clone https://github.com/Andre-Fontenelle/coleus.git
cd coleus
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\Activate.ps1     # Windows (PowerShell)
```

To only use the package, run `python -m pip install .`.

To work on it, install the development, server and test dependencies too. After each change to the Rust code, compile it again with `maturin`:

```bash
python -m pip install -e ".[dev]"
maturin develop --release
```

> Use `--release` for normal usage and benchmarks; debug builds are slower.

To build a wheel for CPython 3.10 and newer, as the release workflow does:

```bash
maturin build --release --out dist
```

---

## Standalone CLI, Testing, and Web Explorer

### Standalone Rust CLI (`nastran-cli`)

You can also run `.bdf` files without Python using the native CLI:

```bash
cargo run --manifest-path rust/Cargo.toml --release -p nastran-cli -- \
  model.bdf \
  --f06 out.f06 \
  --op2 out.op2 \
  --npy out_npy \
  --bin out.bin \
  --threads 8 \
  --progress
```

For multi-subcase decks, `--f06`, `--bin`, and `--npy` automatically append `_sc<ID>` per subcase, while `--op2` combines all subcases into one file.

### Running Tests

```bash
# Rust workspace unit & integration tests (excluding PyO3 cdylib)
cargo test --manifest-path rust/Cargo.toml --workspace --exclude nastran-py --all-features

# Python test suite (verifies Rust vs Python reference parity + all output formats)
python -m pytest -q --backend=both
```

### Interactive Web Explorer

With `[dev]` dependencies installed (`fastapi`, `uvicorn`), launch the interactive 3D solver and DMAP step inspector:

```bash
python server.py
```

---

## Further Documentation

Detailed mathematical, algorithmic, and benchmark documentation lives in [`docs/`](https://github.com/Andre-Fontenelle/coleus/tree/main/docs):

- [NASTRAN SOL 103 Architectural Review](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/NASTRAN_SOL103_REVIEW.md)
- [Step-by-Step DMAP Walkthroughs (Rust Production Solver)](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/steps/rust/step01_input_and_uset.md) (`docs/steps/rust/step01_input_and_uset.md` through `step12_ofp_output.md`)
- [Step-by-Step DMAP Walkthroughs (Python Reference)](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/steps/python/step01_input_and_uset.md) (`docs/steps/python/step01_input_and_uset.md` through `step12_ofp_output.md`)
- [Rust SOL 103 Implementation Plan](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/RUST_SOL103_IMPLEMENTATION_PLAN.md)
- [Phase 5 Benchmark & Profiling Report](https://github.com/Andre-Fontenelle/coleus/blob/main/docs/phase5_benchmark_report.md)

---

## License and Trademarks

`coleus` is licensed under the [Apache License 2.0](https://github.com/Andre-Fontenelle/coleus/blob/main/LICENSE). [THIRD_PARTY_LICENSES.txt](https://github.com/Andre-Fontenelle/coleus/blob/main/THIRD_PARTY_LICENSES.txt) lists the software included in its wheels.

NASTRAN is a registered trademark of NASA. This is an independent project. It is not affiliated with or endorsed by NASA or any vendor of a Nastran product, and contains no code from them.
