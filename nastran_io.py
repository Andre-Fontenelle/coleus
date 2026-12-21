"""Python-side I/O helpers for Rust SOL 103 results (`_nastran_rs`).

The Rust core writes `.f06`, NPY, the flat binary container and `.op2` itself
(`RustSol103Result.write_f06/write_npy/write_binary/write_op2`, plus
`_nastran_rs.write_op2_subcases`). HDF5 is written here with `h5py` so the core wheel
never links libhdf5; this module also reads the flat binary container back into NumPy.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple, Union

import numpy as np

FLAT_BINARY_MAGIC = b"NRS103FB"
_FLAT_DTYPES = {1: np.dtype("<f8"), 2: np.dtype("<u4"), 3: np.dtype("<i8"), 4: np.dtype("bool")}

# Arrays stored per subcase in HDF5 (attribute name on RustSol103Result -> dataset name).
_HDF5_ARRAYS: Tuple[str, ...] = (
    "eigenvalues",
    "radians",
    "frequencies_hz",
    "extraction_order",
    "gen_mass",
    "gen_stiff",
    "residuals",
    "is_rigid_body",
    "is_negative_eig",
    "phi_g",
    "q_g",
    "g_dof_map",
    "participation",
    "effective_mass",
    "grid_ids",
    "grid_xyz_basic",
)
_HDF5_ATTRS: Tuple[str, ...] = (
    "title",
    "sturm_status",
    "sturm_detail",
    "solver_used",
    "shift_used",
    "max_m_ortho_err",
    "total_mass_input_units",
    "n_modes",
    "n_g_dofs",
)


def read_flat_binary(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Read a `NRS103FB` flat binary container (see `nastran_sol103::output::flatbin`).

    Arrays are memory-mapped read-only views; 2-D Fortran-order entries (`phi_g`, `q_g`)
    come back as `(n_g_dofs, n_modes)` arrays without a transpose copy.
    """
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    head = bytes(raw[:16])
    if head[:8] != FLAT_BINARY_MAGIC:
        raise ValueError(f"{path}: not a NRS103FB flat binary file")
    version, n_arrays = struct.unpack_from("<II", head, 8)
    if version != 1:
        raise ValueError(f"{path}: unsupported flat binary version {version}")
    out: Dict[str, np.ndarray] = {}
    directory = bytes(raw[16 : 16 + 64 * n_arrays])
    for k in range(n_arrays):
        entry = directory[64 * k : 64 * (k + 1)]
        name = entry[:32].split(b"\0", 1)[0].decode("ascii")
        dtype_code, ndim, fortran, _reserved, d0, d1 = struct.unpack_from("<6I", entry, 32)
        (offset,) = struct.unpack_from("<Q", entry, 56)
        dtype = _FLAT_DTYPES[dtype_code]
        shape = (d0,) if ndim == 1 else (d0, d1)
        count = int(np.prod(shape))
        flat = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        out[name] = flat.reshape(shape, order="F" if fortran else "C")
    return out


def _as_pairs(results: Any) -> Sequence[Tuple[int, Any]]:
    """Accept a single RustSol103Result, a list of RustSubcaseResult, or (id, result) pairs."""
    if hasattr(results, "eigenvalues"):
        return [(1, results)]
    pairs = []
    for item in results:
        if hasattr(item, "subcase_id") and hasattr(item, "result"):
            pairs.append((int(item.subcase_id), item.result))
        else:
            sid, res = item
            pairs.append((int(sid), res))
    return pairs


def write_hdf5(results: Any, path: Union[str, Path], *, compression: str | None = "gzip") -> Path:
    """Write one or more Rust SOL 103 results to HDF5 via `h5py`.

    Layout: `/subcase_<id>/<array>` datasets (`phi_g`/`q_g` are `(n_g_dofs, n_modes)`) with
    scalar metadata as group attributes, plus `/subcase_<id>/element_forces/<eid>` and
    `/element_stresses/<eid>` datasets of shape `(n_per_mode, n_modes)`.
    """
    import h5py

    path = Path(path)
    with h5py.File(path, "w") as h5:
        h5.attrs["format"] = "nastran-rs SOL 103 results"
        h5.attrs["version"] = 1
        for sid, res in _as_pairs(results):
            grp = h5.create_group(f"subcase_{sid}")
            for name in _HDF5_ARRAYS:
                arr = np.asarray(getattr(res, name))
                kw = {"compression": compression} if compression and arr.size >= 1024 else {}
                grp.create_dataset(name, data=arr, **kw)
            for name in _HDF5_ATTRS:
                grp.attrs[name] = getattr(res, name)
            for table in ("element_forces", "element_stresses"):
                sub = grp.create_group(table)
                for eid, arr in sorted(getattr(res, table).items()):
                    sub.create_dataset(str(eid), data=np.asarray(arr))
    return path


def read_hdf5(path: Union[str, Path]) -> Dict[int, Dict[str, Any]]:
    """Read an HDF5 file written by :func:`write_hdf5` into plain dicts (for tests/tools)."""
    import h5py

    out: Dict[int, Dict[str, Any]] = {}
    with h5py.File(path, "r") as h5:
        for gname, grp in h5.items():
            sid = int(gname.split("_", 1)[1])
            d: Dict[str, Any] = {k: v[()] for k, v in grp.items() if not isinstance(v, h5py.Group)}
            d.update({k: grp.attrs[k] for k in grp.attrs})
            for table in ("element_forces", "element_stresses"):
                d[table] = {int(k): v[()] for k, v in grp[table].items()}
            out[sid] = d
    return out


def read_npy_dir(path: Union[str, Path], names: Iterable[str] | None = None) -> Mapping[str, np.ndarray]:
    """Load the `.npy` files written by `RustSol103Result.write_npy` (memory-mapped)."""
    path = Path(path)
    files = sorted(path.glob("*.npy")) if names is None else [path / f"{n}.npy" for n in names]
    return {f.stem: np.load(f, mmap_mode="r") for f in files}
