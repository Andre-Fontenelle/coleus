r"""Phase 4 output formats, progress and cancellation (`_nastran_rs`).

1. `.op2` written by Rust (`LAMA`, `OUGV1`, `OQG1`; multi-subcase, GRID + SPOINT) read back
   with pyNastran and compared value-by-value (single precision, as Nastran writes it).
2. NPY directory, flat binary container (`nastran_io.read_flat_binary`) and HDF5
   (`nastran_io.write_hdf5`, h5py) round-trip the in-memory result exactly.
3. `.f06` file: eigenvalue summary + complete eigenvector table.
4. Phase-boundary progress callbacks (run on the calling thread, GIL released between
   polls) and cooperative cancellation via `CancellationToken`, a raising callback, or a
   pre-cancelled token.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

import nastran_io

pytestmark = pytest.mark.rust_only

_nastran_rs = pytest.importorskip("_nastran_rs")

DECK = """SOL 103
CEND
TITLE = Phase 4 output check
DISP = ALL
SUBCASE 1
  LABEL = Clamped
  METHOD = 1
  SPC = 1
SUBCASE 2
  LABEL = Free
  METHOD = 2
BEGIN BULK
EIGRL,1,,,6
EIGRL,2,,,10
MAT1,1,2.1+11,,0.3,7850.
PBAR,1,1,1.-3,1.-7,2.-7,3.-7
PSOLID,2,1
CORD2R,7,0,0.,0.,0.,0.,0.,1.
,1.,1.,0.
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.,7
GRID,3,,2.,0.,0.
SPOINT,50
CELAS2,90,1.+4,3,3,50,1
CONM2,91,3,,2.,,,,
,0.1,,0.1,,,0.1
CONM2,92,1,,2.,,,,
,0.1,,0.1,,,0.1
CELAS2,94,5.+3,50,1
CBAR,10,1,1,2,0.,1.,0.
CBAR,11,1,2,3,0.,1.,0.
SPC1,1,123456,1
ENDDATA
"""


@pytest.fixture(scope="module")
def subcases():
    scs = _nastran_rs.run_bdf_str(DECK)
    assert [sc.subcase_id for sc in scs] == [1, 2]
    return scs


def _pynastran_op2():
    pytest.importorskip("pyNastran")
    # pyNastran 1.4.1 predates NumPy 2.x removals; shim the two names it still uses.
    if not hasattr(np, "in1d"):
        np.in1d = np.isin  # type: ignore[attr-defined]
    if "chararray" not in np.__dict__:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            np.chararray = np.char.chararray  # type: ignore[attr-defined]
    from pyNastran.op2.op2 import OP2

    return OP2


def test_p4_op2_round_trips_through_pynastran(subcases, tmp_path: Path) -> None:
    OP2 = _pynastran_op2()
    path = tmp_path / "rust.op2"
    _nastran_rs.write_op2_subcases(path, subcases)
    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(path), build_dataframe=False)

    assert sorted(op2.eigenvectors) == [1, 2]
    assert sorted(op2.spc_forces) == [1, 2]
    assert len(op2.eigenvalues) == 2
    lamas = {lama.title.strip(): lama for lama in op2.eigenvalues.values()}

    f32 = dict(rtol=2e-6, atol=0.0)
    for sc in subcases:
        res = sc.result
        nm = res.n_modes
        lama = lamas[res.title]
        np.testing.assert_array_equal(lama.mode, np.arange(1, nm + 1))
        np.testing.assert_array_equal(lama.extraction_order, res.extraction_order)
        for got, want in (
            (lama.eigenvalues, res.eigenvalues),
            (lama.radians, res.radians),
            (lama.cycles, res.frequencies_hz),
            (lama.generalized_mass, res.gen_mass),
            (lama.generalized_stiffness, res.gen_stiff),
        ):
            np.testing.assert_allclose(got, want.astype(np.float32), **f32)

        gmap = res.g_dof_map
        is_sp = gmap[:, 2] == 1
        point_rows = np.flatnonzero((gmap[:, 1] == 1))  # first row of every point
        ids = gmap[point_rows, 0]
        for table, mat in ((op2.eigenvectors[sc.subcase_id], res.phi_g), (op2.spc_forces[sc.subcase_id], res.q_g)):
            np.testing.assert_array_equal(table.node_gridtype[:, 0], ids)
            np.testing.assert_array_equal(table.node_gridtype[:, 1], np.where(is_sp[point_rows], 2, 1))
            assert table.data.shape == (nm, len(ids), 6)
            want = np.zeros((nm, len(ids), 6), dtype=np.float32)
            for k, r in enumerate(point_rows):
                width = 1 if is_sp[r] else 6
                want[:, k, :width] = mat[r : r + width, :].T
            scale = max(float(np.max(np.abs(want))), 1e-30)
            np.testing.assert_allclose(table.data, want, rtol=2e-6, atol=1e-7 * scale)
        np.testing.assert_allclose(op2.eigenvectors[sc.subcase_id].eigns, res.eigenvalues.astype(np.float32), **f32)

    # The clamped subcase has non-zero SPC reactions at grid 1; the free one has none.
    assert np.max(np.abs(op2.spc_forces[1].data[:, 0, :])) > 0.0
    assert np.max(np.abs(op2.spc_forces[2].data)) == 0.0


def test_p4_npy_flat_binary_and_hdf5_round_trip_exactly(subcases, tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    res = subcases[0].result
    names = {
        "eigenvalues": res.eigenvalues,
        "frequencies_hz": res.frequencies_hz,
        "gen_mass": res.gen_mass,
        "residuals": res.residuals,
        "is_rigid_body": res.is_rigid_body,
        "phi_g": res.phi_g,
        "q_g": res.q_g,
        "g_dof_map": res.g_dof_map,
        "effective_mass": res.effective_mass,
        "grid_ids": res.grid_ids,
        "grid_xyz_basic": res.grid_xyz_basic,
    }

    written = res.write_npy(tmp_path / "npy")
    assert len(written) >= len(names)
    npy = nastran_io.read_npy_dir(tmp_path / "npy")
    assert np.load(tmp_path / "npy" / "phi_g.npy", mmap_mode="r").flags.f_contiguous
    res.write_binary(tmp_path / "r.bin")
    flat = nastran_io.read_flat_binary(tmp_path / "r.bin")
    assert set(npy) == set(flat)
    for name, want in names.items():
        np.testing.assert_array_equal(npy[name], want, err_msg=f"npy {name}")
        np.testing.assert_array_equal(flat[name], want, err_msg=f"flat {name}")

    # Element tables flatten to (eids, offsets, values) with col-major per-element blocks.
    for prefix, table in (("oef", res.element_forces), ("oes", res.element_stresses)):
        eids = flat[f"{prefix}_eids"]
        assert sorted(table) == list(eids)
        for k, eid in enumerate(eids):
            blk = flat[f"{prefix}_values"][flat[f"{prefix}_offsets"][k] : flat[f"{prefix}_offsets"][k + 1]]
            np.testing.assert_array_equal(blk.reshape(res.n_modes, -1).T, table[int(eid)])

    nastran_io.write_hdf5(subcases, tmp_path / "r.h5")
    h5 = nastran_io.read_hdf5(tmp_path / "r.h5")
    assert sorted(h5) == [1, 2]
    for sc in subcases:
        d = h5[sc.subcase_id]
        np.testing.assert_array_equal(d["phi_g"], sc.result.phi_g)
        np.testing.assert_array_equal(d["eigenvalues"], sc.result.eigenvalues)
        assert d["sturm_status"] == sc.result.sturm_status
        assert d["title"] == sc.result.title
        assert sorted(d["element_forces"]) == sorted(sc.result.element_forces)


def test_p4_f06_file_has_eigenvalue_summary_and_full_eigenvector_table(subcases, tmp_path: Path) -> None:
    res = subcases[1].result
    path = tmp_path / "r.f06"
    res.write_f06(path)
    text = path.read_text()
    assert "R E A L   E I G E N V A L U E S" in text
    rows = []
    for line in text.splitlines():
        tok = line.split()
        if len(tok) >= 7 and tok[0].isdigit() and tok[1].isdigit() and int(tok[0]) == len(rows) + 1:
            rows.append(float(tok[2]))
    np.testing.assert_allclose(rows, res.eigenvalues, rtol=1e-6, atol=1e-6 * np.max(np.abs(res.eigenvalues)))
    n_grid_rows = sum(1 for line in text.splitlines() if len(line.split()) == 8 and line.split()[1] == "G")
    assert n_grid_rows == res.n_modes * len(res.grid_ids)


def test_p4_progress_callback_reports_every_step_on_the_calling_thread() -> None:
    events = []
    caller = threading.get_ident()

    def progress(step, phase, detail, fraction):
        assert threading.get_ident() == caller
        events.append((step, phase, detail, fraction))

    scs = _nastran_rs.run_bdf_str(DECK, progress=progress)
    assert len(scs) == 2
    assert {e[0] for e in events} >= set(range(1, 13))
    fr = [e[3] for e in events]
    assert all(b >= a - 1e-12 for a, b in zip(fr, fr[1:]))
    assert events[-1][1] == "DONE" and events[-1][3] == 1.0


def test_p4_cancellation_via_token_callback_error_and_precancelled_token() -> None:
    deck = DECK

    # (a) Token cancelled from the progress callback at Step 6. Python callbacks are delivered
    # asynchronously (the calling thread polls every <= 50 ms), so the worker may already be a
    # few phase boundaries further on; it must still stop before finishing the run.
    tok = _nastran_rs.CancellationToken()
    seen = []

    def cancel_at_6(step, phase, detail, fraction):
        seen.append(step)
        if step == 6:
            tok.cancel()

    with pytest.raises(_nastran_rs.SolveCancelled):
        _nastran_rs.run_bdf_str(deck, progress=cancel_at_6, cancel_token=tok)
    assert tok.cancelled and 6 in seen

    # (b) A raising callback cancels the solve and its exception propagates unchanged.
    class Boom(RuntimeError):
        pass

    def boom(step, phase, detail, fraction):
        if step == 3:
            raise Boom("stop here")

    with pytest.raises(Boom, match="stop here"):
        _nastran_rs.run_bdf_str(deck, progress=boom)

    # (c) Pre-cancelled token: nothing runs.
    tok2 = _nastran_rs.CancellationToken()
    tok2.cancel()
    with pytest.raises(_nastran_rs.SolveCancelled):
        _nastran_rs.run_bdf_str(deck, cancel_token=tok2)


def test_p4_cancel_from_another_thread_and_gil_is_released() -> None:
    """A larger model solved on a worker thread: the main thread keeps running Python while
    the solve is in flight (GIL released), and `cancel()` from the main thread stops it."""
    n = 200
    lines = ["SOL 103", "CEND", "METHOD = 1", "SPC = 1", "BEGIN BULK", "EIGRL,1,,,40",
             "MAT1,1,2.+11,,0.3,7800.", "PSOLID,1,1"]
    gid = lambda i, j, k: 1 + i + j * (n + 1) + k * (n + 1) * 3  # noqa: E731
    for k in range(3):
        for j in range(3):
            for i in range(n + 1):
                lines.append(f"GRID,{gid(i, j, k)},,{i * 0.25},{j * 0.25},{k * 0.25}")
    eid = 1
    for k in range(2):
        for j in range(2):
            for i in range(n):
                c = [gid(i, j, k), gid(i + 1, j, k), gid(i + 1, j + 1, k), gid(i, j + 1, k)]
                c += [g + (n + 1) * 3 for g in c]
                lines.append(f"CHEXA,{eid},1," + ",".join(map(str, c[:6])) + "\n," + ",".join(map(str, c[6:])))
                eid += 1
    for k in range(3):
        for j in range(3):
            lines.append(f"SPC1,1,123,{gid(0, j, k)}")
    lines.append("ENDDATA")
    deck = "\n".join(lines) + "\n"

    tok = _nastran_rs.CancellationToken()
    started = threading.Event()
    outcome = {}

    def progress(step, phase, detail, fraction):
        started.set()

    def worker():
        try:
            outcome["result"] = _nastran_rs.run_bdf_str(deck, dense_threshold=0, progress=progress, cancel_token=tok)
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    t = threading.Thread(target=worker)
    t.start()
    assert started.wait(60)
    ticks = 0
    while t.is_alive() and ticks < 10_000:  # pure-Python work while Rust runs
        ticks += 1
    tok.cancel()
    t.join(120)
    assert not t.is_alive()
    assert ticks > 0
    assert isinstance(outcome.get("error"), _nastran_rs.SolveCancelled), outcome
