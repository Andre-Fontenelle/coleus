r"""Phase 2 Exit-Gate Pytest Suite:
  1. Certified Multi-Shift Block Lanczos (`sturm_status == 'VERIFIED'`) on sparse models,
     including interior `V1 > 0` and `[V1, V2]` frequency bands cross-checked against Python.
  2. Forced multiplicity-12 degenerate cluster (`MAXSET=4 < 12`) recovered & certified `VERIFIED`
     on the sparse multi-shift path.
  3. Full `nastran-bdf` deck parser (`run_bdf_str` & `run_bdf_file`): small-field, large-field `*`,
     free-field `,`, implicit exponents (`1.0-5`, `1.5D-4`), `+`/`*`/blank continuations,
     `INCLUDE` + cycle rejection, `SPCADD`/`MPCADD`, Case Control vs Bulk `PARAM` precedence.
  4. Multi-`SUBCASE` grouping by `(MPC, SPC, METHOD)` with `EMA` reuse & exact $\Psi$-transformed
     `GRDPNT` verified against independent Python scratch solves.
  5. Dynamic C-ABI v1 `libloading` `IndefiniteFactor` plugin end-to-end integration test.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import sol103_beam as s
from tests._helpers import make_beam
from tests.parity import PythonSol103Backend


@pytest.mark.rust_only
def test_p2_sparse_interior_v1_v2_band_matches_python_and_is_verified() -> None:
    """Interior frequency band V1 > 0 and [V1, V2] on the sparse multi-shift path
    must match the Python oracle to machine precision and report VERIFIED Sturm!
    """
    _nastran_rs = pytest.importorskip("_nastran_rs")

    m_full = make_beam(
        n_elem=12,
        L=2.0,
        b=0.04,
        h=0.02,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=16),
    )
    py_backend = PythonSol103Backend()
    r_py_full = py_backend.solve(m_full)
    freqs = r_py_full.frequencies_hz

    # Pick an interior band [V1, V2] cleanly separating modes 4..10 (0-indexed)
    v1 = 0.5 * (float(freqs[3]) + float(freqs[4]))
    v2 = 0.5 * (float(freqs[10]) + float(freqs[11]))

    m_band = make_beam(
        n_elem=12,
        L=2.0,
        b=0.04,
        h=0.02,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(v1=v1, v2=v2, nd=None),
    )
    r_py_band = py_backend.solve(m_band)
    r_rs_sparse = _nastran_rs.run_sol103(m_band, dense_threshold=0)

    assert r_rs_sparse.sturm_status == "VERIFIED", r_rs_sparse.sturm_detail
    assert len(r_rs_sparse.frequencies_hz) == len(r_py_band.frequencies_hz) == 7
    np.testing.assert_allclose(
        r_rs_sparse.frequencies_hz, r_py_band.frequencies_hz, rtol=1e-9, atol=1e-6
    )
    assert r_rs_sparse.max_m_ortho_err < 1e-11
    assert float(np.max(r_rs_sparse.residuals)) < 1e-8


@pytest.mark.rust_only
def test_p2_forced_multiplicity_12_degenerate_cluster_verified() -> None:
    """12 identical decoupled cantilevers (multiplicity-12 degenerate cluster at every mode!)
    solved with small MAXSET=4 (< 12) on the forced sparse path must recover ALL 12 modes
    of the fundamental bending cluster and certify VERIFIED via Sturm-triggered restarts.
    """
    _nastran_rs = pytest.importorskip("_nastran_rs")

    L = 1.0
    b, h = 0.04, 0.02
    E, rho = 2.1e11, 7850.0
    A = b * h
    Iz = h * b**3 / 12.0
    Iy = b * h**3 / 12.0
    J = s.rectangular_torsion_J(b, h)

    grids = []
    cbars = []
    spcs = []
    n_copies = 12
    for c in range(n_copies):
        g0 = c * 10 + 1
        g1 = c * 10 + 2
        g2 = c * 10 + 3
        y_off = c * 2.0
        grids.append(s.Grid(g0, (0.0, y_off, 0.0)))
        grids.append(s.Grid(g1, (0.5 * L, y_off, 0.0)))
        grids.append(s.Grid(g2, (L, y_off, 0.0)))
        cbars.append(s.CBar(c * 10 + 1, 1, g0, g1, (0.0, 1.0, 0.0)))
        cbars.append(s.CBar(c * 10 + 2, 1, g1, g2, (0.0, 1.0, 0.0)))
        spcs.append((g0, (1, 2, 3, 4, 5, 6)))

    eigrl = s.EigrlCard(nd=12, norm="MASS")
    eigrl.maxset = 4  # type: ignore[attr-defined]

    model = s.NastranModel(
        title="12 Identical Cantilevers (Multiplicity-12 Degenerate Cluster)",
        grids=grids,
        materials={1: s.Mat1(1, E, 0.3, rho)},
        pbars={1: s.PBar(1, 1, A, Iz, Iy, J)},
        cbars=cbars,
        conm2s=[],
        spcs=spcs,
        eigrl=eigrl,
        coupmass=1,
    )

    r_dense = _nastran_rs.run_sol103(model, dense_threshold=500)
    r_sparse = _nastran_rs.run_sol103(model, dense_threshold=0)

    assert r_sparse.sturm_status == "VERIFIED", r_sparse.sturm_detail
    assert len(r_sparse.frequencies_hz) == 12
    np.testing.assert_allclose(r_sparse.frequencies_hz, r_dense.frequencies_hz, rtol=1e-9)
    # All 12 frequencies belong to the exact same multiplicity-12 degenerate cluster
    f0 = float(r_sparse.frequencies_hz[0])
    assert np.allclose(r_sparse.frequencies_hz, f0, rtol=1e-9)
    assert r_sparse.max_m_ortho_err < 1e-11


@pytest.mark.rust_only
def test_p2_bdf_parser_multi_subcase_include_and_psi_grdpnt(tmp_path: Path) -> None:
    """Verify full `nastran-bdf` ingestion (small/large/free-field, implicit exponents,
    continuations, INCLUDE + cycle detection, SPCADD/MPCADD, PARAM precedence),
    multi-SUBCASE EMA reuse, and exact Psi-transformed GRDPNT vs Python oracle!
    """
    _nastran_rs = pytest.importorskip("_nastran_rs")

    mesh_inc = tmp_path / "beam_mesh.bdf"
    mesh_inc.write_text(
        """$ Included mesh file mixing large-field, small-field, free-field & implicit exponents
GRID*   1               0               0.0             0.0             *G1
*G1     0.0             0
GRID    2       0       5.0-1   0.0     0.0
GRID,3,0,1.0+0,0.0,0.0
GRID    4       0       1.5D+0  0.0     0.0
GRID    5       0       2.0     0.0     0.0
MAT1    1       2.1+11          0.3     7.85+3
PBAR    1       1       8.0-4   1.0667-72.6667-88.366-8 0.0
CBAR    1       1       1       2       0.0     1.0     0.0
CBAR    2       1       2       3       0.0     1.0     0.0
CBAR,3,1,3,4,0.,1.,0.
CBAR    4       1       4       5       0.0     1.0     0.0
CONM2   101     5       0       3.0     0.1     0.05    0.0             +CM1
+CM1    0.02    0.0     0.03    0.0     0.0     0.04
"""
    )

    main_bdf = tmp_path / "multi_subcase.bdf"
    main_bdf.write_text(
        """SOL 103
CEND
TITLE = Phase 2 Multi-Subcase BDF Verification
PARAM, AUTOSPC, YES
PARAM, GRDPNT, 0
DISP = ALL
MEFFMASS = ALL
SUBCASE 1
  LABEL = Cantilever GRDPNT=0
  METHOD = 10
  SPC = 100
SUBCASE 2
  LABEL = Cantilever GRDPNT=5 (Psi-transformed)
  METHOD = 10
  SPC = 100
  PARAM, GRDPNT, 5
SUBCASE 3
  LABEL = Free-Free with MPC
  METHOD = 20
  MPC = 200
  PARAM, GRDPNT, 3
BEGIN BULK
PARAM   COUPMASS 1
PARAM   WTMASS  1.0
PARAM   GRDPNT  -1
INCLUDE 'beam_mesh.bdf'
SPC1    11      123     1
SPC     12      1       456     0.0
SPCADD  100     11      12
MPC     21      5       2       1.0     4       2       -1.0
MPCADD  200     21
EIGRL   10                      6               7               MASS
EIGRL   20                      10              7               MASS
ENDDATA
"""
    )

    subcases = _nastran_rs.run_bdf_file(str(main_bdf), dense_threshold=0)
    assert len(subcases) == 3

    sc1, sc2, sc3 = subcases
    assert sc1.subcase_id == 1 and not sc1.ema_reused and not sc1.psi_transformed_grdpnt
    # Subcase 2 shares MPC group (None) with Subcase 1 -> EMA reused & GRDPNT shifted via Psi!
    assert sc2.subcase_id == 2 and sc2.ema_reused and sc2.psi_transformed_grdpnt
    # Subcase 3 has distinct MPC=200 -> fresh EMA run!
    assert sc3.subcase_id == 3 and not sc3.ema_reused

    r1, r2, r3 = sc1.result, sc2.result, sc3.result
    assert r1.sturm_status == "VERIFIED"
    assert r2.sturm_status == "VERIFIED"
    assert r3.sturm_status == "VERIFIED"

    # Build the exact same cantilever model in Python at GRDPNT=5 (independent M_gg scratch GPWG)
    mat = s.Mat1(1, 2.1e11, 0.3, 7850.0)
    pbar = s.PBar(1, 1, 8.0e-4, 1.0667e-7, 2.6667e-8, 8.366e-8)
    py_model_gp5 = s.NastranModel(
        title="Oracle GRDPNT=5",
        grids=[s.Grid(i + 1, (0.5 * i, 0.0, 0.0)) for i in range(5)],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[s.CBar(i + 1, 1, i + 1, i + 2, (0.0, 1.0, 0.0)) for i in range(4)],
        conm2s=[s.Conm2(101, 5, 3.0, offset=(0.1, 0.05, 0.0), Ixx=0.02, Iyy=0.03, Izz=0.04)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=6, norm="MASS"),
        coupmass=1,
        grdpnt=5,
    )
    r_py_gp5 = s.run_sol103(py_model_gp5)

    # Psi-transformed Subcase 2 MUST match independent Python GRDPNT=5 solve to machine precision!
    np.testing.assert_allclose(r2.frequencies_hz, r_py_gp5.modal.cycles_hz, rtol=1e-9)
    assert not np.allclose(r2.gpwg_m0, r1.gpwg_m0)
    np.testing.assert_allclose(r2.gpwg_cg, r_py_gp5.gpwg.cg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r2.gpwg_m0, r_py_gp5.gpwg.M0, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        r2.gpwg_principal_inertias, r_py_gp5.gpwg.principal_inertias, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        r2.effective_mass, r_py_gp5.sdr2.effective_mass, rtol=1e-8, atol=1e-10
    )
    # Total mass & CG are invariant across GRDPNT=0 and GRDPNT=5
    assert r2.total_mass_input_units == pytest.approx(r1.total_mass_input_units, rel=1e-13)
    np.testing.assert_allclose(r2.gpwg_cg, r1.gpwg_cg, rtol=1e-12, atol=1e-12)

    # Cyclic INCLUDE must be rejected cleanly
    cyc_a = tmp_path / "cyc_a.bdf"
    cyc_b = tmp_path / "cyc_b.bdf"
    cyc_a.write_text("INCLUDE 'cyc_b.bdf'\n")
    cyc_b.write_text("INCLUDE 'cyc_a.bdf'\n")
    with pytest.raises(ValueError, match=r"Cyclic INCLUDE"):
        _nastran_rs.run_bdf_file(str(cyc_a))


@pytest.mark.rust_only
def test_p2_dynamic_c_abi_indefinite_plugin_via_libloading() -> None:
    """If the optional `nastran-rs-mumps` dynamic library is built locally, load it via
    `indefinite_plugin_path` (`libloading` C-ABI v1) and verify certified `VERIFIED` Sturm!
    """
    _nastran_rs = pytest.importorskip("_nastran_rs")
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "rust/plugins/nastran-rs-mumps/target/release/libnastran_rs_mumps.dylib",
        repo_root / "rust/plugins/nastran-rs-mumps/target/debug/libnastran_rs_mumps.dylib",
        repo_root / "rust/plugins/nastran-rs-mumps/target/release/libnastran_rs_mumps.so",
        repo_root / "rust/plugins/nastran-rs-mumps/target/debug/libnastran_rs_mumps.so",
        repo_root / "rust/plugins/nastran-rs-mumps/target/release/nastran_rs_mumps.dll",
        repo_root / "rust/plugins/nastran-rs-mumps/target/debug/nastran_rs_mumps.dll",
    ]
    plugin_path = next((p for p in candidates if p.exists()), None)
    if plugin_path is None:
        pytest.skip("Optional nastran-rs-mumps plugin shared library not built locally")

    m = make_beam(
        n_elem=10,
        L=2.0,
        b=0.04,
        h=0.02,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=8),
    )
    r_builtin = _nastran_rs.run_sol103(m, dense_threshold=0)
    r_plugin = _nastran_rs.run_sol103(
        m, dense_threshold=0, indefinite_plugin_path=str(plugin_path)
    )
    assert r_plugin.sturm_status == "VERIFIED", r_plugin.sturm_detail
    assert "Plugin(" in r_plugin.solver_used
    np.testing.assert_allclose(r_plugin.frequencies_hz, r_builtin.frequencies_hz, rtol=1e-10)
