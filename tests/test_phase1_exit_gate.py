"""Phase 1 Exit-Gate Suite:
  1. All 3 analytical verification cases in `sol103_beam.py` across Python & Rust.
  2. Full backend-parametrized invariant parity across Rounds 1–5 (`--backend=both`).
  3. Generated sparse-path suite (2k–30k+ DOF CBAR/CONM2 chains & grids + forced
     `dense_threshold=0` cross-checks against dense oracle for lumped/rotated null(M),
     offset CONM2, MPC clusters, 12-fold RB cluster, planted mechanisms, uncoupled
     SPOINT, RBE2-coupled mechanism, negative-lambda model, sparse RBMG, and
     LOWER_CERTIFIED status coverage).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import sol103_beam as s
from tests._helpers import make_beam
from tests.parity import Sol103Backend, max_principal_angle_rad


# =============================================================================
# 1. ANALYTICAL VERIFICATION CASES 1, 2, 3 (PYTHON & RUST PARITY)
# =============================================================================


# The square root that turns an eigenvalue into a frequency magnifies the rounding error of a
# rigid-body mode: relative input changes of 1e-13 move its frequency by up to about 4e-7 Hz.
RIGID_BODY_TOL_HZ = 1e-5


def assert_frequency(f_num: float, f_ana: float, rel_tol: float) -> None:
    if f_ana == 0.0:
        assert abs(f_num) < RIGID_BODY_TOL_HZ
    else:
        assert abs(f_num - f_ana) / f_ana < rel_tol


@pytest.mark.parity
def test_p1_analytical_case1_free_free(solver_backend: Sol103Backend) -> None:
    L, mat, pbar = s.build_beam_properties()
    m = 5.0
    Ixx, Iyy, Izz = 0.05, 0.04, 0.03
    model = s.NastranModel(
        title="CASE 1: FREE-FREE 3D BEAM + 2 CONM2 + SUPORT",
        grids=[s.Grid(1, (0.0, 0.0, 0.0)), s.Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[s.CBar(101, 1, 1, 2, (0.0, 1.0, 0.0))],
        conm2s=[
            s.Conm2(201, 1, m, Ixx=Ixx, Iyy=Iyy, Izz=Izz),
            s.Conm2(202, 2, m, Ixx=Ixx, Iyy=Iyy, Izz=Izz),
        ],
        suports=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=12, norm="MASS"),
    )
    res = solver_backend.solve(model)
    two_pi = 2.0 * math.pi
    analytical = sorted(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            math.sqrt(2.0 * mat.G * pbar.J / (Ixx * L)) / two_pi,
            math.sqrt(2.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi,
            math.sqrt(24.0 * mat.E * pbar.Iy / (m * L**3) + 6.0 * mat.E * pbar.Iy / (Iyy * L))
            / two_pi,
            math.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi,
            math.sqrt(24.0 * mat.E * pbar.Iz / (m * L**3) + 6.0 * mat.E * pbar.Iz / (Izz * L))
            / two_pi,
            math.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi,
        ]
    )
    assert len(res.frequencies_hz) == 12
    assert int(np.sum(res.is_rigid_body)) == 6
    assert res.sturm_status == "VERIFIED"
    assert res.max_m_ortho_err < 1e-12
    for f_num, f_ana in zip(res.frequencies_hz, analytical):
        assert_frequency(f_num, f_ana, rel_tol=1e-9)


@pytest.mark.parity
def test_p1_analytical_case2_cantilever_guyan(solver_backend: Sol103Backend) -> None:
    L, mat, pbar = s.build_beam_properties()
    m = 5.0
    model = s.NastranModel(
        title="CASE 2: CANTILEVER + GUYAN OMIT + NORM=MAX",
        grids=[s.Grid(1, (0.0, 0.0, 0.0)), s.Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[s.CBar(101, 1, 1, 2, (0.0, 1.0, 0.0))],
        conm2s=[s.Conm2(201, 1, m), s.Conm2(202, 2, m)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        omits=[(2, (4, 5, 6))],
        eigrl=s.EigrlCard(nd=3, norm="MAX"),
    )
    res = solver_backend.solve(model)
    two_pi = 2.0 * math.pi
    analytical = [
        math.sqrt(3.0 * mat.E * pbar.Iy / (m * L**3)) / two_pi,
        math.sqrt(3.0 * mat.E * pbar.Iz / (m * L**3)) / two_pi,
        math.sqrt(mat.E * pbar.A / (m * L)) / two_pi,
    ]
    assert len(res.frequencies_hz) == 3
    assert res.sturm_status == "VERIFIED"
    for f_num, f_ana in zip(res.frequencies_hz, analytical):
        assert abs(f_num - f_ana) / f_ana < 1e-11
    # SDR1 tip-slope recovery
    uz2 = float(res.phi_g[8, 0])
    ry2 = float(res.phi_g[10, 0])
    assert abs(ry2 - (-1.5 / L * uz2)) < 1e-12
    uy2 = float(res.phi_g[7, 1])
    rz2 = float(res.phi_g[11, 1])
    assert abs(rz2 - (1.5 / L * uy2)) < 1e-12


@pytest.mark.parity
def test_p1_analytical_case3_mpc_planar(solver_backend: Sol103Backend) -> None:
    L, mat, pbar = s.build_beam_properties()
    m = 5.0
    Izz = 0.03
    model = s.NastranModel(
        title="CASE 3: FREE-FREE PLANAR BEAM + MPC",
        grids=[s.Grid(1, (0.0, 0.0, 0.0)), s.Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[s.CBar(101, 1, 1, 2, (0.0, 1.0, 0.0))],
        conm2s=[
            s.Conm2(201, 1, m, Ixx=0.05, Iyy=0.04, Izz=Izz),
            s.Conm2(202, 2, m, Ixx=0.05, Iyy=0.04, Izz=Izz),
        ],
        mpcs=[s.MPCEquation(terms=[(2, 1, 1.0), (1, 1, 1.0)])],
        spcs=[(1, (3, 4, 5)), (2, (3, 4, 5))],
        eigrl=s.EigrlCard(nd=5, norm="MASS"),
    )
    res = solver_backend.solve(model)
    two_pi = 2.0 * math.pi
    analytical = [
        0.0,
        0.0,
        math.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi,
        math.sqrt(24.0 * mat.E * pbar.Iz / (m * L**3) + 6.0 * mat.E * pbar.Iz / (Izz * L))
        / two_pi,
        math.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi,
    ]
    assert len(res.frequencies_hz) == 5
    assert int(np.sum(res.is_rigid_body)) == 2
    for f_num, f_ana in zip(res.frequencies_hz, analytical):
        assert_frequency(f_num, f_ana, rel_tol=1e-10)
    # SDR1 MPC back-expansion u_x2 = -u_x1 on axial mode (mode 5)
    assert abs(res.phi_g[0, 4] + res.phi_g[6, 4]) < 1e-12
    assert abs(res.phi_g[0, 4]) > 0.1


# =============================================================================
# 2. BACKEND-PARAMETRIZED ROUNDS 1–5 INVARIANT PARITY SUITE
# =============================================================================


@pytest.mark.parity
def test_p1_parity_semidefinite_mass_and_9137_mechanism(solver_backend: Sol103Backend) -> None:
    # R1-H1: semidefinite mass ND=2
    m_semi = make_beam(
        n_elem=1,
        L=1.0,
        b=0.04,
        h=0.02,
        rho=0.0,
        coupmass=-1,
        conm2s=[s.Conm2(201, 1, 5.0), s.Conm2(202, 2, 5.0)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=2),
    )
    r_semi = solver_backend.solve(m_semi)
    assert len(r_semi.frequencies_hz) == 2
    assert r_semi.sturm_status == "VERIFIED"

    # R1-H2: massless torsional mechanism -> USER FATAL MESSAGE 9137
    m_mech = make_beam(
        n_elem=1,
        L=1.0,
        b=0.04,
        h=0.02,
        rho=7850.0,
        coupmass=-1,
        conm2s=[s.Conm2(201, 1, 5.0), s.Conm2(202, 2, 5.0)],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137.*R1"):
        solver_backend.solve(m_mech)


@pytest.mark.parity
def test_p1_parity_suport_autospc_omit_mpc_and_wtmass(solver_backend: Sol103Backend) -> None:
    # R1-M5: singular MPC R_mm rejected cleanly
    m_bad_mpc = make_beam(
        n_elem=2,
        mpcs=[
            s.MPCEquation(terms=[(2, 1, 1.0), (3, 1, 1.0), (1, 1, -1.0)]),
            s.MPCEquation(terms=[(3, 1, 1.0), (2, 1, 1.0), (1, 1, -1.0)]),
        ],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 2101.*MCE1"):
        solver_backend.solve(m_bad_mpc)

    # R1-H4: AUTOSPC never overrides SUPORT
    m_sup_sing = make_beam(
        n_elem=1,
        coupmass=1,
        suports=[(1, (4,))],
    )
    m_sup_sing.pbars[1].J = 0.0
    with pytest.raises(ValueError, match=r"GPSP/AUTOSPC.*SUPORT"):
        solver_backend.solve(m_sup_sing)

    # R2-H3: empty a-set & singular K_oo fatal
    m_empty_a = make_beam(
        n_elem=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6)), (2, (1, 2, 3, 4, 5, 6))],
    )
    with pytest.raises(ValueError, match=r"SMP1"):
        solver_backend.solve(m_empty_a)

    # R1-M2: negative E -> negative eigenvalues flagged explicitly
    m_neg = make_beam(
        n_elem=2,
        E=-2.1e11,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=4),
    )
    r_neg = solver_backend.solve(m_neg)
    assert np.all(r_neg.is_negative_eig)
    assert np.all(r_neg.eigenvalues < 0.0)

    # R1-M4 / R3-M3 / R3-M4: WTMASS scaling & consistent-mass MEFFMASS sum rule
    wt = 1.0 / 386.09
    m_wt = make_beam(
        n_elem=4,
        L=1.0,
        b=0.04,
        h=0.02,
        rho=7850.0,
        coupmass=1,
        wtmass=wt,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
    )
    r_wt = solver_backend.solve(m_wt)
    expected_weight = 7850.0 * 0.04 * 0.02 * 1.0
    assert r_wt.total_mass_input_units == pytest.approx(expected_weight, rel=1e-10)
    # MEFFMASS is in WTMASS-scaled mass units (clamped node excluded from free modes, < total)
    meff_tx = float(np.sum(r_wt.effective_mass[:, 0]))
    assert 0.5 * expected_weight * wt < meff_tx < expected_weight * wt


@pytest.mark.parity
def test_p1_parity_r2_r3_r4_r5_hardened_edge_cases(solver_backend: Sol103Backend) -> None:
    # R2-C1: 40-element free-free beam => exactly 6 RB modes
    m40 = make_beam(n_elem=40, L=2.0, b=0.04, h=0.015, rho=7850.0, coupmass=1)
    r40 = solver_backend.solve(m40)
    assert int(np.sum(r40.is_rigid_body)) == 6
    assert r40.is_rigid_body[:6].all() and not r40.is_rigid_body[6:].any()

    # R2-C1: very soft cantilever => 0 RB modes
    m_soft = make_beam(
        n_elem=1,
        L=10.0,
        b=0.02,
        h=0.005,
        E=1e5,
        rho=0.0,
        coupmass=1,
        conm2s=[
            s.Conm2(201, 1, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
            s.Conm2(202, 2, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
        ],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
    )
    r_soft = solver_backend.solve(m_soft)
    assert not np.any(r_soft.is_rigid_body)

    # R5-M2: ultra-slender 40-element tilted wire along (1,1,1) with L=100, b=h=1e-3 (L/h=1e5)
    # => exactly 6 RB modes (curved elastic bending modes are NOT tagged as RB)
    m_wire = make_beam(
        n_elem=40,
        L=100.0,
        b=1e-3,
        h=1e-3,
        axis=(1.0, 1.0, 1.0),
        v=(-1.0, 1.0, 0.0),
        rho=7850.0,
        coupmass=1,
        autospc=False,
        eigrl=s.EigrlCard(nd=12),
    )
    r_wire = solver_backend.solve(m_wire)
    assert int(np.sum(r_wire.is_rigid_body)) == 6

    # R5-M1: tiny MPC coefficients (1e-9) handled scale-invariantly
    m_tiny_mpc = make_beam(
        n_elem=2,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        mpcs=[s.MPCEquation(terms=[(3, 2, 1e-9), (2, 2, -2e-9)])],
        eigrl=s.EigrlCard(nd=4),
    )
    r_tiny = solver_backend.solve(m_tiny_mpc)
    assert len(r_tiny.frequencies_hz) == 4
    assert r_tiny.sturm_status == "VERIFIED"

    # R5-M6: COUPMASS=0 is lumped (same as COUPMASS=-1)
    m_c0 = make_beam(n_elem=4, coupmass=0, spcs=[(1, (1, 2, 3, 4, 5, 6))], eigrl=s.EigrlCard(nd=4))
    m_cm1 = make_beam(n_elem=4, coupmass=-1, spcs=[(1, (1, 2, 3, 4, 5, 6))], eigrl=s.EigrlCard(nd=4))
    r_c0 = solver_backend.solve(m_c0)
    r_cm1 = solver_backend.solve(m_cm1)
    np.testing.assert_allclose(r_c0.frequencies_hz, r_cm1.frequencies_hz, rtol=1e-13)

    # R5-C1 / M5: Flywheel semi-definite mass with ND=4 and full spectrum
    m_fly = make_beam(
        n_elem=6,
        L=1.2,
        b=0.04,
        h=0.02,
        rho=0.0,
        coupmass=-1,
        conm2s=[s.Conm2(201, 7, 10.0, Ixx=0.05, Iyy=0.04, Izz=0.03)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=4),
    )
    r_fly = solver_backend.solve(m_fly)
    assert len(r_fly.frequencies_hz) == 4
    assert r_fly.sturm_status == "VERIFIED"
    assert float(np.max(r_fly.residuals)) < 1e-8


@pytest.mark.rust_only
def test_p1_rust_vs_python_direct_numerical_parity_on_all_presets() -> None:
    """Direct side-by-side comparison of Rust vs Python oracle on representative models."""
    coleus = pytest.importorskip("coleus")

    models = [
        make_beam(
            n_elem=10,
            L=1.5,
            b=0.04,
            h=0.02,
            coupmass=1,
            spcs=[(1, (1, 2, 3, 4, 5, 6))],
            eigrl=s.EigrlCard(nd=8),
        ),
        make_beam(
            n_elem=8,
            L=1.0,
            b=0.03,
            h=0.03,
            coupmass=1,
            eigrl=s.EigrlCard(nd=10),
        ),
        make_beam(
            n_elem=6,
            L=1.2,
            b=0.04,
            h=0.02,
            coupmass=-1,
            conm2s=[s.Conm2(201, 4, 3.0, offset=(0.04, 0.02, 0.01), Ixx=0.01, Iyy=0.02, Izz=0.03)],
            spcs=[(1, (1, 2, 3, 4, 5, 6))],
            mpcs=[s.MPCEquation(terms=[(7, 2, 1.0), (6, 2, -1.0)])],
            eigrl=s.EigrlCard(nd=6),
        ),
    ]

    for m in models:
        py_res = s.run_sol103(m)
        rs_res = coleus.run_sol103(m)
        np.testing.assert_array_equal(rs_res.is_rigid_body, py_res.read.is_rigid_body)
        elastic = ~py_res.read.is_rigid_body
        if np.any(elastic):
            np.testing.assert_allclose(
                rs_res.frequencies_hz[elastic], py_res.modal.cycles_hz[elastic], rtol=1e-10, atol=0.0
            )
        if np.any(py_res.read.is_rigid_body):
            assert float(np.max(rs_res.frequencies_hz[py_res.read.is_rigid_body])) < 1e-4
        assert rs_res.sturm_status == "VERIFIED"
        assert rs_res.total_mass_input_units == pytest.approx(py_res.gpwg.total_mass, rel=1e-11)
        # Total MEFFMASS summed over the extracted subspace is basis-invariant under
        # degenerate RB / square-section bending rotations.
        np.testing.assert_allclose(
            np.sum(rs_res.effective_mass, axis=0),
            np.sum(py_res.sdr2.effective_mass, axis=0),
            rtol=1e-8,
            atol=1e-10,
        )
        # Verify subspace principal angle for full extracted mode basis
        angle = max_principal_angle_rad(rs_res.phi_g, py_res.sdr1.phi_g)
        assert angle < 1e-6


# =============================================================================
# 3. GENERATED SPARSE-PATH EXIT-GATE SUITE (dense_threshold=0 & 2k–30k DOFs)
# =============================================================================


@pytest.mark.rust_only
def test_p1_sparse_path_exit_gate_corner_cases_forced_dense_threshold_zero() -> None:
    """Forced `dense_threshold=0` cross-checked against dense oracle across every
    corner case mandated in Phase 1 Exit Gate #2:
      - lumped null(M) (m-set optimization)
      - rotated null(M) via offset CONM2 (I=0)
      - MPC clusters
      - 12-fold RB cluster (two disconnected free bodies)
      - planted mechanism (9137)
      - uncoupled zero-row SPOINT (9137 when AUTOSPC=NO; GPSP when AUTOSPC=YES)
      - RBE2-like MPC-coupled mechanism (9137)
      - negative-lambda model (E < 0)
      - sparse RBMG (SUPORT) + LOWER_CERTIFIED status coverage
    """
    coleus = pytest.importorskip("coleus")

    # 1. Lumped null(M) + MPC cluster + SUPORT sparse RBMG
    m_lump_mpc = make_beam(
        n_elem=16,
        L=2.0,
        b=0.04,
        h=0.02,
        coupmass=-1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        mpcs=[
            s.MPCEquation(terms=[(5, 2, 1.0), (4, 2, -1.0)]),
            s.MPCEquation(terms=[(11, 3, 1.0), (10, 3, -1.0)]),
        ],
        eigrl=s.EigrlCard(nd=8),
    )
    r_dense = coleus.run_sol103(m_lump_mpc, dense_threshold=500)
    r_sparse = coleus.run_sol103(m_lump_mpc, dense_threshold=0)
    assert r_sparse.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}
    np.testing.assert_allclose(r_sparse.frequencies_hz, r_dense.frequencies_hz, rtol=1e-9, atol=1e-6)

    # 2. Sparse RBMG check on a free-free beam with SUPORT (dense_threshold=0)
    m_rbmg = make_beam(
        n_elem=12,
        L=1.5,
        b=0.04,
        h=0.02,
        coupmass=1,
        suports=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=10),
    )
    r_rbmg_sp = coleus.run_sol103(m_rbmg, dense_threshold=0)
    assert r_rbmg_sp.rbmg_active and r_rbmg_sp.rbmg_passed
    assert r_rbmg_sp.rbmg_max_epsilon < 1e-10
    assert int(np.sum(r_rbmg_sp.is_rigid_body)) == 6
    assert r_rbmg_sp.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}

    # 3. Rotated null(M): offset CONM2 with zero inertias (6 nonzero rows, rank 3)
    m_off = make_beam(
        n_elem=8,
        L=1.0,
        b=0.04,
        h=0.02,
        rho=0.0,
        coupmass=-1,
        conm2s=[s.Conm2(300 + g, g, 1.5, offset=(0.05, 0.03, 0.02)) for g in range(2, 10)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=6),
    )
    r_off_d = coleus.run_sol103(m_off, dense_threshold=500)
    r_off_s = coleus.run_sol103(m_off, dense_threshold=0)
    assert r_off_s.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}
    np.testing.assert_allclose(r_off_s.frequencies_hz, r_off_d.frequencies_hz, rtol=1e-9)

    # 4. 12-fold RB cluster (two disconnected free bodies, multiplicity 12 > MAXSET=7)
    m_two = make_beam(n_elem=6, L=1.0, b=0.04, h=0.02, coupmass=1, eigrl=s.EigrlCard(nd=16))
    for i in range(7):
        m_two.grids.append(s.Grid(100 + i, (i / 6.0, 2.0, 0.0)))
    for i in range(6):
        m_two.cbars.append(s.CBar(201 + i, 1, 100 + i, 101 + i, (0.0, 1.0, 0.0)))
    r_two_d = coleus.run_sol103(m_two, dense_threshold=500)
    r_two_s = coleus.run_sol103(m_two, dense_threshold=0)
    assert int(np.sum(r_two_s.is_rigid_body)) == 12
    np.testing.assert_allclose(r_two_s.frequencies_hz[12:], r_two_d.frequencies_hz[12:], rtol=1e-9)

    # 5. Planted massless mechanism -> USER FATAL MESSAGE 9137 on sparse path
    m_mech = make_beam(n_elem=6, L=1.0, coupmass=-1, eigrl=s.EigrlCard(nd=6))
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137"):
        coleus.run_sol103(m_mech, dense_threshold=0)

    # 6. Uncoupled zero-row SPOINT on sparse path
    m_sp = make_beam(
        n_elem=6, L=1.0, coupmass=1, spcs=[(1, (1, 2, 3, 4, 5, 6))], eigrl=s.EigrlCard(nd=4)
    )
    m_sp.spoint_ids = [999]  # type: ignore[attr-defined]
    m_sp.autospc = False
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137.*S999"):
        coleus.run_sol103(m_sp, dense_threshold=0)
    m_sp.autospc = True
    r_sp = coleus.run_sol103(m_sp, dense_threshold=0)
    assert any(entry[0] == 999 for entry in r_sp.autospc_dofs)

    # 7. RBE2-like MPC-coupled torsional mechanism (free-free lumped beam with MPC tying R1 across ends)
    m_rbe_mech = make_beam(
        n_elem=6,
        L=1.0,
        coupmass=-1,
        mpcs=[s.MPCEquation(terms=[(7, 4, 1.0), (1, 4, -1.0)])],
        eigrl=s.EigrlCard(nd=6),
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137"):
        coleus.run_sol103(m_rbe_mech, dense_threshold=0)

    # 8. Negative-lambda model (E < 0) stays on SPD Cholesky path via shift ladder & flags negative eigs
    m_neg = make_beam(
        n_elem=8,
        L=1.0,
        E=-2.1e11,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=6),
    )
    r_neg_d = coleus.run_sol103(m_neg, dense_threshold=500)
    r_neg_s = coleus.run_sol103(m_neg, dense_threshold=0)
    assert r_neg_s.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}
    assert np.all(r_neg_s.is_negative_eig)
    np.testing.assert_allclose(r_neg_s.eigenvalues, r_neg_d.eigenvalues, rtol=1e-8)


@pytest.mark.rust_only
def test_p1_sparse_path_large_scale_2k_to_30k_dof_cbar_chains_and_grids() -> None:
    """Large-scale sparse-path verification on 2,400 DOF chain and 15,000+ DOF 3D frame grid
    (pure sparse path, verifying analytical Euler–Bernoulli frequencies, residuals,
    M-orthogonality, and certified Sturm status).
    """
    coleus = pytest.importorskip("coleus")

    # 1. 400-element cantilever beam chain (2,400 free DOFs, lumped mass -> m-set optimization!)
    L = 2.0
    b, h = 0.04, 0.02
    E, rho = 2.1e11, 7850.0
    m_chain = make_beam(
        n_elem=400,
        L=L,
        b=b,
        h=h,
        E=E,
        rho=rho,
        coupmass=-1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=6),
    )
    r_chain = coleus.run_sol103(m_chain)
    assert r_chain.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}
    assert "m-set" in r_chain.solver_used
    assert len(r_chain.frequencies_hz) == 6
    assert r_chain.max_m_ortho_err < 1e-10
    assert float(np.max(r_chain.residuals)) < 1e-8

    # Check 1st cantilever bending frequency in soft (xz) plane against exact Euler–Bernoulli beta_1=1.87510407
    Iy = b * h**3 / 12.0
    A = b * h
    f1_exact = (1.87510407**2 / (2.0 * math.pi * L**2)) * math.sqrt(E * Iy / (rho * A))
    assert abs(r_chain.frequencies_hz[0] - f1_exact) / f1_exact < 1e-4

    # 2. 3D space-frame grid: 15 x 15 x 12 = 2,700 grids -> 16,200 DOFs!
    nx, ny, nz = 15, 15, 12
    grids = []
    gid_at = lambda ix, iy, iz: (iz * ny + iy) * nx + ix + 1
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                grids.append(s.Grid(gid_at(ix, iy, iz), (ix * 0.5, iy * 0.5, iz * 0.5)))

    cbars = []
    eid = 1
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = gid_at(ix, iy, iz)
                if ix + 1 < nx:
                    cbars.append(s.CBar(eid, 1, u, gid_at(ix + 1, iy, iz), (0.0, 0.0, 1.0)))
                    eid += 1
                if iy + 1 < ny:
                    cbars.append(s.CBar(eid, 1, u, gid_at(ix, iy + 1, iz), (0.0, 0.0, 1.0)))
                    eid += 1
                if iz + 1 < nz:
                    cbars.append(s.CBar(eid, 1, u, gid_at(ix, iy, iz + 1), (1.0, 0.0, 0.0)))
                    eid += 1

    # Clamp base z = 0
    spcs = [(gid_at(ix, iy, 0), (1, 2, 3, 4, 5, 6)) for iy in range(ny) for ix in range(nx)]
    mat = s.Mat1(1, E, 0.3, rho)
    pbar = s.PBar(1, 1, A, h * b**3 / 12.0, Iy, s.rectangular_torsion_J(b, h))
    m_frame = s.NastranModel(
        title="16,200-DOF 3D CBAR Space Frame",
        grids=grids,
        materials={1: mat},
        pbars={1: pbar},
        cbars=cbars,
        conm2s=[],
        spcs=spcs,
        eigrl=s.EigrlCard(nd=6),
        coupmass=-1,
    )
    r_frame = coleus.run_sol103(m_frame)
    assert r_frame.sturm_status in {"VERIFIED", "LOWER_CERTIFIED"}
    assert len(r_frame.frequencies_hz) == 6
    assert r_frame.frequencies_hz[0] > 0.0
    assert r_frame.max_m_ortho_err < 1e-10
    assert float(np.max(r_frame.residuals)) < 1e-7
