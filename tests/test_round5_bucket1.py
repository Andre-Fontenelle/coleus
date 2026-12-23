"""
Pytest regression suite for Adversarial Audit Round 5 — Bucket 1 (True Bugs / Math Errors).

Every test documents the exact finding ID, severity, code location, reported reproducer,
and mathematical root cause from the Round 5 adversarial audit (commit 61fa9cb).
Written test-first (TDD): all tests fail prior to applying the Round 5 Bucket 1 fixes.
"""
from pathlib import Path
import numpy as np
import pytest

import sol103_beam as s
import server as srv


def _make_beam(
    n_elem: int = 1,
    L: float = 1.0,
    b: float = 0.04,
    h: float = 0.02,
    E: float = 2.1e11,
    nu: float = 0.3,
    rho: float = 7850.0,
    axis=(1.0, 0.0, 0.0),
    v=(0.0, 1.0, 0.0),
    spcs=None,
    mpcs=None,
    omits=None,
    suports=None,
    conm2s=None,
    eigrl=None,
    coupmass: int = 1,
    autospc: bool = True,
) -> s.NastranModel:
    ax = np.asarray(axis, dtype=float)
    ax = ax / np.linalg.norm(ax)
    grids = [s.Grid(i + 1, tuple((ax * (L * i / n_elem)).tolist())) for i in range(n_elem + 1)]
    mat = s.Mat1(1, E, nu, rho)
    A = b * h
    Iy = b * h**3 / 12.0
    Iz = h * b**3 / 12.0
    J = s.rectangular_torsion_J(b, h)
    pbar = s.PBar(1, 1, A, Iz, Iy, J)
    cbars = [s.CBar(101 + i, 1, i + 1, i + 2, v) for i in range(n_elem)]
    return s.NastranModel(
        title="Round 5 Audit Test",
        grids=grids,
        materials={1: mat},
        pbars={1: pbar},
        cbars=cbars,
        conm2s=conm2s or [],
        spcs=spcs or [],
        mpcs=mpcs or [],
        omits=omits or [],
        suports=suports or [],
        eigrl=eigrl or s.EigrlCard(),
        coupmass=coupmass,
        autospc=autospc,
    )


def test_c1_lanczos_flywheel_unconverged_certified_as_verified():
    """
    Audit Review: Round 5 — C1 (CRITICAL)
    Location: sol103_beam.py `step8_read_eigensolver` (L1293-1297, L1349)
    Reproducer (e22.py): 40-element lumped-mass free-free flywheel (`Ixx=30.0`, `nd=20`).
    Bug: ARPACK returns unconverged Ritz vectors contaminated by null(M) rotational components,
         inflating the fundamental elastic frequency to 51.42 Hz (+7% above the exact 48.042 Hz).
         Because the Frobenius denominator `(||K||_F + |lam|||M||_F)||phi||` is dwarfed by huge
         axial stiffness terms, a 30% mode-relative residual shrinks to 2.8e-7 <= 1e-6 and gets
         published as VERIFIED.
    Expected: First 4 elastic frequencies match the exact spectrum [48.042, 54.790, 99.762, 121.702] Hz
              to < 1e-4 relative error, with small mode-relative residual and Sturm VERIFIED.
    """
    req = srv.SolveRequest(
        title="flywheel",
        num_elements=40,
        material=srv.MaterialConfig(E=2.1e11, nu=0.3, rho=7850.0),
        mass_start=srv.MassConfig(m=5.0, Ixx=30.0, Iyy=0.04, Izz=0.03),
        eigrl=srv.EigrlConfig(nd=20),
    )
    model = srv.build_nastran_model(req)[0]
    res = s.run_sol103(model)

    elastic_hz = res.modal.cycles_hz[~res.read.is_rigid_body]
    expected_first4 = np.array([48.042, 54.790, 99.762, 121.702])
    rel_err = np.abs(elastic_hz[:4] - expected_first4) / expected_first4

    assert res.read.sturm_verified, f"Expected Sturm VERIFIED, got: {res.read.sturm_status}"
    assert np.max(rel_err) < 1e-3, (
        f"Flywheel first 4 elastic modes wrong: got {np.round(elastic_hz[:4], 3).tolist()} Hz "
        f"vs exact {expected_first4.tolist()} Hz (max rel err={np.max(rel_err):.3e})"
    )

    # Verify mode-relative residual ||K phi - lam M phi|| / (|lam| ||M phi||) for elastic modes
    K_aa, M_aa = res.smp.K_aa, res.smp.M_aa
    for idx in np.where(~res.read.is_rigid_body)[0][:6]:
        phi = res.read.phi_a[:, idx]
        lam = float(res.read.eigenvalues[idx])
        r_vec = K_aa @ phi - lam * (M_aa @ phi)
        mode_rel_res = float(np.linalg.norm(r_vec) / max(abs(lam) * np.linalg.norm(M_aa @ phi), 1e-300))
        assert mode_rel_res < 1e-6, f"Mode {idx + 1} has unconverged mode-relative residual {mode_rel_res:.3e}"


def test_h1_tiny_end_inertia_shift_in_rb_noise_band():
    """
    Audit Review: Round 5 — H1 (HIGH), Reproducer e25.py
    Location: sol103_beam.py `step8_read_eigensolver` (L1043-1053, L1109)
    Bug: On a 12-element beam with rho=7850 and tiny end CONM2 inertia 1e-12, `sigma` drops
         to -13.06 while rigid-body roundoff noise reaches ~23.2. Consequently `nu(sigma)=1`
         instead of 0, causing a false `MISMATCH (12 extracted vs 11)` on exact eigenvalues.
    Expected: `sturm_low_count == 0` and `sturm_verified is True`.
    """
    req = srv.SolveRequest(
        title="e25_tiny_inertia",
        num_elements=12,
        material=srv.MaterialConfig(E=2.1e11, nu=0.3, rho=7850.0),
        mass_start=srv.MassConfig(m=5.0, Ixx=1e-12, Iyy=1e-12, Izz=1e-12),
        mass_end=srv.MassConfig(m=5.0, Ixx=1e-12, Iyy=1e-12, Izz=1e-12),
        eigrl=srv.EigrlConfig(nd=12),
    )
    model = srv.build_nastran_model(req)[0]
    res = s.run_sol103(model)

    assert res.read.sturm_low_count == 0, (
        f"Shift sigma={res.read.shift_used:.3e} fell inside RB noise band: sturm_low={res.read.sturm_low_count}"
    )
    assert res.read.sturm_verified, f"False Sturm MISMATCH: {res.read.sturm_status}"


def test_h1_large_end_inertia_lumped_no_lapack_crash():
    """
    Audit Review: Round 5 — H1 (HIGH), Reproducer e6.py
    Location: sol103_beam.py `step8_read_eigensolver` (L1043-1053, L1141)
    Bug: On a 40-element lumped-mass beam with `mass_end.Ixx=Iyy=Izz=6000`, `sigma` falls inside
         the rigid-body roundoff noise band so `K_sigma = K - sigma M` is not positive definite,
         crashing `la.eigh(M_aa, K_sigma)` with raw LAPACK error
         `The leading minor of order 242 of B is not positive definite`.
    Expected: Solves cleanly without crashing, with 6 rigid-body modes and Sturm VERIFIED.
    """
    req = srv.SolveRequest(
        title="e6_huge_inertia",
        num_elements=40,
        material=srv.MaterialConfig(E=2.1e11, nu=0.3, rho=7850.0),
        mass_end=srv.MassConfig(m=5.0, Ixx=6000.0, Iyy=6000.0, Izz=6000.0),
        eigrl=srv.EigrlConfig(nd=12),
    )
    model = srv.build_nastran_model(req)[0]
    res = s.run_sol103(model)

    assert len(res.modal.cycles_hz) == 12
    assert int(np.sum(res.read.is_rigid_body)) == 6
    assert res.read.sturm_verified, f"Expected Sturm VERIFIED, got: {res.read.sturm_status}"


def test_h1_narrow_band_v2_near_zero_on_free_free():
    """
    Audit Review: Round 5 — H1 (HIGH), Narrow band `eigrl: {v2: 1e-6}` on Preset 1
    Location: sol103_beam.py `step8_read_eigensolver` (Sturm upper shift at lambda = 3.9e-11)
    Bug: On Preset 1 with `v2 = 1e-6 Hz`, `sigma_v2_high = (2*pi*1e-6)^2 ~ 3.9e-11` sits inside
         the floating-point roundoff band of the 6 zero rigid-body eigenvalues of singular `K`,
         yielding `MISMATCH (6 extracted vs 5 Sturm count in band)`.
    Expected: Clamping/handling Sturm upper shift above the rigid-body noise floor gives
              all 6 rigid-body modes with `sturm_verified is True`.
    """
    cfg = srv.PRESETS["case1_free_free"]["config"]
    req = srv.SolveRequest(**{**cfg, "eigrl": {**cfg["eigrl"], "v2": 1e-6}})
    model = srv.build_nastran_model(req)[0]
    res = s.run_sol103(model)

    assert len(res.modal.cycles_hz) == 6
    assert res.read.sturm_verified, f"Narrow V2=1e-6 band failed Sturm: {res.read.sturm_status}"


def test_m1_mce1_scale_invariant_mpc_coefficients():
    """
    Audit Review: Round 5 — M1 (MEDIUM), Reproducers e10.py & e11.py
    Location: sol103_beam.py `step4_eliminate_mpcs` (L617-623)
    Bug: `R_mm` is LU-factored and checked via `cond(R_mm)` and `max(max(u_diag), 1.0)` without
         row-normalizing each homogeneous MPC equation first. As a result:
         (1) Two independent well-posed MPCs with scales ±1e6 and ±1e-6 trip
             `USER FATAL MESSAGE 2101: R_mm is singular`;
         (2) A single valid MPC with coefficients 1e-13 is falsely rejected due to the `1.0` floor.
    Expected: Both scaled MPC sets solve cleanly with identical physical frequencies to unit-scaled MPCs.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    # 1) Two independent MPCs scaled by 1e6 and 1e-6 vs unit-scaled reference
    mpcs_ref = [
        s.MPCEquation([(2, 1, 1.0), (1, 1, 1.0)]),
        s.MPCEquation([(2, 2, 1.0), (1, 2, -1.0)]),
    ]
    mpcs_scaled = [
        s.MPCEquation([(2, 1, 1e6), (1, 1, 1e6)]),
        s.MPCEquation([(2, 2, 1e-6), (1, 2, -1e-6)]),
    ]
    r_ref = s.run_sol103(_make_beam(n_elem=1, rho=0.0, conm2s=conm2s, mpcs=mpcs_ref))
    r_scaled = s.run_sol103(_make_beam(n_elem=1, rho=0.0, conm2s=conm2s, mpcs=mpcs_scaled))
    assert np.allclose(r_scaled.modal.cycles_hz, r_ref.modal.cycles_hz, rtol=1e-11, atol=1e-9)

    # 2) Single valid MPC with coefficients 1e-13
    mpcs_tiny = [s.MPCEquation([(2, 1, 1e-13), (1, 1, 1e-13)])]
    r_tiny_ref = s.run_sol103(_make_beam(n_elem=1, rho=0.0, conm2s=conm2s, mpcs=[mpcs_ref[0]]))
    r_tiny = s.run_sol103(_make_beam(n_elem=1, rho=0.0, conm2s=conm2s, mpcs=mpcs_tiny))
    assert np.allclose(r_tiny.modal.cycles_hz, r_tiny_ref.modal.cycles_hz, rtol=1e-11, atol=1e-9)


def test_m2_rigid_body_classifier_tilted_slender_wire():
    """
    Audit Review: Round 5 — M2 (MEDIUM), Reproducer e23.py
    Location: sol103_beam.py `step8_read_eigensolver` (L1174-1179)
    Bug: On a 40-element slender wire along (1,1,1) with b=h=1 mm, L/h=1e5 (L=100 m), COUPMASS=+1,
         global translational diagonals contain huge axial EA/L terms that inflate
         `sum_k |K_kk| phi_k^2`, pushing eta below 1e-11 and falsely tagging real elastic
         bending modes (lam ~ 1.116e-5) as `[RB]` rigid-body modes (8 RB modes instead of 6).
    Expected: Exactly 6 rigid-body modes; elastic bending modes 7 and 8 are NOT tagged as RB.
    """
    model = _make_beam(
        n_elem=40,
        L=100.0,
        b=1e-3,
        h=1e-3,
        E=2.1e11,
        nu=0.3,
        rho=7850.0,
        axis=(1.0, 1.0, 1.0),
        v=(-1.0, 1.0, 0.0),
        coupmass=1,
        autospc=False,
        eigrl=s.EigrlCard(nd=12),
    )
    res = s.run_sol103(model)
    n_rb = int(np.sum(res.read.is_rigid_body))
    assert n_rb == 6, (
        f"Expected exactly 6 rigid-body modes on tilted L/h=1e5 wire, got {n_rb} "
        f"(is_rb={res.read.is_rigid_body.tolist()}, lams={res.read.eigenvalues[:10].tolist()})"
    )


def test_m5_full_spectrum_semidefinite_mass_flywheel():
    """
    Audit Review: Round 5 — M5 (MEDIUM)
    Location: sol103_beam.py `step8_read_eigensolver` (L1064-1068, L1139-1149)
    Reproducer: Same 40-element lumped-mass flywheel as C1, with `nd=None` (full spectrum).
    Bug: Because `sigma = -4.7e-4` is 15 orders of magnitude smaller than `lam_max = 4.06e11`,
         solving `la.eigh(M_aa, K_sigma)` squashes the top finite modes into `theta_min/theta_max ~ 1e-15`,
         yielding `M-ortho err = 0.155`, residuals ~ 1.7e-5, and `MISMATCH (129 extracted vs 126 Sturm)`.
    Expected: Exact static condensation of massless DOFs solves all 129 finite modes to machine
              precision (`m_ortho_err < 1e-10`, `max_res < 1e-8`, `sturm_verified is True`).
    """
    req = srv.SolveRequest(
        title="flywheel_full",
        num_elements=40,
        material=srv.MaterialConfig(E=2.1e11, nu=0.3, rho=7850.0),
        mass_start=srv.MassConfig(m=5.0, Ixx=30.0, Iyy=0.04, Izz=0.03),
        eigrl=srv.EigrlConfig(nd=None),
    )
    model = srv.build_nastran_model(req)[0]
    res = s.run_sol103(model)

    n_modes = len(res.read.eigenvalues)
    m_ortho_err = float(np.max(np.abs(res.modal.M_hh - np.eye(n_modes))))
    max_res = float(np.max(res.read.residuals))

    assert n_modes == 129, f"Expected exact rank(M)=129 finite modes, got {n_modes}"
    assert res.read.sturm_verified, f"Full-spectrum flywheel Sturm failed: {res.read.sturm_status}"
    assert m_ortho_err < 1e-10, f"M-orthogonality corrupted: {m_ortho_err:.3e}"
    assert max_res < 1e-8, f"Residual too large on top modes: {max_res:.3e}"


def test_m6_coupmass_zero_is_lumped_per_msc_nastran():
    """
    Audit Review: Round 5 — M6 (MEDIUM, `coupmass=0` rule)
    Location: sol103_beam.py `_cbar_local_mass` (L381)
    Bug: `_cbar_local_mass` checked `if coupmass < 0:`, treating `coupmass=0` as consistent mass.
         In MSC NASTRAN, `PARAM,COUPMASS <= 0` selects lumped mass and `> 0` selects consistent mass.
    Expected: `_cbar_local_mass(..., coupmass=0)` is identical to `coupmass=-1` (diagonal lumped mass).
    """
    m_neg = s._cbar_local_mass(rho=7850.0, A=8e-4, Iz=1e-7, Iy=2e-8, L=1.0, coupmass=-1)
    m_zero = s._cbar_local_mass(rho=7850.0, A=8e-4, Iz=1e-7, Iy=2e-8, L=1.0, coupmass=0)
    assert np.allclose(m_zero, m_neg, rtol=0.0, atol=0.0), (
        "PARAM,COUPMASS=0 must produce lumped mass identical to COUPMASS=-1 (MSC NASTRAN <= 0 rule)"
    )


def test_l7_doc_and_formula_drift():
    """
    Audit Review: Round 5 — L7 (LOW, stale `rb_tol` comments & missing `1/w_m` on M0_gpwg)
    Location: sol103_beam.py L998-999; server.py L771 & L1220.
    Bug: (1) `M0_gpwg` matrix formula in `server.py:771` reads `M_0 = D_g^T M_gg D_g`, omitting
             the `1/w_m` factor used in the code and Step 3 equation;
         (2) `sol103_beam.py` ReadResult comments and `server.py:1220` still refer to `rb_tol`,
             even though rigid-body classification was replaced by strain-energy/kinematic criteria.
    Expected: `M0_gpwg` formula includes `1/w_m` and no stale `rb_tol` references remain.
    """
    solver_src = Path("sol103_beam.py").read_text(encoding="utf-8")
    server_src = Path("server.py").read_text(encoding="utf-8")

    assert "rb_tol" not in solver_src, "Stale `rb_tol` reference still present in sol103_beam.py"
    assert "rb_tol" not in server_src, "Stale `rb_tol` reference still present in server.py"

    cfg = srv.PRESETS["case1_free_free"]["config"]
    req = srv.SolveRequest(**cfg)
    model, b_vis, h_vis = srv.build_nastran_model(req)
    res = s.run_sol103(model)
    _, payload = srv.assemble_educational_payload(req, res, b_vis, h_vis)
    step3 = [st for st in payload["steps"] if st["step"] == 3][0]
    m0_mat = [m for m in step3["matrices"] if m["id"] == "M0_gpwg"][0]
    assert "1/w_m" in m0_mat["formula"], f"M0_gpwg formula missing 1/w_m: {m0_mat['formula']}"
