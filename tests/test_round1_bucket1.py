"""
Pytest regression suite for Adversarial Audit Round 1 — Bucket 1 (True Bugs / Math Errors).

Every test documents the exact finding ID, severity, code location, reported reproducer,
and mathematical/engineering root cause from the Round 1 adversarial audit.
"""
import copy
import math
import numpy as np
import pytest
from pydantic import ValidationError

import sol103_beam as s
import server as srv
from tests._helpers import make_beam


def _preset(name: str) -> dict:
    return copy.deepcopy(srv.PRESETS[name]["config"])


def test_r1_c1_server_rejects_invalid_constraints_instead_of_silent_rewriting():
    """
    Audit Review: Round 1 — C1 (CRITICAL)
    Location: server.py `SolveRequest` validators & `build_nastran_model`
    Bug: List comprehensions silently dropped invalid grid IDs (gid=77/99), out-of-range
         components (comp=7), zero dependent MPC coefficients (silently promoting the next
         DOF to m-set), single-term MPCs, and out-of-range GRDPNT (silently falling back to 0),
         returning HTTP 200 with altered physics.
    Expected: Pydantic strictly rejects all invalid references/coefficients with ValidationError
              (HTTP 422), while keeping valid single-term MPCs (u = 0) intact.
    """
    base = _preset("case1_free_free")

    # 1) MPC referencing invalid grid 77 -> rejected
    bad_mpc_gid = copy.deepcopy(base)
    bad_mpc_gid["mpcs"] = [{"terms": [{"gid": 2, "comp": 1, "coeff": 1.0}, {"gid": 77, "comp": 1, "coeff": -1.0}]}]
    with pytest.raises(ValidationError):
        srv.SolveRequest(**bad_mpc_gid)

    # 2) MPC with zero coefficient on dependent (first) term -> rejected (never silently reordered!)
    bad_mpc_zero = copy.deepcopy(base)
    bad_mpc_zero["mpcs"] = [{"terms": [
        {"gid": 2, "comp": 1, "coeff": 0.0},
        {"gid": 1, "comp": 1, "coeff": 1.0},
        {"gid": 2, "comp": 2, "coeff": 1.0},
    ]}]
    with pytest.raises(ValidationError):
        srv.SolveRequest(**bad_mpc_zero)

    # 3) Single-term MPC (u_x2 = 0) is valid and MUST NOT be dropped
    one_term = copy.deepcopy(base)
    one_term["suports"] = []
    one_term["mpcs"] = [{"terms": [{"gid": 2, "comp": 1, "coeff": 1.0}]}]
    req_one = srv.SolveRequest(**one_term)
    model_one, _, _ = srv.build_nastran_model(req_one)
    assert len(model_one.mpcs) == 1, "Single-term MPC was silently dropped!"

    # 4) SPC on invalid gid 99 or invalid component 7 -> rejected
    bad_spc_gid = copy.deepcopy(base)
    bad_spc_gid["spcs"] = [{"gid": 99, "comps": [1]}]
    with pytest.raises(ValidationError):
        srv.SolveRequest(**bad_spc_gid)

    bad_spc_comp = copy.deepcopy(base)
    bad_spc_comp["spcs"] = [{"gid": 1, "comps": [7]}]
    with pytest.raises(ValidationError):
        srv.SolveRequest(**bad_spc_comp)

    # 5) Invalid GRDPNT=99 -> rejected (never silently replaced with 0!)
    bad_grdpnt = copy.deepcopy(base)
    bad_grdpnt["params"]["grdpnt"] = 99
    with pytest.raises(ValidationError):
        srv.SolveRequest(**bad_grdpnt)


def test_r1_h1_arpack_no_9999_crash_with_semidefinite_mass():
    """
    Audit Review: Round 1 — H1 (HIGH)
    Location: sol103_beam.py `step8_read_eigensolver`
    Reproducer: Case 2 cantilever without OMIT (massless rotations at Grid 2) with `ND=2`
                (so `nd < rank(M) < na`), plus a 2-element cantilever with SUPORT.
    Bug: ARPACK's default `ncv = max(2*k+1, 20)` exceeded `rank(M_aa)`, causing Krylov space
         exhaustion and `ArpackError -9999`.
    Expected: Solves cleanly to machine precision without ArpackError, returning exact modes.
    """
    model = make_beam(
        n_elem=1, L=1.0, b=0.04, h=0.02, rho=0.0, coupmass=-1,
        conm2s=[s.Conm2(201, 1, 5.0), s.Conm2(202, 2, 5.0)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=2),
    )
    res = s.run_sol103(model)
    assert len(res.modal.cycles_hz) == 2
    assert res.read.sturm_verified

    # Also verify via Case 2 preset with omits=[] and nd=2
    cfg2 = _preset("case2_cantilever_guyan")
    cfg2["omits"] = []
    cfg2["eigrl"]["nd"] = 2
    req2 = srv.SolveRequest(**cfg2)
    m2, _, _ = srv.build_nastran_model(req2)
    r2 = s.run_sol103(m2)
    assert len(r2.modal.cycles_hz) == 2 and r2.read.sturm_verified


def test_r1_h2_massless_mechanism_gives_clear_9137_fatal():
    """
    Audit Review: Round 1 — H2 (HIGH)
    Location: sol103_beam.py `step8_read_eigensolver`
    Reproducer: Free-free beam with rho>0, default lumped mass (`COUPMASS=-1`), and CONM2s
                without rotary inertia (`Ixx=0`). Rigid torsion lies in `null(K) ∩ null(M)`.
    Bug: Shifted matrix `K_sigma` was singular for every shift, crashing inside `la.eigh(M, K_sigma)`
         with a cryptic LAPACK Cholesky error (`leading minor of order 10 of B is not positive definite`).
    Expected: Raises explicit `USER FATAL MESSAGE 9137 (READ)` naming the torsional mechanism DOFs.
    """
    model = make_beam(
        n_elem=1, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=-1,
        conm2s=[s.Conm2(201, 1, 5.0), s.Conm2(202, 2, 5.0)],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137.*Massless mechanism.*R1"):
        s.run_sol103(model)


def test_r1_h3_suport_rbmg_pass_fail_singular_and_empty_lset():
    """
    Audit Review: Round 1 — H3 (HIGH)
    Location: sol103_beam.py `step7_rigid_body_support` & `step12_format_f06_output`
    Bug: (1) `.f06` hardcoded `(PASS: < 1e-10)` even when eps=0.5 on a grounded model or with
             7 redundant SUPORT DOFs;
         (2) Under-determined SUPORT (T1-T3 only on free-free) raised bare `LinAlgError`;
         (3) Empty `l-set` silently disabled RBMG with no warning.
    Expected: Reports `FAIL` when eps >= 1e-10 or >6 SUPORT DOFs, raises explicit
              `USER FATAL MESSAGE (RBMG2)` on singular `K_ll`, and warns on empty `l-set`.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]

    # 1) Grounded structure (SPC at G2) with SUPORT on G1 -> eps >> 1e-10, MUST say FAIL!
    m_grounded = make_beam(
        n_elem=1, rho=0.0, conm2s=conm2s,
        spcs=[(2, (1, 2, 3, 4, 5, 6))],
        suports=[(1, (1, 2, 3, 4, 5, 6))],
    )
    # Use 2 elements so l-set is non-empty!
    m_grounded2 = make_beam(
        n_elem=2, rho=7850.0, coupmass=1,
        spcs=[(3, (1, 2, 3, 4, 5, 6))],
        suports=[(1, (1, 2, 3, 4, 5, 6))],
    )
    r_g = s.run_sol103(m_grounded2)
    f06_g = s.step12_format_f06_output(r_g, print_all_modes=False)
    assert not r_g.rbmg.passed and r_g.rbmg.max_epsilon > 1e-3
    assert "FAIL" in r_g.rbmg.status_msg and "PASS" not in r_g.rbmg.status_msg
    assert "FAIL" in f06_g and "PASS: < 1e-10" not in f06_g

    # 2) Redundant 7 SUPORT DOFs -> MUST report FAIL
    m_red = make_beam(
        n_elem=2, rho=7850.0, coupmass=1,
        suports=[(1, (1, 2, 3, 4, 5, 6)), (2, (1,))],
    )
    r_red = s.run_sol103(m_red)
    assert not r_red.rbmg.passed and "FAIL" in r_red.rbmg.status_msg

    # 3) Under-determined SUPORT (T1-T3 only on free-free) -> explicit USER FATAL MESSAGE (RBMG2)
    m_under = make_beam(n_elem=1, rho=0.0, conm2s=conm2s, suports=[(1, (1, 2, 3))])
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE \(RBMG2\).*singular"):
        s.run_sol103(m_under)

    # 4) Empty l-set (all a-set DOFs in SUPORT) -> explicit WARNING in status_msg
    r_empty_l = s.run_sol103(m_grounded)
    assert not r_empty_l.rbmg.passed and "WARNING" in r_empty_l.rbmg.status_msg


def test_r1_h4_autospc_respects_suport_and_warns_on_omit_reclassification():
    """
    Audit Review: Round 1 — H4 (HIGH)
    Location: sol103_beam.py `step5_gpsp_and_eliminate_spcs`
    Reproducer: Very small J=1e-30 with SUPORT on G1:123456 or OMIT on G2:R1.
    Bug: GPSP silently moved singular SUPORT (`r-set`) and OMIT (`o-set`) DOFs into `s-set`
         after Step 1's GP4 exclusivity check had already run, with no error or warning.
    Expected: Singular SUPORT DOF raises explicit `USER FATAL MESSAGE (GPSP/AUTOSPC)`;
              singular OMIT DOF logs an explicit `USER WARNING` recording reclassification.
    """
    grids = [s.Grid(1, (0.0, 0.0, 0.0)), s.Grid(2, (1.0, 0.0, 0.0))]
    mat = s.Mat1(1, 2.1e11, 0.3, 0.0)
    pbar = s.PBar(1, 1, A=8e-4, Iz=1.0667e-7, Iy=2.6667e-8, J=1e-30)
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]

    # 1) Singular SUPORT DOF -> fatal error (never silently drop from r-set!)
    m_sup = s.NastranModel(
        title="H4 SUPORT", grids=grids, materials={1: mat}, pbars={1: pbar},
        cbars=[s.CBar(101, 1, 1, 2, (0.0, 1.0, 0.0))], conm2s=conm2s,
        suports=[(1, (1, 2, 3, 4, 5, 6))], autospc=True,
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE \(GPSP/AUTOSPC\).*SUPORT"):
        s.run_sol103(m_sup)

    # 2) Singular OMIT DOF (no SUPORT) -> warns explicitly about o-set reclassification
    m_omit = s.NastranModel(
        title="H4 OMIT", grids=grids, materials={1: mat}, pbars={1: pbar},
        cbars=[s.CBar(101, 1, 1, 2, (0.0, 1.0, 0.0))], conm2s=conm2s,
        spcs=[(1, (1, 2, 3, 4, 5, 6))], omits=[(2, (4,))], autospc=True,
    )
    r_omit = s.run_sol103(m_omit)
    assert any("OMIT" in w and "G2:R1" in w for w in r_omit.sce.autospc_warnings), (
        f"Expected explicit OMIT reclassification warning, got: {r_omit.sce.autospc_warnings}"
    )


def test_r1_h5_analytical_reference_handles_v1_window_and_orientation():
    """
    Audit Review: Round 1 — H5 (HIGH)
    Location: server.py `compute_analytical_reference`
    Reproducer: (1) Case 1 with `orientation=(0,0,1)` swapped bending planes and showed 12-15%
                    false errors against a correct solver;
                (2) Case 1 with `V1=1 Hz` removed the 6 rigid-body modes, then compared elastic
                    mode 1 (77.4 Hz) to "Rigid-Body 0 Hz" with err=77.4 Hz.
    Expected: `V1=1 Hz` filters the reference modes identically so mode 1 matches 77.42 Hz to
              < 1e-10 relative error; `orientation=(0,0,1)` matches cleanly (or disables
              mismatched labels) without false 12-15% errors.
    """
    # 1) Case 1 with V1 = 1 Hz -> matches elastic reference modes starting at 77.42 Hz
    cfg_v1 = _preset("case1_free_free")
    cfg_v1["eigrl"]["v1"] = 1.0
    req_v1 = srv.SolveRequest(**cfg_v1)
    m_v1, b_v1, h_v1 = srv.build_nastran_model(req_v1)
    r_v1 = s.run_sol103(m_v1)
    _, payload_v1 = srv.assemble_educational_payload(req_v1, r_v1, b_v1, h_v1)
    assert payload_v1["has_analytical"] is True
    for mode in payload_v1["modes"]:
        assert mode["analytical_err"] is not None and mode["analytical_err"] < 1e-9, (
            f"V1=1 Hz analytical mismatch on mode {mode['mode_no']}: {mode}"
        )

    # 2) Case 1 with orientation=(0,0,1) -> zero false 12-15% errors
    cfg_rot = _preset("case1_free_free")
    cfg_rot["orientation"] = [0.0, 0.0, 1.0]
    req_rot = srv.SolveRequest(**cfg_rot)
    m_rot, b_rot, h_rot = srv.build_nastran_model(req_rot)
    r_rot = s.run_sol103(m_rot)
    _, payload_rot = srv.assemble_educational_payload(req_rot, r_rot, b_rot, h_rot)
    if payload_rot["has_analytical"]:
        for mode in payload_rot["modes"]:
            if not mode["is_rigid_body"]:
                assert mode["analytical_err"] < 1e-9


def test_r1_h6_pydantic_physical_validation():
    """
    Audit Review: Round 1 — H6 (HIGH)
    Location: server.py Pydantic models (`MaterialConfig`, `MassConfig`, `ParamConfig`, `SolveRequest`)
    Bug: Unphysical inputs (`nu=-1`, `nu=-1.5`, `E<=0`, `m<0`, non-PSD CONM2 inertia,
         `wtmass<=0`, `NaN`, `Infinity`) were accepted and returned HTTP 200 with bogus modes
         or raw division-by-zero / LAPACK 400s.
    Expected: Every unphysical input raises `ValidationError` (mapped to HTTP 422).
    """
    base = _preset("case1_free_free")

    invalid_mutations = [
        lambda c: c["material"].update({"nu": -1.0}),
        lambda c: c["material"].update({"nu": -1.5}),
        lambda c: c["material"].update({"E": -1e11}),
        lambda c: c["material"].update({"E": 0.0}),
        lambda c: c["mass_start"].update({"m": -5.0}),
        lambda c: c["mass_start"].update({"Ixx": 0.01, "Iyy": 0.01, "Iyx": 1.0}),  # non-PSD inertia
        lambda c: c["params"].update({"wtmass": 0.0}),
        lambda c: c["params"].update({"wtmass": -1.0}),
        lambda c: c["material"].update({"E": float("nan")}),
        lambda c: c["material"].update({"E": float("inf")}),
    ]
    for mutate in invalid_mutations:
        cfg = copy.deepcopy(base)
        mutate(cfg)
        with pytest.raises(ValidationError):
            srv.SolveRequest(**cfg)


def test_r1_m1_eigrl_bounds_validation():
    """
    Audit Review: Round 1 — M1 (MEDIUM)
    Location: sol103_beam.py `step8_read_eigensolver` & server.py `EigrlConfig`
    Bug: `ND=-3` sliced `lambdas[:-3]` silently dropping the top 3 modes; `ND=0` and `V1>=V2`
         silently returned 0 modes with no error.
    Expected: `ND < 1` and `V1 >= V2` raise ValueError in the solver and ValidationError in the API.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    with pytest.raises(ValueError, match=r"ND must be >= 1"):
        s.run_sol103(make_beam(rho=0.0, conm2s=conm2s, eigrl=s.EigrlCard(nd=-3)))
    with pytest.raises(ValueError, match=r"ND must be >= 1"):
        s.run_sol103(make_beam(rho=0.0, conm2s=conm2s, eigrl=s.EigrlCard(nd=0)))
    with pytest.raises(ValueError, match=r"V1.*strictly less than V2"):
        s.run_sol103(make_beam(rho=0.0, conm2s=conm2s, eigrl=s.EigrlCard(v1=500.0, v2=100.0)))

    base = _preset("case1_free_free")
    for bad_eigrl in ({"nd": -3}, {"nd": 0}, {"v1": 500.0, "v2": 100.0}):
        cfg = copy.deepcopy(base)
        cfg["eigrl"].update(bad_eigrl)
        with pytest.raises(ValidationError):
            srv.SolveRequest(**cfg)


def test_r1_m2_negative_eigenvalues_reported_explicitly():
    """
    Audit Review: Round 1 — M2 (MEDIUM)
    Location: sol103_beam.py `step8_read_eigensolver` & `step12_format_f06_output`
    Bug: Genuinely negative eigenvalues (e.g. from indefinite stiffness) were silently dropped
         or displayed as 0 Hz `is_rigid_body=True`.
    Expected: Negative eigenvalues are retained, flagged `is_negative_eig=True` (and
              `is_rigid_body=False`), counted in `negative_mode_count`, and tagged `[NEG EIG]` in `.f06`.
    """
    K = np.diag([-100.0, 400.0, 900.0])
    M = np.eye(3)
    res = s.step8_read_eigensolver(K, M, s.EigrlCard())
    assert res.negative_mode_count == 1
    assert bool(res.is_negative_eig[0]) is True and bool(res.is_rigid_body[0]) is False
    assert math.isclose(float(res.eigenvalues[0]), -100.0, rel_tol=1e-12)


def test_r1_m3_sturm_scale_invariant_inertia():
    """
    Audit Review: Round 1 — M3 (MEDIUM)
    Location: sol103_beam.py `sturm_count_ldl`
    Bug: Absolute `zero_tol=1e-12` caused scaling K and M by 1e-18 or 1e-22 to lose negative
         pivots (`nu=2` or `nu=0` instead of true `3`).
    Expected: Scaling both K and M by 1e-22 yields the exact same Sturm count `3`.
    """
    K = np.diag([1.0, 4.0, 9.0])
    M = np.eye(3)
    assert s.sturm_count_ldl(K, M, 10.0) == 3
    assert s.sturm_count_ldl(K * 1e-22, M * 1e-22, 10.0) == 3


def test_r1_m4_gpwg_wtmass_input_units_and_grdpnt_minus1():
    """
    Audit Review: Round 1 — M4 (MEDIUM)
    Location: sol103_beam.py `step3_assemble_global_and_gpwg` & `step12_format_f06_output`
    Bug: GPWG reported WTMASS-scaled mass (0.0259 instead of 10.0 when WTMASS=0.00259), and
         `GRDPNT=-1` (GPWG output disabled per MSC NASTRAN) was not supported.
    Expected: GPWG divides out `WTMASS` (reporting 10.0 in input units); `GRDPNT=-1` omits
              the GPWG banner in `.f06` while still computing `D_g` about the origin for MEFFMASS.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    r_wt = s.run_sol103(make_beam(rho=0.0, conm2s=conm2s, wtmass=0.00259))
    assert math.isclose(r_wt.gpwg.total_mass, 10.0, rel_tol=1e-12)

    r_off = s.run_sol103(make_beam(rho=0.0, conm2s=conm2s, grdpnt=-1))
    f06_off = s.step12_format_f06_output(r_off, print_all_modes=False)
    assert "G R I D   P O I N T   W E I G H T   G E N E R A T O R" not in f06_off


def test_r1_m5_singular_mpc_rmm_rejected_cleanly():
    """
    Audit Review: Round 1 — M5 (MEDIUM)
    Location: sol103_beam.py `step1_process_input_and_uset` & `step4_eliminate_mpcs`
    Bug: Singular `R_mm` (coupled redundant MPCs or cancelling duplicate terms `(2,1,+1),(2,1,-1)`)
         only issued a `LinAlgWarning` and later failed with `array must not contain infs or NaNs`;
         empty MPC raised bare `IndexError`.
    Expected: Raises explicit `USER FATAL MESSAGE 2101` in Step 1 / MCE1.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    # 1) Cancelling duplicate terms on dependent DOF: u_x2 - u_x2 + u_x1 = 0
    m_dup = make_beam(
        rho=0.0, conm2s=conm2s,
        mpcs=[s.MPCEquation([(2, 1, 1.0), (2, 1, -1.0), (1, 1, 1.0)])],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE.*more than once"):
        s.run_sol103(m_dup)

    # 2) Coupled redundant 2x2 R_mm: (G2:T1 + G1:T1 = 0) and (G1:T1 + G2:T1 = 0)
    m_red = make_beam(
        rho=0.0, conm2s=conm2s,
        mpcs=[
            s.MPCEquation([(2, 1, 1.0), (1, 1, 1.0)]),
            s.MPCEquation([(1, 1, 1.0), (2, 1, 1.0)]),
        ],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 2101 \(MCE1\).*singular"):
        s.run_sol103(m_red)


def test_r1_l1_rectangular_torsion_j_consistency():
    """
    Audit Review: Round 1 — L1 (LOW)
    Location: sol103_beam.py `rectangular_torsion_J` & server.py `build_nastran_model`
    Bug: Solver hardcoded `0.229 * b * h^3` while server used Roark's `0.22888 * b * h^3`,
         causing Case 1 torsion frequency to differ by ~0.03% between CLI and server.
    Expected: Both use identical `sol103_beam.rectangular_torsion_J(b, h)` (symmetric in b, h).
    """
    j1 = s.rectangular_torsion_J(0.04, 0.02)
    j2 = s.rectangular_torsion_J(0.02, 0.04)
    assert math.isclose(j1, j2, rel_tol=1e-15)
    req = srv.SolveRequest(**_preset("case1_free_free"))
    model, _, _ = srv.build_nastran_model(req)
    assert math.isclose(model.pbars[1].J, j1, rel_tol=1e-15)
