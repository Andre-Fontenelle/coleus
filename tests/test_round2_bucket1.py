"""
Pytest regression suite for Adversarial Audit Round 2 — Bucket 1 (True Bugs / Math Errors).

Every test documents the exact finding ID, severity, code location, reported reproducer,
and mathematical/engineering root cause from the Round 2 adversarial audit.
"""
import copy
from pathlib import Path
import numpy as np
import pytest
import scipy.sparse.linalg as spla

import sol103_beam as s
import server as srv
from tests._helpers import make_beam


def _preset(name: str) -> dict:
    return copy.deepcopy(srv.PRESETS[name]["config"])


def test_r2_c1_rigid_body_classification_scale_invariant_and_unclipped():
    """
    Audit Review: Round 2 — C1 (CRITICAL)
    Location: sol103_beam.py `step8_read_eigensolver`, `step12_format_f06_output`; server.py
    Reproducer: (1) 40-element steel beam (full spectrum, max|lam| ~ 2e12, f[6] ~ 10-20 Hz):
                    spectrum-dependent `rb_tol = 1e-8 * max|lam|` misflagged mode 7 as rigid-body
                    and overwrote its displayed eigenvalue to 0.0;
                (2) Very soft cantilever (lam_1 ~ 1e-9): falsely reported a rigid-body mode.
    Expected: 40-element beam has exactly 6 RB modes; soft cantilever has 0 RB modes;
              eigenvalues are never artificially overwritten to 0.0 in `.f06` or API payload.
    """
    # 1) 40-element free-free steel beam, full spectrum
    m40 = make_beam(n_elem=40, L=2.0, b=0.04, h=0.015, rho=7850.0, coupmass=1)
    r40 = s.run_sol103(m40)
    assert int(np.sum(r40.read.is_rigid_body)) == 6
    assert r40.read.is_rigid_body[:6].all() and not r40.read.is_rigid_body[6:].any()

    # 2) Very soft cantilever (lam_1 ~ 1.25e-9)
    m_soft = make_beam(
        n_elem=1, L=10.0, b=0.02, h=0.005, E=1e5, rho=0.0, coupmass=1,
        conm2s=[
            s.Conm2(201, 1, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
            s.Conm2(202, 2, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
        ],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
    )
    r_soft = s.run_sol103(m_soft)
    assert not np.any(r_soft.read.is_rigid_body), f"Cantilever misflagged RB: {r_soft.read.is_rigid_body}"

    # 3) Server payload preserves raw eigenvalues (does not overwrite to 0.0)
    cfg = _preset("case1_free_free")
    req = srv.SolveRequest(**cfg)
    m1, b1, h1 = srv.build_nastran_model(req)
    r1 = s.run_sol103(m1)
    _, payload = srv.assemble_educational_payload(req, r1, b1, h1)
    raw_rb_eigs = [m["eigenvalue"] for m in payload["modes"] if m["is_rigid_body"]]
    assert any(v != 0.0 for v in raw_rb_eigs), "RB eigenvalues were artificially zeroed in API payload"


def test_r2_c2_sturm_detects_missing_mode_and_handles_degenerate_and_soft_nd1(monkeypatch):
    """
    Audit Review: Round 2 — C2 (CRITICAL)
    Location: sol103_beam.py `step8_read_eigensolver`
    Reproducer: (1) Monkeypatched `eigsh` dropping mode 9 of 10 previously returned
                    `TRUNCATED BY ND, sturm_verified = True`;
                (2) Square-section beam (`b==h`) with ND splitting a degenerate bending pair;
                (3) Soft cantilever with ND=1 previously padded `sigma_high` to ~11.2 (1e6x too wide).
    Expected: (1) Dropped mode is caught by Sturm (and triggers dense fallback to recover exact mode 9);
              (2) Split degenerate pair verifies cleanly;
              (3) Soft cantilever ND=1 keeps `sigma_high` tight around `lam_1` and verifies `1/1`.
    """
    # 1) Sabotaged eigsh dropping mode 9/10 is caught and repaired via fallback
    m12 = make_beam(n_elem=12, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1, eigrl=s.EigrlCard(nd=10))
    orig_eigsh = spla.eigsh

    def saboteur(*args, **kwargs):
        k = kwargs.get("k", 10)
        kw = dict(kwargs)
        kw["k"] = k + 1
        vals, vecs = orig_eigsh(*args, **kw)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        keep = [i for i in range(k + 1) if i != 8]
        return vals[keep], vecs[:, keep]

    monkeypatch.setattr(spla, "eigsh", saboteur)
    r_sab = s.run_sol103(m12)
    monkeypatch.undo()
    assert "ARPACK fallback" in r_sab.read.solver_used and r_sab.read.sturm_verified

    # 2) Degenerate square-section pair split by ND=7
    m_sq = make_beam(n_elem=10, L=1.0, b=0.03, h=0.03, rho=7850.0, coupmass=1, eigrl=s.EigrlCard(nd=7))
    r_sq = s.run_sol103(m_sq)
    assert r_sq.read.sturm_verified and "degenerate" in r_sq.read.sturm_status.lower()

    # 3) Soft cantilever ND=1: sigma_high is not inflated by global lam_ref_scale
    m_sc = make_beam(
        n_elem=1, L=10.0, b=0.02, h=0.005, E=1e5, rho=0.0, coupmass=1,
        conm2s=[
            s.Conm2(201, 1, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
            s.Conm2(202, 2, 50.0, Ixx=0.01, Iyy=0.01, Izz=0.01),
        ],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=1),
    )
    r_sc = s.run_sol103(m_sc)
    assert r_sc.read.sturm_verified
    assert r_sc.read.sturm_high_shift < 10.0 * r_sc.read.eigenvalues[1 - 1] or r_sc.read.sturm_high_shift < 1e-6


def test_r2_h1_eigrl_band_shifts_without_global_scale_distortion():
    """
    Audit Review: Round 2 — H1 (HIGH)
    Location: sol103_beam.py `step8_read_eigensolver`
    Reproducer: 12-element free-free beam with `[V1, V2] = [1, 1000] Hz` (and boundary `V2 = f9*(1-1e-7)`).
    Bug: `sigma_low` subtracted `1e-9 * lam_ref_scale`, pushing `sigma_low` negative (-15) so the 6
         rigid-body modes fell inside the Sturm band and caused false `MISMATCH (14 vs 20)`.
    Expected: `sturm_band_low_shift > 0` and both windows pass Sturm `VERIFIED`.
    """
    m12 = make_beam(n_elem=12, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1, eigrl=s.EigrlCard(v1=1.0, v2=1000.0))
    r12 = s.run_sol103(m12)
    assert r12.read.sturm_band_low_shift > 0.0
    assert r12.read.sturm_verified

    r_all = s.run_sol103(make_beam(n_elem=12, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1))
    f9 = float(r_all.modal.cycles_hz[8])
    m_edge = make_beam(
        n_elem=12, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1,
        eigrl=s.EigrlCard(v1=1.0, v2=f9 * (1.0 - 1e-7)),
    )
    r_edge = s.run_sol103(m_edge)
    assert r_edge.read.sturm_verified


def test_r2_h2_autospc_emits_gpst_table_and_warnings():
    """
    Audit Review: Round 2 — H2 (HIGH, GPST/warning visibility half)
    Location: sol103_beam.py `step5_gpsp_and_eliminate_spcs`, `step12_format_f06_output`; server.py
    Reproducer: Ultra-slender free-free strip (`b=1.0, h=5e-5`) triggering AUTOSPC on f-set DOFs.
    Bug: f-set AUTOSPC grounding was only counted silently with no warning or GPST table in `.f06`/API.
    Expected: Emits explicit `USER WARNING (GPSP/AUTOSPC)`, prints full GPST table in `.f06`,
              and exposes `autospc_count`, `autospc_warnings`, and Step 5 `extra_table` (GPST) in API.
    """
    strip = make_beam(n_elem=5, L=1.0, b=1.0, h=5e-5, rho=7850.0, coupmass=1)
    r_strip = s.run_sol103(strip)
    f06 = s.step12_format_f06_output(r_strip, print_all_modes=False)
    assert len(r_strip.sce.autospc_dofs) > 0
    assert len(r_strip.sce.autospc_warnings) > 0
    assert "G R I D   P O I N T   S I N G U L A R I T Y   T A B L E" in f06
    assert "USER WARNING (GPSP/AUTOSPC)" in f06

    cfg = _preset("case4_large_mesh")
    cfg.update({"num_elements": 5, "length": 1.0, "width_b": 1.0, "height_h": 5e-5, "suports": []})
    cfg["mass_start"] = {"m": 0.0, "Ixx": 0.0, "Iyy": 0.0, "Izz": 0.0}
    cfg["mass_end"] = {"m": 0.0, "Ixx": 0.0, "Iyy": 0.0, "Izz": 0.0}
    cfg["eigrl"]["nd"] = None
    req = srv.SolveRequest(**cfg)
    m, bv, hv = srv.build_nastran_model(req)
    res = s.run_sol103(m)
    _, payload = srv.assemble_educational_payload(req, res, bv, hv)
    step5 = [st for st in payload["steps"] if st["step"] == 5][0]
    assert payload["autospc_count"] > 0 and len(payload["autospc_warnings"]) > 0
    assert step5["extra_table"] is not None and "GPST" in step5["extra_table"]["title"]


def test_r2_h3_empty_aset_and_singular_koo_fatal():
    """
    Audit Review: Round 2 — H3 (HIGH)
    Location: sol103_beam.py `step6_guyan_reduction` & `step8_read_eigensolver`
    Bug: Omitting every DOF returned `VERIFIED (0 DOFs)` (HTTP 200); singular `K_oo` only logged
         a `LinAlgWarning` or raised a cryptic LAPACK slice error.
    Expected: Both empty `a-set` and singular `K_oo` raise explicit `USER FATAL MESSAGE (SMP1)`.
    """
    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    # 1) All DOFs omitted -> empty a-set fatal
    m_empty = make_beam(
        rho=0.0, conm2s=conm2s,
        omits=[(1, (1, 2, 3, 4, 5, 6)), (2, (1, 2, 3, 4, 5, 6))],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE \(SMP1\).*empty"):
        s.run_sol103(m_empty)

    # 2) Free-free with 11 of 12 DOFs omitted -> K_oo contains 5 rigid-body modes -> singular K_oo fatal
    m_sing = make_beam(
        rho=0.0, conm2s=conm2s,
        omits=[(1, (2, 3, 4, 5, 6)), (2, (1, 2, 3, 4, 5, 6))],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE \(SMP1\).*K_oo is singular"):
        s.run_sol103(m_sing)


def test_r2_m1_length_underflow_and_nu_minus1_guards():
    """
    Audit Review: Round 2 — M1 (MEDIUM)
    Location: server.py `SolveRequest.length`; sol103_beam.py `Mat1.G` & `_cbar_local_stiffness`
    Bug: `length=1e-120` caused `L**3` to underflow to `0.0` (ZeroDivisionError -> HTTP 500);
         `Mat1(nu=-1).G` caused raw ZeroDivisionError.
    Expected: `length=1e-120` rejected by Pydantic; `Mat1(nu=-1).G` and `L=1e-120` raise ValueError.
    """
    cfg = _preset("case1_free_free")
    cfg["length"] = 1e-120
    with pytest.raises(Exception):
        srv.SolveRequest(**cfg)

    with pytest.raises(ValueError, match=r"nu"):
        _ = s.Mat1(1, 2.1e11, -1.0, 7850.0).G

    with pytest.raises(ValueError, match=r"underflow|positive"):
        s._cbar_local_stiffness(2.1e11, 8e10, 8e-4, 1e-7, 2e-8, 1e-8, 1e-120)


def test_r2_m2_m4_l8_l9_labels_and_doc_accuracy():
    """
    Audit Review: Round 2 — M2, M4, L8 (QL complexity), L9 (single-shift vs multi-shift)
    Location: server.py Step 11 payload; NASTRAN_SOL103_REVIEW.md
    Bug: (M4) `k_local @ u_local` was mislabeled as NASTRAN `OEF1` internal resultants;
         (M2) MEFFMASS description claimed sum always equals total unconstrained mass;
         (L8) Implicit QL complexity was stated as O(m^2) without distinguishing O(m^3) for eigenvectors;
         (L9) Doc did not distinguish commercial NASTRAN multi-shift re-shifting from `sol103_beam.py`.
    Expected: Step 11 labels local nodal forces explicitly, and Markdown reflects exact L8/L9/M4 statements.
    """
    req = srv.SolveRequest(**_preset("case1_free_free"))
    m, bv, hv = srv.build_nastran_model(req)
    res = s.run_sol103(m)
    _, payload = srv.assemble_educational_payload(req, res, bv, hv)
    step11 = [st for st in payload["steps"] if st["step"] == 11][0]
    oef = [mat for mat in step11["matrices"] if mat["id"] == "oef1_first"][0]
    assert "Local Nodal Forces" in oef["name"]
    assert "End-A" in oef["description"] or "nodal force" in oef["description"].lower()

    md = Path("docs/NASTRAN_SOL103_REVIEW.md").read_text(encoding="utf-8")
    assert "O(m^3)" in md and "O(m^2)" in md
    assert "without re-shifting" in md or "uses one shift" in md


def test_r2_l4_analytical_case_b_omit_and_split_spc():
    """
    Audit Review: Round 2 — L4 (LOW)
    Location: server.py `compute_analytical_reference`
    Bug: Analytical Case B (cantilever) ignored non-rotational OMITs (e.g. `OMIT T2`), leaving a
         reference silently unmatched, and `spc_map` overwrote repeated SPC entries for the same grid.
    Expected: `OMIT T2` disables Case B analytical reference (`None`); split SPC entries on Grid 1
              merge properly so Case B analytical reference still matches.
    """
    cfg_omit = _preset("case2_cantilever_guyan")
    cfg_omit["omits"] = [{"gid": -1, "comps": [2, 4, 5, 6]}]
    req_omit = srv.SolveRequest(**cfg_omit)
    m_o, bv_o, hv_o = srv.build_nastran_model(req_omit)
    r_o = s.run_sol103(m_o)
    _, pay_o = srv.assemble_educational_payload(req_omit, r_o, bv_o, hv_o)
    assert pay_o["has_analytical"] is False

    cfg_dup = _preset("case2_cantilever_guyan")
    cfg_dup["spcs"] = [{"gid": 1, "comps": [1, 2, 3]}, {"gid": 1, "comps": [4, 5, 6]}]
    req_dup = srv.SolveRequest(**cfg_dup)
    m_d, bv_d, hv_d = srv.build_nastran_model(req_dup)
    r_d = s.run_sol103(m_d)
    _, pay_d = srv.assemble_educational_payload(req_dup, r_d, bv_d, hv_d)
    assert pay_d["has_analytical"] is True
