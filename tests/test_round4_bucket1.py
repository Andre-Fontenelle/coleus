"""
Pytest regression suite for Adversarial Audit Round 4 — Bucket 1 (True Bugs / Math Errors).

Every test documents the exact finding ID, severity, code location, reported reproducer,
and mathematical/engineering root cause from the Round 4 adversarial audit.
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


def test_r4_c1_no_false_9137_on_40el_case4_slender_rods_and_large_mass():
    """
    Audit Review: Round 4 — C1 (CRITICAL)
    Location: sol103_beam.py `step8_read_eigensolver` (massless-mechanism check)
    Reproducers:
      (1) Stock Case 4 preset with `num_elements = 40` (UI maximum);
      (2) Consistent-mass slender rods (`L/h = 1000` 1-el, `L/h = 3000` 10-el);
      (3) Large-mass method (tip mass `1e6` with zero tip rotary inertia, mass ratio `2e5`).
    Bug: Testing `_equilibrated_eigh(K_sigma)` with mesh-shrunk `sigma` (`mesh_factor = 1681`)
         pushed valid rigid-body eigenvalues of `K_sigma` below `1e-11`, falsely aborting
         positive-definite-mass and large-mass models with `USER FATAL MESSAGE 9137`.
    Expected: All three well-posed models solve cleanly (`sturm_verified=True`), while a true
              massless mechanism (`null(K) ∩ null(M)`) still raises `USER FATAL MESSAGE 9137`.
    """
    # 1) Stock Case 4 with 40 elements
    cfg4 = _preset("case4_large_mesh")
    cfg4["num_elements"] = 40
    req4 = srv.SolveRequest(**cfg4)
    m4, _, _ = srv.build_nastran_model(req4)
    r4 = s.run_sol103(m4)
    assert len(r4.modal.cycles_hz) == 14 and int(np.sum(r4.read.is_rigid_body)) == 6
    assert r4.read.sturm_verified

    # 2) Consistent-mass slender rods (M_aa is strictly PD -> no massless mechanism possible!)
    r_rod1 = s.run_sol103(make_beam(n_elem=1, L=10.0, b=0.01, h=0.01, coupmass=1, autospc=False))
    assert r_rod1.read.sturm_verified and int(np.sum(r_rod1.read.is_rigid_body)) == 6

    r_rod10 = s.run_sol103(
        make_beam(n_elem=10, L=30.0, b=0.01, h=0.01, coupmass=1, autospc=False, eigrl=s.EigrlCard(nd=10))
    )
    assert r_rod10.read.sturm_verified and int(np.sum(r_rod10.read.is_rigid_body)) == 6

    # 3) Large-mass method (m1=1e6, I1=0, m2=5 with rotary inertia)
    m_lm = make_beam(
        n_elem=1, L=1.0, b=0.04, h=0.02, rho=0.0, coupmass=-1,
        conm2s=[
            s.Conm2(201, 1, 1e6, Ixx=0.0, Iyy=0.0, Izz=0.0),
            s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        ],
    )
    r_lm = s.run_sol103(m_lm)
    assert len(r_lm.modal.cycles_hz) == 9 and r_lm.read.sturm_verified

    # 4) True massless torsional mechanism MUST still raise 9137
    m_mech = make_beam(
        n_elem=1, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=-1,
        conm2s=[s.Conm2(201, 1, 5.0), s.Conm2(202, 2, 5.0)],
    )
    with pytest.raises(ValueError, match=r"USER FATAL MESSAGE 9137"):
        s.run_sol103(m_mech)


def test_r4_h1_sturm_rejects_missing_mode_below_split_degenerate_cluster(monkeypatch):
    """
    Audit Review: Round 4 — H1 (HIGH), Reproducer t6.py
    Location: sol103_beam.py `step8_read_eigensolver` (split degenerate cluster branch)
    Reproducer: Square-section beam (`Iy == Iz`) where modes 9 & 10 form a degenerate pair,
                `ND = 9`, and monkeypatched `eigsh` drops mode 7 strictly below `sigma_below`
                while keeping BOTH degenerate modes 9 & 10 (`n_ext == 9`).
    Bug: Checking only `below_in_band < n_ext <= sturm_expected` (`8 < 9 <= 10`) certified
         `VERIFIED` even though only 7 extracted modes lay below `sigma_below` vs Sturm count 8!
    Expected: Requiring `below_in_band == k_below` flags `MISMATCH` and triggers dense fallback,
              recovering the exact missing mode 7.
    """
    m_full = make_beam(n_elem=12, L=1.0, b=0.03, h=0.03, rho=7850.0, coupmass=1)
    lams_full = s.run_sol103(m_full).read.eigenvalues
    split_nd = next(c for c in range(9, 15) if abs(lams_full[c] - lams_full[c - 1]) / lams_full[c] < 1e-6)

    m_sab = make_beam(n_elem=12, L=1.0, b=0.03, h=0.03, rho=7850.0, coupmass=1, eigrl=s.EigrlCard(nd=split_nd))
    orig_eigsh = spla.eigsh

    def saboteur(*args, **kwargs):
        k = kwargs["k"]
        kw = dict(kwargs)
        kw["k"] = k + 1
        vals, vecs = orig_eigsh(*args, **kw)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        # Drop mode 7 (index 6) strictly below the degenerate cluster, keeping both cluster modes
        keep = [i for i in range(k + 1) if i != 6]
        return vals[keep], vecs[:, keep]

    monkeypatch.setattr(spla, "eigsh", saboteur)
    r_sab = s.run_sol103(m_sab)
    assert "ARPACK fallback" in r_sab.read.solver_used
    assert abs(r_sab.read.eigenvalues[6] - lams_full[6]) / lams_full[6] < 1e-8
    assert r_sab.read.sturm_verified


def test_r4_h2_gpsp_deduplicates_2d_nullspace_and_warns_skewed():
    """
    Audit Review: Round 4 — H2 (HIGH, duplicate argmax & skewed warning half), Reproducer t7.py
    Location: sol103_beam.py `step5_gpsp_and_eliminate_spcs`
    Reproducer: Truss-like bar along (1,1,1) with tiny Iy=Iz=J=1e-18 (2-D transverse nullspace).
    Bug: Independent `argmax(|eigvec|)` calls across a 2-D nullspace could pick the exact same
         global component twice (leaving a mechanism), and gave no warning that the singularity
         was skewed relative to global axes.
    Expected: Picks 2 distinct translational DOFs and emits an explicit `[SKEWED SINGULARITY]` warning.
    """
    ax = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    model = s.NastranModel(
        title="Skewed 111 truss",
        grids=[s.Grid(1, (0.0, 0.0, 0.0)), s.Grid(2, tuple(ax.tolist()))],
        materials={1: s.Mat1(1, 2.1e11, 0.3, 0.0)},
        pbars={1: s.PBar(1, 1, A=1e-4, Iz=1e-18, Iy=1e-18, J=1e-18)},
        cbars=[s.CBar(101, 1, 1, 2, (-1.0, 1.0, 0.0))],
        conm2s=[s.Conm2(202, 2, 5.0)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        autospc=True,
    )
    uset = s.step1_process_input_and_uset(model)
    elems = s.step2_generate_element_matrices(model, uset)
    K_gg, M_gg, _ = s.step3_assemble_global_and_gpwg(model, uset, elems)
    mce = s.step4_eliminate_mpcs(model, uset, K_gg, M_gg)
    sce = s.step5_gpsp_and_eliminate_spcs(model, uset, mce.K_nn, mce.M_nn)

    g2_trans = [comp for gid, comp, _ in sce.autospc_dofs if gid == 2 and comp in (1, 2, 3)]
    assert len(g2_trans) == 2 and len(set(g2_trans)) == 2
    assert any("SKEWED SINGULARITY" in w for w in sce.autospc_warnings)


def test_r4_m1_m2_frontend_race_guard_and_meffmass_preconditions():
    """
    Audit Review: Round 4 — M1 & M2 (MEDIUM)
    Locations: web/js/app.js (`runSolve`); server.py Step 11 tooltips; NASTRAN_SOL103_REVIEW.md
    Bugs: (M1) `runSolve()` had no `AbortController` or monotonic sequence ID, allowing slower
               older responses to overwrite newer presets;
          (M2) MEFFMASS sum-rule docs omitted the no-OMIT / nonsingular-M_ff preconditions and
               did not explain that `WTMASS*M0` includes SPC-fixed boundary mass (50% on Case 2).
    Expected: `app.js` uses `AbortController` + `solveSeq`; Step 11 tooltips and Markdown state
              the exact preconditions and total-mass denominator behavior.
    """
    app_js = Path("web/js/app.js").read_text(encoding="utf-8")
    assert "AbortController" in app_js and "solveSeq" in app_js

    req2 = srv.SolveRequest(**_preset("case2_cantilever_guyan"))
    m2, bv2, hv2 = srv.build_nastran_model(req2)
    r2 = s.run_sol103(m2)
    _, pay2 = srv.assemble_educational_payload(req2, r2, bv2, hv2)
    step11 = [st for st in pay2["steps"] if st["step"] == 11][0]
    frac = [mt for mt in step11["metrics"] if "Fraction" in mt["label"]][0]
    meff_mat = [mat for mat in step11["matrices"] if mat["id"] == "effective_mass"][0]
    assert "SPC-fixed" in frac["info"]
    assert "no Guyan OMIT" in meff_mat["description"] and "nonsingular M_ff" in meff_mat["description"]

    md = Path("docs/NASTRAN_SOL103_REVIEW.md").read_text(encoding="utf-8")
    assert "no Guyan reduction" in md and "SPC`-fixed" in md


def test_r4_low2_scale_invariant_cbar_collinearity():
    """
    Audit Review: Round 4 — Low 2 (LOW)
    Location: sol103_beam.py `_cbar_transform` & server.py `SolveRequest._validate_topology_and_refs`
    Bug: Checking `||e_x x v|| <= 1e-12` without normalizing by `||v||` rejected valid tiny
         perpendicular `v = (0, 1e-13, 0)` while accepting nearly-collinear `v = (1e9, 1e-4, 0)`.
    Expected: Normalizing by `||v||` accepts `(0, 1e-13, 0)` and rejects `(1e9, 1e-4, 0)`.
    """
    L, T_e = s._cbar_transform((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1e-13, 0.0))
    assert L == 1.0 and T_e.shape == (12, 12)
    with pytest.raises(ValueError, match=r"collinear"):
        s._cbar_transform((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1e9, 1e-4, 0.0))

    cfg_ok = _preset("case1_free_free")
    cfg_ok["orientation"] = [0.0, 1e-13, 0.0]
    assert srv.SolveRequest(**cfg_ok) is not None

    cfg_bad = _preset("case1_free_free")
    cfg_bad["orientation"] = [1e9, 1e-4, 0.0]
    with pytest.raises(Exception):
        srv.SolveRequest(**cfg_bad)
