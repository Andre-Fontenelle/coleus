"""
Pytest regression suite for Adversarial Audit Round 3 — Bucket 1 (True Bugs / Math Errors).

Every test documents the exact finding ID, severity, code location, reported reproducer,
and mathematical/engineering root cause from the Round 3 adversarial audit.
"""
import copy
from pathlib import Path
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse.linalg as spla

import sol103_beam as s
import server as srv
from tests._helpers import make_beam


def _preset(name: str) -> dict:
    return copy.deepcopy(srv.PRESETS[name]["config"])


def test_r3_h1_unit_invariant_singularity_checks_mems_and_tiny_mpc():
    """
    Audit Review: Round 3 — H1 (HIGH), Reproducers r2.py (D) & r7.py (J)
    Location: sol103_beam.py `step6_guyan_reduction` (`K_oo`), `step7_rigid_body_support` (`K_ll`),
              `step8_read_eigensolver` (`K_sigma`)
    Bug: Plain unscaled eigenvalue checks mixed translational stiffness (N/m) and rotational
         stiffness (N*m/rad, scaled by L^2). A 200 um silicon MEMS cantilever failed in SI meters
         with false `USER FATAL MESSAGE 9137` while solving in um units; a valid MPC with
         dependent coefficient 1e-9 also triggered a false 9137 error.
    Expected: SI and um units produce identical frequencies (rel diff < 1e-9) and tiny 1e-9 MPC
              solves cleanly with Sturm VERIFIED.
    """
    m_si = make_beam(
        n_elem=20, L=2e-4, b=2e-5, h=2e-6, E=1.7e11, nu=0.28, rho=2329.0,
        spcs=[(1, (1, 2, 3, 4, 5, 6))], coupmass=1, eigrl=s.EigrlCard(nd=6),
    )
    m_um = make_beam(
        n_elem=20, L=200.0, b=20.0, h=2.0, E=1.7e5, nu=0.28, rho=2.329e-15,
        spcs=[(1, (1, 2, 3, 4, 5, 6))], coupmass=1, eigrl=s.EigrlCard(nd=6),
    )
    r_si = s.run_sol103(m_si)
    r_um = s.run_sol103(m_um)
    rel_diff = float(np.max(np.abs(r_si.modal.cycles_hz - r_um.modal.cycles_hz) / r_um.modal.cycles_hz))
    assert rel_diff < 1e-9 and r_si.read.sturm_verified and r_um.read.sturm_verified

    conm2s = [
        s.Conm2(201, 1, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
        s.Conm2(202, 2, 5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
    ]
    m_mpc = make_beam(
        n_elem=1, rho=0.0, conm2s=conm2s,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        mpcs=[s.MPCEquation([(2, 1, 1e-9), (2, 2, 1e-9)])],
    )
    r_mpc = s.run_sol103(m_mpc)
    assert len(r_mpc.modal.cycles_hz) == 5 and r_mpc.read.sturm_verified


def test_r3_h2_arpack_shift_placement_and_automatic_fallback(monkeypatch):
    """
    Audit Review: Round 3 — H2 (HIGH), Reproducers r3.py & r4.py
    Location: sol103_beam.py `step8_read_eigensolver`
    Bug: `sigma = -1e-3 * tr(K)/tr(M)` placed the shift 5 orders of magnitude away from lambda_1
         on lumped-mass cantilevers (returning frequencies 4.2x too high with residual 2.6e-3) and
         missed 2 of 6 rigid-body modes on a 10 m 40-element free-free beam (`nd=10`), while
         still publishing the `MISMATCH` results instead of falling back to dense `eigh`.
    Expected: Both cases return exact modes (`rel_err < 1e-8`, `sturm_verified=True`), and any
              ARPACK failure automatically falls back to LAPACK `eigh`.
    """
    # 1) MEMS cantilever in um units, lumped mass, nd=3 vs full dense reference
    m_lump_nd = make_beam(
        n_elem=20, L=200.0, b=20.0, h=2.0, E=1.7e5, nu=0.28, rho=2.329e-15,
        spcs=[(1, (1, 2, 3, 4, 5, 6))], coupmass=-1, eigrl=s.EigrlCard(nd=3),
    )
    m_lump_ref = make_beam(
        n_elem=20, L=200.0, b=20.0, h=2.0, E=1.7e5, nu=0.28, rho=2.329e-15,
        spcs=[(1, (1, 2, 3, 4, 5, 6))], coupmass=-1, eigrl=s.EigrlCard(nd=None),
    )
    r_nd = s.run_sol103(m_lump_nd)
    r_ref = s.run_sol103(m_lump_ref)
    rel_err = float(np.max(np.abs(r_nd.modal.cycles_hz - r_ref.modal.cycles_hz[:3]) / r_ref.modal.cycles_hz[:3]))
    assert rel_err < 1e-8 and r_nd.read.sturm_verified

    # 2) 10 m, 40-element free-free beam, nd=10 captures all 6 rigid-body modes
    m_ff40 = make_beam(
        n_elem=40, L=10.0, b=0.1, h=0.05, E=2.1e11, nu=0.3, rho=7850.0,
        coupmass=1, eigrl=s.EigrlCard(nd=10),
    )
    r_ff40 = s.run_sol103(m_ff40)
    assert int(np.sum(r_ff40.read.is_rigid_body)) == 6 and r_ff40.read.sturm_verified

    # 3) Simulated ARPACK failure triggers automatic fallback
    m_sab = make_beam(n_elem=12, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1, eigrl=s.EigrlCard(nd=10))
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
    r_sab = s.run_sol103(m_sab)
    assert r_sab.read.sturm_verified and "ARPACK fallback" in r_sab.read.solver_used


def test_r3_h3_sturm_strict_negative_inertia_tilted_slender_sweep():
    """
    Audit Review: Round 3 — H3 (HIGH), Reproducers r4.py & r5.py
    Location: sol103_beam.py `sturm_count_ldl` & `step8_read_eigensolver`
    Bug: `d_eigs < -1e-12 * d_scale` treated small negative bending pivots on tilted slender beams
         as zero, undercounting eigenvalues (e.g. 9 vs 10 on a 10 m beam along (1,1,1), and 24/810
         false MISMATCHes in sweep).
    Expected: Strict `d < 0` count + midpoint upper shift yields 0 false MISMATCHes across tilted
              and multi-scale beams.
    """
    m_tilt = make_beam(
        n_elem=20, L=10.0, b=0.05, h=0.02, E=2.1e11, nu=0.3, rho=7850.0,
        axis=(1.0, 1.0, 1.0), v=(-1.0, 1.0, 0.0), coupmass=1, eigrl=s.EigrlCard(nd=10),
    )
    r_tilt = s.run_sol103(m_tilt)
    assert r_tilt.read.sturm_verified

    for L in (1e-3, 1.0, 10.0, 100.0):
        for axis, v in (((1, 0, 0), (0, 1, 0)), ((1, 1, 1), (-1, 1, 0))):
            for nd in (None, 3, 8):
                mod = make_beam(
                    n_elem=10, L=L, b=0.02 * L, h=0.008 * L, axis=axis, v=v,
                    spcs=[(1, (1, 2, 3, 4, 5, 6))], coupmass=1, eigrl=s.EigrlCard(nd=nd),
                )
                res = s.run_sol103(mod)
                assert res.read.sturm_verified, f"False MISMATCH for L={L}, axis={axis}, nd={nd}: {res.read.sturm_status}"


def test_r3_m3_consistent_mass_meffmass_sum_rule_and_doc():
    """
    Audit Review: Round 3 — M3 (MEDIUM), Reproducer r10.py
    Location: NASTRAN_SOL103_REVIEW.md & server.py Step 11
    Bug: Documented MEFFMASS sum rule `diag(D_f^T M_ff D_f)` omitted the consistent-mass support
         coupling term `M_fs D_s`, making the formula ~5.8% off for `COUPMASS=+1` with SPCs.
    Expected: Actual MEFFMASS sum matches `diag((M_ff D_f + M_fs D_s)^T M_ff^{-1} (M_ff D_f + M_fs D_s))`
              to machine precision, and `NASTRAN_SOL103_REVIEW.md` documents this exact formula.
    """
    m_c = make_beam(
        n_elem=4, L=1.0, b=0.04, h=0.02, rho=7850.0, coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
    )
    r_c = s.run_sol103(m_c)
    f_idx, s_idx = r_c.sce.f_global, r_c.sce.s_global
    M_ff = r_c.M_gg[np.ix_(f_idx, f_idx)]
    M_fs = r_c.M_gg[np.ix_(f_idx, s_idx)]
    D_f, D_s = r_c.gpwg.D_g[f_idx, :], r_c.gpwg.D_g[s_idx, :]
    rhs = M_ff @ D_f + M_fs @ D_s
    exact_sum = np.diag(rhs.T @ la.solve(M_ff, rhs, assume_a="pos"))
    actual_sum = np.sum(r_c.sdr2.effective_mass, axis=0)
    assert np.allclose(actual_sum, exact_sum, rtol=1e-12, atol=1e-12)

    md = Path("docs/NASTRAN_SOL103_REVIEW.md").read_text(encoding="utf-8")
    assert "M_{fs} D_s" in md


def test_r3_m4_wtmass_gpwg_units_and_meffmass_fraction():
    """
    Audit Review: Round 3 — M4 (MEDIUM), Reproducer r7.py (F)
    Location: server.py Step 3 & Step 11; sol103_beam.py `step12_format_f06_output`
    Bug: With `WTMASS = 1/386.09`, Step 3 hardcoded `"kg"` on GPWG total weight (10.0) while
         Step 11 only displayed raw mass-unit MEFFMASS (0.0259), looking like 0.26% captured.
    Expected: Step 3 switches unit to `"input units"` when `WTMASS != 1`, and both `.f06` and
              Step 11 report `100.0%` dimensionless MEFFMASS fraction on free-free models.
    """
    cfg = _preset("case1_free_free")
    cfg["params"]["wtmass"] = 1.0 / 386.09
    req = srv.SolveRequest(**cfg)
    m, bv, hv = srv.build_nastran_model(req)
    res = s.run_sol103(m)
    _, payload = srv.assemble_educational_payload(req, res, bv, hv)
    step3 = [st for st in payload["steps"] if st["step"] == 3][0]
    gpwg_metric = [mt for mt in step3["metrics"] if "GPWG" in mt["label"]][0]
    step11 = [st for st in payload["steps"] if st["step"] == 11][0]
    frac_metric = [mt for mt in step11["metrics"] if "Fraction" in mt["label"]][0]

    assert gpwg_metric["unit"] == "input units"
    assert "100.0% / 100.0% / 100.0%" in frac_metric["value"]


def test_r3_m5_m6_m7_frontend_and_stale_html_cleanup():
    """
    Audit Review: Round 3 — M5, M6, M7 (MEDIUM)
    Locations: web/js/viewer3d.js, NASTRAN_SOL103_REVIEW.html, web/js/matrixInspector.js
    Bugs: (M5) `viewer3d.js` ignored `bar.v` cross-section orientation and hardcoded `far = 100`
               clipping beams longer than ~56 m;
          (M6) Stale `NASTRAN_SOL103_REVIEW.html` contained superseded math claims;
          (M7) `matrixInspector.js` lacked `resp.ok` checks and hung on evicted HTTP 404 runs.
    Expected: Stale HTML file is absent; `viewer3d.js` defines `_barFrame` and dynamic `camera.far`;
              `matrixInspector.js` checks `!resp.ok` before caching or destructuring responses.
    """
    assert not Path("NASTRAN_SOL103_REVIEW.html").exists(), "Stale HTML export still present!"

    viewer_js = Path("web/js/viewer3d.js").read_text(encoding="utf-8")
    assert "_barFrame(" in viewer_js and "this.camera.far = Math.max(" in viewer_js

    inspector_js = Path("web/js/matrixInspector.js").read_text(encoding="utf-8")
    assert inspector_js.count("if (!resp.ok)") >= 2


def test_r3_l2_extreme_scale_no_modes_dropped_by_mass_rank_cutoff():
    """
    Audit Review: Round 3 — L2 (LOW)
    Location: sol103_beam.py `step8_read_eigensolver`
    Reproducer: `E = 1e30`, `rho = 1e-30`, `nd = 14` on a 12-element free-free beam.
    Bug: Unscaled `m_eigs` and `|thetas| > 1e-13 * max|thetas|` silently dropped 2 valid modes
         (returning 12 instead of 14 while still reporting VERIFIED).
    Expected: Returns all 14 requested modes with `sturm_verified=True`.
    """
    m_ext = make_beam(
        n_elem=12, L=1.0, b=0.04, h=0.02, E=1e30, nu=0.3, rho=1e-30,
        coupmass=1, eigrl=s.EigrlCard(nd=14),
    )
    r_ext = s.run_sol103(m_ext)
    assert len(r_ext.modal.cycles_hz) == 14 and r_ext.read.sturm_verified
