"""Python side of audit 2 findings C-5 and C-6 (`reviews/RUST_SOL103_AUDIT_ROUND2.md`, both High).

The Rust tests, with the full record, are `audit2_c05_*` and `audit2_c06_*` in
`rust/crates/nastran-cli/tests/audit2_regressions.rs`. Both solvers use the same check.
"""
import pytest

import sol103_beam as s
from tests._helpers import make_beam


def _rbmg(n_elem: int, comps: tuple = (1, 2, 3, 4, 5, 6), axis=(1.0, 0.0, 0.0)) -> s.RBMGData:
    """Step 7 for a free steel beam, 1000 x 2 x 1 mm, in N, mm and t, with SUPORT at grid 1."""
    model = make_beam(n_elem=n_elem, L=1000.0, b=2.0, h=1.0, E=2.1e5, rho=7.85e-9, axis=axis,
                      v=(0.0, 1.0, 0.3), suports=[(1, comps)])
    uset = s.step1_process_input_and_uset(model)
    k_gg, m_gg, _ = s.step3_assemble_global_and_gpwg(model, uset, s.step2_generate_element_matrices(model, uset))
    mce = s.step4_eliminate_mpcs(model, uset, k_gg, m_gg)
    sce = s.step5_gpsp_and_eliminate_spcs(model, uset, mce.K_nn, mce.M_nn)
    return s.step7_rigid_body_support(uset, s.step6_guyan_reduction(uset, sce))


def test_audit2_c06_free_beam_in_mm_passes_the_suport_check():
    """
    Location: sol103_beam.py `step7_rigid_body_support` (epsilon check).
    Defect: max |X| / max K_rr mixed forces and moments, so round-off grew with the lever arm.
    Consequence: FAIL ("grounded") in mm; the same beam in metres passed.
    Expected: PASS; an unsupported beam has six stress-free motions in any units.
    """
    res = _rbmg(200)
    assert res.passed, res.status_msg


def test_audit2_c05_fine_mesh_is_not_singular():
    """
    Location: sol103_beam.py `step7_rigid_body_support` (K_ll singularity check).
    Defect: a fixed limit of 1e-11, while the conditioning of K_ll falls as n^-4.
    Consequence: a fatal error that blamed a correct SUPORT card.
    Expected: accepted, because one fully supported grid holds a connected body. Leaving a
    rotation free is still fatal.
    """
    oblique = (0.6, 0.5, 0.6)
    assert _rbmg(200, axis=oblique).passed
    with pytest.raises(ValueError, match="K_ll is singular"):
        _rbmg(200, (1, 2, 3, 4, 5), oblique)
