"""Python side of finding 1 in `docs/msc_sol103_comparison.md` (Critical, not an audit finding).

The Rust test, with the full record, is `msc_c1_rounding_level_mass_does_not_hide_the_modes` in
`rust/crates/nastran-cli/tests/audit2_regressions.rs`.
"""
import numpy as np
import pytest

import sol103_beam as s
from tests._helpers import make_beam


@pytest.mark.parametrize("v2", [None, 900.0])
@pytest.mark.parametrize("inertia", [1e-20, 1.64e-27, 1e-32])
def test_rounding_level_mass_does_not_hide_the_modes(inertia, v2):
    """
    Location: sol103_beam.py `step8_read_eigensolver` (starting shift and `_solve_dense`).
    Defect: the shift had a floor of 1e-15 * max(K_ii / M_ii), and eigh(K, M) divides by the mass.
    Consequence: 80 Hz to 1596 Hz instead of 16.7 Hz, with the Sturm check reporting MISMATCH.
    Expected: the frequencies of the same beam without the rotational masses of one grid.
    """
    model = make_beam(n_elem=20)
    uset = s.step1_process_input_and_uset(model)
    k_gg, m_gg, _ = s.step3_assemble_global_and_gpwg(model, uset, s.step2_generate_element_matrices(model, uset))
    k, m = k_gg[6:, 6:], m_gg[6:, 6:].copy()  # grid 1 clamped
    rot = np.arange(63, 66)

    def solve(mass):
        m[rot, :] = m[:, rot] = 0.0
        m[rot, rot] = mass
        res = s.step8_read_eigensolver(k, m, s.EigrlCard(1, nd=9, v2=v2))
        assert res.sturm_verified, res.sturm_status
        return np.sqrt(res.eigenvalues) / (2.0 * np.pi)

    np.testing.assert_allclose(solve(inertia), solve(0.0), rtol=1e-6)
