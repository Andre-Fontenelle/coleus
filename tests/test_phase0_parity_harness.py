"""Phase 0 parity harness & `_nastran_rs` abi3 / rust-numpy ABI verification tests."""
from __future__ import annotations

import numpy as np
import pytest

import sol103_beam as s
from tests._helpers import make_beam
from tests.parity import (
    Sol103Backend,
    Sol103ResultView,
    max_principal_angle_rad,
    normalize_sturm_status,
)


@pytest.mark.parity
def test_phase0_result_view_contract_cantilever(solver_backend: Sol103Backend) -> None:
    """Verify the shared `Sol103ResultView` protocol on a grounded cantilever beam."""
    model = make_beam(
        n_elem=8,
        L=1.0,
        b=0.04,
        h=0.02,
        rho=7850.0,
        coupmass=1,
        spcs=[(1, (1, 2, 3, 4, 5, 6))],
        eigrl=s.EigrlCard(nd=6),
    )
    view = solver_backend.solve(model)
    assert isinstance(view, Sol103ResultView)
    assert len(view.eigenvalues) == 6
    assert len(view.frequencies_hz) == 6
    assert view.phi_g.shape == (9 * 6, 6)
    assert not np.any(view.is_rigid_body)
    assert not np.any(view.is_negative_eig)
    assert view.sturm_status in ("VERIFIED", "LOWER_CERTIFIED")
    assert np.allclose(view.gen_mass, 1.0, rtol=1e-10, atol=1e-10)
    assert view.max_m_ortho_err < 1e-10
    assert float(np.max(view.residuals)) < 1e-10
    assert view.total_mass_input_units == pytest.approx(7850.0 * 0.04 * 0.02 * 1.0, rel=1e-10)


@pytest.mark.parity
def test_phase0_result_view_contract_free_free_6_rb_modes(solver_backend: Sol103Backend) -> None:
    """Verify 6 rigid-body mode classification & degenerate subspace angle utility."""
    model = make_beam(
        n_elem=6,
        L=1.5,
        b=0.03,
        h=0.03,
        rho=7850.0,
        coupmass=1,
        eigrl=s.EigrlCard(nd=10),
    )
    view = solver_backend.solve(model)
    assert int(np.sum(view.is_rigid_body)) == 6
    assert view.is_rigid_body[:6].all()
    assert not view.is_rigid_body[6:].any()
    assert view.sturm_status in ("VERIFIED", "LOWER_CERTIFIED")
    # Degenerate bending pair (modes 7 & 8) subspace angle with itself is ~0
    angle = max_principal_angle_rad(view.phi_g[:, 6:8], view.phi_g[:, 6:8])
    assert angle < 1e-7


@pytest.mark.parity
def test_phase0_sturm_status_vocabulary() -> None:
    """Verify canonical Sturm status normalization includes LOWER_CERTIFIED."""
    assert normalize_sturm_status("VERIFIED", True) == "VERIFIED"
    assert normalize_sturm_status("LOWER_CERTIFIED", True) == "LOWER_CERTIFIED"
    assert normalize_sturm_status("UNCERTIFIED", False) == "UNCERTIFIED"
    assert normalize_sturm_status("VERIFIED (6/6 modes)", True) == "VERIFIED"
    assert normalize_sturm_status("FAILED (mismatch)", False) == "UNCERTIFIED"


@pytest.mark.rust_only
def test_phase0_rust_extension_abi3_and_numpy_roundtrip() -> None:
    """Verify `_nastran_rs` compiled with `abi3-py310` and `rust-numpy` 0.30.0."""
    _nastran_rs = pytest.importorskip("_nastran_rs")

    info = _nastran_rs.backend_info()
    assert info["name"] == "_nastran_rs"
    assert info["abi"] == "abi3-py310"
    assert info["faer_version"] == "0.24.4"
    assert info["free_threaded_supported"] is False

    x = np.arange(12, dtype=np.float64).reshape(4, 3)
    y = _nastran_rs.verify_numpy_abi3(x, 2.5)
    assert y.dtype == np.float64
    assert y.shape == (4, 3)
    np.testing.assert_allclose(y, 2.5 * x)


@pytest.mark.rust_only
def test_phase0_rust_extension_spd_solve_smoke() -> None:
    """Verify multi-RHS SPD solve through `_nastran_rs` (faer + py.detach + rust-numpy)."""
    _nastran_rs = pytest.importorskip("_nastran_rs")
    info = _nastran_rs.backend_info()

    # 1D tridiagonal SPD matrix (n=20) stored in lower-triangular CSC
    n = 20
    col_ptr = [0]
    row_idx = []
    values = []
    dense = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        row_idx.append(j)
        values.append(4.0)
        dense[j, j] = 4.0
        if j + 1 < n:
            row_idx.append(j + 1)
            values.append(-1.0)
            dense[j + 1, j] = -1.0
            dense[j, j + 1] = -1.0
        col_ptr.append(len(row_idx))

    rng = np.random.default_rng(103)
    rhs = rng.standard_normal((n, 7))
    expected = np.linalg.solve(dense, rhs)

    orderings = ["amd", "nd", "identity"]
    if info["metis_enabled"]:
        orderings.append("metis")

    for ord_name in orderings:
        sol = _nastran_rs.solve_spd_smoke(
            n,
            np.asarray(col_ptr, dtype=np.uint32),
            np.asarray(row_idx, dtype=np.uint32),
            np.asarray(values, dtype=np.float64),
            rhs,
            ordering=ord_name,
        )
        assert sol.shape == (n, 7)
        np.testing.assert_allclose(sol, expected, rtol=1e-12, atol=1e-12)
