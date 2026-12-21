"""Shared backend-neutral SOL 103 result contract (`Sol103ResultView`) and parity
comparison utilities used across the Python reference oracle and Rust core solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

import sol103_beam as s

SturmStatus = Literal["VERIFIED", "LOWER_CERTIFIED", "UNCERTIFIED"]


def normalize_sturm_status(raw_status: str, verified: bool) -> SturmStatus:
    """Map Python's human-readable `ReadResult.sturm_status` or Rust's canonical
    enum string onto the shared 3-state certification vocabulary.
    """
    upper = raw_status.upper()
    if upper in ("VERIFIED", "LOWER_CERTIFIED", "UNCERTIFIED"):
        return upper  # type: ignore[return-value]
    if "LOWER_CERTIFIED" in upper:
        return "LOWER_CERTIFIED"
    if verified and ("VERIFIED" in upper or "EXACT" in upper):
        return "VERIFIED"
    return "UNCERTIFIED"


@runtime_checkable
class Sol103ResultView(Protocol):
    """Minimal shared read-only contract exposed by every SOL 103 backend."""

    @property
    def backend_name(self) -> str: ...

    @property
    def eigenvalues(self) -> np.ndarray:
        """1D float64 array of eigenvalues lambda_i = omega_i^2 (sorted ascending)."""
        ...

    @property
    def frequencies_hz(self) -> np.ndarray:
        """1D float64 array of natural frequencies f_i in Hz."""
        ...

    @property
    def phi_g(self) -> np.ndarray:
        """2D float64 array of g-set mode shapes, shape (n_g_dofs, n_modes)."""
        ...

    @property
    def is_rigid_body(self) -> np.ndarray:
        """1D bool mask classifying rigid-body modes."""
        ...

    @property
    def is_negative_eig(self) -> np.ndarray:
        """1D bool mask classifying genuinely negative non-RB eigenvalues."""
        ...

    @property
    def residuals(self) -> np.ndarray:
        """1D float64 backward-error eigenpair residuals."""
        ...

    @property
    def gen_mass(self) -> np.ndarray:
        """1D float64 generalized masses phi^T M phi."""
        ...

    @property
    def gen_stiff(self) -> np.ndarray:
        """1D float64 generalized stiffnesses phi^T K phi."""
        ...

    @property
    def max_m_ortho_err(self) -> float:
        """Maximum off-diagonal M-orthogonality error."""
        ...

    @property
    def sturm_status(self) -> SturmStatus:
        """Canonical Sturm certification status: VERIFIED | LOWER_CERTIFIED | UNCERTIFIED."""
        ...

    @property
    def total_mass_input_units(self) -> float:
        """GPWG total weight/mass in input units (with PARAM,WTMASS divided out)."""
        ...

    @property
    def effective_mass(self) -> np.ndarray:
        """2D float64 MEFFMASS table of shape (n_modes, 6) in WTMASS-scaled mass units."""
        ...

    @property
    def autospc_dofs(self) -> Sequence[tuple[int, int, float]]:
        """List of (gid, comp, stiffness_ratio) entries flagged by GPSP."""
        ...


@dataclass(frozen=True)
class PythonSol103ResultView:
    """Adapter presenting `sol103_beam.Sol103Result` through `Sol103ResultView`."""

    raw: s.Sol103Result

    @property
    def backend_name(self) -> str:
        return "python"

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.asarray(self.raw.read.eigenvalues, dtype=np.float64)

    @property
    def frequencies_hz(self) -> np.ndarray:
        return np.asarray(self.raw.modal.cycles_hz, dtype=np.float64)

    @property
    def phi_g(self) -> np.ndarray:
        return np.asarray(self.raw.sdr1.phi_g, dtype=np.float64)

    @property
    def is_rigid_body(self) -> np.ndarray:
        return np.asarray(self.raw.read.is_rigid_body, dtype=bool)

    @property
    def is_negative_eig(self) -> np.ndarray:
        return np.asarray(self.raw.read.is_negative_eig, dtype=bool)

    @property
    def residuals(self) -> np.ndarray:
        return np.asarray(self.raw.read.residuals, dtype=np.float64)

    @property
    def gen_mass(self) -> np.ndarray:
        return np.asarray(self.raw.modal.gen_mass, dtype=np.float64)

    @property
    def gen_stiff(self) -> np.ndarray:
        return np.asarray(self.raw.modal.gen_stiff, dtype=np.float64)

    @property
    def max_m_ortho_err(self) -> float:
        return float(self.raw.modal.max_m_ortho_err)

    @property
    def sturm_status(self) -> SturmStatus:
        return normalize_sturm_status(
            self.raw.read.sturm_status,
            bool(self.raw.read.sturm_verified),
        )

    @property
    def total_mass_input_units(self) -> float:
        return float(self.raw.gpwg.total_mass)

    @property
    def effective_mass(self) -> np.ndarray:
        return np.asarray(self.raw.sdr2.effective_mass, dtype=np.float64)

    @property
    def autospc_dofs(self) -> Sequence[tuple[int, int, float]]:
        return tuple(self.raw.sce.autospc_dofs)


class Sol103Backend(Protocol):
    """Backend driver interface for parametrized parity tests."""

    name: str

    def solve(self, model: s.NastranModel) -> Sol103ResultView: ...


class PythonSol103Backend:
    name = "python"

    def solve(self, model: s.NastranModel) -> Sol103ResultView:
        return PythonSol103ResultView(s.run_sol103(model))


class RustSol103Backend:
    """Adapter wired to the compiled Rust `_nastran_rs.run_sol103` extension."""

    name = "rust"

    def __init__(self, *, dense_threshold: int = 500) -> None:
        self.dense_threshold = dense_threshold

    def solve(self, model: s.NastranModel) -> Sol103ResultView:
        import pytest

        try:
            import _nastran_rs  # type: ignore[import-not-found]
        except ImportError as exc:
            pytest.skip(f"_nastran_rs extension not installed: {exc}")

        return _nastran_rs.run_sol103(model, dense_threshold=self.dense_threshold)


def max_principal_angle_rad(
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    mass_matrix: Optional[np.ndarray] = None,
) -> float:
    """Compute the largest principal angle (radians) between subspaces `span(phi_a)`
    and `span(phi_b)` (under Euclidean or `M`-inner product for degenerate clusters).
    """
    a = np.asarray(phi_a, dtype=np.float64)
    b = np.asarray(phi_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if mass_matrix is not None:
        eigvals, eigvecs = np.linalg.eigh(mass_matrix)
        eigvals = np.maximum(eigvals, 0.0)
        m_half = eigvecs @ (np.sqrt(eigvals)[:, None] * eigvecs.T)
        a = m_half @ a
        b = m_half @ b
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    svals = np.linalg.svd(qa.T @ qb, compute_uv=False)
    cos_min = float(np.clip(np.min(svals), -1.0, 1.0))
    return float(np.arccos(cos_min))
