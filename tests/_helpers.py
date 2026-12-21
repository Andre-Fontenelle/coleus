"""Shared model-construction helpers for SOL 103 pytest regression suites."""
import numpy as np
import sol103_beam as s


def make_beam(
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
    wtmass: float = 1.0,
    autospc: bool = True,
    epzero: float = 1e-8,
    grdpnt: int = 0,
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
        title="SOL 103 Regression Test",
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
        wtmass=wtmass,
        autospc=autospc,
        epzero=epzero,
        grdpnt=grdpnt,
    )
