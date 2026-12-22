#!/usr/bin/env python3
"""
Interactive NASTRAN SOL 103 Educational Web Application — FastAPI Backend
=========================================================================

Wraps the NumPy/SciPy 12-step SOL 103 solver in `sol103_beam.py`, caches every
intermediate matrix in memory per run for large-matrix-aware sliced/heatmap
inspection, and serves the interactive Three.js + HTML5 frontend from `web/`.

Backends (`SolveRequest.backend`):
  * "python" (default): the NumPy/SciPy reference in `sol103_beam.py`, educational payload.
  * "rust": the compiled `_nastran_rs` core. Every Rust solve is serialized through ONE
    worker lock (`RUST_SOLVE_LOCK`); each solve owns its own per-call rayon pool, so no
    `threadpoolctl` juggling is needed. Models with <= 500 g-set DOFs run in Diagnostic mode
    (Rust eigen-solution + the `sol103_beam.py` intermediate-matrix inspector, cross-checked);
    larger models run in Production mode, whose mesh and mode shapes are served only as
    packed little-endian Float32Array/Uint32Array streams (never through `.tolist()` JSON).
  * `/api/rust/jobs`: asynchronous BDF solves with phase-boundary progress + cancellation.

Launch with:
    .venv/bin/python server.py
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

import numpy as np
import scipy.linalg as la
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from pydantic import BaseModel, ConfigDict, Field, model_validator
import math
import uvicorn

import sol103_beam as sol

try:  # optional compiled Rust core (maturin develop)
    import _nastran_rs  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised only without the extension
    _nastran_rs = None

RUST_AVAILABLE = _nastran_rs is not None
#: g-set size up to which Rust requests default to Diagnostic (educational) mode.
DIAGNOSTIC_MAX_DOFS = 500
#: Python educational backend element limit (UI maximum).
PYTHON_MAX_ELEMENTS = 40

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / "web"

app = FastAPI(title="NASTRAN SOL 103 Interactive Educational Explorer")


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, Exception):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _sanitize_for_json(exc.errors())})


# =============================================================================
# REQUEST SCHEMAS (Exposes ALL Configurable Parameters from sol103_beam.py)
# =============================================================================

class MassConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    m: float = Field(5.0, ge=0.0, le=1e30)
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    Ixx: float = Field(0.05, ge=0.0, le=1e30)
    Iyy: float = Field(0.04, ge=0.0, le=1e30)
    Izz: float = Field(0.03, ge=0.0, le=1e30)
    Iyx: float = Field(0.0, ge=-1e30, le=1e30)
    Izx: float = Field(0.0, ge=-1e30, le=1e30)
    Izy: float = Field(0.0, ge=-1e30, le=1e30)

    @model_validator(mode="after")
    def _validate_inertia_psd(self) -> "MassConfig":
        I_cg = np.array(
            [
                [self.Ixx, -self.Iyx, -self.Izx],
                [-self.Iyx, self.Iyy, -self.Izy],
                [-self.Izx, -self.Izy, self.Izz],
            ],
            dtype=float,
        )
        eigs = la.eigvalsh(I_cg)
        scale = max(float(np.max(np.abs(eigs))), 1.0)
        if float(np.min(eigs)) < -1e-12 * scale:
            raise ValueError(
                f"CONM2 inertia tensor is not positive semi-definite (min eigenvalue = {float(np.min(eigs)):.3e})."
            )
        return self


class MaterialConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    E: float = Field(2.1e11, gt=0.0, le=1e30)
    nu: float = Field(0.30, gt=-1.0, lt=0.5)
    rho: float = Field(0.0, ge=0.0, le=1e30)


class DofSelection(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    gid: int
    comps: List[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_comps(self) -> "DofSelection":
        bad = [c for c in self.comps if c < 1 or c > 6]
        if bad:
            raise ValueError(f"Invalid DOF component(s) {bad} on grid {self.gid}; must be in 1..6.")
        return self


class MPCTermConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    gid: int
    comp: int = Field(..., ge=1, le=6)
    coeff: float = Field(..., ge=-1e30, le=1e30)


class MPCEquationConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    terms: List[MPCTermConfig] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_dependent_coeff(self) -> "MPCEquationConfig":
        if abs(self.terms[0].coeff) == 0.0:
            raise ValueError(
                f"MPC dependent term (first term, grid {self.terms[0].gid} comp {self.terms[0].comp}) "
                f"must have a non-zero coefficient."
            )
        return self


class EigrlConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    v1: Optional[float] = Field(None, ge=-1e12, le=1e12)
    v2: Optional[float] = Field(None, ge=-1e12, le=1e12)
    nd: Optional[int] = Field(12, ge=1, le=1000)
    norm: Literal["MASS", "MAX"] = "MASS"

    @model_validator(mode="after")
    def _validate_bounds(self) -> "EigrlConfig":
        if self.v1 is not None and self.v2 is not None and self.v1 >= self.v2:
            raise ValueError(f"EIGRL V1 ({self.v1}) must be strictly less than V2 ({self.v2}).")
        return self


class ParamConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    coupmass: Literal[-1, 1] = -1
    wtmass: float = Field(1.0, gt=0.0, le=1e30)
    autospc: bool = True
    epzero: float = Field(1e-8, gt=0.0, lt=1.0)
    grdpnt: int = 0


class SolveRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    title: str = "Custom SOL 103 Beam Model"
    length: float = Field(1.0, ge=1e-12, le=1e12)
    num_elements: int = Field(1, ge=1, le=20000)
    section_mode: Literal["rect", "custom"] = "rect"
    width_b: float = Field(0.04, gt=0.0, le=1e8)
    height_h: float = Field(0.02, gt=0.0, le=1e8)
    A: float = Field(8.0e-4, gt=0.0, le=1e16)
    Iz: float = Field(1.0666666667e-7, gt=0.0, le=1e30)
    Iy: float = Field(2.6666666667e-8, gt=0.0, le=1e30)
    J: float = Field(7.3241666667e-8, gt=0.0, le=1e30)
    orientation: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    material: MaterialConfig = Field(default_factory=MaterialConfig)
    mass_start: MassConfig = Field(default_factory=MassConfig)
    mass_end: MassConfig = Field(default_factory=MassConfig)
    spcs: List[DofSelection] = Field(default_factory=list)
    mpcs: List[MPCEquationConfig] = Field(default_factory=list)
    omits: List[DofSelection] = Field(default_factory=list)
    omit_interior_rotations: bool = False
    suports: List[DofSelection] = Field(default_factory=list)
    eigrl: EigrlConfig = Field(default_factory=EigrlConfig)
    params: ParamConfig = Field(default_factory=ParamConfig)
    backend: Literal["python", "rust"] = "python"
    #: Rust only: "auto" -> Diagnostic if n_g <= 500 else Production.
    solve_mode: Literal["auto", "diagnostic", "production"] = "auto"
    #: Rust only: a-set size up to which the dense eigensolver is used (0 forces sparse).
    dense_threshold: int = Field(500, ge=0, le=10_000_000)

    @property
    def n_g_dofs(self) -> int:
        return 6 * (self.num_elements + 1)

    def resolved_mode(self) -> str:
        if self.backend == "python":
            return "diagnostic"
        if self.solve_mode == "auto":
            return "diagnostic" if self.n_g_dofs <= DIAGNOSTIC_MAX_DOFS else "production"
        return self.solve_mode

    @model_validator(mode="after")
    def _validate_topology_and_refs(self) -> "SolveRequest":
        if self.backend == "python" and self.num_elements > PYTHON_MAX_ELEMENTS:
            raise ValueError(
                f"The Python educational backend supports at most {PYTHON_MAX_ELEMENTS} elements; "
                f"use backend='rust' for larger models."
            )
        if self.backend == "rust" and self.solve_mode == "diagnostic" and self.n_g_dofs > DIAGNOSTIC_MAX_DOFS:
            raise ValueError(
                f"Diagnostic mode is limited to <= {DIAGNOSTIC_MAX_DOFS} g-set DOFs "
                f"(this model has {self.n_g_dofs}); use solve_mode='production'."
            )
        end_gid = self.num_elements + 1
        valid_gids = set(range(1, end_gid + 1))

        # Orientation vector must not be zero or collinear with beam axis (1, 0, 0) (scale-invariant)
        v = np.asarray(self.orientation, dtype=float)
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 0.0 or float(np.linalg.norm(np.cross(np.array([1.0, 0.0, 0.0]), v))) <= 1e-6 * v_norm:
            raise ValueError("CBAR orientation vector v is zero or collinear with the beam X-axis.")

        def check_gid(gid: int, context: str) -> int:
            resolved = end_gid if gid == -1 else gid
            if resolved not in valid_gids:
                raise ValueError(
                    f"Invalid Grid ID {gid} in {context}; valid grid IDs for {self.num_elements} element(s) are 1..{end_gid} (or -1 for end grid)."
                )
            return resolved

        for item in self.spcs:
            check_gid(item.gid, "SPC")
        for item in self.omits:
            check_gid(item.gid, "OMIT")
        for item in self.suports:
            check_gid(item.gid, "SUPORT")
        for eq_idx, eq in enumerate(self.mpcs):
            seen = set()
            for t in eq.terms:
                rgid = check_gid(t.gid, f"MPC #{eq_idx + 1}")
                if (rgid, t.comp) in seen:
                    raise ValueError(
                        f"MPC #{eq_idx + 1} references Grid {rgid} comp {t.comp} more than once."
                    )
                seen.add((rgid, t.comp))

        if self.params.grdpnt not in (-1, 0) and self.params.grdpnt not in valid_gids:
            raise ValueError(
                f"Invalid PARAM,GRDPNT={self.params.grdpnt}; must be 0 (origin), -1 (off), or a valid grid ID 1..{end_gid}."
            )
        return self


# =============================================================================
# IN-MEMORY MATRIX REGISTRY (Supports Large-Matrix Slicing & Heatmaps)
# =============================================================================

class StoredMatrix:
    def __init__(
        self,
        matrix_id: str,
        name: str,
        step: int,
        module: str,
        row_set: str,
        col_set: str,
        row_labels: List[str],
        col_labels: List[str],
        description: str,
        formula: str,
        data: np.ndarray,
    ) -> None:
        self.id = matrix_id
        self.name = name
        self.step = step
        self.module = module
        self.row_set = row_set
        self.col_set = col_set
        self.row_labels = row_labels
        self.col_labels = col_labels
        self.description = description
        self.formula = formula
        self.data = np.atleast_2d(np.asarray(data, dtype=float)) if data.size > 0 else np.asarray(data, dtype=float).reshape(
            len(row_labels), len(col_labels)
        )

    def metadata(self) -> Dict[str, Any]:
        arr = self.data
        rows, cols = arr.shape
        total = rows * cols
        if total > 0:
            max_abs = float(np.max(np.abs(arr)))
            tol = max(1e-12 * max_abs, 1e-15)
            nnz = int(np.sum(np.abs(arr) > tol))
            frob = float(la.norm(arr, "fro"))
            is_sym = bool(rows == cols and np.allclose(arr, arr.T, rtol=1e-10, atol=max(1e-12 * max_abs, 1e-14)))
            sparsity_pct = 100.0 * (1.0 - nnz / total)
        else:
            max_abs = 0.0
            nnz = 0
            frob = 0.0
            is_sym = False
            sparsity_pct = 100.0
        return {
            "id": self.id,
            "name": self.name,
            "step": self.step,
            "module": self.module,
            "row_set": self.row_set,
            "col_set": self.col_set,
            "shape": [rows, cols],
            "nnz": nnz,
            "sparsity_pct": round(sparsity_pct, 2),
            "frob_norm": frob,
            "max_abs": max_abs,
            "is_symmetric": is_sym,
            "description": self.description,
            "formula": self.formula,
        }


RUN_CACHE: "OrderedDict[str, Dict[str, StoredMatrix]]" = OrderedDict()
MAX_CACHED_RUNS = 10


def _cache_run(run_id: str, matrices: Dict[str, StoredMatrix]) -> None:
    RUN_CACHE[run_id] = matrices
    RUN_CACHE.move_to_end(run_id)
    while len(RUN_CACHE) > MAX_CACHED_RUNS:
        RUN_CACHE.popitem(last=False)


# =============================================================================
# MODEL BUILDER & ANALYTICAL REFERENCE COMPUTATION
# =============================================================================

def _resolve_gid(gid: int, end_gid: int) -> int:
    """Allow gid == -1 to refer conveniently to the end grid of a multi-element beam."""
    return end_gid if gid == -1 else gid


def build_nastran_model(req: SolveRequest) -> Tuple[sol.NastranModel, float, float]:
    n_elem = req.num_elements
    end_gid = n_elem + 1
    xs = np.linspace(0.0, req.length, end_gid)
    grids = [sol.Grid(gid=i + 1, xyz=(float(xs[i]), 0.0, 0.0)) for i in range(end_gid)]

    mat = sol.Mat1(mid=1, E=req.material.E, nu=req.material.nu, rho=req.material.rho)

    if req.section_mode == "rect":
        b, h = req.width_b, req.height_h
        A = b * h
        Iz = h * (b**3) / 12.0
        Iy = b * (h**3) / 12.0
        J = sol.rectangular_torsion_J(b, h)
    else:
        b, h = req.width_b, req.height_h
        A, Iz, Iy, J = req.A, req.Iz, req.Iy, req.J

    pbar = sol.PBar(pid=1, mid=1, A=A, Iz=Iz, Iy=Iy, J=J)
    cbars = [
        sol.CBar(eid=101 + e, pid=1, ga=e + 1, gb=e + 2, v=req.orientation)
        for e in range(n_elem)
    ]

    conm2s: List[sol.Conm2] = []
    # CBAR IDs are 101..100+n_elem; keep the historical CONM2 IDs 201/202 unless they collide
    # (only possible for > 100-element Rust models).
    conm2_eid0 = 201 if 100 + n_elem < 201 else 101 + n_elem
    if req.mass_start.m > 0.0 or any(
        abs(v) > 0.0 for v in (req.mass_start.Ixx, req.mass_start.Iyy, req.mass_start.Izz)
    ):
        ms = req.mass_start
        conm2s.append(
            sol.Conm2(
                eid=conm2_eid0,
                gid=1,
                m=ms.m,
                offset=ms.offset,
                Ixx=ms.Ixx,
                Iyy=ms.Iyy,
                Izz=ms.Izz,
                Iyx=ms.Iyx,
                Izx=ms.Izx,
                Izy=ms.Izy,
            )
        )
    if req.mass_end.m > 0.0 or any(
        abs(v) > 0.0 for v in (req.mass_end.Ixx, req.mass_end.Iyy, req.mass_end.Izz)
    ):
        me = req.mass_end
        conm2s.append(
            sol.Conm2(
                eid=conm2_eid0 + 1,
                gid=end_gid,
                m=me.m,
                offset=me.offset,
                Ixx=me.Ixx,
                Iyy=me.Iyy,
                Izz=me.Izz,
                Iyx=me.Iyx,
                Izx=me.Izx,
                Izy=me.Izy,
            )
        )

    # All grid IDs, components, MPC terms, and GRDPNT are strictly validated by Pydantic (no silent filtering!)
    spcs = [(_resolve_gid(item.gid, end_gid), sorted(set(item.comps))) for item in req.spcs if item.comps]
    omits = [(_resolve_gid(item.gid, end_gid), sorted(set(item.comps))) for item in req.omits if item.comps]
    if req.omit_interior_rotations and n_elem > 1:
        for gid in range(2, end_gid):
            omits.append((gid, [4, 5, 6]))

    suports = [(_resolve_gid(item.gid, end_gid), sorted(set(item.comps))) for item in req.suports if item.comps]
    mpcs = [
        sol.MPCEquation(terms=[(_resolve_gid(t.gid, end_gid), t.comp, t.coeff) for t in eq.terms])
        for eq in req.mpcs
    ]

    grdpnt = req.params.grdpnt

    model = sol.NastranModel(
        title=req.title,
        grids=grids,
        materials={1: mat},
        pbars={1: pbar},
        cbars=cbars,
        conm2s=conm2s,
        spcs=spcs,
        mpcs=mpcs,
        omits=omits,
        suports=suports,
        eigrl=sol.EigrlCard(v1=req.eigrl.v1, v2=req.eigrl.v2, nd=req.eigrl.nd, norm=req.eigrl.norm),
        coupmass=req.params.coupmass,
        wtmass=req.params.wtmass,
        autospc=req.params.autospc,
        epzero=req.params.epzero,
        grdpnt=grdpnt,
    )
    return model, b, h


def compute_analytical_reference(
    req: SolveRequest, res: sol.Sol103Result
) -> Optional[List[Tuple[str, float]]]:
    """
    When the model matches one of the exact closed-form single-element analytical
    benchmarks (massless beam, axis-aligned local bending planes, no CG offset,
    no AUTOSPC alterations), return the sorted [(description, freq_hz)] list
    filtered by the same EIGRL [V1, V2] and ND settings.
    """
    model = res.model
    if req.num_elements != 1 or req.material.rho != 0.0 or req.params.wtmass != 1.0:
        return None
    if res.sce.autospc_dofs:
        return None
    if any(abs(c) > 0 for c in req.mass_start.offset) or any(abs(c) > 0 for c in req.mass_end.offset):
        return None
    if any(
        abs(v) > 0
        for v in (
            req.mass_start.Iyx, req.mass_start.Izx, req.mass_start.Izy,
            req.mass_end.Iyx, req.mass_end.Izx, req.mass_end.Izy,
        )
    ):
        return None

    # Local bending axes must align with global y/z so Iz couples with Izz and Iy with Iyy
    vx, vy, vz = req.orientation
    if abs(vz) > 1e-12 or abs(vy) <= 1e-12:
        return None

    L = req.length
    mat = model.materials[1]
    pbar = model.pbars[1]
    two_pi = 2.0 * np.pi
    spc_map: Dict[int, set] = {}
    for gid, comps in model.spcs:
        spc_map.setdefault(gid, set()).update(comps)
    omit_map: Dict[int, set] = {}
    for gid, comps in model.omits:
        omit_map.setdefault(gid, set()).update(comps)

    refs: Optional[List[Tuple[str, float]]] = None

    # Case A: Free-Free equal end masses with positive rotary inertias, no SPCs, no MPCs
    ms, me = req.mass_start, req.mass_end
    if (
        not model.spcs
        and not model.mpcs
        and not model.omits
        and ms.m > 0
        and abs(ms.m - me.m) < 1e-12
        and abs(ms.Ixx - me.Ixx) < 1e-12
        and abs(ms.Iyy - me.Iyy) < 1e-12
        and abs(ms.Izz - me.Izz) < 1e-12
        and ms.Ixx > 0
        and ms.Iyy > 0
        and ms.Izz > 0
    ):
        m, Ixx, Iyy, Izz = ms.m, ms.Ixx, ms.Iyy, ms.Izz
        refs = [
            ("Rigid-Body Mode", 0.0),
            ("Rigid-Body Mode", 0.0),
            ("Rigid-Body Mode", 0.0),
            ("Rigid-Body Mode", 0.0),
            ("Rigid-Body Mode", 0.0),
            ("Rigid-Body Mode", 0.0),
            ("Torsion (Rx)", float(np.sqrt(2.0 * mat.G * pbar.J / (Ixx * L)) / two_pi)),
            ("Sym. Bending (xz)", float(np.sqrt(2.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi)),
            ("Antisym. S-Bending (xz)", float(np.sqrt(24.0 * mat.E * pbar.Iy / (m * L**3) + 6.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi)),
            ("Sym. Bending (xy)", float(np.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
            ("Antisym. S-Bending (xy)", float(np.sqrt(24.0 * mat.E * pbar.Iz / (m * L**3) + 6.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
            ("Axial Stretch (Tx)", float(np.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi)),
        ]

    # Case B: Cantilever (Grid 1 fixed 1..6, Grid 2 point mass m with I_rot=0; optional OMIT only on massless rotations 4..6)
    elif (
        spc_map.get(1) == {1, 2, 3, 4, 5, 6}
        and not spc_map.get(2)
        and not model.mpcs
        and not model.suports
        and not omit_map.get(1)
        and omit_map.get(2, set()).issubset({4, 5, 6})
        and me.m > 0
        and me.Ixx == 0
        and me.Iyy == 0
        and me.Izz == 0
    ):
        m = me.m
        refs = [
            ("Cantilever Bending (xz)", float(np.sqrt(3.0 * mat.E * pbar.Iy / (m * L**3)) / two_pi)),
            ("Cantilever Bending (xy)", float(np.sqrt(3.0 * mat.E * pbar.Iz / (m * L**3)) / two_pi)),
            ("Cantilever Axial (x)", float(np.sqrt(mat.E * pbar.A / (m * L)) / two_pi)),
        ]

    if refs is None:
        return None

    refs.sort(key=lambda x: x[1])
    # Apply the exact same EIGRL [V1, V2] and ND window as Step 8
    if req.eigrl.v1 is not None:
        refs = [r for r in refs if r[1] >= req.eigrl.v1 - 1e-9]
    if req.eigrl.v2 is not None:
        refs = [r for r in refs if r[1] <= req.eigrl.v2 + 1e-9]
    if req.eigrl.nd is not None:
        refs = refs[: req.eigrl.nd]
    return refs


# =============================================================================
# STEP PAYLOAD BUILDER (Registers Every Intermediate Matrix & Info Bubble)
# =============================================================================

def _dof_labels(uset: sol.USetTable, indices: np.ndarray) -> List[str]:
    out: List[str] = []
    for g_idx in indices:
        gid, comp = uset.index_dof[int(g_idx)]
        out.append(f"G{gid}:{sol.DOF_LABELS[comp - 1]}")
    return out


def _info_metric(label: str, value: Any, set_name: str, info: str, unit: str = "") -> Dict[str, Any]:
    return {"label": label, "value": value, "set_name": set_name, "info": info, "unit": unit}


def assemble_educational_payload(
    req: SolveRequest, res: sol.Sol103Result, b_vis: float, h_vis: float
) -> Tuple[str, Dict[str, Any]]:
    run_id = uuid.uuid4().hex[:12]
    matrices: Dict[str, StoredMatrix] = {}

    def register(
        matrix_id: str,
        name: str,
        step: int,
        module: str,
        row_set: str,
        col_set: str,
        row_labels: List[str],
        col_labels: List[str],
        description: str,
        formula: str,
        data: np.ndarray,
    ) -> Dict[str, Any]:
        sm = StoredMatrix(
            matrix_id, name, step, module, row_set, col_set, row_labels, col_labels, description, formula, data
        )
        matrices[matrix_id] = sm
        return sm.metadata()

    uset = res.uset
    g_lbl = _dof_labels(uset, uset.g_set)
    m_lbl = _dof_labels(uset, uset.m_set)
    n_lbl = _dof_labels(uset, uset.n_set)
    s_lbl = _dof_labels(uset, res.sce.s_global)
    f_lbl = _dof_labels(uset, res.sce.f_global)
    o_lbl = _dof_labels(uset, res.smp.o_global)
    a_lbl = _dof_labels(uset, res.smp.a_global)
    r_lbl = _dof_labels(uset, res.smp.a_global[res.rbmg.r_in_a]) if len(res.rbmg.r_in_a) else []
    l_lbl = _dof_labels(uset, res.smp.a_global[res.rbmg.l_in_a]) if len(res.rbmg.l_in_a) else a_lbl
    n_modes = len(res.read.eigenvalues)
    mode_lbl = [f"Mode {i + 1}" for i in range(n_modes)]
    rb6_lbl = list(sol.DOF_LABELS)
    cbar_local_lbl = [f"A:{d}" for d in sol.DOF_LABELS] + [f"B:{d}" for d in sol.DOF_LABELS]

    steps_payload: List[Dict[str, Any]] = []

    # --- STEP 1 ---
    uset_rows = []
    m_set_s = set(uset.m_set.tolist())
    s_set_s = set(res.sce.s_global.tolist())
    o_set_s = set(res.smp.o_global.tolist())
    r_set_s = set(res.smp.a_global[res.rbmg.r_in_a].tolist()) if len(res.rbmg.r_in_a) else set()
    for g_idx in range(uset.ng):
        gid, comp = uset.index_dof[g_idx]
        if g_idx in m_set_s:
            leaf = "m-set"
        elif g_idx in s_set_s:
            leaf = "s-set"
        elif g_idx in o_set_s:
            leaf = "o-set"
        elif g_idx in r_set_s:
            leaf = "r-set"
        else:
            leaf = "l-set"
        uset_rows.append({"index": g_idx, "dof": f"G{gid}:{sol.DOF_LABELS[comp - 1]}", "leaf_set": leaf})

    steps_payload.append(
        {
            "step": 1,
            "title": "Input Processing, Geometry & DOF Mapping",
            "modules": ["IFP", "GP1–GP4", "TA1"],
            "sets": ["g-set", "m-set", "n-set", "s-set", "o-set", "r-set"],
            "summary": "Parses Bulk Data entries, establishes grid geometry in the Basic Coordinate System, and constructs the USET bitmask assigning every structural DOF to NASTRAN's reduction hierarchy.",
            "equation": "g = m ∪ n,   n = s ∪ f,   f = o ∪ a,   a = r ∪ l",
            "metrics": [
                _info_metric("Total Grids", len(res.model.grids), "g-set", "Number of structural GRID points defining the finite element geometry."),
                _info_metric("CBAR Elements", len(res.model.cbars), "g-set", "3D Euler-Bernoulli beam elements connecting adjacent grid points."),
                _info_metric("CONM2 Masses", len(res.model.conm2s), "g-set", "Concentrated rigid mass/inertia elements attached to grid points."),
                _info_metric("g-set Size (n_g)", uset.ng, "g-set", "Total global structural degrees of freedom (6 DOFs per GRID point: T1–T3, R1–R3)."),
                _info_metric("m-set Size (MPC)", len(uset.m_set), "m-set", "Dependent DOFs eliminated by Multi-Point Constraint (MPC) equations."),
                _info_metric("User s-set (SPC)", len(uset.s_user_set), "s-set", "DOFs constrained to zero displacement by user SPC/SPC1/PS cards."),
                _info_metric("o-set Size (OMIT)", len(res.smp.o_in_f), "o-set", "DOFs statically condensed out via Guyan reduction (OMIT)."),
                _info_metric("r-set Size (SUPORT)", len(res.rbmg.r_in_a), "r-set", "Reference support DOFs used in Step 7 (RBMG) to verify stress-free rigid-body modes."),
            ],
            "matrices": [],
            "extra_table": {
                "title": "USET Degree-of-Freedom Classification Table",
                "set_name": "g-set",
                "info": "Maps each global DOF index (0..n_g-1) to its Grid ID, component (T1..R3), and final mutually-exclusive leaf set (m, s, o, r, or l).",
                "rows": uset_rows[:60],
                "truncated": len(uset_rows) > 60,
                "total_rows": len(uset_rows),
            },
        }
    )

    # --- STEP 2 ---
    s2_mats = []
    first_cbar = next((el for el in res.elements if el.etype == "CBAR"), None)
    if first_cbar is not None:
        s2_mats.append(
            register(
                "cbar_k_local",
                f"KELM (CBAR {first_cbar.eid} Local k_e)",
                2,
                "EMG",
                "Element Local 12-DOF",
                "Element Local 12-DOF",
                cbar_local_lbl,
                cbar_local_lbl,
                "12×12 local Euler–Bernoulli beam stiffness matrix in element axes (x along beam, y/z principal bending planes). Decouples axial, torsion, xy-bending, and xz-bending.",
                "k_e^{local} = diag/block(k_axial, k_torsion, k_xy, k_xz)",
                first_cbar.k_local,
            )
        )
        s2_mats.append(
            register(
                "cbar_m_local",
                f"MELM (CBAR {first_cbar.eid} Local m_e)",
                2,
                "EMG",
                "Element Local 12-DOF",
                "Element Local 12-DOF",
                cbar_local_lbl,
                cbar_local_lbl,
                "12×12 local beam mass matrix. Controlled by PARAM,COUPMASS (-1 = NASTRAN lumped half-mass on translations; +1 = consistent Hermite mass matrix).",
                "m_e^{local} = ∫ ρ A N^T N dx  (COUPMASS=+1) or lumped (COUPMASS=-1)",
                first_cbar.m_local,
            )
        )
        s2_mats.append(
            register(
                "cbar_T_e",
                f"T_e (CBAR {first_cbar.eid} Transform)",
                2,
                "EMG",
                "Element Local 12-DOF",
                "g-set (Element 12-DOF)",
                cbar_local_lbl,
                _dof_labels(uset, first_cbar.dof_indices),
                "12×12 block-diagonal orthogonal direction-cosine matrix mapping global displacements to element local coordinates (built from beam axis and orientation vector v).",
                "T_e = blkdiag(R_e, R_e, R_e, R_e),   k_e^{(g)} = T_e^T k_e^{local} T_e",
                first_cbar.T_e,
            )
        )
    for cm_el in [el for el in res.elements if el.etype == "CONM2"]:
        cm_lbl = _dof_labels(uset, cm_el.dof_indices)
        s2_mats.append(
            register(
                f"conm2_{cm_el.eid}",
                f"MELM (CONM2 {cm_el.eid} 6×6)",
                2,
                "EMG",
                "g-set (6-DOF Grid)",
                "g-set (6-DOF Grid)",
                cm_lbl,
                cm_lbl,
                "6×6 concentrated mass & inertia matrix for a CONM2 element at its attachment grid point, including static moment coupling -m[r]_x and parallel-axis shift m[r]_x^T[r]_x for non-zero CG offset r.",
                "M_CONM2 = [[m I_3, -m[r]_x], [m[r]_x, I_CG + m[r]_x^T[r]_x]]",
                cm_el.m_global,
            )
        )

    mat1 = res.model.materials[1]
    pbar1 = res.model.pbars[1]
    steps_payload.append(
        {
            "step": 2,
            "title": "Element Stiffness & Mass Matrix Generation",
            "modules": ["EMG"],
            "sets": ["Element Local", "g-set"],
            "summary": "Formulates local stiffness (KELM) and mass (MELM) matrices for every CBAR and CONM2 element, then rotates them into the global displacement coordinate system via T_e.",
            "equation": "k_e^{(g)} = T_e^T k_e^{local} T_e,    m_e^{(g)} = T_e^T m_e^{local} T_e",
            "metrics": [
                _info_metric("Young's Modulus E", f"{mat1.E:.3e}", "MAT1", "Elastic modulus of the beam material.", "Pa"),
                _info_metric("Shear Modulus G", f"{mat1.G:.3e}", "MAT1", "Derived isotropic shear modulus G = E / (2(1 + ν)).", "Pa"),
                _info_metric("Cross-Section Area A", f"{pbar1.A:.4e}", "PBAR", "Beam cross-sectional area governing axial stiffness EA/L.", "m²"),
                _info_metric("Bending Inertia Iz (I1)", f"{pbar1.Iz:.4e}", "PBAR", "Second moment of area for bending in the element xy-plane.", "m⁴"),
                _info_metric("Bending Inertia Iy (I2)", f"{pbar1.Iy:.4e}", "PBAR", "Second moment of area for bending in the element xz-plane.", "m⁴"),
                _info_metric("Torsion Constant J", f"{pbar1.J:.4e}", "PBAR", "Saint-Venant torsional stiffness constant governing GJ/L.", "m⁴"),
                _info_metric("Mass Formulation", "Consistent (+1)" if res.model.coupmass > 0 else "Lumped (-1)", "PARAM,COUPMASS", "NASTRAN PARAM,COUPMASS: -1 uses lumped nodal masses (default); +1 uses consistent Hermite mass matrices."),
            ],
            "matrices": s2_mats,
        }
    )

    # --- STEP 3 ---
    s3_mats = [
        register(
            "K_gg",
            "KGG (Global Stiffness)",
            3,
            "EMA",
            "g-set",
            "g-set",
            g_lbl,
            g_lbl,
            "Assembled global symmetric stiffness matrix across all g-set DOFs prior to any constraints (MPC/SPC/OMIT). Positive semi-definite for an unconstrained structure.",
            "K_gg = Σ L_e^T k_e^{(g)} L_e",
            res.K_gg,
        ),
        register(
            "M_gg",
            "MGG (Global Mass)",
            3,
            "EMA",
            "g-set",
            "g-set",
            g_lbl,
            g_lbl,
            "Assembled global symmetric mass matrix across all g-set DOFs (scaled by PARAM,WTMASS). Combines distributed beam mass and CONM2 concentrated inertias.",
            "M_gg = w_m Σ L_e^T m_e^{(g)} L_e",
            res.M_gg,
        ),
        register(
            "D_g",
            "D_g (Rigid-Body Transform)",
            3,
            "GPWG",
            "g-set",
            "Rigid-Body 6-DOF",
            g_lbl,
            rb6_lbl,
            "n_g × 6 rigid-body kinematic matrix mapping the 6 rigid-body motions about reference point GRDPNT to every grid point's 6 DOFs. Used by both GPWG and Step 11 MEFFMASS.",
            "D_{g,i} = [[I_3, -[r_i]_x], [0, I_3]]",
            res.gpwg.D_g,
        ),
        register(
            "M0_gpwg",
            "M0 (GPWG 6×6 Mass Tensor)",
            3,
            "GPWG",
            "Rigid-Body 6-DOF",
            "Rigid-Body 6-DOF",
            rb6_lbl,
            rb6_lbl,
            "6×6 rigid-body mass and inertia tensor of the entire unconstrained model evaluated about reference point GRDPNT. Diagonal upper 3×3 gives total mass; off-diagonal gives static moments (CG); lower 3×3 gives inertia about GRDPNT.",
            "M_0 = (1/w_m) D_g^T M_gg D_g",
            res.gpwg.M0,
        ),
        register(
            "I_cg",
            "I(CG) (3×3 CG Inertia)",
            3,
            "GPWG",
            "Rigid-Body R1–R3",
            "Rigid-Body R1–R3",
            ["R1", "R2", "R3"],
            ["R1", "R2", "R3"],
            "3×3 rotational inertia tensor shifted from GRDPNT to the model's Center of Gravity via the parallel-axis theorem. Diagonalized via scipy.linalg.eigvalsh to obtain principal inertias.",
            "I_CG = M_{0,rr} - m [r_CG]_x^T [r_CG]_x",
            res.gpwg.I_cg,
        ),
    ]
    cg = res.gpwg.cg
    pi = res.gpwg.principal_inertias
    is_unit_wtmass = abs(res.model.wtmass - 1.0) < 1e-12
    gpwg_mass_unit = "kg" if is_unit_wtmass else "input units"
    gpwg_inert_unit = "kg·m²" if is_unit_wtmass else "input units·L²"
    steps_payload.append(
        {
            "step": 3,
            "title": "Global Matrix Assembly & Weight Generator",
            "modules": ["EMA", "GPWG"],
            "sets": ["g-set"],
            "summary": "Scatter-adds element matrices into the global g-set stiffness (KGG) and mass (MGG) matrices, then evaluates total mass/weight, center of gravity, and principal inertias via GPWG.",
            "equation": "K_gg = Σ L_e^T k_e L_e,    M_gg = w_m Σ L_e^T m_e L_e,    M_0 = (1/w_m) D_g^T M_gg D_g",
            "metrics": [
                _info_metric("Total Mass/Weight (GPWG)", f"{res.gpwg.total_mass:.6f}", "g-set / GPWG", "Total translational mass/weight of the assembled g-set model in input units (WTMASS divided out, matching MSC NASTRAN GPWG).", gpwg_mass_unit),
                _info_metric("Center of Gravity", f"({cg[0]:.4f}, {cg[1]:.4f}, {cg[2]:.4f})", "g-set / GPWG", "Model center of gravity (x, y, z) extracted from the off-diagonal static moment block of M0.", "m" if is_unit_wtmass else "L"),
                _info_metric("Principal Inertias I(Q)", f"({pi[0]:.4f}, {pi[1]:.4f}, {pi[2]:.4f})", "g-set / GPWG", "Eigenvalues of the 3×3 CG inertia tensor I_CG in input units computed via scipy.linalg.eigvalsh.", gpwg_inert_unit),
                _info_metric("PARAM,WTMASS", f"{res.model.wtmass:.6g}", "g-set", "Scalar multiplier applied to MGG (1.0 for consistent SI units; 1/g when entering weight). GPWG divides WTMASS back out; MEFFMASS uses MGG mass units.", ""),
            ],
            "matrices": s3_mats,
        }
    )

    # --- STEP 4 ---
    s4_mats = []
    if len(uset.m_set) > 0:
        s4_mats.append(
            register(
                "R_mg",
                "RG (MPC Constraint Matrix)",
                4,
                "MCE1",
                "m-set (Equations)",
                "g-set",
                [f"MPC {i + 1}" for i in range(len(uset.m_set))],
                g_lbl,
                "Linear homogeneous multi-point constraint coefficient matrix R_mg defining R_mg u_g = 0. Partitioned into square R_mm (dependent m-set) and R_mn (independent n-set).",
                "R_mm u_m + R_mn u_n = 0",
                res.mce.R_mg,
            )
        )
        s4_mats.append(
            register(
                "G_m",
                "GM (MPC Transform Matrix)",
                4,
                "MCE1",
                "m-set",
                "n-set",
                m_lbl,
                n_lbl,
                "Multi-point constraint transformation matrix expressing dependent m-set displacements in terms of independent n-set displacements. Solved via SciPy LU factorization (`lu_factor`/`lu_solve`).",
                "G_m = -R_mm^{-1} R_mn   ⇒   u_m = G_m u_n",
                res.mce.G_m,
            )
        )
    s4_mats.extend(
        [
            register(
                "K_nn",
                "KNN (n-set Stiffness)",
                4,
                "MCE2",
                "n-set",
                "n-set",
                n_lbl,
                n_lbl,
                "Symmetric stiffness matrix reduced to the independent n-set after eliminating MPC dependent DOFs via congruence transformation. Identical to KGG if no MPCs are defined.",
                "K_nn = K̄_nn + K_nm G_m + G_m^T K_mn + G_m^T K_mm G_m",
                res.mce.K_nn,
            ),
            register(
                "M_nn",
                "MNN (n-set Mass)",
                4,
                "MCE2",
                "n-set",
                "n-set",
                n_lbl,
                n_lbl,
                "Symmetric mass matrix reduced to the independent n-set after eliminating MPC dependent DOFs via congruence transformation. Identical to MGG if no MPCs are defined.",
                "M_nn = M̄_nn + M_nm G_m + G_m^T M_mn + G_m^T M_mm G_m",
                res.mce.M_nn,
            ),
        ]
    )
    steps_payload.append(
        {
            "step": 4,
            "title": "Multi-Point Constraint (MPC) Elimination",
            "modules": ["MCE1", "MCE2"],
            "sets": ["g-set", "m-set", "n-set"],
            "summary": "Eliminates dependent m-set DOFs defined by MPC/rigid-link equations by solving G_m = -R_mm⁻¹ R_mn (MCE1) and applying congruence reduction to produce n-set matrices KNN and MNN (MCE2).",
            "equation": "u_m = G_m u_n,    K_nn = K̄_nn + K_nm G_m + G_m^T K_mn + G_m^T K_mm G_m",
            "metrics": [
                _info_metric("Active MPC Equations", len(uset.m_set), "m-set", "Number of linear MPC equations processed by MCE1; equals the number of eliminated m-set DOFs."),
                _info_metric("Dimension Reduction", f"{uset.ng} → {len(uset.n_set)}", "g-set → n-set", "DOF count transition from global g-set to independent n-set (n_n = n_g - n_m)."),
                _info_metric("Status", "Applied (MCE1/MCE2)" if len(uset.m_set) > 0 else "Pass-through (no MPCs)", "n-set", "When no MPCs are specified, m-set is empty so KNN = KGG and MNN = MGG."),
            ],
            "matrices": s4_mats,
        }
    )

    # --- STEP 5 ---
    s5_mats = [
        register(
            "K_ff",
            "KFF (Free-Set Stiffness)",
            5,
            "SCE1",
            "f-set",
            "f-set",
            f_lbl,
            f_lbl,
            "Symmetric stiffness matrix on the unconstrained free f-set after partitioning out all user SPCs and AUTOSPC singularities (s-set, where u_s = 0).",
            "K_nn = [[K_ff, K_fs], [K_sf, K_ss]]  ⇒  extract K_ff",
            res.sce.K_ff,
        ),
        register(
            "M_ff",
            "MFF (Free-Set Mass)",
            5,
            "SCE1",
            "f-set",
            "f-set",
            f_lbl,
            f_lbl,
            "Symmetric mass matrix on the unconstrained free f-set after partitioning out s-set DOFs.",
            "M_nn = [[M_ff, M_fs], [M_sf, M_ss]]  ⇒  extract M_ff",
            res.sce.M_ff,
        ),
    ]
    if len(res.sce.s_in_n) > 0:
        s5_mats.extend(
            [
                register(
                    "K_sf",
                    "KSF (SPC Stiffness Coupling)",
                    5,
                    "SCE1",
                    "s-set",
                    "f-set",
                    s_lbl,
                    f_lbl,
                    "Off-diagonal stiffness coupling between constrained s-set DOFs and free f-set DOFs. Saved by SCE1 for Step 11 (SDR2) modal SPC reaction force recovery.",
                    "Q_s = K_sf Φ_f - M_sf Φ_f Λ",
                    res.sce.K_sf,
                ),
                register(
                    "M_sf",
                    "MSF (SPC Mass Coupling)",
                    5,
                    "SCE1",
                    "s-set",
                    "f-set",
                    s_lbl,
                    f_lbl,
                    "Off-diagonal mass coupling between s-set and f-set DOFs (non-zero for consistent mass matrices). Retained for exact inertial contribution to SPC reaction forces in Step 11.",
                    "Q_s = K_sf Φ_f - M_sf Φ_f Λ",
                    res.sce.M_sf,
                ),
            ]
        )
    gpst_rows = [
        {
            "index": idx,
            "dof": f"G{gid}:{sol.DOF_LABELS[comp - 1]} (ratio={ratio:.2e})",
            "leaf_set": "s-set" if res.model.autospc else "f-set",
        }
        for idx, (gid, comp, ratio) in enumerate(res.sce.autospc_dofs)
    ]
    step5_dict: Dict[str, Any] = {
        "step": 5,
        "title": "Singularity Check (GPSP) & SPC Elimination",
        "modules": ["GPSP", "SCE1"],
        "sets": ["n-set", "s-set", "f-set"],
        "summary": "Inspects 3×3 translational and rotational diagonal stiffness subblocks per grid for singularities (GPSP / AUTOSPC), reports all flagged DOFs in the Grid Point Singularity Table (GPST), merges them with user SPCs into the s-set, and extracts free-set matrices KFF and MFF (SCE1).",
        "equation": "u_s = 0  ⇒  (K_ff - λ M_ff) φ_f = 0",
        "metrics": [
            _info_metric(
                "AUTOSPC Detected (GPST)",
                f"{len(res.sce.autospc_dofs)} (WARNING — see GPST)" if res.sce.autospc_dofs else "0 (Clean)",
                "s-set (sg)",
                "Singular DOFs flagged by GPSP where 3×3 stiffness eigenvalue ratio μ_k / μ_max < EPZERO. Always inspect GPST to verify slender beams were not accidentally grounded.",
            ),
            _info_metric(
                "AUTOSPC Warnings",
                len(res.sce.autospc_warnings),
                "s-set (sg)",
                " | ".join(res.sce.autospc_warnings[:6]) if res.sce.autospc_warnings else "No DOFs were auto-constrained by AUTOSPC.",
            ),
            _info_metric("Total s-set Constrained", len(res.sce.s_in_n), "s-set", "Combined count of user SPC/PS constraints (sb) and AUTOSPC singularities (sg) removed from n-set."),
            _info_metric("Dimension Reduction", f"{len(uset.n_set)} → {len(res.sce.f_in_n)}", "n-set → f-set", "DOF count transition from n-set to unconstrained free f-set (n_f = n_n - n_s)."),
            _info_metric("PARAM,EPZERO", f"{res.model.epzero:.1e}", "GPSP", "Stiffness ratio threshold below which a grid DOF is declared singular by GPSP."),
        ],
        "matrices": s5_mats,
    }
    if gpst_rows:
        step5_dict["extra_table"] = {
            "title": "Grid Point Singularity Table (GPST) — AUTOSPC Actions",
            "set_name": "s-set (sg)",
            "info": "Every DOF flagged by GPSP (stiffness ratio < EPZERO) and auto-constrained into s-set when PARAM,AUTOSPC,YES is active. On ultra-slender beams, check whether these are genuine mechanisms or scaling artifacts.",
            "rows": gpst_rows[:60],
            "truncated": len(gpst_rows) > 60,
            "total_rows": len(gpst_rows),
        }
    steps_payload.append(step5_dict)

    # --- STEP 6 ---
    s6_mats = []
    if len(res.smp.o_in_f) > 0:
        s6_mats.extend(
            [
                register(
                    "K_oo",
                    "KOO (Omitted Stiffness)",
                    6,
                    "SMP1",
                    "o-set",
                    "o-set",
                    o_lbl,
                    o_lbl,
                    "Stiffness submatrix of the omitted o-set DOFs. Factored by SMP1 (symmetric LDL^T / Cholesky) to solve for the Guyan condensation matrix G_o.",
                    "K_oo G_o = -K_oa",
                    res.smp.K_oo,
                ),
                register(
                    "G_o",
                    "GO (Guyan Transform Matrix)",
                    6,
                    "SMP1",
                    "o-set",
                    "a-set",
                    o_lbl,
                    a_lbl,
                    "Static condensation (Guyan reduction) matrix mapping master a-set displacements to omitted o-set displacements assuming negligible o-set inertia. Exact when o-set DOFs are massless.",
                    "G_o = -K_oo^{-1} K_oa   ⇒   u_o = G_o u_a",
                    res.smp.G_o,
                ),
            ]
        )
    s6_mats.extend(
        [
            register(
                "K_aa",
                "KAA (Analysis-Set Stiffness)",
                6,
                "SMP1",
                "a-set",
                "a-set",
                a_lbl,
                a_lbl,
                "Statically condensed symmetric stiffness matrix on the active analysis a-set. Input to Step 8 (READ) eigenvalue extraction. Equals KFF when o-set is empty.",
                "K_aa = K̄_aa + K_ao G_o",
                res.smp.K_aa,
            ),
            register(
                "M_aa",
                "MAA (Analysis-Set Mass)",
                6,
                "SMP2",
                "a-set",
                "a-set",
                a_lbl,
                a_lbl,
                "Guyan-condensed symmetric mass matrix on the a-set preserving kinetic energy under u_o = G_o u_a. Input to Step 8 (READ). Equals MFF when o-set is empty.",
                "M_aa = M̄_aa + M_ao G_o + G_o^T M_oa + G_o^T M_oo G_o",
                res.smp.M_aa,
            ),
        ]
    )
    steps_payload.append(
        {
            "step": 6,
            "title": "Static Condensation / Guyan Reduction",
            "modules": ["SMP1", "SMP2"],
            "sets": ["f-set", "o-set", "a-set"],
            "summary": "Condenses omitted o-set DOFs into the master analysis a-set via static condensation G_o = -K_oo⁻¹ K_oa (SMP1) and consistent kinetic-energy mass condensation (SMP2).",
            "equation": "G_o = -K_oo^{-1} K_oa,    K_aa = K̄_aa + K_ao G_o,    M_aa = M̄_aa + M_ao G_o + G_o^T M_oa + G_o^T M_oo G_o",
            "metrics": [
                _info_metric("Omitted DOFs (o-set)", len(res.smp.o_in_f), "o-set", "Number of DOFs condensed out by Guyan reduction (exact if those DOFs carry zero mass)."),
                _info_metric("Analysis DOFs (a-set)", len(res.smp.a_in_f), "a-set", "Active dynamic DOFs retained for eigenvalue extraction in Step 8 (READ)."),
                _info_metric("Dimension Reduction", f"{len(res.sce.f_in_n)} → {len(res.smp.a_in_f)}", "f-set → a-set", "DOF count transition from free f-set to analysis a-set (n_a = n_f - n_o)."),
            ],
            "matrices": s6_mats,
        }
    )

    # --- STEP 7 ---
    s7_mats = []
    if res.rbmg.active:
        s7_mats.extend(
            [
                register(
                    "K_ll",
                    "KLL (Supported Elastic Stiffness)",
                    7,
                    "RBMG1–2",
                    "l-set",
                    "l-set",
                    l_lbl,
                    l_lbl,
                    "Stiffness submatrix on the leftover elastic l-set with SUPORT r-set DOFs held fixed. Symmetric positive definite when SUPORT properly removes all rigid-body motions.",
                    "K_ll = L_ll D_ll L_ll^T",
                    res.rbmg.K_ll,
                ),
                register(
                    "DM",
                    "DM (Rigid-Body Mode Matrix)",
                    7,
                    "RBMG3",
                    "l-set",
                    "r-set",
                    l_lbl,
                    r_lbl,
                    "Rigid-body kinematic transformation matrix relating l-set displacements to unit motions of the SUPORT r-set DOFs.",
                    "D = -K_ll^{-1} K_lr   ⇒   u_l = D u_r",
                    res.rbmg.DM,
                ),
                register(
                    "X_error",
                    "X (Rigid-Body Equilibrium Check)",
                    7,
                    "RBMG3",
                    "r-set",
                    "r-set",
                    r_lbl,
                    r_lbl,
                    "Rigid-body strain-energy / equilibrium error matrix. Must vanish (≈ 0) for stress-free rigid-body motion; non-zero entries expose spurious grounding or over-constraint.",
                    "X = K_rr + K_rl D  ≈  0",
                    res.rbmg.X_error,
                ),
                register(
                    "MR",
                    "MR (Rigid-Body Mass Matrix)",
                    7,
                    "RBMG4",
                    "r-set",
                    "r-set",
                    r_lbl,
                    r_lbl,
                    "Reduced rigid-body mass/inertia matrix condensed onto the SUPORT r-set DOFs.",
                    "m_r = M_rr + M_rl D + D^T M_lr + D^T M_ll D",
                    res.rbmg.MR,
                ),
            ]
        )
    steps_payload.append(
        {
            "step": 7,
            "title": "Rigid-Body / Support Processing (SUPORT)",
            "modules": ["RBMG1", "RBMG2", "RBMG3", "RBMG4"],
            "sets": ["a-set", "r-set", "l-set"],
            "summary": "When SUPORT (r-set) DOFs are specified, partitions a = l ∪ r, computes rigid-body transformation D = -K_ll⁻¹ K_lr, validates stress-free rigid-body equilibrium X ≈ 0, and builds reduced rigid-body mass MR. With modern EIGRL (Lanczos), SUPORT is a diagnostic grounding check.",
            "equation": "D = -K_ll^{-1} K_lr,    X = K_rr + K_rl D ≈ 0,    m_r = M_rr + M_rl D + D^T M_lr + D^T M_ll D",
            "metrics": [
                _info_metric("SUPORT Verdict", res.rbmg.status_msg, "r-set", "Pass/fail verdict of the RBMG rigid-body strain-energy check (PASS requires ε < 1e-15 and ≤ 6 SUPORT DOFs)."),
                _info_metric("r-set / l-set Sizes", f"r={len(res.rbmg.r_in_a)}, l={len(res.rbmg.l_in_a)}", "a-set = r ∪ l", "Partition of analysis set into support reference DOFs (r-set) and leftover elastic DOFs (l-set)."),
                _info_metric("Rigid-Body Check (EPSILON)", f"{res.rbmg.max_epsilon:.3e}", "r-set", "Largest |X_ij| relative to the forces that cancel in it, (|R|^T |K| |R|)_ij with R = [I; D]; values < 1e-15 confirm stress-free rigid-body motion without spurious grounding."),
            ],
            "matrices": s7_mats,
        }
    )

    # --- STEP 8 ---
    s8_mats = [
        register(
            "K_sigma",
            "K_σ (Shifted Dynamic Matrix)",
            8,
            "READ / DCMP",
            "a-set",
            "a-set",
            a_lbl,
            a_lbl,
            "Shifted symmetric matrix K_σ = K_aa - σ M_aa used for Shift-and-Invert spectral transformation and Sturm sequence checking. Using σ < 0 makes K_σ nonsingular even when K_aa has rigid-body modes (λ = 0).",
            "K_σ = K_aa - σ M_aa",
            res.read.K_sigma,
        ),
        register(
            "L_factor",
            "L (Bunch–Kaufman Lower Factor)",
            8,
            "DCMP",
            "a-set (Permuted)",
            "a-set (Permuted)",
            a_lbl,
            a_lbl,
            "Permuted unit lower-triangular factor L from SciPy's Bunch–Kaufman LDL^T decomposition (`scipy.linalg.ldl`) of K_σ used for Sturm sequence inertia verification. (Note: SciPy's ARPACK eigsh internally uses SuperLU LU factorization for shift-invert solves.)",
            "P K_σ P^T = L D L^T",
            res.read.L_factor,
        ),
        register(
            "D_factor",
            "D (Bunch–Kaufman Block Diagonal)",
            8,
            "DCMP",
            "a-set (Permuted)",
            "a-set (Permuted)",
            a_lbl,
            a_lbl,
            "Symmetric block-diagonal factor D (1×1 and 2×2 pivots) from Bunch–Kaufman LDL^T of K_σ. By Sylvester's Law of Inertia, the number of negative eigenvalues of D equals the exact Sturm sequence count ν(σ) of modes below σ.",
            "ν(σ) = #{λ_i < σ} = neg(D)",
            res.read.D_factor,
        ),
        register(
            "phi_a_raw",
            "PHIA_raw (Extracted a-set Modes)",
            8,
            "READ / REIGL",
            "a-set",
            "h-set (Modes)",
            a_lbl,
            mode_lbl,
            "Raw eigenvectors in the active a-set extracted from (K_aa - λ M_aa) φ_a = 0 before Step 9 normalization.",
            "(K_aa - λ_i M_aa) φ_{a,i} = 0",
            res.read.phi_a,
        ),
    ]
    max_res = float(np.max(res.read.residuals)) if len(res.read.residuals) else 0.0
    steps_payload.append(
        {
            "step": 8,
            "title": "Real Eigenvalue Extraction (READ / Lanczos)",
            "modules": ["READ", "REIGL", "DCMP", "FBS"],
            "sets": ["a-set", "h-set (Modes)"],
            "summary": "Solves the generalized symmetric eigenproblem (K_aa - λ M_aa) φ_a = 0 using Shift-and-Invert Lanczos (ARPACK eigsh for partial spectrum, SuperLU solves) or LAPACK eigh (full spectrum / frequency window), with Bunch–Kaufman LDL^T Sturm sequence band verification.",
            "equation": "(K_aa - σ M_aa)^{-1} M_aa φ_a = θ φ_a,    θ = 1 / (λ - σ),    ν(σ_hi) - ν(σ_lo) = modes in band",
            "metrics": [
                _info_metric("Solver Algorithm", res.read.solver_used, "a-set", "SciPy eigensolver invoked by Step 8: ARPACK Shift-Invert Lanczos (eigsh, using SuperLU) for partial spectrum, or LAPACK eigh for full spectrum / frequency windows."),
                _info_metric("Shift σ (Lower)", f"{res.read.shift_used:.4e}", "a-set", "Negative frequency-squared shift ensuring K_σ = K_aa - σ M_aa is nonsingular even with rigid-body modes.", "(rad/s)²"),
                _info_metric("Sturm Band Check", res.read.sturm_status, "a-set", f"Compares Sylvester inertia count ν(σ_hi={res.read.sturm_high_shift:.2e})={res.read.sturm_high_count} minus ν(σ_lo={res.read.sturm_band_low_shift:.2e})={res.read.sturm_band_low_count} against the extracted mode count."),
                _info_metric("Negative Eigenvalues", res.read.negative_mode_count, "h-set", "Count of genuinely negative non-rigid-body eigenvalues (λ < 0); non-zero indicates instability or indefinite stiffness/mass."),
                _info_metric("Extracted Modes", n_modes, "h-set", "Total number of eigenpairs retained after applying EIGRL V1, V2, and ND filters."),
                _info_metric("Max Eigenpair Residual", f"{max_res:.2e}", "a-set", "Maximum backward error ||K φ - λ M φ||₂ / ((||K||_F + |λ|||M||_F)||φ||₂) across all extracted modes."),
            ],
            "matrices": s8_mats,
        }
    )

    # --- STEP 9 ---
    s9_mats = [
        register(
            "phi_a_norm",
            "PHIA (Normalized a-set Modes)",
            9,
            "READ / MODERS",
            "a-set",
            "h-set (Modes)",
            a_lbl,
            mode_lbl,
            f"Normalized a-set mode shape matrix Φ_a scaled according to EIGRL NORM={res.model.eigrl.norm} (MASS gives Φ^T M Φ = I; MAX scales largest component to 1.0).",
            "Φ̃_a = Φ_a / √(φ^T M φ)  [MASS]   or   Φ_a / ||φ||_∞  [MAX]",
            res.modal.phi_a_norm,
        ),
        register(
            "M_hh",
            "MHH (Generalized Modal Mass)",
            9,
            "MODERS",
            "h-set (Modes)",
            "h-set (Modes)",
            mode_lbl,
            mode_lbl,
            "Modal generalized mass matrix in the modal h-set. Must be diagonal (equals identity I under NORM=MASS); off-diagonal entries measure numerical M-orthogonality error.",
            "M_hh = Φ_a^T M_aa Φ_a",
            res.modal.M_hh,
        ),
        register(
            "K_hh",
            "KHH (Generalized Modal Stiffness)",
            9,
            "MODERS",
            "h-set (Modes)",
            "h-set (Modes)",
            mode_lbl,
            mode_lbl,
            "Modal generalized stiffness matrix in the modal h-set. Diagonal entries equal k_i = λ_i m_i (and equal eigenvalues λ_i under NORM=MASS).",
            "K_hh = Φ_a^T K_aa Φ_a = Λ M_hh",
            res.modal.K_hh,
        ),
    ]
    steps_payload.append(
        {
            "step": 9,
            "title": "Eigenvector Normalization & Generalized Properties",
            "modules": ["READ", "MODERS"],
            "sets": ["a-set", "h-set (Modes)"],
            "summary": "Normalizes a-set eigenvectors (MASS or MAX per EIGRL NORM), assembles the diagonal modal matrices MHH and KHH in the h-set, and checks modal M-orthogonality.",
            "equation": "M_hh = Φ_a^T M_aa Φ_a,    K_hh = Φ_a^T K_aa Φ_a = Λ M_hh",
            "metrics": [
                _info_metric("EIGRL NORM", res.model.eigrl.norm, "h-set", "Scaling rule: MASS sets generalized mass m_i = 1.0; MAX scales maximum eigenvector component to 1.0."),
                _info_metric("Max M-Orthogonality Err", f"{res.modal.max_m_ortho_err:.2e}", "h-set", "Largest normalized off-diagonal term |M_hh(i,j)| / √(m_i m_j) for i ≠ j; confirms modal independence."),
                _info_metric("Min / Max Freq", f"{float(np.min(res.modal.cycles_hz)):.3f} / {float(np.max(res.modal.cycles_hz)):.3f}" if n_modes else "—", "h-set", "Lowest and highest natural frequencies f_i = √λ_i / (2π) extracted.", "Hz"),
            ],
            "matrices": s9_mats,
        }
    )

    # --- STEP 10 ---
    s10_mats = []
    if len(res.smp.o_in_f) > 0:
        s10_mats.append(
            register(
                "phi_o",
                "PHIO (Recovered o-set Modes)",
                10,
                "SDR1",
                "o-set",
                "h-set (Modes)",
                o_lbl,
                mode_lbl,
                "Omitted-set modal displacements recovered from a-set modes using the Guyan condensation matrix G_o saved in Step 6.",
                "Φ_o = G_o Φ_a",
                res.sdr1.phi_o,
            )
        )
    s10_mats.append(
        register(
            "phi_f",
            "PHIF (Free-Set Modes)",
            10,
            "SDR1",
            "f-set",
            "h-set (Modes)",
            f_lbl,
            mode_lbl,
            "Free-set mode shapes formed by merging active a-set modes Φ_a and recovered o-set modes Φ_o.",
            "Φ_f = merge(Φ_a, Φ_o)",
            res.sdr1.phi_f,
        )
    )
    if len(uset.m_set) > 0:
        s10_mats.append(
            register(
                "phi_m",
                "PHIM (Recovered m-set Modes)",
                10,
                "SDR1",
                "m-set",
                "h-set (Modes)",
                m_lbl,
                mode_lbl,
                "MPC dependent-set modal displacements recovered from n-set modes using G_m saved in Step 4.",
                "Φ_m = G_m Φ_n",
                res.sdr1.phi_m,
            )
        )
    s10_mats.append(
        register(
            "phi_g",
            "PHIG (Full Global Mode Shapes)",
            10,
            "SDR1",
            "g-set",
            "h-set (Modes)",
            g_lbl,
            mode_lbl,
            "Complete physical g-set eigenvector matrix across all grid DOFs after Guyan expansion (a→f), zero SPC re-insertion (f→n), and MPC recovery (n→g). Used for 3D visualization and secondary recovery.",
            "Φ_g = merge(Φ_n, G_m Φ_n)",
            res.sdr1.phi_g,
        )
    )
    steps_payload.append(
        {
            "step": 10,
            "title": "Data Recovery — Eigenvector Back-Expansion",
            "modules": ["SDR1"],
            "sets": ["a-set", "o-set", "f-set", "s-set", "n-set", "m-set", "g-set"],
            "summary": "Reverses the reduction chain to recover full physical g-set mode shapes PHIG: expands o-set via G_o (a→f), inserts zeros on s-set (f→n), and recovers m-set via G_m (n→g).",
            "equation": "Φ_o = G_o Φ_a  →  Φ_s = 0  →  Φ_m = G_m Φ_n  →  Φ_g",
            "metrics": [
                _info_metric("Expansion Chain", f"a({len(res.smp.a_in_f)}) → f({len(res.sce.f_in_n)}) → n({len(uset.n_set)}) → g({uset.ng})", "a → g", "Step-by-step reconstruction of full physical DOF count from the compact a-set modal solution."),
                _info_metric("o-set Recovered", len(res.smp.o_in_f), "o-set", "Omitted DOFs reconstructed via Φ_o = G_o Φ_a."),
                _info_metric("m-set Recovered", len(uset.m_set), "m-set", "MPC dependent DOFs reconstructed via Φ_m = G_m Φ_n."),
            ],
            "matrices": s10_mats,
        }
    )

    # --- STEP 11 ---
    s11_mats = []
    if len(res.sce.s_in_n) > 0:
        s11_mats.append(
            register(
                "Q_g",
                "OQG1 (Modal SPC Reaction Forces)",
                11,
                "SDR2",
                "g-set (Non-zero on s-set)",
                "h-set (Modes)",
                g_lbl,
                mode_lbl,
                "Single-point constraint reaction forces and moments required at constrained s-set DOFs to maintain each mode shape (zero on unconstrained DOFs).",
                "Q_s = K_sf Φ_f - M_sf Φ_f Λ",
                res.sdr2.Q_g,
            )
        )
    if first_cbar is not None and first_cbar.eid in res.sdr2.element_forces:
        s11_mats.append(
            register(
                "oef1_first",
                f"Element Local Nodal Forces (CBAR {first_cbar.eid}: k_e u_e)",
                11,
                "SDR2",
                "Element Local 12-DOF",
                "h-set (Modes)",
                cbar_local_lbl,
                mode_lbl,
                "Local element nodal forces & moments applied BY the nodes ON the element (f_e = k_e u_e at ends A and B). Note: NASTRAN OEF1 engineering beam internal force resultants flip End-A signs so axial tension is positive at both ends.",
                "f_e^{local} = k_e^{local} T_e Φ_{g,e}",
                res.sdr2.element_forces[first_cbar.eid],
            )
        )
    s11_mats.extend(
        [
            register(
                "participation",
                "Γ (Modal Participation Factors)",
                11,
                "MEFFMASS",
                "h-set (Modes)",
                "Rigid-Body 6-DOF",
                mode_lbl,
                rb6_lbl,
                "Coupling between each normal mode and the 6 global rigid-body directions (T1–T3, R1–R3). Quantifies how strongly base excitation in each direction excites each mode.",
                "Γ_{i,d} = (φ_{g,i}^T M_gg d_{g,d}) / m_i",
                res.sdr2.participation,
            ),
            register(
                "effective_mass",
                "MEFFMASS (Modal Effective Mass)",
                11,
                "MEFFMASS",
                "h-set (Modes)",
                "Rigid-Body 6-DOF",
                mode_lbl,
                rb6_lbl,
                "Effective translational mass (T1–T3) and rotational inertia about GRDPNT (R1–R3) in WTMASS-scaled mass units carried by each mode. With no Guyan OMIT and nonsingular M_ff, summing across all n_f modes equals diag((M_ff D_f + M_fs D_s)^T M_ff^{-1} (M_ff D_f + M_fs D_s)) (reducing to diag(D_f^T M_ff D_f) for lumped mass M_fs=0, and to total mass WTMASS·M0 when unconstrained with MPC-compatible rigid motions).",
                "M_{eff,i,d} = (φ_{g,i}^T M_gg d_{g,d})^2 / m_i",
                res.sdr2.effective_mass,
            ),
        ]
    )
    meff_tot = np.sum(res.sdr2.effective_mass, axis=0) if n_modes else np.zeros(6)
    m0_mass_diag = np.diag(res.gpwg.M0) * res.model.wtmass
    meff_pct = np.divide(100.0 * meff_tot, m0_mass_diag, out=np.zeros(6), where=m0_mass_diag > 0.0)
    steps_payload.append(
        {
            "step": 11,
            "title": "Secondary Data Recovery (Forces & Effective Mass)",
            "modules": ["SDR2", "GPF", "MEFFMASS"],
            "sets": ["s-set", "g-set", "h-set (Modes)"],
            "summary": "Computes modal SPC reaction forces (OQG1), CBAR local element nodal forces (k_e u_e), and modal participation factors & modal effective mass (MEFFMASS).",
            "equation": "Q_s = K_sf Φ_f - M_sf Φ_f Λ,    f_e = k_e T_e Φ_{g,e},    M_{eff} = (Φ_g^T M_gg D_g)^2 / m_i",
            "metrics": [
                _info_metric("MEFFMASS Captured T1/T2/T3", f"{meff_tot[0]:.4g} / {meff_tot[1]:.4g} / {meff_tot[2]:.4g}", "g-set / h-set", "Sum of translational modal effective masses (in WTMASS-scaled mass units) captured by extracted modes; with no OMIT and nonsingular M_ff, equals diag((M_ff D_f + M_fs D_s)^T M_ff^{-1} (M_ff D_f + M_fs D_s)) across all n_f modes when rigid motions satisfy MPCs."),
                _info_metric("MEFFMASS Fraction T1/T2/T3", f"{meff_pct[0]:.1f}% / {meff_pct[1]:.1f}% / {meff_pct[2]:.1f}%", "g-set / h-set", "Dimensionless modal effective mass fraction relative to TOTAL model mass (WTMASS · diag(M0), including SPC-fixed boundary mass — matching MSC NASTRAN). Mass attached directly to SPC-fixed grids cannot move, so e.g. a cantilever with equal root and tip masses caps at 50% even with 100% of elastic modes extracted."),
                _info_metric("MEFFMASS Captured R1/R2/R3", f"{meff_tot[3]:.4g} / {meff_tot[4]:.4g} / {meff_tot[5]:.4g}", "g-set / h-set", "Sum of rotational modal effective inertias about GRDPNT (in WTMASS-scaled mass units) captured by extracted modes."),
                _info_metric("Max SPC Reaction |Q_s|", f"{float(np.max(np.abs(res.sdr2.Q_g))):.3e}" if len(res.sce.s_in_n) and n_modes else "0.0 (no SPC)", "s-set", "Peak modal reaction force/moment across all constrained DOFs and extracted modes."),
            ],
            "matrices": s11_mats,
        }
    )

    # --- STEP 12 ---
    steps_payload.append(
        {
            "step": 12,
            "title": "Output File Processing (LAMA, OUGV1 & .f06)",
            "modules": ["OFP"],
            "sets": ["h-set (Modes)", "g-set"],
            "summary": "Formats final SOL 103 deliverables: Real Eigenvalue Summary (LAMA), Real Eigenvectors (OUGV1), GPWG weight summary, and interactive modal results.",
            "equation": "f_i = ω_i / (2π) = √λ_i / (2π)",
            "metrics": [
                _info_metric("Modes Reported (LAMA)", n_modes, "h-set", "Number of normal modes written to the REAL EIGENVALUES table."),
                _info_metric("Output Grids (OUGV1)", len(res.model.grids), "g-set", "Number of structural grids with full 6-DOF eigenvectors recovered."),
            ],
            "matrices": [],
            "f06_text": sol.step12_format_f06_output(res, print_all_modes=(len(res.model.grids) <= 10 and n_modes <= 16)),
        }
    )

    _cache_run(run_id, matrices)

    # Analytical benchmark comparison (filtered & matched by nearest frequency)
    ana_refs = compute_analytical_reference(req, res)
    unused_refs = list(ana_refs) if ana_refs is not None else []

    # Build final modes payload for both the Results panel and 3D Visualizer
    modes_payload = []
    for i in range(n_modes):
        lam = float(res.read.eigenvalues[i])
        is_rb = bool(res.read.is_rigid_body[i])
        is_neg = bool(res.read.is_negative_eig[i])
        freq = float(res.modal.cycles_hz[i])
        omega = float(res.modal.radians[i])
        nodal_disp = []
        for grid in res.model.grids:
            dofs = [uset.dof_index[(grid.gid, c)] for c in range(1, 7)]
            vec = res.sdr1.phi_g[dofs, i]
            nodal_disp.append([0.0 if abs(v) < 1e-13 else float(v) for v in vec])
        ana_desc = None
        ana_hz = None
        ana_err = None
        if unused_refs and not is_neg:
            best_j = min(range(len(unused_refs)), key=lambda j: abs(freq - unused_refs[j][1]))
            cand_desc, cand_hz = unused_refs[best_j]
            diff = abs(freq - cand_hz)
            tol = 1e-2 if cand_hz == 0.0 else 0.05 * cand_hz
            if diff <= tol:
                ana_desc, ana_hz = unused_refs.pop(best_j)
                ana_err = diff if ana_hz == 0.0 else diff / ana_hz
        modes_payload.append(
            {
                "mode_no": i + 1,
                "extraction_order": int(res.read.extraction_order[i]),
                "eigenvalue": lam,
                "radians": omega,
                "cycles_hz": freq,
                "gen_mass": float(res.modal.gen_mass[i]),
                "gen_stiff": float(res.modal.gen_stiff[i]),
                "residual": float(res.read.residuals[i]),
                "is_rigid_body": is_rb,
                "is_negative_eig": is_neg,
                "analytical_desc": ana_desc,
                "analytical_hz": ana_hz,
                "analytical_err": ana_err,
                "nodal_displacements": nodal_disp,
                "meffmass": [float(v) for v in res.sdr2.effective_mass[i]],
            }
        )

    # 3D Model Geometry & Constraint Metadata
    spc_by_gid: Dict[int, List[int]] = {}
    for g_idx in res.sce.s_global:
        gid, comp = uset.index_dof[int(g_idx)]
        spc_by_gid.setdefault(gid, []).append(comp)
    omit_by_gid: Dict[int, List[int]] = {}
    for g_idx in res.smp.o_global:
        gid, comp = uset.index_dof[int(g_idx)]
        omit_by_gid.setdefault(gid, []).append(comp)
    suport_by_gid: Dict[int, List[int]] = {}
    for a_idx in res.rbmg.r_in_a:
        gid, comp = uset.index_dof[int(res.smp.a_global[int(a_idx)])]
        suport_by_gid.setdefault(gid, []).append(comp)

    model_3d = {
        "length": req.length,
        "width_b": b_vis,
        "height_h": h_vis,
        "grids": [
            {
                "gid": g.gid,
                "xyz": list(g.xyz),
                "spc": sorted(spc_by_gid.get(g.gid, [])),
                "omit": sorted(omit_by_gid.get(g.gid, [])),
                "suport": sorted(suport_by_gid.get(g.gid, [])),
            }
            for g in res.model.grids
        ],
        "cbars": [
            {"eid": bar.eid, "ga": bar.ga, "gb": bar.gb, "v": list(bar.v)}
            for bar in res.model.cbars
        ],
        "conm2s": [
            {
                "eid": cm.eid,
                "gid": cm.gid,
                "m": cm.m,
                "offset": list(cm.offset),
                "Ixx": cm.Ixx,
                "Iyy": cm.Iyy,
                "Izz": cm.Izz,
            }
            for cm in res.model.conm2s
        ],
        "mpcs": [
            {"terms": [{"gid": gid, "comp": comp, "coeff": coeff} for gid, comp, coeff in eq.terms]}
            for eq in res.model.mpcs
        ],
    }

    dof_flow = {
        "g": uset.ng,
        "m": len(uset.m_set),
        "n": len(uset.n_set),
        "s": len(res.sce.s_in_n),
        "f": len(res.sce.f_in_n),
        "o": len(res.smp.o_in_f),
        "a": len(res.smp.a_in_f),
        "r": len(res.rbmg.r_in_a),
        "l": len(res.rbmg.l_in_a),
        "h": n_modes,
    }

    payload = {
        "run_id": run_id,
        "title": res.model.title,
        "dof_flow": dof_flow,
        "autospc_count": len(res.sce.autospc_dofs),
        "autospc_warnings": res.sce.autospc_warnings[:20],
        "model_3d": model_3d,
        "steps": steps_payload,
        "modes": modes_payload,
        "has_analytical": ana_refs is not None,
    }
    return run_id, payload


# =============================================================================
# API ENDPOINTS
# =============================================================================

PRESETS: Dict[str, Dict[str, Any]] = {
    "case1_free_free": {
        "label": "Case 1: Free-Free 3D Beam + End Masses (SUPORT)",
        "description": "12-DOF free-free beam with equal rigid end masses & SUPORT check. 6 rigid-body + 6 exact analytical elastic modes.",
        "config": SolveRequest(
            title="Case 1: Free-Free 3D Beam with Equal End Masses (SUPORT)",
            length=1.0,
            num_elements=1,
            section_mode="rect",
            width_b=0.04,
            height_h=0.02,
            material=MaterialConfig(E=2.1e11, nu=0.30, rho=0.0),
            mass_start=MassConfig(m=5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
            mass_end=MassConfig(m=5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
            suports=[DofSelection(gid=1, comps=[1, 2, 3, 4, 5, 6])],
            eigrl=EigrlConfig(nd=12, norm="MASS"),
        ).model_dump(),
    },
    "case2_cantilever_guyan": {
        "label": "Case 2: Cantilever + Guyan Reduction (SPC + OMIT)",
        "description": "Grid 1 clamped (SPC), pure point masses (I_rot=0), massless tip rotations condensed via Guyan reduction (OMIT).",
        "config": SolveRequest(
            title="Case 2: Cantilever Beam + Guyan Reduction (SPC + OMIT)",
            length=1.0,
            num_elements=1,
            section_mode="rect",
            width_b=0.04,
            height_h=0.02,
            material=MaterialConfig(E=2.1e11, nu=0.30, rho=0.0),
            mass_start=MassConfig(m=5.0, Ixx=0.0, Iyy=0.0, Izz=0.0),
            mass_end=MassConfig(m=5.0, Ixx=0.0, Iyy=0.0, Izz=0.0),
            spcs=[DofSelection(gid=1, comps=[1, 2, 3, 4, 5, 6])],
            omits=[DofSelection(gid=-1, comps=[4, 5, 6])],
            eigrl=EigrlConfig(nd=3, norm="MAX"),
        ).model_dump(),
    },
    "case3_mpc_planar": {
        "label": "Case 3: Free-Free Planar Beam + MPC (MCE1/MCE2)",
        "description": "Applies MPC u_x2 + u_x1 = 0 (eliminating axial rigid-body mode via m-set) + planar SPCs (T3, R1, R2).",
        "config": SolveRequest(
            title="Case 3: Free-Free Planar Beam + MPC (MCE1/MCE2 + SCE1)",
            length=1.0,
            num_elements=1,
            section_mode="rect",
            width_b=0.04,
            height_h=0.02,
            material=MaterialConfig(E=2.1e11, nu=0.30, rho=0.0),
            mass_start=MassConfig(m=5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
            mass_end=MassConfig(m=5.0, Ixx=0.05, Iyy=0.04, Izz=0.03),
            mpcs=[
                MPCEquationConfig(
                    terms=[
                        MPCTermConfig(gid=-1, comp=1, coeff=1.0),
                        MPCTermConfig(gid=1, comp=1, coeff=1.0),
                    ]
                )
            ],
            spcs=[DofSelection(gid=1, comps=[3, 4, 5]), DofSelection(gid=-1, comps=[3, 4, 5])],
            eigrl=EigrlConfig(nd=5, norm="MASS"),
        ).model_dump(),
    },
    "case4_large_mesh": {
        "label": "Case 4: Multi-Element Beam (78 DOFs, ARPACK Lanczos)",
        "description": "12-element steel beam (ρ=7850 kg/m³, COUPMASS=+1) with end masses & Guyan interior rotation condensation — showcases large sparse matrices & ARPACK Shift-Invert Lanczos.",
        "config": SolveRequest(
            title="Case 4: 12-Element Beam with End Masses (78 DOFs, ARPACK Lanczos)",
            length=1.5,
            num_elements=12,
            section_mode="rect",
            width_b=0.05,
            height_h=0.025,
            material=MaterialConfig(E=2.1e11, nu=0.30, rho=7850.0),
            mass_start=MassConfig(m=3.0, offset=(0.0, 0.0, 0.0), Ixx=0.02, Iyy=0.02, Izz=0.02),
            mass_end=MassConfig(m=3.0, offset=(0.0, 0.0, 0.0), Ixx=0.02, Iyy=0.02, Izz=0.02),
            omit_interior_rotations=False,
            suports=[DofSelection(gid=1, comps=[1, 2, 3, 4, 5, 6])],
            eigrl=EigrlConfig(nd=14, norm="MASS"),
            params=ParamConfig(coupmass=1, wtmass=1.0, autospc=True, epzero=1e-8, grdpnt=0),
        ).model_dump(),
    },
}


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {"presets": PRESETS}


@app.get("/api/backends")
def get_backends() -> Dict[str, Any]:
    info = dict(_nastran_rs.backend_info()) if RUST_AVAILABLE else None
    return {
        "python": True,
        "rust": RUST_AVAILABLE,
        "rust_info": info,
        "diagnostic_max_dofs": DIAGNOSTIC_MAX_DOFS,
        "python_max_elements": PYTHON_MAX_ELEMENTS,
    }


@app.post("/api/solve")
def solve_model(req: SolveRequest) -> Dict[str, Any]:
    try:
        if req.backend == "rust":
            return _solve_rust(req)
        model, b_vis, h_vis = build_nastran_model(req)
        res = sol.run_sol103(model)
        _, payload = assemble_educational_payload(req, res, b_vis, h_vis)
        payload["backend"] = "python"
        payload["solve_mode"] = "diagnostic"
        return payload
    except HTTPException:
        raise
    except (ValueError, ZeroDivisionError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal solver error: {exc}") from exc


# =============================================================================
# RUST BACKEND: single worker lock, Diagnostic / Production modes, binary streams
# =============================================================================

#: Serializes every Rust solve. Each solve builds its own rayon pool sized to the machine,
#: so running two at once would only oversubscribe cores; queueing is the right policy.
RUST_SOLVE_LOCK = threading.Lock()
RUST_RUN_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
RUST_RUN_CACHE_LOCK = threading.Lock()
MAX_RUST_RUNS = 6


def _require_rust() -> None:
    if not RUST_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="Rust backend (_nastran_rs) is not installed; run `maturin develop --release`.",
        )


def _rust_solve_locked(fn, *args, **kwargs):
    """Run one Rust solve under the single worker lock."""
    with RUST_SOLVE_LOCK:
        return fn(*args, **kwargs)


def _cache_rust_run(entry: Dict[str, Any]) -> str:
    run_id = uuid.uuid4().hex[:12]
    with RUST_RUN_CACHE_LOCK:
        RUST_RUN_CACHE[run_id] = entry
        RUST_RUN_CACHE.move_to_end(run_id)
        while len(RUST_RUN_CACHE) > MAX_RUST_RUNS:
            RUST_RUN_CACHE.popitem(last=False)
    return run_id


def _get_rust_run(run_id: str) -> Dict[str, Any]:
    with RUST_RUN_CACHE_LOCK:
        entry = RUST_RUN_CACHE.get(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Rust run expired from cache; solve again.")
    return entry


def _rust_summary(run_id: str, res: Any, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Small JSON summary of a Rust result: O(n_modes) scalars, never O(n_dofs) arrays."""
    n_modes = int(res.n_modes)
    freqs = res.frequencies_hz
    eigs = res.eigenvalues
    rb = res.is_rigid_body
    neg = res.is_negative_eig
    resid = res.residuals
    modes = [
        {
            "mode_no": i + 1,
            "eigenvalue": float(eigs[i]),
            "cycles_hz": float(freqs[i]),
            "residual": float(resid[i]),
            "is_rigid_body": bool(rb[i]),
            "is_negative_eig": bool(neg[i]),
        }
        for i in range(n_modes)
    ]
    out = {
        "run_id": run_id,
        "backend": "rust",
        "solve_mode": "production",
        "title": res.title,
        "n_g_dofs": int(res.n_g_dofs),
        "n_grids": int(len(res.grid_ids)),
        "n_modes": n_modes,
        "modes": modes,
        "sturm_status": res.sturm_status,
        "sturm_detail": res.sturm_detail,
        "solver_used": res.solver_used,
        "max_m_ortho_err": float(res.max_m_ortho_err),
        "warnings": list(res.warnings)[:20],
        "stream": {
            "mesh": f"/api/rust/runs/{run_id}/mesh.bin",
            "mode": f"/api/rust/runs/{run_id}/modes/{{mode_no}}.bin",
            "format": "mesh.bin: u32 header [magic 'NRVM', version, n_nodes, n_line_idx, n_tri_idx] "
            "+ f32 positions[3n] + u32 lines + u32 tris; modes/{k}.bin: f32 Basic translations[3n] "
            "(little-endian).",
        },
        "downloads": {fmt: f"/api/rust/runs/{run_id}/download/{fmt}" for fmt in DOWNLOAD_FORMATS},
    }
    if extra:
        out.update(extra)
    return out


def _dual_mode_check(py_res: sol.Sol103Result, rust_res: Any) -> Dict[str, Any]:
    """Shared-invariant cross-check between the Python oracle and the Rust core."""
    lam_p = np.asarray(py_res.read.eigenvalues, dtype=float)
    lam_r = np.asarray(rust_res.eigenvalues, dtype=float)
    n = min(len(lam_p), len(lam_r))
    rb_p = int(np.sum(py_res.read.is_rigid_body))
    rb_r = int(np.sum(rust_res.is_rigid_body))
    scale = max(float(np.max(np.abs(lam_p[:n]))) if n else 1.0, 1e-300)
    elastic = ~np.asarray(rust_res.is_rigid_body[:n], dtype=bool)
    if n and np.any(elastic):
        rel = np.abs(lam_r[:n] - lam_p[:n])[elastic] / np.maximum(np.abs(lam_p[:n])[elastic], 1e-12 * scale)
        max_rel = float(np.max(rel))
    else:
        max_rel = 0.0
    passed = len(lam_p) == len(lam_r) and rb_p == rb_r and max_rel <= 1e-6
    return {
        "n_modes_python": int(len(lam_p)),
        "n_modes_rust": int(len(lam_r)),
        "rigid_body_python": rb_p,
        "rigid_body_rust": rb_r,
        "max_rel_elastic_eig_diff": max_rel,
        "passed": bool(passed),
    }


def _solve_rust(req: SolveRequest) -> Dict[str, Any]:
    _require_rust()
    mode = req.resolved_mode()
    model, b_vis, h_vis = build_nastran_model(req)
    if mode == "diagnostic":
        rust_res = _rust_solve_locked(
            _nastran_rs.run_sol103, model, dense_threshold=req.dense_threshold, diagnostic=True
        )
        # The educational inspector (KGG, GM, KFF, GO, L, D, ...) comes from the dense Python
        # oracle; the Rust eigen-solution is reported alongside and cross-checked.
        py_res = sol.run_sol103(model)
        _, payload = assemble_educational_payload(req, py_res, b_vis, h_vis)
        payload["backend"] = "rust"
        payload["solve_mode"] = "diagnostic"
        payload["diagnostic_source"] = "sol103_beam.py"
        run_id = _cache_rust_run({"result": rust_res, "subcase_id": 1})
        payload["rust"] = _rust_summary(run_id, rust_res, {"solve_mode": "diagnostic"})
        payload["dual_check"] = _dual_mode_check(py_res, rust_res)
        return payload
    rust_res = _rust_solve_locked(_nastran_rs.run_sol103, model, dense_threshold=req.dense_threshold)
    run_id = _cache_rust_run({"result": rust_res, "subcase_id": 1})
    return _rust_summary(run_id, rust_res)


@app.get("/api/rust/runs/{run_id}")
def get_rust_run(run_id: str) -> Dict[str, Any]:
    entry = _get_rust_run(run_id)
    return _rust_summary(run_id, entry["result"])


@app.get("/api/rust/runs/{run_id}/mesh.bin")
def get_rust_mesh(run_id: str) -> Response:
    res = _get_rust_run(run_id)["result"]
    return Response(content=res.mesh_bytes(), media_type="application/octet-stream")


@app.get("/api/rust/runs/{run_id}/modes/{mode_no}.bin")
def get_rust_mode(run_id: str, mode_no: int) -> Response:
    res = _get_rust_run(run_id)["result"]
    if not 1 <= mode_no <= res.n_modes:
        raise HTTPException(status_code=404, detail=f"Mode {mode_no} not in 1..{res.n_modes}.")
    return Response(content=res.mode_bytes(mode_no - 1), media_type="application/octet-stream")


DOWNLOAD_FORMATS = ("f06", "op2", "bin", "npz", "h5")


@app.get("/api/rust/runs/{run_id}/download/{fmt}")
def download_rust_run(run_id: str, fmt: str) -> FileResponse:
    if fmt not in DOWNLOAD_FORMATS:
        raise HTTPException(status_code=404, detail=f"Unknown format {fmt!r}; use one of {DOWNLOAD_FORMATS}.")
    entry = _get_rust_run(run_id)
    res, sid = entry["result"], int(entry.get("subcase_id", 1))
    tmp = Path(tempfile.mkdtemp(prefix="nastran_rs_"))
    cleanup = BackgroundTask(shutil.rmtree, tmp, ignore_errors=True)
    try:
        out = tmp / f"sol103_{run_id}.{fmt}"
        if fmt == "f06":
            res.write_f06(out)
        elif fmt == "op2":
            res.write_op2(out, subcase_id=sid)
        elif fmt == "bin":
            res.write_binary(out)
        elif fmt == "npz":
            npy_dir = tmp / "npy"
            with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
                for f in res.write_npy(npy_dir):
                    zf.write(f, arcname=Path(f).name)
        else:
            import nastran_io

            nastran_io.write_hdf5([(sid, res)], out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return FileResponse(out, filename=out.name, media_type="application/octet-stream", background=cleanup)


# -----------------------------------------------------------------------------
# Asynchronous BDF jobs: queued on RUST_SOLVE_LOCK, phase progress, cooperative cancel
# -----------------------------------------------------------------------------

class RustJobRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    bdf: str = Field(..., min_length=1, max_length=200_000_000)
    dense_threshold: int = Field(500, ge=0, le=10_000_000)
    num_threads: Optional[int] = Field(None, ge=1, le=1024)


class RustJob:
    def __init__(self, req: RustJobRequest) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.req = req
        self.status = "queued"  # queued -> running -> done | error | cancelled
        self.events: List[Dict[str, Any]] = []
        self.fraction = 0.0
        self.error: Optional[str] = None
        self.runs: List[Dict[str, Any]] = []
        self.token = _nastran_rs.CancellationToken()
        self.created = time.time()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name=f"rust-job-{self.id}", daemon=True)

    def _progress(self, step: int, phase: str, detail: str, fraction: float) -> None:
        with self.lock:
            self.events.append({"step": step, "phase": phase, "detail": detail, "fraction": fraction})
            del self.events[:-200]
            self.fraction = fraction

    def _run(self) -> None:
        try:
            with RUST_SOLVE_LOCK:
                if self.token.cancelled:
                    raise _nastran_rs.SolveCancelled("cancelled while queued")
                with self.lock:
                    self.status = "running"
                subcases = _nastran_rs.run_bdf_str(
                    self.req.bdf,
                    dense_threshold=self.req.dense_threshold,
                    num_threads=self.req.num_threads,
                    progress=self._progress,
                    cancel_token=self.token,
                )
            runs = []
            for sc in subcases:
                run_id = _cache_rust_run({"result": sc.result, "subcase_id": int(sc.subcase_id)})
                runs.append({"subcase_id": int(sc.subcase_id), "label": sc.label, "run_id": run_id})
            with self.lock:
                self.runs = runs
                self.status = "done"
                self.fraction = 1.0
        except _nastran_rs.SolveCancelled as exc:
            with self.lock:
                self.status = "cancelled"
                self.error = str(exc)
        except Exception as exc:  # parse errors, USER FATAL messages, ...
            with self.lock:
                self.status = "error"
                self.error = str(exc)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.id,
                "status": self.status,
                "fraction": self.fraction,
                "events": list(self.events[-50:]),
                "error": self.error,
                "runs": list(self.runs),
                "cancel_requested": bool(self.token.cancelled),
            }


RUST_JOBS: "OrderedDict[str, RustJob]" = OrderedDict()
RUST_JOBS_LOCK = threading.Lock()
MAX_RUST_JOBS = 32


@app.post("/api/rust/jobs")
def create_rust_job(req: RustJobRequest) -> Dict[str, Any]:
    _require_rust()
    job = RustJob(req)
    with RUST_JOBS_LOCK:
        RUST_JOBS[job.id] = job
        while len(RUST_JOBS) > MAX_RUST_JOBS:
            oldest_id, oldest = next(iter(RUST_JOBS.items()))
            if oldest.status in ("queued", "running"):
                break
            RUST_JOBS.pop(oldest_id)
    job.thread.start()
    return job.snapshot()


def _get_job(job_id: str) -> RustJob:
    with RUST_JOBS_LOCK:
        job = RUST_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job {job_id!r}.")
    return job


@app.get("/api/rust/jobs/{job_id}")
def get_rust_job(job_id: str) -> Dict[str, Any]:
    return _get_job(job_id).snapshot()


@app.post("/api/rust/jobs/{job_id}/cancel")
def cancel_rust_job(job_id: str) -> Dict[str, Any]:
    job = _get_job(job_id)
    job.token.cancel()
    return job.snapshot()


def _get_matrix(run_id: str, matrix_id: str) -> StoredMatrix:
    run = RUN_CACHE.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run expired from cache; click Run SOL 103 again.")
    mat = run.get(matrix_id)
    if mat is None:
        raise HTTPException(status_code=404, detail=f"Matrix '{matrix_id}' not found in run.")
    return mat


@app.get("/api/runs/{run_id}/matrix/{matrix_id}/slice")
def get_matrix_slice(
    run_id: str,
    matrix_id: str,
    r0: int = Query(0, ge=0),
    r1: int = Query(20, ge=1),
    c0: int = Query(0, ge=0),
    c1: int = Query(20, ge=1),
) -> Dict[str, Any]:
    """Return a paginated window of a (potentially large) matrix with DOF labels."""
    sm = _get_matrix(run_id, matrix_id)
    rows, cols = sm.data.shape
    r0_c = min(r0, rows)
    r1_c = min(max(r1, r0_c), rows, r0_c + 60)
    c0_c = min(c0, cols)
    c1_c = min(max(c1, c0_c), cols, c0_c + 60)
    sub = sm.data[r0_c:r1_c, c0_c:c1_c]
    return {
        "meta": sm.metadata(),
        "r0": r0_c,
        "r1": r1_c,
        "c0": c0_c,
        "c1": c1_c,
        "row_labels": sm.row_labels[r0_c:r1_c],
        "col_labels": sm.col_labels[c0_c:c1_c],
        "values": sub.tolist(),
    }


@app.get("/api/runs/{run_id}/matrix/{matrix_id}/heatmap")
def get_matrix_heatmap(
    run_id: str,
    matrix_id: str,
    max_dim: int = Query(120, ge=16, le=256),
) -> Dict[str, Any]:
    """
    Return a sparsity/signed-magnitude heatmap representation suitable for fast
    HTML5 canvas rendering of arbitrarily large matrices. When rows/cols exceed
    `max_dim`, each bin preserves the entry with largest absolute magnitude so
    sparse non-zero entries are never lost by averaging!
    """
    sm = _get_matrix(run_id, matrix_id)
    arr = sm.data
    rows, cols = arr.shape
    if rows == 0 or cols == 0:
        return {"meta": sm.metadata(), "downsampled": False, "grid_rows": 0, "grid_cols": 0, "values": []}

    if rows <= max_dim and cols <= max_dim:
        return {
            "meta": sm.metadata(),
            "downsampled": False,
            "grid_rows": rows,
            "grid_cols": cols,
            "row_labels": sm.row_labels,
            "col_labels": sm.col_labels,
            "values": arr.tolist(),
        }

    # Magnitude-preserving block downsampling for large matrices
    gr = min(rows, max_dim)
    gc = min(cols, max_dim)
    r_edges = np.linspace(0, rows, gr + 1, dtype=int)
    c_edges = np.linspace(0, cols, gc + 1, dtype=int)
    out = np.zeros((gr, gc), dtype=float)
    for bi in range(gr):
        ra, rb = r_edges[bi], max(r_edges[bi + 1], r_edges[bi] + 1)
        for bj in range(gc):
            ca, cb = c_edges[bj], max(c_edges[bj + 1], c_edges[bj] + 1)
            blk = arr[ra:rb, ca:cb]
            flat_idx = int(np.argmax(np.abs(blk)))
            out[bi, bj] = float(blk.flat[flat_idx])

    return {
        "meta": sm.metadata(),
        "downsampled": True,
        "grid_rows": gr,
        "grid_cols": gc,
        "row_edges": r_edges.tolist(),
        "col_edges": c_edges.tolist(),
        "values": out.tolist(),
    }


@app.get("/api/runs/{run_id}/matrix/{matrix_id}/entry")
def get_matrix_entry(
    run_id: str,
    matrix_id: str,
    r: int = Query(0, ge=0),
    c: int = Query(0, ge=0),
) -> Dict[str, Any]:
    sm = _get_matrix(run_id, matrix_id)
    rows, cols = sm.data.shape
    if r >= rows or c >= cols:
        raise HTTPException(status_code=400, detail="Index out of bounds.")
    return {
        "r": r,
        "c": c,
        "row_label": sm.row_labels[r],
        "col_label": sm.col_labels[c],
        "value": float(sm.data[r, c]),
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/production")
def serve_production() -> FileResponse:
    """Rust Production-mode viewer (BDF jobs + binary mode-shape streaming)."""
    return FileResponse(WEB_DIR / "production.html")


app.mount("/vendor", StaticFiles(directory=str(WEB_DIR / "vendor")), name="vendor")
app.mount("/js", StaticFiles(directory=str(WEB_DIR / "js")), name="js")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
