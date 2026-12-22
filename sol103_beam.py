#!/usr/bin/env python3
"""
NASTRAN SOL 103 (Normal Modes Analysis) — NumPy / SciPy Reference Implementation
================================================================================

Implements all 12 steps of NASTRAN SOL 103 (SEMODES / MODES) using NumPy arrays
and SciPy linear algebra / sparse eigensolver routines wherever available:
  - Matrix/vector storage & operations: `numpy.ndarray` (`@`, `.T`, `np.ix_`)
  - Linear solves & factorizations:     `scipy.linalg.lu_factor/lu_solve` (MCE1),
                                        `scipy.linalg.solve(..., assume_a='sym'/'pos')` (SMP1, RBMG),
                                        `scipy.linalg.ldl` (DCMP Bunch-Kaufman & Sturm sequence)
  - Small symmetric eigensolves:        `scipy.linalg.eigh` (GPWG, GPSP, Sturm inertia)
  - Generalized modal eigensolvers:     `scipy.sparse.linalg.eigsh` (Shift-and-Invert Lanczos / EIGRL)
                                        and `scipy.linalg.eigh` (full-spectrum Householder/Givens / EIGR)

Every phase is labeled with `# STEP N:` comments matching the numbered sections
in `NASTRAN_SOL103_REVIEW.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DOF_LABELS = ("T1", "T2", "T3", "R1", "R2", "R3")


def skew3(r: np.ndarray) -> np.ndarray:
    """Skew-symmetric cross-product matrix [r]_x such that [r]_x @ w == np.cross(r, w)."""
    rx, ry, rz = r
    return np.array(
        [
            [0.0, -rz, ry],
            [rz, 0.0, -rx],
            [-ry, rx, 0.0],
        ],
        dtype=float,
    )


def symmetrize(a: np.ndarray) -> np.ndarray:
    """Enforce exact floating-point symmetry: 0.5 * (A + A^T)."""
    return 0.5 * (a + a.T)


def rectangular_torsion_J(b: float, h: float) -> float:
    """
    Roark's rectangular Saint-Venant torsion constant J (symmetric in b, h).
    For b/h = 2 (r = 0.5), yields J = 0.2288802 * b * h^3 (within 0.09% of
    the exact Saint-Venant infinite series 0.22868 * b * h^3).
    """
    long_s, short_s = max(b, h), min(b, h)
    r = short_s / long_s
    return float(long_s * (short_s**3) * (1.0 / 3.0 - 0.21 * r * (1.0 - (r**4) / 12.0)))


def _equilibrated_eigh(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Diagonal congruence equilibration S A S (S = diag(1 / sqrt(|A_ii|))) followed by
    `scipy.linalg.eigh`. Makes singularity/rank tests completely independent of unit
    system (e.g. meters vs. micrometers, N/m vs. N*m/rad) and tiny MPC coefficients.
    """
    A_sym = symmetrize(A)
    n = A_sym.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((0, 0))
    diag_abs = np.abs(np.diag(A_sym))
    row_max = np.max(np.abs(A_sym), axis=1)
    scale = np.where(diag_abs > 0.0, diag_abs, row_max)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    s_vec = np.where(scale > 0.0, 1.0 / np.sqrt(safe_scale), 1.0)
    A_eq = symmetrize((s_vec[:, np.newaxis] * A_sym) * s_vec[np.newaxis, :])
    return la.eigh(A_eq)


def sturm_count_ldl(K_aa: np.ndarray, M_aa: np.ndarray, sigma: float) -> int:
    """
    NASTRAN DCMP + Sturm Sequence Check (Sylvester's Law of Inertia):
    Applies diagonal congruence equilibration S K_sigma S (which preserves exact inertia
    by Sylvester's Law while preventing stiff axial pivots from masking soft bending pivots),
    factors via Bunch-Kaufman LDL^T (`scipy.linalg.ldl`), and strictly counts negative
    eigenvalues (d < 0) of the block-diagonal factor D, yielding the exact number of
    eigenvalues strictly below `sigma` without tolerance-induced undercounting.
    """
    K_sigma = symmetrize(K_aa - sigma * M_aa)
    diag_scale = np.abs(np.diag(K_aa)) + abs(sigma) * np.abs(np.diag(M_aa))
    safe_diag = np.where(diag_scale > 0.0, diag_scale, 1.0)
    s_vec = np.where(diag_scale > 0.0, 1.0 / np.sqrt(safe_diag), 1.0)
    K_eq = symmetrize((s_vec[:, np.newaxis] * K_sigma) * s_vec[np.newaxis, :])
    _, d_blk, _ = la.ldl(K_eq, lower=True)
    # D is symmetric block-diagonal (1x1 and 2x2 blocks); eigvalsh gives exact inertia
    d_eigs = la.eigvalsh(symmetrize(d_blk))
    return int(np.sum(d_eigs < 0.0))


# =============================================================================
# STEP 1: INPUT FILE PROCESSING, GEOMETRY, COORDINATE SYSTEMS & DOF MAPPING
# (NASTRAN DMAP Modules: IFP, GP1-GP4, TA1)
# =============================================================================

@dataclass
class Grid:
    gid: int
    xyz: Tuple[float, float, float]
    ps: Sequence[int] = ()  # Permanent SPC components (1..6)


@dataclass
class Mat1:
    mid: int
    E: float
    nu: float
    rho: float = 0.0

    @property
    def G(self) -> float:
        if self.nu <= -1.0:
            raise ValueError(f"Invalid MAT1 Poisson's ratio nu={self.nu}: must be > -1.0.")
        return self.E / (2.0 * (1.0 + self.nu))


@dataclass
class PBar:
    pid: int
    mid: int
    A: float
    Iz: float  # I1 in NASTRAN (bending in element xy plane)
    Iy: float  # I2 in NASTRAN (bending in element xz plane)
    J: float   # Torsional constant


@dataclass
class CBar:
    eid: int
    pid: int
    ga: int
    gb: int
    v: Tuple[float, float, float] = (0.0, 1.0, 0.0)  # Orientation vector


@dataclass
class Conm2:
    eid: int
    gid: int
    m: float
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    Ixx: float = 0.0
    Iyy: float = 0.0
    Izz: float = 0.0
    Iyx: float = 0.0
    Izx: float = 0.0
    Izy: float = 0.0


@dataclass
class MPCEquation:
    """Linear homogeneous equation sum(coeff * u_{gid, comp}) = 0. First term is dependent (m-set)."""
    terms: List[Tuple[int, int, float]]  # [(gid, comp 1..6, coeff), ...]


@dataclass
class EigrlCard:
    v1: Optional[float] = None   # Lower frequency bound (Hz)
    v2: Optional[float] = None   # Upper frequency bound (Hz)
    nd: Optional[int] = None     # Number of desired roots
    norm: str = "MASS"           # "MASS" or "MAX"


@dataclass
class NastranModel:
    title: str
    grids: List[Grid]
    materials: Dict[int, Mat1]
    pbars: Dict[int, PBar]
    cbars: List[CBar]
    conm2s: List[Conm2]
    spcs: List[Tuple[int, Sequence[int]]] = field(default_factory=list)
    mpcs: List[MPCEquation] = field(default_factory=list)
    omits: List[Tuple[int, Sequence[int]]] = field(default_factory=list)
    suports: List[Tuple[int, Sequence[int]]] = field(default_factory=list)
    eigrl: EigrlCard = field(default_factory=EigrlCard)
    coupmass: int = -1           # PARAM,COUPMASS: -1 (lumped default), +1 (consistent)
    wtmass: float = 1.0          # PARAM,WTMASS
    autospc: bool = True         # PARAM,AUTOSPC
    epzero: float = 1e-8         # PARAM,EPZERO (GPSP threshold)
    grdpnt: int = 0              # PARAM,GRDPNT (0 = basic origin)


@dataclass
class USetTable:
    """NASTRAN USET DOF mapping table produced in Step 1 (GP4)."""
    ng: int
    dof_index: Dict[Tuple[int, int], int]  # (gid, comp 1..6) -> global g-set index
    index_dof: List[Tuple[int, int]]       # global g-set index -> (gid, comp 1..6)
    g_set: np.ndarray
    m_set: np.ndarray
    n_set: np.ndarray
    s_user_set: np.ndarray
    o_user_set: np.ndarray
    r_user_set: np.ndarray


def step1_process_input_and_uset(model: NastranModel) -> USetTable:
    """
    STEP 1 (IFP, GP1-GP4, TA1):
    Validate core model parameters, build internal grid ordering and DOF index
    mapping (g-set), and enforce NASTRAN GP4 mutual exclusivity among leaf sets
    m-set (MPC), s-set (SPC + GRID PS), o-set (OMIT), and r-set (SUPORT).
    """
    if model.wtmass <= 0.0:
        raise ValueError(f"PARAM,WTMASS must be > 0 (got {model.wtmass}).")
    if not (0.0 < model.epzero < 1.0):
        raise ValueError(f"PARAM,EPZERO must lie in (0, 1) (got {model.epzero}).")
    if model.eigrl.nd is not None and model.eigrl.nd < 1:
        raise ValueError(f"EIGRL ND must be >= 1 (got {model.eigrl.nd}).")
    if (
        model.eigrl.v1 is not None
        and model.eigrl.v2 is not None
        and model.eigrl.v1 >= model.eigrl.v2
    ):
        raise ValueError(
            f"EIGRL frequency range invalid: V1 ({model.eigrl.v1}) must be strictly less than V2 ({model.eigrl.v2})."
        )

    dof_index: Dict[Tuple[int, int], int] = {}
    index_dof: List[Tuple[int, int]] = []
    idx = 0
    for grid in model.grids:
        for comp in range(1, 7):
            dof_index[(grid.gid, comp)] = idx
            index_dof.append((grid.gid, comp))
            idx += 1

    ng = idx
    g_set = np.arange(ng, dtype=int)

    # First term of each MPC equation is dependent (m-set), per NASTRAN convention
    m_flags: set[int] = set()
    for eq_idx, eq in enumerate(model.mpcs):
        if not eq.terms:
            raise ValueError(f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} has no terms.")
        dep_gid, dep_comp, dep_coeff = eq.terms[0]
        if abs(dep_coeff) == 0.0:
            raise ValueError(
                f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} dependent term "
                f"G{dep_gid}:{DOF_LABELS[dep_comp - 1]} has zero coefficient."
            )
        seen_in_eq: set[Tuple[int, int]] = set()
        for gid, comp, _ in eq.terms:
            if (gid, comp) in seen_in_eq:
                raise ValueError(
                    f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} references DOF "
                    f"G{gid}:{DOF_LABELS[comp - 1]} more than once."
                )
            seen_in_eq.add((gid, comp))
        dep_idx = dof_index[(dep_gid, dep_comp)]
        if dep_idx in m_flags:
            raise ValueError(
                f"USER FATAL MESSAGE 2101 (GP4): DOF G{dep_gid}:{DOF_LABELS[dep_comp - 1]} "
                f"is listed as dependent (m-set) in multiple MPC equations (MPC #{eq_idx + 1})."
            )
        m_flags.add(dep_idx)
    m_set = np.array(sorted(m_flags), dtype=int)
    n_set = np.array([i for i in range(ng) if i not in m_flags], dtype=int)

    # User SPCs (SPC cards + permanent GRID PS constraints)
    s_flags = {dof_index[(g.gid, c)] for g in model.grids for c in g.ps}
    s_flags.update(dof_index[(gid, c)] for gid, comps in model.spcs for c in comps)
    s_user_set = np.array(sorted(s_flags), dtype=int)

    # User OMITs (o-set) and SUPORTs (r-set)
    o_flags = {dof_index[(gid, c)] for gid, comps in model.omits for c in comps}
    r_flags = {dof_index[(gid, c)] for gid, comps in model.suports for c in comps}
    o_user_set = np.array(sorted(o_flags), dtype=int)
    r_user_set = np.array(sorted(r_flags), dtype=int)

    # Enforce NASTRAN GP4 mutual exclusivity among leaf sets (m, s, o, r)
    def _fmt_dofs(indices: set[int]) -> str:
        return ", ".join(
            f"G{index_dof[i][0]}:{DOF_LABELS[index_dof[i][1] - 1]}" for i in sorted(indices)
        )

    set_pairs = [
        (m_flags, "m-set (MPC dependent)", s_flags, "s-set (SPC)"),
        (m_flags, "m-set (MPC dependent)", o_flags, "o-set (OMIT)"),
        (m_flags, "m-set (MPC dependent)", r_flags, "r-set (SUPORT)"),
        (s_flags, "s-set (SPC)", o_flags, "o-set (OMIT)"),
        (s_flags, "s-set (SPC)", r_flags, "r-set (SUPORT)"),
        (o_flags, "o-set (OMIT)", r_flags, "r-set (SUPORT)"),
    ]
    for set_a, name_a, set_b, name_b in set_pairs:
        overlap = set_a & set_b
        if overlap:
            raise ValueError(
                f"USER FATAL MESSAGE 2101 (GP4): DOF(s) {_fmt_dofs(overlap)} appear in both "
                f"{name_a} and {name_b}. In NASTRAN, mutually exclusive sets (m, s, o, r) "
                f"cannot overlap — remove the conflicting constraint or MPC equation."
            )

    return USetTable(
        ng=ng,
        dof_index=dof_index,
        index_dof=index_dof,
        g_set=g_set,
        m_set=m_set,
        n_set=n_set,
        s_user_set=s_user_set,
        o_user_set=o_user_set,
        r_user_set=r_user_set,
    )


# =============================================================================
# STEP 2: ELEMENT STIFFNESS & MASS MATRIX GENERATION
# (NASTRAN DMAP Module: EMG)
# =============================================================================

@dataclass
class ElementRecord:
    eid: int
    etype: str
    dof_indices: np.ndarray
    k_local: np.ndarray
    m_local: np.ndarray
    T_e: np.ndarray
    k_global: np.ndarray
    m_global: np.ndarray


def _cbar_local_stiffness(E: float, G: float, A: float, Iz: float, Iy: float, J: float, L: float) -> np.ndarray:
    """12x12 local Euler-Bernoulli CBAR stiffness matrix (ux, uy, uz, rx, ry, rz per node)."""
    L3 = L**3
    if not np.isfinite(L3) or L3 <= 0.0:
        raise ValueError(f"Invalid CBAR element length L={L}: L^3 underflowed or is non-positive.")
    k = np.zeros((12, 12), dtype=float)

    # Axial (0, 6)
    ea = E * A / L
    k[np.ix_([0, 6], [0, 6])] = ea * np.array([[1.0, -1.0], [-1.0, 1.0]])

    # Torsion (3, 9)
    gj = G * J / L
    k[np.ix_([3, 9], [3, 9])] = gj * np.array([[1.0, -1.0], [-1.0, 1.0]])

    # Bending in local xy-plane: [uy1=1, rz1=5, uy2=7, rz2=11], theta_z = +du_y/dx
    xy = [1, 5, 7, 11]
    k[np.ix_(xy, xy)] = (E * Iz / L**3) * np.array(
        [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L**2, -6.0 * L, 2.0 * L**2],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L**2, -6.0 * L, 4.0 * L**2],
        ]
    )

    # Bending in local xz-plane: [uz1=2, ry1=4, uz2=8, ry2=10], theta_y = -du_z/dx
    xz = [2, 4, 8, 10]
    k[np.ix_(xz, xz)] = (E * Iy / L**3) * np.array(
        [
            [12.0, -6.0 * L, -12.0, -6.0 * L],
            [-6.0 * L, 4.0 * L**2, 6.0 * L, 2.0 * L**2],
            [-12.0, 6.0 * L, 12.0, 6.0 * L],
            [-6.0 * L, 2.0 * L**2, 6.0 * L, 4.0 * L**2],
        ]
    )
    return k


def _cbar_local_mass(rho: float, A: float, Iz: float, Iy: float, L: float, coupmass: int) -> np.ndarray:
    """12x12 local CBAR mass matrix: lumped (COUPMASS=-1) or consistent (COUPMASS=+1)."""
    m = np.zeros((12, 12), dtype=float)
    total_mass = rho * A * L
    if total_mass == 0.0:
        return m

    if coupmass <= 0:
        # NASTRAN default lumped mass (PARAM,COUPMASS <= 0): half beam mass on each node's translational DOFs
        for idx in (0, 1, 2, 6, 7, 8):
            m[idx, idx] = 0.5 * total_mass
        return m

    # Coupled / consistent mass matrix
    m[np.ix_([0, 6], [0, 6])] = (total_mass / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
    jm = rho * (Iy + Iz) * L
    m[np.ix_([3, 9], [3, 9])] = (jm / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])

    xy = [1, 5, 7, 11]
    m[np.ix_(xy, xy)] = (total_mass / 420.0) * np.array(
        [
            [156.0, 22.0 * L, 54.0, -13.0 * L],
            [22.0 * L, 4.0 * L**2, 13.0 * L, -3.0 * L**2],
            [54.0, 13.0 * L, 156.0, -22.0 * L],
            [-13.0 * L, -3.0 * L**2, -22.0 * L, 4.0 * L**2],
        ]
    )

    xz = [2, 4, 8, 10]
    m[np.ix_(xz, xz)] = (total_mass / 420.0) * np.array(
        [
            [156.0, -22.0 * L, 54.0, 13.0 * L],
            [-22.0 * L, 4.0 * L**2, -13.0 * L, -3.0 * L**2],
            [54.0, -13.0 * L, 156.0, 22.0 * L],
            [13.0 * L, -3.0 * L**2, 22.0 * L, 4.0 * L**2],
        ]
    )
    return m


def _cbar_transform(xa: Sequence[float], xb: Sequence[float], v_vec: Sequence[float]) -> Tuple[float, np.ndarray]:
    """Build 12x12 local-from-global transformation matrix T_e using scipy.linalg.block_diag."""
    dx = np.asarray(xb, dtype=float) - np.asarray(xa, dtype=float)
    L = float(np.linalg.norm(dx))
    if L <= 0.0:
        raise ValueError("Zero-length CBAR element.")
    ex = dx / L
    v_arr = np.asarray(v_vec, dtype=float)
    v_norm = float(np.linalg.norm(v_arr))
    if v_norm <= 0.0:
        raise ValueError("CBAR orientation vector v must be non-zero.")
    ez_raw = np.cross(ex, v_arr)
    ez_norm = float(np.linalg.norm(ez_raw))
    if ez_norm <= 1e-6 * v_norm:
        raise ValueError("CBAR orientation vector v is collinear with beam axis.")
    ez = ez_raw / ez_norm
    ey = np.cross(ez, ex)
    R = np.vstack([ex, ey, ez])
    T_e = la.block_diag(R, R, R, R)
    return L, T_e


def _conm2_mass_matrix(cm: Conm2) -> np.ndarray:
    """6x6 CONM2 concentrated mass matrix including CG offset and inertia tensor."""
    m = cm.m
    rx = skew3(np.asarray(cm.offset, dtype=float))
    I_cg = np.array(
        [
            [cm.Ixx, -cm.Iyx, -cm.Izx],
            [-cm.Iyx, cm.Iyy, -cm.Izy],
            [-cm.Izx, -cm.Izy, cm.Izz],
        ],
        dtype=float,
    )
    M = np.zeros((6, 6), dtype=float)
    M[:3, :3] = m * np.eye(3)
    M[:3, 3:] = -m * rx
    M[3:, :3] = m * rx
    M[3:, 3:] = I_cg + m * (rx.T @ rx)
    return M


def step2_generate_element_matrices(model: NastranModel, uset: USetTable) -> List[ElementRecord]:
    """
    STEP 2 (EMG):
    Generate local & globally transformed element stiffness (KELM) and mass
    (MELM) matrices as NumPy arrays for every CBAR and CONM2 element.
    """
    grid_xyz = {g.gid: g.xyz for g in model.grids}
    records: List[ElementRecord] = []

    for bar in model.cbars:
        prop = model.pbars[bar.pid]
        mat = model.materials[prop.mid]
        L, T_e = _cbar_transform(grid_xyz[bar.ga], grid_xyz[bar.gb], bar.v)
        k_loc = _cbar_local_stiffness(mat.E, mat.G, prop.A, prop.Iz, prop.Iy, prop.J, L)
        m_loc = _cbar_local_mass(mat.rho, prop.A, prop.Iz, prop.Iy, L, model.coupmass)
        k_glob = symmetrize(T_e.T @ k_loc @ T_e)
        m_glob = symmetrize(T_e.T @ m_loc @ T_e)
        dofs = np.array(
            [uset.dof_index[(bar.ga, c)] for c in range(1, 7)]
            + [uset.dof_index[(bar.gb, c)] for c in range(1, 7)],
            dtype=int,
        )
        records.append(ElementRecord(bar.eid, "CBAR", dofs, k_loc, m_loc, T_e, k_glob, m_glob))

    for cm in model.conm2s:
        m_glob = _conm2_mass_matrix(cm)
        k_glob = np.zeros((6, 6), dtype=float)
        dofs = np.array([uset.dof_index[(cm.gid, c)] for c in range(1, 7)], dtype=int)
        records.append(ElementRecord(cm.eid, "CONM2", dofs, k_glob, m_glob, np.eye(6), k_glob, m_glob))

    return records


# =============================================================================
# STEP 3: GLOBAL MATRIX ASSEMBLY (EMA) & GRID POINT WEIGHT GENERATOR (GPWG)
# =============================================================================

@dataclass
class GPWGResult:
    ref_point: np.ndarray
    D_g: np.ndarray          # ng x 6 rigid-body transformation matrix
    M0: np.ndarray           # 6 x 6 rigid-body mass matrix about ref_point
    total_mass: float
    cg: np.ndarray
    I_cg: np.ndarray         # 3 x 3 inertia tensor about CG
    principal_inertias: np.ndarray


def step3_assemble_global_and_gpwg(
    model: NastranModel, uset: USetTable, elements: List[ElementRecord]
) -> Tuple[np.ndarray, np.ndarray, GPWGResult]:
    """
    STEP 3 (EMA & GPWG):
    Assemble global g-set stiffness (KGG) and mass (MGG) NumPy matrices, then
    compute total mass, center of gravity, and principal inertias via GPWG
    using `scipy.linalg.eigh`.
    """
    ng = uset.ng
    K_gg = np.zeros((ng, ng), dtype=float)
    M_gg = np.zeros((ng, ng), dtype=float)

    for rec in elements:
        idx = np.ix_(rec.dof_indices, rec.dof_indices)
        K_gg[idx] += rec.k_global
        M_gg[idx] += model.wtmass * rec.m_global

    K_gg = symmetrize(K_gg)
    M_gg = symmetrize(M_gg)

    # GPWG: rigid-body transformation D_g about reference point GRDPNT
    # Validate GRDPNT (0 = basic origin, -1 = GPWG skipped, or existing grid ID)
    if model.grdpnt in (0, -1):
        ref = np.zeros(3, dtype=float)
    else:
        grid_match = next((g.xyz for g in model.grids if g.gid == model.grdpnt), None)
        if grid_match is None:
            raise ValueError(
                f"USER FATAL MESSAGE (GPWG): PARAM,GRDPNT={model.grdpnt} does not match any GRID ID (use 0 for basic origin)."
            )
        ref = np.asarray(grid_match, dtype=float)

    D_g = np.zeros((ng, 6), dtype=float)
    for grid in model.grids:
        r = np.asarray(grid.xyz, dtype=float) - ref
        base = uset.dof_index[(grid.gid, 1)]
        D_g[base : base + 3, :3] = np.eye(3)
        D_g[base : base + 3, 3:] = -skew3(r)
        D_g[base + 3 : base + 6, 3:] = np.eye(3)

    # MSC Nastran GPWG reports weight/mass in original input units (dividing out PARAM,WTMASS)
    M_gpwg = M_gg / model.wtmass
    M0 = symmetrize(D_g.T @ M_gpwg @ D_g)
    total_mass = float(np.trace(M0[:3, :3]) / 3.0)

    # Extract CG from M0[:3, 3:] = -m * [r_cg]_x
    # Since -[r]_x = [[0, z, -y], [-z, 0, x], [y, -x, 0]]:
    # M0[1, 5] = m*cx, M0[2, 3] = m*cy, M0[0, 4] = m*cz
    if total_mass > 1e-15:
        r_cg = np.array([M0[1, 5], M0[2, 3], M0[0, 4]], dtype=float) / total_mass
        cg = ref + r_cg
    else:
        r_cg = np.zeros(3, dtype=float)
        cg = ref.copy()

    # Parallel-axis shift to CG and 3x3 principal inertia eigendecomposition
    rx_cg = skew3(r_cg)
    I_cg = symmetrize(M0[3:, 3:] - total_mass * (rx_cg.T @ rx_cg))
    principal_inertias = la.eigvalsh(I_cg)

    gpwg = GPWGResult(
        ref_point=ref,
        D_g=D_g,
        M0=M0,
        total_mass=total_mass,
        cg=cg,
        I_cg=I_cg,
        principal_inertias=principal_inertias,
    )
    return K_gg, M_gg, gpwg


# =============================================================================
# STEP 4: MULTI-POINT CONSTRAINT (MPC) ELIMINATION
# (NASTRAN DMAP Modules: MCE1, MCE2)
# =============================================================================

@dataclass
class MCEData:
    R_mg: np.ndarray   # nm x ng constraint matrix
    G_m: np.ndarray    # nm x nn transformation matrix: u_m = G_m u_n
    K_nn: np.ndarray
    M_nn: np.ndarray


def step4_eliminate_mpcs(
    model: NastranModel, uset: USetTable, K_gg: np.ndarray, M_gg: np.ndarray
) -> MCEData:
    """
    STEP 4 (MCE1, MCE2):
    Eliminate dependent m-set DOFs via u_m = G_m u_n using `scipy.linalg.lu_factor`
    / `lu_solve` (MCE1) and NumPy congruence reduction (MCE2) to form K_nn, M_nn.
    """
    nm = len(uset.m_set)
    nn = len(uset.n_set)
    if nm == 0:
        return MCEData(
            R_mg=np.zeros((0, uset.ng)),
            G_m=np.zeros((0, nn)),
            K_nn=K_gg.copy(),
            M_nn=M_gg.copy(),
        )

    # Build R_mg (nm x ng)
    R_mg = np.zeros((nm, uset.ng), dtype=float)
    for row, eq in enumerate(model.mpcs):
        for gid, comp, coeff in eq.terms:
            R_mg[row, uset.dof_index[(gid, comp)]] += coeff

    # MCE1: Row-normalize homogeneous MPC equations for scale-invariance, partition R_mg = [R_mm, R_mn],
    # and solve R_mm G_m = -R_mn via SciPy LU (row scaling leaves G_m mathematically identical!)
    row_scales = np.max(np.abs(R_mg), axis=1)
    if np.any(row_scales <= 0.0):
        raise ValueError(
            "USER FATAL MESSAGE 2101 (MCE1): An MPC equation has all zero coefficients."
        )
    R_mg_norm = R_mg / row_scales[:, np.newaxis]
    R_mm = R_mg_norm[:, uset.m_set]
    R_mn = R_mg_norm[:, uset.n_set]
    lu_mat, piv = la.lu_factor(R_mm)
    u_diag = np.abs(np.diag(lu_mat))
    u_max = float(np.max(u_diag)) if u_diag.size > 0 else 0.0
    if u_max <= 0.0 or np.any(u_diag <= 1e-12 * u_max) or float(np.linalg.cond(R_mm)) > 1e12:
        raise ValueError(
            "USER FATAL MESSAGE 2101 (MCE1): MPC dependent coefficient matrix R_mm is singular "
            "or linearly dependent — check for redundant or conflicting MPC equations."
        )
    G_m = la.lu_solve((lu_mat, piv), -R_mn)

    # MCE2: Partition K_gg, M_gg into (n, m) blocks and apply congruence reduction
    n_idx, m_idx = uset.n_set, uset.m_set
    K_nn_bar = K_gg[np.ix_(n_idx, n_idx)]
    K_nm = K_gg[np.ix_(n_idx, m_idx)]
    K_mn = K_gg[np.ix_(m_idx, n_idx)]
    K_mm = K_gg[np.ix_(m_idx, m_idx)]

    M_nn_bar = M_gg[np.ix_(n_idx, n_idx)]
    M_nm = M_gg[np.ix_(n_idx, m_idx)]
    M_mn = M_gg[np.ix_(m_idx, n_idx)]
    M_mm = M_gg[np.ix_(m_idx, m_idx)]

    K_nn = symmetrize(K_nn_bar + K_nm @ G_m + G_m.T @ K_mn + G_m.T @ K_mm @ G_m)
    M_nn = symmetrize(M_nn_bar + M_nm @ G_m + G_m.T @ M_mn + G_m.T @ M_mm @ G_m)

    return MCEData(R_mg=R_mg, G_m=G_m, K_nn=K_nn, M_nn=M_nn)


# =============================================================================
# STEP 5: GRID POINT SINGULARITY CHECK (GPSP / AUTOSPC) & SPC ELIMINATION (SCE1)
# =============================================================================

@dataclass
class SCEData:
    autospc_dofs: List[Tuple[int, int, float]]  # (gid, comp, stiffness_ratio)
    autospc_warnings: List[str]                 # Explicit notices if AUTOSPC reclassifies o-set DOFs
    s_in_n: np.ndarray      # Indices within n-set constrained by SPC + AUTOSPC
    f_in_n: np.ndarray      # Indices within n-set remaining free (f-set)
    f_global: np.ndarray    # Corresponding g-set indices of f-set
    s_global: np.ndarray    # Corresponding g-set indices of s-set
    K_ff: np.ndarray
    M_ff: np.ndarray
    K_sf: np.ndarray        # Retained for Step 11 modal SPC force recovery
    M_sf: np.ndarray        # Retained for Step 11 modal SPC force recovery


def step5_gpsp_and_eliminate_spcs(
    model: NastranModel, uset: USetTable, K_nn: np.ndarray, M_nn: np.ndarray
) -> SCEData:
    """
    STEP 5 (GPSP / AUTOSPC & SCE1):
    Detect grid-point stiffness singularities via 3x3 translational/rotational
    diagonal subblock eigendecomposition (`scipy.linalg.eigh`), enforce set
    precedence (never silently overriding SUPORT r-set; explicitly logging any
    o-set reclassification), merge AUTOSPC with user SPCs into the s-set, and
    partition K_nn, M_nn into K_ff, M_ff (SCE1).
    """
    g_to_n = {int(g_idx): n_idx for n_idx, g_idx in enumerate(uset.n_set)}
    s_global_flags = {int(g) for g in uset.s_user_set if int(g) in g_to_n}
    o_user_flags = set(uset.o_user_set.tolist())
    r_user_flags = set(uset.r_user_set.tolist())

    # GPSP: Inspect 3x3 translational and rotational diagonal stiffness blocks per grid
    autospc_dofs: List[Tuple[int, int, float]] = []
    autospc_warnings: List[str] = []
    for grid in model.grids:
        for block_offset in (0, 3):  # 0 => T1..T3, 3 => R1..R3
            active_pairs = []
            for comp in range(block_offset + 1, block_offset + 4):
                g_idx = uset.dof_index[(grid.gid, comp)]
                if g_idx in g_to_n and g_idx not in s_global_flags:
                    active_pairs.append((comp, g_idx, g_to_n[g_idx]))
            if not active_pairs:
                continue
            n_ids = np.array([p[2] for p in active_pairs], dtype=int)
            k_blk = K_nn[np.ix_(n_ids, n_ids)]
            eigvals, eigvecs = la.eigh(k_blk)
            max_eig = float(np.max(np.abs(eigvals)))
            chosen_in_block = set()
            for idx_ev, ev in enumerate(eigvals):
                ratio = 0.0 if max_eig == 0.0 else float(abs(ev) / max_eig)
                if max_eig == 0.0 or ratio < model.epzero:
                    ev_abs = np.abs(eigvecs[:, idx_ev])
                    max_align = float(np.max(ev_abs))
                    ranked = np.argsort(-ev_abs)
                    # Pick the strongest unchosen component in this 3x3 block so a 2-D nullspace
                    # never collides on the same global component twice and leaves a mechanism.
                    dom = next((int(i) for i in ranked if int(i) not in chosen_in_block), int(ranked[0]))
                    chosen_in_block.add(dom)
                    comp, g_idx, _ = active_pairs[dom]
                    autospc_dofs.append((grid.gid, comp, ratio))
                    skew_note = (
                        f" [SKEWED SINGULARITY: axis alignment {max_align:.3f} < 0.99 — "
                        f"pinning global {DOF_LABELS[comp - 1]} may couple with and stiffen/alter non-aligned modes]"
                        if max_eig > 0.0 and max_align < 0.99
                        else ""
                    )
                    if model.autospc:
                        if g_idx in r_user_flags:
                            raise ValueError(
                                f"USER FATAL MESSAGE (GPSP/AUTOSPC): DOF G{grid.gid}:{DOF_LABELS[comp - 1]} "
                                f"is assigned to SUPORT (r-set) but is singular (stiffness ratio {ratio:.2e} < EPZERO={model.epzero:.1e}). "
                                f"AUTOSPC cannot silently override SUPORT — remove the singular DOF from SUPORT or fix model stiffness."
                            )
                        if g_idx in o_user_flags:
                            autospc_warnings.append(
                                f"USER WARNING (GPSP/AUTOSPC): Singular OMIT (o-set) DOF "
                                f"G{grid.gid}:{DOF_LABELS[comp - 1]} (ratio {ratio:.2e}) was reclassified into s-set.{skew_note}"
                            )
                        else:
                            autospc_warnings.append(
                                f"USER WARNING (GPSP/AUTOSPC): Free (f-set) DOF "
                                f"G{grid.gid}:{DOF_LABELS[comp - 1]} (ratio {ratio:.2e} < EPZERO={model.epzero:.1e}) was auto-constrained into s-set.{skew_note}"
                            )
                        s_global_flags.add(g_idx)

    s_in_n = np.array([n_idx for n_idx, g_idx in enumerate(uset.n_set) if int(g_idx) in s_global_flags], dtype=int)
    f_in_n = np.array([n_idx for n_idx, g_idx in enumerate(uset.n_set) if int(g_idx) not in s_global_flags], dtype=int)
    s_global = uset.n_set[s_in_n]
    f_global = uset.n_set[f_in_n]

    # SCE1: Partition K_nn and M_nn into free (f) and constrained (s) blocks
    K_ff = K_nn[np.ix_(f_in_n, f_in_n)]
    M_ff = M_nn[np.ix_(f_in_n, f_in_n)]
    K_sf = K_nn[np.ix_(s_in_n, f_in_n)]
    M_sf = M_nn[np.ix_(s_in_n, f_in_n)]

    return SCEData(
        autospc_dofs=autospc_dofs,
        autospc_warnings=autospc_warnings,
        s_in_n=s_in_n,
        f_in_n=f_in_n,
        f_global=f_global,
        s_global=s_global,
        K_ff=K_ff,
        M_ff=M_ff,
        K_sf=K_sf,
        M_sf=M_sf,
    )


# =============================================================================
# STEP 6: STATIC CONDENSATION / GUYAN REDUCTION
# (NASTRAN DMAP Modules: SMP1, SMP2)
# =============================================================================

@dataclass
class SMPData:
    a_in_f: np.ndarray
    o_in_f: np.ndarray
    a_global: np.ndarray
    o_global: np.ndarray
    K_oo: np.ndarray      # no x no omitted stiffness partition
    G_o: np.ndarray       # no x na static condensation matrix: u_o = G_o u_a
    K_aa: np.ndarray
    M_aa: np.ndarray


def step6_guyan_reduction(uset: USetTable, sce: SCEData) -> SMPData:
    """
    STEP 6 (SMP1, SMP2):
    Condense o-set DOFs into the a-set via Guyan static condensation:
      SMP1: Solve K_oo G_o = -K_oa via `scipy.linalg.solve(..., assume_a='sym')`,
            K_aa = K_aa_bar + K_ao G_o
      SMP2: M_aa = M_aa_bar + M_ao G_o + G_o^T M_oa + G_o^T M_oo G_o
    """
    o_flags = set(uset.o_user_set.tolist())
    o_in_f = np.array([f_idx for f_idx, g_idx in enumerate(sce.f_global) if int(g_idx) in o_flags], dtype=int)
    a_in_f = np.array([f_idx for f_idx, g_idx in enumerate(sce.f_global) if int(g_idx) not in o_flags], dtype=int)
    a_global = sce.f_global[a_in_f]
    o_global = sce.f_global[o_in_f]

    if len(a_in_f) == 0:
        raise ValueError(
            "USER FATAL MESSAGE (SMP1): Analysis a-set is empty (0 DOFs remaining after SPC/OMIT) — "
            "at least one unconstrained, non-omitted DOF is required for SOL 103 normal modes."
        )

    if len(o_in_f) == 0:
        return SMPData(
            a_in_f=a_in_f,
            o_in_f=o_in_f,
            a_global=a_global,
            o_global=o_global,
            K_oo=np.zeros((0, 0), dtype=float),
            G_o=np.zeros((0, len(a_in_f)), dtype=float),
            K_aa=sce.K_ff.copy(),
            M_aa=sce.M_ff.copy(),
        )

    K_aa_bar = sce.K_ff[np.ix_(a_in_f, a_in_f)]
    K_ao = sce.K_ff[np.ix_(a_in_f, o_in_f)]
    K_oa = sce.K_ff[np.ix_(o_in_f, a_in_f)]
    K_oo = sce.K_ff[np.ix_(o_in_f, o_in_f)]

    M_aa_bar = sce.M_ff[np.ix_(a_in_f, a_in_f)]
    M_ao = sce.M_ff[np.ix_(a_in_f, o_in_f)]
    M_oa = sce.M_ff[np.ix_(o_in_f, a_in_f)]
    M_oo = sce.M_ff[np.ix_(o_in_f, o_in_f)]

    # SMP1: Unit-invariant equilibrated check of K_oo nonsingularity (catches o-set mechanisms)
    koo_eigs, koo_vecs = _equilibrated_eigh(K_oo)
    koo_scale = max(float(np.max(np.abs(koo_eigs))), 1e-300)
    sing_mask = np.abs(koo_eigs) <= 1e-11 * koo_scale
    if np.any(sing_mask):
        dom_dofs = set()
        for col in np.where(sing_mask)[0]:
            v = np.abs(koo_vecs[:, col])
            vmax = float(np.max(v))
            for loc_i in np.where(v >= 0.25 * vmax)[0]:
                gid, comp = uset.index_dof[int(o_global[loc_i])]
                dom_dofs.add(f"G{gid}:{DOF_LABELS[comp - 1]}")
        dof_str = ", ".join(sorted(dom_dofs)[:8])
        raise ValueError(
            f"USER FATAL MESSAGE (SMP1): Omitted stiffness matrix K_oo is singular or severely "
            f"ill-conditioned (o-set mechanism on DOFs: {dof_str}) — Guyan reduction cannot invert K_oo."
        )

    # SMP1: Symmetric factorization & solve K_oo G_o = -K_oa
    G_o = la.solve(K_oo, -K_oa, assume_a="sym")
    K_aa = symmetrize(K_aa_bar + K_ao @ G_o)

    # SMP2: Consistent Guyan mass condensation
    M_aa = symmetrize(M_aa_bar + M_ao @ G_o + G_o.T @ M_oa + G_o.T @ M_oo @ G_o)

    return SMPData(
        a_in_f=a_in_f,
        o_in_f=o_in_f,
        a_global=a_global,
        o_global=o_global,
        K_oo=K_oo,
        G_o=G_o,
        K_aa=K_aa,
        M_aa=M_aa,
    )


# =============================================================================
# STEP 7: RIGID-BODY / SUPPORT PROCESSING (SUPORT)
# (NASTRAN DMAP Modules: RBMG1, RBMG2, RBMG3, RBMG4)
# =============================================================================

# Limits at round-off level: mesh refinement alone lowers the conditioning of K_ll (as n^-4 for a
# beam of n elements), and stress-free rigid-body motions give a grounding ratio up to 2e-16.
# Same values as in rust/crates/nastran-sol103/src/rbmg.rs.
RBMG_SINGULAR_RATIO = 1e-15
RBMG_EPSILON_LIMIT = 1e-15


@dataclass
class RBMGData:
    active: bool
    passed: bool
    status_msg: str
    r_in_a: np.ndarray
    l_in_a: np.ndarray
    K_ll: np.ndarray      # nl x nl supported elastic stiffness partition
    K_lr: np.ndarray      # nl x nr coupling partition
    K_rr: np.ndarray      # nr x nr support partition
    DM: np.ndarray        # nl x nr rigid-body transformation: u_l = D u_r
    MR: np.ndarray        # nr x nr rigid-body mass matrix
    X_error: np.ndarray   # nr x nr rigid-body check matrix X = K_rr + K_rl D
    max_epsilon: float    # Rigid-body strain energy check ratio


def step7_rigid_body_support(uset: USetTable, smp: SMPData) -> RBMGData:
    """
    STEP 7 (RBMG1-RBMG4):
    If SUPORT (r-set) is defined, partition a = l U r, check K_ll nonsingularity,
    solve K_ll D = -K_lr via `scipy.linalg.solve(..., assume_a='sym')`, evaluate
    the rigid-body strain-energy check X = K_rr + K_rl D (must be ~0 for valid
    stress-free rigid-body modes), and form the reduced rigid-body mass matrix MR.
    Note: With modern EIGRL (Lanczos), SUPORT is a diagnostic grounding check and
    does not overwrite the numerically extracted Lanczos eigenvectors.
    """
    r_flags = set(uset.r_user_set.tolist())
    r_in_a = np.array([a_idx for a_idx, g_idx in enumerate(smp.a_global) if int(g_idx) in r_flags], dtype=int)
    l_in_a = np.array([a_idx for a_idx, g_idx in enumerate(smp.a_global) if int(g_idx) not in r_flags], dtype=int)

    if len(r_in_a) == 0:
        return RBMGData(
            active=False,
            passed=True,
            status_msg="Inactive (no SUPORT DOFs; a-set = l-set)",
            r_in_a=r_in_a,
            l_in_a=l_in_a,
            K_ll=np.zeros((0, 0)),
            K_lr=np.zeros((0, 0)),
            K_rr=np.zeros((0, 0)),
            DM=np.zeros((0, 0)),
            MR=np.zeros((0, 0)),
            X_error=np.zeros((0, 0)),
            max_epsilon=0.0,
        )

    if len(l_in_a) == 0:
        return RBMGData(
            active=False,
            passed=False,
            status_msg="WARNING: l-set is empty (all a-set DOFs are in SUPORT — RBMG skipped)",
            r_in_a=r_in_a,
            l_in_a=l_in_a,
            K_ll=np.zeros((0, 0)),
            K_lr=np.zeros((0, 0)),
            K_rr=np.zeros((0, 0)),
            DM=np.zeros((0, 0)),
            MR=np.zeros((0, 0)),
            X_error=np.zeros((0, 0)),
            max_epsilon=0.0,
        )

    # RBMG1: Partition K_aa, M_aa into (l, r)
    K_ll = smp.K_aa[np.ix_(l_in_a, l_in_a)]
    K_lr = smp.K_aa[np.ix_(l_in_a, r_in_a)]
    K_rl = smp.K_aa[np.ix_(r_in_a, l_in_a)]
    K_rr = smp.K_aa[np.ix_(r_in_a, r_in_a)]

    M_ll = smp.M_aa[np.ix_(l_in_a, l_in_a)]
    M_lr = smp.M_aa[np.ix_(l_in_a, r_in_a)]
    M_rl = smp.M_aa[np.ix_(r_in_a, l_in_a)]
    M_rr = smp.M_aa[np.ix_(r_in_a, r_in_a)]

    # RBMG2: Unit-invariant equilibrated check of K_ll nonsingularity (catches under-determined SUPORT)
    kll_eigs, _ = _equilibrated_eigh(K_ll)
    kll_scale = max(float(np.max(np.abs(kll_eigs))), 1e-300)
    if float(np.min(np.abs(kll_eigs))) <= RBMG_SINGULAR_RATIO * kll_scale:
        raise ValueError(
            "USER FATAL MESSAGE (RBMG2): Supported elastic stiffness K_ll is singular — "
            "SUPORT (r-set) is under-determined and does not restrain all rigid-body motions."
        )

    # RBMG3: Solve K_ll D = -K_lr and evaluate check X = K_rr + K_rl D
    DM = la.solve(K_ll, -K_lr, assume_a="sym")
    X_error = symmetrize(K_rr + K_rl @ DM)
    # Compare each entry of X = R^T K R (R = [I; D]) with the forces that cancel in it,
    # |R|^T |K| |R|. Forces and moments are never mixed, so the ratio is unit-invariant.
    R_abs = np.zeros((smp.K_aa.shape[0], len(r_in_a)))
    R_abs[r_in_a, np.arange(len(r_in_a))] = 1.0
    R_abs[l_in_a, :] = np.abs(DM)
    X_scale = R_abs.T @ np.abs(smp.K_aa) @ R_abs
    max_eps = float(np.max(np.divide(np.abs(X_error), X_scale, out=np.zeros_like(X_error), where=X_error != 0.0)))

    if len(r_in_a) > 6:
        passed = False
        status_msg = f"FAIL (redundant SUPORT: {len(r_in_a)} > 6 DOFs; ε = {max_eps:.3e})"
    elif max_eps < RBMG_EPSILON_LIMIT:
        passed = True
        status_msg = f"PASS (ε = {max_eps:.3e} < {RBMG_EPSILON_LIMIT:.0e} — stress-free rigid-body modes)"
    else:
        passed = False
        status_msg = f"FAIL (ε = {max_eps:.3e} >= {RBMG_EPSILON_LIMIT:.0e} — over-constrained or grounded!)"

    # RBMG4: Reduced rigid-body mass matrix MR
    MR = symmetrize(M_rr + M_rl @ DM + DM.T @ M_lr + DM.T @ M_ll @ DM)

    return RBMGData(
        active=True,
        passed=passed,
        status_msg=status_msg,
        r_in_a=r_in_a,
        l_in_a=l_in_a,
        K_ll=K_ll,
        K_lr=K_lr,
        K_rr=K_rr,
        DM=DM,
        MR=MR,
        X_error=X_error,
        max_epsilon=max_eps,
    )


# =============================================================================
# STEP 8: REAL EIGENVALUE EXTRACTION — SCIPY LANCZOS (EIGSH) / EIGH & STURM CHECK
# (NASTRAN DMAP Modules: READ, REIGL, DCMP, FBS)
# =============================================================================

@dataclass
class ReadResult:
    eigenvalues: np.ndarray        # lambda_i = omega_i^2 (sorted ascending)
    phi_a: np.ndarray              # na x n_modes raw a-set eigenvectors
    extraction_order: np.ndarray   # 1-based extraction order
    solver_used: str               # SciPy solver path used
    shift_used: float              # Negative shift sigma for Shift-and-Invert / Sturm
    K_sigma: np.ndarray            # Shifted matrix K_aa - sigma M_aa
    L_factor: np.ndarray           # Bunch-Kaufman permuted lower factor L from DCMP
    D_factor: np.ndarray           # Bunch-Kaufman block-diagonal factor D from DCMP
    sturm_low_count: int           # Number of eigenvalues < sigma (negative shift check)
    sturm_band_low_shift: float    # Lower shift of the requested frequency band
    sturm_band_low_count: int      # Number of eigenvalues < sturm_band_low_shift
    sturm_high_count: int          # Number of eigenvalues < sigma_high
    sturm_high_shift: float        # Upper Sturm verification shift
    sturm_expected_count: int      # Expected roots in (sturm_band_low_shift, sturm_high_shift)
    sturm_verified: bool           # True iff Sturm count matches extracted mode count
    sturm_status: str              # Human-readable Sturm verification verdict
    is_rigid_body: np.ndarray      # Boolean mask for rigid-body modes (strain-energy + kinematic check)
    is_negative_eig: np.ndarray    # Boolean mask for genuinely negative non-RB eigenvalues (lam < 0)
    negative_mode_count: int       # Count of genuinely negative eigenvalues
    residuals: np.ndarray          # Backward-error eigenpair residuals


def step8_read_eigensolver(
    K_aa: np.ndarray,
    M_aa: np.ndarray,
    eigrl: EigrlCard,
    a_dof_labels: Optional[List[str]] = None,
    D_a: Optional[np.ndarray] = None,
) -> ReadResult:
    """
    STEP 8 (READ / REIGL — SciPy Shift-and-Invert Lanczos & Sturm Sequence Check):
    Solves (K_aa - lambda M_aa) phi_a = 0 using SciPy's built-in eigensolvers:
      1. Choose negative shift sigma < 0 so K_sigma = K_aa - sigma M_aa is nonsingular
         for rigid-body modes (null(K) outside null(M)), factor via Bunch-Kaufman
         `scipy.linalg.ldl` (DCMP), and diagnose massless mechanisms (null(K) ∩ null(M)).
      2. Extract eigenpairs:
         - When a partial subset is requested (k < rank(M_aa)): uses ARPACK Shift-and-Invert
           Lanczos `scipy.sparse.linalg.eigsh` (which uses SuperLU internally for solves),
           with `ncv` capped to `rank(M_aa)` and safe fallback to `eigh(M_aa, K_sigma)` on
           ARPACK breakdown for small semi-definite models.
         - When full spectrum or a frequency window [V1, V2] is requested: uses LAPACK
           `scipy.linalg.eigh(K_aa, M_aa)` (SPD M_aa) or `scipy.linalg.eigh(M_aa, K_sigma)`
           (semi-definite M_aa with massless DOFs, provided no massless mechanism exists).
      3. Apply Rayleigh quotient refinement, flag negative eigenvalues explicitly, and
         verify root completeness via Sturm sequence counts across the requested band.
    """
    if eigrl.nd is not None and eigrl.nd < 1:
        raise ValueError(f"EIGRL ND must be >= 1 (got {eigrl.nd}).")
    if eigrl.v1 is not None and eigrl.v2 is not None and eigrl.v1 >= eigrl.v2:
        raise ValueError(f"EIGRL V1 ({eigrl.v1}) must be strictly less than V2 ({eigrl.v2}).")

    na = K_aa.shape[0]
    if na == 0:
        raise ValueError(
            "USER FATAL MESSAGE (READ): Analysis a-set is empty (0 DOFs) — no eigenvalue problem to solve."
        )

    tr_k = float(np.trace(np.abs(K_aa)))
    tr_m = float(np.trace(np.abs(M_aa)))
    if tr_m <= 0.0 or float(np.max(np.abs(M_aa))) <= 0.0:
        raise ValueError("Mass matrix M_aa has zero mass — no dynamic modes exist.")

    # Unit-invariant equilibrated rank & positive-definiteness check of M_aa FIRST
    # (prevents small-L rotational inertias kg*m^2 from being misclassified as massless,
    #  and lets us test null(K) ∩ null(M) directly without dependence on shift sigma!)
    m_diag_abs = np.abs(np.diag(M_aa))
    m_row_max = np.max(np.abs(M_aa), axis=1)
    m_scale_vec = np.where(m_diag_abs > 0.0, m_diag_abs, m_row_max)
    m_safe_scale = np.where(m_scale_vec > 0.0, m_scale_vec, 1.0)
    s_m = np.where(m_scale_vec > 0.0, 1.0 / np.sqrt(m_safe_scale), 1.0)
    M_eq = symmetrize((s_m[:, np.newaxis] * M_aa) * s_m[np.newaxis, :])
    m_eq_eigs, m_eq_vecs = la.eigh(M_eq)
    m_eq_max = max(float(np.max(np.abs(m_eq_eigs))), 1e-300)
    m_null_mask = np.abs(m_eq_eigs) <= 1e-12 * m_eq_max
    m_rank = int(np.sum(~m_null_mask))
    m_is_pd = bool(np.min(m_eq_eigs) > 1e-12 * m_eq_max)

    # Exact massless-mechanism check: null(K_aa) ∩ null(M_aa), followed by EXACT static
    # condensation of massless DOFs (zero approximation!) so both ARPACK and LAPACK eigh
    # solve a strictly positive-definite reduced mass matrix M_eff with zero null(M)
    # contamination (fixes C1) and zero shift-invert squashing of high modes (fixes M5)!
    has_massless = bool(np.any(m_null_mask))
    if has_massless:
        N_raw = s_m[:, np.newaxis] * m_eq_vecs[:, m_null_mask]
        N_basis, _ = la.qr(N_raw, mode="economic")
        K_null = symmetrize(N_basis.T @ K_aa @ N_basis)
        k_diag_abs = np.abs(np.diag(K_aa))
        k_null_ref = np.sum((N_basis**2) * k_diag_abs[:, np.newaxis], axis=0)
        kn_scale_vec = np.maximum(np.abs(np.diag(K_null)), k_null_ref)
        kn_safe_scale = np.where(kn_scale_vec > 0.0, kn_scale_vec, 1.0)
        s_kn = np.where(kn_scale_vec > 0.0, 1.0 / np.sqrt(kn_safe_scale), 1.0)
        K_null_eq = symmetrize((s_kn[:, np.newaxis] * K_null) * s_kn[np.newaxis, :])
        kn_eigs, kn_vecs = la.eigh(K_null_eq)
        kn_eig_scale = max(float(np.max(np.abs(kn_eigs))), 1.0)
        mech_mask = np.abs(kn_eigs) <= 1e-11 * kn_eig_scale
        if np.any(mech_mask):
            mech_vecs = N_basis @ (s_kn[:, np.newaxis] * kn_vecs[:, mech_mask])
            dom_dofs = set()
            for col in range(mech_vecs.shape[1]):
                v = np.abs(mech_vecs[:, col])
                v_max = float(np.max(v))
                if v_max > 0.0:
                    for idx in np.where(v >= 0.25 * v_max)[0]:
                        lbl = a_dof_labels[idx] if a_dof_labels and idx < len(a_dof_labels) else f"a[{idx}]"
                        dom_dofs.add(lbl)
            dof_str = ", ".join(sorted(dom_dofs)[:8])
            raise ValueError(
                f"USER FATAL MESSAGE 9137 (READ): Massless mechanism detected in null(K) ∩ null(M) "
                f"(DOFs: {dof_str}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ. "
                f"Add rotary inertia (CONM2 Ixx/Iyy/Izz), switch to consistent mass (COUPMASS=+1), "
                f"or constrain/omit the massless mechanism DOFs."
            )

        # Exact Schur-complement condensation of massless DOFs: u_z = -K_zz^{-1} K_zm u_m
        zero_coord_mask = m_row_max == 0.0
        if int(np.sum(zero_coord_mask)) == (na - m_rank):
            z_idx = np.where(zero_coord_mask)[0]
            m_idx = np.where(~zero_coord_mask)[0]
            K_zz = symmetrize(K_aa[np.ix_(z_idx, z_idx)])
            K_zm = K_aa[np.ix_(z_idx, m_idx)]
            K_mm = K_aa[np.ix_(m_idx, m_idx)]
            G_z = la.solve(K_zz, -K_zm, assume_a="sym")
            K_eff = symmetrize(K_mm + K_zm.T @ G_z)
            M_eff = symmetrize(M_aa[np.ix_(m_idx, m_idx)])

            def _expand_eff_vecs(vecs_eff: np.ndarray) -> np.ndarray:
                out = np.zeros((na, vecs_eff.shape[1]), dtype=float)
                out[m_idx, :] = vecs_eff
                out[z_idx, :] = G_z @ vecs_eff
                return out
        else:
            # General rotated massless subspace via full QR orthogonal complement Q_m
            Q_full, _ = la.qr(N_basis, mode="full")
            Q_m = Q_full[:, N_basis.shape[1]:]
            K_zm = N_basis.T @ K_aa @ Q_m
            K_mm = Q_m.T @ K_aa @ Q_m
            G_z = la.solve(K_null, -K_zm, assume_a="sym")
            K_eff = symmetrize(K_mm + K_zm.T @ G_z)
            M_eff = symmetrize(Q_m.T @ M_aa @ Q_m)
            T_expand = Q_m + N_basis @ G_z

            def _expand_eff_vecs(vecs_eff: np.ndarray) -> np.ndarray:
                return T_expand @ vecs_eff
    else:
        K_eff = K_aa
        M_eff = M_aa

        def _expand_eff_vecs(vecs_eff: np.ndarray) -> np.ndarray:
            return vecs_eff

    ne = K_eff.shape[0]
    m_eff_eigs, _ = _equilibrated_eigh(M_eff)
    m_eff_is_pd = bool(np.min(m_eff_eigs) > 1e-12 * max(float(np.max(np.abs(m_eff_eigs))), 1e-300))

    # Unit-invariant low-frequency shift estimate on (K_eff, M_eff) ABOVE the rigid-body roundoff floor!
    k_eff_diag = np.diag(K_eff)
    m_eff_diag = np.diag(M_eff)
    pos_km = (m_eff_diag > 0.0) & (k_eff_diag > 0.0)
    if np.any(pos_km):
        diag_lams = k_eff_diag[pos_km] / m_eff_diag[pos_km]
        lam_diag_min = float(np.min(diag_lams))
        lam_diag_max = float(np.max(diag_lams))
        lam_mean = float(np.sum(k_eff_diag[pos_km]) / np.sum(m_eff_diag[pos_km]))
    else:
        lam_diag_min = tr_k / tr_m if tr_k > 0.0 else 1.0
        lam_diag_max = lam_mean = lam_diag_min
    mesh_factor = max(ne / 6.0, 1.0) ** 2
    # Round-off floor. The cap matters only when a mass left over from rounding makes lam_diag_max
    # huge (it is about 30 * lam_mean on a fine beam): the shift would then hide the lowest modes.
    lam_floor = 1e-15 * min(lam_diag_max, 1e3 * lam_mean) * max(ne, 1)
    sigma = -max(1e-4 * lam_diag_min / mesh_factor, lam_floor, 1e-300 * max(lam_diag_min, 1.0))

    # Verify K_eff - sigma M_eff is SPD; if sigma sat inside rigid-body roundoff noise (e.g. tiny or huge
    # end inertias), grow |sigma| by 10x until sturm_low == 0 (distinguishing RB noise from true E < 0).
    sturm_low = sturm_count_ldl(K_eff, M_eff, sigma)
    if sturm_low > 0:
        sigma_try = sigma
        for _ in range(12):
            sigma_try *= 10.0
            if abs(sigma_try) > max(1e-2 * lam_diag_max, 1e12):
                break
            c_try = sturm_count_ldl(K_eff, M_eff, sigma_try)
            if c_try == 0:
                sigma = sigma_try
                sturm_low = 0
                break

    # 8.2 & 8.3 Lower Sturm sequence check & DCMP factors (stored in full a-set for Step 8 inspector)
    K_sigma = symmetrize(K_aa - sigma * M_aa)
    L_fac, D_fac, _ = la.ldl(K_sigma, lower=True)

    # Consistent relative EIGRL frequency-window shifts (identical for mask & Sturm checks!)
    band_rel_tol = 1e-7

    def _freq_to_eig_bound(freq_hz: float, side: str) -> float:
        if freq_hz == 0.0:
            return sigma if side == "low" else max(abs(sigma) * 1e-6, 1e-300)
        lam_f = (2.0 * np.pi * freq_hz) ** 2
        if freq_hz > 0.0:
            return lam_f * (1.0 - band_rel_tol) if side == "low" else lam_f * (1.0 + band_rel_tol)
        # Negative frequency bound maps to negative eigenvalue -lam_f
        return -lam_f * (1.0 + band_rel_tol) if side == "low" else -lam_f * (1.0 - band_rel_tol)

    if eigrl.v1 is not None:
        sigma_band_low = _freq_to_eig_bound(eigrl.v1, "low")
        sturm_band_low = sturm_count_ldl(K_eff, M_eff, sigma_band_low)
    else:
        sigma_band_low = sigma
        sturm_band_low = sturm_low

    sigma_v2_high = _freq_to_eig_bound(eigrl.v2, "high") if eigrl.v2 is not None else None
    k_frob = float(la.norm(K_aa, "fro"))
    m_frob = float(la.norm(M_aa, "fro"))
    diag_k = np.abs(np.diag(K_aa))

    # Build orthonormal basis Q_D of rigid-body kinematics D_a (if provided) so ultra-slender
    # tilted wires (where diagonal EA/L inflates sum |K_kk| phi_k^2) never misflag curved elastic modes!
    Q_D: Optional[np.ndarray] = None
    if D_a is not None and D_a.shape[0] == na and D_a.shape[1] > 0:
        u_d, s_d, _ = la.svd(D_a, full_matrices=False)
        s_d_max = float(np.max(s_d)) if s_d.size > 0 else 0.0
        if s_d_max > 0.0:
            Q_D = u_d[:, s_d > 1e-12 * s_d_max]

    def _solve_dense() -> Tuple[np.ndarray, np.ndarray, str]:
        if sturm_low == 0 and lam_diag_max > 1e12 * lam_mean:
            # A mass left over from rounding: eigh(K, M) divides by it and loses the low modes.
            # Solving for 1 / (lambda - sigma) puts them at the top of the spectrum instead.
            K_shift = symmetrize(K_eff - sigma * M_eff)
            scale = 1.0 / np.sqrt(np.diag(K_shift))
            outer = np.outer(scale, scale)
            thetas, vecs_eq = la.eigh(M_eff * outer, K_shift * outer)
            keep = np.where(thetas != 0.0)[0]
            vals = sigma + 1.0 / thetas[keep]
            vecs = _expand_eff_vecs(scale[:, np.newaxis] * vecs_eq[:, keep])
            return vals, vecs, "scipy.linalg.eigh (Shift-Invert Pencil)"
        if m_eff_is_pd:
            vals, vecs_eff = la.eigh(K_eff, M_eff)
            label = (
                "scipy.linalg.eigh (LAPACK Generalized Symmetric, Exact Massless Condensation)"
                if has_massless
                else "scipy.linalg.eigh (LAPACK Generalized Symmetric)"
            )
            return vals, _expand_eff_vecs(vecs_eff), label
        # Fallback shift-invert pencil if M_eff is somehow still indefinite/semi-definite
        K_eff_sig = symmetrize(K_eff - sigma * M_eff)
        thetas, vecs_all = la.eigh(M_eff, K_eff_sig)
        nz_idx = np.where(np.abs(thetas) > 0.0)[0]
        vals = sigma + 1.0 / thetas[nz_idx]
        vecs = _expand_eff_vecs(vecs_all[:, nz_idx])
        return vals, vecs, "scipy.linalg.eigh (Shift-Invert Pencil)"

    def _finalize_extraction(
        raw_lams: np.ndarray,
        raw_vecs: np.ndarray,
        solver_label: str,
        is_full_spectrum: bool,
    ) -> Tuple[ReadResult, float, float]:
        # Rayleigh quotient refinement guarantees exact consistency with K_hh = Lambda * M_hh
        m_norms = np.diag(raw_vecs.T @ M_aa @ raw_vecs)
        k_norms = np.diag(raw_vecs.T @ K_aa @ raw_vecs)
        m_norm_floor = 1e-300 * max(m_frob, 1.0)
        refined_lams = np.where(np.abs(m_norms) > m_norm_floor, k_norms / m_norms, raw_lams)

        # Extraction order in shift-and-invert follows largest |1 / (lambda - sigma)| first
        theta_mag = 1.0 / np.maximum(np.abs(refined_lams - sigma), 1e-300)
        ext_rank_map = np.empty(len(refined_lams), dtype=int)
        ext_rank_map[np.argsort(-theta_mag)] = np.arange(1, len(refined_lams) + 1)

        # Sort ascending by eigenvalue
        order = np.argsort(refined_lams)
        lambdas = refined_lams[order]
        raw_lams_sorted = raw_lams[order]
        phi_a = raw_vecs[:, order]
        ext_orders = ext_rank_map[order]

        # Classify rigid-body modes via BOTH dimensionless strain-energy cancellation AND
        # exact 3D rigid-body kinematics (projection onto span(D_a)):
        # - Energy test catches grounded models (cantilever where span(D_a) = R^6 on 1 element)
        # - Kinematic test catches ultra-slender tilted wires (L/h = 1e5 along (1,1,1)) where
        #   curved bending modes are orthogonal to span(D_a) even when axial EA/L lowers eta!
        strain_num = np.abs(np.diag(phi_a.T @ K_aa @ phi_a)) if phi_a.shape[1] > 0 else np.zeros(0)
        strain_den = diag_k @ (phi_a**2) if phi_a.shape[1] > 0 else np.zeros(0)
        eta_all = np.divide(strain_num, strain_den, out=np.zeros_like(strain_num), where=strain_den > 0.0)
        is_rb_all = eta_all <= 1e-11
        if Q_D is not None and phi_a.shape[1] > 0:
            phi_norms_all = np.linalg.norm(phi_a, axis=0)
            proj_err = np.linalg.norm(phi_a - Q_D @ (Q_D.T @ phi_a), axis=0)
            r_kin = np.divide(proj_err, phi_norms_all, out=np.ones_like(proj_err), where=phi_norms_all > 0.0)
            is_rb_all &= r_kin <= 1e-4

        mask = np.ones(len(lambdas), dtype=bool)
        if eigrl.v1 is not None:
            mask &= lambdas >= sigma_band_low
        if sigma_v2_high is not None:
            mask &= lambdas <= sigma_v2_high

        # Track first mode strictly above sigma_v2_high (for clamping narrow V2 bands above RB noise)
        lam_next_after_v2: Optional[float] = None
        if is_full_spectrum and sigma_v2_high is not None:
            above_v2 = np.where(lambdas > sigma_v2_high)[0]
            if above_v2.size > 0:
                lam_next_after_v2 = float(lambdas[above_v2[0]])

        lambdas = lambdas[mask]
        raw_lams_sorted = raw_lams_sorted[mask]
        phi_a = phi_a[:, mask]
        ext_orders = ext_orders[mask]
        is_rb_filtered = is_rb_all[mask]

        nd_truncated = eigrl.nd is not None and len(lambdas) > eigrl.nd
        lam_next: Optional[float] = None
        is_rb_next = False
        if is_full_spectrum and nd_truncated and eigrl.nd is not None:
            lam_next = float(lambdas[eigrl.nd])
            is_rb_next = bool(is_rb_filtered[eigrl.nd])

        if eigrl.nd is not None:
            lambdas = lambdas[: eigrl.nd]
            raw_lams_sorted = raw_lams_sorted[: eigrl.nd]
            phi_a = phi_a[:, : eigrl.nd]
            ext_orders = ext_orders[: eigrl.nd]
            is_rb_filtered = is_rb_filtered[: eigrl.nd]

        is_rigid_body = is_rb_filtered
        is_negative_eig = (lambdas < 0.0) & (~is_rigid_body)
        negative_mode_count = int(np.sum(is_negative_eig))

        # Sturm sequence completeness verification on (K_eff, M_eff) — exact same inertia as (K_aa, M_aa)
        n_ext = len(lambdas)
        if n_ext == 0:
            sigma_high = sigma_v2_high if sigma_v2_high is not None else max(abs(sigma) * 1e-6, 1e-300)
            sturm_high = sturm_count_ldl(K_eff, M_eff, sigma_high)
            sturm_expected = max(0, sturm_high - sturm_band_low)
            sturm_verified = sturm_expected == 0
            sturm_status = (
                "VERIFIED (0/0 modes in band; 0 missed)"
                if sturm_verified
                else f"MISMATCH (0 extracted vs {sturm_expected} Sturm count in band)"
            )
        elif sigma_v2_high is not None and not nd_truncated:
            sigma_high = sigma_v2_high
            # If the upper bound V2 sits inside the rigid-body roundoff noise band (e.g. V2 = 1e-6 Hz
            # on a free-free model), evaluate Sturm safely above the RB noise floor but below lam_next!
            if bool(is_rigid_body[-1]) and sigma_high < abs(sigma):
                safe_cap = abs(sigma) if lam_next_after_v2 is None else min(abs(sigma), 0.5 * lam_next_after_v2)
                if safe_cap > sigma_high:
                    sigma_high = safe_cap
            sturm_high = sturm_count_ldl(K_eff, M_eff, sigma_high)
            sturm_expected = max(0, sturm_high - sturm_band_low)
            sturm_verified = sturm_expected == n_ext
            sturm_status = (
                f"VERIFIED ({n_ext}/{sturm_expected} modes in band; 0 missed)"
                if sturm_verified
                else f"MISMATCH ({n_ext} extracted vs {sturm_expected} Sturm count in band)"
            )
        else:
            lam_last = float(lambdas[-1])
            if bool(is_rigid_body[-1]):
                sigma_below = sigma
                if lam_next is not None and lam_next > 0.0 and not is_rb_next:
                    sigma_high = 0.5 * lam_next
                else:
                    sigma_high = max(abs(lam_last) * 100.0, abs(sigma))
            elif lam_next is not None and lam_next > lam_last * (1.0 + 1e-5):
                # Place Sturm shift midway between lam_last and lam_next (maximum spectral margin!)
                sigma_high = 0.5 * (lam_last + lam_next)
                sigma_below = lam_last * (1.0 - 1e-5) if lam_last > 0.0 else lam_last * (1.0 + 1e-5)
            else:
                eps_hi = 1e-4
                eps_lo = 1e-5
                if lam_last > 0.0:
                    sigma_below = lam_last * (1.0 - eps_lo)
                    sigma_high = lam_last * (1.0 + eps_hi)
                else:
                    sigma_below = lam_last * (1.0 + eps_lo)
                    sigma_high = lam_last * (1.0 - eps_hi)

            sturm_high = sturm_count_ldl(K_eff, M_eff, sigma_high)
            sturm_expected = max(0, sturm_high - sturm_band_low)

            # On ARPACK path (lam_next unknown), if a distinct mode lies within 1e-4 of lam_last, retry at 1e-6
            if sturm_expected > n_ext and lam_next is None and not bool(is_rigid_body[-1]):
                sigma_tight = lam_last * (1.0 + 1e-6) if lam_last > 0.0 else lam_last * (1.0 - 1e-6)
                sturm_tight = sturm_count_ldl(K_eff, M_eff, sigma_tight)
                if max(0, sturm_tight - sturm_band_low) == n_ext:
                    sigma_high = sigma_tight
                    sturm_high = sturm_tight
                    sturm_expected = n_ext

            if sturm_expected == n_ext:
                sturm_verified = True
                sturm_status = f"VERIFIED ({n_ext}/{sturm_expected} modes in band; 0 missed)"
            elif sturm_expected > n_ext:
                # Distinguish a genuine degenerate cluster split by ND at lam_last from a missed mode < lam_last!
                # Must ALSO confirm below_in_band == k_below (no mode missed strictly below sigma_below!).
                sturm_below = sturm_count_ldl(K_eff, M_eff, sigma_below)
                below_in_band = max(0, sturm_below - sturm_band_low)
                k_below = int(np.sum(lambdas < sigma_below))
                if (
                    eigrl.nd is not None
                    and n_ext == eigrl.nd
                    and below_in_band == k_below
                    and below_in_band < n_ext <= sturm_expected
                ):
                    sturm_verified = True
                    mult = sturm_expected - below_in_band
                    sturm_status = f"VERIFIED ({n_ext} modes; ND split degenerate cluster of {mult} at λ_last)"
                else:
                    sturm_verified = False
                    sturm_status = (
                        f"MISMATCH ({n_ext} extracted ({k_below} < σ_below) vs {sturm_expected} Sturm count below σ_high "
                        f"({below_in_band} < σ_below))"
                    )
            else:
                sturm_verified = False
                sturm_status = f"MISMATCH ({n_ext} extracted vs {sturm_expected} Sturm count in band)"

        # Global backward-error residuals AND mode-relative residuals (catches C1 norm-masking!)
        m_phi = M_aa @ phi_a
        res_mat = K_aa @ phi_a - m_phi * lambdas[np.newaxis, :]
        res_norms = np.linalg.norm(res_mat, axis=0)
        phi_norms = np.linalg.norm(phi_a, axis=0)
        denom = np.maximum((k_frob + np.abs(lambdas) * m_frob) * phi_norms, 1e-300)
        residuals = res_norms / denom

        elastic_mask = ~is_rigid_body
        if np.any(elastic_mask):
            m_phi_norms = np.linalg.norm(m_phi[:, elastic_mask], axis=0)
            mode_denom = np.maximum(
                np.abs(lambdas[elastic_mask]) * m_phi_norms,
                1e-12 * k_frob * phi_norms[elastic_mask],
            )
            max_mode_rel_res = float(np.max(res_norms[elastic_mask] / np.maximum(mode_denom, 1e-300)))
            max_ray_diff = float(
                np.max(
                    np.abs(lambdas[elastic_mask] - raw_lams_sorted[elastic_mask])
                    / np.maximum(np.abs(lambdas[elastic_mask]), 1e-300)
                )
            )
        else:
            max_mode_rel_res = 0.0
            max_ray_diff = 0.0

        return (
            ReadResult(
                eigenvalues=lambdas,
                phi_a=phi_a,
                extraction_order=ext_orders,
                solver_used=solver_label,
                shift_used=sigma,
                K_sigma=K_sigma,
                L_factor=L_fac,
                D_factor=D_fac,
                sturm_low_count=sturm_low,
                sturm_band_low_shift=sigma_band_low,
                sturm_band_low_count=sturm_band_low,
                sturm_high_count=sturm_high,
                sturm_high_shift=sigma_high,
                sturm_expected_count=sturm_expected,
                sturm_verified=sturm_verified,
                sturm_status=sturm_status,
                is_rigid_body=is_rigid_body,
                is_negative_eig=is_negative_eig,
                negative_mode_count=negative_mode_count,
                residuals=residuals,
            ),
            max_mode_rel_res,
            max_ray_diff,
        )

    # 8.4 & 8.5 Eigenvalue extraction via SciPy ARPACK Lanczos (eigsh) on the exact SPD-mass
    # system (K_eff, M_eff) with strict Sturm + mode-relative residual + Rayleigh consistency gate!
    can_use_lanczos = (
        eigrl.nd is not None
        and 0 < eigrl.nd < ne
        and m_eff_is_pd
        and eigrl.v1 is None
        and eigrl.v2 is None
        and sturm_low == 0
    )

    if can_use_lanczos:
        K_sp = sp.csc_matrix(K_eff)
        M_sp = sp.csc_matrix(M_eff)
        v0 = np.random.default_rng(103).standard_normal(ne)
        try:
            raw_lams, raw_vecs_eff = spla.eigsh(
                K_sp, k=eigrl.nd, M=M_sp, sigma=sigma, which="LM", v0=v0
            )
            lanczos_label = (
                "scipy.sparse.linalg.eigsh (ARPACK Shift-Invert Lanczos, Exact Massless Condensation)"
                if has_massless
                else "scipy.sparse.linalg.eigsh (ARPACK Shift-Invert Lanczos, SuperLU)"
            )
            lanczos_res, max_mode_rel_res, max_ray_diff = _finalize_extraction(
                raw_lams,
                _expand_eff_vecs(raw_vecs_eff),
                lanczos_label,
                is_full_spectrum=False,
            )
            max_res = float(np.max(lanczos_res.residuals)) if len(lanczos_res.residuals) > 0 else 0.0
            if (
                lanczos_res.sturm_verified
                and max_res <= 1e-6
                and max_mode_rel_res <= 1e-6
                and max_ray_diff <= 1e-5
            ):
                return lanczos_res
            # ARPACK failed Sturm completeness, mode-relative residual, or Rayleigh consistency!
            if ne > 500:
                raise ValueError(
                    f"USER FATAL MESSAGE (READ): ARPACK Lanczos failed verification "
                    f"({lanczos_res.sturm_status}; max residual = {max_res:.2e}, "
                    f"mode-rel residual = {max_mode_rel_res:.2e})."
                )
            dense_lams, dense_vecs, dense_label = _solve_dense()
            dense_res, _, _ = _finalize_extraction(
                dense_lams,
                dense_vecs,
                f"{dense_label} (ARPACK fallback)",
                is_full_spectrum=True,
            )
            return dense_res
        except (spla.ArpackError, spla.ArpackNoConvergence, RuntimeError, la.LinAlgError):
            if ne > 500:
                raise

    dense_lams, dense_vecs, dense_label = _solve_dense()
    dense_res, _, _ = _finalize_extraction(dense_lams, dense_vecs, dense_label, is_full_spectrum=True)
    return dense_res


# =============================================================================
# STEP 9: EIGENVECTOR NORMALIZATION & GENERALIZED MODAL PROPERTIES
# (NASTRAN DMAP Modules: READ, MODERS)
# =============================================================================

@dataclass
class ModalProperties:
    phi_a_norm: np.ndarray
    M_hh: np.ndarray
    K_hh: np.ndarray
    gen_mass: np.ndarray
    gen_stiff: np.ndarray
    radians: np.ndarray
    cycles_hz: np.ndarray
    max_m_ortho_err: float


def step9_normalize_and_generalized_props(
    K_aa: np.ndarray, M_aa: np.ndarray, read_res: ReadResult, norm_method: str = "MASS"
) -> ModalProperties:
    """
    STEP 9 (READ / MODERS):
    Normalize a-set eigenvectors (MASS or MAX), assemble generalized modal mass
    M_hh = Phi_a^T M_aa Phi_a and stiffness K_hh = Phi_a^T K_aa Phi_a, and check
    M-orthogonality across all modes.
    """
    phi_norm = read_res.phi_a.copy()
    n_modes = phi_norm.shape[1]

    for j in range(n_modes):
        vec = phi_norm[:, j]
        # Deterministic sign convention: make largest-magnitude component positive
        if vec[int(np.argmax(np.abs(vec)))] < 0.0:
            vec = -vec
        if norm_method.upper() == "MASS":
            gm = float(vec @ M_aa @ vec)
            vec = vec / np.sqrt(gm) if gm > 0.0 else vec
        elif norm_method.upper() == "MAX":
            mx = float(np.max(np.abs(vec)))
            vec = vec / mx if mx > 0.0 else vec
        else:
            raise ValueError(f"Unsupported EIGRL NORM method: {norm_method}")
        phi_norm[:, j] = vec

    M_hh = symmetrize(phi_norm.T @ M_aa @ phi_norm)
    K_hh = symmetrize(phi_norm.T @ K_aa @ phi_norm)

    gen_mass = np.diag(M_hh)
    gen_stiff = np.diag(K_hh)
    radians = np.sqrt(np.maximum(0.0, read_res.eigenvalues))
    cycles_hz = radians / (2.0 * np.pi)

    if n_modes > 1:
        scale_mat = np.sqrt(np.maximum(np.outer(gen_mass, gen_mass), 1e-30))
        off_diag = np.abs(M_hh - np.diag(gen_mass)) / scale_mat
        max_ortho_err = float(np.max(off_diag))
    else:
        max_ortho_err = 0.0

    return ModalProperties(
        phi_a_norm=phi_norm,
        M_hh=M_hh,
        K_hh=K_hh,
        gen_mass=gen_mass,
        gen_stiff=gen_stiff,
        radians=radians,
        cycles_hz=cycles_hz,
        max_m_ortho_err=max_ortho_err,
    )


# =============================================================================
# STEP 10: DATA RECOVERY — EIGENVECTOR BACK-EXPANSION
# (NASTRAN DMAP Module: SDR1)
# =============================================================================

@dataclass
class SDR1Data:
    phi_o: np.ndarray
    phi_f: np.ndarray
    phi_n: np.ndarray
    phi_m: np.ndarray
    phi_g: np.ndarray


def step10_sdr1_back_expand(
    uset: USetTable, mce: MCEData, sce: SCEData, smp: SMPData, modal: ModalProperties
) -> SDR1Data:
    """
    STEP 10 (SDR1):
    Expand normalized eigenvectors from a-set back up the full DOF hierarchy:
      a -> f: Phi_o = G_o Phi_a, merge (Phi_a, Phi_o) -> Phi_f
      f -> n: Phi_s = 0,         merge (Phi_f, Phi_s) -> Phi_n
      n -> g: Phi_m = G_m Phi_n, merge (Phi_n, Phi_m) -> Phi_g
    """
    n_modes = modal.phi_a_norm.shape[1]

    # 10.1 Guyan back-expansion: a -> f
    phi_o = smp.G_o @ modal.phi_a_norm if len(smp.o_in_f) > 0 else np.zeros((0, n_modes))
    phi_f = np.zeros((len(sce.f_in_n), n_modes), dtype=float)
    phi_f[smp.a_in_f, :] = modal.phi_a_norm
    if len(smp.o_in_f) > 0:
        phi_f[smp.o_in_f, :] = phi_o

    # 10.2 SPC re-insertion: f -> n (Phi_s = 0)
    phi_n = np.zeros((len(uset.n_set), n_modes), dtype=float)
    phi_n[sce.f_in_n, :] = phi_f

    # 10.3 MPC back-expansion: n -> g
    phi_m = mce.G_m @ phi_n if len(uset.m_set) > 0 else np.zeros((0, n_modes))
    phi_g = np.zeros((uset.ng, n_modes), dtype=float)
    phi_g[uset.n_set, :] = phi_n
    if len(uset.m_set) > 0:
        phi_g[uset.m_set, :] = phi_m

    return SDR1Data(phi_o=phi_o, phi_f=phi_f, phi_n=phi_n, phi_m=phi_m, phi_g=phi_g)


# =============================================================================
# STEP 11: SECONDARY DATA RECOVERY — SPC FORCES, ELEMENT FORCES & EFFECTIVE MASS
# (NASTRAN DMAP Modules: SDR2, GPF, MEFFMASS)
# =============================================================================

@dataclass
class SDR2Data:
    Q_g: np.ndarray                      # ng x n_modes modal SPC reaction forces
    element_forces: Dict[int, np.ndarray]  # eid -> 12 x n_modes local CBAR forces
    participation: np.ndarray            # n_modes x 6 modal participation factors
    effective_mass: np.ndarray           # n_modes x 6 modal effective mass


def step11_sdr2_forces_and_meffmass(
    uset: USetTable,
    elements: List[ElementRecord],
    M_gg: np.ndarray,
    gpwg: GPWGResult,
    sce: SCEData,
    read_res: ReadResult,
    modal: ModalProperties,
    sdr1: SDR1Data,
) -> SDR2Data:
    """
    STEP 11 (SDR2, GPF, MEFFMASS):
    Recover modal SPC reaction forces (Q_s = K_sf Phi_f - M_sf Phi_f Lambda),
    CBAR element local modal forces (f_e = k_e T_e u_g), and modal participation
    factors / modal effective mass (MEFFMASS).
    """
    n_modes = len(read_res.eigenvalues)

    # 11.1 Modal SPC reaction forces (OQG1)
    Q_g = np.zeros((uset.ng, n_modes), dtype=float)
    if len(sce.s_in_n) > 0 and n_modes > 0:
        Q_s = sce.K_sf @ sdr1.phi_f - (sce.M_sf @ sdr1.phi_f) * read_res.eigenvalues[np.newaxis, :]
        Q_g[sce.s_global, :] = Q_s

    # 11.2 Element modal forces (OEF1) for CBAR elements
    elem_forces: Dict[int, np.ndarray] = {}
    for rec in elements:
        if rec.etype != "CBAR":
            continue
        u_loc = rec.T_e @ sdr1.phi_g[rec.dof_indices, :]
        elem_forces[rec.eid] = rec.k_local @ u_loc

    # 11.3 Modal participation factors & modal effective mass (MEFFMASS)
    L_mat = sdr1.phi_g.T @ M_gg @ gpwg.D_g
    gm_col = modal.gen_mass[:, np.newaxis]
    participation = np.where(gm_col > 0.0, L_mat / gm_col, 0.0)
    effective_mass = np.where(gm_col > 0.0, (L_mat**2) / gm_col, 0.0)

    return SDR2Data(
        Q_g=Q_g,
        element_forces=elem_forces,
        participation=participation,
        effective_mass=effective_mass,
    )


# =============================================================================
# STEP 12: OUTPUT FILE PROCESSING (OFP — NASTRAN .f06 FORMAT)
# =============================================================================

@dataclass
class Sol103Result:
    model: NastranModel
    uset: USetTable
    elements: List[ElementRecord]
    K_gg: np.ndarray
    M_gg: np.ndarray
    gpwg: GPWGResult
    mce: MCEData
    sce: SCEData
    smp: SMPData
    rbmg: RBMGData
    read: ReadResult
    modal: ModalProperties
    sdr1: SDR1Data
    sdr2: SDR2Data


def step12_format_f06_output(res: Sol103Result, print_all_modes: bool = True) -> str:
    """
    STEP 12 (OFP):
    Format NASTRAN SOL 103 .f06-style reports:
      - DOF Set Summary & Pipeline Dimensions
      - GRID POINT WEIGHT GENERATOR (GPWG)
      - RIGID-BODY CHECK (RBMG) if SUPORT is active
      - REAL EIGENVALUES (LAMA)
      - REAL EIGENVECTORS (OUGV1)
      - MODAL EFFECTIVE MASS (MEFFMASS)
    """
    lines: List[str] = []
    bar = "=" * 98
    lines.append(bar)
    lines.append(f"  NASTRAN SOL 103 (NORMAL MODES) — {res.model.title}")
    lines.append(bar)

    lines.append(
        f"  DOF Set Sizes:  g={res.uset.ng}  ->  (m={len(res.uset.m_set)}) n={len(res.uset.n_set)}"
        f"  ->  (s={len(res.sce.s_in_n)}) f={len(res.sce.f_in_n)}"
        f"  ->  (o={len(res.smp.o_in_f)}) a={len(res.smp.a_in_f)}"
        f"  ->  (r={len(res.rbmg.r_in_a)}) l={len(res.rbmg.l_in_a)}"
    )
    max_res = float(np.max(res.read.residuals)) if len(res.read.residuals) > 0 else 0.0
    lines.append(
        f"  Step 8 Solver:  {res.read.solver_used}"
    )
    lines.append(
        f"  Shift & Sturm:  sigma = {res.read.shift_used:.4e}   |   "
        f"nu(sigma)={res.read.sturm_low_count}, nu({res.read.sturm_high_shift:.3e})={res.read.sturm_high_count}   |   "
        f"{res.read.sturm_status}"
    )
    lines.append(
        f"  Quality Checks: Max M-Ortho Err: {res.modal.max_m_ortho_err:.2e}   |   Max Residual: {max_res:.2e}"
    )
    if res.sce.autospc_dofs:
        lines.append("\n                       G R I D   P O I N T   S I N G U L A R I T Y   T A B L E   ( G P S T )")
        lines.append("    POINT ID.   TYPE   FAILED DOF   STIFFNESS RATIO   ACTION")
        lines.append("    " + "-" * 68)
        action_str = "AUTOSPC -> s-set" if res.model.autospc else "REPORTED ONLY (AUTOSPC=NO)"
        for gid, comp, ratio in res.sce.autospc_dofs:
            lines.append(f"    {gid:8d}     G       {DOF_LABELS[comp - 1]:<6s}     {ratio:13.4E}   {action_str}")
        if res.model.autospc:
            lines.append(
                f"  *** USER WARNING (GPSP/AUTOSPC): {len(res.sce.autospc_dofs)} DOF(s) were auto-constrained — "
                f"verify these are true singularities and not slender-beam scaling artifacts! ***"
            )

    # GPWG Summary (input weight/mass units, WTMASS divided out per MSC Nastran GPWG)
    if res.model.grdpnt != -1:
        lines.append("\n                   O U T P U T   F R O M   G R I D   P O I N T   W E I G H T   G E N E R A T O R")
        ref = tuple(res.gpwg.ref_point.tolist())
        cg = tuple(res.gpwg.cg.tolist())
        pi = res.gpwg.principal_inertias
        lines.append(f"  Reference Point (GRDPNT={res.model.grdpnt}): {ref}   (input units; PARAM,WTMASS={res.model.wtmass:g})")
        lines.append(f"  Total Weight/Mass: {res.gpwg.total_mass:.6f}   |   Center of Gravity (CG): "
                     f"({cg[0]:.6f}, {cg[1]:.6f}, {cg[2]:.6f})")
        lines.append(f"  Principal Inertias about CG: ({pi[0]:.6f}, {pi[1]:.6f}, {pi[2]:.6f})")

    if res.rbmg.active or len(res.rbmg.r_in_a) > 0:
        lines.append(f"\n  [Step 7: RBMG1-RBMG4 SUPORT Check]  {res.rbmg.status_msg}")

    # LAMA — Real Eigenvalues Table
    lines.append("\n                                         R E A L   E I G E N V A L U E S")
    lines.append(
        "  MODE   EXTRACTION      EIGENVALUE            RADIANS             CYCLES          GENERALIZED         GENERALIZED"
    )
    lines.append(
        "   NO.      ORDER        (rad/s)^2             (rad/s)              (Hz)               MASS             STIFFNESS"
    )
    lines.append("  " + "-" * 112)
    for i, lam in enumerate(res.read.eigenvalues):
        is_neg = bool(res.read.is_negative_eig[i])
        is_rb = bool(res.read.is_rigid_body[i])
        tag = "  [NEG EIG]" if is_neg else ("  [RB]" if is_rb else "")
        lines.append(
            f"  {i + 1:4d}      {int(res.read.extraction_order[i]):4d}     "
            f"{float(lam):16.6E}    {res.modal.radians[i]:16.6E}    {res.modal.cycles_hz[i]:16.6E}    "
            f"{res.modal.gen_mass[i]:16.6E}    {res.modal.gen_stiff[i]:16.6E}{tag}"
        )

    # OUGV1 — Real Eigenvectors
    if print_all_modes:
        lines.append("\n                                   R E A L   E I G E N V E C T O R S   (OUGV1)")
        for i in range(len(res.read.eigenvalues)):
            f_hz = float(res.modal.cycles_hz[i])
            lines.append(f"\n  MODE NO. {i + 1:2d}   (CYCLES = {f_hz:12.6f} Hz,  EIGENVALUE = {res.read.eigenvalues[i]:14.6E})")
            lines.append("    POINT ID.  TYPE          T1            T2            T3            R1            R2            R3")
            for grid in res.model.grids:
                dofs = [res.uset.dof_index[(grid.gid, c)] for c in range(1, 7)]
                vals = np.where(np.abs(res.sdr1.phi_g[dofs, i]) < 1e-12, 0.0, res.sdr1.phi_g[dofs, i])
                lines.append(f"    {grid.gid:8d}    G  " + "".join(f"{v:14.6E}" for v in vals))

    meff_sum = np.sum(res.sdr2.effective_mass, axis=0)
    m0_mass_diag = np.diag(res.gpwg.M0) * res.model.wtmass
    meff_frac = np.divide(100.0 * meff_sum, m0_mass_diag, out=np.zeros(6), where=m0_mass_diag > 0.0)
    lines.append("\n  [Step 11: MEFFMASS Total Captured (WTMASS-scaled mass units)]  "
                 + "  ".join(f"{DOF_LABELS[d]}={meff_sum[d]:.4g}" for d in range(6)))
    lines.append("  [Step 11: MEFFMASS Captured Fraction (% of WTMASS*M0)]      "
                 + "  ".join(f"{DOF_LABELS[d]}={meff_frac[d]:.1f}%" for d in range(6)))
    return "\n".join(lines)


# =============================================================================
# FULL SOL 103 EXECUTIVE DRIVER (EXECUTES STEPS 1 THROUGH 12)
# =============================================================================

def run_sol103(model: NastranModel) -> Sol103Result:
    """Execute the complete 12-step NASTRAN SOL 103 solution sequence."""
    # STEP 1: Input Processing & DOF Set Classification (IFP, GP1-GP4, TA1)
    uset = step1_process_input_and_uset(model)

    # STEP 2: Element Matrix Generation (EMG)
    elements = step2_generate_element_matrices(model, uset)

    # STEP 3: Global Matrix Assembly (EMA) & Grid Point Weight Generator (GPWG)
    K_gg, M_gg, gpwg = step3_assemble_global_and_gpwg(model, uset, elements)

    # STEP 4: Multi-Point Constraint Elimination (MCE1, MCE2)
    mce = step4_eliminate_mpcs(model, uset, K_gg, M_gg)

    # STEP 5: Grid Point Singularity Check (GPSP / AUTOSPC) & SPC Elimination (SCE1)
    sce = step5_gpsp_and_eliminate_spcs(model, uset, mce.K_nn, mce.M_nn)

    # STEP 6: Static Condensation / Guyan Reduction (SMP1, SMP2)
    smp = step6_guyan_reduction(uset, sce)

    # STEP 7: Rigid-Body / Support Processing (RBMG1-RBMG4)
    rbmg = step7_rigid_body_support(uset, smp)

    # STEP 8: Real Eigenvalue Extraction — SciPy Lanczos (eigsh) / eigh + Sturm Check (READ)
    a_dof_labels = [
        f"G{uset.index_dof[int(g)][0]}:{DOF_LABELS[uset.index_dof[int(g)][1] - 1]}"
        for g in smp.a_global
    ]
    read_res = step8_read_eigensolver(
        smp.K_aa,
        smp.M_aa,
        model.eigrl,
        a_dof_labels=a_dof_labels,
        D_a=gpwg.D_g[smp.a_global, :],
    )

    # STEP 9: Eigenvector Normalization & Generalized Properties (READ / MODERS)
    modal = step9_normalize_and_generalized_props(smp.K_aa, smp.M_aa, read_res, model.eigrl.norm)

    # STEP 10: Data Recovery — Eigenvector Back-Expansion (SDR1)
    sdr1 = step10_sdr1_back_expand(uset, mce, sce, smp, modal)

    # STEP 11: Secondary Data Recovery — SPC Forces, Element Forces, Effective Mass (SDR2)
    sdr2 = step11_sdr2_forces_and_meffmass(uset, elements, M_gg, gpwg, sce, read_res, modal, sdr1)

    return Sol103Result(
        model=model,
        uset=uset,
        elements=elements,
        K_gg=K_gg,
        M_gg=M_gg,
        gpwg=gpwg,
        mce=mce,
        sce=sce,
        smp=smp,
        rbmg=rbmg,
        read=read_res,
        modal=modal,
        sdr1=sdr1,
        sdr2=sdr2,
    )


# =============================================================================
# VERIFICATION BENCHMARK: BEAM ELEMENT WITH A MASS ON EACH END
# =============================================================================

def build_beam_properties() -> Tuple[float, Mat1, PBar]:
    """Steel rectangular beam: L = 1.0 m, b = 0.04 m (y), h = 0.02 m (z), massless (rho=0)."""
    L = 1.0
    mat = Mat1(mid=1, E=2.1e11, nu=0.30, rho=0.0)
    b, h = 0.04, 0.02
    A = b * h
    Iz = h * (b**3) / 12.0   # Bending in xy-plane (stiffer)
    Iy = b * (h**3) / 12.0   # Bending in xz-plane (softer)
    J = rectangular_torsion_J(b, h)
    pbar = PBar(pid=1, mid=1, A=A, Iz=Iz, Iy=Iy, J=J)
    return L, mat, pbar


def verify_case_1_free_free() -> None:
    """
    CASE 1 (Primary): Free-Free 3D Beam Element (CBAR) with Equal End Masses &
    Rotary Inertia (CONM2 on each end) + SUPORT rigid-body check.
    Verifies:
      - Full 12-mode spectrum (6 rigid-body + 6 elastic) via scipy.linalg.eigh
      - Partial 11-mode extraction via scipy.sparse.linalg.eigsh (ARPACK Shift-Invert Lanczos)
      - Exact agreement with closed-form analytical natural frequencies & mode shapes
    """
    L, mat, pbar = build_beam_properties()
    m = 5.0
    Ixx, Iyy, Izz = 0.05, 0.04, 0.03

    model = NastranModel(
        title="CASE 1: FREE-FREE 3D BEAM WITH EQUAL END MASSES (CBAR + 2 CONM2 + SUPORT)",
        grids=[Grid(1, (0.0, 0.0, 0.0)), Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[CBar(eid=101, pid=1, ga=1, gb=2, v=(0.0, 1.0, 0.0))],
        conm2s=[
            Conm2(eid=201, gid=1, m=m, Ixx=Ixx, Iyy=Iyy, Izz=Izz),
            Conm2(eid=202, gid=2, m=m, Ixx=Ixx, Iyy=Iyy, Izz=Izz),
        ],
        suports=[(1, (1, 2, 3, 4, 5, 6))],  # Exercises Step 7 (RBMG1-RBMG4)
        eigrl=EigrlCard(nd=12, norm="MASS"),
    )

    res = run_sol103(model)
    print(step12_format_f06_output(res, print_all_modes=True))

    two_pi = 2.0 * np.pi
    analytical = [
        ("Rigid-Body Mode 1", 0.0),
        ("Rigid-Body Mode 2", 0.0),
        ("Rigid-Body Mode 3", 0.0),
        ("Rigid-Body Mode 4", 0.0),
        ("Rigid-Body Mode 5", 0.0),
        ("Rigid-Body Mode 6", 0.0),
        ("Torsion (Rx)", float(np.sqrt(2.0 * mat.G * pbar.J / (Ixx * L)) / two_pi)),
        ("Sym. Bending (xz)", float(np.sqrt(2.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi)),
        ("Antisym. S-Bending (xz)", float(np.sqrt(24.0 * mat.E * pbar.Iy / (m * L**3) + 6.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi)),
        ("Sym. Bending (xy)", float(np.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
        ("Antisym. S-Bending (xy)", float(np.sqrt(24.0 * mat.E * pbar.Iz / (m * L**3) + 6.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
        ("Axial Stretch (Tx)", float(np.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi)),
    ]
    analytical.sort(key=lambda item: item[1])

    print("\n  [ANALYTICAL COMPARISON — CASE 1]")
    print(f"  {'Mode':<5s} {'Description':<26s} {'SOL 103 (Hz)':>15s} {'Analytical (Hz)':>16s} {'Rel/Abs Err':>14s}")
    print("  " + "-" * 80)
    assert len(res.modal.cycles_hz) == 12
    assert res.read.sturm_low_count == 0 and res.read.sturm_high_count == 12
    assert res.rbmg.max_epsilon < 1e-12
    assert res.modal.max_m_ortho_err < 1e-12

    for i, (desc, f_ana) in enumerate(analytical):
        f_num = float(res.modal.cycles_hz[i])
        err = abs(f_num - f_ana) if f_ana == 0.0 else abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<26s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-9, f"Case 1 Mode {i + 1} ({desc}) error {err} exceeded tolerance!"

    # Also explicitly verify ARPACK Shift-and-Invert Lanczos (scipy.sparse.linalg.eigsh) for k=11 < 12
    model_lanczos = NastranModel(
        title=model.title + " [ARPACK LANCZOS k=11]",
        grids=model.grids,
        materials=model.materials,
        pbars=model.pbars,
        cbars=model.cbars,
        conm2s=model.conm2s,
        suports=model.suports,
        eigrl=EigrlCard(nd=11, norm="MASS"),
    )
    res_lanczos = run_sol103(model_lanczos)
    assert "eigsh" in res_lanczos.read.solver_used
    assert res_lanczos.read.sturm_low_count == 0 and res_lanczos.read.sturm_high_count == 11
    # Eigenvalues agree to machine precision relative to ||K||/||M|| (~1e-8 abs on rigid-body, <1e-12 rel on elastic)
    assert np.allclose(res_lanczos.read.eigenvalues, res.read.eigenvalues[:11], rtol=1e-12, atol=1e-8)
    assert np.allclose(res_lanczos.modal.cycles_hz[6:], res.modal.cycles_hz[6:11], rtol=1e-12, atol=0.0)
    assert np.max(res_lanczos.modal.cycles_hz[:6]) < 1e-5
    elastic_diff = float(np.max(np.abs(res_lanczos.modal.cycles_hz[6:] - res.modal.cycles_hz[6:11])))
    rb_max = float(np.max(res_lanczos.modal.cycles_hz[:6]))
    print(f"  ARPACK Shift-Invert Lanczos check (k=11 via {res_lanczos.read.solver_used}): "
          f"max RB freq = {rb_max:.2e} Hz, max elastic diff = {elastic_diff:.2e} Hz -> EXACT!")

    # Verify analytical mode-shape ratio for Antisym. S-Bending (xy)
    idx_anti_xy = next(i for i, (d, _) in enumerate(analytical) if "Antisym. S-Bending (xy)" in d)
    uy1 = float(res.sdr1.phi_g[res.uset.dof_index[(1, 2)], idx_anti_xy])
    rz1 = float(res.sdr1.phi_g[res.uset.dof_index[(1, 6)], idx_anti_xy])
    uy2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 2)], idx_anti_xy])
    rz2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 6)], idx_anti_xy])
    ratio_num = rz1 / uy1
    ratio_ana = (m * L) / (2.0 * Izz)
    assert abs(uy1 + uy2) < 1e-12 and abs(rz1 - rz2) < 1e-12
    assert abs(ratio_num - ratio_ana) / abs(ratio_ana) < 1e-11
    print(f"  Mode shape check (Antisym xy): theta_z1/u_y1 = {ratio_num:.6f} (analytical {ratio_ana:.6f}) -> EXACT!")


def verify_case_2_cantilever_guyan() -> None:
    """
    CASE 2: Cantilever Beam with Pure Point Mass on Each End (I_rot = 0).
    Exercises Step 5 (SPC / SCE1 fixing Grid 1) + Step 6 (Guyan Reduction SMP1/SMP2
    omitting massless rotational DOFs at Grid 2) + Step 10 (SDR1 tip-slope recovery)
    + Step 11 (SDR2 root SPC reaction forces).
    """
    L, mat, pbar = build_beam_properties()
    m = 5.0

    model = NastranModel(
        title="CASE 2: CANTILEVER BEAM WITH END MASSES + GUYAN REDUCTION (SPC + OMIT)",
        grids=[Grid(1, (0.0, 0.0, 0.0)), Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[CBar(eid=101, pid=1, ga=1, gb=2, v=(0.0, 1.0, 0.0))],
        conm2s=[
            Conm2(eid=201, gid=1, m=m),  # Mass at clamped end (in GPWG, removed by SCE1)
            Conm2(eid=202, gid=2, m=m),  # Point mass at free tip (zero rotary inertia)
        ],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],        # Exercises Step 5 (SCE1)
        omits=[(2, (4, 5, 6))],                 # Exercises Step 6 (SMP1/SMP2 Guyan reduction!)
        eigrl=EigrlCard(nd=3, norm="MAX"),      # Also exercises NORM=MAX
    )

    res = run_sol103(model)
    print("\n" + step12_format_f06_output(res, print_all_modes=True))

    two_pi = 2.0 * np.pi
    analytical = [
        ("Cantilever Bending (xz)", float(np.sqrt(3.0 * mat.E * pbar.Iy / (m * L**3)) / two_pi)),
        ("Cantilever Bending (xy)", float(np.sqrt(3.0 * mat.E * pbar.Iz / (m * L**3)) / two_pi)),
        ("Cantilever Axial (x)", float(np.sqrt(mat.E * pbar.A / (m * L)) / two_pi)),
    ]

    print("\n  [ANALYTICAL COMPARISON — CASE 2 (SPC + GUYAN REDUCTION + SDR1/SDR2)]")
    print(f"  {'Mode':<5s} {'Description':<26s} {'SOL 103 (Hz)':>15s} {'Analytical (Hz)':>16s} {'Rel Error':>14s}")
    print("  " + "-" * 80)
    assert len(res.modal.cycles_hz) == 3
    assert res.read.sturm_low_count == 0 and res.read.sturm_high_count == 3

    for i, (desc, f_ana) in enumerate(analytical):
        f_num = float(res.modal.cycles_hz[i])
        err = abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<26s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-11, f"Case 2 Mode {i + 1} error {err}!"

    # Verify SDR1 Guyan back-expansion recovered exact tip slopes
    uz2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 3)], 0])
    ry2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 5)], 0])
    assert abs(ry2 - (-1.5 / L * uz2)) < 1e-12

    uy2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 2)], 1])
    rz2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 6)], 1])
    assert abs(rz2 - (1.5 / L * uy2)) < 1e-12

    # Verify SDR2 root SPC shear force & bending moment for Mode 2 (uy2 = 1.0)
    k_tip_xy = 3.0 * mat.E * pbar.Iz / (L**3)
    ry_spc = float(res.sdr2.Q_g[res.uset.dof_index[(1, 2)], 1])
    mz_spc = float(res.sdr2.Q_g[res.uset.dof_index[(1, 6)], 1])
    assert abs(ry_spc - (-k_tip_xy * uy2)) / k_tip_xy < 1e-12
    assert abs(mz_spc - (-k_tip_xy * L * uy2)) / (k_tip_xy * L) < 1e-12
    print(f"  SDR1 Guyan recovery check: theta_z2/u_y2 = {rz2 / uy2:.6f} (exact {1.5 / L:.6f}) -> EXACT!")
    print(f"  SDR2 Root SPC Force check: R_y1 = {ry_spc:.4f} N, M_z1 = {mz_spc:.4f} N*m (exact {-k_tip_xy:.4f}) -> EXACT!")


def verify_case_3_mpc_planar() -> None:
    """
    CASE 3: Free-Free Planar Beam with Equal End Masses + MPC (u_x2 + u_x1 = 0).
    Exercises Step 4 (MCE1 / MCE2 eliminating axial rigid-body mode via m-set),
    Step 5 (planar SPCs T3, R1, R2), Step 8 (eigensolver + Sturm), and Step 10
    (SDR1 MPC recovery Phi_m = G_m Phi_n).
    """
    L, mat, pbar = build_beam_properties()
    m = 5.0
    Izz = 0.03

    model = NastranModel(
        title="CASE 3: FREE-FREE PLANAR BEAM WITH END MASSES + MPC (MCE1/MCE2 + SCE1)",
        grids=[Grid(1, (0.0, 0.0, 0.0)), Grid(2, (L, 0.0, 0.0))],
        materials={1: mat},
        pbars={1: pbar},
        cbars=[CBar(eid=101, pid=1, ga=1, gb=2, v=(0.0, 1.0, 0.0))],
        conm2s=[
            Conm2(eid=201, gid=1, m=m, Ixx=0.05, Iyy=0.04, Izz=Izz),
            Conm2(eid=202, gid=2, m=m, Ixx=0.05, Iyy=0.04, Izz=Izz),
        ],
        # MPC: 1.0 * u_x2 + 1.0 * u_x1 = 0  =>  u_x2 (m-set) = -u_x1
        mpcs=[MPCEquation(terms=[(2, 1, 1.0), (1, 1, 1.0)])],
        spcs=[(1, (3, 4, 5)), (2, (3, 4, 5))],
        eigrl=EigrlCard(nd=5, norm="MASS"),
    )

    res = run_sol103(model)
    print("\n" + step12_format_f06_output(res, print_all_modes=False))

    two_pi = 2.0 * np.pi
    analytical = [
        ("Planar Rigid-Body 1 (Ty/Rz)", 0.0),
        ("Planar Rigid-Body 2 (Ty/Rz)", 0.0),
        ("Sym. Bending (xy)", float(np.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
        ("Antisym. S-Bending (xy)", float(np.sqrt(24.0 * mat.E * pbar.Iz / (m * L**3) + 6.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi)),
        ("Axial Stretch (MPC-enforced)", float(np.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi)),
    ]

    print("\n  [ANALYTICAL COMPARISON — CASE 3 (MPC MCE1/MCE2 + SDR1 RECOVERY)]")
    print(f"  {'Mode':<5s} {'Description':<30s} {'SOL 103 (Hz)':>15s} {'Analytical (Hz)':>16s} {'Rel/Abs Err':>14s}")
    print("  " + "-" * 84)
    assert len(res.modal.cycles_hz) == 5
    for i, (desc, f_ana) in enumerate(analytical):
        f_num = float(res.modal.cycles_hz[i])
        err = abs(f_num - f_ana) if f_ana == 0.0 else abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<30s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-10, f"Case 3 Mode {i + 1} error {err}!"

    ux1 = float(res.sdr1.phi_g[res.uset.dof_index[(1, 1)], 4])
    ux2 = float(res.sdr1.phi_g[res.uset.dof_index[(2, 1)], 4])
    assert abs(ux1 + ux2) < 1e-13 and abs(ux1) > 0.1
    print(f"  SDR1 MPC recovery check (Axial mode): u_x1 = {ux1:+.6f}, u_x2 = {ux2:+.6f} (u_x1 + u_x2 = {ux1 + ux2:.2e}) -> EXACT!")


if __name__ == "__main__":
    verify_case_1_free_free()
    verify_case_2_cantilever_guyan()
    verify_case_3_mpc_planar()
    print("\nALL SOL 103 ANALYTICAL VERIFICATION CHECKS PASSED TO MACHINE PRECISION!")
