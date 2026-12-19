#!/usr/bin/env python3
"""
NASTRAN SOL 103 (Normal Modes Analysis) — Step-by-Step Reference Implementation
===============================================================================

Implements all 12 steps of NASTRAN SOL 103 (SEMODES / MODES) from scratch using
only the Python standard library (no external NumPy/SciPy dependencies), so
every matrix transformation and numerical algorithm (Bunch-Kaufman LDL^T DCMP,
FBS, Sturm sequence root counting, Shift-and-Invert Lanczos with full
M-reorthogonalization, Implicit QL tridiagonal eigensolver with Wilkinson
shifts, Guyan reduction, MPC/SPC elimination, and SDR1/SDR2 data recovery) is
transparently visible and directly tied to NASTRAN_SOL103_REVIEW.md.

Every phase is labeled with `# STEP N:` comments matching the numbered sections
in `NASTRAN_SOL103_REVIEW.md`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Matrix = List[List[float]]
Vector = List[float]

DOF_LABELS = ("T1", "T2", "T3", "R1", "R2", "R3")


# =============================================================================
# LINEAR ALGEBRA KERNELS (Pure Python — Used by DMAP Modules Below)
# =============================================================================

def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int) -> Matrix:
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def copy_matrix(a: Matrix) -> Matrix:
    return [row[:] for row in a]


def transpose(a: Matrix) -> Matrix:
    if not a:
        return []
    r, c = len(a), len(a[0])
    return [[a[i][j] for i in range(r)] for j in range(c)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    if not a or not b or not b[0]:
        return zeros(len(a), len(b[0]) if b else 0)
    r, k_dim, c = len(a), len(a[0]), len(b[0])
    out = zeros(r, c)
    for i in range(r):
        ai = a[i]
        oi = out[i]
        for k in range(k_dim):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(c):
                oi[j] += aik * bk[j]
    return out


def matvec(a: Matrix, x: Vector) -> Vector:
    return [sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a))]


def dot(u: Vector, v: Vector) -> float:
    return sum(ui * vi for ui, vi in zip(u, v))


def norm2(u: Vector) -> float:
    return math.sqrt(dot(u, u))


def mat_add(a: Matrix, b: Matrix, scale_b: float = 1.0) -> Matrix:
    r, c = len(a), len(a[0]) if a else 0
    return [[a[i][j] + scale_b * b[i][j] for j in range(c)] for i in range(r)]


def symmetrize(a: Matrix) -> Matrix:
    n = len(a)
    out = zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            val = 0.5 * (a[i][j] + a[j][i])
            out[i][j] = val
            out[j][i] = val
    return out


def submatrix(a: Matrix, rows: Sequence[int], cols: Sequence[int]) -> Matrix:
    return [[a[i][j] for j in cols] for i in rows]


def cross3(u: Vector, v: Vector) -> Vector:
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def skew3(r: Vector) -> Matrix:
    """Skew-symmetric cross-product matrix [r]_x such that [r]_x w = r x w."""
    rx, ry, rz = r
    return [
        [0.0, -rz, ry],
        [rz, 0.0, -rx],
        [-ry, rx, 0.0],
    ]


def solve_general_lu(a: Matrix, b_mat: Matrix) -> Matrix:
    """Gaussian elimination with partial pivoting solving A X = B (used by MCE1)."""
    n = len(a)
    m = len(b_mat[0]) if b_mat else 0
    if n == 0 or m == 0:
        return zeros(n, m)
    aug = [a[i][:] + b_mat[i][:] for i in range(n)]
    for col in range(n):
        piv_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv_row][col]) < 1e-14:
            raise ValueError("Singular matrix encountered in LU factorization (MCE1).")
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / piv
            if factor != 0.0:
                for c in range(col, n + m):
                    aug[r][c] -= factor * aug[col][c]
    x = zeros(n, m)
    for r in range(n - 1, -1, -1):
        piv = aug[r][r]
        for c in range(m):
            s = aug[r][n + c] - sum(aug[r][k] * x[k][c] for k in range(r + 1, n))
            x[r][c] = s / piv
    return x


def jacobi_symmetric_eig(a: Matrix, max_iter: int = 100, tol: float = 1e-14) -> Tuple[Vector, Matrix]:
    """Symmetric Jacobi eigensolver for small blocks (3x3 in GPWG & GPSP)."""
    n = len(a)
    d = copy_matrix(a)
    v = eye(n)
    for _ in range(max_iter * max(1, n * n)):
        p, q = 0, 1
        max_off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(d[i][j]) > max_off:
                    max_off = abs(d[i][j])
                    p, q = i, j
        if max_off <= tol:
            break
        diff = d[q][q] - d[p][p]
        if abs(d[p][q]) < abs(diff) * 1e-36:
            t = d[p][q] / diff
        else:
            phi = diff / (2.0 * d[p][q])
            t = 1.0 / (abs(phi) + math.hypot(phi, 1.0))
            if phi < 0.0:
                t = -t
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        h = t * d[p][q]
        d[p][p] -= h
        d[q][q] += h
        d[p][q] = d[q][p] = 0.0
        for i in range(n):
            if i != p and i != q:
                g = d[i][p]
                h_val = d[i][q]
                d[i][p] = d[p][i] = g - s * (h_val + g * tau)
                d[i][q] = d[q][i] = h_val + s * (g - h_val * tau)
        for i in range(n):
            g = v[i][p]
            h_val = v[i][q]
            v[i][p] = g - s * (h_val + g * tau)
            v[i][q] = h_val + s * (g - h_val * tau)
    eigvals = [d[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: eigvals[i])
    eigvals_sorted = [eigvals[i] for i in order]
    v_sorted = [[v[r][order[c]] for c in range(n)] for r in range(n)]
    return eigvals_sorted, v_sorted


@dataclass
class BunchKaufmanFactor:
    """Symmetric indefinite factorization P A P^T = L D L^T (NASTRAN DCMP)."""
    n: int
    perm: List[int]
    L: Matrix
    blocks: List[Tuple]  # (k, 1, d) or (k, 2, a, b, c)
    neg_count: int
    pos_count: int
    zero_count: int


def dcmp_bunch_kaufman(a: Matrix, zero_tol: float = 1e-14) -> BunchKaufmanFactor:
    """
    Symmetric Indefinite Bunch-Kaufman Factorization: P A P^T = L D L^T.
    Corresponds to NASTRAN's DCMP module. Provides exact Sylvester inertia
    (Sturm sequence count) via 1x1 and 2x2 diagonal blocks in D.
    """
    n = len(a)
    w = symmetrize(a)
    perm = list(range(n))
    L = eye(n)
    blocks: List[Tuple] = []
    alpha = (1.0 + math.sqrt(17.0)) / 8.0

    def swap_rc(i: int, j: int, upto_col: int) -> None:
        if i == j:
            return
        w[i], w[j] = w[j], w[i]
        for row in w:
            row[i], row[j] = row[j], row[i]
        perm[i], perm[j] = perm[j], perm[i]
        for c in range(upto_col):
            L[i][c], L[j][c] = L[j][c], L[i][c]

    k = 0
    while k < n:
        if k == n - 1:
            piv_size = 1
        else:
            r = max(range(k + 1, n), key=lambda i: abs(w[i][k]))
            lam = abs(w[r][k])
            akk = abs(w[k][k])
            if akk == 0.0 and lam == 0.0:
                piv_size = 1
            elif akk >= alpha * lam:
                piv_size = 1
            else:
                sigma = max(abs(w[i][r]) for i in range(k, n) if i != r)
                if akk * sigma >= alpha * lam * lam:
                    piv_size = 1
                elif abs(w[r][r]) >= alpha * sigma:
                    swap_rc(k, r, k)
                    piv_size = 1
                else:
                    swap_rc(k + 1, r, k)
                    piv_size = 2

        if piv_size == 1:
            d = w[k][k]
            if abs(d) <= zero_tol:
                raise ValueError(f"Zero/near-singular 1x1 pivot at index {k} (d={d:.3e}) in DCMP.")
            blocks.append((k, 1, d))
            for i in range(k + 1, n):
                L[i][k] = w[i][k] / d
            for i in range(k + 1, n):
                lik = L[i][k]
                if lik == 0.0:
                    continue
                for j in range(k + 1, i + 1):
                    val = w[i][j] - lik * w[j][k]
                    w[i][j] = val
                    w[j][i] = val
            k += 1
        else:
            a11, a21, a22 = w[k][k], w[k + 1][k], w[k + 1][k + 1]
            det = a11 * a22 - a21 * a21
            if abs(det) <= zero_tol * zero_tol:
                raise ValueError(f"Zero/near-singular 2x2 pivot at index {k} (det={det:.3e}) in DCMP.")
            blocks.append((k, 2, a11, a21, a22))
            for i in range(k + 2, n):
                w1, w2 = w[i][k], w[i][k + 1]
                L[i][k] = (a22 * w1 - a21 * w2) / det
                L[i][k + 1] = (-a21 * w1 + a11 * w2) / det
            for i in range(k + 2, n):
                li1, li2 = L[i][k], L[i][k + 1]
                for j in range(k + 2, i + 1):
                    val = w[i][j] - (li1 * w[j][k] + li2 * w[j][k + 1])
                    w[i][j] = val
                    w[j][i] = val
            k += 2

    # Sylvester's Law of Inertia: count negative / positive eigenvalues of D
    neg = pos = zc = 0
    for blk in blocks:
        if blk[1] == 1:
            d = blk[2]
            if d < -zero_tol:
                neg += 1
            elif d > zero_tol:
                pos += 1
            else:
                zc += 1
        else:
            _, _, a11, a21, a22 = blk
            det = a11 * a22 - a21 * a21
            tr = a11 + a22
            if det < 0.0:
                neg += 1
                pos += 1
            elif det > 0.0:
                if tr < 0.0:
                    neg += 2
                else:
                    pos += 2
            else:
                zc += 1
                if tr < 0.0:
                    neg += 1
                elif tr > 0.0:
                    pos += 1
                else:
                    zc += 1

    return BunchKaufmanFactor(n=n, perm=perm, L=L, blocks=blocks, neg_count=neg, pos_count=pos, zero_count=zc)


def fbs_bunch_kaufman_vec(fac: BunchKaufmanFactor, b: Vector) -> Vector:
    """Forward/Backward Substitution (NASTRAN FBS) solving A x = b from Bunch-Kaufman factors."""
    n = fac.n
    y = [b[fac.perm[i]] for i in range(n)]
    # Forward solve: L z = y
    z = [0.0] * n
    for i in range(n):
        s = y[i]
        li = fac.L[i]
        for j in range(i):
            s -= li[j] * z[j]
        z[i] = s
    # Block-diagonal solve: D u = z
    u = [0.0] * n
    for blk in fac.blocks:
        k = blk[0]
        if blk[1] == 1:
            u[k] = z[k] / blk[2]
        else:
            _, _, a11, a21, a22 = blk
            det = a11 * a22 - a21 * a21
            u[k] = (a22 * z[k] - a21 * z[k + 1]) / det
            u[k + 1] = (-a21 * z[k] + a11 * z[k + 1]) / det
    # Backward solve: L^T v = u
    v = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = u[i]
        for j in range(i + 1, n):
            s -= fac.L[j][i] * v[j]
        v[i] = s
    # Unpermute
    x = [0.0] * n
    for i in range(n):
        x[fac.perm[i]] = v[i]
    return x


def fbs_bunch_kaufman_mat(fac: BunchKaufmanFactor, b_mat: Matrix) -> Matrix:
    """Multi-RHS Forward/Backward Substitution solving A X = B."""
    if not b_mat or not b_mat[0]:
        return zeros(fac.n, 0)
    cols = len(b_mat[0])
    x_cols = [fbs_bunch_kaufman_vec(fac, [b_mat[r][c] for r in range(fac.n)]) for c in range(cols)]
    return [[x_cols[c][r] for c in range(cols)] for r in range(fac.n)]


def tridiag_implicit_ql(diag: Vector, subdiag: Vector, max_iter: int = 60) -> Tuple[Vector, Matrix]:
    """
    Implicit QL Algorithm with Wilkinson Shifts (EISPACK TQL2) for symmetric
    tridiagonal eigenproblem T Z = Z diag(theta).
    """
    n = len(diag)
    d = diag[:]
    e = subdiag[:] + [0.0]
    z = eye(n)

    for l in range(n):
        it = 0
        while True:
            # Find smallest m >= l such that e[m] is negligible
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-15 * dd or abs(e[m]) <= 1e-30:
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > max_iter:
                raise RuntimeError("Implicit QL failed to converge on tridiagonal matrix.")
            # Wilkinson shift
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                # Accumulate eigenvectors
                for k in range(n):
                    zk_i1 = z[k][i + 1]
                    z[k][i + 1] = s * z[k][i] + c * zk_i1
                    z[k][i] = c * z[k][i] - s * zk_i1
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
    return d, z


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
    g_set: List[int]
    m_set: List[int]
    n_set: List[int]
    s_user_set: List[int]
    o_user_set: List[int]
    r_user_set: List[int]


def step1_process_input_and_uset(model: NastranModel) -> USetTable:
    """
    STEP 1 (IFP, GP1-GP4, TA1):
    Build internal grid ordering, DOF index mapping (g-set), and initial USET
    classifications for m-set (MPC), user s-set (SPC + GRID PS), o-set (OMIT),
    and r-set (SUPORT).
    """
    dof_index: Dict[Tuple[int, int], int] = {}
    index_dof: List[Tuple[int, int]] = []
    idx = 0
    for grid in model.grids:
        for comp in range(1, 7):
            dof_index[(grid.gid, comp)] = idx
            index_dof.append((grid.gid, comp))
            idx += 1

    ng = idx
    g_set = list(range(ng))

    # Identify m-set (first term of each MPC equation is dependent, per NASTRAN convention)
    m_set_flags = set()
    for eq in model.mpcs:
        dep_gid, dep_comp, _ = eq.terms[0]
        m_set_flags.add(dof_index[(dep_gid, dep_comp)])
    m_set = sorted(m_set_flags)
    n_set = [i for i in g_set if i not in m_set_flags]

    # Identify user SPCs (SPC cards + permanent GRID PS constraints)
    s_flags = set()
    for grid in model.grids:
        for comp in grid.ps:
            s_flags.add(dof_index[(grid.gid, comp)])
    for gid, comps in model.spcs:
        for comp in comps:
            s_flags.add(dof_index[(gid, comp)])
    s_user_set = sorted(s_flags)

    # Identify user OMITs (o-set) and SUPORTs (r-set)
    o_flags = {dof_index[(gid, comp)] for gid, comps in model.omits for comp in comps}
    r_flags = {dof_index[(gid, comp)] for gid, comps in model.suports for comp in comps}

    return USetTable(
        ng=ng,
        dof_index=dof_index,
        index_dof=index_dof,
        g_set=g_set,
        m_set=m_set,
        n_set=n_set,
        s_user_set=s_user_set,
        o_user_set=sorted(o_flags),
        r_user_set=sorted(r_flags),
    )


# =============================================================================
# STEP 2: ELEMENT STIFFNESS & MASS MATRIX GENERATION
# (NASTRAN DMAP Module: EMG)
# =============================================================================

@dataclass
class ElementRecord:
    eid: int
    etype: str
    dof_indices: List[int]
    k_local: Matrix
    m_local: Matrix
    T_e: Matrix
    k_global: Matrix
    m_global: Matrix


def _cbar_local_stiffness(E: float, G: float, A: float, Iz: float, Iy: float, J: float, L: float) -> Matrix:
    """12x12 local Euler-Bernoulli CBAR stiffness matrix (ux, uy, uz, rx, ry, rz per node)."""
    k = zeros(12, 12)
    # Axial (0, 6)
    ea = E * A / L
    k[0][0] = k[6][6] = ea
    k[0][6] = k[6][0] = -ea

    # Torsion (3, 9)
    gj = G * J / L
    k[3][3] = k[9][9] = gj
    k[3][9] = k[9][3] = -gj

    # Bending in local xy-plane: [uy1=1, rz1=5, uy2=7, rz2=11], theta_z = +du_y/dx
    cxy = E * Iz / (L ** 3)
    bxy = [
        [12.0, 6.0 * L, -12.0, 6.0 * L],
        [6.0 * L, 4.0 * L * L, -6.0 * L, 2.0 * L * L],
        [-12.0, -6.0 * L, 12.0, -6.0 * L],
        [6.0 * L, 2.0 * L * L, -6.0 * L, 4.0 * L * L],
    ]
    xy_idx = [1, 5, 7, 11]
    for a in range(4):
        for b in range(4):
            k[xy_idx[a]][xy_idx[b]] = cxy * bxy[a][b]

    # Bending in local xz-plane: [uz1=2, ry1=4, uz2=8, ry2=10], theta_y = -du_z/dx
    cxz = E * Iy / (L ** 3)
    bxz = [
        [12.0, -6.0 * L, -12.0, -6.0 * L],
        [-6.0 * L, 4.0 * L * L, 6.0 * L, 2.0 * L * L],
        [-12.0, 6.0 * L, 12.0, 6.0 * L],
        [-6.0 * L, 2.0 * L * L, 6.0 * L, 4.0 * L * L],
    ]
    xz_idx = [2, 4, 8, 10]
    for a in range(4):
        for b in range(4):
            k[xz_idx[a]][xz_idx[b]] = cxz * bxz[a][b]

    return k


def _cbar_local_mass(rho: float, A: float, Iz: float, Iy: float, L: float, coupmass: int) -> Matrix:
    """12x12 local CBAR mass matrix: lumped (COUPMASS=-1) or consistent (COUPMASS=+1)."""
    m = zeros(12, 12)
    total_mass = rho * A * L
    if total_mass == 0.0:
        return m

    if coupmass < 0:
        # NASTRAN default lumped mass: half beam mass on each node's translational DOFs
        half_m = 0.5 * total_mass
        for idx in (0, 1, 2, 6, 7, 8):
            m[idx][idx] = half_m
        return m

    # Consistent (coupled) mass matrix
    # Axial
    m[0][0] = m[6][6] = total_mass / 3.0
    m[0][6] = m[6][0] = total_mass / 6.0
    # Torsion
    ip = Iy + Iz
    jm = rho * ip * L
    m[3][3] = m[9][9] = jm / 3.0
    m[3][9] = m[9][3] = jm / 6.0
    # Bending xy [uy1=1, rz1=5, uy2=7, rz2=11]
    c = total_mass / 420.0
    mxy = [
        [156.0, 22.0 * L, 54.0, -13.0 * L],
        [22.0 * L, 4.0 * L * L, 13.0 * L, -3.0 * L * L],
        [54.0, 13.0 * L, 156.0, -22.0 * L],
        [-13.0 * L, -3.0 * L * L, -22.0 * L, 4.0 * L * L],
    ]
    xy_idx = [1, 5, 7, 11]
    for a in range(4):
        for b in range(4):
            m[xy_idx[a]][xy_idx[b]] = c * mxy[a][b]
    # Bending xz [uz1=2, ry1=4, uz2=8, ry2=10] (theta_y = -dw/dx flips cross signs)
    mxz = [
        [156.0, -22.0 * L, 54.0, 13.0 * L],
        [-22.0 * L, 4.0 * L * L, -13.0 * L, -3.0 * L * L],
        [54.0, -13.0 * L, 156.0, 22.0 * L],
        [13.0 * L, -3.0 * L * L, 22.0 * L, 4.0 * L * L],
    ]
    xz_idx = [2, 4, 8, 10]
    for a in range(4):
        for b in range(4):
            m[xz_idx[a]][xz_idx[b]] = c * mxz[a][b]
    return m


def _cbar_transform(xa: Sequence[float], xb: Sequence[float], v_vec: Sequence[float]) -> Tuple[float, Matrix]:
    """Build 12x12 local-from-global transformation matrix T_e for CBAR."""
    dx = [xb[i] - xa[i] for i in range(3)]
    L = norm2(dx)
    if L <= 0.0:
        raise ValueError("Zero-length CBAR element.")
    ex = [c / L for c in dx]
    ez_raw = cross3(ex, list(v_vec))
    ez_norm = norm2(ez_raw)
    if ez_norm <= 1e-12:
        raise ValueError("CBAR orientation vector v is collinear with beam axis.")
    ez = [c / ez_norm for c in ez_raw]
    ey = cross3(ez, ex)
    R = [ex, ey, ez]
    T_e = zeros(12, 12)
    for blk in range(4):
        off = 3 * blk
        for r in range(3):
            for c in range(3):
                T_e[off + r][off + c] = R[r][c]
    return L, T_e


def _conm2_mass_matrix(cm: Conm2) -> Matrix:
    """6x6 CONM2 concentrated mass matrix including CG offset and inertia tensor."""
    m = cm.m
    rx = skew3(list(cm.offset))
    rx_t = transpose(rx)
    # Parallel-axis contribution m * [r]_x^T [r]_x
    pa = matmul(rx_t, rx)
    I_cg = [
        [cm.Ixx, -cm.Iyx, -cm.Izx],
        [-cm.Iyx, cm.Iyy, -cm.Izy],
        [-cm.Izx, -cm.Izy, cm.Izz],
    ]
    M = zeros(6, 6)
    for i in range(3):
        M[i][i] = m
        for j in range(3):
            M[i][3 + j] = -m * rx[i][j]
            M[3 + i][j] = m * rx[i][j]
            M[3 + i][3 + j] = I_cg[i][j] + m * pa[i][j]
    return M


def step2_generate_element_matrices(model: NastranModel, uset: USetTable) -> List[ElementRecord]:
    """
    STEP 2 (EMG):
    Generate local & globally transformed element stiffness (KELM) and mass
    (MELM) matrices for every CBAR and CONM2 element.
    """
    grid_xyz = {g.gid: g.xyz for g in model.grids}
    records: List[ElementRecord] = []

    for bar in model.cbars:
        prop = model.pbars[bar.pid]
        mat = model.materials[prop.mid]
        L, T_e = _cbar_transform(grid_xyz[bar.ga], grid_xyz[bar.gb], bar.v)
        k_loc = _cbar_local_stiffness(mat.E, mat.G, prop.A, prop.Iz, prop.Iy, prop.J, L)
        m_loc = _cbar_local_mass(mat.rho, prop.A, prop.Iz, prop.Iy, L, model.coupmass)
        T_e_t = transpose(T_e)
        k_glob = symmetrize(matmul(T_e_t, matmul(k_loc, T_e)))
        m_glob = symmetrize(matmul(T_e_t, matmul(m_loc, T_e)))
        dofs = [uset.dof_index[(bar.ga, c)] for c in range(1, 7)] + [
            uset.dof_index[(bar.gb, c)] for c in range(1, 7)
        ]
        records.append(ElementRecord(bar.eid, "CBAR", dofs, k_loc, m_loc, T_e, k_glob, m_glob))

    for cm in model.conm2s:
        m_glob = _conm2_mass_matrix(cm)
        k_glob = zeros(6, 6)
        dofs = [uset.dof_index[(cm.gid, c)] for c in range(1, 7)]
        records.append(ElementRecord(cm.eid, "CONM2", dofs, k_glob, m_glob, eye(6), k_glob, m_glob))

    return records


# =============================================================================
# STEP 3: GLOBAL MATRIX ASSEMBLY (EMA) & GRID POINT WEIGHT GENERATOR (GPWG)
# =============================================================================

@dataclass
class GPWGResult:
    ref_point: Tuple[float, float, float]
    D_g: Matrix         # ng x 6 rigid-body transformation matrix
    M0: Matrix          # 6 x 6 rigid-body mass matrix about ref_point
    total_mass: float
    cg: Tuple[float, float, float]
    I_cg: Matrix        # 3 x 3 inertia tensor about CG
    principal_inertias: Vector


def step3_assemble_global_and_gpwg(
    model: NastranModel, uset: USetTable, elements: List[ElementRecord]
) -> Tuple[Matrix, Matrix, GPWGResult]:
    """
    STEP 3 (EMA & GPWG):
    Assemble global g-set stiffness (KGG) and mass (MGG) matrices, then compute
    total mass, center of gravity, and inertia tensor via GPWG.
    """
    ng = uset.ng
    K_gg = zeros(ng, ng)
    M_gg = zeros(ng, ng)

    for rec in elements:
        dofs = rec.dof_indices
        ne = len(dofs)
        for i in range(ne):
            gi = dofs[i]
            for j in range(ne):
                gj = dofs[j]
                K_gg[gi][gj] += rec.k_global[i][j]
                M_gg[gi][gj] += model.wtmass * rec.m_global[i][j]

    K_gg = symmetrize(K_gg)
    M_gg = symmetrize(M_gg)

    # GPWG: rigid-body transformation D_g about reference point GRDPNT
    if model.grdpnt == 0:
        ref = (0.0, 0.0, 0.0)
    else:
        ref = next(g.xyz for g in model.grids if g.gid == model.grdpnt)

    D_g = zeros(ng, 6)
    for grid in model.grids:
        r = [grid.xyz[i] - ref[i] for i in range(3)]
        rx = skew3(r)
        base = uset.dof_index[(grid.gid, 1)]
        for i in range(3):
            D_g[base + i][i] = 1.0
            D_g[base + 3 + i][3 + i] = 1.0
            for j in range(3):
                D_g[base + i][3 + j] = -rx[i][j]

    M0 = symmetrize(matmul(transpose(D_g), matmul(M_gg, D_g)))
    total_mass = (M0[0][0] + M0[1][1] + M0[2][2]) / 3.0

    # Extract CG from M0[0..2][3..5] = -m * [r_cg]_x
    # Since -[r]_x = [[0, z, -y], [-z, 0, x], [y, -x, 0]], we have:
    # M0[1][5] = m*cx, M0[2][3] = m*cy, M0[0][4] = m*cz
    if total_mass > 1e-15:
        cx = M0[1][5] / total_mass
        cy = M0[2][3] / total_mass
        cz = M0[0][4] / total_mass
        cg = (ref[0] + cx, ref[1] + cy, ref[2] + cz)
    else:
        cx = cy = cz = 0.0
        cg = ref

    # Shift inertia tensor from reference point to CG (parallel-axis theorem)
    r_cg_sk = skew3([cx, cy, cz])
    shift_term = matmul(transpose(r_cg_sk), r_cg_sk)
    I_cg = [[M0[3 + i][3 + j] - total_mass * shift_term[i][j] for j in range(3)] for i in range(3)]
    I_cg = symmetrize(I_cg)
    principal_inertias, _ = jacobi_symmetric_eig(I_cg)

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
    R_mg: Matrix   # nm x ng constraint matrix
    G_m: Matrix    # nm x nn transformation matrix: u_m = G_m u_n
    K_nn: Matrix
    M_nn: Matrix


def step4_eliminate_mpcs(
    model: NastranModel, uset: USetTable, K_gg: Matrix, M_gg: Matrix
) -> MCEData:
    """
    STEP 4 (MCE1, MCE2):
    Eliminate dependent m-set DOFs via u_m = G_m u_n, reducing K_gg, M_gg to
    n-set matrices K_nn and M_nn.
    """
    nm = len(uset.m_set)
    nn = len(uset.n_set)
    if nm == 0:
        return MCEData(R_mg=[], G_m=zeros(0, nn), K_nn=copy_matrix(K_gg), M_nn=copy_matrix(M_gg))

    # Build R_mg (nm x ng)
    R_mg = zeros(nm, uset.ng)
    for row, eq in enumerate(model.mpcs):
        for gid, comp, coeff in eq.terms:
            R_mg[row][uset.dof_index[(gid, comp)]] += coeff

    # MCE1: Partition R_mg = [R_mm, R_mn] and solve R_mm G_m = -R_mn
    R_mm = submatrix(R_mg, range(nm), uset.m_set)
    R_mn = submatrix(R_mg, range(nm), uset.n_set)
    neg_R_mn = [[-val for val in row] for row in R_mn]
    G_m = solve_general_lu(R_mm, neg_R_mn)

    # MCE2: Partition K_gg, M_gg into (n, m) blocks and apply congruence reduction
    K_nn_bar = submatrix(K_gg, uset.n_set, uset.n_set)
    K_nm = submatrix(K_gg, uset.n_set, uset.m_set)
    K_mn = submatrix(K_gg, uset.m_set, uset.n_set)
    K_mm = submatrix(K_gg, uset.m_set, uset.m_set)

    M_nn_bar = submatrix(M_gg, uset.n_set, uset.n_set)
    M_nm = submatrix(M_gg, uset.n_set, uset.m_set)
    M_mn = submatrix(M_gg, uset.m_set, uset.n_set)
    M_mm = submatrix(M_gg, uset.m_set, uset.m_set)

    G_m_t = transpose(G_m)
    K_nn = mat_add(K_nn_bar, matmul(K_nm, G_m))
    K_nn = mat_add(K_nn, matmul(G_m_t, K_mn))
    K_nn = mat_add(K_nn, matmul(G_m_t, matmul(K_mm, G_m)))
    K_nn = symmetrize(K_nn)

    M_nn = mat_add(M_nn_bar, matmul(M_nm, G_m))
    M_nn = mat_add(M_nn, matmul(G_m_t, M_mn))
    M_nn = mat_add(M_nn, matmul(G_m_t, matmul(M_mm, G_m)))
    M_nn = symmetrize(M_nn)

    return MCEData(R_mg=R_mg, G_m=G_m, K_nn=K_nn, M_nn=M_nn)


# =============================================================================
# STEP 5: GRID POINT SINGULARITY CHECK (GPSP / AUTOSPC) & SPC ELIMINATION (SCE1)
# =============================================================================

@dataclass
class SCEData:
    autospc_dofs: List[Tuple[int, int, float]]  # (gid, comp, stiffness_ratio)
    s_in_n: List[int]       # Indices within n-set constrained by SPC + AUTOSPC
    f_in_n: List[int]       # Indices within n-set remaining free (f-set)
    f_global: List[int]     # Corresponding g-set indices of f-set
    s_global: List[int]     # Corresponding g-set indices of s-set
    K_ff: Matrix
    M_ff: Matrix
    K_sf: Matrix            # Retained for Step 11 modal SPC force recovery
    M_sf: Matrix            # Retained for Step 11 modal SPC force recovery


def step5_gpsp_and_eliminate_spcs(
    model: NastranModel, uset: USetTable, K_nn: Matrix, M_nn: Matrix
) -> SCEData:
    """
    STEP 5 (GPSP / AUTOSPC & SCE1):
    Detect grid-point stiffness singularities via 3x3 translational/rotational
    diagonal subblock eigendecomposition (GPSP), merge AUTOSPC with user SPCs
    into the s-set, and partition K_nn, M_nn into free-set K_ff, M_ff (SCE1).
    """
    g_to_n = {g_idx: n_idx for n_idx, g_idx in enumerate(uset.n_set)}
    s_global_flags = set(g for g in uset.s_user_set if g in g_to_n)

    # GPSP: Inspect 3x3 translational and rotational diagonal stiffness blocks per grid
    autospc_dofs: List[Tuple[int, int, float]] = []
    for grid in model.grids:
        for block_offset in (0, 3):  # 0 => T1..T3, 3 => R1..R3
            comps = [block_offset + 1, block_offset + 2, block_offset + 3]
            active_pairs = []
            for comp in comps:
                g_idx = uset.dof_index[(grid.gid, comp)]
                if g_idx in g_to_n and g_idx not in s_global_flags:
                    active_pairs.append((comp, g_idx, g_to_n[g_idx]))
            if not active_pairs:
                continue
            n_ids = [p[2] for p in active_pairs]
            k_blk = submatrix(K_nn, n_ids, n_ids)
            eigvals, eigvecs = jacobi_symmetric_eig(k_blk)
            max_eig = max(abs(ev) for ev in eigvals)
            for idx_ev, ev in enumerate(eigvals):
                ratio = 0.0 if max_eig == 0.0 else abs(ev) / max_eig
                if max_eig == 0.0 or ratio < model.epzero:
                    # Identify dominant local component aligned with this singular eigenvector
                    dom = max(range(len(active_pairs)), key=lambda r: abs(eigvecs[r][idx_ev]))
                    comp, g_idx, _ = active_pairs[dom]
                    autospc_dofs.append((grid.gid, comp, ratio))
                    if model.autospc:
                        s_global_flags.add(g_idx)

    s_in_n = [n_idx for n_idx, g_idx in enumerate(uset.n_set) if g_idx in s_global_flags]
    f_in_n = [n_idx for n_idx, g_idx in enumerate(uset.n_set) if g_idx not in s_global_flags]
    s_global = [uset.n_set[i] for i in s_in_n]
    f_global = [uset.n_set[i] for i in f_in_n]

    # SCE1: Partition K_nn and M_nn into free (f) and constrained (s) blocks
    K_ff = submatrix(K_nn, f_in_n, f_in_n)
    M_ff = submatrix(M_nn, f_in_n, f_in_n)
    K_sf = submatrix(K_nn, s_in_n, f_in_n)
    M_sf = submatrix(M_nn, s_in_n, f_in_n)

    return SCEData(
        autospc_dofs=autospc_dofs,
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
    a_in_f: List[int]
    o_in_f: List[int]
    a_global: List[int]
    o_global: List[int]
    G_o: Matrix       # no x na static condensation matrix: u_o = G_o u_a
    K_aa: Matrix
    M_aa: Matrix


def step6_guyan_reduction(
    uset: USetTable, sce: SCEData
) -> SMPData:
    """
    STEP 6 (SMP1, SMP2):
    Condense o-set DOFs into the a-set via Guyan static condensation:
      SMP1: K_oo G_o = -K_oa,  K_aa = K_aa_bar + K_ao G_o
      SMP2: M_aa = M_aa_bar + M_ao G_o + G_o^T M_oa + G_o^T M_oo G_o
    """
    o_flags = set(uset.o_user_set)
    o_in_f = [f_idx for f_idx, g_idx in enumerate(sce.f_global) if g_idx in o_flags]
    a_in_f = [f_idx for f_idx, g_idx in enumerate(sce.f_global) if g_idx not in o_flags]
    a_global = [sce.f_global[i] for i in a_in_f]
    o_global = [sce.f_global[i] for i in o_in_f]

    if not o_in_f:
        return SMPData(
            a_in_f=a_in_f,
            o_in_f=o_in_f,
            a_global=a_global,
            o_global=o_global,
            G_o=zeros(0, len(a_in_f)),
            K_aa=copy_matrix(sce.K_ff),
            M_aa=copy_matrix(sce.M_ff),
        )

    # Partition K_ff and M_ff into (a, o) blocks
    K_aa_bar = submatrix(sce.K_ff, a_in_f, a_in_f)
    K_ao = submatrix(sce.K_ff, a_in_f, o_in_f)
    K_oa = submatrix(sce.K_ff, o_in_f, a_in_f)
    K_oo = submatrix(sce.K_ff, o_in_f, o_in_f)

    M_aa_bar = submatrix(sce.M_ff, a_in_f, a_in_f)
    M_ao = submatrix(sce.M_ff, a_in_f, o_in_f)
    M_oa = submatrix(sce.M_ff, o_in_f, a_in_f)
    M_oo = submatrix(sce.M_ff, o_in_f, o_in_f)

    # SMP1: Factor K_oo = L D L^T and solve K_oo G_o = -K_oa via FBS
    fac_koo = dcmp_bunch_kaufman(K_oo)
    neg_K_oa = [[-val for val in row] for row in K_oa]
    G_o = fbs_bunch_kaufman_mat(fac_koo, neg_K_oa)
    K_aa = symmetrize(mat_add(K_aa_bar, matmul(K_ao, G_o)))

    # SMP2: Consistent Guyan mass condensation
    G_o_t = transpose(G_o)
    M_aa = mat_add(M_aa_bar, matmul(M_ao, G_o))
    M_aa = mat_add(M_aa, matmul(G_o_t, M_oa))
    M_aa = mat_add(M_aa, matmul(G_o_t, matmul(M_oo, G_o)))
    M_aa = symmetrize(M_aa)

    return SMPData(
        a_in_f=a_in_f,
        o_in_f=o_in_f,
        a_global=a_global,
        o_global=o_global,
        G_o=G_o,
        K_aa=K_aa,
        M_aa=M_aa,
    )


# =============================================================================
# STEP 7: RIGID-BODY / SUPPORT PROCESSING (SUPORT)
# (NASTRAN DMAP Modules: RBMG1, RBMG2, RBMG3, RBMG4)
# =============================================================================

@dataclass
class RBMGData:
    active: bool
    r_in_a: List[int]
    l_in_a: List[int]
    DM: Matrix            # nl x nr rigid-body transformation: u_l = D u_r
    MR: Matrix            # nr x nr rigid-body mass matrix
    X_error: Matrix       # nr x nr rigid-body check matrix X = K_rr + K_rl D
    max_epsilon: float    # Rigid-body strain energy check ratio


def step7_rigid_body_support(uset: USetTable, smp: SMPData) -> RBMGData:
    """
    STEP 7 (RBMG1-RBMG4):
    If SUPORT (r-set) is defined, partition a = l U r, solve K_ll D = -K_lr,
    compute rigid-body check X = K_rr + K_rl D (must be ~0 for stress-free
    rigid-body modes), and compute reduced rigid-body mass matrix MR.
    """
    r_flags = set(uset.r_user_set)
    r_in_a = [a_idx for a_idx, g_idx in enumerate(smp.a_global) if g_idx in r_flags]
    l_in_a = [a_idx for a_idx, g_idx in enumerate(smp.a_global) if g_idx not in r_flags]

    if not r_in_a or not l_in_a:
        return RBMGData(active=False, r_in_a=r_in_a, l_in_a=l_in_a, DM=[], MR=[], X_error=[], max_epsilon=0.0)

    # RBMG1: Partition K_aa, M_aa into (l, r)
    K_ll = submatrix(smp.K_aa, l_in_a, l_in_a)
    K_lr = submatrix(smp.K_aa, l_in_a, r_in_a)
    K_rl = submatrix(smp.K_aa, r_in_a, l_in_a)
    K_rr = submatrix(smp.K_aa, r_in_a, r_in_a)

    M_ll = submatrix(smp.M_aa, l_in_a, l_in_a)
    M_lr = submatrix(smp.M_aa, l_in_a, r_in_a)
    M_rl = submatrix(smp.M_aa, r_in_a, l_in_a)
    M_rr = submatrix(smp.M_aa, r_in_a, r_in_a)

    # RBMG2: Factor K_ll = L D L^T
    fac_kll = dcmp_bunch_kaufman(K_ll)

    # RBMG3: Solve K_ll D = -K_lr and evaluate rigid-body check X = K_rr + K_rl D
    neg_K_lr = [[-val for val in row] for row in K_lr]
    DM = fbs_bunch_kaufman_mat(fac_kll, neg_K_lr)
    X_error = symmetrize(mat_add(K_rr, matmul(K_rl, DM)))

    k_scale = max((abs(K_rr[i][i]) for i in range(len(r_in_a))), default=1.0)
    k_scale = max(k_scale, 1.0)
    max_eps = max((abs(X_error[i][j]) for i in range(len(r_in_a)) for j in range(len(r_in_a))), default=0.0) / k_scale

    # RBMG4: Compute rigid-body mass matrix MR
    DM_t = transpose(DM)
    MR = mat_add(M_rr, matmul(M_rl, DM))
    MR = mat_add(MR, matmul(DM_t, M_lr))
    MR = mat_add(MR, matmul(DM_t, matmul(M_ll, DM)))
    MR = symmetrize(MR)

    return RBMGData(
        active=True,
        r_in_a=r_in_a,
        l_in_a=l_in_a,
        DM=DM,
        MR=MR,
        X_error=X_error,
        max_epsilon=max_eps,
    )


# =============================================================================
# STEP 8: REAL EIGENVALUE EXTRACTION — SHIFT-AND-INVERT LANCZOS WITH STURM CHECK
# (NASTRAN DMAP Modules: READ, REIGL, DCMP, FBS)
# =============================================================================

@dataclass
class ReadResult:
    eigenvalues: Vector           # lambda_i = omega_i^2 (sorted ascending)
    phi_a: Matrix                 # na x n_modes raw a-set eigenvectors
    extraction_order: List[int]   # Lanczos extraction order index (1-based)
    shift_used: float             # Shift sigma used in Shift-and-Invert
    sturm_low_count: int          # Number of eigenvalues < sigma_low
    sturm_high_count: int         # Number of eigenvalues < sigma_high
    sturm_high_shift: float       # Upper Sturm verification shift
    residuals: Vector             # Relative eigenpair residuals ||K phi - lam M phi||


def _m_inner(M: Matrix, u: Vector, v: Vector) -> float:
    return dot(u, matvec(M, v))


def _m_reorthogonalize(M: Matrix, Q: List[Vector], r: Vector) -> Vector:
    """Two-pass Modified Gram-Schmidt M-reorthogonalization against Lanczos basis Q."""
    out = r[:]
    for _ in range(2):
        for q in Q:
            h = _m_inner(M, q, out)
            if h != 0.0:
                out = [out[i] - h * q[i] for i in range(len(out))]
    return out


def step8_read_lanczos(K_aa: Matrix, M_aa: Matrix, eigrl: EigrlCard) -> ReadResult:
    """
    STEP 8 (READ / REIGL — Shift-and-Invert Lanczos with DCMP, FBS & Sturm Check):
    Solves (K_aa - lambda M_aa) phi_a = 0:
      1. Choose negative shift sigma < 0 so K_sigma = K_aa - sigma M_aa is nonsingular
         even with rigid-body modes (lambda = 0).
      2. Factor K_sigma = P^T L D L^T P via Bunch-Kaufman (DCMP) & record Sturm count.
      3. Run Shift-and-Invert Lanczos with M-inner product, FBS, two-pass full
         M-reorthogonalization, and invariant-subspace restart (captures all 6
         degenerate rigid-body modes and any repeated elastic frequencies).
      4. Solve tridiagonal T_m S = S Theta via Implicit QL with Wilkinson shifts.
      5. Back-transform lambda_i = sigma + 1 / theta_i, phi_i = Q_m s_i.
      6. Perform Sturm sequence verification at an upper shift sigma_high to
         prove zero modes were missed.
    """
    na = len(K_aa)
    if na == 0:
        return ReadResult([], [], [], 0.0, 0, 0, 0.0, [])

    # Estimate scale for negative shift sigma < 0 (handles rigid-body modes lambda = 0)
    tr_k = sum(abs(K_aa[i][i]) for i in range(na))
    tr_m = sum(abs(M_aa[i][i]) for i in range(na))
    if tr_m <= 1e-30:
        raise ValueError("Mass matrix M_aa has zero trace — no dynamic modes exist.")
    scale_lam = tr_k / tr_m if tr_k > 0.0 else 1.0
    sigma = -max(10.0, 1e-3 * scale_lam)

    # 8.2 DCMP: Factor K_sigma = K_aa - sigma * M_aa via Bunch-Kaufman
    K_sigma = symmetrize(mat_add(K_aa, M_aa, scale_b=-sigma))
    fac_sigma = dcmp_bunch_kaufman(K_sigma)
    sturm_low = fac_sigma.neg_count  # Should be 0 for positive semi-definite K_aa, sigma < 0

    # 8.4 Shift-and-Invert Lanczos recurrence with invariant-subspace restart
    rng = random.Random(103)  # Deterministic seed for reproducibility

    def find_fresh_m_unit_vector(basis: List[Vector]) -> Optional[Vector]:
        # Try random vectors then canonical unit vectors to span any orthogonal complement
        candidates: List[Vector] = [
            [rng.uniform(-1.0, 1.0) for _ in range(na)] for _ in range(6)
        ]
        for idx in range(na):
            e_vec = [0.0] * na
            e_vec[idx] = 1.0
            candidates.append(e_vec)
        for cand in candidates:
            # Project into range of A_sigma = K_sigma^{-1} M_aa to avoid ker(M_aa)
            v = fbs_bunch_kaufman_vec(fac_sigma, matvec(M_aa, cand))
            v = _m_reorthogonalize(M_aa, basis, v)
            mv_norm_sq = _m_inner(M_aa, v, v)
            if mv_norm_sq > 1e-24:
                inv_n = 1.0 / math.sqrt(mv_norm_sq)
                return [c * inv_n for c in v]
        return None

    Q: List[Vector] = []
    alphas: Vector = []
    betas: Vector = []

    q1 = find_fresh_m_unit_vector(Q)
    if q1 is None:
        return ReadResult([], [], [], sigma, sturm_low, 0, sigma, [])
    Q.append(q1)

    beta_prev = 0.0
    for j in range(na):
        qj = Q[j]
        # Operator application via FBS: w = (K_aa - sigma M_aa)^{-1} (M_aa q_j)
        rhs = matvec(M_aa, qj)
        w = fbs_bunch_kaufman_vec(fac_sigma, rhs)
        alpha_j = _m_inner(M_aa, qj, w)
        alphas.append(alpha_j)

        if j == na - 1:
            break

        # Three-term Lanczos recurrence
        if j == 0 or beta_prev == 0.0:
            r = [w[i] - alpha_j * qj[i] for i in range(na)]
        else:
            q_prev = Q[j - 1]
            r = [w[i] - alpha_j * qj[i] - beta_prev * q_prev[i] for i in range(na)]

        # Full two-pass M-reorthogonalization (prevents ghost eigenvalues)
        r = _m_reorthogonalize(M_aa, Q, r)
        r_m_sq = _m_inner(M_aa, r, r)
        beta_j = math.sqrt(max(0.0, r_m_sq))

        if beta_j < 1e-13:
            # Invariant subspace breakdown (e.g., 6-fold degenerate rigid-body modes):
            # Decouple tridiagonal block (beta_j = 0) and restart in M-orthogonal complement
            q_next = find_fresh_m_unit_vector(Q)
            if q_next is None:
                # Entire M-active subspace (rank(M_aa)) has been spanned!
                break
            betas.append(0.0)
            Q.append(q_next)
            beta_prev = 0.0
        else:
            betas.append(beta_j)
            Q.append([c / beta_j for c in r])
            beta_prev = beta_j

    m_dim = len(alphas)

    # 8.5 Solve m_dim x m_dim symmetric tridiagonal eigenproblem via Implicit QL
    thetas, S_mat = tridiag_implicit_ql(alphas, betas)

    # Back-transform Ritz values & Ritz vectors; filter out zero-mass infinite roots (theta ~ 0)
    raw_pairs: List[Tuple[float, int, Vector]] = []
    # Extraction order in shift-and-invert Lanczos follows largest |theta| first
    theta_rank = {
        idx: rank + 1
        for rank, idx in enumerate(sorted(range(m_dim), key=lambda k: abs(thetas[k]), reverse=True))
    }
    for k in range(m_dim):
        th = thetas[k]
        if abs(th) < 1e-14:
            continue  # Infinite eigenvalue corresponding to massless DOF
        # Recover Ritz eigenvector phi_k = Q_m * s_k
        phi_k = [sum(Q[col][row] * S_mat[col][k] for col in range(m_dim)) for row in range(na)]
        # Rayleigh quotient refinement eliminates catastrophic cancellation in (sigma + 1/theta)
        # for rigid-body modes (lambda = 0) and guarantees exact K_hh = Lambda * M_hh consistency
        m_val = _m_inner(M_aa, phi_k, phi_k)
        lam = dot(phi_k, matvec(K_aa, phi_k)) / m_val if m_val > 1e-30 else (sigma + 1.0 / th)
        raw_pairs.append((lam, theta_rank[k], phi_k))

    # Sort ascending by eigenvalue lambda
    raw_pairs.sort(key=lambda item: item[0])

    # Apply EIGRL frequency window [V1, V2] and desired mode count ND
    filtered: List[Tuple[float, int, Vector]] = []
    for lam, ext_ord, phi in raw_pairs:
        freq_hz = math.sqrt(max(0.0, lam)) / (2.0 * math.pi)
        if eigrl.v1 is not None and freq_hz < eigrl.v1 - 1e-9:
            continue
        if eigrl.v2 is not None and freq_hz > eigrl.v2 + 1e-9:
            continue
        filtered.append((lam, ext_ord, phi))
    if eigrl.nd is not None:
        filtered = filtered[: eigrl.nd]

    # 8.3 Upper Sturm Sequence Verification at sigma_high > lambda_max
    if filtered:
        lam_max = max(item[0] for item in filtered)
        sigma_high = max(lam_max * 1.02 + 1.0, 1.0)
    else:
        sigma_high = 1.0
    K_sigma_hi = symmetrize(mat_add(K_aa, M_aa, scale_b=-sigma_high))
    fac_hi = dcmp_bunch_kaufman(K_sigma_hi)
    sturm_high = fac_hi.neg_count

    # Compute explicit backward-error eigenpair residuals ||K phi - lam M phi|| / ((||K||_F + |lam| ||M||_F) ||phi||)
    k_frob = math.sqrt(sum(K_aa[i][j] ** 2 for i in range(na) for j in range(na)))
    m_frob = math.sqrt(sum(M_aa[i][j] ** 2 for i in range(na) for j in range(na)))
    lambdas = [item[0] for item in filtered]
    ext_orders = [item[1] for item in filtered]
    n_modes = len(filtered)
    phi_a = zeros(na, n_modes)
    residuals: Vector = []
    for col, (lam, _, phi) in enumerate(filtered):
        for r in range(na):
            phi_a[r][col] = phi[r]
        kphi = matvec(K_aa, phi)
        mphi = matvec(M_aa, phi)
        res_vec = [kphi[i] - lam * mphi[i] for i in range(na)]
        denom = (k_frob + abs(lam) * m_frob) * norm2(phi)
        residuals.append(norm2(res_vec) / max(denom, 1e-30))

    return ReadResult(
        eigenvalues=lambdas,
        phi_a=phi_a,
        extraction_order=ext_orders,
        shift_used=sigma,
        sturm_low_count=sturm_low,
        sturm_high_count=sturm_high,
        sturm_high_shift=sigma_high,
        residuals=residuals,
    )


# =============================================================================
# STEP 9: EIGENVECTOR NORMALIZATION & GENERALIZED MODAL PROPERTIES
# (NASTRAN DMAP Modules: READ, MODERS)
# =============================================================================

@dataclass
class ModalProperties:
    phi_a_norm: Matrix
    M_hh: Matrix
    K_hh: Matrix
    gen_mass: Vector
    gen_stiff: Vector
    radians: Vector
    cycles_hz: Vector
    max_m_ortho_err: float


def step9_normalize_and_generalized_props(
    K_aa: Matrix, M_aa: Matrix, read_res: ReadResult, norm_method: str = "MASS"
) -> ModalProperties:
    """
    STEP 9 (READ / MODERS):
    Normalize a-set eigenvectors (MASS or MAX), assemble generalized modal mass
    M_hh = Phi_a^T M_aa Phi_a and stiffness K_hh = Phi_a^T K_aa Phi_a, and check
    M-orthogonality across all modes.
    """
    na = len(K_aa)
    n_modes = len(read_res.eigenvalues)
    phi_norm = zeros(na, n_modes)

    for j in range(n_modes):
        vec = [read_res.phi_a[r][j] for r in range(na)]
        # Make largest-magnitude entry positive for deterministic sign convention
        dom_idx = max(range(na), key=lambda r: abs(vec[r]))
        if vec[dom_idx] < 0.0:
            vec = [-c for c in vec]
        if norm_method.upper() == "MASS":
            gm = _m_inner(M_aa, vec, vec)
            scale = 1.0 / math.sqrt(gm) if gm > 0.0 else 1.0
        elif norm_method.upper() == "MAX":
            mx = max(abs(c) for c in vec)
            scale = 1.0 / mx if mx > 0.0 else 1.0
        else:
            raise ValueError(f"Unsupported EIGRL NORM method: {norm_method}")
        for r in range(na):
            phi_norm[r][j] = vec[r] * scale

    phi_t = transpose(phi_norm)
    M_hh = symmetrize(matmul(phi_t, matmul(M_aa, phi_norm)))
    K_hh = symmetrize(matmul(phi_t, matmul(K_aa, phi_norm)))

    gen_mass = [M_hh[i][i] for i in range(n_modes)]
    gen_stiff = [K_hh[i][i] for i in range(n_modes)]
    radians = [math.sqrt(max(0.0, lam)) for lam in read_res.eigenvalues]
    cycles_hz = [w / (2.0 * math.pi) for w in radians]

    max_ortho_err = 0.0
    for i in range(n_modes):
        for j in range(i + 1, n_modes):
            denom = math.sqrt(max(gen_mass[i] * gen_mass[j], 1e-30))
            max_ortho_err = max(max_ortho_err, abs(M_hh[i][j]) / denom)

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
    phi_o: Matrix
    phi_f: Matrix
    phi_n: Matrix
    phi_m: Matrix
    phi_g: Matrix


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
    n_modes = len(modal.gen_mass)

    # 10.1 Guyan back-expansion: a -> f
    nf = len(sce.f_in_n)
    phi_o = matmul(smp.G_o, modal.phi_a_norm) if smp.o_in_f else zeros(0, n_modes)
    phi_f = zeros(nf, n_modes)
    for loc_i, f_idx in enumerate(smp.a_in_f):
        phi_f[f_idx] = modal.phi_a_norm[loc_i][:]
    for loc_i, f_idx in enumerate(smp.o_in_f):
        phi_f[f_idx] = phi_o[loc_i][:]

    # 10.2 SPC re-insertion: f -> n (Phi_s = 0)
    nn = len(uset.n_set)
    phi_n = zeros(nn, n_modes)
    for loc_i, n_idx in enumerate(sce.f_in_n):
        phi_n[n_idx] = phi_f[loc_i][:]

    # 10.3 MPC back-expansion: n -> g
    phi_m = matmul(mce.G_m, phi_n) if uset.m_set else zeros(0, n_modes)
    phi_g = zeros(uset.ng, n_modes)
    for loc_i, g_idx in enumerate(uset.n_set):
        phi_g[g_idx] = phi_n[loc_i][:]
    for loc_i, g_idx in enumerate(uset.m_set):
        phi_g[g_idx] = phi_m[loc_i][:]

    return SDR1Data(phi_o=phi_o, phi_f=phi_f, phi_n=phi_n, phi_m=phi_m, phi_g=phi_g)


# =============================================================================
# STEP 11: SECONDARY DATA RECOVERY — SPC FORCES, ELEMENT FORCES & EFFECTIVE MASS
# (NASTRAN DMAP Modules: SDR2, GPF, MEFFMASS)
# =============================================================================

@dataclass
class SDR2Data:
    Q_g: Matrix                          # ng x n_modes modal SPC reaction forces
    element_forces: Dict[int, Matrix]    # eid -> 12 x n_modes local CBAR forces
    participation: Matrix                # n_modes x 6 modal participation factors
    effective_mass: Matrix               # n_modes x 6 modal effective mass


def step11_sdr2_forces_and_meffmass(
    uset: USetTable,
    elements: List[ElementRecord],
    M_gg: Matrix,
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
    Q_g = zeros(uset.ng, n_modes)
    if sce.s_in_n and n_modes > 0:
        Ksf_Phif = matmul(sce.K_sf, sdr1.phi_f)
        Msf_Phif = matmul(sce.M_sf, sdr1.phi_f)
        for s_loc, g_idx in enumerate(sce.s_global):
            for mode in range(n_modes):
                lam = read_res.eigenvalues[mode]
                Q_g[g_idx][mode] = Ksf_Phif[s_loc][mode] - lam * Msf_Phif[s_loc][mode]

    # 11.2 Element modal forces (OEF1) for CBAR elements
    elem_forces: Dict[int, Matrix] = {}
    for rec in elements:
        if rec.etype != "CBAR":
            continue
        u_g = [[sdr1.phi_g[g_idx][m] for m in range(n_modes)] for g_idx in rec.dof_indices]
        u_loc = matmul(rec.T_e, u_g)
        f_loc = matmul(rec.k_local, u_loc)
        elem_forces[rec.eid] = f_loc

    # 11.3 Modal participation factors & modal effective mass (MEFFMASS)
    # Gamma = M_hh^{-1} Phi_g^T M_gg D_g
    phi_t_M_D = matmul(transpose(sdr1.phi_g), matmul(M_gg, gpwg.D_g))
    participation = zeros(n_modes, 6)
    effective_mass = zeros(n_modes, 6)
    for i in range(n_modes):
        mi = modal.gen_mass[i]
        for d in range(6):
            l_id = phi_t_M_D[i][d]
            participation[i][d] = l_id / mi if mi > 0.0 else 0.0
            effective_mass[i][d] = (l_id * l_id) / mi if mi > 0.0 else 0.0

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
    K_gg: Matrix
    M_gg: Matrix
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
    bar = "=" * 96
    lines.append(bar)
    lines.append(f"  NASTRAN SOL 103 (NORMAL MODES) — {res.model.title}")
    lines.append(bar)

    # Pipeline DOF set summary
    lines.append(
        f"  DOF Set Sizes:  g={res.uset.ng}  ->  (m={len(res.uset.m_set)}) n={len(res.uset.n_set)}"
        f"  ->  (s={len(res.sce.s_in_n)}) f={len(res.sce.f_in_n)}"
        f"  ->  (o={len(res.smp.o_in_f)}) a={len(res.smp.a_in_f)}"
        f"  ->  (r={len(res.rbmg.r_in_a)}) l={len(res.rbmg.l_in_a)}"
    )
    lines.append(
        f"  Lanczos Shift:  sigma = {res.read.shift_used:.4e}   |   "
        f"Sturm Count: nu(sigma)={res.read.sturm_low_count}, "
        f"nu({res.read.sturm_high_shift:.3e})={res.read.sturm_high_count}   |   "
        f"Max M-Ortho Err: {res.modal.max_m_ortho_err:.2e}   |   "
        f"Max Residual: {max(res.read.residuals, default=0.0):.2e}"
    )

    # GPWG Summary
    lines.append("\n                   O U T P U T   F R O M   G R I D   P O I N T   W E I G H T   G E N E R A T O R")
    lines.append(f"  Reference Point (GRDPNT={res.model.grdpnt}): {res.gpwg.ref_point}")
    lines.append(f"  Total Mass: {res.gpwg.total_mass:.6f} kg   |   Center of Gravity (CG): "
                 f"({res.gpwg.cg[0]:.6f}, {res.gpwg.cg[1]:.6f}, {res.gpwg.cg[2]:.6f}) m")
    pi = res.gpwg.principal_inertias
    lines.append(f"  Principal Inertias about CG: ({pi[0]:.6f}, {pi[1]:.6f}, {pi[2]:.6f}) kg*m^2")

    # RBMG Rigid-Body Check (if SUPORT active)
    if res.rbmg.active:
        lines.append(f"\n  [Step 7: RBMG1-RBMG4 SUPORT Check]  max |X| / |K_rr| = {res.rbmg.max_epsilon:.3e}  (PASS: < 1e-10)")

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
        lam_disp = 0.0 if abs(lam) < 1e-10 else lam
        lines.append(
            f"  {i + 1:4d}      {res.read.extraction_order[i]:4d}     "
            f"{lam_disp:16.6E}    {res.modal.radians[i]:16.6E}    {res.modal.cycles_hz[i]:16.6E}    "
            f"{res.modal.gen_mass[i]:16.6E}    {res.modal.gen_stiff[i]:16.6E}"
        )

    # OUGV1 — Real Eigenvectors
    if print_all_modes:
        lines.append("\n                                   R E A L   E I G E N V E C T O R S   (OUGV1)")
        for i in range(len(res.read.eigenvalues)):
            f_hz = res.modal.cycles_hz[i]
            lines.append(f"\n  MODE NO. {i + 1:2d}   (CYCLES = {f_hz:12.6f} Hz,  EIGENVALUE = {res.read.eigenvalues[i]:14.6E})")
            lines.append("    POINT ID.  TYPE          T1            T2            T3            R1            R2            R3")
            for grid in res.model.grids:
                vals = [res.sdr1.phi_g[res.uset.dof_index[(grid.gid, c)]][i] for c in range(1, 7)]
                vals = [0.0 if abs(v) < 1e-12 else v for v in vals]
                lines.append(
                    f"    {grid.gid:8d}    G  "
                    + "".join(f"{v:14.6E}" for v in vals)
                )

    # MEFFMASS Summary (sum of modal effective mass across extracted modes)
    meff_sum = [sum(res.sdr2.effective_mass[i][d] for i in range(len(res.read.eigenvalues))) for d in range(6)]
    lines.append("\n  [Step 11: MEFFMASS Total Captured]  "
                 + "  ".join(f"{DOF_LABELS[d]}={meff_sum[d]:.4f}" for d in range(6)))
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

    # STEP 8: Real Eigenvalue Extraction — Shift-and-Invert Lanczos (READ / REIGL)
    read_res = step8_read_lanczos(smp.K_aa, smp.M_aa, model.eigrl)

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
    Iz = h * (b ** 3) / 12.0   # Bending in xy-plane (stiffer)
    Iy = b * (h ** 3) / 12.0   # Bending in xz-plane (softer)
    J = 0.229 * b * (h ** 3)   # Saint-Venant rectangular torsion constant (b/h = 2)
    pbar = PBar(pid=1, mid=1, A=A, Iz=Iz, Iy=Iy, J=J)
    return L, mat, pbar


def verify_case_1_free_free() -> None:
    """
    CASE 1 (Primary): Free-Free 3D Beam Element (CBAR) with Equal End Masses &
    Rotary Inertia (CONM2 on each end) + SUPORT rigid-body check.
    Verifies all 12 modes (6 rigid-body + 6 elastic) against exact closed-form
    analytical solutions.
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

    # Closed-form analytical natural frequencies (Hz)
    two_pi = 2.0 * math.pi
    analytical = [
        ("Rigid-Body Mode 1", 0.0),
        ("Rigid-Body Mode 2", 0.0),
        ("Rigid-Body Mode 3", 0.0),
        ("Rigid-Body Mode 4", 0.0),
        ("Rigid-Body Mode 5", 0.0),
        ("Rigid-Body Mode 6", 0.0),
        ("Torsion (Rx)", math.sqrt(2.0 * mat.G * pbar.J / (Ixx * L)) / two_pi),
        ("Sym. Bending (xz)", math.sqrt(2.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi),
        ("Antisym. S-Bending (xz)", math.sqrt(24.0 * mat.E * pbar.Iy / (m * L ** 3) + 6.0 * mat.E * pbar.Iy / (Iyy * L)) / two_pi),
        ("Sym. Bending (xy)", math.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi),
        ("Antisym. S-Bending (xy)", math.sqrt(24.0 * mat.E * pbar.Iz / (m * L ** 3) + 6.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi),
        ("Axial Stretch (Tx)", math.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi),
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
        f_num = res.modal.cycles_hz[i]
        err = abs(f_num - f_ana) if f_ana == 0.0 else abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<26s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-9, f"Case 1 Mode {i + 1} ({desc}) error {err} exceeded tolerance!"

    # Verify analytical mode-shape ratios for the elastic modes:
    # Antisymmetric S-bending in xy (Mode 11, index 10): u_y1 = -u_y2, theta_z1 = theta_z2, theta_z1 / u_y1 = (m L) / (2 Izz)
    idx_anti_xy = next(i for i, (d, _) in enumerate(analytical) if "Antisym. S-Bending (xy)" in d)
    uy1 = res.sdr1.phi_g[res.uset.dof_index[(1, 2)]][idx_anti_xy]
    rz1 = res.sdr1.phi_g[res.uset.dof_index[(1, 6)]][idx_anti_xy]
    uy2 = res.sdr1.phi_g[res.uset.dof_index[(2, 2)]][idx_anti_xy]
    rz2 = res.sdr1.phi_g[res.uset.dof_index[(2, 6)]][idx_anti_xy]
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
            Conm2(eid=201, gid=1, m=m),  # Mass at clamped end (appears in GPWG, removed by SCE1)
            Conm2(eid=202, gid=2, m=m),  # Point mass at free tip (zero rotary inertia)
        ],
        spcs=[(1, (1, 2, 3, 4, 5, 6))],        # Exercises Step 5 (SCE1)
        omits=[(2, (4, 5, 6))],                 # Exercises Step 6 (SMP1/SMP2 Guyan reduction!)
        eigrl=EigrlCard(nd=3, norm="MAX"),      # Also exercises NORM=MAX
    )

    res = run_sol103(model)
    print("\n" + step12_format_f06_output(res, print_all_modes=True))

    two_pi = 2.0 * math.pi
    analytical = [
        ("Cantilever Bending (xz)", math.sqrt(3.0 * mat.E * pbar.Iy / (m * L ** 3)) / two_pi),
        ("Cantilever Bending (xy)", math.sqrt(3.0 * mat.E * pbar.Iz / (m * L ** 3)) / two_pi),
        ("Cantilever Axial (x)", math.sqrt(mat.E * pbar.A / (m * L)) / two_pi),
    ]

    print("\n  [ANALYTICAL COMPARISON — CASE 2 (SPC + GUYAN REDUCTION + SDR1/SDR2)]")
    print(f"  {'Mode':<5s} {'Description':<26s} {'SOL 103 (Hz)':>15s} {'Analytical (Hz)':>16s} {'Rel Error':>14s}")
    print("  " + "-" * 80)
    assert len(res.modal.cycles_hz) == 3
    assert res.read.sturm_low_count == 0 and res.read.sturm_high_count == 3

    for i, (desc, f_ana) in enumerate(analytical):
        f_num = res.modal.cycles_hz[i]
        err = abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<26s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-11, f"Case 2 Mode {i + 1} error {err}!"

    # Verify SDR1 Guyan back-expansion recovered exact tip slopes:
    # Mode 1 (xz bending): theta_y2 = -(3 / 2L) * u_z2
    uz2 = res.sdr1.phi_g[res.uset.dof_index[(2, 3)]][0]
    ry2 = res.sdr1.phi_g[res.uset.dof_index[(2, 5)]][0]
    assert abs(ry2 - (-1.5 / L * uz2)) < 1e-12

    # Mode 2 (xy bending): theta_z2 = +(3 / 2L) * u_y2
    uy2 = res.sdr1.phi_g[res.uset.dof_index[(2, 2)]][1]
    rz2 = res.sdr1.phi_g[res.uset.dof_index[(2, 6)]][1]
    assert abs(rz2 - (1.5 / L * uy2)) < 1e-12

    # Verify SDR2 root SPC shear force & bending moment for Mode 2 (uy2 = 1.0):
    # Static-equivalent cantilever tip stiffness k = 3 E Iz / L^3 => R_y1 = -k * u_y2, M_z1 = -k * L * u_y2
    k_tip_xy = 3.0 * mat.E * pbar.Iz / (L ** 3)
    ry_spc = res.sdr2.Q_g[res.uset.dof_index[(1, 2)]][1]
    mz_spc = res.sdr2.Q_g[res.uset.dof_index[(1, 6)]][1]
    assert abs(ry_spc - (-k_tip_xy * uy2)) / k_tip_xy < 1e-12
    assert abs(mz_spc - (-k_tip_xy * L * uy2)) / (k_tip_xy * L) < 1e-12
    print(f"  SDR1 Guyan recovery check: theta_z2/u_y2 = {rz2 / uy2:.6f} (exact {1.5 / L:.6f}) -> EXACT!")
    print(f"  SDR2 Root SPC Force check: R_y1 = {ry_spc:.4f} N, M_z1 = {mz_spc:.4f} N*m (exact {-k_tip_xy:.4f}) -> EXACT!")


def verify_case_3_mpc_planar() -> None:
    """
    CASE 3: Free-Free Planar Beam with Equal End Masses + MPC (u_x2 + u_x1 = 0).
    Exercises Step 4 (MCE1 / MCE2 eliminating axial rigid-body mode via m-set),
    Step 5 (planar SPCs T3, R1, R2), Step 8 (Lanczos), and Step 10 (SDR1 MPC
    recovery Phi_m = G_m Phi_n).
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
        # MPC: 1.0 * u_x2 + 1.0 * u_x1 = 0  =>  u_x2 (m-set) = -u_x1 (eliminates axial rigid-body mode)
        mpcs=[MPCEquation(terms=[(2, 1, 1.0), (1, 1, 1.0)])],
        spcs=[(1, (3, 4, 5)), (2, (3, 4, 5))],  # Planar xy constraint (T3, R1, R2 fixed)
        eigrl=EigrlCard(nd=5, norm="MASS"),
    )

    res = run_sol103(model)
    print("\n" + step12_format_f06_output(res, print_all_modes=False))

    two_pi = 2.0 * math.pi
    analytical = [
        ("Planar Rigid-Body 1 (Ty/Rz)", 0.0),
        ("Planar Rigid-Body 2 (Ty/Rz)", 0.0),
        ("Sym. Bending (xy)", math.sqrt(2.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi),
        ("Antisym. S-Bending (xy)", math.sqrt(24.0 * mat.E * pbar.Iz / (m * L ** 3) + 6.0 * mat.E * pbar.Iz / (Izz * L)) / two_pi),
        ("Axial Stretch (MPC-enforced)", math.sqrt(2.0 * mat.E * pbar.A / (m * L)) / two_pi),
    ]

    print("\n  [ANALYTICAL COMPARISON — CASE 3 (MPC MCE1/MCE2 + SDR1 RECOVERY)]")
    print(f"  {'Mode':<5s} {'Description':<30s} {'SOL 103 (Hz)':>15s} {'Analytical (Hz)':>16s} {'Rel/Abs Err':>14s}")
    print("  " + "-" * 84)
    assert len(res.modal.cycles_hz) == 5
    for i, (desc, f_ana) in enumerate(analytical):
        f_num = res.modal.cycles_hz[i]
        err = abs(f_num - f_ana) if f_ana == 0.0 else abs(f_num - f_ana) / f_ana
        print(f"  {i + 1:<5d} {desc:<30s} {f_num:15.8f} {f_ana:16.8f} {err:14.3e}")
        assert err < 1e-10, f"Case 3 Mode {i + 1} error {err}!"

    # Verify SDR1 MPC back-expansion satisfied u_x2 = -u_x1 on the axial mode (Mode 5)
    ux1 = res.sdr1.phi_g[res.uset.dof_index[(1, 1)]][4]
    ux2 = res.sdr1.phi_g[res.uset.dof_index[(2, 1)]][4]
    assert abs(ux1 + ux2) < 1e-13 and abs(ux1) > 0.1
    print(f"  SDR1 MPC recovery check (Axial mode): u_x1 = {ux1:+.6f}, u_x2 = {ux2:+.6f} (u_x1 + u_x2 = {ux1 + ux2:.2e}) -> EXACT!")


if __name__ == "__main__":
    verify_case_1_free_free()
    verify_case_2_cantilever_guyan()
    verify_case_3_mpc_planar()
    print("\nALL SOL 103 ANALYTICAL VERIFICATION CHECKS PASSED TO MACHINE PRECISION!")
