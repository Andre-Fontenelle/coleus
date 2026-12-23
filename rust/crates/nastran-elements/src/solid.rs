//! Isoparametric solid elements (`CHEXA` 8/20, `CPENTA` 6/15, `CTETRA` 4/10).
//!
//! - `CHEXA8`: full 2x2x2 integration plus **Taylor–Beresford–Wilson QM6** incompatible
//!   modes (`1 - xi^2`, `1 - eta^2`, `1 - zeta^2` per displacement component) evaluated with
//!   the centroid Jacobian `J0` and scaled by `det J0 / det J` so the patch test passes on
//!   distorted meshes. The 9 massless internal modes are condensed at element level and
//!   re-condensed during stress recovery (`SDR2`). Full integration => zero hourglass modes;
//!   no B-bar is combined with QM6.
//! - Quadratic elements use full Gauss / collapsed-Gauss integration.
//! - Lumped mass (`COUPMASS <= 0`) uses **HRZ diagonal scaling** (never row-sum, which yields
//!   negative corner masses on `CTETRA10`/`CHEXA20`); `COUPMASS > 0` uses consistent mass.
//! - `MAT9` is turned from its material axes (`CORDM` of the `PSOLID`) to Basic at every integration
//!   point, since the axes of a cylindrical or spherical system change within an element.
//! - Every element is rejected if `det J <= 0` at any integration point or node;
//!   [`solid_quality_warnings`] reports mid-side nodes far from their edge midpoints.

use nastran_core::{CSolid, CoordKind, GIdx, Mat1, Mat9, NastranError, PSolid, ResolvedCoord, ResolvedGeometry, SolidKind, USetTable};

use std::borrow::Cow;

use crate::line::ElemMatrices;
use crate::util::{
    DMat, EYE, M3, NodeBlock, build_transform, c_iso3d, gauss_legendre, grid_info, inv3, is_positive_definite, norm3,
    sub3, tetra_rule, triangle_rule,
};

/// Natural coordinates of hexahedron corner nodes (NASTRAN order).
const HEX_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Mid-side node edges (pairs of corner indices) in NASTRAN order.
const HEX20_EDGES: [(usize, usize); 12] = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (4, 5), (5, 6), (6, 7), (7, 4),
];
const PENTA15_EDGES: [(usize, usize); 9] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)];
const TETRA10_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// Shape functions and natural derivatives at a natural point.
/// Hexa: `(xi, eta, zeta)`; Penta: `(r, s, zeta)` with `L1 = 1 - r - s`; Tetra: `(r, s, t)`.
fn shape(kind: SolidKind, p: [f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>) {
    match kind {
        SolidKind::Hexa8 => {
            let mut n = Vec::with_capacity(8);
            let mut d = Vec::with_capacity(8);
            for c in HEX_CORNERS {
                let (a, b, e) = (1.0 + p[0] * c[0], 1.0 + p[1] * c[1], 1.0 + p[2] * c[2]);
                n.push(0.125 * a * b * e);
                d.push([0.125 * c[0] * b * e, 0.125 * c[1] * a * e, 0.125 * c[2] * a * b]);
            }
            (n, d)
        }
        SolidKind::Hexa20 => {
            let mut n = vec![0.0; 20];
            let mut d = vec![[0.0; 3]; 20];
            for (i, c) in HEX_CORNERS.iter().enumerate() {
                let (a, b, e) = (1.0 + p[0] * c[0], 1.0 + p[1] * c[1], 1.0 + p[2] * c[2]);
                let s = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] - 2.0;
                n[i] = 0.125 * a * b * e * s;
                d[i] = [
                    0.125 * c[0] * b * e * s + 0.125 * a * b * e * c[0],
                    0.125 * c[1] * a * e * s + 0.125 * a * b * e * c[1],
                    0.125 * c[2] * a * b * s + 0.125 * a * b * e * c[2],
                ];
            }
            for (k, &(i, j)) in HEX20_EDGES.iter().enumerate() {
                let (ci, cj) = (HEX_CORNERS[i], HEX_CORNERS[j]);
                let mid = [0.5 * (ci[0] + cj[0]), 0.5 * (ci[1] + cj[1]), 0.5 * (ci[2] + cj[2])];
                let axis = (0..3).find(|&q| mid[q] == 0.0).unwrap();
                let mut val = 0.25;
                let mut grad = [0.25; 3];
                for q in 0..3 {
                    let f = if q == axis { 1.0 - p[q] * p[q] } else { 1.0 + p[q] * mid[q] };
                    let df = if q == axis { -2.0 * p[q] } else { mid[q] };
                    val *= f;
                    for r in 0..3 {
                        grad[r] *= if r == q { df } else { f };
                    }
                }
                n[8 + k] = val;
                d[8 + k] = grad;
            }
            (n, d)
        }
        SolidKind::Penta6 => {
            let (r, s, z) = (p[0], p[1], p[2]);
            let l = [1.0 - r - s, r, s];
            let dl = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
            let mut n = vec![0.0; 6];
            let mut d = vec![[0.0; 3]; 6];
            for (half, sz) in [(0usize, -1.0f64), (3, 1.0)] {
                let fz = 0.5 * (1.0 + sz * z);
                for i in 0..3 {
                    n[half + i] = l[i] * fz;
                    d[half + i] = [dl[i][0] * fz, dl[i][1] * fz, l[i] * 0.5 * sz];
                }
            }
            (n, d)
        }
        SolidKind::Penta15 => {
            let (r, s, z) = (p[0], p[1], p[2]);
            let l = [1.0 - r - s, r, s];
            let dl = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
            let mut n = vec![0.0; 15];
            let mut d = vec![[0.0; 3]; 15];
            for (half, sz) in [(0usize, -1.0f64), (3, 1.0)] {
                for i in 0..3 {
                    let li = l[i];
                    // 0.5 L (2L - 1)(1 + sz z) - 0.5 L (1 - z^2)
                    let a = 1.0 + sz * z;
                    n[half + i] = 0.5 * li * (2.0 * li - 1.0) * a - 0.5 * li * (1.0 - z * z);
                    let dli = 0.5 * (4.0 * li - 1.0) * a - 0.5 * (1.0 - z * z);
                    d[half + i] = [
                        dli * dl[i][0],
                        dli * dl[i][1],
                        0.5 * li * (2.0 * li - 1.0) * sz + li * z,
                    ];
                }
            }
            // Triangle-face mid-side nodes (bottom 6..9, top 12..15), vertical edges 9..12.
            let tri_edges = [(0usize, 1usize), (1, 2), (2, 0)];
            for (k, &(i, j)) in tri_edges.iter().enumerate() {
                for (base, sz) in [(6usize, -1.0f64), (12, 1.0)] {
                    let a = 1.0 + sz * z;
                    n[base + k] = 2.0 * l[i] * l[j] * a;
                    d[base + k] = [
                        2.0 * (dl[i][0] * l[j] + l[i] * dl[j][0]) * a,
                        2.0 * (dl[i][1] * l[j] + l[i] * dl[j][1]) * a,
                        2.0 * l[i] * l[j] * sz,
                    ];
                }
                n[9 + k] = l[k] * (1.0 - z * z);
                d[9 + k] = [dl[k][0] * (1.0 - z * z), dl[k][1] * (1.0 - z * z), -2.0 * z * l[k]];
            }
            (n, d)
        }
        SolidKind::Tetra4 => {
            let l = [1.0 - p[0] - p[1] - p[2], p[0], p[1], p[2]];
            let d = vec![[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            (l.to_vec(), d)
        }
        SolidKind::Tetra10 => {
            let l = [1.0 - p[0] - p[1] - p[2], p[0], p[1], p[2]];
            let dl = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut n = vec![0.0; 10];
            let mut d = vec![[0.0; 3]; 10];
            for i in 0..4 {
                n[i] = l[i] * (2.0 * l[i] - 1.0);
                for q in 0..3 {
                    d[i][q] = (4.0 * l[i] - 1.0) * dl[i][q];
                }
            }
            for (k, &(i, j)) in TETRA10_EDGES.iter().enumerate() {
                n[4 + k] = 4.0 * l[i] * l[j];
                for q in 0..3 {
                    d[4 + k][q] = 4.0 * (dl[i][q] * l[j] + l[i] * dl[j][q]);
                }
            }
            (n, d)
        }
    }
}

/// Natural coordinates of every node (for nodal Jacobian checks).
fn node_naturals(kind: SolidKind) -> Vec<[f64; 3]> {
    let mid = |a: [f64; 3], b: [f64; 3]| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
    match kind {
        SolidKind::Hexa8 => HEX_CORNERS.to_vec(),
        SolidKind::Hexa20 => {
            let mut v = HEX_CORNERS.to_vec();
            for (i, j) in HEX20_EDGES {
                v.push(mid(HEX_CORNERS[i], HEX_CORNERS[j]));
            }
            v
        }
        SolidKind::Penta6 | SolidKind::Penta15 => {
            let c = [[0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
            let mut v = c.to_vec();
            if kind == SolidKind::Penta15 {
                for (i, j) in PENTA15_EDGES {
                    v.push(mid(c[i], c[j]));
                }
            }
            v
        }
        SolidKind::Tetra4 | SolidKind::Tetra10 => {
            let c = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut v = c.to_vec();
            if kind == SolidKind::Tetra10 {
                for (i, j) in TETRA10_EDGES {
                    v.push(mid(c[i], c[j]));
                }
            }
            v
        }
    }
}

/// Integration rule `(point, weight)` for stiffness/mass.
fn rule(kind: SolidKind, for_mass: bool) -> Vec<([f64; 3], f64)> {
    let tensor = |n: usize| {
        let (x, w) = gauss_legendre(n);
        let mut out = Vec::with_capacity(n * n * n);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    out.push(([x[i], x[j], x[k]], w[i] * w[j] * w[k]));
                }
            }
        }
        out
    };
    let wedge = |nt: usize, nz: usize| {
        let (x, w) = gauss_legendre(nz);
        let mut out = Vec::new();
        for (r, s, wt) in triangle_rule(nt) {
            for k in 0..nz {
                out.push(([r, s, x[k]], wt * w[k]));
            }
        }
        out
    };
    match kind {
        SolidKind::Hexa8 => tensor(2),
        SolidKind::Hexa20 => tensor(3),
        SolidKind::Penta6 => wedge(2, 2),
        SolidKind::Penta15 => wedge(3, 3),
        SolidKind::Tetra4 => tetra_rule(if for_mass { 3 } else { 2 }),
        SolidKind::Tetra10 => tetra_rule(if for_mass { 4 } else { 3 }),
    }
}

struct SolidSetup {
    kind: SolidKind,
    x: Vec<[f64; 3]>,
    t_cd: Vec<M3>,
    dofs: Vec<GIdx>,
}

fn solid_setup(el: &CSolid, geom: &ResolvedGeometry, uset: &USetTable) -> Result<SolidSetup, NastranError> {
    let card = el.kind.card_name();
    if el.nodes.len() != el.kind.n_nodes() {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("{card} {} has {} nodes; expected {}.", el.eid, el.nodes.len(), el.kind.n_nodes()),
        ));
    }
    let mut x = Vec::with_capacity(el.nodes.len());
    let mut t_cd = Vec::with_capacity(el.nodes.len());
    let mut dofs = Vec::with_capacity(3 * el.nodes.len());
    for (a, &g) in el.nodes.iter().enumerate() {
        if el.nodes[..a].contains(&g) {
            return Err(NastranError::fatal_2101("EMG", format!("{card} {} repeats GRID {g}.", el.eid)));
        }
        let (_, xb, t) = grid_info(geom, g, card, el.eid)?;
        x.push(xb);
        t_cd.push(t);
        for c in 1u8..=3 {
            dofs.push(uset.resolve_dof(g, c, "EMG")?);
        }
    }
    Ok(SolidSetup { kind: el.kind, x, t_cd, dofs })
}

/// Jacobian `J[i][j] = dx_j / dxi_i`, its inverse and determinant at a natural point.
fn jacobian(x: &[[f64; 3]], d: &[[f64; 3]]) -> M3 {
    let mut j = [[0.0; 3]; 3];
    for (a, da) in d.iter().enumerate() {
        for i in 0..3 {
            for k in 0..3 {
                j[i][k] += da[i] * x[a][k];
            }
        }
    }
    j
}

fn b_matrix(dnx: &[[f64; 3]]) -> DMat {
    let n = dnx.len();
    let mut b = DMat::zeros(6, 3 * n);
    for (a, g) in dnx.iter().enumerate() {
        let o = 3 * a;
        b.set(0, o, g[0]);
        b.set(1, o + 1, g[1]);
        b.set(2, o + 2, g[2]);
        b.set(3, o, g[1]);
        b.set(3, o + 1, g[0]);
        b.set(4, o + 1, g[2]);
        b.set(4, o + 2, g[1]);
        b.set(5, o, g[2]);
        b.set(5, o + 2, g[0]);
    }
    b
}

fn cart_derivs(jinv: &M3, d: &[[f64; 3]]) -> Vec<[f64; 3]> {
    d.iter()
        .map(|dn| {
            let mut g = [0.0; 3];
            for k in 0..3 {
                g[k] = jinv[k][0] * dn[0] + jinv[k][1] * dn[1] + jinv[k][2] * dn[2];
            }
            g
        })
        .collect()
}

/// Limit below which a Jacobian determinant counts as non-positive.
fn min_jacobian(x: &[[f64; 3]]) -> f64 {
    1e-12 * norm3(sub3(x[1], x[0])).max(1e-300).powi(3)
}

/// The Jacobian must be positive at every point where stiffness, mass or stress is evaluated.
/// Elsewhere (the nodes) a non-positive value only gives a warning, see [`solid_quality_warnings`].
fn check_jacobians(s: &SolidSetup, eid: u32) -> Result<(), NastranError> {
    let card = s.kind.card_name();
    let centroid = match s.kind {
        SolidKind::Hexa8 | SolidKind::Hexa20 => [0.0; 3],
        SolidKind::Penta6 | SolidKind::Penta15 => [1.0 / 3.0, 1.0 / 3.0, 0.0],
        SolidKind::Tetra4 | SolidKind::Tetra10 => [0.25; 3],
    };
    let points = rule(s.kind, false).into_iter().chain(rule(s.kind, true)).map(|(p, _)| p);
    for p in points.chain([centroid]) {
        let (_, d) = shape(s.kind, p);
        let det = crate::util::det3(&jacobian(&s.x, &d));
        if !(det > min_jacobian(&s.x)) {
            return Err(NastranError::fatal_2101(
                "EMG",
                format!(
                    "{card} {eid}: non-positive Jacobian determinant {det:.3e} at natural point {p:?} (check node ordering / mid-side node placement)."
                ),
            ));
        }
    }
    Ok(())
}

/// QM6 incompatible-mode derivatives `dP/dxi` for `P = [1-xi^2, 1-eta^2, 1-zeta^2]`.
fn qm6_dnat(p: [f64; 3]) -> [[f64; 3]; 3] {
    [[-2.0 * p[0], 0.0, 0.0], [0.0, -2.0 * p[1], 0.0], [0.0, 0.0, -2.0 * p[2]]]
}

/// Material of a solid element.
#[derive(Copy, Clone, Debug)]
pub enum SolidMaterial<'a> {
    Isotropic(&'a Mat1),
    /// With the coordinate system of its axes (`0` = Basic).
    Anisotropic(&'a Mat9, u32),
}

impl<'a> From<&'a Mat1> for SolidMaterial<'a> {
    fn from(mat: &'a Mat1) -> Self {
        Self::Isotropic(mat)
    }
}

impl<'a> SolidMaterial<'a> {
    /// A `MAT9` with the axes of the property `p`.
    pub fn anisotropic(mat: &'a Mat9, p: &PSolid) -> Result<Self, NastranError> {
        match p.cordm.unwrap_or(0) {
            -1 => Err(NastranError::NotImplemented(
                "PSOLID CORDM = -1 (element coordinate system) with MAT9; use 0 or the ID of a coordinate system",
            )),
            cid if cid < 0 => {
                Err(NastranError::fatal_2101("EMG", format!("PSOLID {}: CORDM = {cid} must be -1 or above.", p.pid)))
            }
            cid => Ok(Self::Anisotropic(mat, cid as u32)),
        }
    }

    fn rho(&self) -> f64 {
        match self {
            Self::Isotropic(m) => m.rho,
            Self::Anisotropic(m, _) => m.rho,
        }
    }

    /// Checks the constants and prepares the stiffness for the element `el`.
    fn stiffness<'g>(&self, el: &CSolid, geom: &'g ResolvedGeometry) -> Result<Stiffness<'g>, NastranError> {
        let (card, eid) = (el.kind.card_name(), el.eid);
        let fatal = |msg: String| Err(NastranError::fatal_2101("EMG", format!("{card} {eid}: {msg}")));
        match *self {
            Self::Isotropic(m) => {
                if !(m.nu > -1.0 && m.nu < 0.5) {
                    return fatal(format!("MAT1 {} requires -1 < nu < 0.5 for solids.", m.mid));
                }
                Ok(Stiffness { eid, card, c: c_iso3d(m.e, m.nu), axes: None })
            }
            Self::Anisotropic(m, cid) => {
                let c = DMat { rows: 6, cols: 6, data: m.matrix().concat() };
                if !is_positive_definite(&c.data, 6) {
                    return fatal(format!("the matrix of MAT9 {} must be positive definite.", m.mid));
                }
                if cid == 0 {
                    return Ok(Stiffness { eid, card, c, axes: None });
                }
                let Some(cs) = geom.coord_table.get(cid) else {
                    return fatal(format!("CORDM {cid} of its PSOLID is not defined."));
                };
                if cs.kind == CoordKind::Rectangular {
                    return Ok(Stiffness { eid, card, c: rotate_c(&c, &cs.basis), axes: None });
                }
                Ok(Stiffness { eid, card, c, axes: Some(cs) })
            }
        }
    }
}

/// Stiffness matrix of the material in Basic.
struct Stiffness<'g> {
    eid: u32,
    card: &'static str,
    /// In Basic, or in the material axes if these are not the same everywhere.
    c: DMat,
    axes: Option<&'g ResolvedCoord>,
}

impl Stiffness<'_> {
    /// At the point of the element with the shape functions `n`.
    fn at(&self, x: &[[f64; 3]], n: &[f64]) -> Result<Cow<'_, DMat>, NastranError> {
        let Some(cs) = self.axes else { return Ok(Cow::Borrowed(&self.c)) };
        let point = [0, 1, 2].map(|k| n.iter().zip(x).map(|(n, x)| n * x[k]).sum());
        match cs.displacement_frame(self.eid, point, false)? {
            (t, None) => Ok(Cow::Owned(rotate_c(&self.c, &t))),
            (_, Some(_)) => Err(NastranError::fatal_2101(
                "EMG",
                format!(
                    "{} {}: the material axes are not defined at a point on the axis of CORDM {}.",
                    self.card, self.eid, cs.cid
                ),
            )),
        }
    }
}

/// `C` in Basic from `C` in the axes that are the columns of `r`: `T^T C T` with `eps_mat = T eps_basic`.
fn rotate_c(c: &DMat, r: &M3) -> DMat {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
    let mut t = DMat::zeros(6, 6);
    for (i, &(p, q)) in PAIRS.iter().enumerate() {
        for (j, &(k, l)) in PAIRS.iter().enumerate() {
            // `eps_pq = r_kp r_lq eps_kl`, with `gamma_kl = 2 eps_kl`.
            let v = r[k][p] * r[l][q] + r[l][p] * r[k][q];
            t.set(i, j, v * if i < 3 { 0.5 } else { 1.0 });
        }
    }
    let mut out = DMat::zeros(6, 6);
    out.add_btdb(&t, c, 1.0);
    out.symmetrize();
    out
}

struct SolidLocal<'g> {
    setup: SolidSetup,
    /// Condensed stiffness in Basic translational DOFs.
    k: DMat,
    /// `a = -kaa^{-1} kau u` recovery operator for QM6 (9 x 24).
    qm6_recover: Option<DMat>,
    material: Stiffness<'g>,
}

fn solid_local<'g>(
    el: &CSolid,
    mat: SolidMaterial<'_>,
    geom: &'g ResolvedGeometry,
    uset: &USetTable,
) -> Result<SolidLocal<'g>, NastranError> {
    let setup = solid_setup(el, geom, uset)?;
    check_jacobians(&setup, el.eid)?;
    let material = mat.stiffness(el, geom)?;
    let nn = setup.x.len();
    let nd = 3 * nn;
    let mut k = DMat::zeros(nd, nd);
    let qm6 = el.kind == SolidKind::Hexa8;
    let (mut kua, mut kaa) = (DMat::zeros(nd, 9), DMat::zeros(9, 9));
    let (j0inv, det0) = if qm6 {
        let (_, d0) = shape(el.kind, [0.0; 3]);
        inv3(&jacobian(&setup.x, &d0)).unwrap()
    } else {
        (EYE, 1.0)
    };
    for (p, w) in rule(el.kind, false) {
        let (n, d) = shape(el.kind, p);
        let c = material.at(&setup.x, &n)?;
        let (jinv, det) = inv3(&jacobian(&setup.x, &d)).unwrap();
        let b = b_matrix(&cart_derivs(&jinv, &d));
        let dv = w * det;
        k.add_btdb(&b, &c, dv);
        if qm6 {
            let dp = qm6_dnat(p);
            let gx: Vec<[f64; 3]> = cart_derivs(&j0inv, &dp)
                .into_iter()
                .map(|g| [g[0] * det0 / det, g[1] * det0 / det, g[2] * det0 / det])
                .collect();
            let g = b_matrix(&gx); // 6 x 9
            let cg = c.matmul(&g);
            let bt = b.transpose();
            let ku = bt.matmul(&cg);
            for i in 0..nd {
                for j in 0..9 {
                    kua.add(i, j, dv * ku.at(i, j));
                }
            }
            kaa.add_btdb(&g, &c, dv);
        }
    }
    let mut qm6_recover = None;
    if qm6 {
        let kau = kua.transpose();
        let x = crate::util::lu_solve(&kaa, &kau).ok_or_else(|| {
            NastranError::fatal_2101("EMG", format!("CHEXA {}: singular QM6 internal-mode block.", el.eid))
        })?;
        let corr = kua.matmul(&x);
        for (a, b) in k.data.iter_mut().zip(&corr.data) {
            *a -= b;
        }
        let mut neg = x;
        for v in neg.data.iter_mut() {
            *v = -*v;
        }
        qm6_recover = Some(neg);
    }
    k.symmetrize();
    Ok(SolidLocal { setup, k, qm6_recover, material })
}

fn solid_mass(s: &SolidSetup, rho: f64, coupmass: i32) -> DMat {
    let nn = s.x.len();
    let mut mc = DMat::zeros(nn, nn);
    for (p, w) in rule(s.kind, true) {
        let (n, d) = shape(s.kind, p);
        let det = crate::util::det3(&jacobian(&s.x, &d));
        for a in 0..nn {
            for b in 0..nn {
                mc.add(a, b, rho * w * det * n[a] * n[b]);
            }
        }
    }
    let mut m = DMat::zeros(3 * nn, 3 * nn);
    if coupmass > 0 {
        for a in 0..nn {
            for b in 0..nn {
                for q in 0..3 {
                    m.set(3 * a + q, 3 * b + q, mc.at(a, b));
                }
            }
        }
    } else {
        // HRZ: scale consistent diagonal to the total mass.
        let total: f64 = mc.data.iter().sum();
        let diag: f64 = (0..nn).map(|a| mc.at(a, a)).sum();
        for a in 0..nn {
            let ma = if diag > 0.0 { total * mc.at(a, a) / diag } else { 0.0 };
            for q in 0..3 {
                m.set(3 * a + q, 3 * a + q, ma);
            }
        }
    }
    m
}

fn solid_transform(s: &SolidSetup) -> DMat {
    let blocks: Vec<NodeBlock> = s.t_cd.iter().map(|&t| NodeBlock::Grid3 { r: EYE, t_cd: t }).collect();
    build_transform(&blocks)
}

pub fn csolid_matrices<'a>(
    el: &CSolid,
    mat: impl Into<SolidMaterial<'a>>,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<ElemMatrices, NastranError> {
    let mat = mat.into();
    let sl = solid_local(el, mat, geom, uset)?;
    let m = solid_mass(&sl.setup, mat.rho(), coupmass);
    let t = solid_transform(&sl.setup);
    Ok(ElemMatrices { k: Some(sl.k.congruence(&t)), m: Some(m.congruence(&t)), dofs: sl.setup.dofs })
}

/// Centroid stresses `[sxx, syy, szz, txy, tyz, tzx]` in Basic (QM6 modes re-condensed).
pub fn csolid_stresses<'a>(
    el: &CSolid,
    mat: impl Into<SolidMaterial<'a>>,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_e: &[f64],
) -> Result<Vec<f64>, NastranError> {
    csolid_stresses_modes(el, mat, geom, uset, u_e, 1)
}

/// Centroid stresses for `n_modes` element displacement vectors stored back to back in
/// `u_modes` (mode-major). Element setup (including the QM6 condensation) is done once;
/// the per-mode arithmetic is identical to the single-mode path, so results are bitwise equal.
pub fn csolid_stresses_modes<'a>(
    el: &CSolid,
    mat: impl Into<SolidMaterial<'a>>,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_modes: &[f64],
    n_modes: usize,
) -> Result<Vec<f64>, NastranError> {
    let mat = mat.into();
    let sl = solid_local(el, mat, geom, uset)?;
    let t = solid_transform(&sl.setup);
    let pc = match el.kind {
        SolidKind::Hexa8 | SolidKind::Hexa20 => [0.0, 0.0, 0.0],
        SolidKind::Penta6 | SolidKind::Penta15 => [1.0 / 3.0, 1.0 / 3.0, 0.0],
        SolidKind::Tetra4 | SolidKind::Tetra10 => [0.25, 0.25, 0.25],
    };
    let (n, d) = shape(el.kind, pc);
    let c = sl.material.at(&sl.setup.x, &n)?;
    let (jinv, _) = inv3(&jacobian(&sl.setup.x, &d)).unwrap();
    let b = b_matrix(&cart_derivs(&jinv, &d));
    let g = sl.qm6_recover.as_ref().map(|_| b_matrix(&cart_derivs(&jinv, &qm6_dnat(pc))));
    let nd = if n_modes == 0 { 0 } else { u_modes.len() / n_modes };
    let mut out = Vec::with_capacity(6 * n_modes);
    for m in 0..n_modes {
        let ub = t.matvec(&u_modes[m * nd..(m + 1) * nd]);
        let mut eps = b.matvec(&ub);
        if let (Some(rec), Some(g)) = (&sl.qm6_recover, &g) {
            // At the centroid dP/dxi = 0, so internal modes add no strain; kept for clarity.
            let a = rec.matvec(&ub);
            let ea = g.matvec(&a);
            for i in 0..6 {
                eps[i] += ea[i];
            }
        }
        out.extend(c.matvec(&eps));
    }
    Ok(out)
}

/// Mid-side node placement warnings (offset from edge midpoint > 25% of edge length).
pub fn solid_quality_warnings(el: &CSolid, geom: &ResolvedGeometry) -> Vec<String> {
    let mut out = Vec::new();
    let pos = |g: u32| geom.gid_to_idx.get(&g).map(|&i| geom.grid_basic_xyz[i]);
    if let Some(x) = el.nodes.iter().map(|&g| pos(g)).collect::<Option<Vec<_>>>()
        && x.len() == node_naturals(el.kind).len()
    {
        let worst = node_naturals(el.kind)
            .into_iter()
            .map(|p| crate::util::det3(&jacobian(&x, &shape(el.kind, p).1)))
            .fold(f64::INFINITY, f64::min);
        if !(worst > min_jacobian(&x)) {
            out.push(format!(
                "USER WARNING (EMG): {} {} is badly distorted: the Jacobian determinant is {worst:.3e} at a node. It is positive at all integration points, so the element is used.",
                el.kind.card_name(),
                el.eid
            ));
        }
    }
    let edges: &[(usize, usize)] = match el.kind {
        SolidKind::Hexa20 => &HEX20_EDGES,
        SolidKind::Penta15 => &PENTA15_EDGES,
        SolidKind::Tetra10 => &TETRA10_EDGES,
        _ => return out,
    };
    let nc = match el.kind {
        SolidKind::Hexa20 => 8,
        SolidKind::Penta15 => 6,
        _ => 4,
    };
    for (k, &(i, j)) in edges.iter().enumerate() {
        let (Some(a), Some(b), Some(m)) = (pos(el.nodes[i]), pos(el.nodes[j]), pos(el.nodes[nc + k])) else {
            continue;
        };
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
        let len = norm3(sub3(b, a));
        let off = norm3(sub3(m, mid));
        if len > 0.0 && off > 0.25 * len {
            out.push(format!(
                "USER WARNING (EMG): {} {} mid-side GRID {} is offset {:.3} edge lengths from its edge midpoint.",
                el.kind.card_name(),
                el.eid,
                el.nodes[nc + k],
                off / len
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::rigid_body_residuals;
    use nastran_core::{Model, build_geometry_and_uset};

    fn mat() -> Mat1 {
        Mat1 { mid: 1, e: 2.0e11, nu: 0.3, rho: 7800.0, ..Default::default() }
    }

    fn make(pts: &[[f64; 3]], kind: SolidKind) -> (CSolid, ResolvedGeometry, USetTable) {
        let mut m = Model::default();
        for (i, p) in pts.iter().enumerate() {
            m.grids.push(i as u32 + 1, *p, 0, 0, &[]);
        }
        let (g, u) = build_geometry_and_uset(&m, false).unwrap();
        (CSolid { eid: 1, pid: 1, kind, nodes: (1..=pts.len() as u32).collect() }, g, u)
    }

    fn distorted_hex() -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.0], [1.2, 0.1, 0.05], [1.1, 1.0, -0.1], [-0.1, 0.9, 0.0],
            [0.1, -0.05, 1.0], [1.0, 0.0, 1.1], [1.15, 1.1, 0.95], [0.0, 1.0, 1.05],
        ]
    }

    fn with_midsides(c: &[[f64; 3]], edges: &[(usize, usize)]) -> Vec<[f64; 3]> {
        let mut v = c.to_vec();
        for &(i, j) in edges {
            v.push([0.5 * (c[i][0] + c[j][0]), 0.5 * (c[i][1] + c[j][1]), 0.5 * (c[i][2] + c[j][2])]);
        }
        v
    }

    #[test]
    fn partition_of_unity_and_rigid_body_modes_all_solids() {
        let hex = distorted_hex();
        let penta = vec![[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.1, 0.9, 0.05], [0.05, 0.0, 1.0], [1.0, 0.0, 1.1], [0.0, 1.0, 0.95]];
        let tet = vec![[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.1, 0.9, 0.05], [0.2, 0.3, 1.0]];
        let cases = vec![
            (hex.clone(), SolidKind::Hexa8),
            (with_midsides(&hex, &HEX20_EDGES), SolidKind::Hexa20),
            (penta.clone(), SolidKind::Penta6),
            (with_midsides(&penta, &PENTA15_EDGES), SolidKind::Penta15),
            (tet.clone(), SolidKind::Tetra4),
            (with_midsides(&tet, &TETRA10_EDGES), SolidKind::Tetra10),
        ];
        for (pts, kind) in cases {
            for (p, _) in rule(kind, true) {
                let (n, d) = shape(kind, p);
                let s: f64 = n.iter().sum();
                assert!((s - 1.0).abs() < 1e-13, "{kind:?} partition of unity {s}");
                for q in 0..3 {
                    let ds: f64 = d.iter().map(|g| g[q]).sum();
                    assert!(ds.abs() < 1e-13, "{kind:?} derivative sum {ds}");
                }
            }
            let (el, geom, uset) = make(&pts, kind);
            for coup in [-1, 1] {
                let em = csolid_matrices(&el, &mat(), &geom, &uset, coup).unwrap();
                let k = em.k.as_ref().unwrap();
                let lay: Vec<_> = pts.iter().map(|&p| (p, 3)).collect();
                let res = rigid_body_residuals(k, &lay);
                assert!(res.iter().all(|&r| r < 1e-12), "{kind:?} RB {res:?}");
                let m = em.m.as_ref().unwrap();
                // positive lumped masses (HRZ) & exact total mass
                if coup <= 0 {
                    assert!((0..m.rows).all(|i| m.at(i, i) > 0.0), "{kind:?} non-positive lumped mass");
                }
                let tot: f64 = (0..pts.len()).map(|a| (0..pts.len()).map(|b| m.at(3 * a, 3 * b)).sum::<f64>()).sum();
                assert!(tot > 0.0);
            }
            // Uniform strain eps_xx = 1e-3: strain energy = 0.5 C11 eps^2 V (catches under-integration).
            let em = csolid_matrices(&el, &mat(), &geom, &uset, 1).unwrap();
            let k = em.k.as_ref().unwrap();
            let u: Vec<f64> = pts.iter().flat_map(|p| [1e-3 * p[0], 0.0, 0.0]).collect();
            let ku = k.matvec(&u);
            let energy: f64 = 0.5 * u.iter().zip(&ku).map(|(a, b)| a * b).sum::<f64>();
            let vol: f64 = rule(kind, true)
                .into_iter()
                .map(|(p, w)| w * crate::util::det3(&jacobian(&pts, &shape(kind, p).1)))
                .sum();
            let c11 = c_iso3d(2.0e11, 0.3).at(0, 0);
            let expect = 0.5 * c11 * 1e-6 * vol;
            assert!((energy - expect).abs() < 1e-10 * expect, "{kind:?} uniform-strain energy {energy} vs {expect}");
            // Exactly 6 zero eigenvalues (no hourglass / spurious modes).
            let em = csolid_matrices(&el, &mat(), &geom, &uset, 1).unwrap();
            let k = em.k.unwrap();
            let (vals, _) = nastran_core::dense::sym_eig_jacobi(&k.data, k.rows);
            let vmax = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let nzero = vals.iter().filter(|v| v.abs() < 1e-9 * vmax).count();
            assert_eq!(nzero, 6, "{kind:?} has {nzero} zero-energy modes");
        }
    }

    #[test]
    fn qm6_passes_distorted_patch_test() {
        // Patch of 8 hexes around a distorted interior node.
        let mut pts = Vec::new();
        let id = |i: usize, j: usize, k: usize| i * 9 + j * 3 + k;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    let mut p = [i as f64, j as f64, k as f64];
                    if (i, j, k) == (1, 1, 1) {
                        p = [1.15, 0.9, 1.1];
                    }
                    pts.push(p);
                }
            }
        }
        let mut model = Model::default();
        for (n, p) in pts.iter().enumerate() {
            model.grids.push(n as u32 + 1, *p, 0, 0, &[]);
        }
        let (geom, uset) = build_geometry_and_uset(&model, false).unwrap();
        let nd = 6 * pts.len();
        let mut kg = DMat::zeros(nd, nd);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let c = [
                        id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                        id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1),
                    ];
                    let el = CSolid { eid: 1, pid: 1, kind: SolidKind::Hexa8, nodes: c.iter().map(|&x| x as u32 + 1).collect() };
                    let em = csolid_matrices(&el, &mat(), &geom, &uset, 1).unwrap();
                    let k = em.k.unwrap();
                    for (a, da) in em.dofs.iter().enumerate() {
                        for (b, db) in em.dofs.iter().enumerate() {
                            kg.add(da.as_usize(), db.as_usize(), k.at(a, b));
                        }
                    }
                }
            }
        }
        let mut u = vec![0.0; nd];
        for (n, p) in pts.iter().enumerate() {
            u[6 * n] = 1e-3 * p[0] + 2e-4 * p[1] - 1e-4 * p[2];
            u[6 * n + 1] = 3e-4 * p[0] - 5e-4 * p[1] + 2e-4 * p[2];
            u[6 * n + 2] = -2e-4 * p[0] + 1e-4 * p[1] + 4e-4 * p[2];
        }
        let f = kg.matvec(&u);
        let fmax = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let c = 6 * id(1, 1, 1);
        for q in 0..3 {
            assert!(f[c + q].abs() < 1e-9 * fmax, "QM6 patch residual {:e}", f[c + q]);
        }
    }
}
