//! Shared element-level helpers: small dense matrices, Gauss rules, frame transforms,
//! rigid-link offsets, static condensation and rigid-body energy checks.

use std::sync::OnceLock;

use nastran_core::{NastranError, ResolvedGeometry};

pub type M3 = [[f64; 3]; 3];

/// Small row-major dense matrix used for element-level algebra (n <= ~70).
#[derive(Clone, Debug, PartialEq)]
pub struct DMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl DMat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] = v;
    }

    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] += v;
    }

    pub fn transpose(&self) -> Self {
        let mut t = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        t
    }

    pub fn matmul(&self, b: &DMat) -> DMat {
        assert_eq!(self.cols, b.rows);
        let mut c = DMat::zeros(self.rows, b.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == 0.0 {
                    continue;
                }
                let brow = &b.data[k * b.cols..(k + 1) * b.cols];
                let crow = &mut c.data[i * b.cols..(i + 1) * b.cols];
                for j in 0..b.cols {
                    crow[j] += a * brow[j];
                }
            }
        }
        c
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len());
        (0..self.rows)
            .map(|i| {
                let row = &self.data[i * self.cols..(i + 1) * self.cols];
                row.iter().zip(x).map(|(a, b)| a * b).sum()
            })
            .collect()
    }

    /// `T^T * self * T` (congruence), symmetrized.
    pub fn congruence(&self, t: &DMat) -> DMat {
        let at = self.matmul(t);
        let mut out = t.transpose().matmul(&at);
        out.symmetrize();
        out
    }

    pub fn symmetrize(&mut self) {
        assert_eq!(self.rows, self.cols);
        let n = self.rows;
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                self.data[i * n + j] = avg;
                self.data[j * n + i] = avg;
            }
        }
    }

    /// `self += s * B^T D B` with `B` (`r x n`) and `D` (`r x r`).
    pub fn add_btdb(&mut self, b: &DMat, d: &DMat, s: f64) {
        let db = d.matmul(b);
        let n = b.cols;
        for i in 0..n {
            for j in 0..n {
                let mut v = 0.0;
                for k in 0..b.rows {
                    v += b.data[k * n + i] * db.data[k * n + j];
                }
                self.data[i * n + j] += s * v;
            }
        }
    }

    pub fn frobenius(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    pub fn submatrix(&self, rows: &[usize], cols: &[usize]) -> DMat {
        let mut out = DMat::zeros(rows.len(), cols.len());
        for (a, &i) in rows.iter().enumerate() {
            for (b, &j) in cols.iter().enumerate() {
                out.data[a * cols.len() + b] = self.at(i, j);
            }
        }
        out
    }
}

/// Solve `A X = B` by Gaussian elimination with partial pivoting (`A` square).
/// Returns `None` if `A` is numerically singular relative to its scale.
pub fn lu_solve(a: &DMat, b: &DMat) -> Option<DMat> {
    let n = a.rows;
    assert_eq!(a.cols, n);
    assert_eq!(b.rows, n);
    let m = b.cols;
    let mut aa = a.data.clone();
    let mut bb = b.data.clone();
    let scale = aa.iter().fold(0.0f64, |s, x| s.max(x.abs()));
    if scale == 0.0 {
        return if n == 0 { Some(DMat::zeros(0, m)) } else { None };
    }
    for k in 0..n {
        let mut p = k;
        let mut pv = aa[k * n + k].abs();
        for i in (k + 1)..n {
            let v = aa[i * n + k].abs();
            if v > pv {
                pv = v;
                p = i;
            }
        }
        if pv <= 1e-13 * scale {
            return None;
        }
        if p != k {
            for j in 0..n {
                aa.swap(k * n + j, p * n + j);
            }
            for j in 0..m {
                bb.swap(k * m + j, p * m + j);
            }
        }
        let piv = aa[k * n + k];
        for i in (k + 1)..n {
            let f = aa[i * n + k] / piv;
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                aa[i * n + j] -= f * aa[k * n + j];
            }
            for j in 0..m {
                bb[i * m + j] -= f * bb[k * m + j];
            }
        }
    }
    for k in (0..n).rev() {
        let piv = aa[k * n + k];
        for j in 0..m {
            let mut s = bb[k * m + j];
            for i in (k + 1)..n {
                s -= aa[k * n + i] * bb[i * m + j];
            }
            bb[k * m + j] = s / piv;
        }
    }
    Some(DMat { rows: n, cols: m, data: bb })
}

/// Static condensation of DOFs `drop` from symmetric `k`.
/// Returns `T` (`n x n_keep`) such that `u = T u_keep` (`u_drop = -K_dd^{-1} K_dk u_keep`).
pub fn condensation_transform(k: &DMat, keep: &[usize], drop: &[usize]) -> Option<DMat> {
    let n = k.rows;
    let k_dd = k.submatrix(drop, drop);
    let k_dk = k.submatrix(drop, keep);
    let x = lu_solve(&k_dd, &k_dk)?; // n_drop x n_keep
    let mut t = DMat::zeros(n, keep.len());
    for (b, &i) in keep.iter().enumerate() {
        t.set(i, b, 1.0);
    }
    for (a, &i) in drop.iter().enumerate() {
        for b in 0..keep.len() {
            t.set(i, b, -x.at(a, b));
        }
    }
    Some(t)
}

// ---------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn mat3_vec(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn det3(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub fn inv3(m: &M3) -> Option<(M3, f64)> {
    let d = det3(m);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let inv = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d,
        ],
    ];
    Some((inv, d))
}

// ---------------------------------------------------------------------------
// Quadrature
// ---------------------------------------------------------------------------

fn compute_gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let mut p0 = 1.0;
            let mut p1 = 0.0;
            for j in 0..n {
                let p2 = p1;
                p1 = p0;
                p0 = ((2 * j + 1) as f64 * z * p1 - j as f64 * p2) / (j + 1) as f64;
            }
            let dp = n as f64 * (z * p0 - p1) / (z * z - 1.0);
            let dz = p0 / dp;
            z -= dz;
            if dz.abs() < 1e-16 {
                // final derivative for weight
                let mut q0 = 1.0;
                let mut q1 = 0.0;
                for j in 0..n {
                    let q2 = q1;
                    q1 = q0;
                    q0 = ((2 * j + 1) as f64 * z * q1 - j as f64 * q2) / (j + 1) as f64;
                }
                let dq = n as f64 * (z * q0 - q1) / (z * z - 1.0);
                x[i] = z;
                w[i] = 2.0 / ((1.0 - z * z) * dq * dq);
                break;
            }
        }
        if w[i] == 0.0 {
            let mut q0 = 1.0;
            let mut q1 = 0.0;
            for j in 0..n {
                let q2 = q1;
                q1 = q0;
                q0 = ((2 * j + 1) as f64 * z * q1 - j as f64 * q2) / (j + 1) as f64;
            }
            let dq = n as f64 * (z * q0 - q1) / (z * z - 1.0);
            x[i] = z;
            w[i] = 2.0 / ((1.0 - z * z) * dq * dq);
        }
    }
    // ascending order
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap());
    (idx.iter().map(|&i| x[i]).collect(), idx.iter().map(|&i| w[i]).collect())
}

/// Gauss–Legendre points & weights on `[-1, 1]` for `n = 1..=8` (cached).
pub fn gauss_legendre(n: usize) -> &'static (Vec<f64>, Vec<f64>) {
    static TABLE: OnceLock<Vec<(Vec<f64>, Vec<f64>)>> = OnceLock::new();
    let t = TABLE.get_or_init(|| (0..=8).map(|k| if k == 0 { (vec![], vec![]) } else { compute_gauss_legendre(k) }).collect());
    assert!((1..=8).contains(&n), "gauss_legendre: n={n} unsupported");
    &t[n]
}

/// Collapsed (Duffy) Gauss rule on the unit triangle `{r, s >= 0, r + s <= 1}`:
/// returns `(r, s, w)` with `sum w = 1/2`. Exact for degree `<= 2n - 2`.
pub fn triangle_rule(n: usize) -> Vec<(f64, f64, f64)> {
    let (x, w) = gauss_legendre(n);
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        let u = 0.5 * (x[i] + 1.0);
        let wu = 0.5 * w[i];
        for j in 0..n {
            let v = 0.5 * (x[j] + 1.0);
            let wv = 0.5 * w[j];
            out.push((u, v * (1.0 - u), wu * wv * (1.0 - u)));
        }
    }
    out
}

/// Collapsed Gauss rule on the unit tetrahedron (`sum w = 1/6` for `n >= 2`). Exact for
/// degree `<= 2n - 3` (so `n = 1` does **not** integrate constants exactly).
pub fn tetra_rule(n: usize) -> Vec<([f64; 3], f64)> {
    let (x, w) = gauss_legendre(n);
    let mut out = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let u = 0.5 * (x[i] + 1.0);
        for j in 0..n {
            let v = 0.5 * (x[j] + 1.0);
            for k in 0..n {
                let t = 0.5 * (x[k] + 1.0);
                let wt = 0.125 * w[i] * w[j] * w[k] * (1.0 - u) * (1.0 - u) * (1.0 - v);
                let r = u;
                let s = v * (1.0 - u);
                let q = t * (1.0 - u) * (1.0 - v);
                out.push(([r, s, q], wt));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Frames, rigid links and displacement-frame assembly
// ---------------------------------------------------------------------------

/// Orthonormal element frame from an axis `ex` and an orientation vector `v`
/// (`ez = ex x v`, `ey = ez x ex`). Rows of the returned matrix are `[ex, ey, ez]`.
pub fn frame_from_axis_and_vector(
    card: &str,
    eid: u32,
    ex_raw: [f64; 3],
    v: [f64; 3],
) -> Result<(f64, M3), NastranError> {
    let l = norm3(ex_raw);
    if !l.is_finite() || l <= 0.0 {
        return Err(NastranError::fatal_2101("EMG", format!("Zero-length {card} element {eid}.")));
    }
    let ex = scale3(ex_raw, 1.0 / l);
    let vn = norm3(v);
    if !vn.is_finite() || vn <= 0.0 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("{card} {eid} orientation vector v must be non-zero."),
        ));
    }
    let ez_raw = cross3(ex, v);
    let ezn = norm3(ez_raw);
    if ezn <= 1e-6 * vn {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("{card} {eid} orientation vector v is collinear with the element axis."),
        ));
    }
    let ez = scale3(ez_raw, 1.0 / ezn);
    let ey = cross3(ez, ex);
    Ok((l, [ex, ey, ez]))
}

/// 6x6 rigid link: motion of a point at offset `w` (Basic) from a grid,
/// `u_p = u_g - [w]x theta_g`, `theta_p = theta_g`.
pub fn rigid_link6(w: [f64; 3]) -> [[f64; 6]; 6] {
    let mut s = [[0.0f64; 6]; 6];
    for i in 0..6 {
        s[i][i] = 1.0;
    }
    // -[w]x
    s[0][4] = w[2];
    s[0][5] = -w[1];
    s[1][3] = -w[2];
    s[1][5] = w[0];
    s[2][3] = w[1];
    s[2][4] = -w[0];
    s
}

/// One node block of an element's global transformation.
#[derive(Copy, Clone, Debug)]
pub enum NodeBlock {
    /// 6-DOF grid with element-local rotation `r` (rows = local axes in Basic),
    /// rigid offset `w` (Basic, grid -> element node) and grid `CD` transform `t_cd`.
    Grid6 { r: M3, w: [f64; 3], t_cd: M3 },
    /// 3-DOF translational grid (solids): `u_loc = r * t_cd * u_cd`.
    Grid3 { r: M3, t_cd: M3 },
    /// Scalar DOF (SPOINT, warping) passed through unchanged.
    Scalar,
}

impl NodeBlock {
    pub const fn n(&self) -> usize {
        match self {
            Self::Grid6 { .. } => 6,
            Self::Grid3 { .. } => 3,
            Self::Scalar => 1,
        }
    }
}

/// Build the block-diagonal transformation `T` with `u_local = T u_cd`.
pub fn build_transform(blocks: &[NodeBlock]) -> DMat {
    let n: usize = blocks.iter().map(|b| b.n()).sum();
    let mut t = DMat::zeros(n, n);
    let mut o = 0usize;
    for b in blocks {
        match *b {
            NodeBlock::Grid6 { r, w, t_cd } => {
                // u_loc_pt = blkdiag(R,R) * L(w) * blkdiag(Tcd,Tcd) * u_cd
                let l = rigid_link6(w);
                let mut lt = [[0.0f64; 6]; 6];
                for i in 0..6 {
                    for j in 0..6 {
                        let (bj, jj) = (j / 3, j % 3);
                        let mut v = 0.0;
                        for k in 0..3 {
                            v += l[i][bj * 3 + k] * t_cd[k][jj];
                        }
                        lt[i][j] = v;
                    }
                }
                for i in 0..6 {
                    let (bi, ii) = (i / 3, i % 3);
                    for j in 0..6 {
                        let mut v = 0.0;
                        for k in 0..3 {
                            v += r[ii][k] * lt[bi * 3 + k][j];
                        }
                        t.set(o + i, o + j, v);
                    }
                }
            }
            NodeBlock::Grid3 { r, t_cd } => {
                for i in 0..3 {
                    for j in 0..3 {
                        let mut v = 0.0;
                        for k in 0..3 {
                            v += r[i][k] * t_cd[k][j];
                        }
                        t.set(o + i, o + j, v);
                    }
                }
            }
            NodeBlock::Scalar => t.set(o, o, 1.0),
        }
        o += b.n();
    }
    t
}

/// Look up a grid's internal index, Basic position and displacement transform.
pub fn grid_info(
    geom: &ResolvedGeometry,
    gid: u32,
    card: &str,
    eid: u32,
) -> Result<(usize, [f64; 3], M3), NastranError> {
    let i = *geom.gid_to_idx.get(&gid).ok_or_else(|| {
        NastranError::fatal_2101("EMG", format!("{card} {eid} references undefined GRID {gid}."))
    })?;
    Ok((i, geom.grid_basic_xyz[i], geom.grid_t_cd[i]))
}

pub const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Plane-stress isotropic constitutive matrix `Q` (3x3).
pub fn q_iso(e: f64, nu: f64) -> [[f64; 3]; 3] {
    let c = e / (1.0 - nu * nu);
    [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, 0.5 * c * (1.0 - nu)]]
}

/// Whether the symmetric `n x n` matrix `a` is positive definite, by Cholesky factorization. Pivots lost to
/// round-off count as zero.
pub fn is_positive_definite(a: &[f64], n: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            let v = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i > j {
                l[i * n + j] = v / l[j * n + j];
            } else if v > 1e-12 * a[j * n + j] && v.is_finite() {
                l[j * n + j] = v.sqrt();
            } else {
                return false;
            }
        }
    }
    true
}

/// 3D isotropic constitutive matrix (Voigt `[xx, yy, zz, xy, yz, zx]`, engineering shear).
pub fn c_iso3d(e: f64, nu: f64) -> DMat {
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let mut c = DMat::zeros(6, 6);
    for i in 0..3 {
        for j in 0..3 {
            c.set(i, j, lam);
        }
        c.add(i, i, 2.0 * mu);
        c.set(3 + i, 3 + i, mu);
    }
    c
}

/// Relative strain-energy residuals `||K phi|| / (||K||_F ||phi||)` for the six Basic
/// rigid-body modes of an element whose DOFs are laid out per `layout` (per node:
/// `(position, n_dof)` with `n_dof` 6 = grid, 3 = translational grid, 1 = scalar).
pub fn rigid_body_residuals(k: &DMat, layout: &[([f64; 3], usize)]) -> [f64; 6] {
    let n = k.rows;
    let kf = k.frobenius().max(1e-300);
    let mut out = [0.0f64; 6];
    for mode in 0..6 {
        let mut phi = vec![0.0f64; n];
        let mut o = 0usize;
        for &(x, nd) in layout {
            let (u, th) = if mode < 3 {
                let mut u = [0.0; 3];
                u[mode] = 1.0;
                (u, [0.0; 3])
            } else {
                let mut w = [0.0; 3];
                w[mode - 3] = 1.0;
                (cross3(w, x), w)
            };
            match nd {
                6 => {
                    phi[o..o + 3].copy_from_slice(&u);
                    phi[o + 3..o + 6].copy_from_slice(&th);
                }
                3 => phi[o..o + 3].copy_from_slice(&u),
                _ => {}
            }
            o += nd;
        }
        let kp = k.matvec(&phi);
        let num = kp.iter().map(|x| x * x).sum::<f64>().sqrt();
        let den = phi.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        out[mode] = num / (kf * den);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_and_collapsed_rules_integrate_polynomials_exactly() {
        let (x, w) = gauss_legendre(3);
        let s: f64 = x.iter().zip(w).map(|(x, w)| w * x.powi(4)).sum();
        assert!((s - 0.4).abs() < 1e-14);
        // int_tri r^2 s dA = 2!1!/(5!) = 1/60
        let tri: f64 = triangle_rule(3).iter().map(|&(r, s, w)| w * r * r * s).sum();
        assert!((tri - 1.0 / 60.0).abs() < 1e-14);
        // int_tet r s t dV = 1/720
        let tet: f64 = tetra_rule(3).iter().map(|&(p, w)| w * p[0] * p[1] * p[2]).sum();
        assert!((tet - 1.0 / 720.0).abs() < 1e-14);
        // Smallest rules used by the elements still integrate their volume exactly.
        let v2: f64 = tetra_rule(2).iter().map(|&(_, w)| w).sum();
        assert!((v2 - 1.0 / 6.0).abs() < 1e-15);
        let a2: f64 = triangle_rule(2).iter().map(|&(_, _, w)| w).sum();
        assert!((a2 - 0.5).abs() < 1e-15);
    }

    #[test]
    fn lu_solve_and_condensation() {
        let a = DMat { rows: 2, cols: 2, data: vec![4.0, 1.0, 1.0, 3.0] };
        let b = DMat { rows: 2, cols: 1, data: vec![1.0, 2.0] };
        let x = lu_solve(&a, &b).unwrap();
        assert!((4.0 * x.at(0, 0) + x.at(1, 0) - 1.0).abs() < 1e-14);
        let t = condensation_transform(&a, &[0], &[1]).unwrap();
        let kc = a.congruence(&t);
        assert!((kc.at(0, 0) - (4.0 - 1.0 / 3.0)).abs() < 1e-14);
    }
}
