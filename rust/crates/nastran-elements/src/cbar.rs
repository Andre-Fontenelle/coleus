//! 3D 2-node `CBAR` element kernel (Euler–Bernoulli + optional Timoshenko shear
//! $K_1, K_2$; lumped & consistent mass; stack-allocated $12 \times 12$ arrays).

use nastran_core::{CBar, EYE3, GIdx, Mat1, NastranError, PBar, ResolvedGeometry, USetTable};

use crate::ElementKernel;
use crate::line::{bar_forces_general, bar_matrices_general};

/// Stack-allocated $12 \times 12$ element matrix stored row-major.
pub type Mat12 = [[f64; 12]; 12];

/// Compute local-from-basic 3×3 rotation matrix `R` (rows = `[ex, ey, ez]`) and element length `L`.
pub fn cbar_frame(
    eid: u32,
    xa: [f64; 3],
    xb: [f64; 3],
    v: [f64; 3],
) -> Result<(f64, [[f64; 3]; 3]), NastranError> {
    let dx = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
    let l = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
    if !l.is_finite() || l <= 0.0 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("Zero-length CBAR element {eid}."),
        ));
    }
    let l3 = l * l * l;
    if !l3.is_finite() || l3 <= 0.0 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("Invalid CBAR {eid} length L={l}: L^3 underflowed or is non-positive."),
        ));
    }

    let ex = [dx[0] / l, dx[1] / l, dx[2] / l];
    let v_norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !v_norm.is_finite() || v_norm <= 0.0 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("CBAR {eid} orientation vector v must be non-zero."),
        ));
    }
    let ez_raw = [
        ex[1] * v[2] - ex[2] * v[1],
        ex[2] * v[0] - ex[0] * v[2],
        ex[0] * v[1] - ex[1] * v[0],
    ];
    let ez_norm = (ez_raw[0] * ez_raw[0] + ez_raw[1] * ez_raw[1] + ez_raw[2] * ez_raw[2]).sqrt();
    if ez_norm <= 1e-6 * v_norm {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("CBAR {eid} orientation vector v is collinear with beam axis."),
        ));
    }
    let ez = [ez_raw[0] / ez_norm, ez_raw[1] / ez_norm, ez_raw[2] / ez_norm];
    let ey = [
        ez[1] * ex[2] - ez[2] * ex[1],
        ez[2] * ex[0] - ez[0] * ex[2],
        ez[0] * ex[1] - ez[1] * ex[0],
    ];
    Ok((l, [ex, ey, ez]))
}

/// 12×12 local `CBAR` stiffness matrix (Euler–Bernoulli, with optional Timoshenko shear `k1`, `k2`).
///
/// A nonzero `i12` couples the two bending planes. The matrix always refers to the element
/// axes, so `K1`/`K2`, pin flags and end forces keep their meaning.
pub fn cbar_local_stiffness(
    e: f64,
    g: f64,
    prop: &PBar,
    l: f64,
) -> Result<Mat12, NastranError> {
    let l2 = l * l;
    let l3 = l2 * l;
    if !l3.is_finite() || l3 <= 0.0 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("Invalid CBAR length L={l}: L^3 underflowed or is non-positive."),
        ));
    }

    let mut k = [[0.0f64; 12]; 12];

    // Axial (0, 6)
    let ea = e * prop.area / l;
    k[0][0] = ea;
    k[0][6] = -ea;
    k[6][0] = -ea;
    k[6][6] = ea;

    // Torsion (3, 9)
    let gj = g * prop.j / l;
    k[3][3] = gj;
    k[3][9] = -gj;
    k[9][3] = -gj;
    k[9][9] = gj;

    if prop.i12 != 0.0 {
        coupled_bending(&mut k, e, g, prop, l)?;
        return Ok(k);
    }

    // Bending in local xy-plane: [uy1=1, rz1=5, uy2=7, rz2=11], theta_z = +du_y/dx
    let phi1 = match prop.k1 {
        Some(k1) if k1 > 0.0 && g > 0.0 && prop.area > 0.0 => {
            12.0 * e * prop.iz / (g * k1 * prop.area * l2)
        }
        _ => 0.0,
    };
    let c_xy = e * prop.iz / (l3 * (1.0 + phi1));
    let xy = [1usize, 5, 7, 11];
    let b_xy = [
        [12.0, 6.0 * l, -12.0, 6.0 * l],
        [6.0 * l, (4.0 + phi1) * l2, -6.0 * l, (2.0 - phi1) * l2],
        [-12.0, -6.0 * l, 12.0, -6.0 * l],
        [6.0 * l, (2.0 - phi1) * l2, -6.0 * l, (4.0 + phi1) * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            k[xy[a]][xy[b]] = c_xy * b_xy[a][b];
        }
    }

    // Bending in local xz-plane: [uz1=2, ry1=4, uz2=8, ry2=10], theta_y = -du_z/dx
    let phi2 = match prop.k2 {
        Some(k2) if k2 > 0.0 && g > 0.0 && prop.area > 0.0 => {
            12.0 * e * prop.iy / (g * k2 * prop.area * l2)
        }
        _ => 0.0,
    };
    let c_xz = e * prop.iy / (l3 * (1.0 + phi2));
    let xz = [2usize, 4, 8, 10];
    let b_xz = [
        [12.0, -6.0 * l, -12.0, -6.0 * l],
        [-6.0 * l, (4.0 + phi2) * l2, 6.0 * l, (2.0 - phi2) * l2],
        [-12.0, 6.0 * l, 12.0, 6.0 * l],
        [-6.0 * l, (2.0 - phi2) * l2, 6.0 * l, (4.0 + phi2) * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            k[xz[a]][xz[b]] = c_xz * b_xz[a][b];
        }
    }

    Ok(k)
}

/// Add the bending terms of an unsymmetric section (`I12 != 0`).
///
/// With `D = E [[I1, I12], [I12, I2]]`, `S = G A diag(K1, K2)` and
/// `Y = (I + 12/L² D S⁻¹)⁻¹ D`, the usual scalar Timoshenko coefficients become 2×2 blocks:
/// `12/L³ Y`, `6/L² Y`, `D/L + 3Y/L` (same end) and `-D/L + 3Y/L` (opposite ends).
/// Blank or nonpositive `K1`/`K2` means rigid in shear (`S⁻¹ = 0`) in that plane.
fn coupled_bending(k: &mut Mat12, e: f64, g: f64, prop: &PBar, l: f64) -> Result<(), NastranError> {
    let (i1, i2, i12) = (prop.iz, prop.iy, prop.i12);
    if i1 < 0.0 || i2 < 0.0 || i1 * i2 < i12 * i12 {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("PBAR/PBEAM {}: requires I1*I2 >= I12^2 (I1={i1}, I2={i2}, I12={i12}).", prop.pid),
        ));
    }
    let d = [[e * i1, e * i12], [e * i12, e * i2]];
    let flex = |ks: Option<f64>| match ks {
        Some(ks) if ks > 0.0 && g > 0.0 && prop.area > 0.0 => 12.0 / (g * ks * prop.area * l * l),
        _ => 0.0,
    };
    let s = [flex(prop.k1), flex(prop.k2)];
    let a = [[1.0 + d[0][0] * s[0], d[0][1] * s[1]], [d[1][0] * s[0], 1.0 + d[1][1] * s[1]]];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let y12 = (a[1][1] * d[0][1] - a[0][1] * d[1][1]) / det;
    let y = [
        [(a[1][1] * d[0][0] - a[0][1] * d[1][0]) / det, y12],
        [y12, (a[0][0] * d[1][1] - a[1][0] * d[0][1]) / det],
    ];

    // Per plane: deflection DOF, slope DOF and slope sign (v' = theta_z, w' = -theta_y).
    let planes = [(1usize, 5usize, 1.0), (2, 4, -1.0)];
    for (p, &(vp, rp, sp)) in planes.iter().enumerate() {
        for (q, &(vq, rq, sq)) in planes.iter().enumerate() {
            let (kvv, kvr) = (12.0 / (l * l * l) * y[p][q], 6.0 / (l * l) * y[p][q]);
            let (near, far) = ((d[p][q] + 3.0 * y[p][q]) / l, (3.0 * y[p][q] - d[p][q]) / l);
            for (ea, na) in [(0usize, 1.0), (6, -1.0)] {
                for (eb, nb) in [(0usize, 1.0), (6, -1.0)] {
                    k[ea + vp][eb + vq] += na * nb * kvv;
                    k[ea + vp][eb + rq] += na * sq * kvr;
                    k[ea + rp][eb + vq] += nb * sp * kvr;
                    k[ea + rp][eb + rq] += sp * sq * if ea == eb { near } else { far };
                }
            }
        }
    }
    Ok(())
}

/// 12×12 local `CBAR` mass matrix: lumped (`coupmass <= 0`) or consistent (`coupmass > 0`).
pub fn cbar_local_mass(rho: f64, prop: &PBar, l: f64, coupmass: i32) -> Mat12 {
    let mut m = [[0.0f64; 12]; 12];
    let total_mass = (rho * prop.area + prop.nsm) * l;
    if total_mass == 0.0 {
        return m;
    }

    if coupmass <= 0 {
        let half = 0.5 * total_mass;
        for idx in [0usize, 1, 2, 6, 7, 8] {
            m[idx][idx] = half;
        }
        return m;
    }

    // Consistent mass matrix
    let l2 = l * l;
    let ma = total_mass / 6.0;
    m[0][0] = 2.0 * ma;
    m[0][6] = ma;
    m[6][0] = ma;
    m[6][6] = 2.0 * ma;

    let jm = rho * (prop.iy + prop.iz) * l / 6.0;
    m[3][3] = 2.0 * jm;
    m[3][9] = jm;
    m[9][3] = jm;
    m[9][9] = 2.0 * jm;

    let c = total_mass / 420.0;
    let xy = [1usize, 5, 7, 11];
    let m_xy = [
        [156.0, 22.0 * l, 54.0, -13.0 * l],
        [22.0 * l, 4.0 * l2, 13.0 * l, -3.0 * l2],
        [54.0, 13.0 * l, 156.0, -22.0 * l],
        [-13.0 * l, -3.0 * l2, -22.0 * l, 4.0 * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            m[xy[a]][xy[b]] = c * m_xy[a][b];
        }
    }

    let xz = [2usize, 4, 8, 10];
    let m_xz = [
        [156.0, -22.0 * l, 54.0, 13.0 * l],
        [-22.0 * l, 4.0 * l2, -13.0 * l, -3.0 * l2],
        [54.0, -13.0 * l, 156.0, 22.0 * l],
        [13.0 * l, -3.0 * l2, 22.0 * l, 4.0 * l2],
    ];
    for a in 0..4 {
        for b in 0..4 {
            m[xz[a]][xz[b]] = c * m_xz[a][b];
        }
    }

    m
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Apply block-diagonal orthogonal congruence $T^T A T$ where
/// $T = \operatorname{blkdiag}(R_a, R_a, R_b, R_b)$, symmetrizing the result.
pub fn transform_12x12_symmetric(
    a_loc: &Mat12,
    r_a: &[[f64; 3]; 3],
    r_b: &[[f64; 3]; 3],
) -> Mat12 {
    let blocks = [r_a, r_a, r_b, r_b];
    // tmp = A_loc * T
    let mut tmp = [[0.0f64; 12]; 12];
    for i in 0..12 {
        for bj in 0..4 {
            let rb = blocks[bj];
            let j0 = bj * 3;
            for c in 0..3 {
                tmp[i][j0 + c] = a_loc[i][j0] * rb[0][c]
                    + a_loc[i][j0 + 1] * rb[1][c]
                    + a_loc[i][j0 + 2] * rb[2][c];
            }
        }
    }
    // out = T^T * tmp
    let mut out = [[0.0f64; 12]; 12];
    for bi in 0..4 {
        let ra = blocks[bi];
        let i0 = bi * 3;
        for j in 0..12 {
            for r in 0..3 {
                out[i0 + r][j] = ra[0][r] * tmp[i0][j]
                    + ra[1][r] * tmp[i0 + 1][j]
                    + ra[2][r] * tmp[i0 + 2][j];
            }
        }
    }
    // Enforce exact floating-point symmetry
    for i in 0..12 {
        for j in (i + 1)..12 {
            let avg = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = avg;
            out[j][i] = avg;
        }
    }
    out
}

/// Pin flags and offsets are handled by the general beam path shared with `CBEAM`.
fn needs_general_path(bar: &CBar) -> bool {
    bar.pa != 0 || bar.pb != 0 || bar.wa != [0.0; 3] || bar.wb != [0.0; 3]
}

/// Compute global (displacement-frame) 12×12 `(k_global, m_global)` and connectivity for a `CBAR`.
pub fn eval_cbar_global(
    bar: &CBar,
    prop: &PBar,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<([GIdx; 12], Mat12, Mat12), NastranError> {
    if needs_general_path(bar) {
        return bar_matrices_general(bar, prop, mat, geom, uset, coupmass);
    }
    let ia = *geom.gid_to_idx.get(&bar.ga).ok_or_else(|| {
        NastranError::fatal_2101("EMG", format!("CBAR {} references undefined GA={}.", bar.eid, bar.ga))
    })?;
    let ib = *geom.gid_to_idx.get(&bar.gb).ok_or_else(|| {
        NastranError::fatal_2101("EMG", format!("CBAR {} references undefined GB={}.", bar.eid, bar.gb))
    })?;

    let g = mat.shear_modulus()?;
    let (l, r_basic) = cbar_frame(bar.eid, geom.grid_basic_xyz[ia], geom.grid_basic_xyz[ib], bar.v)?;
    let k_loc = cbar_local_stiffness(mat.e, g, prop, l)?;
    let m_loc = cbar_local_mass(mat.rho, prop, l, coupmass);

    let r_a = if geom.grid_has_rotated_cd[ia] {
        mat3_mul(&r_basic, &geom.grid_t_cd[ia])
    } else {
        r_basic
    };
    let r_b = if geom.grid_has_rotated_cd[ib] {
        mat3_mul(&r_basic, &geom.grid_t_cd[ib])
    } else {
        r_basic
    };

    let k_glob = transform_12x12_symmetric(&k_loc, &r_a, &r_b);
    let m_glob = transform_12x12_symmetric(&m_loc, &r_a, &r_b);

    let mut dofs = [GIdx::new(0); 12];
    for c in 0..6 {
        dofs[c] = uset.dof_index[&(bar.ga, (c + 1) as u8)];
        dofs[6 + c] = uset.dof_index[&(bar.gb, (c + 1) as u8)];
    }

    Ok((dofs, k_glob, m_glob))
}

/// Recover 12 local element forces `f_loc = k_loc * T_e * u_g` on the fly during Step 11 (`SDR2`).
pub fn eval_cbar_local_forces(
    bar: &CBar,
    prop: &PBar,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_g_elem: &[f64; 12],
) -> Result<[f64; 12], NastranError> {
    if needs_general_path(bar) {
        return bar_forces_general(bar, prop, mat, geom, uset, u_g_elem);
    }
    let ia = geom.gid_to_idx[&bar.ga];
    let ib = geom.gid_to_idx[&bar.gb];
    let g = mat.shear_modulus()?;
    let (l, r_basic) = cbar_frame(bar.eid, geom.grid_basic_xyz[ia], geom.grid_basic_xyz[ib], bar.v)?;
    let k_loc = cbar_local_stiffness(mat.e, g, prop, l)?;

    let r_a = if geom.grid_has_rotated_cd[ia] {
        mat3_mul(&r_basic, &geom.grid_t_cd[ia])
    } else {
        r_basic
    };
    let r_b = if geom.grid_has_rotated_cd[ib] {
        mat3_mul(&r_basic, &geom.grid_t_cd[ib])
    } else {
        r_basic
    };
    let blocks = [&r_a, &r_a, &r_b, &r_b];

    let mut u_loc = [0.0f64; 12];
    for b in 0..4 {
        let rb = blocks[b];
        let o = b * 3;
        for r in 0..3 {
            u_loc[o + r] = rb[r][0] * u_g_elem[o]
                + rb[r][1] * u_g_elem[o + 1]
                + rb[r][2] * u_g_elem[o + 2];
        }
    }

    let mut f_loc = [0.0f64; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += k_loc[i][j] * u_loc[j];
        }
        f_loc[i] = s;
    }
    Ok(f_loc)
}

/// Thin `ElementKernel` wrapper for `CBAR` (12 DOFs).
pub struct CBarKernel {
    pub dofs: [GIdx; 12],
}

impl ElementKernel for CBarKernel {
    #[inline]
    fn n_dofs(&self) -> usize {
        12
    }

    #[inline]
    fn dof_connectivity(&self, out: &mut [GIdx]) {
        out[..12].copy_from_slice(&self.dofs);
    }
}

#[allow(dead_code)]
fn _eye_check() -> [[f64; 3]; 3] {
    EYE3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rectangular_torsion_j;

    #[test]
    fn cbar_stiffness_is_symmetric_and_has_6_zero_energy_rb_modes() {
        let e = 2.1e11;
        let nu = 0.3;
        let g = e / (2.0 * (1.0 + nu));
        let b = 0.04;
        let h = 0.02;
        let prop = PBar {
            pid: 1,
            mid: 1,
            area: b * h,
            iz: h * b.powi(3) / 12.0,
            iy: b * h.powi(3) / 12.0,
            j: rectangular_torsion_j(b, h),
            k1: Some(5.0 / 6.0),
            k2: Some(5.0 / 6.0),
            ..Default::default()
        };
        let l = 1.3;
        let k_loc = cbar_local_stiffness(e, g, &prop, l).unwrap();
        let (_l, r) = cbar_frame(1, [0.0, 0.0, 0.0], [0.7, 0.8, 0.7483314773547883], [0.0, 0.0, 1.0]).unwrap();
        let k_glob = transform_12x12_symmetric(&k_loc, &r, &r);

        let mut k_frob = 0.0f64;
        for i in 0..12 {
            for j in 0..12 {
                assert!((k_glob[i][j] - k_glob[j][i]).abs() <= 1e-12 * k_glob[i][j].abs().max(1.0));
                k_frob += k_glob[i][j] * k_glob[i][j];
            }
        }
        k_frob = k_frob.sqrt();

        // Build 6 rigid-body vectors at xa=(0,0,0), xb=(0.7, 0.8, 0.74833...)
        let xb = [0.7, 0.8, 0.7483314773547883];
        let mut rb = [[0.0f64; 12]; 6];
        // 3 translations
        for d in 0..3 {
            rb[d][d] = 1.0;
            rb[d][6 + d] = 1.0;
        }
        // 3 rotations about origin: u_b = omega x xb
        let omegas = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (idx, w) in omegas.iter().enumerate() {
            let m = 3 + idx;
            rb[m][3 + idx] = 1.0;
            rb[m][9 + idx] = 1.0;
            rb[m][6] = w[1] * xb[2] - w[2] * xb[1];
            rb[m][7] = w[2] * xb[0] - w[0] * xb[2];
            rb[m][8] = w[0] * xb[1] - w[1] * xb[0];
        }

        for vec in &rb {
            let mut kv_norm = 0.0;
            let mut v_norm = 0.0;
            for i in 0..12 {
                let mut s = 0.0;
                for j in 0..12 {
                    s += k_glob[i][j] * vec[j];
                }
                kv_norm += s * s;
                v_norm += vec[i] * vec[i];
            }
            let rel = kv_norm.sqrt() / (k_frob * v_norm.sqrt());
            assert!(rel < 1e-12, "RB mode strain energy residual too large: {rel:e}");
        }
    }

    #[test]
    fn cbar_collinearity_and_underflow_guards() {
        assert!(cbar_frame(1, [0.0; 3], [0.0; 3], [0.0, 1.0, 0.0]).is_err());
        assert!(cbar_frame(1, [0.0; 3], [1.0, 0.0, 0.0], [1e-15, 0.0, 0.0]).is_err());
        assert!(cbar_frame(1, [0.0; 3], [1e-120, 0.0, 0.0], [0.0, 1.0, 0.0]).is_err());
    }
}
