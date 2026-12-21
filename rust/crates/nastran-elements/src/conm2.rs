//! 6-DOF `CONM2` concentrated mass element with exact CG offset Steiner inertia
//! (stack-allocated $6 \times 6$ array).

use nastran_core::{Conm2, GIdx, NastranError, ResolvedGeometry, USetTable};

use crate::{ElementKernel, skew3};

/// Stack-allocated $6 \times 6$ element matrix stored row-major.
pub type Mat6 = [[f64; 6]; 6];

/// Build the 6×6 `CONM2` mass matrix in the `CONM2`'s own coordinate frame (`CID`),
/// including CG offset Steiner inertia:
/// $$M = \begin{bmatrix} m I & -m [r]_\times \\ m [r]_\times & I_{cg} + m [r]_\times^T [r]_\times \end{bmatrix}.$$
pub fn conm2_local_mass(cm: &Conm2) -> Mat6 {
    let m = cm.m;
    let rx = skew3(cm.offset);
    let i_cg = [
        [cm.ixx, -cm.iyx, -cm.izx],
        [-cm.iyx, cm.iyy, -cm.izy],
        [-cm.izx, -cm.izy, cm.izz],
    ];

    let mut out = [[0.0f64; 6]; 6];
    for a in 0..3 {
        out[a][a] = m;
        for b in 0..3 {
            out[a][3 + b] = -m * rx[a][b];
            out[3 + a][b] = m * rx[a][b];
            // rx^T * rx
            let mut rtr = 0.0;
            for k in 0..3 {
                rtr += rx[k][a] * rx[k][b];
            }
            out[3 + a][3 + b] = i_cg[a][b] + m * rtr;
        }
    }
    out
}

/// Transform a 6×6 symmetric matrix by `blkdiag(R, R)^T * M * blkdiag(R, R)`.
fn transform_6x6_symmetric(m: &Mat6, r: &[[f64; 3]; 3]) -> Mat6 {
    let mut tmp = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for bj in 0..2 {
            let j0 = bj * 3;
            for c in 0..3 {
                tmp[i][j0 + c] =
                    m[i][j0] * r[0][c] + m[i][j0 + 1] * r[1][c] + m[i][j0 + 2] * r[2][c];
            }
        }
    }
    let mut out = [[0.0f64; 6]; 6];
    for bi in 0..2 {
        let i0 = bi * 3;
        for j in 0..6 {
            for rr in 0..3 {
                out[i0 + rr][j] =
                    r[0][rr] * tmp[i0][j] + r[1][rr] * tmp[i0 + 1][j] + r[2][rr] * tmp[i0 + 2][j];
            }
        }
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            let avg = 0.5 * (out[i][j] + out[j][i]);
            out[i][j] = avg;
            out[j][i] = avg;
        }
    }
    out
}

/// Evaluate global (grid displacement-frame `CD`) 6×6 mass matrix and connectivity for a `CONM2`.
pub fn eval_conm2_global(
    cm: &Conm2,
    geom: &ResolvedGeometry,
    uset: &USetTable,
) -> Result<([GIdx; 6], Mat6), NastranError> {
    let gi = *geom.gid_to_idx.get(&cm.gid).ok_or_else(|| {
        NastranError::fatal_2101(
            "EMG",
            format!("CONM2 {} references undefined GRID {}.", cm.eid, cm.gid),
        )
    })?;

    let mut m_basic = conm2_local_mass(cm);
    if cm.cid != 0 {
        // Transform from CID frame into Basic: M_basic = R_cid * M_cid * R_cid^T
        // = (R_cid^T)^T * M_cid * R_cid^T
        let (t_cid, _) = geom
            .coord_table
            .displacement_frame(cm.gid, cm.cid, geom.grid_basic_xyz[gi], false)?;
        let mut t_cid_t = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                t_cid_t[i][j] = t_cid[j][i];
            }
        }
        m_basic = transform_6x6_symmetric(&m_basic, &t_cid_t);
    }

    let m_cd = if geom.grid_has_rotated_cd[gi] {
        transform_6x6_symmetric(&m_basic, &geom.grid_t_cd[gi])
    } else {
        m_basic
    };

    let mut dofs = [GIdx::new(0); 6];
    for c in 0..6 {
        dofs[c] = uset.dof_index[&(cm.gid, (c + 1) as u8)];
    }

    Ok((dofs, m_cd))
}

/// Thin `ElementKernel` wrapper for `CONM2` (6 DOFs).
pub struct Conm2Kernel {
    pub dofs: [GIdx; 6],
}

impl ElementKernel for Conm2Kernel {
    #[inline]
    fn n_dofs(&self) -> usize {
        6
    }

    #[inline]
    fn dof_connectivity(&self, out: &mut [GIdx]) {
        out[..6].copy_from_slice(&self.dofs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conm2_offset_steiner_inertia_exact() {
        let cm = Conm2 {
            eid: 201,
            gid: 1,
            cid: 0,
            m: 5.0,
            offset: [0.0, 0.0, 2.0],
            ixx: 0.0,
            iyy: 0.0,
            izz: 0.0,
            iyx: 0.0,
            izx: 0.0,
            izy: 0.0,
        };
        let m = conm2_local_mass(&cm);
        // Parallel axis: Ixx_grid = m * z^2 = 20, Iyy_grid = 20, Izz_grid = 0
        assert!((m[3][3] - 20.0).abs() < 1e-14);
        assert!((m[4][4] - 20.0).abs() < 1e-14);
        assert!(m[5][5].abs() < 1e-14);
        // Coupling: u_cg = u_g + omega x r => u_x_cg = u_x + 2*omega_y => M[0][4] = 5*2 = 10
        assert!((m[0][4] - 10.0).abs() < 1e-14);
        assert!((m[4][0] - 10.0).abs() < 1e-14);
        assert!((m[1][3] + 10.0).abs() < 1e-14);
        assert!((m[3][1] + 10.0).abs() < 1e-14);
    }
}
