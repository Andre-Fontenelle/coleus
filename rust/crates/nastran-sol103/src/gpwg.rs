//! Step 3 (`GPWG`): Grid Point Weight Generator computing `V_M = M_gg * D_g` (`ng x 6`),
//! rigid-body mass matrix `M_0`, CG, and principal inertias so `M_gg` can be dropped
//! immediately after `GPWG` (when `m = empty`) or `MCE2`.

use faer::{Mat, Side};
use nastran_core::{Model, ModelParams, NastranError, ResolvedGeometry, USetTable};
use nastran_elements::skew3;
use nastran_linalg::par_mat::{mul, tmul};
use nastran_linalg::{SymCsc, symmetrize_dense};

/// Output of Step 3 (`GPWG`).
#[derive(Clone, Debug)]
pub struct GpwgResult {
    pub ref_point: [f64; 3],
    /// Rigid-body kinematic matrix `D_g` (`ng x 6`; zero rows for `SPOINT`s).
    pub d_g: Mat<f64>,
    /// Saved `V_M = M_gg * D_g` (`ng x 6`, WTMASS-scaled) for Step 11 `MEFFMASS` without keeping `M_gg`.
    pub v_m: Mat<f64>,
    /// 6×6 rigid-body mass matrix `M_0` about `ref_point` in input weight/mass units (`WTMASS` divided out).
    pub m0: [[f64; 6]; 6],
    /// Total weight/mass in input units.
    pub total_mass: f64,
    /// Center of gravity in Basic coordinates.
    pub cg: [f64; 3],
    /// 3×3 inertia tensor about CG in input units.
    pub i_cg: [[f64; 3]; 3],
    /// Principal inertias about CG (ascending).
    pub principal_inertias: [f64; 3],
}

/// Resolve `PARAM,GRDPNT` into a 3D Basic reference point.
pub fn resolve_grdpnt(grdpnt: i32, geom: &ResolvedGeometry) -> Result<[f64; 3], NastranError> {
    if grdpnt == 0 || grdpnt == -1 {
        Ok([0.0, 0.0, 0.0])
    } else if grdpnt < -1 {
        Err(NastranError::fatal_2101(
            "GPWG",
            format!(
                "PARAM,GRDPNT={grdpnt} is invalid (use 0 for basic origin, -1 to skip, or a GRID ID)."
            ),
        ))
    } else {
        let gid = grdpnt as u32;
        let gi = *geom.gid_to_idx.get(&gid).ok_or_else(|| {
            NastranError::fatal_2101(
                "GPWG",
                format!("PARAM,GRDPNT={gid} does not match any GRID ID (use 0 for basic origin)."),
            )
        })?;
        Ok(geom.grid_basic_xyz[gi])
    }
}

/// Extract total mass, CG, and principal inertias from a 6×6 rigid-body mass matrix `m0` about `ref_point`.
fn finalize_gpwg_from_m0(
    ref_point: [f64; 3],
    d_g: Mat<f64>,
    v_m: Mat<f64>,
    m0: [[f64; 6]; 6],
) -> Result<GpwgResult, NastranError> {
    let total_mass = (m0[0][0] + m0[1][1] + m0[2][2]) / 3.0;
    let (r_cg, cg) = if total_mass > 1e-15 {
        let rc = [
            m0[1][5] / total_mass,
            m0[2][3] / total_mass,
            m0[0][4] / total_mass,
        ];
        (
            rc,
            [
                ref_point[0] + rc[0],
                ref_point[1] + rc[1],
                ref_point[2] + rc[2],
            ],
        )
    } else {
        ([0.0; 3], ref_point)
    };

    let rx_cg = skew3(r_cg);
    let mut i_cg_mat = Mat::<f64>::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            let mut rtr = 0.0;
            for k in 0..3 {
                rtr += rx_cg[k][a] * rx_cg[k][b];
            }
            i_cg_mat[(a, b)] = m0[3 + a][3 + b] - total_mass * rtr;
        }
    }
    let i_cg_sym = symmetrize_dense(i_cg_mat.as_ref());
    let mut i_cg = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            i_cg[a][b] = i_cg_sym[(a, b)];
        }
    }
    let eig = i_cg_sym
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| NastranError::fatal_2101("GPWG", "3x3 principal inertia eigensolve failed."))?;
    let s = eig.S().column_vector();
    let principal_inertias = [s[0], s[1], s[2]];

    Ok(GpwgResult {
        ref_point,
        d_g,
        v_m,
        m0,
        total_mass,
        cg,
        i_cg,
        principal_inertias,
    })
}

impl GpwgResult {
    /// Transform `D_g`, `V_M`, and `M_0` to a new `PARAM,GRDPNT` reference point using
    /// the exact rigid-body shift matrix $\Psi(\Delta) = \begin{bmatrix} I_3 & [\Delta]_\times \\ 0 & I_3 \end{bmatrix}$
    /// ($D_g' = D_g \Psi$, $V_M' = V_M \Psi$, $M_0' = \Psi^T M_0 \Psi$) **without** retaining `M_gg`!
    pub fn shift_reference_point(
        &self,
        new_grdpnt: i32,
        geom: &ResolvedGeometry,
    ) -> Result<GpwgResult, NastranError> {
        let new_ref = resolve_grdpnt(new_grdpnt, geom)?;
        let delta = [
            new_ref[0] - self.ref_point[0],
            new_ref[1] - self.ref_point[1],
            new_ref[2] - self.ref_point[2],
        ];
        if delta[0] == 0.0 && delta[1] == 0.0 && delta[2] == 0.0 {
            return Ok(self.clone());
        }

        let dx = skew3(delta);
        let mut psi = Mat::<f64>::identity(6, 6);
        for a in 0..3 {
            for b in 0..3 {
                psi[(a, 3 + b)] = dx[a][b];
            }
        }

        let d_g_new = mul(self.d_g.as_ref(), psi.as_ref());
        let v_m_new = mul(self.v_m.as_ref(), psi.as_ref());

        let mut m0_old = Mat::<f64>::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                m0_old[(i, j)] = self.m0[i][j];
            }
        }
        let m0_new_mat = symmetrize_dense((psi.transpose() * &m0_old * &psi).as_ref());
        let mut m0_new = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                m0_new[i][j] = m0_new_mat[(i, j)];
            }
        }

        finalize_gpwg_from_m0(new_ref, d_g_new, v_m_new, m0_new)
    }
}

/// Build `D_g` (`ng x 6`) about `ref_point` and compute `GPWG` + `V_M = M_gg * D_g`. `params` are
/// those that `m_gg` was assembled with.
pub fn compute_gpwg(
    model: &Model,
    params: &ModelParams,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    m_gg: &SymCsc<u32>,
) -> Result<GpwgResult, NastranError> {
    let ref_point = resolve_grdpnt(params.grdpnt, geom)?;

    let ng = uset.ng;
    let mut d_g = Mat::<f64>::zeros(ng, 6);

    // Populate 6 rows per GRID (transformed into each grid's CD frame if CD != 0);
    // SPOINT rows remain identically zero!
    for gi in 0..model.grids.len() {
        let gid = model.grids.ids[gi];
        let xyz = geom.grid_basic_xyz[gi];
        let r = [
            xyz[0] - ref_point[0],
            xyz[1] - ref_point[1],
            xyz[2] - ref_point[2],
        ];
        let rx = skew3(r);

        // Basic-frame 6x6 block for this grid:
        // [ I_3,  -[r]_x ]
        // [ 0,     I_3   ]
        let mut blk = [[0.0f64; 6]; 6];
        for a in 0..3 {
            blk[a][a] = 1.0;
            blk[3 + a][3 + a] = 1.0;
            for b in 0..3 {
                blk[a][3 + b] = -rx[a][b];
            }
        }

        // If grid has rotated CD frame (u_basic = T_cd * u_cd => u_cd = T_cd^T * u_basic)
        if geom.grid_has_rotated_cd[gi] {
            let t = &geom.grid_t_cd[gi];
            let mut rot_blk = [[0.0f64; 6]; 6];
            for row_blk in 0..2 {
                let r0 = row_blk * 3;
                for col in 0..6 {
                    for a in 0..3 {
                        rot_blk[r0 + a][col] = t[0][a] * blk[r0][col]
                            + t[1][a] * blk[r0 + 1][col]
                            + t[2][a] * blk[r0 + 2][col];
                    }
                }
            }
            blk = rot_blk;
        }

        for comp in 0..6 {
            let g = uset.dof_index[&(gid, (comp + 1) as u8)].as_usize();
            for col in 0..6 {
                d_g[(g, col)] = blk[comp][col];
            }
        }
    }

    // 6 SpMVs: V_M = M_gg * D_g (WTMASS-scaled, retained for Step 11 MEFFMASS!)
    let mut v_m = Mat::<f64>::zeros(ng, 6);
    m_gg.spmv_dense(d_g.as_ref(), v_m.as_mut());

    // M_0 = D_g^T * (V_M / wtmass) in input weight/mass units per MSC Nastran GPWG
    let inv_wt = 1.0 / params.wtmass;
    let m0_mat = symmetrize_dense(tmul(d_g.as_ref(), v_m.as_ref()).as_ref());
    let mut m0 = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m0[i][j] = m0_mat[(i, j)] * inv_wt;
        }
    }

    finalize_gpwg_from_m0(ref_point, d_g, v_m, m0)
}
