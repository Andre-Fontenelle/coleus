//! Rigid & interpolation element expansion (`RBE2`, `RBE3`) into linear MPC equations.
//!
//! Every relation is built in the **Basic** frame and then transformed into each
//! participating grid's displacement (`CD`) frame, so rigid elements attached to grids
//! with rotated rectangular, cylindrical or spherical `CD` systems are exact. The
//! resulting equations feed Step 4 (`MCE1`/`MCE2`) unchanged: the first term of every
//! equation is the dependent (m-set) DOF.
//!
//! `RIGID=LAGRAN` is not implemented as a Lagrange-multiplier augmentation; for linear
//! SOL 103 exact elimination yields identical eigenpairs.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::coord::CoordTable;
use crate::dense::sym_eig_jacobi;
use crate::model::{Model, MpcEquation, MpcTerm};
use crate::NastranError;

/// Independent-DOF count above which an `RBE3` triggers a clique-size warning.
pub const RBE_CLIQUE_WARN_THRESHOLD: usize = 500;

type M3 = [[f64; 3]; 3];

fn t3(a: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = a[j][i];
        }
    }
    o
}

fn mm3(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    o
}

fn skew(r: [f64; 3]) -> M3 {
    [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]]
}

struct GridFrames {
    xyz: HashMap<u32, ([f64; 3], M3)>,
}

impl GridFrames {
    fn build(model: &Model, strict: bool) -> Result<Self, NastranError> {
        let ct = CoordTable::build(&model.coords)?;
        let mut xyz = HashMap::with_capacity(model.grids.len());
        for i in 0..model.grids.len() {
            let gid = model.grids.ids[i];
            let xb = ct.to_basic(
                model.grids.cp[i],
                [model.grids.x[i], model.grids.y[i], model.grids.z[i]],
            )?;
            let (t, _) = ct.displacement_frame(gid, model.grids.cd[i], xb, strict)?;
            xyz.insert(gid, (xb, t));
        }
        Ok(Self { xyz })
    }

    fn get(&self, gid: u32, eid: u32, card: &str) -> Result<([f64; 3], M3), NastranError> {
        self.xyz.get(&gid).copied().ok_or_else(|| {
            NastranError::fatal_2101(
                "IFP",
                format!("{card} {eid} references undefined GRID {gid}."),
            )
        })
    }
}

/// 6x6 row block mapping `(u, theta)` of `from` (Basic) to its motion transported
/// rigidly to an offset `r` (Basic): `u' = u - [r]x theta`, `theta' = theta`.
fn rigid_transport(r: [f64; 3]) -> [[f64; 6]; 6] {
    let mut s = [[0.0f64; 6]; 6];
    let rx = skew(r);
    for i in 0..3 {
        s[i][i] = 1.0;
        s[3 + i][3 + i] = 1.0;
        for j in 0..3 {
            s[i][3 + j] = -rx[i][j];
        }
    }
    s
}

/// Expand every `RBE2` / `RBE3` of `model` into MPC equations (dependent term first).
///
/// Returns `(equations, warnings)`.
pub fn expand_rigid_elements(
    model: &Model,
    strict_coord_singularity: bool,
) -> Result<(Vec<MpcEquation>, Vec<String>), NastranError> {
    let mut eqs = Vec::new();
    let mut warnings = Vec::new();
    if model.rbe2s.is_empty() && model.rbe3s.is_empty() {
        return Ok((eqs, warnings));
    }
    let frames = GridFrames::build(model, strict_coord_singularity)?;

    // ------------------------------------------------------------------ RBE2
    for rb in &model.rbe2s {
        let (xn, tn) = frames.get(rb.gn, rb.eid, "RBE2")?;
        if rb.cm.is_empty() {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!("RBE2 {} has no dependent components CM.", rb.eid),
            ));
        }
        for &gm in &rb.gm {
            if gm == rb.gn {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("RBE2 {}: dependent grid {gm} equals independent grid GN.", rb.eid),
                ));
            }
            let (xm, tm) = frames.get(gm, rb.eid, "RBE2")?;
            let r = [xm[0] - xn[0], xm[1] - xn[1], xm[2] - xn[2]];
            let r_len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let tmt = t3(&tm);
            let a_tt = mm3(&tmt, &tn); // translation <- translation and rotation <- rotation
            let a_tr = {
                let rx = skew(r);
                let tmp = mm3(&rx, &tn);
                let o = mm3(&tmt, &tmp);
                let mut neg = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        neg[i][j] = -o[i][j];
                    }
                }
                neg
            };
            for &c in &rb.cm {
                if !(1..=6).contains(&c) {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("RBE2 {}: invalid component {c}.", rb.eid),
                    ));
                }
                let mut terms = vec![MpcTerm { gid: gm, comp: c, coeff: 1.0 }];
                let ci = (c - 1) as usize;
                if ci < 3 {
                    for k in 0..3 {
                        let a = a_tt[ci][k];
                        if a.abs() > 1e-13 {
                            terms.push(MpcTerm { gid: rb.gn, comp: (k + 1) as u8, coeff: -a });
                        }
                    }
                    for k in 0..3 {
                        let a = a_tr[ci][k];
                        if a.abs() > 1e-13 * r_len.max(1e-300) {
                            terms.push(MpcTerm { gid: rb.gn, comp: (k + 4) as u8, coeff: -a });
                        }
                    }
                } else {
                    let ri = ci - 3;
                    for k in 0..3 {
                        let a = a_tt[ri][k];
                        if a.abs() > 1e-13 {
                            terms.push(MpcTerm { gid: rb.gn, comp: (k + 4) as u8, coeff: -a });
                        }
                    }
                }
                eqs.push(MpcEquation { terms });
            }
        }
        if rb.gm.len() * rb.cm.len() >= RBE_CLIQUE_WARN_THRESHOLD {
            warnings.push(format!(
                "USER WARNING (MCE1): RBE2 {} ties {} dependent grids to GRID {} (large clique may increase fill-in).",
                rb.eid,
                rb.gm.len(),
                rb.gn
            ));
        }
    }

    // ------------------------------------------------------------------ RBE3
    for rb in &model.rbe3s {
        let (xr, tr) = frames.get(rb.refgrid, rb.eid, "RBE3")?;
        // Characteristic length: mean distance of independent grids from the reference.
        let mut lc_sum = 0.0f64;
        let mut lc_n = 0usize;
        for grp in &rb.groups {
            for &g in &grp.grids {
                let (xg, _) = frames.get(g, rb.eid, "RBE3")?;
                let d = [xg[0] - xr[0], xg[1] - xr[1], xg[2] - xr[2]];
                lc_sum += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                lc_n += 1;
            }
        }
        if lc_n == 0 {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!("RBE3 {} has no independent grids.", rb.eid),
            ));
        }
        let lc = if lc_sum > 0.0 { lc_sum / lc_n as f64 } else { 1.0 };

        // Rows s_c (6-vector acting on Basic reference motion q) for every independent DOF.
        let mut rows: Vec<(u32, u8, f64, [f64; 6])> = Vec::new();
        for grp in &rb.groups {
            if !(grp.weight.is_finite()) || grp.weight <= 0.0 {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("RBE3 {}: weights must be > 0 (got {}).", rb.eid, grp.weight),
                ));
            }
            for &g in &grp.grids {
                if g == rb.refgrid {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("RBE3 {}: reference grid {g} listed as independent.", rb.eid),
                    ));
                }
                let (xg, tg) = frames.get(g, rb.eid, "RBE3")?;
                let s = rigid_transport([xg[0] - xr[0], xg[1] - xr[1], xg[2] - xr[2]]);
                let tgt = t3(&tg);
                for &c in &grp.comps {
                    if !(1..=6).contains(&c) {
                        return Err(NastranError::fatal_2101(
                            "IFP",
                            format!("RBE3 {}: invalid component {c}.", rb.eid),
                        ));
                    }
                    let ci = (c - 1) as usize;
                    let (blk, rr) = if ci < 3 { (0usize, ci) } else { (3usize, ci - 3) };
                    let mut row = [0.0f64; 6];
                    for j in 0..6 {
                        let mut v = 0.0;
                        for k in 0..3 {
                            v += tgt[rr][k] * s[blk + k][j];
                        }
                        row[j] = v;
                    }
                    let w = if ci < 3 { grp.weight } else { grp.weight * lc * lc };
                    rows.push((g, c, w, row));
                }
            }
        }
        if rows.len() >= RBE_CLIQUE_WARN_THRESHOLD {
            warnings.push(format!(
                "USER WARNING (MCE1): RBE3 {} couples {} independent DOFs to GRID {} (large clique may increase fill-in).",
                rb.eid,
                rows.len(),
                rb.refgrid
            ));
        }

        // A = sum w s s^T (6x6), pseudo-inverse via Jacobi.
        let mut a = [0.0f64; 36];
        for (_, _, w, s) in &rows {
            for i in 0..6 {
                for j in 0..6 {
                    a[i * 6 + j] += w * s[i] * s[j];
                }
            }
        }
        let (vals, vecs) = sym_eig_jacobi(&a, 6);
        let vmax = vals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let tol = 1e-10 * vmax.max(1e-300);
        let mut a_pinv = [0.0f64; 36];
        let mut null_cols: Vec<usize> = Vec::new();
        for k in 0..6 {
            if vals[k] > tol {
                for i in 0..6 {
                    for j in 0..6 {
                        a_pinv[i * 6 + j] += vecs[i * 6 + k] * vecs[j * 6 + k] / vals[k];
                    }
                }
            } else {
                null_cols.push(k);
            }
        }

        let trt = t3(&tr);
        for &c in &rb.refc {
            if !(1..=6).contains(&c) {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("RBE3 {}: invalid REFC component {c}.", rb.eid),
                ));
            }
            let ci = (c - 1) as usize;
            let (blk, rr) = if ci < 3 { (0usize, ci) } else { (3usize, ci - 3) };
            let mut gk = [0.0f64; 6];
            for k in 0..3 {
                gk[blk + k] = trt[rr][k];
            }
            for &nc in &null_cols {
                let mut proj = 0.0;
                for i in 0..6 {
                    proj += vecs[i * 6 + nc] * gk[i];
                }
                if proj.abs() > 1e-8 {
                    return Err(NastranError::fatal_2101(
                        "MCE1",
                        format!(
                            "RBE3 {}: reference component {c} of GRID {} is undetermined by the independent DOFs (singular weighting matrix — e.g. collinear grids with translations only).",
                            rb.eid, rb.refgrid
                        ),
                    ));
                }
            }
            // h = A^+ g_k
            let mut h = [0.0f64; 6];
            for i in 0..6 {
                for j in 0..6 {
                    h[i] += a_pinv[i * 6 + j] * gk[j];
                }
            }
            let mut terms = vec![MpcTerm { gid: rb.refgrid, comp: c, coeff: 1.0 }];
            let mut acc: Vec<(u32, u8, f64)> = Vec::new();
            for (g, comp, w, s) in &rows {
                let mut v = 0.0;
                for i in 0..6 {
                    v += h[i] * s[i];
                }
                let coeff = v * w;
                if let Some(e) = acc.iter_mut().find(|e| e.0 == *g && e.1 == *comp) {
                    e.2 += coeff;
                } else {
                    acc.push((*g, *comp, coeff));
                }
            }
            let cmax = acc.iter().fold(0.0f64, |m, e| m.max(e.2.abs()));
            for (g, comp, coeff) in acc {
                if coeff.abs() > 1e-14 * cmax.max(1e-300) {
                    terms.push(MpcTerm { gid: g, comp, coeff: -coeff });
                }
            }
            eqs.push(MpcEquation { terms });
        }
    }

    Ok((eqs, warnings))
}

/// Return `model` with its `RBE2`/`RBE3` appended to `mpcs` (borrowed unchanged when
/// the model has no rigid elements) plus expansion warnings.
pub fn model_with_rigid_mpcs(
    model: &Model,
    strict_coord_singularity: bool,
) -> Result<(Cow<'_, Model>, Vec<String>), NastranError> {
    if model.rbe2s.is_empty() && model.rbe3s.is_empty() {
        return Ok((Cow::Borrowed(model), Vec::new()));
    }
    let (eqs, warnings) = expand_rigid_elements(model, strict_coord_singularity)?;
    let mut m = model.clone();
    m.mpcs.extend(eqs);
    m.rbe2s.clear();
    m.rbe3s.clear();
    Ok((Cow::Owned(m), warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coord::{CoordCard, CoordKind};
    use crate::model::{Rbe2, Rbe3, Rbe3Group};

    fn apply_eq(eq: &MpcEquation, u: &HashMap<(u32, u8), f64>) -> f64 {
        eq.terms
            .iter()
            .map(|t| t.coeff * u.get(&(t.gid, t.comp)).copied().unwrap_or(0.0))
            .sum()
    }

    /// Rigid motion (u0 + w x x) expressed in each grid's CD frame.
    fn rigid_field(model: &Model, u0: [f64; 3], w: [f64; 3]) -> HashMap<(u32, u8), f64> {
        let fr = GridFrames::build(model, false).unwrap();
        let mut out = HashMap::new();
        for (&gid, &(x, t)) in &fr.xyz {
            let ub = [
                u0[0] + w[1] * x[2] - w[2] * x[1],
                u0[1] + w[2] * x[0] - w[0] * x[2],
                u0[2] + w[0] * x[1] - w[1] * x[0],
            ];
            for c in 0..3 {
                let mut uc = 0.0;
                let mut wc = 0.0;
                for k in 0..3 {
                    uc += t[k][c] * ub[k];
                    wc += t[k][c] * w[k];
                }
                out.insert((gid, (c + 1) as u8), uc);
                out.insert((gid, (c + 4) as u8), wc);
            }
        }
        out
    }

    fn rotated_model() -> Model {
        let mut m = Model::default();
        m.coords.push(CoordCard {
            cid: 5,
            kind: CoordKind::Cylindrical,
            rid: 0,
            a: [0.1, -0.2, 0.0],
            b: [0.3, 0.1, 1.0],
            c: [1.0, 0.4, 0.2],
        });
        m.coords.push(CoordCard {
            cid: 6,
            kind: CoordKind::Spherical,
            rid: 0,
            a: [0.0, 0.0, -1.0],
            b: [0.2, 0.9, 0.5],
            c: [1.0, 0.0, 0.0],
        });
        m.grids.push(1, [0.0, 0.0, 0.0], 0, 5, &[]);
        m.grids.push(2, [1.0, 0.2, 0.1], 0, 6, &[]);
        m.grids.push(3, [0.4, 1.1, -0.3], 0, 5, &[]);
        m.grids.push(4, [-0.5, 0.3, 0.8], 0, 0, &[]);
        m.grids.push(5, [0.2, -0.7, 0.4], 0, 6, &[]);
        m
    }

    #[test]
    fn rbe2_on_rotated_cylindrical_and_spherical_cd_satisfied_by_rigid_motion() {
        let mut m = rotated_model();
        m.rbe2s.push(Rbe2 { eid: 10, gn: 1, cm: vec![1, 2, 3, 4, 5, 6], gm: vec![2, 3, 5] });
        let (eqs, _) = expand_rigid_elements(&m, false).unwrap();
        assert_eq!(eqs.len(), 18);
        for (u0, w) in [([1.0, -2.0, 0.5], [0.0; 3]), ([0.0; 3], [0.3, -0.1, 0.7]), ([0.2, 0.1, -0.4], [1.0, 2.0, -1.5])] {
            let u = rigid_field(&m, u0, w);
            for eq in &eqs {
                assert!(apply_eq(eq, &u).abs() < 1e-12, "RBE2 equation violated by rigid motion");
            }
        }
    }

    #[test]
    fn rbe3_reference_follows_rigid_motion_and_averages_translations() {
        let mut m = rotated_model();
        m.rbe3s.push(Rbe3 {
            eid: 20,
            refgrid: 4,
            refc: vec![1, 2, 3, 4, 5, 6],
            groups: vec![
                Rbe3Group { weight: 1.0, comps: vec![1, 2, 3], grids: vec![1, 2, 3] },
                Rbe3Group { weight: 2.5, comps: vec![1, 2, 3], grids: vec![5] },
            ],
        });
        let (eqs, _) = expand_rigid_elements(&m, false).unwrap();
        assert_eq!(eqs.len(), 6);
        for (u0, w) in [([1.0, -2.0, 0.5], [0.0; 3]), ([0.0; 3], [0.3, -0.1, 0.7])] {
            let u = rigid_field(&m, u0, w);
            for eq in &eqs {
                assert!(apply_eq(eq, &u).abs() < 1e-11, "RBE3 equation violated by rigid motion");
            }
        }
        // Collinear translations-only RBE3 cannot define rotation about the line.
        let mut m2 = Model::default();
        m2.grids.push(1, [0.0, 0.0, 0.0], 0, 0, &[]);
        m2.grids.push(2, [1.0, 0.0, 0.0], 0, 0, &[]);
        m2.grids.push(3, [2.0, 0.0, 0.0], 0, 0, &[]);
        m2.rbe3s.push(Rbe3 {
            eid: 1,
            refgrid: 2,
            refc: vec![4],
            groups: vec![Rbe3Group { weight: 1.0, comps: vec![1, 2, 3], grids: vec![1, 3] }],
        });
        assert!(expand_rigid_elements(&m2, false).is_err());
        m2.rbe3s[0].refc = vec![1, 2, 3, 5, 6];
        assert!(expand_rigid_elements(&m2, false).is_ok());
    }
}
