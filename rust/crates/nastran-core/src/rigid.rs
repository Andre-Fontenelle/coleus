//! Rigid & interpolation element expansion (`RBE2`, `RBAR`, `RBE3`) into linear MPC equations.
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
use std::collections::{HashMap, HashSet};

use crate::coord::CoordTable;
use crate::dense::sym_eig_jacobi;
use crate::model::{Model, MpcEquation, MpcTerm, Rbar};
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

/// Inverse by Gauss-Jordan elimination with partial pivoting. `None` if it is singular, for
/// a matrix whose entries are of order 1.
fn invert6(mut a: [[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    let mut inv: [[f64; 6]; 6] = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    for k in 0..6 {
        let p = (k..6).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-8 {
            return None;
        }
        a.swap(k, p);
        inv.swap(k, p);
        let d = a[k][k];
        for j in 0..6 {
            a[k][j] /= d;
            inv[k][j] /= d;
        }
        let (ak, ik) = (a[k], inv[k]);
        for i in (0..6).filter(|&i| i != k) {
            let f = a[i][k];
            for j in 0..6 {
                a[i][j] -= f * ak[j];
                inv[i][j] -= f * ik[j];
            }
        }
    }
    Some(inv)
}

/// Equations of an `RBAR`. Every DOF of both grids is a row times the rigid motion `q` of
/// `ga`; the six independent ones give `q`, and that gives the dependent ones.
fn expand_rbar(rb: &Rbar, frames: &GridFrames) -> Result<Vec<MpcEquation>, NastranError> {
    let fatal = |what: String| NastranError::fatal_2101("IFP", format!("RBAR {}: {what}", rb.eid));
    if rb.ga == rb.gb {
        return Err(fatal(format!("GA and GB are the same grid {}.", rb.ga)));
    }
    let n = rb.cna.count_ones() + rb.cnb.count_ones();
    if n != 6 {
        return Err(fatal(format!("CNA and CNB must have 6 independent components in total, not {n}.")));
    }
    if rb.cna & rb.cma != 0 || rb.cnb & rb.cmb != 0 {
        return Err(fatal("a component is both independent and dependent at the same grid.".into()));
    }
    let (cma, cmb) = if rb.cma | rb.cmb == 0 { (!rb.cna & 0x3f, !rb.cnb & 0x3f) } else { (rb.cma, rb.cmb) };

    let (xa, ta) = frames.get(rb.ga, rb.eid, "RBAR")?;
    let (xb, tb) = frames.get(rb.gb, rb.eid, "RBAR")?;
    let r = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
    let length = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    // Rotations are multiplied by this length, so that all entries are of order 1.
    let scale = if length > 0.0 { length } else { 1.0 };
    let row = |c: u8, t: &M3, s: &[[f64; 6]; 6]| -> [f64; 6] {
        let (blk, axis) = if c <= 3 { (0, usize::from(c - 1)) } else { (3, usize::from(c - 4)) };
        std::array::from_fn(|j| {
            let v: f64 = (0..3).map(|k| t[k][axis] * s[blk + k][j]).sum();
            if blk == 0 && j >= 3 { v / scale } else { v }
        })
    };
    let (sa, sb) = (rigid_transport([0.0; 3]), rigid_transport(r));
    let dofs = |ca: u8, cb: u8| -> Vec<(u32, u8, [f64; 6])> {
        let on = |mask: u8| (1..=6u8).filter(move |c| mask >> (c - 1) & 1 == 1);
        let at_a = on(ca).map(|c| (rb.ga, c, row(c, &ta, &sa)));
        at_a.chain(on(cb).map(|c| (rb.gb, c, row(c, &tb, &sb)))).collect()
    };
    let ind = dofs(rb.cna, rb.cnb);
    let inv = invert6(std::array::from_fn(|i| ind[i].2)).ok_or_else(|| {
        fatal("the independent components CNA and CNB do not define every rigid body motion.".into())
    })?;
    let unit = |c: u8| if c > 3 { scale } else { 1.0 };
    let equation = |(gid, comp, s): (u32, u8, [f64; 6])| {
        let mut terms = vec![MpcTerm { gid, comp, coeff: 1.0 }];
        for (j, &(g, c, _)) in ind.iter().enumerate() {
            let a: f64 = (0..6).map(|k| s[k] * inv[k][j]).sum();
            if a.abs() > 1e-13 {
                terms.push(MpcTerm { gid: g, comp: c, coeff: -a * unit(c) / unit(comp) });
            }
        }
        MpcEquation { terms }
    };
    Ok(dofs(cma, cmb).into_iter().map(equation).collect())
}

/// Rejects a rigid element that shares its ID with another element. This has to come before
/// the expansion, after which the IDs are gone.
fn check_rigid_ids(model: &Model) -> Result<(), NastranError> {
    let duplicate = |id: u32| NastranError::fatal_2101("IFP", format!("Duplicate element ID {id} (rigid element)."));
    let rigid = model.rbe2s.iter().map(|e| e.eid).chain(model.rbars.iter().map(|e| e.eid));
    let mut ids = HashSet::new();
    for id in rigid.chain(model.rbe3s.iter().map(|e| e.eid)) {
        if !ids.insert(id) {
            return Err(duplicate(id));
        }
    }
    let mut others = (model.cbars.iter().map(|e| e.eid))
        .chain(model.cbeams.iter().map(|e| e.eid))
        .chain(model.crods.iter().map(|e| e.eid))
        .chain(model.celas.iter().map(|e| e.eid))
        .chain(model.cbushes.iter().map(|e| e.eid))
        .chain(model.cquad4s.iter().map(|e| e.eid))
        .chain(model.ctria3s.iter().map(|e| e.eid))
        .chain(model.csolids.iter().map(|e| e.eid))
        .chain(model.conm2s.iter().map(|e| e.eid));
    others.find(|id| ids.contains(id)).map_or(Ok(()), |id| Err(duplicate(id)))
}

/// Expand every `RBE2` / `RBAR` / `RBE3` of `model` into MPC equations (dependent term first).
///
/// Returns `(equations, warnings)`.
pub fn expand_rigid_elements(
    model: &Model,
    strict_coord_singularity: bool,
) -> Result<(Vec<MpcEquation>, Vec<String>), NastranError> {
    let mut eqs = Vec::new();
    let mut warnings = Vec::new();
    if model.rbe2s.is_empty() && model.rbars.is_empty() && model.rbe3s.is_empty() {
        return Ok((eqs, warnings));
    }
    check_rigid_ids(model)?;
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

    // ------------------------------------------------------------------ RBAR
    for rb in &model.rbars {
        eqs.extend(expand_rbar(rb, &frames)?);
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

/// Return `model` with its `RBE2`/`RBAR`/`RBE3` appended to `mpcs` (borrowed unchanged when
/// the model has no rigid elements) plus expansion warnings.
pub fn model_with_rigid_mpcs(
    model: &Model,
    strict_coord_singularity: bool,
) -> Result<(Cow<'_, Model>, Vec<String>), NastranError> {
    if model.rbe2s.is_empty() && model.rbars.is_empty() && model.rbe3s.is_empty() {
        return Ok((Cow::Borrowed(model), Vec::new()));
    }
    let (eqs, warnings) = expand_rigid_elements(model, strict_coord_singularity)?;
    let mut m = model.clone();
    m.mpcs.extend(eqs);
    m.rbe2s.clear();
    m.rbars.clear();
    m.rbe3s.clear();
    Ok((Cow::Owned(m), warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coord::{CoordCard, CoordKind};
    use crate::model::{Rbar, Rbe2, Rbe3, Rbe3Group};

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

    fn rbar(ga: u32, gb: u32, [cna, cnb, cma, cmb]: [&[u8]; 4]) -> Rbar {
        let mask = |c: &[u8]| c.iter().fold(0, |m, c| m | 1 << (c - 1));
        Rbar { eid: 30, ga, gb, cna: mask(cna), cnb: mask(cnb), cma: mask(cma), cmb: mask(cmb) }
    }

    #[test]
    fn rbar_is_satisfied_by_rigid_motion_for_any_split_of_the_independent_components() {
        let splits: [[&[u8]; 4]; 4] = [
            [&[1, 2, 3, 4, 5, 6], &[], &[], &[]],
            [&[], &[1, 2, 3, 4, 5, 6], &[], &[]],
            [&[1, 2, 3], &[4, 5, 6], &[], &[]],
            [&[1, 2, 3, 5], &[4, 6], &[], &[]],
        ];
        for split in splits {
            let mut m = rotated_model();
            m.rbars.push(rbar(2, 3, split));
            let (eqs, _) = expand_rigid_elements(&m, false).unwrap();
            assert_eq!(eqs.len(), 6);
            for eq in &eqs {
                let t = eq.terms[0];
                let independent = if t.gid == 2 { split[0] } else { split[1] };
                assert!(t.coeff == 1.0 && !independent.contains(&t.comp));
            }
            for (u0, w) in [([1.0, -2.0, 0.5], [0.0; 3]), ([0.2, 0.1, -0.4], [1.0, 2.0, -1.5])] {
                let u = rigid_field(&m, u0, w);
                for eq in &eqs {
                    assert!(apply_eq(eq, &u).abs() < 1e-11, "{split:?}");
                }
            }
        }
    }

    #[test]
    fn rbar_with_one_independent_end_is_an_rbe2() {
        for (cm, cmb) in [(vec![1, 2, 3, 4, 5, 6], vec![]), (vec![1, 3, 5], vec![1, 3, 5])] {
            let (mut a, mut b) = (rotated_model(), rotated_model());
            a.rbars.push(rbar(1, 5, [&[1, 2, 3, 4, 5, 6], &[], &[], &cmb]));
            b.rbe2s.push(Rbe2 { eid: 30, gn: 1, cm, gm: vec![5] });
            let (a, b) = (expand_rigid_elements(&a, false).unwrap().0, expand_rigid_elements(&b, false).unwrap().0);
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(&b) {
                assert_eq!((a.terms[0].gid, a.terms[0].comp), (b.terms[0].gid, b.terms[0].comp));
                let of = |e: &MpcEquation| -> HashMap<_, _> { e.terms.iter().map(|t| ((t.gid, t.comp), t.coeff)).collect() };
                let (a, b) = (of(a), of(b));
                for k in a.keys().chain(b.keys()) {
                    let c = |m: &HashMap<_, f64>| m.get(k).copied().unwrap_or(0.0);
                    assert!((c(&a) - c(&b)).abs() < 1e-12, "{k:?}");
                }
            }
        }
    }

    #[test]
    fn rbar_split_that_follows_from_the_length_and_units() {
        // Along X: transverse motion of both ends gives the rotation (v_b - v_a) / L.
        for length in [1e-3, 2.0, 1e4] {
            let mut m = Model::default();
            m.grids.push(1, [0.0; 3], 0, 0, &[]);
            m.grids.push(2, [length, 0.0, 0.0], 0, 0, &[]);
            m.rbars.push(rbar(1, 2, [&[1, 2, 3, 4], &[2, 3], &[6], &[]]));
            let (eqs, _) = expand_rigid_elements(&m, false).unwrap();
            assert_eq!(eqs.len(), 1);
            let mut got: Vec<_> = eqs[0].terms.iter().map(|t| (t.gid, t.comp, t.coeff * length)).collect();
            got.sort_by_key(|t| (t.0, t.1));
            let expected = [(1, 2, 1.0), (1, 6, length), (2, 2, -1.0)];
            assert_eq!(got.len(), 3);
            for (g, e) in got.iter().zip(expected) {
                assert!((g.0, g.1) == (e.0, e.1) && (g.2 / e.2 - 1.0).abs() < 1e-12, "{got:?}");
            }
        }
    }

    #[test]
    fn rbar_that_is_not_valid_is_rejected() {
        let all: &[u8] = &[1, 2, 3, 4, 5, 6];
        let cases: [(u32, u32, [&[u8]; 4], &str); 6] = [
            (1, 1, [all, &[], &[], &[]], "same grid"),
            (1, 99, [all, &[], &[], &[]], "undefined GRID 99"),
            (1, 2, [&[1, 2, 3], &[], &[], &[]], "not 3"),
            (1, 2, [all, &[1], &[], &[]], "not 7"),
            (1, 2, [all, &[], &[1], &[]], "both independent and dependent"),
            // Both ends hold the motion along the bar, and nothing holds the rotation about it.
            (1, 2, [&[1, 2, 3], &[1, 2, 3], &[], &[]], "every rigid body motion"),
        ];
        for (ga, gb, split, what) in cases {
            let mut m = Model::default();
            m.grids.push(1, [0.0; 3], 0, 0, &[]);
            m.grids.push(2, [0.3, 0.4, 0.5], 0, 0, &[]);
            m.rbars.push(rbar(ga, gb, split));
            let e = expand_rigid_elements(&m, false).unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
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
