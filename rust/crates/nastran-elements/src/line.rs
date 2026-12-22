//! Phase 3 1D & scalar elements: `CROD`/`CONROD`, `CELAS1`/`CELAS2`, `CBUSH`, `CBEAM`.
//!
//! All kernels build element matrices in an element-local frame, then map them to the
//! grids' displacement (`CD`) frames with one block transformation
//! `T = blkdiag(R) * L(offset) * blkdiag(T_cd)` so rigid offsets (`CBEAM` `WA`/`WB`,
//! `CBUSH` spring location) preserve exact rigid-body invariance.

use nastran_core::{
    CBar, CBeam, CBush, CElas, CRod, GIdx, Mat1, NastranError, Orient, PBar, PBeam, PBush, PRod,
    ResolvedGeometry, USetTable,
};

use crate::cbar::{Mat12, cbar_local_mass, cbar_local_stiffness};
use crate::util::{
    DMat, M3, NodeBlock, add3, build_transform, condensation_transform, frame_from_axis_and_vector,
    grid_info, mat3_vec, norm3, rigid_link6, sub3,
};

/// Element matrices in global (`CD`-frame) DOFs.
#[derive(Clone, Debug)]
pub struct ElemMatrices {
    pub dofs: Vec<GIdx>,
    pub k: Option<DMat>,
    pub m: Option<DMat>,
}

fn dof(uset: &USetTable, id: u32, comp: u8) -> Result<GIdx, NastranError> {
    uset.resolve_dof(id, comp, "EMG")
}

fn grid_dofs6(uset: &USetTable, gid: u32, out: &mut Vec<GIdx>) -> Result<(), NastranError> {
    for c in 1u8..=6 {
        out.push(dof(uset, gid, c)?);
    }
    Ok(())
}

/// Any unit vector not parallel to `ex` (used where the cross-section orientation is irrelevant).
fn any_perpendicular_hint(ex: [f64; 3]) -> [f64; 3] {
    let a = [ex[0].abs(), ex[1].abs(), ex[2].abs()];
    if a[0] <= a[1] && a[0] <= a[2] {
        [1.0, 0.0, 0.0]
    } else if a[1] <= a[2] {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    }
}

// ============================================================================
// CROD / CONROD
// ============================================================================

struct RodSetup {
    dofs: Vec<GIdx>,
    t: DMat,
    k_loc: DMat,
    m_loc: DMat,
}

fn rod_setup(
    rod: &CRod,
    sec: &PRod,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<RodSetup, NastranError> {
    let (_, xa, ta) = grid_info(geom, rod.ga, "CROD", rod.eid)?;
    let (_, xb, tb) = grid_info(geom, rod.gb, "CROD", rod.eid)?;
    let d = sub3(xb, xa);
    let ex_hint = if norm3(d) > 0.0 { d } else { [1.0, 0.0, 0.0] };
    let (l, r) = frame_from_axis_and_vector("CROD", rod.eid, d, any_perpendicular_hint(ex_hint))?;
    let g = mat.shear_modulus()?;
    let mut k = DMat::zeros(12, 12);
    let ea = mat.e * sec.area / l;
    let gj = g * sec.j / l;
    for (i, j, v) in [(0, 0, ea), (6, 6, ea), (0, 6, -ea), (6, 0, -ea), (3, 3, gj), (9, 9, gj), (3, 9, -gj), (9, 3, -gj)] {
        k.set(i, j, v);
    }
    let mass = (mat.rho * sec.area + sec.nsm) * l;
    let mut m = DMat::zeros(12, 12);
    for dir in 0..3 {
        if coupmass > 0 {
            m.set(dir, dir, mass / 3.0);
            m.set(6 + dir, 6 + dir, mass / 3.0);
            m.set(dir, 6 + dir, mass / 6.0);
            m.set(6 + dir, dir, mass / 6.0);
        } else {
            m.set(dir, dir, 0.5 * mass);
            m.set(6 + dir, 6 + dir, 0.5 * mass);
        }
    }
    let t = build_transform(&[
        NodeBlock::Grid6 { r, w: [0.0; 3], t_cd: ta },
        NodeBlock::Grid6 { r, w: [0.0; 3], t_cd: tb },
    ]);
    let mut dofs = Vec::with_capacity(12);
    grid_dofs6(uset, rod.ga, &mut dofs)?;
    grid_dofs6(uset, rod.gb, &mut dofs)?;
    Ok(RodSetup { dofs, t, k_loc: k, m_loc: m })
}

pub fn crod_matrices(
    rod: &CRod,
    sec: &PRod,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<ElemMatrices, NastranError> {
    let s = rod_setup(rod, sec, mat, geom, uset, coupmass)?;
    Ok(ElemMatrices { k: Some(s.k_loc.congruence(&s.t)), m: Some(s.m_loc.congruence(&s.t)), dofs: s.dofs })
}

/// `[axial force (tension +), torque]` from element displacements in `CD` frames.
pub fn crod_forces(
    rod: &CRod,
    sec: &PRod,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_e: &[f64],
) -> Result<Vec<f64>, NastranError> {
    let s = rod_setup(rod, sec, mat, geom, uset, -1)?;
    let f = s.k_loc.matvec(&s.t.matvec(u_e));
    Ok(vec![f[6], f[9]])
}

// ============================================================================
// CELAS1 / CELAS2
// ============================================================================

pub fn celas_matrices(el: &CElas, k: f64, uset: &USetTable) -> Result<ElemMatrices, NastranError> {
    let d1 = dof(uset, el.g1, el.c1)?;
    match el.g2 {
        Some(g2) => {
            let d2 = dof(uset, g2, el.c2)?;
            if d1 == d2 {
                return Err(NastranError::fatal_2101(
                    "EMG",
                    format!("CELAS {} connects a DOF to itself.", el.eid),
                ));
            }
            Ok(ElemMatrices {
                dofs: vec![d1, d2],
                k: Some(DMat { rows: 2, cols: 2, data: vec![k, -k, -k, k] }),
                m: None,
            })
        }
        None => Ok(ElemMatrices { dofs: vec![d1], k: Some(DMat { rows: 1, cols: 1, data: vec![k] }), m: None }),
    }
}

/// Spring force `k (u1 - u2)`.
pub fn celas_force(k: f64, u_e: &[f64]) -> Vec<f64> {
    let u2 = if u_e.len() > 1 { u_e[1] } else { 0.0 };
    vec![k * (u_e[0] - u2)]
}

// ============================================================================
// CBUSH
// ============================================================================

struct BushSetup {
    dofs: Vec<GIdx>,
    t: DMat,
    k_loc: DMat,
    grounded: bool,
}

fn bush_setup(
    el: &CBush,
    prop: &PBush,
    geom: &ResolvedGeometry,
    uset: &USetTable,
) -> Result<BushSetup, NastranError> {
    let (_, xa, ta) = grid_info(geom, el.ga, "CBUSH", el.eid)?;
    let xb_info = match el.gb {
        Some(gb) => Some(grid_info(geom, gb, "CBUSH", el.eid)?),
        None => None,
    };
    let xb = xb_info.map(|(_, x, _)| x).unwrap_or(xa);
    let d = sub3(xb, xa);
    let len = norm3(d);
    let r: M3 = if let Some(cid) = el.cid {
        let (t, _) = geom.coord_table.displacement_frame(el.ga, cid, xa, false)?;
        // u_basic = T u_cid  =>  local axes (rows) = columns of T
        let mut rr = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rr[i][j] = t[j][i];
            }
        }
        rr
    } else {
        match el.orient {
            Orient::Vector(v) if len > 0.0 => frame_from_axis_and_vector("CBUSH", el.eid, d, v)?.1,
            _ if len == 0.0 => crate::util::EYE,
            _ => {
                return Err(NastranError::fatal_2101(
                    "EMG",
                    format!("CBUSH {} with non-coincident grids needs an orientation vector, G0 or CID.", el.eid),
                ));
            }
        }
    };
    let s = if el.s.is_finite() { el.s } else { 0.5 };
    let p = match el.offset {
        Some((ocid, x)) => {
            let (t, _) = geom.coord_table.displacement_frame(el.ga, ocid, xa, false)?;
            add3(xa, mat3_vec(&t, x))
        }
        None => add3(xa, crate::util::scale3(d, s)),
    };
    let kd = prop.k;
    let mut dofs = Vec::with_capacity(12);
    grid_dofs6(uset, el.ga, &mut dofs)?;
    let (t, k_loc, grounded) = if let Some((_, xb, tb)) = xb_info {
        grid_dofs6(uset, el.gb.unwrap(), &mut dofs)?;
        let t = build_transform(&[
            NodeBlock::Grid6 { r, w: sub3(p, xa), t_cd: ta },
            NodeBlock::Grid6 { r, w: sub3(p, xb), t_cd: tb },
        ]);
        let mut k = DMat::zeros(12, 12);
        for i in 0..6 {
            k.set(i, i, kd[i]);
            k.set(6 + i, 6 + i, kd[i]);
            k.set(i, 6 + i, -kd[i]);
            k.set(6 + i, i, -kd[i]);
        }
        (t, k, false)
    } else {
        let t = build_transform(&[NodeBlock::Grid6 { r, w: sub3(p, xa), t_cd: ta }]);
        let mut k = DMat::zeros(6, 6);
        for i in 0..6 {
            k.set(i, i, kd[i]);
        }
        (t, k, true)
    };
    Ok(BushSetup { dofs, t, k_loc, grounded })
}

pub fn cbush_matrices(
    el: &CBush,
    prop: &PBush,
    geom: &ResolvedGeometry,
    uset: &USetTable,
) -> Result<ElemMatrices, NastranError> {
    let s = bush_setup(el, prop, geom, uset)?;
    // PBUSH M: translational mass at the grids, half to each (all to GA when grounded).
    let m = (prop.m != 0.0).then(|| {
        let n = s.dofs.len();
        let per_grid = prop.m / (n / 6) as f64;
        let mut m = DMat::zeros(n, n);
        for i in (0..n).filter(|i| i % 6 < 3) {
            m.set(i, i, per_grid);
        }
        m
    });
    Ok(ElemMatrices { k: Some(s.k_loc.congruence(&s.t)), m, dofs: s.dofs })
}

/// Element-frame spring forces/moments `K_i (d_B - d_A)_i` (grounded: `-K_i d_A`).
pub fn cbush_forces(
    el: &CBush,
    prop: &PBush,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_e: &[f64],
) -> Result<Vec<f64>, NastranError> {
    let s = bush_setup(el, prop, geom, uset)?;
    let ul = s.t.matvec(u_e);
    Ok((0..6)
        .map(|i| if s.grounded { -prop.k[i] * ul[i] } else { prop.k[i] * (ul[6 + i] - ul[i]) })
        .collect())
}

// ============================================================================
// CBEAM
// ============================================================================

struct BeamSetup {
    dofs: Vec<GIdx>,
    /// `u_local = t * u_cd` (12 or 14 local DOFs).
    t: DMat,
    /// Local stiffness after neutral-axis offsets & pin-flag condensation.
    k_loc: DMat,
    m_loc: DMat,
}

/// 6x6 local rigid link as a block-diagonal `n x n` DMat over both ends.
fn local_offset_transform(n: usize, off: [f64; 3]) -> DMat {
    let mut t = DMat::identity(n);
    let l = rigid_link6(off);
    for node in 0..2 {
        let o = node * 6;
        for i in 0..6 {
            for j in 0..6 {
                t.set(o + i, o + j, l[i][j]);
            }
        }
    }
    t
}

/// `card` is `CBEAM`, or `CBAR` for a bar with pin flags or offsets (see [`bar_as_beam`]).
/// They differ in one respect: a lumped `CBAR` mass has no torsional inertia.
#[allow(clippy::too_many_arguments)]
fn beam_setup(
    card: &str,
    el: &CBeam,
    p: &PBeam,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<BeamSetup, NastranError> {
    let (_, xa, ta) = grid_info(geom, el.ga, card, el.eid)?;
    let (_, xb, tb) = grid_info(geom, el.gb, card, el.eid)?;
    let wa = mat3_vec(&ta, el.wa);
    let wb = mat3_vec(&tb, el.wb);
    let pa = add3(xa, wa);
    let pb = add3(xb, wb);
    let (l, r) = frame_from_axis_and_vector(card, el.eid, sub3(pb, pa), el.v)?;
    let g = mat.shear_modulus()?;

    let n_off = [0.0, p.n1, p.n2];
    let m_off = [0.0, p.m1, p.m2];

    let warping = match (el.sa, el.sb) {
        (Some(_), Some(_)) => true,
        (None, None) => false,
        _ => {
            return Err(NastranError::fatal_2101(
                "EMG",
                format!("CBEAM {}: warping SPOINTs SA and SB must both be given.", el.eid),
            ));
        }
    };
    let n = if warping { 14 } else { 12 };

    // Axial + bending (torsion excluded) about the neutral axis, Timoshenko via K1/K2.
    let shear = |k: f64| if k > 0.0 { Some(k) } else { None };
    let pbar = PBar {
        pid: p.pid,
        mid: p.mid,
        area: p.area,
        iz: p.i1,
        iy: p.i2,
        i12: p.i12,
        k1: shear(p.k1),
        k2: shear(p.k2),
        ..Default::default()
    };
    let k_ab12 = cbar_local_stiffness(mat.e, g, &pbar, l)?;
    let mut k_ab = DMat::zeros(n, n);
    for i in 0..12 {
        for j in 0..12 {
            k_ab.set(i, j, k_ab12[i][j]);
        }
    }
    // Neutral-axis offset: the axial force and the bending moments act at (N1, N2), but the
    // transverse shear acts through the shear center. So only the axial displacement couples,
    // `u_na = u + N2 theta_y - N1 theta_z`. (The mass offset below is a full rigid link.)
    let mut t_n = DMat::identity(n);
    for o in [0, 6] {
        t_n.set(o, o + 4, p.n2);
        t_n.set(o, o + 5, -p.n1);
    }
    let mut k_loc = k_ab.congruence(&t_n);

    // Torsion about the shear center (Saint-Venant + optional Vlasov warping).
    if warping {
        let ecw = mat.e * p.cw / (l * l * l);
        let gj = g * p.j / (30.0 * l);
        let idx = [3usize, 12, 9, 13];
        let kw = [
            [12.0, 6.0 * l, -12.0, 6.0 * l],
            [6.0 * l, 4.0 * l * l, -6.0 * l, 2.0 * l * l],
            [-12.0, -6.0 * l, 12.0, -6.0 * l],
            [6.0 * l, 2.0 * l * l, -6.0 * l, 4.0 * l * l],
        ];
        let kg = [
            [36.0, 3.0 * l, -36.0, 3.0 * l],
            [3.0 * l, 4.0 * l * l, -3.0 * l, -l * l],
            [-36.0, -3.0 * l, 36.0, -3.0 * l],
            [3.0 * l, -l * l, -3.0 * l, 4.0 * l * l],
        ];
        for a in 0..4 {
            for b in 0..4 {
                k_loc.add(idx[a], idx[b], ecw * kw[a][b] + gj * kg[a][b]);
            }
        }
    } else {
        let gj = g * p.j / l;
        k_loc.add(3, 3, gj);
        k_loc.add(9, 9, gj);
        k_loc.add(3, 9, -gj);
        k_loc.add(9, 3, -gj);
    }

    // Mass: structural at the neutral axis, NSM at its CG offset.
    let mut m_loc = DMat::zeros(n, n);
    let mu_s = mat.rho * p.area;
    let polar_s = mat.rho * (p.i1 + p.i2);
    let add_offset_mass = |m_loc: &mut DMat, mu: f64, polar: f64, off: [f64; 3]| {
        if mu == 0.0 && polar == 0.0 {
            return;
        }
        let mut mm = DMat::zeros(n, n);
        if coupmass > 0 {
            let pb = PBar { area: mu, ..Default::default() };
            let mc = cbar_local_mass(1.0, &pb, l, 1);
            for i in 0..12 {
                for j in 0..12 {
                    mm.set(i, j, mc[i][j]);
                }
            }
            let jm = polar * l / 6.0;
            mm.set(3, 3, 2.0 * jm);
            mm.set(9, 9, 2.0 * jm);
            mm.set(3, 9, jm);
            mm.set(9, 3, jm);
        } else {
            let half = 0.5 * mu * l;
            for node in 0..2 {
                let o = node * 6;
                for d in 0..3 {
                    mm.set(o + d, o + d, half);
                }
                if card == "CBEAM" {
                    mm.set(o + 3, o + 3, 0.5 * polar * l);
                }
            }
        }
        let tt = local_offset_transform(n, off);
        let mo = mm.congruence(&tt);
        for (a, b) in m_loc.data.iter_mut().zip(&mo.data) {
            *a += b;
        }
    };
    add_offset_mass(&mut m_loc, mu_s, polar_s, n_off);
    add_offset_mass(&mut m_loc, p.nsm, p.nsi, m_off);
    if warping && coupmass > 0 {
        // Replace the linear torsional inertia by the Hermite-consistent one so mass and
        // stiffness share the cubic twist interpolation on [theta_A, theta'_A, theta_B, theta'_B].
        let ip = (polar_s + p.nsi) * l / 420.0;
        let idx = [3usize, 12, 9, 13];
        let mh = [
            [156.0, 22.0 * l, 54.0, -13.0 * l],
            [22.0 * l, 4.0 * l * l, 13.0 * l, -3.0 * l * l],
            [54.0, 13.0 * l, 156.0, -22.0 * l],
            [-13.0 * l, -3.0 * l * l, -22.0 * l, 4.0 * l * l],
        ];
        let jm = (polar_s + p.nsi) * l / 6.0;
        m_loc.add(3, 3, -2.0 * jm);
        m_loc.add(9, 9, -2.0 * jm);
        m_loc.add(3, 9, -jm);
        m_loc.add(9, 3, -jm);
        for a in 0..4 {
            for b in 0..4 {
                m_loc.add(idx[a], idx[b], ip * mh[a][b]);
            }
        }
    }

    // Pin flags: condense released element-frame components at each end.
    let mut drop = Vec::new();
    for c in 0..6 {
        if el.pa & (1 << c) != 0 {
            drop.push(c);
        }
        if el.pb & (1 << c) != 0 {
            drop.push(6 + c);
        }
    }
    // Releasing a component without stiffness (e.g. torsion with J = 0) changes nothing.
    drop.retain(|&i| (0..n).any(|j| k_loc.at(i, j) != 0.0));
    if !drop.is_empty() {
        drop.sort_unstable();
        let keep: Vec<usize> = (0..n).filter(|i| !drop.contains(i)).collect();
        let tc = condensation_transform(&k_loc, &keep, &drop).ok_or_else(|| {
            NastranError::fatal_2101(
                "EMG",
                format!("{card} {}: pin flags PA/PB release a mechanism (singular released block).", el.eid),
            )
        })?;
        let mut sel = DMat::zeros(keep.len(), n);
        for (a, &i) in keep.iter().enumerate() {
            sel.set(a, i, 1.0);
        }
        let pmat = tc.matmul(&sel);
        k_loc = k_loc.congruence(&pmat);
        m_loc = m_loc.congruence(&pmat);
    }

    let mut blocks = vec![
        NodeBlock::Grid6 { r, w: wa, t_cd: ta },
        NodeBlock::Grid6 { r, w: wb, t_cd: tb },
    ];
    let mut dofs = Vec::with_capacity(n);
    grid_dofs6(uset, el.ga, &mut dofs)?;
    grid_dofs6(uset, el.gb, &mut dofs)?;
    if warping {
        blocks.push(NodeBlock::Scalar);
        blocks.push(NodeBlock::Scalar);
        let sa = el.sa.unwrap();
        let sb = el.sb.unwrap();
        for sp in [sa, sb] {
            let g = dof(uset, sp, 0)?;
            if !uset.masks[g.as_usize()].contains(nastran_core::USetMask::SPOINT) {
                return Err(NastranError::fatal_2101(
                    "EMG",
                    format!("CBEAM {}: warping point {sp} must be an SPOINT.", el.eid),
                ));
            }
            dofs.push(g);
        }
    }
    let t = build_transform(&blocks);
    Ok(BeamSetup { dofs, t, k_loc, m_loc })
}

pub fn cbeam_matrices(
    el: &CBeam,
    p: &PBeam,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<ElemMatrices, NastranError> {
    let s = beam_setup("CBEAM", el, p, mat, geom, uset, coupmass)?;
    Ok(ElemMatrices { k: Some(s.k_loc.congruence(&s.t)), m: Some(s.m_loc.congruence(&s.t)), dofs: s.dofs })
}

/// Local end forces `f = k_loc * u_loc` (12, or 14 with warping bimoments).
pub fn cbeam_forces(
    el: &CBeam,
    p: &PBeam,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_e: &[f64],
) -> Result<Vec<f64>, NastranError> {
    let s = beam_setup("CBEAM", el, p, mat, geom, uset, -1)?;
    Ok(s.k_loc.matvec(&s.t.matvec(u_e)))
}

/// Express a `CBAR`/`PBAR` pair as the equivalent `CBEAM`/`PBEAM` (no shear center, neutral
/// axis or NSM offsets; blank `K1`/`K2` = rigid in shear).
fn bar_as_beam(bar: &CBar, p: &PBar) -> (CBeam, PBeam) {
    let beam = CBeam {
        eid: bar.eid,
        pid: bar.pid,
        ga: bar.ga,
        gb: bar.gb,
        v: bar.v,
        pa: bar.pa,
        pb: bar.pb,
        wa: bar.wa,
        wb: bar.wb,
        sa: None,
        sb: None,
    };
    let sec = PBeam {
        i12: p.i12,
        nsm: p.nsm,
        k1: p.k1.unwrap_or(0.0),
        k2: p.k2.unwrap_or(0.0),
        ..PBeam::simple(p.pid, p.mid, p.area, p.iz, p.iy, p.j)
    };
    (beam, sec)
}

/// `CBAR` matrices with pin flags and/or offsets.
pub(crate) fn bar_matrices_general(
    bar: &CBar,
    prop: &PBar,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    coupmass: i32,
) -> Result<([GIdx; 12], Mat12, Mat12), NastranError> {
    let (el, p) = bar_as_beam(bar, prop);
    let s = beam_setup("CBAR", &el, &p, mat, geom, uset, coupmass)?;
    let fixed = |a: DMat| -> Mat12 { std::array::from_fn(|i| std::array::from_fn(|j| a.at(i, j))) };
    let dofs = std::array::from_fn(|i| s.dofs[i]);
    Ok((dofs, fixed(s.k_loc.congruence(&s.t)), fixed(s.m_loc.congruence(&s.t))))
}

/// `CBAR` local end forces with pin flags and/or offsets.
pub(crate) fn bar_forces_general(
    bar: &CBar,
    prop: &PBar,
    mat: &Mat1,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_e: &[f64; 12],
) -> Result<[f64; 12], NastranError> {
    let (el, p) = bar_as_beam(bar, prop);
    let s = beam_setup("CBAR", &el, &p, mat, geom, uset, -1)?;
    let f = s.k_loc.matvec(&s.t.matvec(u_e));
    Ok(std::array::from_fn(|i| f[i]))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::util::rigid_body_residuals;
    use nastran_core::{Model, build_geometry_and_uset};

    pub fn two_grid_model(xa: [f64; 3], xb: [f64; 3], spoints: &[u32]) -> (ResolvedGeometry, USetTable) {
        let mut m = Model::default();
        m.grids.push(1, xa, 0, 0, &[]);
        m.grids.push(2, xb, 0, 0, &[]);
        m.spoint_ids.extend_from_slice(spoints);
        build_geometry_and_uset(&m, false).unwrap()
    }

    fn mat() -> Mat1 {
        Mat1 { mid: 1, e: 2.0e11, nu: 0.3, rho: 7800.0, ..Default::default() }
    }

    #[test]
    fn crod_and_cbush_have_zero_rigid_body_energy() {
        let xa = [0.1, 0.2, 0.3];
        let xb = [1.3, -0.4, 0.9];
        let (geom, uset) = two_grid_model(xa, xb, &[]);
        let rod = CRod { eid: 1, ga: 1, gb: 2, pid: Some(1), inline: None };
        let sec = PRod { pid: 1, mid: 1, area: 1e-3, j: 2e-7, nsm: 0.1 };
        let em = crod_matrices(&rod, &sec, &mat(), &geom, &uset, 1).unwrap();
        let res = rigid_body_residuals(em.k.as_ref().unwrap(), &[(xa, 6), (xb, 6)]);
        assert!(res.iter().all(|&r| r < 1e-12), "CROD RB residuals {res:?}");

        let bush = CBush { eid: 2, pid: 1, ga: 1, gb: Some(2), orient: Orient::Vector([0.0, 0.0, 1.0]), cid: None, s: 0.3, ..Default::default() };
        let pb = PBush { pid: 1, k: [1e6, 2e6, 3e6, 4e3, 5e3, 6e3], ..Default::default() };
        let em = cbush_matrices(&bush, &pb, &geom, &uset).unwrap();
        let res = rigid_body_residuals(em.k.as_ref().unwrap(), &[(xa, 6), (xb, 6)]);
        assert!(res.iter().all(|&r| r < 1e-12), "CBUSH RB residuals {res:?}");
    }

    #[test]
    fn cbeam_offsets_pins_warping_preserve_rigid_body_modes() {
        let xa = [0.0, 0.0, 0.0];
        let xb = [1.2, 0.3, -0.2];
        let (geom, uset) = two_grid_model(xa, xb, &[101, 102]);
        let mut p = PBeam::simple(1, 1, 2e-3, 3e-6, 1e-6, 5e-7);
        p.i12 = 4e-7;
        p.k1 = 0.8;
        p.k2 = 0.7;
        p.cw = 1e-9;
        p.n1 = 0.01;
        p.n2 = -0.02;
        p.m1 = 0.03;
        p.m2 = 0.01;
        p.nsm = 1.5;
        p.nsi = 0.01;
        let el = CBeam {
            eid: 7,
            pid: 1,
            ga: 1,
            gb: 2,
            v: [0.0, 0.0, 1.0],
            pa: 0b000_110 << 3, // release R2? bits: comps 5,6 at A
            pb: 0,
            wa: [0.05, 0.0, 0.02],
            wb: [0.0, -0.03, 0.01],
            sa: Some(101),
            sb: Some(102),
        };
        for coup in [-1, 1] {
            let em = cbeam_matrices(&el, &p, &mat(), &geom, &uset, coup).unwrap();
            let k = em.k.as_ref().unwrap();
            assert_eq!(k.rows, 14);
            let res = rigid_body_residuals(k, &[(xa, 6), (xb, 6), (xa, 1), (xb, 1)]);
            assert!(res.iter().all(|&r| r < 1e-12), "CBEAM RB residuals {res:?}");
            let m = em.m.as_ref().unwrap();
            for i in 0..14 {
                for j in 0..14 {
                    assert!((k.at(i, j) - k.at(j, i)).abs() <= 1e-9 * k.at(i, j).abs().max(1.0));
                    assert!((m.at(i, j) - m.at(j, i)).abs() <= 1e-12 * m.at(i, j).abs().max(1.0));
                }
            }
            // Total translational mass = (rho A + nsm) L on every axis (rigid translation).
            let l = norm3(sub3(add3(xb, el.wb), add3(xa, el.wa)));
            let mtot = (7800.0 * p.area + p.nsm) * l;
            let mut phi = vec![0.0; 14];
            phi[0] = 1.0;
            phi[6] = 1.0;
            let mp = m.matvec(&phi);
            let mm: f64 = phi.iter().zip(&mp).map(|(a, b)| a * b).sum();
            assert!((mm - mtot).abs() < 1e-10 * mtot, "beam mass {mm} vs {mtot}");
        }
    }

    #[test]
    fn cbeam_without_offsets_matches_cbar_and_pin_releases_moment() {
        let xa = [0.0, 0.0, 0.0];
        let xb = [2.0, 0.0, 0.0];
        let (geom, uset) = two_grid_model(xa, xb, &[]);
        let p = PBeam::simple(1, 1, 1e-3, 2e-6, 1e-6, 3e-7);
        let el = CBeam { eid: 1, pid: 1, ga: 1, gb: 2, v: [0.0, 1.0, 0.0], pa: 0, pb: 0, wa: [0.0; 3], wb: [0.0; 3], sa: None, sb: None };
        let k = cbeam_matrices(&el, &p, &mat(), &geom, &uset, -1).unwrap().k.unwrap();
        let pbar = PBar { pid: 1, mid: 1, area: 1e-3, iz: 2e-6, iy: 1e-6, j: 3e-7, k1: None, k2: None, ..Default::default() };
        let kb = cbar_local_stiffness(2e11, 2e11 / 2.6, &pbar, 2.0).unwrap();
        for i in 0..12 {
            for j in 0..12 {
                assert!((k.at(i, j) - kb[i][j]).abs() <= 1e-9 * kb[i][j].abs().max(1.0));
            }
        }
        // Pin R3 at end B -> propped-cantilever transverse stiffness 3EI/L^3
        let el_pin = CBeam { pb: 1 << 5, ..el };
        let kp = cbeam_matrices(&el_pin, &p, &mat(), &geom, &uset, -1).unwrap().k.unwrap();
        assert!(kp.at(11, 11).abs() < 1e-6);
        let k_tip = kp.at(7, 7); // A clamped, R3 released at B
        let expect = 3.0 * 2e11 * 2e-6 / 8.0;
        assert!((k_tip - expect).abs() < 1e-9 * expect);
    }
}
