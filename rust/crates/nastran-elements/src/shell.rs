//! Flat shell elements: `CQUAD4` (MITC4) and `CTRIA3` (MITC3), both with Hughes–Brezzi
//! drilling stiffness, `PSHELL` / `PCOMP` sections, `ZOFFS` offsets and fiber/ply
//! stress recovery.
//!
//! # Kinematics & conventions
//! Element-local DOFs per node are `[u, v, w, theta_x, theta_y, theta_z]`. Through-thickness
//! displacement is `u(z) = u + z*beta_x`, `v(z) = v + z*beta_y` with `beta_x = theta_y`,
//! `beta_y = -theta_x`, where `z` is measured from the **reference plane** (the plane of the
//! grid points). Membrane strains `eps` live on the reference plane, curvatures are
//! `kappa = [beta_x,x, beta_y,y, beta_x,y + beta_y,x]`.
//!
//! # Offset order (warping vs. `ZOFFS`)
//! 1. Warping: a non-planar `CQUAD4` is projected onto its mean plane; each grid is joined to
//!    its projected node by a rigid link `w_i = -h_i n` (exact rigid-body invariance).
//! 2. `ZOFFS`: the mid-surface lies at `z0 = ZOFFS` along `+n` from the (projected) reference
//!    plane; section matrices are transported to the reference plane:
//!    `B' = B + z0 A`, `D' = D + 2 z0 B + z0^2 A` (with `z0` the mid-surface position; the
//!    implementation plan writes the same transform with `z0` measured from mid-surface to
//!    reference plane, i.e. opposite sign).
//!
//! # Membrane
//! `CQUAD4` adds four incompatible modes (Taylor-Beresford-Wilson QM6) to the bilinear
//! membrane field and condenses them at element level. Without them, a mesh one element deep is
//! many times too stiff in in-plane bending. `CTRIA3` is a constant-strain triangle and stays
//! too stiff in that case.
//!
//! # Bending
//! `CQUAD4` adds the same four modes to the curvatures, coupled to the membrane ones through `B`.
//! Without them, nothing relieves the curvature across the bending direction where the moment
//! varies along an element. MSC results agree with this (`docs/msc_sol103_comparison.md`).
//!
//! # Mass policy
//! Lumped (`COUPMASS <= 0`): translational mass `(rho t + NSM) * int N_i dA` per grid,
//! placed at the mass centroid of the section (`ZOFFS`, or `PCOMP` `Z0`), without the rotary
//! inertia of the section itself. Consistent (`COUPMASS > 0`): `int N_i N_j` with the
//! through-thickness moments `mu0, mu1, mu2` about the reference plane, so `ZOFFS` and
//! unsymmetric laminates couple translations and rotations exactly.
//!
//! # Transverse shear
//! `PCOMP` takes the shear stress through the plies from equilibrium, and the stiffness from its
//! energy: see [`laminate_shear`]. Plies carry shear in series, so a soft core governs.
//!
//! `CQUAD4` adds MacNeal's residual bending flexibility in series with that stiffness: a bilinear
//! element cannot bend with a curvature that varies along it, and is up to 4/3 too stiff in a mesh
//! one element deep. It acts on the average shear of each direction. The difference between
//! opposite edges, which carries twist, gets a small share ([`TWIST_SHARE`]). See
//! `q4_shear_stiffness`.
//!
//! `PSHELL` with blank `MID3` (and `PCOMP` with any ply lacking `G1Z`/`G2Z`, or of `MAT2`) is rigid in
//! transverse shear (Kirchhoff limit). A very large penalty would lock `CTRIA3` and amplify
//! round-off, so a small shear flexibility is left:
//! - `CQUAD4`: the residual bending flexibility alone.
//! - `CTRIA3`: `kappa G t^3 / (alpha h^2)`, the thin limit of the Lyly-Stenberg stabilization
//!   used with a finite shear material.
//!
//! Both vanish with mesh refinement: as `h^2` inside the plate, as `h` in the narrow layer along
//! free and soft simply supported edges that carries the twisting moment. `D` is taken about the neutral plane.

use nastran_core::{
    CQuad4, CTria3, CornerThickness, GIdx, Model, ModelParams, NastranError, PComp, PShell, ResolvedGeometry, ShellOrient,
    USetTable,
};

use crate::line::ElemMatrices;
use crate::util::{
    DMat, M3, NodeBlock, build_transform, cross3, dot3, grid_info, lu_solve, norm3, q_iso, scale3, sub3,
    is_positive_definite, triangle_rule,
};

type Q3 = [[f64; 3]; 3];
type G2 = [[f64; 2]; 2];

/// Lyly–Stenberg stabilization coefficient for `CTRIA3` transverse shear.
pub const MITC3_STENBERG_ALPHA: f64 = 0.1;

/// `kappa G t^3 / D = 5 (1 - nu)` at `nu = 0.3`: turns the stabilized shear stiffness of a
/// thin `CTRIA3`, `kappa G t^3 / (alpha h^2)`, into a multiple of `D` when `G` is infinite.
const RIGID_SHEAR_T3: f64 = 3.5;

/// Share of the residual bending flexibility of a `CQUAD4` that acts in twist. Fitted: it brings the
/// MSC decks in `docs/msc_sol103_comparison.md` closest, over a range of 0 to 0.04.
const TWIST_SHARE: f64 = 0.025;

#[derive(Copy, Clone, Debug)]
struct ShellMat {
    q: Q3,
    /// `[[G1z, 0], [0, G2z]]` in material axes, `None` = rigid in shear.
    gs: Option<G2>,
    rho: f64,
}

fn shell_mat(model: &Model, mid: u32, pid: u32) -> Result<ShellMat, NastranError> {
    if let Some(m) = model.materials.get(&mid) {
        let g = m.shear_modulus()?;
        return Ok(ShellMat { q: q_iso(m.e, m.nu), gs: Some([[g, 0.0], [0.0, g]]), rho: m.rho });
    }
    if let Some(m) = model.mat8s.get(&mid) {
        if m.e1 <= 0.0 || m.e2 <= 0.0 {
            return Err(NastranError::fatal_2101("EMG", format!("MAT8 {mid}: E1, E2 must be > 0.")));
        }
        let nu21 = m.nu12 * m.e2 / m.e1;
        let den = 1.0 - m.nu12 * nu21;
        if den <= 0.0 {
            return Err(NastranError::fatal_2101("EMG", format!("MAT8 {mid}: 1 - nu12*nu21 must be > 0.")));
        }
        let q = [
            [m.e1 / den, m.nu12 * m.e2 / den, 0.0],
            [m.nu12 * m.e2 / den, m.e2 / den, 0.0],
            [0.0, 0.0, m.g12],
        ];
        let gs = match (m.g1z, m.g2z) {
            (Some(a), Some(b)) if a > 0.0 && b > 0.0 => Some([[a, 0.0], [0.0, b]]),
            _ => None,
        };
        return Ok(ShellMat { q, gs, rho: m.rho });
    }
    if let Some(m) = model.mat2s.get(&mid) {
        let q = m.matrix();
        // Zero stiffness in some directions is fine, as of stiffeners smeared over a plate.
        let (values, _) = nastran_core::dense::sym_eig_jacobi(&q.concat(), 3);
        if !(values[2] > 0.0 && values[0] >= -1e-9 * values[2]) {
            return Err(NastranError::fatal_2101(
                "EMG",
                format!("MAT2 {mid}: its matrix has a negative stiffness in some direction, or is zero."),
            ));
        }
        // It says nothing about transverse shear, so a ply of it is rigid there.
        return Ok(ShellMat { q, gs: None, rho: m.rho });
    }
    Err(NastranError::fatal_2101(
        "EMG",
        format!("Shell property {pid} references undefined material {mid} (MAT1/MAT2/MAT8)."),
    ))
}

/// Transverse shear moduli of the `MID3` of a `PSHELL`, `None` = rigid in shear. Of a `MAT2`, they are
/// `G11`, `G12` and `G22`.
fn shear_mat(model: &Model, mid: u32, pid: u32) -> Result<Option<G2>, NastranError> {
    let Some(m) = model.mat2s.get(&mid) else { return Ok(shell_mat(model, mid, pid)?.gs) };
    let [g11, g12, g13, g22, g23, g33] = m.g;
    if [g13, g23, g33].iter().any(|g| *g != 0.0) {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("PSHELL {pid}: G13, G23 and G33 of MAT2 {mid} must be blank or zero, as MID3 refers to it."),
        ));
    }
    if !is_positive_definite(&[g11, g12, g12, g22], 2) {
        return Err(NastranError::fatal_2101(
            "EMG",
            format!("PSHELL {pid}: G11, G12 and G22 of MAT2 {mid} must be positive definite, as MID3 refers to it."),
        ));
    }
    Ok(Some([[g11, g12], [g12, g22]]))
}

/// Rotate a plane-stress `Q` from material axes (axis 1 at angle `th` from element x) to element axes.
fn rotate_q(q: &Q3, th: f64) -> Q3 {
    let (c, s) = (th.cos(), th.sin());
    // eps_mat = T eps_elem (engineering shear)
    let t = [
        [c * c, s * s, c * s],
        [s * s, c * c, -c * s],
        [-2.0 * c * s, 2.0 * c * s, c * c - s * s],
    ];
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut v = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    v += t[a][i] * q[a][b] * t[b][j];
                }
            }
            out[i][j] = v;
        }
    }
    out
}

fn rotate_g(g: &G2, th: f64) -> G2 {
    let (c, s) = (th.cos(), th.sin());
    let r = [[c, s], [-s, c]];
    let mut out = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut v = 0.0;
            for a in 0..2 {
                for b in 0..2 {
                    v += r[a][i] * g[a][b] * r[b][j];
                }
            }
            out[i][j] = v;
        }
    }
    out
}

/// Transverse shear stiffness of a laminate from plies `(t, Q, G)`, bottom to top, in laminate axes.
///
/// With `z` from the neutral plane of axis `i`, equilibrium gives the shear stress of a unit force
/// as `phi_i(z) = S_i(z) / (EI)_i`, `S_i(z) = int_z^top Q_ii z dz`. Equal energy then gives the
/// flexibility `F_ij = int phi_i phi_j (G^-1)_ij dz`. One material throughout gives `5/6 G t`.
///
/// Each axis bends on its own here, which is approximate where plies are at an angle to the
/// laminate axes. `None` if a ply has no shear stiffness, or none of them stretches.
fn laminate_shear(plies: &[(f64, Q3, G2)]) -> Option<G2> {
    let total: f64 = plies.iter().map(|p| p.0).sum();
    let (mut a, mut b, mut d) = ([0.0; 2], [0.0; 2], [0.0; 2]);
    let mut z = -0.5 * total;
    for (t, q, _) in plies {
        let top = z + t;
        for i in 0..2 {
            a[i] += q[i][i] * t;
            b[i] += q[i][i] * 0.5 * (top * top - z * z);
            d[i] += q[i][i] * (top * top * top - z * z * z) / 3.0;
        }
        z = top;
    }
    if !(a[0] > 0.0 && a[1] > 0.0) {
        return None;
    }
    let neutral = [b[0] / a[0], b[1] / a[1]];
    let ei = [d[0] - neutral[0] * b[0], d[1] - neutral[1] * b[1]];
    // The integrand is of degree 4 within a ply, so three points are exact.
    let (points, weights) = crate::util::gauss_legendre(3);
    let mut flex = [[0.0; 2]; 2];
    let mut s0 = [0.0; 2]; // int Q_ii z dz from the bottom face
    let mut z = -0.5 * total;
    for (t, q, g) in plies {
        if !is_positive_definite(&g.concat(), 2) {
            return None;
        }
        let (g_inv, _) = inv2(g);
        let at = |i: usize, x: f64| {
            let (lo, hi) = (z - neutral[i], x - neutral[i]);
            s0[i] + 0.5 * q[i][i] * (hi * hi - lo * lo)
        };
        for (x, w) in points.iter().zip(weights) {
            let x = z + 0.5 * t * (1.0 + x);
            let phi = [at(0, x) / ei[0], at(1, x) / ei[1]];
            for i in 0..2 {
                for j in 0..2 {
                    flex[i][j] += 0.5 * t * w * phi[i] * phi[j] * g_inv[i][j];
                }
            }
        }
        s0 = [at(0, z + t), at(1, z + t)];
        z += t;
    }
    Some(inv2(&flex).0)
}

fn add_scaled_q(dst: &mut Q3, src: &Q3, s: f64) {
    for i in 0..3 {
        for j in 0..3 {
            dst[i][j] += s * src[i][j];
        }
    }
}

/// Stress-recovery fiber: `sigma = q_m eps + q_k kappa` in element axes, from the strain and
/// curvature of the reference plane, optionally rotated into ply axes by `ply_angle`.
#[derive(Copy, Clone, Debug)]
struct RecoveryPoint {
    q_m: Q3,
    q_k: Q3,
    ply_angle: Option<f64>,
}

/// Shell section about the reference (grid) plane, in element axes.
#[derive(Clone, Debug)]
struct ShellSection {
    a: Q3,
    b: Q3,
    d: Q3,
    /// Finite transverse-shear stiffness, or `None` (rigid).
    ds: Option<G2>,
    has_bending: bool,
    t: f64,
    /// Mass moments about the reference plane (per unit area).
    mu0: f64,
    mu1: f64,
    mu2: f64,
    recovery: Vec<RecoveryPoint>,
}

fn pshell_section(model: &Model, p: &PShell, th_mat: f64, zoffs: f64) -> Result<ShellSection, NastranError> {
    if p.mid4.is_some() {
        return Err(NastranError::NotImplemented(
            "PSHELL MID4 membrane-bending coupling material (use ZOFFS or PCOMP)",
        ));
    }
    let t = p.t;
    if !(t > 0.0) {
        return Err(NastranError::fatal_2101("EMG", format!("PSHELL {}: T must be > 0.", p.pid)));
    }
    let mut a = [[0.0; 3]; 3];
    let mut d = [[0.0; 3]; 3];
    let mut rho = 0.0;
    let mut q1e = [[0.0; 3]; 3];
    let mut q2e = [[0.0; 3]; 3];
    if let Some(m1) = p.mid1 {
        let sm = shell_mat(model, m1, p.pid)?;
        q1e = rotate_q(&sm.q, th_mat);
        add_scaled_q(&mut a, &q1e, t);
        rho = sm.rho;
    }
    let mut ds = None;
    let mut has_bending = false;
    if let Some(m2) = p.mid2 {
        let sm = shell_mat(model, m2, p.pid)?;
        q2e = rotate_q(&sm.q, th_mat);
        add_scaled_q(&mut d, &q2e, p.bend_ratio * t * t * t / 12.0);
        has_bending = true;
        if p.mid1.is_none() {
            rho = sm.rho;
        }
        if let Some(m3) = p.mid3 {
            ds = shear_mat(model, m3, p.pid)?.map(|g| {
                let gr = rotate_g(&g, th_mat);
                [[p.ts_t * t * gr[0][0], p.ts_t * t * gr[0][1]], [p.ts_t * t * gr[1][0], p.ts_t * t * gr[1][1]]]
            });
        }
    }
    let z0 = zoffs;
    let mut sec = ShellSection {
        a,
        b: [[0.0; 3]; 3],
        d,
        ds,
        has_bending,
        t,
        mu0: rho * t + p.nsm,
        mu1: 0.0,
        mu2: rho * t * t * t / 12.0,
        recovery: Vec::new(),
    };
    apply_offset(&mut sec, z0);
    let z1 = p.z1.unwrap_or(-0.5 * t);
    let z2 = p.z2.unwrap_or(0.5 * t);
    // MID1 carries the mid-surface strain `eps + z0 kappa`, MID2 the bending about it.
    for z in [z1, z2] {
        let mut q_k = [[0.0; 3]; 3];
        add_scaled_q(&mut q_k, &q1e, z0);
        add_scaled_q(&mut q_k, &q2e, z);
        sec.recovery.push(RecoveryPoint { q_m: q1e, q_k, ply_angle: None });
    }
    Ok(sec)
}

/// Transport section & mass moments from the mid-surface (at `z0`) to the reference plane.
fn apply_offset(sec: &mut ShellSection, z0: f64) {
    if z0 == 0.0 {
        return;
    }
    let (a, b, d) = (sec.a, sec.b, sec.d);
    for i in 0..3 {
        for j in 0..3 {
            sec.b[i][j] = b[i][j] + z0 * a[i][j];
            sec.d[i][j] = d[i][j] + 2.0 * z0 * b[i][j] + z0 * z0 * a[i][j];
        }
    }
    let (m0, m1, m2) = (sec.mu0, sec.mu1, sec.mu2);
    sec.mu1 = m1 + z0 * m0;
    sec.mu2 = m2 + 2.0 * z0 * m1 + z0 * z0 * m0;
}

fn pcomp_section(model: &Model, p: &PComp, th_mat: f64, zoffs: f64) -> Result<ShellSection, NastranError> {
    if p.plies.is_empty() {
        return Err(NastranError::fatal_2101("EMG", format!("PCOMP {} has no plies.", p.pid)));
    }
    let t: f64 = p.plies.iter().map(|ply| ply.t).sum();
    if !(t > 0.0) {
        return Err(NastranError::fatal_2101("EMG", format!("PCOMP {}: total thickness must be > 0.", p.pid)));
    }
    let mut z = p.z0.unwrap_or(-0.5 * t);
    let mut sec = ShellSection {
        a: [[0.0; 3]; 3],
        b: [[0.0; 3]; 3],
        d: [[0.0; 3]; 3],
        ds: None,
        has_bending: true,
        t,
        mu0: 0.0,
        mu1: 0.0,
        mu2: 0.0,
        recovery: Vec::new(),
    };
    let mut shear_plies = Vec::with_capacity(p.plies.len());
    for ply in &p.plies {
        if !(ply.t > 0.0) {
            return Err(NastranError::fatal_2101("EMG", format!("PCOMP {}: ply thickness must be > 0.", p.pid)));
        }
        let sm = shell_mat(model, ply.mid, p.pid)?;
        let th = th_mat + ply.theta_deg.to_radians();
        let qb = rotate_q(&sm.q, th);
        let (zb, zt) = (z, z + ply.t);
        add_scaled_q(&mut sec.a, &qb, zt - zb);
        add_scaled_q(&mut sec.b, &qb, 0.5 * (zt * zt - zb * zb));
        add_scaled_q(&mut sec.d, &qb, (zt * zt * zt - zb * zb * zb) / 3.0);
        if let Some(g) = sm.gs {
            let th = ply.theta_deg.to_radians();
            shear_plies.push((ply.t, rotate_q(&sm.q, th), rotate_g(&g, th)));
        }
        sec.mu0 += sm.rho * (zt - zb);
        sec.mu1 += sm.rho * 0.5 * (zt * zt - zb * zb);
        sec.mu2 += sm.rho * (zt * zt * zt - zb * zb * zb) / 3.0;
        let mut q_k = [[0.0; 3]; 3];
        add_scaled_q(&mut q_k, &qb, zoffs + 0.5 * (zb + zt));
        sec.recovery.push(RecoveryPoint { q_m: qb, q_k, ply_angle: Some(th) });
        z = zt;
    }
    // One ply that is rigid in shear makes the whole laminate rigid.
    if shear_plies.len() == p.plies.len() {
        let ds = laminate_shear(&shear_plies).ok_or_else(|| {
            NastranError::fatal_2101("EMG", format!("PCOMP {}: E, and G of every ply, must be > 0.", p.pid))
        })?;
        sec.ds = Some(rotate_g(&ds, th_mat));
    }
    sec.mu0 += p.nsm;
    apply_offset(&mut sec, zoffs);
    Ok(sec)
}

/// Section of one element. Corner thicknesses override the `PSHELL` thickness with their
/// average over the `nn` corners; they do not apply to `PCOMP`.
fn section_for(
    model: &Model,
    pid: u32,
    eid: u32,
    th_mat: f64,
    zoffs: f64,
    corner_t: &CornerThickness,
    nn: usize,
) -> Result<ShellSection, NastranError> {
    if let Some(p) = model.pshells.get(&pid) {
        if corner_t.is_blank() {
            return pshell_section(model, p, th_mat, zoffs);
        }
        let t = corner_t.resolve(p.t)[..nn].iter().sum::<f64>() / nn as f64;
        return pshell_section(model, &PShell { t, ..*p }, th_mat, zoffs);
    }
    if let Some(p) = model.pcomps.get(&pid) {
        return pcomp_section(model, p, th_mat, zoffs);
    }
    Err(NastranError::fatal_2101(
        "EMG",
        format!("Shell element {eid} references undefined PSHELL/PCOMP {pid}."),
    ))
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

struct ShellGeom {
    r: M3,
    /// Flat local nodal coordinates.
    xy: Vec<[f64; 2]>,
    /// Out-of-plane warp heights (grid above projected node).
    h: Vec<f64>,
    normal: [f64; 3],
    t_cd: Vec<M3>,
    dofs: Vec<GIdx>,
    th_mat: f64,
}

fn shell_geometry(
    card: &str,
    eid: u32,
    grids: &[u32],
    orient: ShellOrient,
    geom: &ResolvedGeometry,
    uset: &USetTable,
) -> Result<ShellGeom, NastranError> {
    let nn = grids.len();
    let mut x = Vec::with_capacity(nn);
    let mut t_cd = Vec::with_capacity(nn);
    let mut dofs = Vec::with_capacity(6 * nn);
    for (a, &g) in grids.iter().enumerate() {
        if grids[..a].contains(&g) {
            return Err(NastranError::fatal_2101("EMG", format!("{card} {eid} repeats GRID {g}.")));
        }
        let (_, xb, t) = grid_info(geom, g, card, eid)?;
        x.push(xb);
        t_cd.push(t);
        for c in 1u8..=6 {
            dofs.push(uset.resolve_dof(g, c, "EMG")?);
        }
    }
    let mut xc = [0.0; 3];
    for p in &x {
        for k in 0..3 {
            xc[k] += p[k] / nn as f64;
        }
    }
    let (ex, n) = if nn == 4 {
        let d1 = sub3(x[2], x[0]);
        let d2 = sub3(x[3], x[1]);
        let n = cross3(d1, d2);
        let (l1, l2, ln) = (norm3(d1), norm3(d2), norm3(n));
        if ln <= 1e-12 * l1 * l2 || l1 == 0.0 || l2 == 0.0 {
            return Err(NastranError::fatal_2101("EMG", format!("{card} {eid} is degenerate (zero area).")));
        }
        let ex = sub3(scale3(d1, 1.0 / l1), scale3(d2, 1.0 / l2));
        (scale3(ex, 1.0 / norm3(ex)), scale3(n, 1.0 / ln))
    } else {
        let e1 = sub3(x[1], x[0]);
        let e2 = sub3(x[2], x[0]);
        let n = cross3(e1, e2);
        let ln = norm3(n);
        if ln <= 1e-12 * norm3(e1) * norm3(e2) || ln == 0.0 {
            return Err(NastranError::fatal_2101("EMG", format!("{card} {eid} is degenerate (zero area).")));
        }
        (scale3(e1, 1.0 / norm3(e1)), scale3(n, 1.0 / ln))
    };
    let ey = cross3(n, ex);
    let r = [ex, ey, n];
    let mut xy = Vec::with_capacity(nn);
    let mut h = Vec::with_capacity(nn);
    for p in &x {
        let d = sub3(*p, xc);
        xy.push([dot3(d, ex), dot3(d, ey)]);
        h.push(dot3(d, n));
    }
    let th_mat = match orient {
        ShellOrient::Theta(deg) => (xy[1][1] - xy[0][1]).atan2(xy[1][0] - xy[0][0]) + deg.to_radians(),
        ShellOrient::Mcid(cid) => {
            let (t, _) = geom.coord_table.displacement_frame(eid, cid, xc, false)?;
            let e1 = [t[0][0], t[1][0], t[2][0]];
            let (lx, ly) = (dot3(e1, ex), dot3(e1, ey));
            if lx.hypot(ly) <= 1e-8 {
                return Err(NastranError::fatal_2101(
                    "EMG",
                    format!("{card} {eid}: MCID {cid} x-axis is normal to the element."),
                ));
            }
            ly.atan2(lx)
        }
    };
    Ok(ShellGeom { r, xy, h, normal: n, t_cd, dofs, th_mat })
}

fn shell_transform(sg: &ShellGeom) -> DMat {
    let blocks: Vec<NodeBlock> = (0..sg.xy.len())
        .map(|i| NodeBlock::Grid6 { r: sg.r, w: scale3(sg.normal, -sg.h[i]), t_cd: sg.t_cd[i] })
        .collect();
    build_transform(&blocks)
}

/// Global **lumped** mass: each grid carries its share of the translational mass at the mass
/// centroid of the section, `z = mu1 / mu0` along the element normal from the grid. The rigid
/// link to that point adds the coupling `m z` and the inertia `m z^2`; the section's own rotary
/// inertia and the warping heights are left out.
///
/// Round-off must not leak into rotations, because an inertia of `1e-30` would pass as real
/// and spoil the massless-DOF detection and the starting shift of the eigensolver. So an
/// offset below `1e-9 t` counts as zero, and offset components below `1e-4` of its length are
/// dropped: this moves the mass by at most `1e-4 z` and leaves an exact rigid-link mass.
fn shell_lumped_mass(sl: &ShellLocal) -> DMat {
    let (mu0, mu1) = (sl.sec.mu0, sl.sec.mu1);
    let z = if mu1.abs() > 1e-9 * sl.sec.t * mu0.abs() { mu1 / mu0 } else { 0.0 };
    const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let blocks: Vec<NodeBlock> = (sl.sg.t_cd.iter())
        .map(|t| {
            let n = sl.sg.normal;
            // Normal in the grid's displacement frame (columns of `t`).
            let c = [0, 1, 2].map(|j| t[0][j] * n[0] + t[1][j] * n[1] + t[2][j] * n[2]);
            NodeBlock::Grid6 { r: I3, w: c.map(|v| if v.abs() < 1e-4 { 0.0 } else { z * v }), t_cd: I3 }
        })
        .collect();
    sl.m.congruence(&build_transform(&blocks))
}

fn shell_global(sl: ShellLocal, coupmass: i32) -> ElemMatrices {
    let t = shell_transform(&sl.sg);
    let m = if coupmass > 0 { sl.m.congruence(&t) } else { shell_lumped_mass(&sl) };
    ElemMatrices { k: Some(sl.k.congruence(&t)), m: Some(m), dofs: sl.sg.dofs }
}

// ---------------------------------------------------------------------------
// Strain-displacement rows (local 6-DOF/node layout)
// ---------------------------------------------------------------------------

struct PointB {
    bm: DMat,
    bb: DMat,
    drill: Vec<f64>,
}

fn membrane_bending_rows(n: &[f64], dnx: &[f64], dny: &[f64]) -> PointB {
    let nn = n.len();
    let nd = 6 * nn;
    let mut bm = DMat::zeros(3, nd);
    let mut bb = DMat::zeros(3, nd);
    let mut drill = vec![0.0; nd];
    for i in 0..nn {
        let o = 6 * i;
        bm.set(0, o, dnx[i]);
        bm.set(1, o + 1, dny[i]);
        bm.set(2, o, dny[i]);
        bm.set(2, o + 1, dnx[i]);
        bb.set(0, o + 4, dnx[i]);
        bb.set(1, o + 3, -dny[i]);
        bb.set(2, o + 4, dny[i]);
        bb.set(2, o + 3, -dnx[i]);
        drill[o + 5] = n[i];
        drill[o + 1] = -0.5 * dnx[i];
        drill[o] = 0.5 * dny[i];
    }
    PointB { bm, bb, drill }
}

/// Covariant transverse shear row `e_a = dw/da + beta . dx/da` at a point.
fn covariant_shear_row(n: &[f64], dna: &[f64], xa: f64, ya: f64) -> Vec<f64> {
    let nn = n.len();
    let mut row = vec![0.0; 6 * nn];
    for i in 0..nn {
        let o = 6 * i;
        row[o + 2] = dna[i];
        row[o + 4] = n[i] * xa;
        row[o + 3] = -n[i] * ya;
    }
    row
}

fn section_matrix(sec: &ShellSection) -> DMat {
    let mut c = DMat::zeros(6, 6);
    for i in 0..3 {
        for j in 0..3 {
            c.set(i, j, sec.a[i][j]);
            c.set(i, 3 + j, sec.b[i][j]);
            c.set(3 + i, j, sec.b[j][i]);
            c.set(3 + i, 3 + j, sec.d[i][j]);
        }
    }
    c
}

/// Bending stiffness about the neutral plane, so that `ZOFFS` does not change it.
fn neutral_bending(sec: &ShellSection) -> Q3 {
    let mut d = sec.d;
    let mat = |q: &Q3| DMat { rows: 3, cols: 3, data: q.concat() };
    if is_positive_definite(&sec.a.concat(), 3) {
        let b = mat(&sec.b);
        if let Some(x) = lu_solve(&mat(&sec.a), &b) {
            let r = b.transpose().matmul(&x);
            for i in 0..3 {
                for j in 0..3 {
                    d[i][j] -= r.at(i, j);
                }
            }
            return d;
        }
    }
    for i in 0..3 {
        if sec.a[i][i] > 0.0 {
            d[i][i] -= sec.b[i][i] * sec.b[i][i] / sec.a[i][i];
        }
    }
    d
}

/// Transverse shear stiffness of a `CTRIA3` with largest edge squared `h2`, stabilized.
fn t3_shear_matrix(sec: &ShellSection, h2: f64) -> DMat {
    let mut ds = DMat::zeros(2, 2);
    if !sec.has_bending {
        return ds;
    }
    match sec.ds {
        Some(g) => {
            let f = sec.t * sec.t / (sec.t * sec.t + MITC3_STENBERG_ALPHA * h2);
            for i in 0..2 {
                for j in 0..2 {
                    ds.set(i, j, f * g[i][j]);
                }
            }
        }
        None => {
            let d = neutral_bending(sec);
            for i in 0..2 {
                ds.set(i, i, RIGID_SHEAR_T3 / MITC3_STENBERG_ALPHA * d[i][i] / h2);
            }
        }
    }
    ds
}

fn drilling_gamma(sec: &ShellSection, k6rot: f64) -> f64 {
    (k6rot / 100.0) * 1e-3 * sec.a[2][2].max(0.0)
}

fn add_consistent_mass(m: &mut DMat, n: &[f64], w: f64, sec: &ShellSection) {
    let nn = n.len();
    for i in 0..nn {
        for j in 0..nn {
            let nij = n[i] * n[j] * w;
            let (oi, oj) = (6 * i, 6 * j);
            m.add(oi, oj, sec.mu0 * nij);
            m.add(oi + 1, oj + 1, sec.mu0 * nij);
            m.add(oi + 2, oj + 2, sec.mu0 * nij);
            // u <-> beta_x = theta_y ; v <-> beta_y = -theta_x
            m.add(oi, oj + 4, sec.mu1 * nij);
            m.add(oi + 4, oj, sec.mu1 * nij);
            m.add(oi + 1, oj + 3, -sec.mu1 * nij);
            m.add(oi + 3, oj + 1, -sec.mu1 * nij);
            m.add(oi + 3, oj + 3, sec.mu2 * nij);
            m.add(oi + 4, oj + 4, sec.mu2 * nij);
        }
    }
}

// ---------------------------------------------------------------------------
// CQUAD4 (MITC4)
// ---------------------------------------------------------------------------

const XI4: [f64; 4] = [-1.0, 1.0, 1.0, -1.0];
const ETA4: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];

fn q4_shape(xi: f64, eta: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut n = [0.0; 4];
    let mut dxi = [0.0; 4];
    let mut deta = [0.0; 4];
    for i in 0..4 {
        n[i] = 0.25 * (1.0 + xi * XI4[i]) * (1.0 + eta * ETA4[i]);
        dxi[i] = 0.25 * XI4[i] * (1.0 + eta * ETA4[i]);
        deta[i] = 0.25 * ETA4[i] * (1.0 + xi * XI4[i]);
    }
    (n, dxi, deta)
}

fn q4_jac(xy: &[[f64; 2]], dxi: &[f64; 4], deta: &[f64; 4]) -> [[f64; 2]; 2] {
    let mut j = [[0.0; 2]; 2];
    for i in 0..4 {
        j[0][0] += dxi[i] * xy[i][0];
        j[0][1] += dxi[i] * xy[i][1];
        j[1][0] += deta[i] * xy[i][0];
        j[1][1] += deta[i] * xy[i][1];
    }
    j
}

fn inv2(j: &[[f64; 2]; 2]) -> ([[f64; 2]; 2], f64) {
    let d = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    ([[j[1][1] / d, -j[0][1] / d], [-j[1][0] / d, j[0][0] / d]], d)
}

/// Membrane, bending and drilling rows at `(xi, eta)`, and `detJ`.
fn q4_rows(xy: &[[f64; 2]], xi: f64, eta: f64) -> (PointB, f64) {
    let (n, dxi, deta) = q4_shape(xi, eta);
    let j = q4_jac(xy, &dxi, &deta);
    let (ji, det) = inv2(&j);
    let mut dnx = [0.0; 4];
    let mut dny = [0.0; 4];
    for i in 0..4 {
        dnx[i] = ji[0][0] * dxi[i] + ji[0][1] * deta[i];
        dny[i] = ji[1][0] * dxi[i] + ji[1][1] * deta[i];
    }
    let pb = membrane_bending_rows(&n, &dnx, &dny);
    (pb, det)
}

/// MITC4 transverse shear rows `(4 x 24)`. With `e_xi` tied at `A(0, 1)`, `C(0, -1)` and `e_eta` at
/// `B(1, 0)`, `D(-1, 0)`: the averages `(A + C) / 2`, `(B + D) / 2`, then the half differences
/// `(A - C) / 2`, `(B - D) / 2`. Inside the element, `e_xi = b0 + eta b2` and `e_eta = b1 + xi b3`.
fn q4_shear_modes(xy: &[[f64; 2]]) -> DMat {
    let tie = |xi: f64, eta: f64, dir: usize| {
        let (n, dxi, deta) = q4_shape(xi, eta);
        let j = q4_jac(xy, &dxi, &deta);
        covariant_shear_row(&n, if dir == 0 { &dxi } else { &deta }, j[dir][0], j[dir][1])
    };
    let ties = [(tie(0.0, 1.0, 0), tie(0.0, -1.0, 0)), (tie(1.0, 0.0, 1), tie(-1.0, 0.0, 1))];
    let mut b = DMat::zeros(4, 24);
    for (dir, (p, q)) in ties.iter().enumerate() {
        for k in 0..24 {
            b.set(dir, k, 0.5 * (p[k] + q[k]));
            b.set(2 + dir, k, 0.5 * (p[k] - q[k]));
        }
    }
    b
}

/// Shear stiffness `(4 x 4)` on [`q4_shear_modes`]: `(Ks^-1 + Z)^-1`, where `Ks` comes from the
/// section and the diagonal `Z` is the residual bending flexibility. `j0` is the Jacobian at the center.
///
/// For the average along `xi`, `1 / Z = 3 A D^{xi xi xi xi}`, with `D` in the natural axes, so
/// element numbering does not matter. On a rectangle of side `L` that is `12 D / L^2` on the
/// shear strain. In twist, the difference uses the side across it in place of `L`, times [`TWIST_SHARE`].
fn q4_shear_stiffness(xy: &[[f64; 2]], sec: &ShellSection, j0: &[[f64; 2]; 2]) -> DMat {
    let gp = crate::util::gauss_legendre(2);
    let mut area = 0.0;
    let mut ks = DMat::zeros(4, 4);
    for a in 0..2 {
        for b in 0..2 {
            let (xi, eta) = (gp.0[a], gp.0[b]);
            let (_, dxi, deta) = q4_shape(xi, eta);
            let (ji, det) = inv2(&q4_jac(xy, &dxi, &deta));
            let dv = gp.1[a] * gp.1[b] * det;
            area += dv;
            if let Some(g) = sec.ds {
                let row = |r: usize| [ji[r][0], ji[r][1], ji[r][0] * eta, ji[r][1] * xi];
                let gamma = DMat { rows: 2, cols: 4, data: [row(0), row(1)].concat() };
                ks.add_btdb(&gamma, &DMat { rows: 2, cols: 2, data: g.concat() }, dv);
            }
        }
    }
    let d = neutral_bending(sec);
    let (j0inv, _) = inv2(j0);
    let side2 = |dir: usize| j0[dir][0] * j0[dir][0] + j0[dir][1] * j0[dir][1];
    let mut z = [0.0f64; 4];
    for dir in 0..2 {
        let (x, y) = (j0inv[0][dir], j0inv[1][dir]);
        let q = [x * x, y * y, x * y];
        let d_natural: f64 = (0..3).map(|i| (0..3).map(|j| q[i] * d[i][j] * q[j]).sum::<f64>()).sum();
        // A direction without bending stiffness gets no correction.
        if d_natural > 0.0 {
            z[dir] = 1.0 / (3.0 * area * d_natural);
            // The factor 3 is the mean of `eta^2` (or `xi^2`), 1/3, over the element.
            z[2 + dir] = 3.0 * TWIST_SHARE * side2(1 - dir) / side2(dir) * z[dir];
        }
    }
    if sec.ds.is_none() {
        let mut k = DMat::zeros(4, 4);
        for i in 0..4 {
            if z[i] > 0.0 {
                k.set(i, i, 1.0 / z[i]);
            }
        }
        return k;
    }
    // (I + Ks Z)^-1 Ks: never inverts `Ks`, which may be singular.
    let mut a = DMat::identity(4);
    for i in 0..4 {
        for j in 0..4 {
            a.add(i, j, ks.at(i, j) * z[j]);
        }
    }
    lu_solve(&a, &ks).unwrap_or(ks)
}

/// Rows `(6 x 8)` of the incompatible modes `{1 - xi^2, 1 - eta^2}`: columns 0 to 3 for `u, v` times
/// `membrane`, 4 to 7 for `beta_x, beta_y` times `bending`. The two factors only scale the unknowns,
/// and zero leaves the modes out. As in Taylor-Beresford-Wilson QM6, derivatives use the Jacobian at the center, scaled by
/// `det0 / det`, so they integrate to zero and the patch test holds on any shape. They vanish
/// at the center, where stresses are recovered.
fn q4_incompatible_rows(j0inv: &[[f64; 2]; 2], ratio: f64, xi: f64, eta: f64, membrane: f64, bending: f64) -> DMat {
    let mut g = DMat::zeros(6, 8);
    for (m, dp) in [[-2.0 * xi, 0.0], [0.0, -2.0 * eta]].iter().enumerate() {
        let dx = ratio * (j0inv[0][0] * dp[0] + j0inv[0][1] * dp[1]);
        let dy = ratio * (j0inv[1][0] * dp[0] + j0inv[1][1] * dp[1]);
        for (row, col, f) in [(0, 2 * m, membrane), (3, 4 + 2 * m, bending)] {
            g.set(row, col, f * dx);
            g.set(row + 1, col + 1, f * dy);
            g.set(row + 2, col, f * dy);
            g.set(row + 2, col + 1, f * dx);
        }
    }
    g
}

struct ShellLocal {
    sg: ShellGeom,
    sec: ShellSection,
    k: DMat,
    m: DMat,
}

fn quad_local(el: &CQuad4, model: &Model, geom: &ResolvedGeometry, uset: &USetTable, coupmass: i32, k6rot: f64) -> Result<ShellLocal, NastranError> {
    let sg = shell_geometry("CQUAD4", el.eid, &el.g, el.orient, geom, uset)?;
    let sec = section_for(model, el.pid, el.eid, sg.th_mat, el.zoffs, &el.corner_t, 4)?;
    let c6 = section_matrix(&sec);
    let gp = crate::util::gauss_legendre(2);
    for a in 0..2 {
        for b in 0..2 {
            let (_, dxi, deta) = q4_shape(gp.0[a], gp.0[b]);
            let det = inv2(&q4_jac(&sg.xy, &dxi, &deta)).1;
            if !(det > 0.0) {
                return Err(NastranError::fatal_2101(
                    "EMG",
                    format!("CQUAD4 {} has a non-positive Jacobian (check grid ordering / convexity).", el.eid),
                ));
            }
        }
    }
    let (_, dxi, deta) = q4_shape(0.0, 0.0);
    let j0 = q4_jac(&sg.xy, &dxi, &deta);
    let gam = drilling_gamma(&sec, k6rot);
    // Incompatible modes (QM6): `[eps, kappa] += G a`, with `a` condensed below. They need a
    // stiffness to act on, in all directions. The radius of gyration makes both kinds alike in size.
    let membrane = is_positive_definite(&sec.a.concat(), 3);
    let bending = is_positive_definite(&sec.d.concat(), 3);
    let trace = |q: &Q3| q[0][0] + q[1][1] + q[2][2];
    let mode_scale = [
        if membrane { 1.0 } else { 0.0 },
        match (membrane, bending) {
            (true, true) => (trace(&sec.a) / trace(&sec.d)).sqrt(),
            (false, true) => 1.0,
            _ => 0.0,
        },
    ];
    let (j0inv, det0) = inv2(&j0);
    let mut kaa = DMat::zeros(8, 8);
    let mut kau = DMat::zeros(8, 24);
    let mut k = DMat::zeros(24, 24);
    let mut m = DMat::zeros(24, 24);
    let mut lump = [0.0f64; 4];
    for a in 0..2 {
        for b in 0..2 {
            let (xi, eta) = (gp.0[a], gp.0[b]);
            let w = gp.1[a] * gp.1[b];
            let (pb, det) = q4_rows(&sg.xy, xi, eta);
            let dv = w * det;
            let mut bmb = DMat::zeros(6, 24);
            bmb.data[..72].copy_from_slice(&pb.bm.data);
            bmb.data[72..].copy_from_slice(&pb.bb.data);
            k.add_btdb(&bmb, &c6, dv);
            if membrane || bending {
                let g = q4_incompatible_rows(&j0inv, det0 / det, xi, eta, mode_scale[0], mode_scale[1]);
                let gtc = g.transpose().matmul(&c6);
                let (aa, au) = (gtc.matmul(&g), gtc.matmul(&bmb));
                kaa.data.iter_mut().zip(&aa.data).for_each(|(x, y)| *x += dv * y);
                kau.data.iter_mut().zip(&au.data).for_each(|(x, y)| *x += dv * y);
            }
            if gam > 0.0 {
                for i in 0..24 {
                    if pb.drill[i] == 0.0 {
                        continue;
                    }
                    for j in 0..24 {
                        k.add(i, j, gam * dv * pb.drill[i] * pb.drill[j]);
                    }
                }
            }
            let (n, _, _) = q4_shape(xi, eta);
            if coupmass > 0 {
                add_consistent_mass(&mut m, &n, dv, &sec);
            } else {
                for i in 0..4 {
                    lump[i] += n[i] * dv;
                }
            }
        }
    }
    if coupmass <= 0 {
        for i in 0..4 {
            for d in 0..3 {
                m.set(6 * i + d, 6 * i + d, sec.mu0 * lump[i]);
            }
        }
    }
    if membrane || bending {
        // Modes left out: any stiffness here keeps them at zero.
        for i in 0..8 {
            if mode_scale[i / 4] == 0.0 {
                kaa.set(i, i, kaa.at(4 - 4 * (i / 4), 4 - 4 * (i / 4)));
            }
        }
        let a = lu_solve(&kaa, &kau).ok_or_else(|| {
            NastranError::fatal_2101("EMG", format!("CQUAD4 {}: singular incompatible-mode block.", el.eid))
        })?;
        let red = kau.transpose().matmul(&a);
        k.data.iter_mut().zip(&red.data).for_each(|(x, y)| *x -= y);
    }
    if sec.has_bending {
        k.add_btdb(&q4_shear_modes(&sg.xy), &q4_shear_stiffness(&sg.xy, &sec, &j0), 1.0);
    }
    k.symmetrize();
    Ok(ShellLocal { sg, sec, k, m })
}

pub fn cquad4_matrices(el: &CQuad4, model: &Model, geom: &ResolvedGeometry, uset: &USetTable) -> Result<ElemMatrices, NastranError> {
    cquad4_matrices_with(el, model, &model.params, geom, uset)
}

/// [`cquad4_matrices`] with `params` in place of `model.params`.
pub fn cquad4_matrices_with(el: &CQuad4, model: &Model, params: &ModelParams, geom: &ResolvedGeometry, uset: &USetTable) -> Result<ElemMatrices, NastranError> {
    let sl = quad_local(el, model, geom, uset, params.coupmass, params.k6rot)?;
    Ok(shell_global(sl, params.coupmass))
}

// ---------------------------------------------------------------------------
// CTRIA3 (MITC3)
// ---------------------------------------------------------------------------

fn t3_rows(xy: &[[f64; 2]], r: f64, s: f64) -> (PointB, DMat, f64) {
    let n = [1.0 - r - s, r, s];
    let dr = [-1.0, 1.0, 0.0];
    let ds = [-1.0, 0.0, 1.0];
    let (xr, yr) = (xy[1][0] - xy[0][0], xy[1][1] - xy[0][1]);
    let (xs, ys) = (xy[2][0] - xy[0][0], xy[2][1] - xy[0][1]);
    let (ji, det) = inv2(&[[xr, yr], [xs, ys]]);
    let mut dnx = [0.0; 3];
    let mut dny = [0.0; 3];
    for i in 0..3 {
        dnx[i] = ji[0][0] * dr[i] + ji[0][1] * ds[i];
        dny[i] = ji[1][0] * dr[i] + ji[1][1] * ds[i];
    }
    let pb = membrane_bending_rows(&n, &dnx, &dny);
    let er = |rr: f64, ss: f64| covariant_shear_row(&[1.0 - rr - ss, rr, ss], &dr, xr, yr);
    let es = |rr: f64, ss: f64| covariant_shear_row(&[1.0 - rr - ss, rr, ss], &ds, xs, ys);
    let er1 = er(0.5, 0.0);
    let es2 = es(0.0, 0.5);
    let er3 = er(0.5, 0.5);
    let es3 = es(0.5, 0.5);
    let mut bs = DMat::zeros(2, 18);
    for k in 0..18 {
        let c = (er3[k] - er1[k]) - (es3[k] - es2[k]);
        let ert = er1[k] + c * s;
        let est = es2[k] - c * r;
        bs.set(0, k, ji[0][0] * ert + ji[0][1] * est);
        bs.set(1, k, ji[1][0] * ert + ji[1][1] * est);
    }
    (pb, bs, det)
}

fn tria_local(el: &CTria3, model: &Model, geom: &ResolvedGeometry, uset: &USetTable, coupmass: i32, k6rot: f64) -> Result<ShellLocal, NastranError> {
    let sg = shell_geometry("CTRIA3", el.eid, &el.g, el.orient, geom, uset)?;
    let sec = section_for(model, el.pid, el.eid, sg.th_mat, el.zoffs, &el.corner_t, 3)?;
    let c6 = section_matrix(&sec);
    let xy = &sg.xy;
    let area2 = (xy[1][0] - xy[0][0]) * (xy[2][1] - xy[0][1]) - (xy[2][0] - xy[0][0]) * (xy[1][1] - xy[0][1]);
    if !(area2 > 0.0) {
        return Err(NastranError::fatal_2101("EMG", format!("CTRIA3 {} has zero area.", el.eid)));
    }
    let mut h2 = 0.0f64;
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        h2 = h2.max((xy[b][0] - xy[a][0]).powi(2) + (xy[b][1] - xy[a][1]).powi(2));
    }
    let ds = t3_shear_matrix(&sec, h2);
    let gam = drilling_gamma(&sec, k6rot);
    let mut k = DMat::zeros(18, 18);
    let mut m = DMat::zeros(18, 18);
    for (r, s, w) in triangle_rule(2) {
        let (pb, bs, det) = t3_rows(xy, r, s);
        let dv = w * det;
        let mut bmb = DMat::zeros(6, 18);
        bmb.data[..54].copy_from_slice(&pb.bm.data);
        bmb.data[54..].copy_from_slice(&pb.bb.data);
        k.add_btdb(&bmb, &c6, dv);
        k.add_btdb(&bs, &ds, dv);
        if gam > 0.0 {
            for i in 0..18 {
                if pb.drill[i] == 0.0 {
                    continue;
                }
                for j in 0..18 {
                    k.add(i, j, gam * dv * pb.drill[i] * pb.drill[j]);
                }
            }
        }
        if coupmass > 0 {
            add_consistent_mass(&mut m, &[1.0 - r - s, r, s], dv, &sec);
        }
    }
    if coupmass <= 0 {
        let a3 = sec.mu0 * area2 / 6.0;
        for i in 0..3 {
            for d in 0..3 {
                m.set(6 * i + d, 6 * i + d, a3);
            }
        }
    }
    k.symmetrize();
    Ok(ShellLocal { sg, sec, k, m })
}

pub fn ctria3_matrices(el: &CTria3, model: &Model, geom: &ResolvedGeometry, uset: &USetTable) -> Result<ElemMatrices, NastranError> {
    ctria3_matrices_with(el, model, &model.params, geom, uset)
}

/// [`ctria3_matrices`] with `params` in place of `model.params`.
pub fn ctria3_matrices_with(el: &CTria3, model: &Model, params: &ModelParams, geom: &ResolvedGeometry, uset: &USetTable) -> Result<ElemMatrices, NastranError> {
    let sl = tria_local(el, model, geom, uset, params.coupmass, params.k6rot)?;
    Ok(shell_global(sl, params.coupmass))
}

// ---------------------------------------------------------------------------
// Stress recovery (OES1)
// ---------------------------------------------------------------------------

fn recover(sl: &ShellLocal, t: &DMat, bm: &DMat, bb: &DMat, u_e: &[f64]) -> Vec<f64> {
    let ul = t.matvec(u_e);
    let eps = bm.matvec(&ul);
    let kap = bb.matvec(&ul);
    let mut out = Vec::with_capacity(3 * sl.sec.recovery.len());
    for rp in &sl.sec.recovery {
        let mut sig = [0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                sig[i] += rp.q_m[i][j] * eps[j] + rp.q_k[i][j] * kap[j];
            }
        }
        if let Some(th) = rp.ply_angle {
            let (c, s) = (th.cos(), th.sin());
            let s1 = c * c * sig[0] + s * s * sig[1] + 2.0 * c * s * sig[2];
            let s2 = s * s * sig[0] + c * c * sig[1] - 2.0 * c * s * sig[2];
            let t12 = -c * s * sig[0] + c * s * sig[1] + (c * c - s * s) * sig[2];
            sig = [s1, s2, t12];
        }
        out.extend_from_slice(&sig);
    }
    out
}

/// Centroid stresses: `PSHELL` -> `[sx, sy, txy]` at `Z1` then `Z2` (element axes);
/// `PCOMP` -> `[s1, s2, t12]` at each ply mid-thickness (ply axes).
pub fn cquad4_stresses(el: &CQuad4, model: &Model, geom: &ResolvedGeometry, uset: &USetTable, u_e: &[f64]) -> Result<Vec<f64>, NastranError> {
    cquad4_stresses_modes(el, model, geom, uset, u_e, 1)
}

pub fn ctria3_stresses(el: &CTria3, model: &Model, geom: &ResolvedGeometry, uset: &USetTable, u_e: &[f64]) -> Result<Vec<f64>, NastranError> {
    ctria3_stresses_modes(el, model, geom, uset, u_e, 1)
}

/// Stresses for `n_modes` element displacement vectors stored back to back in `u_modes`
/// (mode-major). Element setup is done once; the per-mode arithmetic is identical to
/// [`cquad4_stresses`], so results are bitwise equal.
pub fn cquad4_stresses_modes(
    el: &CQuad4,
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_modes: &[f64],
    n_modes: usize,
) -> Result<Vec<f64>, NastranError> {
    let sl = quad_local(el, model, geom, uset, -1, model.params.k6rot)?;
    let (pb, _) = q4_rows(&sl.sg.xy, 0.0, 0.0);
    let t = shell_transform(&sl.sg);
    Ok(recover_modes(&sl, &t, &pb.bm, &pb.bb, u_modes, n_modes))
}

/// Multi-mode [`ctria3_stresses`] (see [`cquad4_stresses_modes`]).
pub fn ctria3_stresses_modes(
    el: &CTria3,
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    u_modes: &[f64],
    n_modes: usize,
) -> Result<Vec<f64>, NastranError> {
    let sl = tria_local(el, model, geom, uset, -1, model.params.k6rot)?;
    let (pb, _, _) = t3_rows(&sl.sg.xy, 1.0 / 3.0, 1.0 / 3.0);
    let t = shell_transform(&sl.sg);
    Ok(recover_modes(&sl, &t, &pb.bm, &pb.bb, u_modes, n_modes))
}

fn recover_modes(sl: &ShellLocal, t: &DMat, bm: &DMat, bb: &DMat, u_modes: &[f64], n_modes: usize) -> Vec<f64> {
    let nd = if n_modes == 0 { 0 } else { u_modes.len() / n_modes };
    let mut out = Vec::with_capacity(3 * sl.sec.recovery.len() * n_modes);
    for m in 0..n_modes {
        out.extend(recover(sl, t, bm, bb, &u_modes[m * nd..(m + 1) * nd]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::rigid_body_residuals;
    use nastran_core::{Mat1, Mat8, Ply, build_geometry_and_uset};

    fn base_model(pts: &[[f64; 3]]) -> Model {
        let mut m = Model::default();
        for (i, p) in pts.iter().enumerate() {
            m.grids.push((i + 1) as u32, *p, 0, 0, &[]);
        }
        m.materials.insert(1, Mat1 { mid: 1, e: 7.0e10, nu: 0.33, rho: 2700.0, ..Default::default() });
        m.mat8s.insert(2, Mat8 { mid: 2, e1: 1.4e11, e2: 9e9, nu12: 0.3, g12: 5e9, g1z: Some(5e9), g2z: Some(3e9), rho: 1600.0 });
        m.pshells.insert(1, PShell::isotropic(1, 1, 0.01));
        m.pcomps.insert(
            2,
            PComp {
                pid: 2,
                z0: None,
                nsm: 0.2,
                plies: vec![
                    Ply { mid: 2, t: 0.002, theta_deg: 0.0 },
                    Ply { mid: 2, t: 0.002, theta_deg: 45.0 },
                    Ply { mid: 2, t: 0.003, theta_deg: 90.0 },
                ],
            },
        );
        m
    }

    #[test]
    fn warped_offset_quad_and_tria_have_zero_rigid_body_energy() {
        let pts = [[0.0, 0.0, 0.0], [1.1, 0.1, 0.05], [1.0, 0.9, -0.04], [-0.1, 1.2, 0.06]];
        let mut model = base_model(&pts);
        model.params.coupmass = 1;
        let (geom, uset) = build_geometry_and_uset(&model, false).unwrap();
        for (pid, zoffs) in [(1u32, 0.0), (1, 0.004), (2, 0.0), (2, -0.003)] {
            let q = CQuad4 { eid: 1, pid, g: [1, 2, 3, 4], orient: ShellOrient::Theta(10.0), zoffs, ..Default::default() };
            let em = cquad4_matrices(&q, &model, &geom, &uset).unwrap();
            let lay: Vec<_> = pts.iter().map(|&p| (p, 6)).collect();
            let res = rigid_body_residuals(em.k.as_ref().unwrap(), &lay);
            assert!(res.iter().all(|&r| r < 1e-12), "CQUAD4 pid={pid} zoffs={zoffs} RB {res:?}");
            let t = CTria3 { eid: 2, pid, g: [1, 2, 3], orient: ShellOrient::Theta(0.0), zoffs, ..Default::default() };
            let em = ctria3_matrices(&t, &model, &geom, &uset).unwrap();
            let res = rigid_body_residuals(em.k.as_ref().unwrap(), &lay[..3]);
            assert!(res.iter().all(|&r| r < 1e-12), "CTRIA3 pid={pid} RB {res:?}");
        }
    }

    fn plies(list: &[(f64, f64, f64)]) -> Vec<(f64, Q3, G2)> {
        list.iter().map(|&(t, e, g)| (t, q_iso(e, 0.3), [[g, 0.0], [0.0, 0.5 * g]])).collect()
    }

    #[track_caller]
    fn assert_g2(got: G2, want: G2, tol: f64) {
        let size = want[0][0].abs().max(want[1][1].abs());
        for (g, w) in got.concat().iter().zip(want.concat()) {
            assert!((g - w).abs() <= tol * size, "{got:?}, expected {want:?}");
        }
    }

    #[test]
    fn laminate_shear_of_one_material_is_five_sixths() {
        // However it is cut into plies, and at any angle.
        let want = [[5.0 / 6.0 * 4e9 * 0.01, 0.0], [0.0, 5.0 / 6.0 * 2e9 * 0.01]];
        assert_g2(laminate_shear(&plies(&[(0.01, 7e10, 4e9)])).unwrap(), want, 1e-12);
        assert_g2(laminate_shear(&plies(&[(0.002, 7e10, 4e9), (0.005, 7e10, 4e9), (0.003, 7e10, 4e9)])).unwrap(), want, 1e-12);
        let (g, th) = ([[4e9, 0.0], [0.0, 2e9]], 0.6);
        let turned = laminate_shear(&[(0.01, rotate_q(&q_iso(7e10, 0.3), th), rotate_g(&g, th))]).unwrap();
        assert_g2(turned, rotate_g(&want, th), 1e-12);
    }

    #[test]
    fn laminate_shear_of_a_sandwich_is_that_of_its_core() {
        // Thin stiff faces on a soft core: `G d^2 / c`, with `d` between the mid-planes of the faces.
        let (tf, c, gc) = (1e-5, 0.02, 5e7);
        let k = laminate_shear(&plies(&[(tf, 7e10, 2.7e10), (c, 1e3, gc), (tf, 7e10, 2.7e10)])).unwrap();
        let want = gc * (c + tf) * (c + tf) / c;
        assert_g2(k, [[want, 0.0], [0.0, 0.5 * want]], 1e-3);
        // Upside down, and unsymmetric: the same stiffness.
        let mut list = plies(&[(0.002, 7e10, 2.7e10), (0.01, 1e8, gc), (0.001, 2e11, 8e10)]);
        let up = laminate_shear(&list).unwrap();
        list.reverse();
        assert_g2(laminate_shear(&list).unwrap(), up, 1e-10);
    }

    #[test]
    fn laminate_shear_needs_every_ply() {
        assert!(laminate_shear(&plies(&[(0.01, 7e10, 4e9), (0.01, 7e10, 0.0)])).is_none());
        let mut model = base_model(&[[0.0; 3]]);
        model.materials.insert(3, Mat1 { mid: 3, e: 7e10, nu: 0.3, g: Some(0.0), rho: 1.0, ..Default::default() });
        model.pcomps.get_mut(&2).unwrap().plies[1].mid = 3;
        let err = pcomp_section(&model, &model.pcomps[&2], 0.0, 0.0).unwrap_err().to_string();
        assert!(err.contains("PCOMP 2: E, and G of every ply, must be > 0."), "{err}");
    }

    /// 4-element distorted membrane + bending patch with one interior node.
    #[test]
    fn mitc4_patch_test_constant_membrane_strain_and_curvature() {
        let pts = [
            [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 0.0],
            [1.2, 0.85, 0.0],
        ];
        let mut model = base_model(&pts);
        model.pshells.get_mut(&1).unwrap().mid3 = None; // Kirchhoff limit
        let (geom, uset) = build_geometry_and_uset(&model, false).unwrap();
        // The laminate is unsymmetric, so its membrane and bending modes are coupled.
        // MCID gives the plies one direction over all elements.
        for (pid, zoffs) in [(1u32, 0.0), (1, 0.004), (2, 0.0), (2, -0.003)] {
            let quads = [[1, 5, 9, 8], [5, 2, 6, 9], [9, 6, 3, 7], [8, 9, 7, 4]];
            let n = 6 * pts.len();
            let mut kg = DMat::zeros(n, n);
            for (e, g) in quads.iter().enumerate() {
                let q = CQuad4 { eid: e as u32 + 1, pid, g: *g, orient: ShellOrient::Mcid(0), zoffs, ..Default::default() };
                let em = cquad4_matrices(&q, &model, &geom, &uset).unwrap();
                let k = em.k.unwrap();
                for (a, da) in em.dofs.iter().enumerate() {
                    for (b, db) in em.dofs.iter().enumerate() {
                        kg.add(da.as_usize(), db.as_usize(), k.at(a, b));
                    }
                }
            }
            // Linear membrane field + constant curvature bending field (w = x^2/2 + xy/3 + y^2/4).
            let mut u = vec![0.0; n];
            for (i, p) in pts.iter().enumerate() {
                let (x, y) = (p[0], p[1]);
                u[6 * i] = 1e-3 * x + 2e-4 * y;
                u[6 * i + 1] = -3e-4 * x + 5e-4 * y;
                u[6 * i + 2] = 1e-3 * (0.5 * x * x + x * y / 3.0 + 0.25 * y * y);
                let wx = 1e-3 * (x + y / 3.0);
                let wy = 1e-3 * (x / 3.0 + 0.5 * y);
                u[6 * i + 3] = wy; // theta_x = dw/dy
                u[6 * i + 4] = -wx; // theta_y = -dw/dx
                u[6 * i + 5] = 0.5 * (-3e-4 - 2e-4);
            }
            let f = kg.matvec(&u);
            let fmax = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let interior = &f[6 * 8..6 * 9];
            for (c, v) in interior.iter().enumerate() {
                assert!(v.abs() < 1e-8 * fmax, "pid {pid} zoffs {zoffs} interior residual comp {c}: {v:e} (fmax {fmax:e})");
            }
        }
    }

    #[test]
    fn consistent_mass_total_and_offset_coupling() {
        let pts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let mut model = base_model(&pts);
        model.params.coupmass = 1;
        let (geom, uset) = build_geometry_and_uset(&model, false).unwrap();
        let q = CQuad4 { eid: 1, pid: 1, g: [1, 2, 3, 4], orient: ShellOrient::Theta(0.0), zoffs: 0.02, ..Default::default() };
        let m = cquad4_matrices(&q, &model, &geom, &uset).unwrap().m.unwrap();
        let mut phi = vec![0.0; 24];
        for i in 0..4 {
            phi[6 * i] = 1.0;
        }
        let mp = m.matvec(&phi);
        let tot: f64 = phi.iter().zip(&mp).map(|(a, b)| a * b).sum();
        assert!((tot - 2700.0 * 0.01 * 2.0).abs() < 1e-9);
        // x-translation couples to theta_y through ZOFFS: mu1 = rho t z0
        let coupling: f64 = (0..4).map(|i| mp[6 * i + 4]).sum();
        assert!((coupling - 2700.0 * 0.01 * 0.02 * 2.0).abs() < 1e-9);
    }

    /// Without an offset, lumped shell mass is translational only: a flat element outside the Basic XY plane
    /// (round-off warping height `h ~ 1e-17`) must keep its rotational mass rows exactly zero.
    #[test]
    fn lumped_mass_rotational_rows_exactly_zero_out_of_xy_plane() {
        for rot in [1.0f64, 30.0, 90.0, 180.0] {
            let r = rot.to_radians();
            let uv = [[0.0, 0.0], [1.0, 0.0], [1.1, 0.9], [-0.1, 1.0]];
            let pts: Vec<[f64; 3]> = uv.iter().map(|p| [p[0], p[1] * r.cos(), p[1] * r.sin()]).collect();
            let model = base_model(&pts);
            let (geom, uset) = build_geometry_and_uset(&model, false).unwrap();
            let q = CQuad4 { eid: 1, pid: 1, g: [1, 2, 3, 4], orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() };
            let t = CTria3 { eid: 2, pid: 1, g: [1, 2, 3], orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() };
            for em in [cquad4_matrices(&q, &model, &geom, &uset).unwrap(), ctria3_matrices(&t, &model, &geom, &uset).unwrap()] {
                let m = em.m.unwrap();
                for i in 0..m.rows {
                    if i % 6 >= 3 {
                        for j in 0..m.cols {
                            assert_eq!(m.data[i * m.cols + j], 0.0, "rot={rot}: M[{i}][{j}] must be exactly 0");
                        }
                    }
                }
            }
        }
    }

    /// Tip deflection of a one-element cantilever strip under a tip shear force, over beam theory.
    fn one_element_cantilever(mid3: Option<u32>, zoffs: f64, order: [usize; 4]) -> f64 {
        let (l, b, t) = (1.0, 0.2, 0.01);
        let mut m = base_model(&[[0.0, 0.0, 0.0], [l, 0.0, 0.0], [l, b, 0.0], [0.0, b, 0.0]]);
        m.materials.get_mut(&1).unwrap().nu = 0.0;
        m.pshells.insert(1, PShell { mid3, ..PShell::isotropic(1, 1, t) });
        let g = order.map(|i| i as u32 + 1);
        m.cquad4s.push(CQuad4 { eid: 1, pid: 1, g, orient: ShellOrient::Theta(0.0), zoffs, ..Default::default() });
        let (geom, uset) = build_geometry_and_uset(&m, false).unwrap();
        let ke = cquad4_matrices(&m.cquad4s[0], &m, &geom, &uset).unwrap().k.unwrap();
        // Grids 1 and 4 are clamped. Grids 2 and 3 keep all but drilling.
        let pos = |grid: usize, c: usize| 6 * order.iter().position(|&o| o == grid).unwrap() + c;
        let free: Vec<usize> = [1, 2].iter().flat_map(|&n| (0..5).map(move |c| (n, c))).map(|(n, c)| pos(n, c)).collect();
        let nf = free.len();
        let (mut k, mut f) = (DMat::zeros(nf, nf), DMat::zeros(nf, 1));
        for i in 0..nf {
            for j in 0..nf {
                k.set(i, j, ke.at(free[i], free[j]));
            }
        }
        f.set(2, 0, 0.5);
        f.set(7, 0, 0.5);
        let u = lu_solve(&k, &f).unwrap();
        let (e, i) = (7.0e10, b * t * t * t / 12.0);
        let shear = if mid3.is_some() { l / (5.0 / 6.0 * 0.5 * e * b * t) } else { 0.0 };
        u.at(2, 0) / (l * l * l / (3.0 * e * i) + shear)
    }

    #[test]
    fn one_quad_bends_as_a_cantilever_beam() {
        // Without the residual bending flexibility this is 3/4.
        for mid3 in [None, Some(1)] {
            for order in [[0, 1, 2, 3], [1, 2, 3, 0], [3, 2, 1, 0]] {
                let r = one_element_cantilever(mid3, 0.0, order);
                assert!((r - 1.0).abs() < 1e-6, "mid3 {mid3:?}, order {order:?}: {r}");
            }
        }
    }

    #[test]
    fn residual_bending_flexibility_ignores_zoffs() {
        for z in [0.0, 0.02] {
            let mut m = base_model(&[]);
            let sec = {
                m.pshells.insert(1, PShell::isotropic(1, 1, 0.01));
                pshell_section(&m, &m.pshells[&1], 0.0, z).unwrap()
            };
            let d = neutral_bending(&sec);
            let want = 7.0e10 * 1e-6 / (12.0 * (1.0 - 0.33 * 0.33));
            assert!((d[0][0] / want - 1.0).abs() < 1e-9, "zoffs {z}: {} vs {want}", d[0][0]);
        }
    }
}
