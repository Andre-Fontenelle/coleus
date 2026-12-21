//! NASTRAN coordinate systems (`CORD2R`, `CORD2C`, `CORD2S`) and `GP1` geometry /
//! displacement-frame resolution.
//!
//! Per Autodesk Nastran QRG (`CORD2C` Remark 8), a grid point lying on the $z$-axis
//! ($r = 0$) of a `CORD2C` falls back to the **Basic rectangular displacement frame**
//! (`I_3`). The same fallback is applied to `CORD2S` poles ($\theta \in \{0, \pi\}$).
//! Because this fallback silently redirects local components onto Basic axes for a
//! rotated `CORD2C`/`CORD2S`, every fallback records full diagnostic details and
//! emits warnings listing every referencing card, with an opt-in strict-fatal mode.

use std::collections::{HashMap, HashSet};

use crate::NastranError;

/// Coordinate system type (`CORD2R`, `CORD2C`, `CORD2S`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CoordKind {
    Rectangular,
    Cylindrical,
    Spherical,
}

impl CoordKind {
    pub const fn card_name(self) -> &'static str {
        match self {
            Self::Rectangular => "CORD2R",
            Self::Cylindrical => "CORD2C",
            Self::Spherical => "CORD2S",
        }
    }
}

/// Raw `CORD2R` / `CORD2C` / `CORD2S` definition using three points `A`, `B`, `C`
/// specified in reference coordinate system `rid` (`0` = Basic).
#[derive(Copy, Clone, Debug)]
pub struct CoordCard {
    pub cid: u32,
    pub kind: CoordKind,
    /// Reference coordinate system ID (`0` = Basic).
    pub rid: u32,
    /// Origin point A in `rid`.
    pub a: [f64; 3],
    /// Point B on local +Z axis in `rid`.
    pub b: [f64; 3],
    /// Point C in local X-Z half-plane (+X side) in `rid`.
    pub c: [f64; 3],
}

/// Resolved orthonormal frame of a coordinate system expressed in the Basic frame.
#[derive(Copy, Clone, Debug)]
pub struct ResolvedCoord {
    pub cid: u32,
    pub kind: CoordKind,
    /// Origin in Basic coordinates.
    pub origin_basic: [f64; 3],
    /// Orthonormal basis columns `[e1, e2, e3]` stored row-major `basis[row][col]`
    /// so `v_basic = basis * v_local`.
    pub basis: [[f64; 3]; 3],
}

/// Record emitted whenever a `CORD2C` z-axis or `CORD2S` pole singularity triggers
/// fallback to the Basic rectangular displacement frame.
#[derive(Clone, Debug)]
pub struct CoordSingularityFallback {
    pub gid: u32,
    pub cid: u32,
    pub kind: CoordKind,
    pub reason: &'static str,
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn mat3_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_t_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_mul_mat(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub const EYE3: [[f64; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

impl ResolvedCoord {
    /// Convert a point given in this coordinate system's native coordinates into Basic `(X, Y, Z)`:
    /// - `CORD2R`: `(x, y, z)`
    /// - `CORD2C`: `(r, theta_deg, z)`
    /// - `CORD2S`: `(r, theta_deg, phi_deg)` (theta from +Z, phi from +X in XY plane)
    pub fn point_to_basic(&self, local: [f64; 3]) -> [f64; 3] {
        let cart_local = match self.kind {
            CoordKind::Rectangular => local,
            CoordKind::Cylindrical => {
                let r = local[0];
                let th = local[1].to_radians();
                let z = local[2];
                [r * th.cos(), r * th.sin(), z]
            }
            CoordKind::Spherical => {
                let r = local[0];
                let th = local[1].to_radians();
                let ph = local[2].to_radians();
                let st = th.sin();
                [r * st * ph.cos(), r * st * ph.sin(), r * th.cos()]
            }
        };
        add3(self.origin_basic, mat3_mul_vec(&self.basis, cart_local))
    }

    /// Compute the 3×3 orthonormal displacement transformation matrix `T_cd` (columns are
    /// local displacement unit vectors in Basic, so `u_basic = T_cd * u_cd`) at `xyz_basic`.
    ///
    /// Returns `(T_cd, Option<CoordSingularityFallback>)`. When `strict_singularity` is
    /// true, a `CORD2C` z-axis or `CORD2S` pole returns `Err(NastranError::Fatal)`.
    pub fn displacement_frame(
        &self,
        gid: u32,
        xyz_basic: [f64; 3],
        strict_singularity: bool,
    ) -> Result<([[f64; 3]; 3], Option<CoordSingularityFallback>), NastranError> {
        match self.kind {
            CoordKind::Rectangular => Ok((self.basis, None)),
            CoordKind::Cylindrical => {
                let rel_local = mat3_t_mul_vec(&self.basis, sub3(xyz_basic, self.origin_basic));
                let r = (rel_local[0] * rel_local[0] + rel_local[1] * rel_local[1]).sqrt();
                let ref_scale = rel_local[2].abs().max(1.0);
                if r <= 1e-12 * ref_scale {
                    if strict_singularity {
                        return Err(NastranError::fatal_2101(
                            "GP1",
                            format!(
                                "GRID {gid} lies on the singular z-axis (r={r:.3e}) of CORD2C {cid} (strict_coord_singularity=true)",
                                cid = self.cid
                            ),
                        ));
                    }
                    // Autodesk Nastran QRG CORD2C Remark 8: fall back to Basic rectangular frame.
                    return Ok((
                        EYE3,
                        Some(CoordSingularityFallback {
                            gid,
                            cid: self.cid,
                            kind: CoordKind::Cylindrical,
                            reason: "GRID lies on CORD2C z-axis (r = 0); falling back to Basic rectangular displacement frame (CORD2C Remark 8)",
                        }),
                    ));
                }
                let c = rel_local[0] / r;
                let s = rel_local[1] / r;
                // Local (e_r, e_theta, e_z) expressed in this CORD2C's Cartesian basis
                let rot_local = [
                    [c, -s, 0.0],
                    [s, c, 0.0],
                    [0.0, 0.0, 1.0],
                ];
                Ok((mat3_mul_mat(&self.basis, &rot_local), None))
            }
            CoordKind::Spherical => {
                let rel_local = mat3_t_mul_vec(&self.basis, sub3(xyz_basic, self.origin_basic));
                let rho = norm3(rel_local);
                let r_xy = (rel_local[0] * rel_local[0] + rel_local[1] * rel_local[1]).sqrt();
                if rho <= 1e-12 || r_xy <= 1e-12 * rho.max(1.0) {
                    if strict_singularity {
                        return Err(NastranError::fatal_2101(
                            "GP1",
                            format!(
                                "GRID {gid} lies on the singular pole (r={rho:.3e}, r_xy={r_xy:.3e}) of CORD2S {cid} (strict_coord_singularity=true)",
                                cid = self.cid
                            ),
                        ));
                    }
                    return Ok((
                        EYE3,
                        Some(CoordSingularityFallback {
                            gid,
                            cid: self.cid,
                            kind: CoordKind::Spherical,
                            reason: "GRID lies on CORD2S pole (theta = 0 or pi); falling back to Basic rectangular displacement frame (documented assumption)",
                        }),
                    ));
                }
                let ct = rel_local[2] / rho;
                let st = r_xy / rho;
                let cp = rel_local[0] / r_xy;
                let sp = rel_local[1] / r_xy;
                // Columns: e_r, e_theta, e_phi in this CORD2S's Cartesian basis
                let rot_local = [
                    [st * cp, ct * cp, -sp],
                    [st * sp, ct * sp, cp],
                    [ct, -st, 0.0],
                ];
                Ok((mat3_mul_mat(&self.basis, &rot_local), None))
            }
        }
    }
}

/// Resolved table of all coordinate systems (`GP1`), with cycle detection and
/// nested `RID` resolution.
#[derive(Clone, Debug, Default)]
pub struct CoordTable {
    resolved: HashMap<u32, ResolvedCoord>,
}

impl CoordTable {
    /// Resolve all `CoordCard` entries into Basic-frame `ResolvedCoord` entries.
    pub fn build(cards: &[CoordCard]) -> Result<Self, NastranError> {
        let mut raw: HashMap<u32, CoordCard> = HashMap::with_capacity(cards.len());
        for &c in cards {
            if c.cid == 0 {
                return Err(NastranError::fatal_2101(
                    "GP1",
                    "Coordinate system ID 0 is reserved for the Basic rectangular frame.",
                ));
            }
            if raw.insert(c.cid, c).is_some() {
                return Err(NastranError::fatal_2101(
                    "GP1",
                    format!("Duplicate coordinate system ID {}.", c.cid),
                ));
            }
        }

        let mut resolved: HashMap<u32, ResolvedCoord> = HashMap::with_capacity(cards.len());
        let mut visiting: HashSet<u32> = HashSet::new();

        for &cid in raw.keys() {
            resolve_one(cid, &raw, &mut resolved, &mut visiting)?;
        }

        Ok(Self { resolved })
    }

    pub fn get(&self, cid: u32) -> Option<&ResolvedCoord> {
        self.resolved.get(&cid)
    }

    /// Convert a grid point in coordinate system `cp` (`0` = Basic) to Basic `(X, Y, Z)`.
    pub fn to_basic(&self, cp: u32, xyz: [f64; 3]) -> Result<[f64; 3], NastranError> {
        if cp == 0 {
            return Ok(xyz);
        }
        let cs = self.resolved.get(&cp).ok_or_else(|| {
            NastranError::fatal_2101(
                "GP1",
                format!("Undefined input coordinate system CP={cp}."),
            )
        })?;
        Ok(cs.point_to_basic(xyz))
    }

    /// Resolve displacement frame `T_cd` at `xyz_basic` for `cd` (`0` = Basic).
    pub fn displacement_frame(
        &self,
        gid: u32,
        cd: u32,
        xyz_basic: [f64; 3],
        strict_singularity: bool,
    ) -> Result<([[f64; 3]; 3], Option<CoordSingularityFallback>), NastranError> {
        if cd == 0 {
            return Ok((EYE3, None));
        }
        let cs = self.resolved.get(&cd).ok_or_else(|| {
            NastranError::fatal_2101(
                "GP1",
                format!("Undefined displacement coordinate system CD={cd} on GRID {gid}."),
            )
        })?;
        cs.displacement_frame(gid, xyz_basic, strict_singularity)
    }
}

fn resolve_one(
    cid: u32,
    raw: &HashMap<u32, CoordCard>,
    resolved: &mut HashMap<u32, ResolvedCoord>,
    visiting: &mut HashSet<u32>,
) -> Result<ResolvedCoord, NastranError> {
    if let Some(&done) = resolved.get(&cid) {
        return Ok(done);
    }
    if !visiting.insert(cid) {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("Cyclic coordinate system RID reference detected involving CID {cid}."),
        ));
    }
    let card = *raw.get(&cid).ok_or_else(|| {
        NastranError::fatal_2101("GP1", format!("Undefined reference coordinate system RID={cid}."))
    })?;

    let (a_b, b_b, c_b) = if card.rid == 0 {
        (card.a, card.b, card.c)
    } else {
        let parent = resolve_one(card.rid, raw, resolved, visiting)?;
        (
            parent.point_to_basic(card.a),
            parent.point_to_basic(card.b),
            parent.point_to_basic(card.c),
        )
    };

    let z_raw = sub3(b_b, a_b);
    let z_norm = norm3(z_raw);
    if z_norm <= 1e-15 {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("{} {cid}: points A and B are coincident.", card.kind.card_name()),
        ));
    }
    let e3 = [z_raw[0] / z_norm, z_raw[1] / z_norm, z_raw[2] / z_norm];

    let ac = sub3(c_b, a_b);
    let y_raw = cross3(e3, ac);
    let y_norm = norm3(y_raw);
    if y_norm <= 1e-12 * norm3(ac).max(1.0) {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("{} {cid}: points A, B, C are collinear.", card.kind.card_name()),
        ));
    }
    let e2 = [y_raw[0] / y_norm, y_raw[1] / y_norm, y_raw[2] / y_norm];
    let e1 = cross3(e2, e3);

    let basis = [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ];

    let out = ResolvedCoord {
        cid,
        kind: card.kind,
        origin_basic: a_b,
        basis,
    };
    visiting.remove(&cid);
    resolved.insert(cid, out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_cord2c_off_axis_and_on_axis_fallback_and_strict_mode() {
        // Rotated CORD2C whose local Z axis points along Basic +X, local X along Basic +Y
        let card = CoordCard {
            cid: 10,
            kind: CoordKind::Cylindrical,
            rid: 0,
            a: [1.0, 2.0, 3.0],
            b: [2.0, 2.0, 3.0], // local +Z = Basic +X
            c: [1.0, 3.0, 3.0], // local +X = Basic +Y (so local +Y = Basic +Z)
        };
        let table = CoordTable::build(&[card]).unwrap();

        // Point at r=2, theta=90 deg, z=5 => local cart (0, 2, 5) => Basic (1+5, 2+0, 3+2) = (6, 2, 5)
        let p_basic = table.to_basic(10, [2.0, 90.0, 5.0]).unwrap();
        assert!((p_basic[0] - 6.0).abs() < 1e-12);
        assert!((p_basic[1] - 2.0).abs() < 1e-12);
        assert!((p_basic[2] - 5.0).abs() < 1e-12);

        // Off-axis displacement frame at theta=90 deg:
        // e_r = local +Y = Basic +Z; e_theta = local -X = Basic -Y; e_z = local +Z = Basic +X
        let (t_cd, fb) = table.displacement_frame(1, 10, p_basic, true).unwrap();
        assert!(fb.is_none());
        // Column 0 (e_r) == [0, 0, 1], Column 1 (e_theta) == [0, -1, 0], Column 2 (e_z) == [1, 0, 0]
        assert!((t_cd[2][0] - 1.0).abs() < 1e-12);
        assert!((t_cd[1][1] + 1.0).abs() < 1e-12);
        assert!((t_cd[0][2] - 1.0).abs() < 1e-12);

        // On z-axis (r = 0, z = 4): Basic (5, 2, 3)
        let p_axis = [5.0, 2.0, 3.0];
        let (t_fb, fb_info) = table.displacement_frame(2, 10, p_axis, false).unwrap();
        assert_eq!(t_fb, EYE3);
        let info = fb_info.expect("expected CORD2C z-axis fallback record");
        assert_eq!(info.gid, 2);
        assert_eq!(info.cid, 10);
        assert_eq!(info.kind, CoordKind::Cylindrical);

        // Strict mode must reject the singularity with FATAL 2101
        let err = table.displacement_frame(2, 10, p_axis, true).unwrap_err();
        assert!(err.to_string().contains("USER FATAL MESSAGE 2101 (GP1)"));
    }

    #[test]
    fn cord2s_pole_fallback_and_strict_mode() {
        let card = CoordCard {
            cid: 20,
            kind: CoordKind::Spherical,
            rid: 0,
            a: [0.0, 0.0, 0.0],
            b: [0.0, 0.0, 1.0],
            c: [1.0, 0.0, 0.0],
        };
        let table = CoordTable::build(&[card]).unwrap();

        // Equator at theta=90 deg, phi=0 deg => (r, 0, 0)
        let p_eq = table.to_basic(20, [3.0, 90.0, 0.0]).unwrap();
        assert!((p_eq[0] - 3.0).abs() < 1e-12);
        let (t_eq, fb_eq) = table.displacement_frame(1, 20, p_eq, true).unwrap();
        assert!(fb_eq.is_none());
        // e_r = +X, e_theta = -Z, e_phi = +Y
        assert!((t_eq[0][0] - 1.0).abs() < 1e-12);
        assert!((t_eq[2][1] + 1.0).abs() < 1e-12);
        assert!((t_eq[1][2] - 1.0).abs() < 1e-12);

        // North pole (0, 0, 3): triggers Basic fallback
        let (t_pole, fb_pole) = table.displacement_frame(2, 20, [0.0, 0.0, 3.0], false).unwrap();
        assert_eq!(t_pole, EYE3);
        assert!(fb_pole.is_some());
        assert!(table.displacement_frame(2, 20, [0.0, 0.0, 3.0], true).is_err());
    }

    #[test]
    fn cyclic_coord_reference_rejected() {
        let c1 = CoordCard {
            cid: 1,
            kind: CoordKind::Rectangular,
            rid: 2,
            a: [0.0; 3],
            b: [0.0, 0.0, 1.0],
            c: [1.0, 0.0, 0.0],
        };
        let c2 = CoordCard {
            cid: 2,
            kind: CoordKind::Rectangular,
            rid: 1,
            a: [0.0; 3],
            b: [0.0, 0.0, 1.0],
            c: [1.0, 0.0, 0.0],
        };
        let err = CoordTable::build(&[c1, c2]).unwrap_err();
        assert!(err.to_string().contains("Cyclic"));
    }
}
