//! Step 1 (`IFP`, `GP1`–`GP4`, `TA1`): Geometry resolution (`BGPDT` / `CSTM`),
//! `USetTable` construction with typed DOF indices, and mutual-exclusivity validation.

use std::collections::{HashMap, HashSet};

use crate::coord::{CoordSingularityFallback, CoordTable, EYE3};
use crate::model::{DOF_LABELS, Model};
use crate::{GIdx, NastranError, USetMask};

/// Resolved grid geometry & displacement-frame transformation (`GP1` / `BGPDT` / `CSTM`).
#[derive(Clone, Debug)]
pub struct ResolvedGeometry {
    pub coord_table: CoordTable,
    /// Basic coordinates `[X, Y, Z]` per grid index `0..n_grids`.
    pub grid_basic_xyz: Vec<[f64; 3]>,
    /// 3×3 displacement transformation `T_cd` (`u_basic = T_cd * u_cd`) per grid index.
    pub grid_t_cd: Vec<[[f64; 3]; 3]>,
    /// True iff `grid_t_cd[i] != EYE3`.
    pub grid_has_rotated_cd: Vec<bool>,
    /// Mapping `external grid ID -> internal grid index 0..n_grids`.
    pub gid_to_idx: HashMap<u32, usize>,
    /// Mapping `external SPOINT ID -> internal spoint index 0..n_spoints`.
    pub spid_to_idx: HashMap<u32, usize>,
    /// Recorded `CORD2C`/`CORD2S` singularity fallbacks.
    pub coord_fallbacks: Vec<CoordSingularityFallback>,
    /// Detailed warnings emitted for each fallback listing all referencing cards.
    pub warnings: Vec<String>,
}

/// NASTRAN `USET` DOF classification & mapping table produced in Step 1 (`GP4`).
#[derive(Clone, Debug)]
pub struct USetTable {
    pub ng: usize,
    /// `(external_id, comp)` -> `GIdx` (`comp` in `1..=6` for GRID, `1` for SPOINT).
    pub dof_index: HashMap<(u32, u8), GIdx>,
    /// `GIdx` -> `(external_id, comp, is_spoint)`.
    pub index_dof: Vec<(u32, u8, bool)>,
    /// Per-DOF `USET` bitmask (`M`, `SB`, `SG`, `O`, `R`, `L`, `SPOINT`).
    pub masks: Vec<USetMask>,
    pub m_set: Vec<GIdx>,
    pub n_set: Vec<GIdx>,
    pub s_user_set: Vec<GIdx>,
    pub o_user_set: Vec<GIdx>,
    pub r_user_set: Vec<GIdx>,
    /// `GIdx` -> `Option<usize>` index within `n_set`.
    pub g_to_n: Vec<Option<usize>>,
}

impl USetTable {
    /// Human-readable NASTRAN DOF label, e.g. `G1:T1` or `S101`.
    pub fn dof_label(&self, g: GIdx) -> String {
        let (id, comp, is_spoint) = self.index_dof[g.as_usize()];
        if is_spoint {
            format!("S{id}")
        } else {
            format!("G{id}:{}", DOF_LABELS[(comp - 1) as usize])
        }
    }

    /// Resolve a user-referenced `(id, comp)` to `GIdx` (accepting `comp = 0` or `1` for SPOINT).
    pub fn resolve_dof(&self, id: u32, comp: u8, module: &'static str) -> Result<GIdx, NastranError> {
        if let Some(&g) = self.dof_index.get(&(id, comp)) {
            return Ok(g);
        }
        if comp == 0
            && let Some(&g) = self.dof_index.get(&(id, 1))
            && self.masks[g.as_usize()].contains(USetMask::SPOINT)
        {
            return Ok(g);
        }
        Err(NastranError::fatal_2101(
            module,
            format!("Undefined DOF reference ID={id}, component={comp}."),
        ))
    }
}

/// Resolve `GP1` coordinates, validate Step 1 parameters, and build `USetTable` (`GP4`).
pub fn build_geometry_and_uset(
    model: &Model,
    strict_coord_singularity: bool,
) -> Result<(ResolvedGeometry, USetTable), NastranError> {
    // 1. Validate core model parameters (matching sol103_beam.py Step 1)
    if !model.params.wtmass.is_finite() || model.params.wtmass <= 0.0 {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!("PARAM,WTMASS must be > 0 (got {}).", model.params.wtmass),
        ));
    }
    if !model.params.epzero.is_finite()
        || model.params.epzero <= 0.0
        || model.params.epzero >= 1.0
    {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!(
                "PARAM,EPZERO must lie in (0, 1) (got {}).",
                model.params.epzero
            ),
        ));
    }
    if let Some(nd) = model.eigrl.nd
        && nd < 1
    {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!("EIGRL ND must be >= 1 (got {nd})."),
        ));
    }
    if let (Some(v1), Some(v2)) = (model.eigrl.v1, model.eigrl.v2)
        && v1 >= v2
    {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!(
                "EIGRL frequency range invalid: V1 ({v1}) must be strictly less than V2 ({v2})."
            ),
        ));
    }

    // 2. Resolve coordinate systems & grid positions / displacement frames (GP1)
    let coord_table = CoordTable::build(&model.coords)?;
    let n_grids = model.grids.len();
    let mut grid_basic_xyz = Vec::with_capacity(n_grids);
    let mut grid_t_cd = Vec::with_capacity(n_grids);
    let mut grid_has_rotated_cd = Vec::with_capacity(n_grids);
    let mut gid_to_idx = HashMap::with_capacity(n_grids);
    let mut coord_fallbacks = Vec::new();

    for i in 0..n_grids {
        let gid = model.grids.ids[i];
        if gid_to_idx.insert(gid, i).is_some() {
            return Err(NastranError::fatal_2101(
                "GP1",
                format!("Duplicate GRID ID {gid}."),
            ));
        }
        let xyz_cp = [model.grids.x[i], model.grids.y[i], model.grids.z[i]];
        let xyz_basic = coord_table.to_basic(model.grids.cp[i], xyz_cp)?;
        let (t_cd, fb) = coord_table.displacement_frame(
            gid,
            model.grids.cd[i],
            xyz_basic,
            strict_coord_singularity,
        )?;
        if let Some(f) = fb {
            coord_fallbacks.push(f);
        }
        grid_basic_xyz.push(xyz_basic);
        grid_has_rotated_cd.push(t_cd != EYE3);
        grid_t_cd.push(t_cd);
    }

    let mut spid_to_idx = HashMap::with_capacity(model.spoint_ids.len());
    for (i, &spid) in model.spoint_ids.iter().enumerate() {
        if gid_to_idx.contains_key(&spid) {
            return Err(NastranError::fatal_2101(
                "GP1",
                format!("SPOINT ID {spid} collides with existing GRID ID."),
            ));
        }
        if spid_to_idx.insert(spid, i).is_some() {
            return Err(NastranError::fatal_2101(
                "GP1",
                format!("Duplicate SPOINT ID {spid}."),
            ));
        }
    }

    // Emit exhaustive referencing-card warnings for any CORD2C/CORD2S fallback grid
    let warnings = build_coord_fallback_warnings(&coord_fallbacks, model);

    // 3. Build global g-set DOF indexing (6 DOFs per GRID + 1 DOF per SPOINT)
    let ng = n_grids * 6 + model.spoint_ids.len();
    let mut dof_index = HashMap::with_capacity(ng);
    let mut index_dof = Vec::with_capacity(ng);
    let mut masks = vec![USetMask::empty(); ng];

    for i in 0..n_grids {
        let gid = model.grids.ids[i];
        for comp in 1u8..=6u8 {
            let g = GIdx::new(index_dof.len() as u32);
            dof_index.insert((gid, comp), g);
            index_dof.push((gid, comp, false));
        }
    }
    for &spid in &model.spoint_ids {
        let g = GIdx::new(index_dof.len() as u32);
        dof_index.insert((spid, 1), g);
        index_dof.push((spid, 1, true));
        masks[g.as_usize()] |= USetMask::SPOINT;
    }

    let mut uset = USetTable {
        ng,
        dof_index,
        index_dof,
        masks,
        m_set: Vec::new(),
        n_set: Vec::new(),
        s_user_set: Vec::new(),
        o_user_set: Vec::new(),
        r_user_set: Vec::new(),
        g_to_n: vec![None; ng],
    };

    // 4. Classify m-set (MPC dependent DOFs) with full IFP/GP4 validation
    let mut m_flags: HashSet<GIdx> = HashSet::new();
    for (eq_idx, eq) in model.mpcs.iter().enumerate() {
        if eq.terms.is_empty() {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!("MPC #{} has no terms.", eq_idx + 1),
            ));
        }
        let dep = eq.terms[0];
        let dep_g = uset.resolve_dof(dep.gid, dep.comp, "IFP")?;
        if dep.coeff.abs() == 0.0 {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!(
                    "MPC #{} dependent term {} has zero coefficient.",
                    eq_idx + 1,
                    uset.dof_label(dep_g)
                ),
            ));
        }
        let mut seen_in_eq: HashSet<GIdx> = HashSet::with_capacity(eq.terms.len());
        for t in &eq.terms {
            let g = uset.resolve_dof(t.gid, t.comp, "IFP")?;
            if !seen_in_eq.insert(g) {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!(
                        "MPC #{} references DOF {} more than once.",
                        eq_idx + 1,
                        uset.dof_label(g)
                    ),
                ));
            }
        }
        if !m_flags.insert(dep_g) {
            return Err(NastranError::fatal_2101(
                "GP4",
                format!(
                    "DOF {} is listed as dependent (m-set) in multiple MPC equations (MPC #{}).",
                    uset.dof_label(dep_g),
                    eq_idx + 1
                ),
            ));
        }
    }

    // 5. Classify user s-set (GRID PS + SPC cards), o-set (OMIT), r-set (SUPORT)
    let mut s_flags: HashSet<GIdx> = HashSet::new();
    for i in 0..n_grids {
        let ps = model.grids.ps_mask[i];
        if ps != 0 {
            let gid = model.grids.ids[i];
            for comp in 1u8..=6u8 {
                if (ps & (1u8 << (comp - 1))) != 0 {
                    s_flags.insert(uset.resolve_dof(gid, comp, "GP4")?);
                }
            }
        }
    }
    for (id, comps) in &model.spcs {
        for &c in comps {
            s_flags.insert(uset.resolve_dof(*id, c, "GP4")?);
        }
    }

    let mut o_flags: HashSet<GIdx> = HashSet::new();
    for (id, comps) in &model.omits {
        for &c in comps {
            o_flags.insert(uset.resolve_dof(*id, c, "GP4")?);
        }
    }

    let mut r_flags: HashSet<GIdx> = HashSet::new();
    for (id, comps) in &model.suports {
        for &c in comps {
            r_flags.insert(uset.resolve_dof(*id, c, "GP4")?);
        }
    }

    // 6. Enforce NASTRAN GP4 mutual exclusivity among leaf sets (m, s, o, r)
    let set_pairs: [(&HashSet<GIdx>, &str, &HashSet<GIdx>, &str); 6] = [
        (&m_flags, "m-set (MPC dependent)", &s_flags, "s-set (SPC)"),
        (&m_flags, "m-set (MPC dependent)", &o_flags, "o-set (OMIT)"),
        (
            &m_flags,
            "m-set (MPC dependent)",
            &r_flags,
            "r-set (SUPORT)",
        ),
        (&s_flags, "s-set (SPC)", &o_flags, "o-set (OMIT)"),
        (&s_flags, "s-set (SPC)", &r_flags, "r-set (SUPORT)"),
        (&o_flags, "o-set (OMIT)", &r_flags, "r-set (SUPORT)"),
    ];
    for (set_a, name_a, set_b, name_b) in set_pairs {
        let mut overlap: Vec<GIdx> = set_a.intersection(set_b).copied().collect();
        if !overlap.is_empty() {
            overlap.sort_unstable();
            let dofs: Vec<String> = overlap.iter().map(|&g| uset.dof_label(g)).collect();
            return Err(NastranError::fatal_2101(
                "GP4",
                format!(
                    "DOF(s) {} appear in both {} and {}. In NASTRAN, mutually exclusive sets (m, s, o, r) cannot overlap.",
                    dofs.join(", "),
                    name_a,
                    name_b
                ),
            ));
        }
    }

    // 7. Populate sorted set vectors and per-DOF USET bitmasks
    for raw in 0..ng {
        let g = GIdx::new(raw as u32);
        if m_flags.contains(&g) {
            uset.masks[raw] |= USetMask::M;
            uset.m_set.push(g);
        } else {
            let n_idx = uset.n_set.len();
            uset.n_set.push(g);
            uset.g_to_n[raw] = Some(n_idx);
            if s_flags.contains(&g) {
                uset.masks[raw] |= USetMask::SB;
                uset.s_user_set.push(g);
            } else if o_flags.contains(&g) {
                uset.masks[raw] |= USetMask::O;
                uset.o_user_set.push(g);
            } else if r_flags.contains(&g) {
                uset.masks[raw] |= USetMask::R;
                uset.r_user_set.push(g);
            } else {
                uset.masks[raw] |= USetMask::L;
            }
        }
    }

    let geom = ResolvedGeometry {
        coord_table,
        grid_basic_xyz,
        grid_t_cd,
        grid_has_rotated_cd,
        gid_to_idx,
        spid_to_idx,
        coord_fallbacks,
        warnings,
    };
    Ok((geom, uset))
}

fn build_coord_fallback_warnings(
    fallbacks: &[CoordSingularityFallback],
    model: &Model,
) -> Vec<String> {
    let mut warnings = Vec::with_capacity(fallbacks.len());
    for fb in fallbacks {
        let mut refs: Vec<String> = Vec::new();

        // Check GRID permanent PS
        if let Some(pos) = model.grids.ids.iter().position(|&id| id == fb.gid)
            && model.grids.ps_mask[pos] != 0
        {
            refs.push(format!("GRID(PS mask=0x{:02x})", model.grids.ps_mask[pos]));
        }
        // Check SPC / SPC1
        for (idx, (id, comps)) in model.spcs.iter().enumerate() {
            if *id == fb.gid {
                refs.push(format!("SPC#{}(comps={comps:?})", idx + 1));
            }
        }
        // Check MPC
        for (idx, eq) in model.mpcs.iter().enumerate() {
            if eq.terms.iter().any(|t| t.gid == fb.gid) {
                refs.push(format!("MPC#{}", idx + 1));
            }
        }
        // Check OMIT
        for (idx, (id, comps)) in model.omits.iter().enumerate() {
            if *id == fb.gid {
                refs.push(format!("OMIT#{}(comps={comps:?})", idx + 1));
            }
        }
        // Check SUPORT
        for (idx, (id, comps)) in model.suports.iter().enumerate() {
            if *id == fb.gid {
                refs.push(format!("SUPORT#{}(comps={comps:?})", idx + 1));
            }
        }
        // Check output requests
        for req in &model.output_requests {
            refs.push(format!("OUTPUT({req})"));
        }

        let ref_summary = if refs.is_empty() {
            "none".to_string()
        } else {
            refs.join(", ")
        };
        warnings.push(format!(
            "USER WARNING (GP1): GRID {} on {} {}: {}. Referencing cards/requests affected: [{}].",
            fb.gid,
            fb.kind.card_name(),
            fb.cid,
            fb.reason,
            ref_summary
        ));
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coord::{CoordCard, CoordKind};
    use crate::model::{MpcEquation, MpcTerm};

    #[test]
    fn rotated_cord2c_fallback_lists_every_referencing_card() {
        let mut model = Model::default();
        model.coords.push(CoordCard {
            cid: 10,
            kind: CoordKind::Cylindrical,
            rid: 0,
            a: [0.0, 0.0, 0.0],
            b: [1.0, 0.0, 0.0], // rotated Z along Basic +X
            c: [0.0, 1.0, 0.0],
        });
        model.grids.push(1, [0.0, 0.0, 0.0], 0, 10, &[]); // lies on z-axis of CORD2C 10
        model.grids.push(2, [1.0, 2.0, 0.0], 0, 10, &[]); // off-axis
        model.spcs.push((1, vec![1, 2]));
        model.omits.push((1, vec![3]));
        model.suports.push((1, vec![4]));
        model.mpcs.push(MpcEquation {
            terms: vec![
                MpcTerm { gid: 2, comp: 1, coeff: 1.0 },
                MpcTerm { gid: 1, comp: 5, coeff: -1.0 },
            ],
        });
        model.output_requests.push("DISP".to_string());

        let (geom, _uset) = build_geometry_and_uset(&model, false).unwrap();
        assert_eq!(geom.coord_fallbacks.len(), 1);
        assert_eq!(geom.warnings.len(), 1);
        let w = &geom.warnings[0];
        assert!(w.contains("SPC#1"));
        assert!(w.contains("OMIT#1"));
        assert!(w.contains("SUPORT#1"));
        assert!(w.contains("MPC#1"));
        assert!(w.contains("OUTPUT(DISP)"));

        // Strict mode rejects it
        assert!(build_geometry_and_uset(&model, true).is_err());
    }

    #[test]
    fn spoint_integrates_with_uset_and_typed_indices() {
        let mut model = Model::default();
        model.grids.push(1, [0.0, 0.0, 0.0], 0, 0, &[]);
        model.spoint_ids.push(100);
        model.spoint_ids.push(101);
        model.spcs.push((101, vec![1]));

        let (_geom, uset) = build_geometry_and_uset(&model, false).unwrap();
        assert_eq!(uset.ng, 8);
        let g100 = uset.resolve_dof(100, 1, "TEST").unwrap();
        let g101 = uset.resolve_dof(101, 0, "TEST").unwrap();
        assert_eq!(g100.as_usize(), 6);
        assert_eq!(g101.as_usize(), 7);
        assert!(uset.masks[6].contains(USetMask::SPOINT | USetMask::L));
        assert!(uset.masks[7].contains(USetMask::SPOINT | USetMask::SB));
        assert_eq!(uset.dof_label(g100), "S100");
    }

    #[test]
    fn gp4_rejects_overlapping_leaf_sets() {
        let mut model = Model::default();
        model.grids.push(1, [0.0, 0.0, 0.0], 0, 0, &[]);
        model.spcs.push((1, vec![1]));
        model.suports.push((1, vec![1]));
        let err = build_geometry_and_uset(&model, false).unwrap_err();
        assert!(err.to_string().contains("USER FATAL MESSAGE 2101 (GP4)"));
    }
}
