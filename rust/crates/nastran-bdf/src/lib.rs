//! Memory-mapped NASTRAN BDF parser (`IFP`) producing [`nastran_core::DeckRequest`]
//! and [`nastran_core::Model`].
//!
//! Supports:
//! - Memory-mapped file I/O (`memmap2`) with relative & cycle-checked `INCLUDE`
//! - Executive Control (`SOL 103`), Case Control (`TITLE`, `SUBCASE`, `METHOD`, `SPC`,
//!   `MPC`, `SUPORT1`, `DISP`, `SPCFORCES`, `ELFORCE`, `MEFFMASS`, global & subcase `PARAM`)
//! - Bulk Data small-field (8-char), large-field (16-char `*`), and free-field (`,`)
//!   with explicit (`+TAG`/`*TAG`) and implicit/blank continuations and NASTRAN implicit
//!   exponent floats (`1.0-5`, `1.-5`, `1.5D-4`)
//! - Cards: `GRID` (+ `PS`), `SPOINT` (+ `THRU`), `CORD2R/C/S`, `MAT1`, `MAT8`, `PBAR`,
//!   `CBAR` (+ orientation grid `G0`), `CONM2`, `SPC`, `SPC1` (+ `THRU`), `SPCADD`,
//!   `MPC`, `MPCADD`, `OMIT`, `OMIT1` (+ `THRU`), `SUPORT`, `SUPORT1`, `EIGRL`, `PARAM`
//!   (incl. `K6ROT`).
//! - Phase 3 element cards: `PROD`/`CROD`/`CONROD`, `PELAS`/`CELAS1`/`CELAS2`,
//!   `PBUSH`/`CBUSH`, `PBEAM` (end-station average; taper warns) / `CBEAM` (`OFFT=GGG` only,
//!   `PA`/`PB`, `WA`/`WB`, warping `SA`/`SB`), `PSHELL` (no `MID4`) / `PCOMP` (+ `SYM`),
//!   `CQUAD4`/`CTRIA3` (`THETA` or `MCID`, `ZOFFS`), `PSOLID`, `CHEXA` (8/20), `CPENTA` (6/15),
//!   `CTETRA` (4/10), `RBE2`, `RBE3` (no `UM`). Orientation vectors are read in `GA`'s `CD`
//!   frame. Case Control adds `STRESS`/`ELSTRESS` and `RIGID`.

pub mod case_control;
pub mod lexer;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use nastran_core::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CSolid, CTria3, Conm2, CoordCard, CoordKind,
    DeckRequest, EigrlCard, Mat1, Mat8, Model, ModelParams, MpcEquation, MpcTerm, NastranError,
    NormMethod, Orient, PBar, PBeam, PBush, PComp, PElas, PRod, PShell, PSolid, Ply, Rbe2, Rbe3,
    Rbe3Group, ShellOrient, SolidKind, SubcaseSpec,
};

use crate::case_control::{CaseControlBlock, apply_param, parse_case_control};
use crate::lexer::{
    RawCard, lex_deck, parse_dof_comps, parse_nastran_f64, parse_nastran_i32, parse_nastran_u32,
    parse_opt_f64, parse_some_f64, read_file_lines_with_includes, read_str_lines_with_includes,
};

/// Parse a NASTRAN `.bdf` / `.dat` file via `memmap2` into a multi-`SUBCASE` [`DeckRequest`].
pub fn parse_bdf_file(path: &Path) -> Result<DeckRequest, NastranError> {
    let lines = read_file_lines_with_includes(path)?;
    parse_lines_to_deck(&lines)
}

/// Parse an in-memory NASTRAN BDF string (resolving optional `INCLUDE` relative to `base_dir`).
pub fn parse_bdf_str(content: &str, base_dir: Option<&Path>) -> Result<DeckRequest, NastranError> {
    let lines = read_str_lines_with_includes(content, base_dir)?;
    parse_lines_to_deck(&lines)
}

/// Convenience helper: parse a single-subcase `.bdf` file directly into a [`Model`].
pub fn parse_bdf_file_single(path: &Path) -> Result<Model, NastranError> {
    let deck = parse_bdf_file(path)?;
    deck_to_first_model(&deck)
}

/// Materialize a specific [`SubcaseSpec`] on top of `deck.base_model` into a ready-to-solve [`Model`].
pub fn materialize_subcase_model(deck: &DeckRequest, sc: &SubcaseSpec) -> Model {
    let mut m = deck.base_model.clone();
    m.title = if sc.label.is_empty() {
        deck.title.clone()
    } else {
        format!("{} - {}", deck.title, sc.label)
    };
    m.spcs.extend(sc.spcs.iter().cloned());
    m.mpcs = sc.mpcs.clone();
    m.suports.extend(sc.suports.iter().cloned());
    m.eigrl = sc.eigrl;
    m.params = sc.params;
    m.output_requests = sc.output_requests.clone();
    m
}

fn deck_to_first_model(deck: &DeckRequest) -> Result<Model, NastranError> {
    let sc = deck.subcases.first().ok_or_else(|| {
        NastranError::fatal_2101("IFP", "Deck contains no active subcases.")
    })?;
    Ok(materialize_subcase_model(deck, sc))
}

/// Expand a `SPCADD` / `MPCADD` set hierarchy recursively with cycle detection.
fn expand_add_set(
    sid: u32,
    add_map: &HashMap<u32, Vec<u32>>,
    visiting: &mut HashSet<u32>,
    out_sids: &mut Vec<u32>,
    kind: &str,
) -> Result<(), NastranError> {
    if !visiting.insert(sid) {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!("Cyclic {kind}ADD reference detected at SID={sid}."),
        ));
    }
    if let Some(children) = add_map.get(&sid) {
        for &child in children {
            expand_add_set(child, add_map, visiting, out_sids, kind)?;
        }
    } else if !out_sids.contains(&sid) {
        out_sids.push(sid);
    }
    visiting.remove(&sid);
    Ok(())
}

/// Orientation specification awaiting full `GRID`/`CORD` resolution.
enum CBarOrient {
    /// Vector components in the displacement frame of `GA`.
    Vec([f64; 3]),
    /// Orientation grid `G0` (vector from `GA` to `G0`).
    Grid(u32),
}

#[derive(Copy, Clone)]
enum OrientTarget {
    CBar(usize),
    CBeam(usize),
    CBush(usize),
}

/// 1D element orientation resolved after all Bulk Data is read.
struct PendingOrient {
    target: OrientTarget,
    card: &'static str,
    eid: u32,
    ga: u32,
    spec: CBarOrient,
}

fn parse_lines_to_deck(lines: &[(usize, String)]) -> Result<DeckRequest, NastranError> {
    let lexed = lex_deck(lines)?;
    let cc = parse_case_control(&lexed.case_control_lines)?;

    let mut warnings = lexed.warnings;
    let mut base = Model::default();
    base.title = cc.title.clone();

    let mut pending_orients: Vec<PendingOrient> = Vec::new();
    let mut grid_coords: HashMap<u32, (u32, [f64; 3])> = HashMap::new();
    let mut spc_sets: HashMap<u32, Vec<(u32, Vec<u8>)>> = HashMap::new();
    let mut spcadd_sets: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut mpc_sets: HashMap<u32, Vec<MpcEquation>> = HashMap::new();
    let mut mpcadd_sets: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut suport1_sets: HashMap<u32, Vec<(u32, Vec<u8>)>> = HashMap::new();
    let mut eigrl_sets: HashMap<u32, EigrlCard> = HashMap::new();
    let mut bulk_params = ModelParams::default();

    for card in &lexed.bulk_cards {
        parse_bulk_card(
            card,
            &mut base,
            &mut pending_orients,
            &mut grid_coords,
            &mut spc_sets,
            &mut spcadd_sets,
            &mut mpc_sets,
            &mut mpcadd_sets,
            &mut suport1_sets,
            &mut eigrl_sets,
            &mut bulk_params,
            &mut warnings,
        )?;
    }

    // Resolve 1D orientation vectors (X in GA's displacement frame, or G0) into Basic.
    if !pending_orients.is_empty() {
        let ct = nastran_core::CoordTable::build(&base.coords)?;
        let mut grid_cd: HashMap<u32, u32> = HashMap::with_capacity(base.grids.len());
        for i in 0..base.grids.len() {
            grid_cd.insert(base.grids.ids[i], base.grids.cd[i]);
        }
        let basic_of = |gid: u32, card: &str, eid: u32| -> Result<[f64; 3], NastranError> {
            let &(cp, x) = grid_coords.get(&gid).ok_or_else(|| {
                NastranError::fatal_2101("IFP", format!("{card} {eid} references undefined GRID {gid}."))
            })?;
            ct.to_basic(cp, x)
        };
        for po in pending_orients {
            let pa = basic_of(po.ga, po.card, po.eid)?;
            let v = match po.spec {
                CBarOrient::Vec(x) => {
                    let cd = grid_cd.get(&po.ga).copied().unwrap_or(0);
                    if cd == 0 {
                        x
                    } else {
                        let (t, _) = ct.displacement_frame(po.ga, cd, pa, false)?;
                        [
                            t[0][0] * x[0] + t[0][1] * x[1] + t[0][2] * x[2],
                            t[1][0] * x[0] + t[1][1] * x[1] + t[1][2] * x[2],
                            t[2][0] * x[0] + t[2][1] * x[1] + t[2][2] * x[2],
                        ]
                    }
                }
                CBarOrient::Grid(g0) => {
                    let p0 = basic_of(g0, po.card, po.eid)?;
                    [p0[0] - pa[0], p0[1] - pa[1], p0[2] - pa[2]]
                }
            };
            match po.target {
                OrientTarget::CBar(i) => base.cbars[i].v = v,
                OrientTarget::CBeam(i) => base.cbeams[i].v = v,
                OrientTarget::CBush(i) => base.cbushes[i].orient = Orient::Vector(v),
            }
        }
    }

    if let Some(r) = cc.rigid.as_deref() {
        match r {
            "LINEAR" | "LGELIM" => {}
            "LAGRAN" => warnings.push(
                "RIGID=LAGRAN: rigid elements are eliminated exactly (identical eigenpairs for linear SOL 103); Lagrange-multiplier augmentation is not implemented.".to_string(),
            ),
            other => warnings.push(format!("Ignoring unrecognized RIGID={other} (using exact elimination).")),
        }
    }

    // Materialize subcases (or 1 default subcase if none explicitly declared)
    let raw_subcases: Vec<CaseControlBlock> = if cc.subcases.is_empty() {
        let mut sc = cc.global.clone();
        sc.id = 1;
        if sc.label.is_empty() {
            sc.label = "DEFAULT".to_string();
        }
        vec![sc]
    } else {
        cc.subcases
    };

    let mut subcases = Vec::with_capacity(raw_subcases.len());
    for sc in raw_subcases {
        // Resolve PARAM precedence: Bulk Data < Case Control global < Case Control subcase
        let mut sc_params = bulk_params;
        for (k, v) in &cc.global.param_overrides {
            apply_param(&mut sc_params, k, v, &mut warnings)?;
        }
        for (k, v) in &sc.param_overrides {
            apply_param(&mut sc_params, k, v, &mut warnings)?;
        }

        // Resolve SPC set (after SPCADD expansion)
        let mut resolved_spcs = Vec::new();
        if let Some(spc_sid) = sc.spc_sid {
            let mut leaf_sids = Vec::new();
            expand_add_set(spc_sid, &spcadd_sets, &mut HashSet::new(), &mut leaf_sids, "SPC")?;
            for leaf in leaf_sids {
                if let Some(entries) = spc_sets.get(&leaf) {
                    resolved_spcs.extend(entries.iter().cloned());
                } else {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("SUBCASE {} references undefined SPC set {leaf}.", sc.id),
                    ));
                }
            }
        }

        // Resolve MPC set (after MPCADD expansion)
        let mut resolved_mpcs = Vec::new();
        if let Some(mpc_sid) = sc.mpc_sid {
            let mut leaf_sids = Vec::new();
            expand_add_set(mpc_sid, &mpcadd_sets, &mut HashSet::new(), &mut leaf_sids, "MPC")?;
            for leaf in leaf_sids {
                if let Some(entries) = mpc_sets.get(&leaf) {
                    resolved_mpcs.extend(entries.iter().cloned());
                } else {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("SUBCASE {} references undefined MPC set {leaf}.", sc.id),
                    ));
                }
            }
        }

        // Resolve SUPORT1 set (merged with global bulk SUPORT inside base_model)
        let mut resolved_suports = Vec::new();
        if let Some(sup_sid) = sc.suport1_sid {
            if let Some(entries) = suport1_sets.get(&sup_sid) {
                resolved_suports.extend(entries.iter().cloned());
            } else {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("SUBCASE {} references undefined SUPORT1 set {sup_sid}.", sc.id),
                ));
            }
        }

        // Resolve METHOD = EIGRL
        let eigrl = if let Some(mid) = sc.method_sid {
            *eigrl_sets.get(&mid).ok_or_else(|| {
                NastranError::fatal_2101(
                    "IFP",
                    format!("SUBCASE {} references undefined METHOD (EIGRL) set {mid}.", sc.id),
                )
            })?
        } else if eigrl_sets.len() == 1 {
            *eigrl_sets.values().next().unwrap()
        } else {
            EigrlCard::default()
        };

        subcases.push(SubcaseSpec {
            id: sc.id,
            label: sc.label,
            mpc_sid: sc.mpc_sid,
            spc_sid: sc.spc_sid,
            method_sid: sc.method_sid,
            suport1_sid: sc.suport1_sid,
            spcs: resolved_spcs,
            mpcs: resolved_mpcs,
            suports: resolved_suports,
            eigrl,
            params: sc_params,
            output_requests: sc.output_requests,
        });
    }

    Ok(DeckRequest {
        title: cc.title,
        sol: lexed.sol,
        base_model: base,
        subcases,
        parse_warnings: warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_bulk_card(
    card: &RawCard,
    base: &mut Model,
    pending_orients: &mut Vec<PendingOrient>,
    grid_coords: &mut HashMap<u32, (u32, [f64; 3])>,
    spc_sets: &mut HashMap<u32, Vec<(u32, Vec<u8>)>>,
    spcadd_sets: &mut HashMap<u32, Vec<u32>>,
    mpc_sets: &mut HashMap<u32, Vec<MpcEquation>>,
    mpcadd_sets: &mut HashMap<u32, Vec<u32>>,
    suport1_sets: &mut HashMap<u32, Vec<(u32, Vec<u8>)>>,
    eigrl_sets: &mut HashMap<u32, EigrlCard>,
    bulk_params: &mut ModelParams,
    warnings: &mut Vec<String>,
) -> Result<(), NastranError> {
    let f = &card.fields;
    let get = |idx: usize| f.get(idx).map(|s| s.trim()).unwrap_or("");

    match card.name.as_str() {
        "GRID" => {
            let gid = parse_nastran_u32(get(0))?;
            let cp = if get(1).is_empty() { 0 } else { parse_nastran_u32(get(1))? };
            let x1 = parse_opt_f64(f, 2, 0.0)?;
            let x2 = parse_opt_f64(f, 3, 0.0)?;
            let x3 = parse_opt_f64(f, 4, 0.0)?;
            let cd = if get(5).is_empty() { 0 } else { parse_nastran_u32(get(5))? };
            let ps_str = get(6);
            let ps_comps = if ps_str.is_empty() {
                Vec::new()
            } else {
                parse_dof_comps(ps_str)?
            };
            base.grids.push(gid, [x1, x2, x3], cp, cd, &ps_comps);
            grid_coords.insert(gid, (cp, [x1, x2, x3]));
        }
        "SPOINT" => {
            parse_id_list_with_thru(f, 0, &mut base.spoint_ids)?;
        }
        "CORD2R" | "CORD2C" | "CORD2S" => {
            let kind = match card.name.as_str() {
                "CORD2R" => CoordKind::Rectangular,
                "CORD2C" => CoordKind::Cylindrical,
                _ => CoordKind::Spherical,
            };
            let cid = parse_nastran_u32(get(0))?;
            let rid = if get(1).is_empty() { 0 } else { parse_nastran_u32(get(1))? };
            let a = [
                parse_opt_f64(f, 2, 0.0)?,
                parse_opt_f64(f, 3, 0.0)?,
                parse_opt_f64(f, 4, 0.0)?,
            ];
            let b = [
                parse_opt_f64(f, 5, 0.0)?,
                parse_opt_f64(f, 6, 0.0)?,
                parse_opt_f64(f, 7, 0.0)?,
            ];
            let c = [
                parse_opt_f64(f, 8, 0.0)?,
                parse_opt_f64(f, 9, 0.0)?,
                parse_opt_f64(f, 10, 0.0)?,
            ];
            base.coords.push(CoordCard { cid, rid, kind, a, b, c });
        }
        "MAT1" => {
            let mid = parse_nastran_u32(get(0))?;
            let e_opt = parse_some_f64(f, 1)?;
            let g_opt = parse_some_f64(f, 2)?;
            let nu_opt = parse_some_f64(f, 3)?;
            let rho = parse_opt_f64(f, 4, 0.0)?;
            let (e, _g, nu) = match (e_opt, g_opt, nu_opt) {
                (Some(e), Some(g), Some(nu)) => (e, g, nu),
                (Some(e), None, Some(nu)) => (e, e / (2.0 * (1.0 + nu)), nu),
                (Some(e), Some(g), None) => (e, g, e / (2.0 * g) - 1.0),
                (None, Some(g), Some(nu)) => (2.0 * g * (1.0 + nu), g, nu),
                (Some(e), None, None) => (e, e / 2.6, 0.3),
                _ => {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("MAT1 {mid} (line {}) missing elastic constants.", card.line_no),
                    ));
                }
            };
            base.materials.insert(mid, Mat1 { mid, e, nu, rho });
        }
        "PBAR" => {
            let pid = parse_nastran_u32(get(0))?;
            let mid = parse_nastran_u32(get(1))?;
            let area = parse_opt_f64(f, 2, 0.0)?;
            let iz = parse_opt_f64(f, 3, 0.0)?;
            let iy = parse_opt_f64(f, 4, 0.0)?;
            let j = parse_opt_f64(f, 5, 0.0)?;
            let _nsm = parse_opt_f64(f, 6, 0.0)?;
            // Cont 1 (fields 8..15): C1..E2; Cont 2 (fields 16..18): K1, K2, I12
            let k1 = parse_some_f64(f, 16)?;
            let k2 = parse_some_f64(f, 17)?;
            base.pbars.insert(
                pid,
                PBar {
                    pid,
                    mid,
                    area,
                    iz,
                    iy,
                    j,
                    k1,
                    k2,
                },
            );
        }
        "CBAR" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? };
            let ga = parse_nastran_u32(get(2))?;
            let gb = parse_nastran_u32(get(3))?;
            let spec = parse_orient_spec(f, 4)?;
            pending_orients.push(PendingOrient { target: OrientTarget::CBar(base.cbars.len()), card: "CBAR", eid, ga, spec });
            base.cbars.push(CBar { eid, pid, ga, gb, v: [0.0; 3] });
        }
        "CONM2" => {
            let eid = parse_nastran_u32(get(0))?;
            let gid = parse_nastran_u32(get(1))?;
            let cid_i = if get(2).is_empty() { 0 } else { parse_nastran_i32(get(2))? };
            let cid = cid_i.max(0) as u32;
            let m = parse_opt_f64(f, 3, 0.0)?;
            let x1 = parse_opt_f64(f, 4, 0.0)?;
            let x2 = parse_opt_f64(f, 5, 0.0)?;
            let x3 = parse_opt_f64(f, 6, 0.0)?;
            // Continuation fields 8..13: I11, I21, I22, I31, I32, I33
            let ixx = parse_opt_f64(f, 8, 0.0)?;
            let iyx = parse_opt_f64(f, 9, 0.0)?;
            let iyy = parse_opt_f64(f, 10, 0.0)?;
            let izx = parse_opt_f64(f, 11, 0.0)?;
            let izy = parse_opt_f64(f, 12, 0.0)?;
            let izz = parse_opt_f64(f, 13, 0.0)?;
            base.conm2s.push(Conm2 {
                eid,
                gid,
                cid,
                m,
                offset: [x1, x2, x3],
                ixx,
                iyy,
                izz,
                iyx,
                izx,
                izy,
            });
        }
        "SPC" => {
            let sid = parse_nastran_u32(get(0))?;
            let entry = spc_sets.entry(sid).or_default();
            // Pair 1: (G1, C1, D1) at fields 1, 2, 3
            if !get(1).is_empty() {
                let g1 = parse_nastran_u32(get(1))?;
                let c1 = parse_dof_comps(get(2))?;
                if !c1.is_empty() {
                    entry.push((g1, c1));
                }
            }
            // Pair 2: (G2, C2, D2) at fields 4, 5, 6
            if !get(4).is_empty() {
                let g2 = parse_nastran_u32(get(4))?;
                let c2 = parse_dof_comps(get(5))?;
                if !c2.is_empty() {
                    entry.push((g2, c2));
                }
            }
        }
        "SPC1" => {
            let sid = parse_nastran_u32(get(0))?;
            let comps = parse_dof_comps(get(1))?;
            let mut gids = Vec::new();
            parse_id_list_with_thru(f, 2, &mut gids)?;
            let entry = spc_sets.entry(sid).or_default();
            for gid in gids {
                entry.push((gid, comps.clone()));
            }
        }
        "SPCADD" => {
            let sid = parse_nastran_u32(get(0))?;
            let entry = spcadd_sets.entry(sid).or_default();
            for s in f.iter().skip(1) {
                let t = s.trim();
                if !t.is_empty() {
                    entry.push(parse_nastran_u32(t)?);
                }
            }
        }
        "MPC" => {
            let sid = parse_nastran_u32(get(0))?;
            let mut terms = Vec::new();
            // Parent line: fields (1,2,3) and (4,5,6); field 7 is blank.
            // Continuation lines (every 8 fields): fields (8+k, 9+k, 10+k) and (11+k, 12+k, 13+k).
            let mut base_i = 0usize;
            while base_i < f.len() {
                for off in [1usize, 4usize] {
                    let i_g = base_i + off;
                    let i_c = i_g + 1;
                    let i_a = i_g + 2;
                    let gs = get(i_g);
                    if !gs.is_empty() {
                        let gid = parse_nastran_u32(gs)?;
                        let comps = parse_dof_comps(get(i_c))?;
                        let comp = *comps.first().ok_or_else(|| {
                            NastranError::fatal_2101(
                                "IFP",
                                format!("MPC {sid} (line {}) missing DOF component.", card.line_no),
                            )
                        })?;
                        let coeff = parse_nastran_f64(get(i_a))?;
                        terms.push(MpcTerm { gid, comp, coeff });
                    }
                }
                base_i += 8;
            }
            if !terms.is_empty() {
                mpc_sets.entry(sid).or_default().push(MpcEquation { terms });
            }
        }
        "MPCADD" => {
            let sid = parse_nastran_u32(get(0))?;
            let entry = mpcadd_sets.entry(sid).or_default();
            for s in f.iter().skip(1) {
                let t = s.trim();
                if !t.is_empty() {
                    entry.push(parse_nastran_u32(t)?);
                }
            }
        }
        "OMIT" => {
            let mut i = 0usize;
            while i + 1 < f.len() {
                let gs = get(i);
                if !gs.is_empty() {
                    let gid = parse_nastran_u32(gs)?;
                    let comps = parse_dof_comps(get(i + 1))?;
                    if !comps.is_empty() {
                        base.omits.push((gid, comps));
                    }
                }
                i += 2;
            }
        }
        "OMIT1" => {
            let comps = parse_dof_comps(get(0))?;
            let mut gids = Vec::new();
            parse_id_list_with_thru(f, 1, &mut gids)?;
            for gid in gids {
                base.omits.push((gid, comps.clone()));
            }
        }
        "SUPORT" => {
            let mut i = 0usize;
            while i + 1 < f.len() {
                let gs = get(i);
                if !gs.is_empty() {
                    let gid = parse_nastran_u32(gs)?;
                    let comps = parse_dof_comps(get(i + 1))?;
                    if !comps.is_empty() {
                        base.suports.push((gid, comps));
                    }
                }
                i += 2;
            }
        }
        "SUPORT1" => {
            let sid = parse_nastran_u32(get(0))?;
            let entry = suport1_sets.entry(sid).or_default();
            let mut i = 1usize;
            while i + 1 < f.len() {
                let gs = get(i);
                if !gs.is_empty() {
                    let gid = parse_nastran_u32(gs)?;
                    let comps = parse_dof_comps(get(i + 1))?;
                    if !comps.is_empty() {
                        entry.push((gid, comps));
                    }
                }
                i += 2;
            }
        }
        "EIGRL" => {
            let sid = parse_nastran_u32(get(0))?;
            let v1 = parse_some_f64(f, 1)?;
            let v2 = parse_some_f64(f, 2)?;
            let nd = if get(3).is_empty() {
                None
            } else {
                Some(parse_nastran_u32(get(3))? as usize)
            };
            let maxset = if get(5).is_empty() {
                7
            } else {
                parse_nastran_u32(get(5))? as usize
            };
            let norm = match get(7).to_ascii_uppercase().as_str() {
                "" | "MASS" => NormMethod::Mass,
                "MAX" => NormMethod::Max,
                "POINT" => {
                    // Optional continuation POINT gid/comp (default to MAX if unspecified)
                    if !get(8).is_empty() && !get(9).is_empty() {
                        let gid = parse_nastran_u32(get(8))?;
                        let comp = *parse_dof_comps(get(9))?.first().unwrap_or(&1);
                        NormMethod::Point { gid, comp }
                    } else {
                        NormMethod::Max
                    }
                }
                other => {
                    warnings.push(format!("EIGRL {sid}: unrecognized NORM='{other}', defaulting to MASS."));
                    NormMethod::Mass
                }
            };
            eigrl_sets.insert(
                sid,
                EigrlCard {
                    v1,
                    v2,
                    nd,
                    maxset,
                    norm,
                },
            );
        }
        "MAT8" => {
            let mid = parse_nastran_u32(get(0))?;
            base.mat8s.insert(
                mid,
                Mat8 {
                    mid,
                    e1: parse_opt_f64(f, 1, 0.0)?,
                    e2: parse_opt_f64(f, 2, 0.0)?,
                    nu12: parse_opt_f64(f, 3, 0.0)?,
                    g12: parse_opt_f64(f, 4, 0.0)?,
                    g1z: parse_some_f64(f, 5)?,
                    g2z: parse_some_f64(f, 6)?,
                    rho: parse_opt_f64(f, 7, 0.0)?,
                },
            );
        }
        "PROD" => {
            let pid = parse_nastran_u32(get(0))?;
            base.prods.insert(
                pid,
                PRod {
                    pid,
                    mid: parse_nastran_u32(get(1))?,
                    area: parse_opt_f64(f, 2, 0.0)?,
                    j: parse_opt_f64(f, 3, 0.0)?,
                    nsm: parse_opt_f64(f, 5, 0.0)?,
                },
            );
        }
        "CROD" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? };
            base.crods.push(CRod {
                eid,
                ga: parse_nastran_u32(get(2))?,
                gb: parse_nastran_u32(get(3))?,
                pid: Some(pid),
                inline: None,
            });
        }
        "CONROD" => {
            let eid = parse_nastran_u32(get(0))?;
            let mid = parse_nastran_u32(get(3))?;
            base.crods.push(CRod {
                eid,
                ga: parse_nastran_u32(get(1))?,
                gb: parse_nastran_u32(get(2))?,
                pid: None,
                inline: Some(PRod {
                    pid: eid,
                    mid,
                    area: parse_opt_f64(f, 4, 0.0)?,
                    j: parse_opt_f64(f, 5, 0.0)?,
                    nsm: parse_opt_f64(f, 7, 0.0)?,
                }),
            });
        }
        "PELAS" => {
            for base_i in [0usize, 4] {
                if !get(base_i).is_empty() {
                    let pid = parse_nastran_u32(get(base_i))?;
                    base.pelas.insert(
                        pid,
                        PElas { pid, k: parse_opt_f64(f, base_i + 1, 0.0)?, ge: parse_opt_f64(f, base_i + 2, 0.0)? },
                    );
                }
            }
        }
        "CELAS1" | "CELAS2" => {
            let eid = parse_nastran_u32(get(0))?;
            let (pid, k) = if card.name == "CELAS1" {
                (Some(if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? }), 0.0)
            } else {
                (None, parse_nastran_f64(get(1))?)
            };
            let comp = |s: &str| -> Result<u8, NastranError> {
                if s.is_empty() { Ok(0) } else { Ok(parse_nastran_u32(s)? as u8) }
            };
            let g2 = if get(4).is_empty() { 0 } else { parse_nastran_u32(get(4))? };
            base.celas.push(CElas {
                eid,
                pid,
                k,
                g1: parse_nastran_u32(get(2))?,
                c1: comp(get(3))?,
                g2: if g2 == 0 { None } else { Some(g2) },
                c2: comp(get(5))?,
            });
        }
        "PBUSH" => {
            let pid = parse_nastran_u32(get(0))?;
            let mut k = [0.0; 6];
            let mut i = 1usize;
            while i < f.len() {
                if get(i).eq_ignore_ascii_case("K") {
                    for c in 0..6 {
                        k[c] = parse_opt_f64(f, i + 1 + c, 0.0)?;
                    }
                }
                i += 8;
            }
            base.pbushes.insert(pid, PBush { pid, k });
        }
        "CBUSH" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? };
            let ga = parse_nastran_u32(get(2))?;
            let gb = if get(3).is_empty() { None } else { Some(parse_nastran_u32(get(3))?) };
            let cid = if get(7).is_empty() { None } else { Some(parse_nastran_i32(get(7))?.max(0) as u32) };
            let s = parse_opt_f64(f, 8, 0.5)?;
            let has_orient = !(get(4).is_empty() && get(5).is_empty() && get(6).is_empty());
            if has_orient && cid.is_none() {
                let spec = parse_orient_spec(f, 4)?;
                pending_orients.push(PendingOrient { target: OrientTarget::CBush(base.cbushes.len()), card: "CBUSH", eid, ga, spec });
            }
            base.cbushes.push(CBush { eid, pid, ga, gb, orient: Orient::None, cid, s });
        }
        "PBEAM" => {
            parse_pbeam(f, &mut base.pbeams, warnings)?;
        }
        "CBEAM" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? };
            let ga = parse_nastran_u32(get(2))?;
            let gb = parse_nastran_u32(get(3))?;
            let spec = parse_orient_spec(f, 4)?;
            let offt = get(7).to_ascii_uppercase();
            if !offt.is_empty() && offt != "GGG" {
                if offt.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                    return Err(NastranError::NotImplemented("CBEAM OFFT other than GGG"));
                }
                warnings.push(format!("CBEAM {eid}: BIT field ignored (tapered-beam spline not supported)."));
            }
            let pin = |s: &str| -> Result<u8, NastranError> {
                Ok(parse_dof_comps(s)?.iter().fold(0u8, |m, &c| m | (1u8 << (c - 1))))
            };
            let sa = if get(16).is_empty() { None } else { Some(parse_nastran_u32(get(16))?) };
            let sb = if get(17).is_empty() { None } else { Some(parse_nastran_u32(get(17))?) };
            pending_orients.push(PendingOrient { target: OrientTarget::CBeam(base.cbeams.len()), card: "CBEAM", eid, ga, spec });
            base.cbeams.push(CBeam {
                eid,
                pid,
                ga,
                gb,
                v: [0.0; 3],
                pa: pin(get(8))?,
                pb: pin(get(9))?,
                wa: [parse_opt_f64(f, 10, 0.0)?, parse_opt_f64(f, 11, 0.0)?, parse_opt_f64(f, 12, 0.0)?],
                wb: [parse_opt_f64(f, 13, 0.0)?, parse_opt_f64(f, 14, 0.0)?, parse_opt_f64(f, 15, 0.0)?],
                sa,
                sb,
            });
        }
        "PSHELL" => {
            let pid = parse_nastran_u32(get(0))?;
            let opt_id = |s: &str| -> Result<Option<u32>, NastranError> {
                if s.is_empty() { Ok(None) } else { Ok(Some(parse_nastran_u32(s)?)) }
            };
            base.pshells.insert(
                pid,
                PShell {
                    pid,
                    mid1: opt_id(get(1))?,
                    t: parse_opt_f64(f, 2, 0.0)?,
                    mid2: opt_id(get(3))?,
                    bend_ratio: parse_opt_f64(f, 4, 1.0)?,
                    mid3: opt_id(get(5))?,
                    ts_t: parse_opt_f64(f, 6, 0.833_333)?,
                    nsm: parse_opt_f64(f, 7, 0.0)?,
                    z1: parse_some_f64(f, 8)?,
                    z2: parse_some_f64(f, 9)?,
                    mid4: opt_id(get(10))?,
                },
            );
        }
        "PCOMP" => {
            let pid = parse_nastran_u32(get(0))?;
            let lam = get(7).to_ascii_uppercase();
            let mut plies: Vec<Ply> = Vec::new();
            let mut i = 8usize;
            while i < f.len() {
                let (sm, st, sth) = (get(i), get(i + 1), get(i + 2));
                if sm.is_empty() && st.is_empty() && sth.is_empty() {
                    i += 4;
                    continue;
                }
                let prev = plies.last().copied();
                let mid = if sm.is_empty() {
                    prev.map(|p| p.mid).ok_or_else(|| NastranError::fatal_2101("IFP", format!("PCOMP {pid}: first ply needs MID.")))?
                } else {
                    parse_nastran_u32(sm)?
                };
                let t = if st.is_empty() {
                    prev.map(|p| p.t).ok_or_else(|| NastranError::fatal_2101("IFP", format!("PCOMP {pid}: first ply needs T.")))?
                } else {
                    parse_nastran_f64(st)?
                };
                plies.push(Ply { mid, t, theta_deg: parse_opt_f64(f, i + 2, 0.0)? });
                i += 4;
            }
            match lam.as_str() {
                "" => {}
                "SYM" => {
                    let mirrored: Vec<Ply> = plies.iter().rev().copied().collect();
                    plies.extend(mirrored);
                }
                _ => return Err(NastranError::NotImplemented("PCOMP LAM options other than blank/SYM")),
            }
            base.pcomps.insert(pid, PComp { pid, z0: parse_some_f64(f, 1)?, nsm: parse_opt_f64(f, 2, 0.0)?, plies });
        }
        "CQUAD4" | "CTRIA3" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = if get(1).is_empty() { eid } else { parse_nastran_u32(get(1))? };
            let nn = if card.name == "CQUAD4" { 4 } else { 3 };
            let mut g = [0u32; 4];
            for k in 0..nn {
                g[k] = parse_nastran_u32(get(2 + k))?;
            }
            let th = get(2 + nn);
            let orient = if th.is_empty() {
                ShellOrient::Theta(0.0)
            } else if th.contains('.') || th.contains(['E', 'e', 'D', 'd']) {
                ShellOrient::Theta(parse_nastran_f64(th)?)
            } else {
                ShellOrient::Mcid(parse_nastran_u32(th)?)
            };
            let zoffs = parse_opt_f64(f, 3 + nn, 0.0)?;
            if nn == 4 {
                base.cquad4s.push(CQuad4 { eid, pid, g, orient, zoffs });
            } else {
                base.ctria3s.push(CTria3 { eid, pid, g: [g[0], g[1], g[2]], orient, zoffs });
            }
        }
        "PSOLID" => {
            let pid = parse_nastran_u32(get(0))?;
            base.psolids.insert(pid, PSolid { pid, mid: parse_nastran_u32(get(1))? });
        }
        "CHEXA" | "CPENTA" | "CTETRA" => {
            let eid = parse_nastran_u32(get(0))?;
            let pid = parse_nastran_u32(get(1))?;
            let raw: Vec<&str> = f.iter().skip(2).map(|s| s.trim()).collect();
            let last = raw.iter().rposition(|s| !s.is_empty()).map(|p| p + 1).unwrap_or(0);
            if raw[..last].iter().any(|s| s.is_empty()) {
                return Err(NastranError::NotImplemented("solid elements with partially deleted mid-side nodes"));
            }
            let nodes: Vec<u32> = raw[..last].iter().map(|s| parse_nastran_u32(s)).collect::<Result<_, _>>()?;
            let kind = match (card.name.as_str(), nodes.len()) {
                ("CHEXA", 8) => SolidKind::Hexa8,
                ("CHEXA", 20) => SolidKind::Hexa20,
                ("CPENTA", 6) => SolidKind::Penta6,
                ("CPENTA", 15) => SolidKind::Penta15,
                ("CTETRA", 4) => SolidKind::Tetra4,
                ("CTETRA", 10) => SolidKind::Tetra10,
                (name, n) => {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("{name} {eid} (line {}) has {n} nodes (unsupported topology).", card.line_no),
                    ));
                }
            };
            base.csolids.push(CSolid { eid, pid, kind, nodes });
        }
        "RBE2" => {
            let eid = parse_nastran_u32(get(0))?;
            let gn = parse_nastran_u32(get(1))?;
            let cm = parse_dof_comps(get(2))?;
            let toks: Vec<String> = f
                .iter()
                .skip(3)
                .map(|s| s.trim().to_string())
                .take_while(|s| !s.contains('.'))
                .collect();
            let mut gm = Vec::new();
            parse_id_list_with_thru(&toks, 0, &mut gm)?;
            base.rbe2s.push(Rbe2 { eid, gn, cm, gm });
        }
        "RBE3" => {
            let eid = parse_nastran_u32(get(0))?;
            let refgrid = parse_nastran_u32(get(2))?;
            let refc = parse_dof_comps(get(3))?;
            let toks: Vec<&str> = f.iter().skip(4).map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            let mut groups: Vec<Rbe3Group> = Vec::new();
            let mut k = 0usize;
            while k < toks.len() {
                let t = toks[k].to_ascii_uppercase();
                if t == "UM" {
                    return Err(NastranError::NotImplemented("RBE3 UM (user-specified dependent DOFs)"));
                }
                if t == "ALPHA" || t == "TREF" {
                    break;
                }
                if toks[k].contains('.') {
                    let weight = parse_nastran_f64(toks[k])?;
                    let comps = parse_dof_comps(toks.get(k + 1).copied().unwrap_or(""))?;
                    k += 2;
                    let mut grids = Vec::new();
                    while k < toks.len() && !toks[k].contains('.') && !toks[k].chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
                        grids.push(parse_nastran_u32(toks[k])?);
                        k += 1;
                    }
                    groups.push(Rbe3Group { weight, comps, grids });
                } else {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("RBE3 {eid} (line {}): expected real weight, found '{}'.", card.line_no, toks[k]),
                    ));
                }
            }
            base.rbe3s.push(Rbe3 { eid, refgrid, refc, groups });
        }
        "PARAM" => {
            apply_param(bulk_params, get(0), get(1), warnings)?;
        }
        other => {
            warnings.push(format!(
                "Skipping unsupported Bulk Data card '{other}' at line {}.",
                card.line_no
            ));
        }
    }
    Ok(())
}

/// Parse a 1D orientation field triple (`X1 X2 X3` vector or `G0` grid) starting at `idx`.
fn parse_orient_spec(f: &[String], idx: usize) -> Result<CBarOrient, NastranError> {
    let g = |i: usize| f.get(i).map(|s| s.trim()).unwrap_or("");
    let (f4, f5, f6) = (g(idx), g(idx + 1), g(idx + 2));
    if f5.is_empty() && f6.is_empty() && !f4.is_empty() && !f4.contains('.') {
        Ok(CBarOrient::Grid(parse_nastran_u32(f4)?))
    } else {
        Ok(CBarOrient::Vec([parse_opt_f64(f, idx, 0.0)?, parse_opt_f64(f, idx + 1, 0.0)?, parse_opt_f64(f, idx + 2, 0.0)?]))
    }
}

/// Parse `PBEAM` (end A + optional intermediate/end-B stations + final shear/warping/offset lines).
/// Properties are averaged between end A and end B (warning when tapered).
fn parse_pbeam(
    f: &[String],
    pbeams: &mut HashMap<u32, PBeam>,
    warnings: &mut Vec<String>,
) -> Result<(), NastranError> {
    let g = |i: usize| f.get(i).map(|s| s.trim().to_ascii_uppercase()).unwrap_or_default();
    let pid = parse_nastran_u32(&g(0))?;
    let mid = parse_nastran_u32(&g(1))?;
    let a = [
        parse_opt_f64(f, 2, 0.0)?,
        parse_opt_f64(f, 3, 0.0)?,
        parse_opt_f64(f, 4, 0.0)?,
        parse_opt_f64(f, 5, 0.0)?,
        parse_opt_f64(f, 6, 0.0)?,
        parse_opt_f64(f, 7, 0.0)?,
    ];
    let mut b = a;
    let mut idx = 16usize;
    while idx < f.len() && matches!(g(idx).as_str(), "YES" | "YESA" | "NO") {
        let so = g(idx);
        let x = parse_opt_f64(f, idx + 1, 1.0)?;
        if (x - 1.0).abs() < 1e-12 {
            for k in 0..6 {
                b[k] = parse_opt_f64(f, idx + 2 + k, a[k])?;
            }
        }
        idx += if so == "YES" { 16 } else { 8 };
    }
    let k1 = parse_opt_f64(f, idx, 1.0)?;
    let k2 = parse_opt_f64(f, idx + 1, 1.0)?;
    let nsi_a = parse_opt_f64(f, idx + 4, 0.0)?;
    let nsi_b = parse_opt_f64(f, idx + 5, nsi_a)?;
    let cw_a = parse_opt_f64(f, idx + 6, 0.0)?;
    let cw_b = parse_opt_f64(f, idx + 7, cw_a)?;
    let m1a = parse_opt_f64(f, idx + 8, 0.0)?;
    let m2a = parse_opt_f64(f, idx + 9, 0.0)?;
    let m1b = parse_opt_f64(f, idx + 10, m1a)?;
    let m2b = parse_opt_f64(f, idx + 11, m2a)?;
    let n1a = parse_opt_f64(f, idx + 12, 0.0)?;
    let n2a = parse_opt_f64(f, idx + 13, 0.0)?;
    let n1b = parse_opt_f64(f, idx + 14, n1a)?;
    let n2b = parse_opt_f64(f, idx + 15, n2a)?;
    let tapered = (0..6).any(|k| (a[k] - b[k]).abs() > 1e-12 * a[k].abs().max(1e-300))
        || cw_a != cw_b
        || nsi_a != nsi_b
        || m1a != m1b
        || m2a != m2b
        || n1a != n1b
        || n2a != n2b;
    if tapered {
        warnings.push(format!("PBEAM {pid}: tapered section approximated by the average of end A and end B properties."));
    }
    let avg = |x: f64, y: f64| 0.5 * (x + y);
    pbeams.insert(
        pid,
        PBeam {
            pid,
            mid,
            area: avg(a[0], b[0]),
            i1: avg(a[1], b[1]),
            i2: avg(a[2], b[2]),
            i12: avg(a[3], b[3]),
            j: avg(a[4], b[4]),
            nsm: avg(a[5], b[5]),
            k1,
            k2,
            nsi: avg(nsi_a, nsi_b),
            cw: avg(cw_a, cw_b),
            m1: avg(m1a, m1b),
            m2: avg(m2a, m2b),
            n1: avg(n1a, n1b),
            n2: avg(n2a, n2b),
        },
    );
    Ok(())
}

/// Parse an ID list starting at `start_idx`, expanding NASTRAN `A THRU B [BY S]` ranges.
fn parse_id_list_with_thru(
    fields: &[String],
    start_idx: usize,
    out: &mut Vec<u32>,
) -> Result<(), NastranError> {
    let toks: Vec<&str> = fields
        .iter()
        .skip(start_idx)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let mut i = 0usize;
    while i < toks.len() {
        let a = parse_nastran_u32(toks[i])?;
        if i + 2 < toks.len() && toks[i + 1].eq_ignore_ascii_case("THRU") {
            let b = parse_nastran_u32(toks[i + 2])?;
            let mut step = 1u32;
            if i + 4 < toks.len() && toks[i + 3].eq_ignore_ascii_case("BY") {
                step = parse_nastran_u32(toks[i + 4])?.max(1);
                i += 5;
            } else {
                i += 3;
            }
            let mut cur = a;
            while cur <= b {
                out.push(cur);
                match cur.checked_add(step) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        } else {
            out.push(a);
            i += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nastran_float_parser_handles_implicit_exponents_and_d_notation() {
        assert!((parse_nastran_f64("1.0-5").unwrap() - 1e-5).abs() < 1e-18);
        assert!((parse_nastran_f64("1.-5").unwrap() - 1e-5).abs() < 1e-18);
        assert!((parse_nastran_f64(".5-3").unwrap() - 5e-4).abs() < 1e-18);
        assert!((parse_nastran_f64("-2.5+3").unwrap() - (-2500.0)).abs() < 1e-12);
        assert!((parse_nastran_f64("1.5D-4").unwrap() - 1.5e-4).abs() < 1e-18);
        assert!((parse_nastran_f64("2.1+11").unwrap() - 2.1e11).abs() < 1.0);
    }

    #[test]
    fn parses_small_large_free_field_continuations_spcadd_mpcadd_and_param_precedence() {
        let bdf = r#"
$ Sample multi-subcase NASTRAN SOL 103 deck
SOL 103
CEND
TITLE = Multi-Subcase Cantilever & Free-Free Test
PARAM, AUTOSPC, YES
PARAM, GRDPNT, 0
DISP = ALL
MEFFMASS = ALL
SUBCASE 1
  LABEL = Cantilever
  METHOD = 10
  SPC = 100
  PARAM, GRDPNT, 1
SUBCASE 2
  LABEL = Free-Free with MPC
  METHOD = 20
  MPC = 200
  PARAM, GRDPNT, 2
BEGIN BULK
$ Bulk PARAM has lowest precedence
PARAM   GRDPNT  -1
PARAM   WTMASS  1.0
PARAM   COUPMASS 1
$ Large-field GRID* with continuation
GRID*   1               0               0.0             0.0             *G1
*G1     0.0             0
$ Small-field GRID with implicit exponent coordinates
GRID    2       0       1.0+0   0.0     0.0
$ Free-field GRID
GRID,3,0,2.0,0.0,0.0
$ MAT1 with implicit exponent E=2.1+11, NU=0.3 (G auto-derived)
MAT1    1       2.1+11          0.3     7.85+3
$ PBAR with blank continuation for K1, K2
PBAR    1       1       1.0-2   8.333-6 8.333-6 1.4-5   0.0
        0.0     0.0     0.0     0.0     0.0     0.0     0.0     0.0
        0.8333  0.8333
CBAR    1       1       1       2       0.0     1.0     0.0
CBAR,2,1,2,3,0.,1.,0.
CONM2   10      3       0       5.0     0.1     0.0     0.0             +CM1
+CM1    0.05    0.0     0.05    0.0     0.0     0.05
$ SPCADD combining SPC1 and SPC
SPC1    11      123     1
SPC     12      1       456     0.0
SPCADD  100     11      12
$ MPCADD + multi-term MPC with continuation (NASTRAN QRG: field 2 blank on cont line)
MPC     21      3       1       1.0     2       1       -1.0            +M1
+M1             1       1       0.0
MPCADD  200     21
EIGRL   10              500.0   6               7               MASS
EIGRL   20      0.0             10              7               MAX
ENDDATA
"#;
        let deck = parse_bdf_str(bdf, None).expect("parse multi-subcase BDF");
        assert_eq!(deck.sol, 103);
        assert_eq!(deck.base_model.grids.len(), 3);
        assert_eq!(deck.base_model.cbars.len(), 2);
        assert_eq!(deck.base_model.conm2s.len(), 1);
        assert!((deck.base_model.conm2s[0].ixx - 0.05).abs() < 1e-12);
        assert!((deck.base_model.pbars[&1].k1.unwrap() - 0.8333).abs() < 1e-12);
        assert_eq!(deck.subcases.len(), 2);

        // Subcase 1: SPCADD expanded to both (1, [1,2,3]) and (1, [4,5,6]); PARAM GRDPNT=1 overrides global 0 & bulk -1
        let sc1 = &deck.subcases[0];
        assert_eq!(sc1.id, 1);
        assert_eq!(sc1.params.grdpnt, 1);
        assert!(sc1.params.autospc);
        assert_eq!(sc1.params.coupmass, 1);
        assert_eq!(sc1.spcs.len(), 2);
        assert_eq!(sc1.eigrl.nd, Some(6));
        assert_eq!(sc1.eigrl.v2, Some(500.0));

        // Subcase 2: MPCADD expanded with 3 terms across continuation; PARAM GRDPNT=2
        let sc2 = &deck.subcases[1];
        assert_eq!(sc2.id, 2);
        assert_eq!(sc2.params.grdpnt, 2);
        assert_eq!(sc2.mpcs.len(), 1);
        assert_eq!(sc2.mpcs[0].terms.len(), 3);
        assert_eq!(sc2.eigrl.norm, NormMethod::Max);
    }

    #[test]
    fn include_resolves_relative_and_rejects_cycles() {
        let dir = std::env::temp_dir().join("nastran_bdf_include_test");
        let _ = std::fs::create_dir_all(&dir);
        let inc_path = dir.join("mesh_part.bdf");
        let main_path = dir.join("main.bdf");
        std::fs::write(&inc_path, "GRID    1       0       0.0     0.0     0.0\n").unwrap();
        std::fs::write(
            &main_path,
            "SOL 103\nCEND\nBEGIN BULK\nINCLUDE 'mesh_part.bdf'\nENDDATA\n",
        )
        .unwrap();

        let deck = parse_bdf_file(&main_path).expect("relative INCLUDE");
        assert_eq!(deck.base_model.grids.len(), 1);

        // Cycle test
        let cyc_a = dir.join("cyc_a.bdf");
        let cyc_b = dir.join("cyc_b.bdf");
        std::fs::write(&cyc_a, "INCLUDE 'cyc_b.bdf'\n").unwrap();
        std::fs::write(&cyc_b, "INCLUDE 'cyc_a.bdf'\n").unwrap();
        let err = parse_bdf_file(&cyc_a).unwrap_err();
        assert!(err.to_string().contains("Cyclic INCLUDE"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
