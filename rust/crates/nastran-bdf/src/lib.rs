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
//! - Cards: `GRID` (+ `PS`), `SPOINT` (+ `THRU`), `CORD2R/C/S`, `MAT1`, `MAT2`, `MAT8`, `MAT9`, `PBAR`,
//!   `CBAR` (+ orientation grid `G0`, `PA`/`PB`, `WA`/`WB`, `OFFT=GGG` only), `CONM2` (+ `CID=-1`), `SPC`, `SPC1` (+ `THRU`), `SPCADD`,
//!   `MPC`, `MPCADD`, `OMIT`, `OMIT1` (+ `THRU`), `SUPORT`, `SUPORT1`, `EIGRL`, `PARAM`
//!   (incl. `K6ROT`).
//! - Phase 3 element cards: `PROD`/`CROD`/`CONROD`, `PELAS`/`CELAS1`/`CELAS2`,
//!   `PBUSH` (`K`, `M`)/`CBUSH` (+ `OCID`), `PBEAM` (length-weighted station average; taper
//!   warns) / `CBEAM` (`OFFT=GGG` only, `PA`/`PB`, `WA`/`WB`, warping `SA`/`SB`), `PSHELL` (no
//!   `MID4`) / `PCOMP` (+ `SYM`), `CQUAD4`/`CTRIA3` (`THETA` or `MCID`, `ZOFFS`, corner
//!   thicknesses averaged), `PSOLID`, `CHEXA` (8/20), `CPENTA` (6/15),
//!   `CTETRA` (4/10), `RBE2`, `RBAR`, `RBE3` (no `UM`). Orientation vectors are read in `GA`'s `CD`
//!   frame. Case Control adds `STRESS`/`ELSTRESS` and `RIGID`.

pub mod case_control;
pub mod lexer;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use nastran_core::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CSolid, CTria3, Conm2, CoordCard, CoordKind,
    CornerThickness, DeckRequest, Derived, EigrlCard, Mat1, Mat2, Mat8, Mat9, Model, ModelParams, MpcEquation, MpcTerm, NastranError,
    NormMethod, Orient, PBar, PBeam, PBush, PComp, PElas, PRod, PShell, PSolid, Ply, Rbar, Rbe2, Rbe3,
    Rbe3Group, ShellOrient, SolidKind, SubcaseSpec,
};

use crate::case_control::{CaseControlBlock, apply_param, parse_case_control};
use crate::lexer::{
    LexedDeck, RawCard, lex_deck, parse_dof_comps, parse_nastran_f64, parse_nastran_i32, parse_nastran_u32,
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

/// The model of a deck, which can be looked at even if the deck cannot be solved.
#[derive(Debug)]
pub struct ModelOnly {
    /// `TITLE` of the deck, or empty.
    pub title: String,
    pub model: Arc<Model>,
    /// `PARAM`s of the first subcase.
    pub params: ModelParams,
    pub warnings: Vec<String>,
    /// Bulk Data cards that are not supported, with the number of each, by name.
    pub skipped: Vec<(String, usize)>,
    /// The deck with its constraints and solution settings, or what is wrong with them. It shares
    /// `model`.
    pub deck: Result<DeckRequest, NastranError>,
}

/// Read a model for display. Errors in what does not describe the model itself end up in
/// [`ModelOnly::deck`], so decks for other solutions, or with an incomplete setup, can be read as well.
pub fn parse_bdf_file_model(path: &Path) -> Result<ModelOnly, NastranError> {
    parse_lines_to_model(&read_file_lines_with_includes(path)?)
}

/// [`parse_bdf_file_model`] for a string, with `INCLUDE` relative to `base_dir`.
pub fn parse_bdf_str_model(content: &str, base_dir: Option<&Path>) -> Result<ModelOnly, NastranError> {
    parse_lines_to_model(&read_str_lines_with_includes(content, base_dir)?)
}

fn parse_lines_to_model(lines: &[(usize, String)]) -> Result<ModelOnly, NastranError> {
    const SOLUTION_ONLY: [&str; 10] = [
        "EIGRL", "SPC", "SPC1", "SPCADD", "MPC", "MPCADD", "SUPORT", "SUPORT1", "OMIT", "OMIT1",
    ];
    // The only parameters that change the mass properties or are shown with them.
    const PARAMS: [&str; 3] = ["WTMASS", "COUPMASS", "GRDPNT"];
    let is_param = |name: &str| PARAMS.contains(&name.trim().to_ascii_uppercase().as_str());

    let mut lexed = lex_deck(lines)?;
    lexed.warnings.clear(); // about the choice of solution
    lexed.bulk_cards.retain(|c| match c.name.as_str() {
        "PARAM" => c.fields.first().is_some_and(|n| is_param(n)),
        name => !SOLUTION_ONLY.contains(&name),
    });
    let command = |l: &str| l.split(['=', ' ', ',', '\t']).next().unwrap_or("").to_ascii_uppercase();
    let above_subcases = lexed.case_control_lines.iter().take_while(|(_, l)| command(l) != "SUBCASE");
    lexed.case_control_lines = above_subcases
        .filter(|(_, l)| match command(l).as_str() {
            "TITLE" => l.contains('='),
            "PARAM" => l.split([',', ' ']).filter(|t| !t.is_empty()).nth(1).is_some_and(is_param),
            _ => false,
        })
        .cloned()
        .collect();
    let has_title = lexed.case_control_lines.iter().any(|(_, l)| command(l) == "TITLE");

    let mut deck = lexed_to_deck(lexed)?;
    let mut skipped: std::collections::BTreeMap<String, usize> = Default::default();
    deck.parse_warnings.retain(|w| {
        let name = w.strip_prefix(UNSUPPORTED_CARD).and_then(|rest| rest.split('\'').next());
        if let Some(name) = name {
            *skipped.entry(name.to_string()).or_default() += 1;
        }
        name.is_none()
    });
    let full = parse_lines_to_deck(lines);
    let (model, params) = match &full {
        Ok(d) => (d.base_model.clone(), d.subcases[0].params),
        Err(_) => (deck.base_model, deck.subcases[0].params),
    };
    Ok(ModelOnly {
        title: if has_title { deck.title } else { String::new() },
        model,
        params,
        deck: full,
        warnings: deck.parse_warnings,
        skipped: skipped.into_iter().collect(),
    })
}

/// Start of the warning about a Bulk Data card that is not supported; its name in quotes follows.
const UNSUPPORTED_CARD: &str = "Skipping unsupported Bulk Data card '";

/// Names the IDs that a `CONM2` or a rigid element shares with an element of another kind. MSC
/// Nastran runs such decks, but the clash is often a mistake from merging files.
fn shared_ids_warning(m: &Model) -> Option<String> {
    const MAX: usize = 10;
    let mut by_id: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
    let special = (m.conm2s.iter().map(|e| (e.eid, "CONM2")))
        .chain(m.rbe2s.iter().map(|e| (e.eid, "RBE2")))
        .chain(m.rbars.iter().map(|e| (e.eid, "RBAR")))
        .chain(m.rbe3s.iter().map(|e| (e.eid, "RBE3")));
    for (id, card) in special {
        by_id.entry(id).or_default().push(card);
    }
    let structural = (m.cbars.iter().map(|e| (e.eid, "CBAR")))
        .chain(m.cbeams.iter().map(|e| (e.eid, "CBEAM")))
        .chain(m.crods.iter().map(|e| (e.eid, if e.pid.is_some() { "CROD" } else { "CONROD" })))
        .chain(m.celas.iter().map(|e| (e.eid, if e.pid.is_some() { "CELAS1" } else { "CELAS2" })))
        .chain(m.cbushes.iter().map(|e| (e.eid, "CBUSH")))
        .chain(m.cquad4s.iter().map(|e| (e.eid, "CQUAD4")))
        .chain(m.ctria3s.iter().map(|e| (e.eid, "CTRIA3")))
        .chain(m.csolids.iter().map(|e| (e.eid, e.kind.card_name())));
    for (id, card) in structural {
        if let Some(cards) = by_id.get_mut(&id) {
            cards.insert(0, card);
        }
    }
    let shared: Vec<String> =
        by_id.iter().filter(|(_, c)| c.len() > 1).map(|(id, c)| format!("{id} ({})", c.join(", "))).collect();
    let more = match shared.len() {
        0 => return None,
        n if n > MAX => format!(" and {} more", n - MAX),
        _ => String::new(),
    };
    Some(format!(
        "Elements of different types share an ID: {}{more}. All of them are used, but check that this is not a numbering mistake.",
        shared[..shared.len().min(MAX)].join(", ")
    ))
}

/// Convenience helper: parse a single-subcase `.bdf` file directly into a [`Model`].
pub fn parse_bdf_file_single(path: &Path) -> Result<Model, NastranError> {
    let deck = parse_bdf_file(path)?;
    deck_to_first_model(&deck)
}

/// Materialize a specific [`SubcaseSpec`] on top of `deck.base_model` into a ready-to-solve [`Model`].
pub fn materialize_subcase_model(deck: &DeckRequest, sc: &SubcaseSpec) -> Model {
    let mut m = Model::clone(&deck.base_model);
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

/// Resolve blank/0 component fields, stored as an empty list: on a scalar point they mean its
/// only DOF; on a grid they name nothing, so the entry is dropped with a warning.
fn resolve_blank_comps(
    entries: &mut Vec<(u32, Vec<u8>)>,
    spoints: &HashSet<u32>,
    card: &str,
    warnings: &mut Vec<String>,
) {
    entries.retain_mut(|(id, comps)| {
        if !comps.is_empty() {
            return true;
        }
        if spoints.contains(id) {
            comps.push(1);
            return true;
        }
        warnings.push(format!("{card}: GRID {id} has a blank or 0 component; entry ignored."));
        false
    });
}

/// `SPC1,SID,C,first,THRU,last`, kept until all points are known.
struct Spc1Range {
    sid: u32,
    first: u32,
    last: u32,
    step: u32,
    comps: Vec<u8>,
}

/// Expand SPC1 THRU ranges. The two ends must exist (a missing one is refused later, like any
/// other named point); points missing between them are skipped with a warning.
fn expand_spc1_ranges(
    ranges: &[Spc1Range],
    grids: &HashMap<u32, (u32, [f64; 3])>,
    spoints: &HashSet<u32>,
    spc_sets: &mut HashMap<u32, Vec<(u32, Vec<u8>)>>,
    warnings: &mut Vec<String>,
) {
    for r in ranges {
        let entry = spc_sets.entry(r.sid).or_default();
        let mut skipped = 0usize;
        for gid in (r.first..=r.last).step_by(r.step as usize) {
            if gid == r.first || gid == r.last || grids.contains_key(&gid) || spoints.contains(&gid) {
                entry.push((gid, r.comps.clone()));
            } else {
                skipped += 1;
            }
        }
        if skipped > 0 {
            warnings.push(format!(
                "SPC1 {}: {skipped} point(s) in the range {} THRU {} do not exist and were skipped.",
                r.sid, r.first, r.last
            ));
        }
    }
}

fn parse_lines_to_deck(lines: &[(usize, String)]) -> Result<DeckRequest, NastranError> {
    lexed_to_deck(lex_deck(lines)?)
}

fn lexed_to_deck(lexed: LexedDeck) -> Result<DeckRequest, NastranError> {
    let cc = parse_case_control(&lexed.case_control_lines)?;

    let mut warnings = lexed.warnings;
    warnings.extend(cc.warnings.iter().cloned());
    let mut base = Model::default();
    base.title = cc.title.clone();

    let mut pending_orients: Vec<PendingOrient> = Vec::new();
    let mut absolute_conm2s: Vec<usize> = Vec::new();
    let mut grid_coords: HashMap<u32, (u32, [f64; 3])> = HashMap::new();
    let mut spc_sets: HashMap<u32, Vec<(u32, Vec<u8>)>> = HashMap::new();
    let mut spc1_ranges: Vec<Spc1Range> = Vec::new();
    let mut spcadd_sets: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut mpc_sets: HashMap<u32, Vec<MpcEquation>> = HashMap::new();
    let mut mpcadd_sets: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut suport1_sets: HashMap<u32, Vec<(u32, Vec<u8>)>> = HashMap::new();
    let mut eigrl_sets: HashMap<u32, EigrlCard> = HashMap::new();
    let mut used_ids: HashSet<(&'static str, u32)> = HashSet::new();
    let mut bulk_params = ModelParams::default();

    for card in &lexed.bulk_cards {
        parse_bulk_card(
            card,
            &mut base,
            &mut pending_orients,
            &mut absolute_conm2s,
            &mut grid_coords,
            &mut spc_sets,
            &mut spc1_ranges,
            &mut spcadd_sets,
            &mut mpc_sets,
            &mut mpcadd_sets,
            &mut suport1_sets,
            &mut eigrl_sets,
            &mut used_ids,
            &mut bulk_params,
            &mut warnings,
        )?;
    }

    // Blank/0 components depend on whether the ID is a scalar point, known only now.
    let spoints: HashSet<u32> = base.spoint_ids.iter().copied().collect();
    expand_spc1_ranges(&spc1_ranges, &grid_coords, &spoints, &mut spc_sets, &mut warnings);
    resolve_blank_comps(&mut base.omits, &spoints, "OMIT/OMIT1", &mut warnings);
    resolve_blank_comps(&mut base.suports, &spoints, "SUPORT", &mut warnings);
    let mut sids: Vec<u32> = spc_sets.keys().copied().collect();
    sids.sort_unstable();
    for sid in sids {
        resolve_blank_comps(spc_sets.get_mut(&sid).unwrap(), &spoints, &format!("SPC/SPC1 {sid}"), &mut warnings);
    }
    let mut sids: Vec<u32> = suport1_sets.keys().copied().collect();
    sids.sort_unstable();
    for sid in sids {
        resolve_blank_comps(suport1_sets.get_mut(&sid).unwrap(), &spoints, &format!("SUPORT1 {sid}"), &mut warnings);
    }
    for (sid, eqs) in mpc_sets.iter_mut() {
        for t in eqs.iter_mut().flat_map(|eq| eq.terms.iter_mut()).filter(|t| t.comp == 0) {
            if !spoints.contains(&t.gid) {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("MPC {sid}: GRID {} is missing its DOF component.", t.gid),
                ));
            }
            t.comp = 1;
        }
    }

    // Resolve 1D orientation vectors (X in GA's displacement frame, or G0) and absolute CONM2
    // positions into Basic.
    if !pending_orients.is_empty() || !absolute_conm2s.is_empty() {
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
        for i in absolute_conm2s {
            let c = &mut base.conm2s[i];
            let xg = basic_of(c.gid, "CONM2", c.eid)?;
            for d in 0..3 {
                c.offset[d] -= xg[d];
            }
        }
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

    warnings.extend(shared_ids_warning(&base));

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
        } else if let (1, Some((sid, only))) = (eigrl_sets.len(), eigrl_sets.iter().next()) {
            warnings.push(format!("SUBCASE {}: no METHOD command; using the only EIGRL card, SID {sid}.", sc.id));
            *only
        } else if !eigrl_sets.is_empty() {
            let mut sids: Vec<u32> = eigrl_sets.keys().copied().collect();
            sids.sort_unstable();
            return Err(NastranError::fatal_2101(
                "IFP",
                format!("SUBCASE {} has no METHOD command to select one of the EIGRL sets {sids:?}.", sc.id),
            ));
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
        base_model: base.into(),
        subcases,
        parse_warnings: warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_bulk_card(
    card: &RawCard,
    base: &mut Model,
    pending_orients: &mut Vec<PendingOrient>,
    absolute_conm2s: &mut Vec<usize>,
    grid_coords: &mut HashMap<u32, (u32, [f64; 3])>,
    spc_sets: &mut HashMap<u32, Vec<(u32, Vec<u8>)>>,
    spc1_ranges: &mut Vec<Spc1Range>,
    spcadd_sets: &mut HashMap<u32, Vec<u32>>,
    mpc_sets: &mut HashMap<u32, Vec<MpcEquation>>,
    mpcadd_sets: &mut HashMap<u32, Vec<u32>>,
    suport1_sets: &mut HashMap<u32, Vec<(u32, Vec<u8>)>>,
    eigrl_sets: &mut HashMap<u32, EigrlCard>,
    used_ids: &mut HashSet<(&'static str, u32)>,
    bulk_params: &mut ModelParams,
    warnings: &mut Vec<String>,
) -> Result<(), NastranError> {
    let f = &card.fields;
    let get = |idx: usize| f.get(idx).map(|s| s.trim()).unwrap_or("");
    let mut claim = |kind: &'static str, id: u32| -> Result<(), NastranError> {
        if used_ids.insert((kind, id)) {
            return Ok(());
        }
        Err(NastranError::fatal_2101(
            "IFP",
            format!("Duplicate {kind} ID {id} on {} (line {}); an earlier card already uses it.", card.name, card.line_no),
        ))
    };
    // Property IDs are unique across all property cards, material IDs across all materials.
    match card.name.as_str() {
        "PBAR" | "PBEAM" | "PROD" | "PBUSH" | "PSHELL" | "PCOMP" | "PSOLID" => {
            claim("property", parse_nastran_u32(get(0))?)?;
        }
        "PELAS" => {
            for i in [0, 4] {
                if !get(i).is_empty() {
                    claim("property", parse_nastran_u32(get(i))?)?;
                }
            }
        }
        "MAT1" | "MAT2" | "MAT8" | "MAT9" => claim("material", parse_nastran_u32(get(0))?)?,
        "EIGRL" => claim("EIGRL set", parse_nastran_u32(get(0))?)?,
        _ => {}
    }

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
            let mut derived = None;
            let (e, g, nu) = match (e_opt, g_opt, nu_opt) {
                (Some(e), Some(g), Some(nu)) => {
                    let g_iso = e / (2.0 * (1.0 + nu));
                    if (g - g_iso).abs() > 0.01 * g_iso.abs() {
                        warnings.push(format!(
                            "MAT1 {mid}: G={g} differs from E/(2(1+NU))={g_iso}; G is used for torsion and transverse shear, E and NU elsewhere."
                        ));
                    }
                    (e, Some(g), nu)
                }
                (Some(e), None, Some(nu)) => (e, None, nu),
                (Some(e), Some(g), None) => {
                    derived = Some(Derived::Nu { g });
                    (e, None, e / (2.0 * g) - 1.0)
                }
                (None, Some(g), Some(nu)) => {
                    derived = Some(Derived::E { g });
                    (2.0 * g * (1.0 + nu), None, nu)
                }
                (Some(_), None, None) => {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("MAT1 {mid} (line {}): G and NU are both blank; give at least one of them.", card.line_no),
                    ));
                }
                _ => {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("MAT1 {mid} (line {}) missing elastic constants.", card.line_no),
                    ));
                }
            };
            base.materials.insert(mid, Mat1 { mid, e, g, nu, rho, derived });
        }
        "PBAR" => {
            let pid = parse_nastran_u32(get(0))?;
            let mid = parse_nastran_u32(get(1))?;
            let area = parse_opt_f64(f, 2, 0.0)?;
            let iz = parse_opt_f64(f, 3, 0.0)?;
            let iy = parse_opt_f64(f, 4, 0.0)?;
            let j = parse_opt_f64(f, 5, 0.0)?;
            let nsm = parse_opt_f64(f, 6, 0.0)?;
            // Cont 1 (fields 8..15): C1..E2; Cont 2 (fields 16..18): K1, K2, I12
            let k1 = parse_some_f64(f, 16)?;
            let k2 = parse_some_f64(f, 17)?;
            let i12 = parse_opt_f64(f, 18, 0.0)?;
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
                    nsm,
                    i12,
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
            let offt = get(7).to_ascii_uppercase();
            if !offt.is_empty() && offt != "GGG" {
                return Err(NastranError::NotImplemented("CBAR OFFT other than GGG"));
            }
            base.cbars.push(CBar {
                eid,
                pid,
                ga,
                gb,
                v: [0.0; 3],
                pa: parse_pin_flags(get(8))?,
                pb: parse_pin_flags(get(9))?,
                wa: parse_vec3(f, 10)?,
                wb: parse_vec3(f, 13)?,
            });
        }
        "CONM2" => {
            let eid = parse_nastran_u32(get(0))?;
            let gid = parse_nastran_u32(get(1))?;
            let cid_i = if get(2).is_empty() { 0 } else { parse_nastran_i32(get(2))? };
            if cid_i < -1 {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("CONM2 {eid} (line {}): CID={cid_i} must be >= -1.", card.line_no),
                ));
            }
            if cid_i == -1 {
                // X1..X3 locate the CG in Basic; made relative to the grid once all GRIDs are read.
                absolute_conm2s.push(base.conm2s.len());
            }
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
                entry.push((g1, parse_dof_comps(get(2))?));
            }
            // Pair 2: (G2, C2, D2) at fields 4, 5, 6
            if !get(4).is_empty() {
                let g2 = parse_nastran_u32(get(4))?;
                entry.push((g2, parse_dof_comps(get(5))?));
            }
        }
        "SPC1" => {
            let sid = parse_nastran_u32(get(0))?;
            let comps = parse_dof_comps(get(1))?;
            let entry = spc_sets.entry(sid).or_default();
            for item in parse_id_items(f, 2)? {
                match item {
                    IdItem::One(gid) => entry.push((gid, comps.clone())),
                    IdItem::Range { first, last, step } => {
                        spc1_ranges.push(Spc1Range { sid, first, last, step, comps: comps.clone() });
                    }
                }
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
                        // 0 = blank, checked once it is known whether `gid` is a scalar point.
                        let comp = match parse_dof_comps(get(i_c))?[..] {
                            [] => 0,
                            [c] => c,
                            _ => {
                                return Err(NastranError::fatal_2101(
                                    "IFP",
                                    format!(
                                        "MPC {sid} (line {}): component '{}' of grid {gid} must be a single digit; write one term per component.",
                                        card.line_no,
                                        get(i_c)
                                    ),
                                ));
                            }
                        };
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
                    base.omits.push((gid, parse_dof_comps(get(i + 1))?));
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
                    base.suports.push((gid, parse_dof_comps(get(i + 1))?));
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
                    entry.push((gid, parse_dof_comps(get(i + 1))?));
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
            // V1, V2 and ND all blank mean the lowest root only (Autodesk Nastran Reference,
            // EIGRL, remark 6). `EigrlCard::default()` still means all modes for API callers.
            let nd = if v1.is_none() && v2.is_none() { nd.or(Some(1)) } else { nd };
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
        "MAT2" => {
            let mid = parse_nastran_u32(get(0))?;
            let mut g = [0.0; 6];
            for (i, g) in g.iter_mut().enumerate() {
                *g = parse_opt_f64(f, 1 + i, 0.0)?;
            }
            base.mat2s.insert(mid, Mat2 { mid, g, rho: parse_opt_f64(f, 7, 0.0)? });
        }
        "MAT9" => {
            let mid = parse_nastran_u32(get(0))?;
            let mut g = [0.0; 21];
            for (i, g) in g.iter_mut().enumerate() {
                *g = parse_opt_f64(f, 1 + i, 0.0)?;
            }
            base.mat9s.insert(mid, Mat9 { mid, g, rho: parse_opt_f64(f, 22, 0.0)? });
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
            let mut m = 0.0;
            let mut i = 1usize;
            while i < f.len() {
                match get(i).to_ascii_uppercase().as_str() {
                    "K" => {
                        for c in 0..6 {
                            k[c] = parse_opt_f64(f, i + 1 + c, 0.0)?;
                        }
                    }
                    "M" => m = parse_opt_f64(f, i + 1, 0.0)?,
                    // Damping and stress-recovery rows do not affect real normal modes.
                    "" | "B" | "GE" | "RCV" => {}
                    other => warnings.push(format!("PBUSH {pid}: '{other}' row ignored.")),
                }
                i += 8;
            }
            base.pbushes.insert(pid, PBush { pid, k, m });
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
            let ocid = if get(9).is_empty() { -1 } else { parse_nastran_i32(get(9))? };
            let offset = if ocid >= 0 { Some((ocid as u32, parse_vec3(f, 10)?)) } else { None };
            base.cbushes.push(CBush { eid, pid, ga, gb, orient: Orient::None, cid, s, offset });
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
            let sa = if get(16).is_empty() { None } else { Some(parse_nastran_u32(get(16))?) };
            let sb = if get(17).is_empty() { None } else { Some(parse_nastran_u32(get(17))?) };
            pending_orients.push(PendingOrient { target: OrientTarget::CBeam(base.cbeams.len()), card: "CBEAM", eid, ga, spec });
            base.cbeams.push(CBeam {
                eid,
                pid,
                ga,
                gb,
                v: [0.0; 3],
                pa: parse_pin_flags(get(8))?,
                pb: parse_pin_flags(get(9))?,
                wa: parse_vec3(f, 10)?,
                wb: parse_vec3(f, 13)?,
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
            // Continuation: TFLAG, T1..T4 (same columns for both cards).
            let mut corner_t = CornerThickness {
                relative: match get(9) {
                    "" | "0" => false,
                    "1" => true,
                    other => {
                        return Err(NastranError::fatal_2101(
                            "IFP",
                            format!("{} {eid} (line {}): TFLAG='{other}' must be 0 or 1.", card.name, card.line_no),
                        ));
                    }
                },
                ..Default::default()
            };
            for (k, t) in corner_t.t.iter_mut().take(nn).enumerate() {
                *t = parse_some_f64(f, 10 + k)?;
                if t.is_some_and(|t| !(t >= 0.0)) {
                    return Err(NastranError::fatal_2101(
                        "IFP",
                        format!("{} {eid} (line {}): T{} must be >= 0.", card.name, card.line_no, k + 1),
                    ));
                }
            }
            if nn == 4 {
                base.cquad4s.push(CQuad4 { eid, pid, g, orient, zoffs, corner_t });
            } else {
                base.ctria3s.push(CTria3 { eid, pid, g: [g[0], g[1], g[2]], orient, zoffs, corner_t });
            }
        }
        "PSOLID" => {
            let pid = parse_nastran_u32(get(0))?;
            let cordm = if get(2).is_empty() { None } else { Some(parse_nastran_i32(get(2))?) };
            base.psolids.insert(pid, PSolid { pid, mid: parse_nastran_u32(get(1))?, cordm });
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
        "RBAR" => {
            // `ALPHA` and `TREF` are for thermal loads, so they do not change the modes.
            base.rbars.push(Rbar {
                eid: parse_nastran_u32(get(0))?,
                ga: parse_nastran_u32(get(1))?,
                gb: parse_nastran_u32(get(2))?,
                cna: parse_pin_flags(get(3))?,
                cnb: parse_pin_flags(get(4))?,
                cma: parse_pin_flags(get(5))?,
                cmb: parse_pin_flags(get(6))?,
            });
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
                "{UNSUPPORTED_CARD}{other}' at line {}.",
                card.line_no
            ));
        }
    }
    Ok(())
}

/// Parse components, such as the pin flags `PA`/`PB`, into a bitmask (`bit c-1` = component `c`).
fn parse_pin_flags(s: &str) -> Result<u8, NastranError> {
    Ok(parse_dof_comps(s)?.iter().fold(0u8, |m, &c| m | (1u8 << (c - 1))))
}

/// Parse three consecutive real fields (blank = 0).
fn parse_vec3(f: &[String], idx: usize) -> Result<[f64; 3], NastranError> {
    Ok([parse_opt_f64(f, idx, 0.0)?, parse_opt_f64(f, idx + 1, 0.0)?, parse_opt_f64(f, idx + 2, 0.0)?])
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
/// Section properties are averaged over all stations (warning when tapered).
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
    // Stations: `SO, X/XB, A..NSM`, each followed by a stress line (C1..F2) when SO = YES.
    // The stress line of end A (fields 8..15) may be left out when stations follow.
    let is_station = |i: usize| matches!(g(i).as_str(), "YES" | "YESA" | "NO");
    let mut idx = if is_station(8) { 8usize } else { 16 };
    let mut stations: Vec<(f64, [Option<f64>; 6])> = Vec::new();
    while idx < f.len() && is_station(idx) {
        let x = parse_opt_f64(f, idx + 1, 1.0)?;
        if !(x > 0.0 && x <= 1.0 + 1e-12) {
            return Err(NastranError::fatal_2101("IFP", format!("PBEAM {pid}: station X/XB={x} must be in (0, 1].")));
        }
        let mut v = [None; 6];
        for (k, val) in v.iter_mut().enumerate() {
            *val = parse_some_f64(f, idx + 2 + k)?;
        }
        stations.push((x, v));
        idx += if g(idx) == "YES" && !is_station(idx + 8) { 16 } else { 8 };
    }
    stations.sort_by(|p, q| p.0.total_cmp(&q.0));
    // End B defaults to end A; intermediate blanks are interpolated between the ends.
    let mut b = a;
    if let Some((x, v)) = stations.last()
        && (x - 1.0).abs() < 1e-12
    {
        for k in 0..6 {
            b[k] = v[k].unwrap_or(a[k]);
        }
        stations.pop();
    }
    // Length-weighted (trapezoidal) average over all stations.
    let mut mean = [0.0f64; 6];
    let (mut x0, mut v0) = (0.0, a);
    let mut varies = false;
    for (x, v) in stations.iter().map(|(x, v)| (*x, *v)).chain([(1.0, b.map(Some))]) {
        let mut v1 = [0.0; 6];
        for k in 0..6 {
            v1[k] = v[k].unwrap_or(a[k] + (b[k] - a[k]) * x);
            mean[k] += 0.5 * (v0[k] + v1[k]) * (x - x0);
            varies |= (a[k] - v1[k]).abs() > 1e-12 * a[k].abs().max(1e-300);
        }
        (x0, v0) = (x, v1);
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
    let tapered = varies
        || cw_a != cw_b
        || nsi_a != nsi_b
        || m1a != m1b
        || m2a != m2b
        || n1a != n1b
        || n2a != n2b;
    if tapered {
        warnings.push(format!("PBEAM {pid}: tapered section approximated by the length-weighted average of its stations."));
    }
    let avg = |x: f64, y: f64| 0.5 * (x + y);
    pbeams.insert(
        pid,
        PBeam {
            pid,
            mid,
            area: mean[0],
            i1: mean[1],
            i2: mean[2],
            i12: mean[3],
            j: mean[4],
            nsm: mean[5],
            k1,
            k2,
            nsi: avg(nsi_a, nsi_b),
            cw: avg(cw_a, cw_b),
            m1: avg(m1a, m1b),
            m2: avg(m2a, m2b),
            n1: avg(n1a, n1b),
            n2: avg(n2a, n2b),
            averaged: tapered,
        },
    );
    Ok(())
}

/// One entry of an ID list: a single ID, or `A THRU B [BY S]`.
enum IdItem {
    One(u32),
    Range { first: u32, last: u32, step: u32 },
}

/// Parse an ID list starting at `start_idx`.
fn parse_id_items(fields: &[String], start_idx: usize) -> Result<Vec<IdItem>, NastranError> {
    let toks: Vec<&str> = fields
        .iter()
        .skip(start_idx)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let mut items = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let first = parse_nastran_u32(toks[i])?;
        if i + 2 < toks.len() && toks[i + 1].eq_ignore_ascii_case("THRU") {
            let last = parse_nastran_u32(toks[i + 2])?;
            let mut step = 1u32;
            if i + 4 < toks.len() && toks[i + 3].eq_ignore_ascii_case("BY") {
                step = parse_nastran_u32(toks[i + 4])?.max(1);
                i += 5;
            } else {
                i += 3;
            }
            items.push(IdItem::Range { first, last, step });
        } else {
            items.push(IdItem::One(first));
            i += 1;
        }
    }
    Ok(items)
}

/// Parse an ID list starting at `start_idx`, expanding NASTRAN `A THRU B [BY S]` ranges.
fn parse_id_list_with_thru(
    fields: &[String],
    start_idx: usize,
    out: &mut Vec<u32>,
) -> Result<(), NastranError> {
    for item in parse_id_items(fields, start_idx)? {
        match item {
            IdItem::One(id) => out.push(id),
            IdItem::Range { first, last, step } => out.extend((first..=last).step_by(step as usize)),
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
    fn star_of_a_large_field_card_may_stand_apart_from_its_name() {
        let line = |f0: &str, a: &str, b: &str, c: &str, d: &str| format!("{f0:<8}{a:<16}{b:<16}{c:<16}{d:<16}*\n");
        for name in ["GRID*", "GRID   *", "GRID  *"] {
            let bulk = format!("{}*       .5\n", line(name, "7", "", "1.25", "-3."));
            let m = parse_bdf_str(&format!("SOL 103\nCEND\nBEGIN BULK\n{bulk}ENDDATA\n"), None).unwrap().base_model;
            assert_eq!((&m.grids.ids[..], m.grids.x[0], m.grids.y[0], m.grids.z[0]), (&[7][..], 1.25, -3.0, 0.5), "{name}");
        }
    }

    #[test]
    fn shared_element_ids_are_named_in_one_warning() {
        let shared = |bulk: &str| {
            let d = parse_bdf_str(&format!("SOL 103\nCEND\nMETHOD = 1\nBEGIN BULK\nEIGRL,1,,,1\n{bulk}ENDDATA\n"), None).unwrap();
            let found: Vec<String> = d.parse_warnings.iter().filter(|w| w.contains("share an ID")).cloned().collect();
            found
        };
        let base = "CONROD,7,1,2,1,1.-4\nCONM2,8,1,,2.\nRBE2,9,1,123,2\n";
        assert!(shared(base).is_empty());
        let w = shared(&format!("{base}RBE2,7,1,123,3\nCONM2,9,2,,1.\nCONM2,7,2,,1.\n"));
        assert!(w.len() == 1 && w[0].contains("ID: 7 (CONROD, CONM2, RBE2), 9 (CONM2, RBE2)."), "{w:?}");
        let many: String = (1..=12).map(|i| format!("CONROD,{i},1,2,1,1.-4\nCONM2,{i},1,,2.\n")).collect();
        let w = shared(&many);
        assert!(w.len() == 1 && w[0].contains("10 (CONROD, CONM2) and 2 more.") && !w[0].contains("11 ("), "{w:?}");
    }

    #[test]
    fn autospc_in_case_control() {
        let parse = |case: &str| {
            let bulk = "PARAM,AUTOSPC,NO\nEIGRL,1,,,1\nGRID,1,,0.,0.,0.\n";
            let d = parse_bdf_str(&format!("SOL 103\nCEND\n{case}\nMETHOD = 1\nBEGIN BULK\n{bulk}ENDDATA\n"), None)?;
            Ok::<_, NastranError>(d.subcases[0].params.autospc)
        };
        for on in ["AUTOSPC", "Autospc(noprint)", "AUTOSPC (NOPRINT, PUNCH) = YES", "AUTOSPC(PRINT)=YES", "AUTOSPC = YES"] {
            assert!(parse(on).unwrap(), "{on}");
        }
        assert!(!parse("AUTOSPC(NOPRINT) = NO").unwrap() && !parse("TITLE = x").unwrap());
        for bad in ["AUTOSPC(EPS=1.-6) = YES", "AUTOSPC(MPC) = YES", "AUTOSPC(NOPRINT, ZERO)", "AUTOSPC NO", "AUTOSPC = MAYBE", "AUTOSPC(NOPRINT"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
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
