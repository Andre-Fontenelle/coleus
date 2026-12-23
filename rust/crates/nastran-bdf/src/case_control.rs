//! NASTRAN Case Control parser supporting global defaults, multi-`SUBCASE` blocks,
//! `METHOD`/`SPC`/`MPC`/`SUPORT1` selection, output requests, and Case Control `PARAM`
//! overrides (strict precedence: subcase `PARAM` > global Case Control `PARAM` > Bulk `PARAM`).

use std::collections::HashMap;

use nastran_core::{ModelParams, NastranError};

use crate::lexer::{parse_nastran_f64, parse_nastran_i32, parse_nastran_u32};

/// Raw Case Control selections for a single subcase (or global header).
#[derive(Clone, Debug, Default)]
pub struct CaseControlBlock {
    pub id: u32,
    pub label: String,
    pub method_sid: Option<u32>,
    pub spc_sid: Option<u32>,
    pub mpc_sid: Option<u32>,
    pub suport1_sid: Option<u32>,
    pub output_requests: Vec<String>,
    /// Case Control `PARAM, NAME, VAL` overrides keyed by uppercase parameter name.
    pub param_overrides: HashMap<String, String>,
}

/// Parsed Case Control deck.
#[derive(Clone, Debug)]
pub struct ParsedCaseControl {
    pub title: String,
    pub global: CaseControlBlock,
    pub subcases: Vec<CaseControlBlock>,
    /// `RIGID = LINEAR | LAGRAN | LGELIM` (uppercase) if present.
    pub rigid: Option<String>,
    /// Commands that were not recognised, one message each.
    pub warnings: Vec<String>,
}

/// What to do with a Case Control command.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    /// Selects part of the model or the solution; read by [`parse_case_control`].
    Select,
    /// Output requests and text; read by [`parse_case_control`].
    Output,
    /// Output control with no effect on the results; nothing to do.
    Quiet,
    /// Changes the model or the solution and is not supported: the run must stop.
    Unsupported,
}

/// Known commands. Anything else gives a warning.
const COMMANDS: &[(Action, &[&str])] = &[
    (Action::Select, &["METHOD", "SPC", "MPC", "SUPORT1", "RIGID", "ANALYSIS", "AUTOSPC"]),
    (
        Action::Output,
        &[
            "TITLE", "SUBTITLE", "LABEL", "DISPLACEMENT", "VECTOR", "SPCFORCES", "ELFORCE", "FORCE", "MEFFMASS", "STRESS",
            "ELSTRESS",
        ],
    ),
    (
        Action::Quiet,
        &[
            "ECHO", "SET", "OUTPUT", "LINE", "MAXLINES", "PAGE", "PLOTID", "POST", "DATAREC", "STRAIN", "ELSTRAIN", "STRFIELD",
            "GPSTRESS", "GPSTRAIN", "GPFORCE", "GPKE", "GPSDCON", "ELSDCON", "ESE", "EKE", "EDE", "OLOAD", "MPCFORCES",
            "ACCELERATION", "VELOCITY", "SVECTOR", "SDISPLACEMENT", "SVELOCITY", "SACCELERATION", "ELSUM", "WEIGHTCHECK",
            "GROUNDCHECK", "EQUILIBRIUM", "MODALKE", "MODALSE", "MCFRACTION", "MAXMIN", "BOUTPUT", "SURFACE", "VOLUME",
            "HOUTPUT", "THERMAL",
        ],
    ),
    (
        Action::Unsupported,
        &[
            "STATSUB", "K2GG", "M2GG", "B2GG", "K42GG", "A2GG", "K2PP", "M2PP", "B2PP", "TFL", "NSM", "SUBCOM", "SUBSEQ",
            "SUBSEQ1", "REPCASE", "SYM", "SYMCOM", "SYMSEQ", "SUPER", "SEALL", "AUXMODEL", "MFLUID", "CMETHOD", "RMETHOD",
            "HARMONICS", "AXISYMMETRIC", "DSYM", "NLPARM", "NLSTEP", "NONLINEAR", "BCONTACT", "BCSET", "BGSET", "BOLTLD",
            "ACTIVAT", "DEACTEL", "SKIP",
        ],
    ),
];

/// `Quiet` commands that ask for a results table.
const TABLES: &[&str] = &[
    "STRAIN", "ELSTRAIN", "STRFIELD", "GPSTRESS", "GPSTRAIN", "GPFORCE", "GPKE", "GPSDCON", "ELSDCON", "ESE", "EKE", "EDE",
    "OLOAD", "MPCFORCES", "ACCELERATION", "VELOCITY", "SVECTOR", "SDISPLACEMENT", "SVELOCITY", "SACCELERATION", "ELSUM",
    "WEIGHTCHECK", "GROUNDCHECK", "EQUILIBRIUM", "MODALKE", "MODALSE", "MCFRACTION",
];

/// Full name and action of a command. Names may be shortened to four or more letters.
/// `Ok(None)`: unknown. `Err`: the names that an ambiguous abbreviation could mean.
fn find_command(cmd: &str) -> Result<Option<(&'static str, Action)>, Vec<(&'static str, Action)>> {
    let all = || COMMANDS.iter().flat_map(|&(a, names)| names.iter().map(move |&n| (n, a)));
    // Short forms that are not prefixes of the full name, or shorter than four letters.
    let cmd = if cmd == "ELF" { "ELFORCE" } else { cmd };
    if let Some(hit) = all().find(|(n, _)| *n == cmd) {
        return Ok(Some(hit));
    }
    if cmd.len() < 4 {
        return Ok(None);
    }
    let hits: Vec<_> = all().filter(|(n, _)| n.starts_with(cmd)).collect();
    match hits.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(*one)),
        // Same meaning for this program whichever name was intended.
        [first, rest @ ..] if first.1 != Action::Select && first.1 != Action::Output && rest.iter().all(|h| h.1 == first.1) => {
            Ok(Some(*first))
        }
        _ => Err(hits),
    }
}

/// Apply one `PARAM, NAME, VALUE` entry onto `ModelParams` (used for both Bulk Data
/// and Case Control overrides so precedence is exact!).
pub fn apply_param(
    params: &mut ModelParams,
    name_raw: &str,
    val_raw: &str,
    warnings: &mut Vec<String>,
) -> Result<(), NastranError> {
    let name = name_raw.trim().to_ascii_uppercase();
    let val = val_raw.trim();
    match name.as_str() {
        "AUTOSPC" => {
            let up = val.to_ascii_uppercase();
            params.autospc = up == "YES" || up == "TRUE" || up == "1";
        }
        "EPZERO" => {
            params.epzero = parse_nastran_f64(val)?;
        }
        "GRDPNT" => {
            params.grdpnt = parse_nastran_i32(val)?;
        }
        "WTMASS" => {
            params.wtmass = parse_nastran_f64(val)?;
        }
        "COUPMASS" => {
            params.coupmass = parse_nastran_i32(val)?;
        }
        "K6ROT" => {
            let v = parse_nastran_f64(val)?;
            if !(v >= 0.0) {
                return Err(NastranError::fatal_2101("IFP", format!("PARAM,K6ROT must be >= 0 (got {v}).")));
            }
            params.k6rot = v;
        }
        "PRGPST" | "POST" | "BAILOUT" | "MAXRATIO" | "RESVEC" => {
            // Recognized NASTRAN parameters
        }
        _ => {
            warnings.push(format!("Ignoring unrecognized PARAM,{name},{val}."));
        }
    }
    Ok(())
}

/// Parse Case Control lines into `ParsedCaseControl`.
pub fn parse_case_control(lines: &[(usize, String)]) -> Result<ParsedCaseControl, NastranError> {
    let mut title = String::from("NASTRAN SOL 103");
    let mut global = CaseControlBlock {
        id: 0,
        label: String::new(),
        ..Default::default()
    };
    let mut subcases: Vec<CaseControlBlock> = Vec::new();
    let mut in_subcase = false;
    let mut rigid: Option<String> = None;
    let mut warnings: Vec<String> = Vec::new();
    // The line before ended with a comma, so this one continues it (long SET lists).
    let mut continued = false;
    // Inside a plotter section (`OUTPUT(XYPLOT)` and similar), which has its own commands.
    let mut plotter = false;

    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let upper = trimmed.to_ascii_uppercase();
        if std::mem::replace(&mut continued, trimmed.ends_with(',')) {
            continue;
        }

        if upper.starts_with("SUBCASE") {
            let rest = trimmed["SUBCASE".len()..]
                .trim()
                .trim_start_matches('=')
                .trim();
            let sid = parse_nastran_u32(rest).map_err(|_| {
                NastranError::fatal_2101(
                    "IFP",
                    format!("Invalid SUBCASE ID at line {line_no}: '{trimmed}'"),
                )
            })?;
            // Inherit global defaults into new subcase
            let mut sc = global.clone();
            sc.id = sid;
            sc.label = format!("SUBCASE {sid}");
            subcases.push(sc);
            in_subcase = true;
            plotter = false;
            continue;
        }

        let target: &mut CaseControlBlock = if in_subcase {
            subcases.last_mut().unwrap()
        } else {
            &mut global
        };

        // Handle `PARAM, NAME, VAL` in Case Control
        if upper.starts_with("PARAM") && (upper.len() == 5 || upper.as_bytes()[5] == b',' || upper.as_bytes()[5] == b' ') {
            let parts: Vec<&str> = trimmed.split(',').map(|p| p.trim()).collect();
            if parts.len() >= 3 {
                target
                    .param_overrides
                    .insert(parts[1].to_ascii_uppercase(), parts[2].to_string());
            } else {
                let ws: Vec<&str> = trimmed.split_whitespace().collect();
                if ws.len() >= 3 {
                    target
                        .param_overrides
                        .insert(ws[1].to_ascii_uppercase(), ws[2].to_string());
                }
            }
            continue;
        }

        if plotter {
            continue;
        }

        // `COMMAND(options) = value`, or a command without a value.
        let (lhs_raw, rhs) = match trimmed.split_once('=') {
            Some((l, r)) => (l.trim(), Some(r.trim())),
            None => (trimmed, None),
        };
        let lhs_up = lhs_raw.to_ascii_uppercase();
        let lhs_cmd = lhs_up.split(['(', ' ', '\t', ',']).next().unwrap_or("");
        let fatal = |what: &str| Err(NastranError::fatal_2101("IFP", format!("Case Control line {line_no}, '{trimmed}': {what}")));
        let (cmd, action) = match find_command(lhs_cmd) {
            Ok(Some(hit)) => hit,
            Ok(None) => {
                warnings.push(format!("Ignoring unrecognized Case Control command '{trimmed}' (line {line_no})."));
                continue;
            }
            Err(hits) => {
                let names = hits.iter().map(|h| h.0).collect::<Vec<_>>().join(", ");
                if hits.iter().any(|h| matches!(h.1, Action::Select | Action::Unsupported)) {
                    return fatal(&format!("ambiguous abbreviation ({names})."));
                }
                warnings.push(format!("Ignoring ambiguous Case Control command '{trimmed}' (line {line_no}): {names}."));
                continue;
            }
        };
        match action {
            Action::Unsupported => {
                return fatal(&format!("{cmd} changes the model or the solution and is not supported. Remove it to run without it."));
            }
            Action::Quiet => {
                // Remembered only so that the f06 can say that the table is missing.
                if let (true, Some(v)) = (TABLES.contains(&cmd), rhs) {
                    record_output_req(&mut target.output_requests, cmd, &v.to_ascii_uppercase());
                }
                plotter = cmd == "OUTPUT" && (lhs_up.contains("PLOT") || lhs_up.contains("XYOUT"));
                continue;
            }
            Action::Select | Action::Output => {}
        }
        // Text such as a title may end with a comma without being continued.
        if matches!(cmd, "TITLE" | "SUBTITLE" | "LABEL") {
            continued = false;
        }
        // `AUTOSPC` alone means YES.
        let rhs = rhs.or((cmd == "AUTOSPC").then_some("YES"));
        let Some(rhs_raw) = rhs else {
            if action == Action::Select {
                return fatal(&format!("{cmd} needs '=' and a value."));
            }
            warnings.push(format!("Ignoring Case Control command without '=': '{trimmed}' (line {line_no})."));
            continue;
        };
        let rhs_up = rhs_raw.to_ascii_uppercase();

        match cmd {
            "TITLE" => {
                if !in_subcase {
                    title = rhs_raw.to_string();
                }
            }
            "SUBTITLE" | "LABEL" => {
                if in_subcase {
                    target.label = rhs_raw.to_string();
                }
            }
            "METHOD" => {
                if rhs_up != "NONE" {
                    target.method_sid = Some(parse_nastran_u32(rhs_raw)?);
                } else {
                    target.method_sid = None;
                }
            }
            "SPC" => {
                if rhs_up != "NONE" {
                    target.spc_sid = Some(parse_nastran_u32(rhs_raw)?);
                } else {
                    target.spc_sid = None;
                }
            }
            "MPC" => {
                if rhs_up != "NONE" {
                    target.mpc_sid = Some(parse_nastran_u32(rhs_raw)?);
                } else {
                    target.mpc_sid = None;
                }
            }
            "SUPORT1" => {
                if rhs_up != "NONE" {
                    target.suport1_sid = Some(parse_nastran_u32(rhs_raw)?);
                } else {
                    target.suport1_sid = None;
                }
            }
            "DISPLACEMENT" | "VECTOR" => {
                record_output_req(&mut target.output_requests, "DISP", &rhs_up);
            }
            "SPCFORCES" => {
                record_output_req(&mut target.output_requests, "SPCFORCES", &rhs_up);
            }
            "ELFORCE" | "FORCE" => {
                record_output_req(&mut target.output_requests, "ELFORCE", &rhs_up);
            }
            "MEFFMASS" => {
                record_output_req(&mut target.output_requests, "MEFFMASS", &rhs_up);
            }
            "STRESS" | "ELSTRESS" => {
                record_output_req(&mut target.output_requests, "STRESS", &rhs_up);
            }
            "RIGID" => {
                rigid = Some(rhs_up.clone());
            }
            "ANALYSIS" => {
                if !matches!(rhs_up.as_str(), "MODES" | "NORMAL" | "NORMAL MODES") {
                    return fatal("only normal modes (ANALYSIS = MODES) are supported.");
                }
            }
            "AUTOSPC" => {
                // The print and punch options do not change the solution; all others do.
                let options = lhs_up[lhs_cmd.len()..].trim();
                let options = match options.strip_prefix('(') {
                    Some(o) => o.strip_suffix(')'),
                    None => options.is_empty().then_some(""),
                };
                let harmless = |o: &str| matches!(o.trim(), "" | "PRINT" | "NOPRINT" | "PUNCH" | "NOPUNCH");
                if !options.is_some_and(|o| o.split(',').all(harmless)) || !matches!(rhs_up.as_str(), "YES" | "NO") {
                    return fatal("only AUTOSPC = YES or NO is supported here, with no options but (NO)PRINT and (NO)PUNCH. Use PARAM,EPZERO for the tolerance.");
                }
                target.param_overrides.insert("AUTOSPC".into(), rhs_up);
            }
            other => unreachable!("Case Control command {other} has no handler"),
        }
    }

    Ok(ParsedCaseControl {
        title,
        global,
        subcases,
        rigid,
        warnings,
    })
}

fn record_output_req(list: &mut Vec<String>, name: &str, rhs_up: &str) {
    if rhs_up == "NONE" {
        list.retain(|x| x != name);
    } else if !list.iter().any(|x| x == name) {
        list.push(name.to_string());
    }
}
