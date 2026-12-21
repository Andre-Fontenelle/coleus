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

    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let upper = trimmed.to_ascii_uppercase();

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

        // Key = Value commands
        if let Some(eq_idx) = trimmed.find('=') {
            let lhs_raw = trimmed[..eq_idx].trim();
            let rhs_raw = trimmed[eq_idx + 1..].trim();
            let lhs_cmd = lhs_raw
                .split(['(', ' ', '\t'])
                .next()
                .unwrap_or("")
                .to_ascii_uppercase();
            let rhs_up = rhs_raw.to_ascii_uppercase();

            match lhs_cmd.as_str() {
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
                "DISP" | "DISPLACEMENT" | "VECTOR" => {
                    record_output_req(&mut target.output_requests, "DISP", &rhs_up);
                }
                "SPCFORCES" | "SPCF" => {
                    record_output_req(&mut target.output_requests, "SPCFORCES", &rhs_up);
                }
                "ELFORCE" | "FORCE" | "ELF" => {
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
                _ => {}
            }
        }
    }

    Ok(ParsedCaseControl {
        title,
        global,
        subcases,
        rigid,
    })
}

fn record_output_req(list: &mut Vec<String>, name: &str, rhs_up: &str) {
    if rhs_up == "NONE" {
        list.retain(|x| x != name);
    } else if !list.iter().any(|x| x == name) {
        list.push(name.to_string());
    }
}
