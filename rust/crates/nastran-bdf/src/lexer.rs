//! Memory-mapped NASTRAN BDF lexer: `INCLUDE` expansion with cycle detection,
//! section splitting (Executive / Case Control / Bulk Data), small-field / large-field /
//! free-field card assembly with continuations, and NASTRAN float parsing (`1.0-5`, `D`).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use nastran_core::NastranError;

/// One assembled Bulk Data card (parent + all continuation lines concatenated into fields).
#[derive(Clone, Debug)]
pub struct RawCard {
    pub name: String,
    /// Fields 1..N (excluding field 0 = card name, excluding continuation tags).
    pub fields: Vec<String>,
    pub line_no: usize,
}

/// Split deck sections ready for Case Control and Bulk Data parsers.
#[derive(Clone, Debug)]
pub struct LexedDeck {
    pub sol: u32,
    pub case_control_lines: Vec<(usize, String)>,
    pub bulk_cards: Vec<RawCard>,
    pub warnings: Vec<String>,
}

/// Strip NASTRAN `$` inline comment from a line (respecting single quotes for `INCLUDE`).
pub fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quote = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\'' {
            in_quote = !in_quote;
        } else if b == b'$' && !in_quote {
            return &line[..i];
        }
    }
    line
}

/// Expand ASCII tabs to 8-column NASTRAN field stops.
fn expand_tabs(s: &str) -> String {
    if !s.contains('\t') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 16);
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let spaces = 8 - (col % 8);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    out
}

/// Check if a line is an `INCLUDE` directive and extract the referenced path string.
fn parse_include_directive(line: &str) -> Option<String> {
    let trimmed = strip_comment(line).trim();
    if trimmed.len() < 8 {
        return None;
    }
    let upper_prefix: String = trimmed.chars().take(7).collect::<String>().to_ascii_uppercase();
    if upper_prefix != "INCLUDE" {
        return None;
    }
    let rest = trimmed[7..].trim();
    if rest.is_empty() {
        return None;
    }
    // Strip optional enclosing single or double quotes
    if let Some(stripped) = rest.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        Some(stripped.trim().to_string())
    } else if let Some(stripped) = rest.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Some(stripped.trim().to_string())
    } else {
        Some(rest.to_string())
    }
}

/// Read a file via `memmap2::Mmap` (falling back cleanly on empty files) and expand
/// `INCLUDE` directives recursively with canonical-path cycle detection.
pub fn read_file_lines_with_includes(path: &Path) -> Result<Vec<(usize, String)>, NastranError> {
    let canon = std::fs::canonicalize(path).map_err(|e| {
        NastranError::fatal_2101("IFP", format!("Cannot open BDF file '{}': {e}", path.display()))
    })?;
    let mut active_stack = HashSet::new();
    let mut out = Vec::new();
    expand_file_recursive(&canon, &mut active_stack, &mut out)?;
    Ok(out)
}

/// Expand lines from an in-memory BDF string, resolving `INCLUDE` relative to `base_dir` if given.
pub fn read_str_lines_with_includes(
    content: &str,
    base_dir: Option<&Path>,
) -> Result<Vec<(usize, String)>, NastranError> {
    let mut active_stack = HashSet::new();
    let mut out = Vec::new();
    expand_text_recursive(content, base_dir, &mut active_stack, &mut out)?;
    Ok(out)
}

fn expand_file_recursive(
    canon_path: &Path,
    active_stack: &mut HashSet<PathBuf>,
    out: &mut Vec<(usize, String)>,
) -> Result<(), NastranError> {
    if !active_stack.insert(canon_path.to_path_buf()) {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!("Cyclic INCLUDE detected involving '{}'.", canon_path.display()),
        ));
    }

    let file = File::open(canon_path).map_err(|e| {
        NastranError::fatal_2101(
            "IFP",
            format!("Failed to open INCLUDE file '{}': {e}", canon_path.display()),
        )
    })?;
    let meta = file.metadata().map_err(|e| {
        NastranError::fatal_2101("IFP", format!("Failed to stat '{}': {e}", canon_path.display()))
    })?;

    let parent = canon_path.parent();
    if meta.len() > 0 {
        // SAFETY: Read-only mmap of static input deck file for duration of parse.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            NastranError::fatal_2101(
                "IFP",
                format!("Failed to mmap '{}': {e}", canon_path.display()),
            )
        })?;
        let text = String::from_utf8_lossy(&mmap);
        expand_text_recursive(&text, parent, active_stack, out)?;
    }

    active_stack.remove(canon_path);
    Ok(())
}

fn expand_text_recursive(
    text: &str,
    base_dir: Option<&Path>,
    active_stack: &mut HashSet<PathBuf>,
    out: &mut Vec<(usize, String)>,
) -> Result<(), NastranError> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line_no = i + 1;
        let raw_line = lines[i];
        // Handle multi-line quoted INCLUDE (standard NASTRAN allows path split across lines)
        let mut combined = raw_line.to_string();
        if let Some(inc_target) = parse_include_directive(&combined) {
            let inc_path = Path::new(&inc_target);
            let resolved = if inc_path.is_absolute() {
                inc_path.to_path_buf()
            } else if let Some(dir) = base_dir {
                dir.join(inc_path)
            } else {
                inc_path.to_path_buf()
            };
            let canon = std::fs::canonicalize(&resolved).map_err(|e| {
                NastranError::fatal_2101(
                    "IFP",
                    format!(
                        "INCLUDE '{}' (line {line_no}) could not be resolved at '{}': {e}",
                        inc_target,
                        resolved.display()
                    ),
                )
            })?;
            expand_file_recursive(&canon, active_stack, out)?;
        } else {
            // Strip trailing CR if CRLF
            if combined.ends_with('\r') {
                combined.pop();
            }
            out.push((line_no, combined));
        }
        i += 1;
    }
    Ok(())
}

/// Split lines into Executive Control, Case Control, and Bulk Data, and assemble Bulk Data cards.
pub fn lex_deck(lines: &[(usize, String)]) -> Result<LexedDeck, NastranError> {
    let mut sol = 103u32;
    let mut warnings = Vec::new();

    // Detect whether deck has CEND / BEGIN BULK headers
    let cend_pos = lines.iter().position(|(_, l)| {
        let t = strip_comment(l).trim().to_ascii_uppercase();
        t == "CEND" || t.starts_with("CEND ")
    });
    let begin_bulk_pos = lines.iter().position(|(_, l)| {
        let t = strip_comment(l).trim().to_ascii_uppercase();
        t.starts_with("BEGIN") && t.contains("BULK")
    });

    let (exec_slice, cc_slice, bulk_slice): (&[(usize, String)], &[(usize, String)], &[(usize, String)]) =
        match (cend_pos, begin_bulk_pos) {
            (Some(c), Some(b)) if c < b => (&lines[..c], &lines[c + 1..b], &lines[b + 1..]),
            (None, Some(b)) => (&[][..], &lines[..b], &lines[b + 1..]),
            (Some(c), None) => (&lines[..c], &lines[c + 1..], &[][..]),
            _ => (&[][..], &[][..], lines),
        };

    // Parse Executive Control (extract SOL)
    for (_, line) in exec_slice {
        let t = strip_comment(line).trim();
        let up = t.to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix("SOL ") {
            let tok = rest.split([',', ' ', '\t']).next().unwrap_or("").trim();
            if tok == "SEMODES" || tok == "MODES" {
                sol = 103;
            } else if let Ok(v) = tok.parse::<u32>() {
                sol = v;
                if sol != 103 {
                    warnings.push(format!(
                        "Executive Control specifies SOL {sol}; executing with SOL 103 normal modes solver."
                    ));
                }
            }
        }
    }

    let case_control_lines: Vec<(usize, String)> = cc_slice
        .iter()
        .filter_map(|(ln, l)| {
            let s = strip_comment(l).trim();
            if s.is_empty() {
                None
            } else {
                Some((*ln, s.to_string()))
            }
        })
        .collect();

    let bulk_cards = assemble_bulk_cards(bulk_slice)?;

    Ok(LexedDeck {
        sol,
        case_control_lines,
        bulk_cards,
        warnings,
    })
}

/// Extract the fixed-width character columns `[start..end)` (handling short lines).
fn slice_cols(s: &[char], start: usize, end: usize) -> String {
    let hi = end.min(s.len());
    if start >= hi {
        return String::new();
    }
    s[start..hi].iter().collect::<String>().trim().to_string()
}

/// One physical Bulk Data line split into its fields.
struct BulkLine {
    /// Card name or continuation tag (field 1).
    f0: String,
    /// Data fields: 8, or 4 for large-field lines.
    mid: Vec<String>,
    /// Continuation tag (field 10, or field 6 for large-field lines).
    cont: String,
    free_field: bool,
}

/// Split one Bulk Data physical line. Supports free-field (comma), large-field (`*`),
/// free-field large (both) and small-field (8-char). Anything that would be lost is fatal.
fn split_bulk_line(raw: &str, line_no: usize) -> Result<BulkLine, NastranError> {
    let fatal = |msg: String| NastranError::fatal_2101("IFP", format!("Bulk Data line {line_no}: {msg}"));
    let expanded = expand_tabs(raw);
    let free_field = expanded.contains(',');
    let chars: Vec<char> = expanded.chars().collect();
    let used = if free_field { &chars[..] } else { &chars[..chars.len().min(72)] };
    if let Some(c) = used.iter().find(|c| !c.is_ascii()) {
        return Err(fatal(format!("non-ASCII character '{c}' in '{}'.", expanded.trim())));
    }
    let is_large = |f0: &str| f0.ends_with('*') || f0.starts_with('*');

    if free_field {
        let parts: Vec<&str> = expanded.split(',').map(str::trim).collect();
        let f0 = parts[0].to_string();
        let n = if is_large(&f0) { 4 } else { 8 };
        let field = |k: usize| parts.get(k).map(|p| p.to_string()).unwrap_or_default();
        if let Some(extra) = parts.iter().skip(n + 2).find(|p| !p.is_empty()) {
            return Err(fatal(format!(
                "'{extra}' is past field {}; continue the card on a new line: '{}'.",
                n + 2,
                expanded.trim()
            )));
        }
        return Ok(BulkLine { mid: (1..=n).map(field).collect(), cont: field(n + 1), f0, free_field });
    }

    let f0 = slice_cols(&chars, 0, 8);
    let width = if is_large(&f0) { 16 } else { 8 };
    let mid = (8..72).step_by(width).map(|c| slice_cols(&chars, c, c + width)).collect();
    Ok(BulkLine { f0, mid, cont: slice_cols(&chars, 72, 80), free_field })
}

/// Assemble Bulk Data physical lines into logical `RawCard`s with continuation joining.
fn assemble_bulk_cards(bulk_slice: &[(usize, String)]) -> Result<Vec<RawCard>, NastranError> {
    let mut cards: Vec<RawCard> = Vec::new();
    // Map expected continuation tag -> index into `cards` (supports non-adjacent explicit tags too!)
    let mut pending_tags: HashMap<String, usize> = HashMap::new();
    let mut last_card_idx: Option<usize> = None;
    // Field 10 of a free-field line that looks like data (`8`, `1.5`, `THRU`): it must turn out
    // to be the tag of a continuation line, otherwise a value was put one field too far.
    let mut suspect_tags: HashMap<String, usize> = HashMap::new();

    for (line_no, raw_line) in bulk_slice {
        let stripped = strip_comment(raw_line);
        if stripped.trim().is_empty() {
            continue;
        }
        let upper_trim = stripped.trim().to_ascii_uppercase();
        if upper_trim == "ENDDATA" || upper_trim.starts_with("ENDDATA ") {
            break;
        }

        let BulkLine { f0, mid, cont: cont_tag, free_field } = split_bulk_line(stripped, *line_no)?;
        suspect_tags.remove(&f0);
        let looks_like_data = !cont_tag.starts_with(['+', '*'])
            && (parse_nastran_f64(&cont_tag).is_ok() || cont_tag.eq_ignore_ascii_case("THRU"));
        if free_field && looks_like_data {
            suspect_tags.insert(cont_tag.clone(), *line_no);
        }

        // Determine if this line is a continuation line:
        // A bare `+` or `*` names nothing, so it continues the card directly above.
        // 1. Explicit match in `pending_tags` (ignoring leading '+'/'*' difference if normalized, or exact match)
        // 2. Blank field 0, or field 0 starting with '+' or '*'
        let is_cont_marker = f0.is_empty() || f0.starts_with('+') || f0.starts_with('*');
        let is_bare = |t: &str| t.is_empty() || t == "+" || t == "*";
        let matched_idx = if !is_bare(&f0) {
            pending_tags.remove(&f0).or_else(|| {
                // NASTRAN allows +TAG on parent and *TAG on continuation (or vice versa)
                if f0.starts_with('+') || f0.starts_with('*') {
                    let alt = format!(
                        "{}{}",
                        if f0.starts_with('+') { '*' } else { '+' },
                        &f0[1..]
                    );
                    pending_tags.remove(&alt)
                } else {
                    None
                }
            })
        } else {
            None
        };

        if let Some(target_idx) = matched_idx {
            cards[target_idx].fields.extend(mid);
            if !is_bare(&cont_tag) {
                pending_tags.insert(cont_tag, target_idx);
            }
            last_card_idx = Some(target_idx);
        } else if is_cont_marker {
            if let Some(target_idx) = last_card_idx {
                cards[target_idx].fields.extend(mid);
                if !is_bare(&cont_tag) {
                    pending_tags.insert(cont_tag, target_idx);
                }
            } else {
                return Err(NastranError::fatal_2101(
                    "IFP",
                    format!("Orphan continuation line at line {line_no}: '{stripped}'"),
                ));
            }
        } else {
            // New parent card
            // The `*` may stand anywhere after the name in field 1, as in `GRID   *`.
            let name = f0.trim_end_matches('*').trim_end().to_ascii_uppercase();
            let card_idx = cards.len();
            cards.push(RawCard {
                name,
                fields: mid,
                line_no: *line_no,
            });
            if !is_bare(&cont_tag) {
                pending_tags.insert(cont_tag, card_idx);
            }
            last_card_idx = Some(card_idx);
        }
    }

    if let Some((tag, line_no)) = suspect_tags.iter().min_by_key(|(_, ln)| **ln) {
        return Err(NastranError::fatal_2101(
            "IFP",
            format!("Bulk Data line {line_no}: '{tag}' is in the continuation field (field 10), not in a data field; continue the card on a new line."),
        ));
    }

    Ok(cards)
}

/// Parse a NASTRAN floating-point field supporting standard floats, Fortran `D`/`d`,
/// and NASTRAN implicit exponents (`1.0-5`, `1.-5`, `.5-3`, `-2.5+3`, `1+5`).
pub fn parse_nastran_f64(raw: &str) -> Result<f64, NastranError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(NastranError::fatal_2101("IFP", "Empty float field."));
    }
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }

    // Normalize 'D'/'d' -> 'e' and insert 'e' before implicit sign exponents
    let mut norm = String::with_capacity(s.len() + 2);
    let chars: Vec<char> = s.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch == 'D' || ch == 'd' {
            norm.push('e');
        } else if (ch == '+' || ch == '-') && i > 0 {
            let prev = chars[i - 1];
            if prev != 'e' && prev != 'E' && prev != 'd' && prev != 'D' {
                norm.push('e');
            }
            norm.push(ch);
        } else {
            norm.push(ch);
        }
    }

    norm.parse::<f64>().map_err(|_| {
        NastranError::fatal_2101(
            "IFP",
            format!("Invalid NASTRAN floating-point literal '{raw}' (normalized '{norm}')."),
        )
    })
}

/// Parse an optional NASTRAN float field (returns `Ok(default)` if blank).
pub fn parse_opt_f64(fields: &[String], idx: usize, default: f64) -> Result<f64, NastranError> {
    match fields.get(idx).map(|s| s.trim()) {
        None | Some("") => Ok(default),
        Some(s) => parse_nastran_f64(s),
    }
}

/// Parse an optional NASTRAN float field returning `None` if blank.
pub fn parse_some_f64(fields: &[String], idx: usize) -> Result<Option<f64>, NastranError> {
    match fields.get(idx).map(|s| s.trim()) {
        None | Some("") => Ok(None),
        Some(s) => Ok(Some(parse_nastran_f64(s)?)),
    }
}

/// Parse a NASTRAN integer field (`i32`).
pub fn parse_nastran_i32(raw: &str) -> Result<i32, NastranError> {
    let s = raw.trim();
    s.parse::<i32>().map_err(|_| {
        NastranError::fatal_2101("IFP", format!("Invalid NASTRAN integer literal '{raw}'."))
    })
}

/// Parse a NASTRAN unsigned integer field (`u32`).
pub fn parse_nastran_u32(raw: &str) -> Result<u32, NastranError> {
    let s = raw.trim();
    s.parse::<u32>().map_err(|_| {
        NastranError::fatal_2101(
            "IFP",
            format!("Invalid NASTRAN positive integer literal '{raw}'."),
        )
    })
}

/// Parse a NASTRAN DOF component string (e.g. `"123456"`, `"135"`, `"0"` -> empty).
pub fn parse_dof_comps(raw: &str) -> Result<Vec<u8>, NastranError> {
    let s = raw.trim();
    if s.is_empty() || s == "0" {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        let d = ch.to_digit(10).ok_or_else(|| {
            NastranError::fatal_2101("IFP", format!("Invalid DOF component string '{raw}'."))
        })? as u8;
        if d == 0 {
            continue;
        }
        if !(1..=6).contains(&d) {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!("DOF component {d} out of range 1..=6 in '{raw}'."),
            ));
        }
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out.sort_unstable();
    Ok(out)
}
