//! Phase 4: phase-boundary progress, cooperative cancellation, display topology / packed
//! binary stream, and the `.f06` / NPY / flat-binary / `.op2` writers.
//!
//! Content-level `.op2` validation against pyNastran lives in
//! `tests/test_phase4_outputs.py` (pyNastran is a Python package).

use std::sync::Mutex;

use nastran_core::{CancellationToken, NastranError, ProgressEvent, SolveConfig};
use nastran_sol103::output::{flatbin, npy, op2, result_arrays, write_f06};
use nastran_sol103::viz::{MESH_MAGIC, mode_translations_basic, pack_mesh, pack_mode_f32};
use nastran_sol103::{SubcaseResult, run_sol103_deck, run_sol103_deck_with_progress};

const NX: usize = 4;
const NY: usize = 2;
const NZ: usize = 1;

fn gid(i: usize, j: usize, k: usize) -> usize {
    1 + i + j * (NX + 1) + k * (NX + 1) * (NY + 1)
}

/// `NX x NY x NZ` CHEXA block (4 x 2 x 1 m), two subcases: clamped at x = 0 and free-free.
/// When `rotated_cd`, every grid with odd ID outputs displacements in a rotated `CORD2R`.
fn block_deck(rotated_cd: bool) -> String {
    let mut s = String::from(
        "SOL 103\nCEND\nTITLE = Phase 4 block\nDISP = ALL\nSUBCASE 1\n  LABEL = Clamped\n  METHOD = 1\n  SPC = 1\nSUBCASE 2\n  LABEL = Free\n  METHOD = 2\nBEGIN BULK\nEIGRL,1,,,4\nEIGRL,2,,,8\nMAT1,1,2.+11,,0.3,7800.\nPSOLID,1,1\n",
    );
    // CORD2R 5: origin 0, z-axis along (1,1,1), xz-plane point along (1,-1,0).
    s.push_str("CORD2R,5,0,0.,0.,0.,1.,1.,1.\n,1.,-1.,0.\n");
    for k in 0..=NZ {
        for j in 0..=NY {
            for i in 0..=NX {
                let g = gid(i, j, k);
                let cd = if rotated_cd && g % 2 == 1 { 5 } else { 0 };
                s.push_str(&format!("GRID,{g},0,{}.,{}.,{}.,{cd}\n", i, j, k));
            }
        }
    }
    let mut eid = 1;
    for k in 0..NZ {
        for j in 0..NY {
            for i in 0..NX {
                s.push_str(&format!(
                    "CHEXA,{eid},1,{},{},{},{},{},{}\n,{},{}\n",
                    gid(i, j, k),
                    gid(i + 1, j, k),
                    gid(i + 1, j + 1, k),
                    gid(i, j + 1, k),
                    gid(i, j, k + 1),
                    gid(i + 1, j, k + 1),
                    gid(i + 1, j + 1, k + 1),
                    gid(i, j + 1, k + 1)
                ));
                eid += 1;
            }
        }
    }
    for k in 0..=NZ {
        for j in 0..=NY {
            s.push_str(&format!("SPC1,1,123,{}\n", gid(0, j, k)));
        }
    }
    s.push_str("ENDDATA\n");
    s
}

fn solve(rotated_cd: bool) -> Vec<SubcaseResult> {
    let deck = nastran_bdf::parse_bdf_str(&block_deck(rotated_cd), None).expect("parse");
    run_sol103_deck(&deck, &SolveConfig::default(), &CancellationToken::new()).expect("solve")
}

#[test]
fn progress_events_cover_every_dmap_step_and_are_monotone() {
    let deck = nastran_bdf::parse_bdf_str(&block_deck(false), None).unwrap();
    let events: Mutex<Vec<ProgressEvent>> = Mutex::new(Vec::new());
    let sink = |e: ProgressEvent| events.lock().unwrap().push(e);
    let out = run_sol103_deck_with_progress(&deck, &SolveConfig::default(), &CancellationToken::new(), &sink)
        .unwrap();
    assert_eq!(out.len(), 2);
    let ev = events.into_inner().unwrap();
    for step in 1..=12u8 {
        assert!(ev.iter().any(|e| e.step == step), "no event for step {step}");
    }
    assert_eq!(ev.iter().filter(|e| e.phase == "SUBCASE").count(), 2);
    for w in ev.windows(2) {
        assert!(w[1].fraction + 1e-12 >= w[0].fraction, "fraction went backwards: {:?} -> {:?}", w[0], w[1]);
    }
    let last = ev.last().unwrap();
    assert_eq!((last.phase, last.fraction), ("DONE", 1.0));
}

#[test]
fn sparse_step_8_reports_modes_found_and_does_not_change_the_results() {
    let mut deck = nastran_bdf::parse_bdf_str(&block_deck(false), None).unwrap();
    let config = SolveConfig { dense_threshold: 0, ..SolveConfig::default() };
    // ND, and V2 alone, where the number of modes is only known after a Sturm count.
    for (nd, v2) in [(Some(6), None), (None, Some(2000.0))] {
        for sc in &mut deck.subcases {
            (sc.eigrl.nd, sc.eigrl.v1, sc.eigrl.v2) = (nd, None, v2);
        }
        let silent = run_sol103_deck(&deck, &config, &CancellationToken::new()).unwrap();
        let events: Mutex<Vec<ProgressEvent>> = Mutex::new(Vec::new());
        let sink = |e: ProgressEvent| events.lock().unwrap().push(e);
        let out = run_sol103_deck_with_progress(&deck, &config, &CancellationToken::new(), &sink).unwrap();
        for (a, b) in silent.iter().zip(&out) {
            assert!(a.result.n_modes > 0);
            assert_eq!(a.result.eigenvalues, b.result.eigenvalues);
        }
        let ev = events.into_inner().unwrap();
        assert!(ev.windows(2).all(|w| w[1].fraction >= w[0].fraction), "{ev:?}");
        let details: Vec<&str> = ev.iter().filter(|e| e.step == 8).map(|e| e.detail.as_str()).collect();
        for part in ["factorization 1", "shift 1, iteration 0", "checking that none is missing"] {
            assert!(details.iter().any(|d| d.contains(part)), "no {part:?} in {details:?}");
        }
        // The last report has all modes.
        let n = out[0].result.n_modes;
        assert!(details.last().unwrap().starts_with(&format!("{n} of {n} modes found, ")), "{details:?}");
    }
}

#[test]
fn cancellation_requested_mid_run_stops_at_next_phase_boundary() {
    let deck = nastran_bdf::parse_bdf_str(&block_deck(false), None).unwrap();
    let token = CancellationToken::new();
    let seen: Mutex<Vec<u8>> = Mutex::new(Vec::new());
    let sink = |e: ProgressEvent| {
        seen.lock().unwrap().push(e.step);
        if e.step == 6 {
            token.cancel();
        }
    };
    let err = run_sol103_deck_with_progress(&deck, &SolveConfig::default(), &token, &sink).unwrap_err();
    assert!(matches!(err, NastranError::Cancelled), "{err}");
    let seen = seen.into_inner().unwrap();
    // Step 6 runs to completion (atomic), Step 7's boundary sees the token and stops.
    assert_eq!(*seen.last().unwrap(), 6, "{seen:?}");
    assert!(!seen.contains(&8));
}

#[test]
fn display_topology_is_the_exterior_skin_and_packs_without_copies() {
    let res = &solve(false)[0].result;
    let geo = &res.geometry;
    assert_eq!(geo.grid_ids.len(), (NX + 1) * (NY + 1) * (NZ + 1));
    // Exterior quads of a NX x NY x NZ block, 2 triangles each; no interior faces.
    let n_quads = 2 * (NX * NY + NX * NZ + NY * NZ);
    assert_eq!(geo.tris.len(), 3 * 2 * n_quads);
    assert!(geo.lines.is_empty());
    assert!(geo.tris.iter().all(|&i| (i as usize) < geo.grid_ids.len()));

    let mesh = pack_mesh(geo);
    let w = |k: usize| u32::from_le_bytes(mesh[4 * k..4 * k + 4].try_into().unwrap());
    assert_eq!(w(0), MESH_MAGIC);
    assert_eq!(w(2) as usize, geo.grid_ids.len());
    assert_eq!(mesh.len(), 20 + 12 * geo.grid_ids.len() + 4 * (geo.lines.len() + geo.tris.len()));

    let m0 = pack_mode_f32(res, 0).unwrap();
    assert_eq!(m0.len(), 12 * geo.grid_ids.len());
    assert!(pack_mode_f32(res, res.n_modes).is_err());
}

#[test]
fn basic_frame_translations_are_invariant_to_output_cd_frames() {
    let plain = solve(false);
    let rotated = solve(true);
    for sc in 0..2 {
        let (a, b) = (&plain[sc].result, &rotated[sc].result);
        assert_eq!(a.n_modes, b.n_modes);
        for m in 0..a.n_modes {
            if a.is_rigid_body[m] {
                continue; // RB subspace basis is not unique
            }
            if m + 1 < a.n_modes && (a.eigenvalues[m + 1] - a.eigenvalues[m]).abs() < 1e-6 * a.eigenvalues[m].abs() {
                continue;
            }
            if m > 0 && (a.eigenvalues[m] - a.eigenvalues[m - 1]).abs() < 1e-6 * a.eigenvalues[m].abs() {
                continue;
            }
            let ta = mode_translations_basic(a, m).unwrap();
            let tb = mode_translations_basic(b, m).unwrap();
            let dot: f64 = ta.iter().zip(&tb).map(|(x, y)| x[0] * y[0] + x[1] * y[1] + x[2] * y[2]).sum();
            let sign = dot.signum();
            let scale = ta.iter().flatten().fold(0.0f64, |acc, v| acc.max(v.abs()));
            for (x, y) in ta.iter().zip(&tb) {
                for c in 0..3 {
                    assert!((x[c] - sign * y[c]).abs() <= 1e-6 * scale, "sc {sc} mode {m}: {x:?} vs {y:?}");
                }
            }
        }
        // ...while the raw CD-frame phi_g of a rotated grid does differ.
        assert!(a.phi_g_col_major.iter().zip(&b.phi_g_col_major).any(|(x, y)| (x.abs() - y.abs()).abs() > 1e-3));
    }
}

#[test]
fn writers_emit_well_formed_f06_npy_flat_binary_and_op2() {
    let subcases = solve(false);
    let res = &subcases[0].result;
    let dir = std::env::temp_dir().join(format!("nastran_phase4_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // .f06: summary + every grid of every mode.
    let mut f06 = Vec::new();
    write_f06(res, &mut f06).unwrap();
    let f06 = String::from_utf8(f06).unwrap();
    assert!(f06.contains("R E A L   E I G E N V A L U E S"));
    let n_vec_rows = f06
        .lines()
        .filter(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            t.len() == 8 && t[1] == "G" && t[2..].iter().all(|v| v.parse::<f64>().is_ok())
        })
        .count();
    assert_eq!(n_vec_rows, res.n_modes * res.geometry.grid_ids.len());

    // NPY: one file per array, 64-byte aligned v1.0 headers, Fortran-order phi_g.
    let paths = npy::write_npy_dir(res, &dir.join("npy")).unwrap();
    assert_eq!(paths.len(), result_arrays(res).len());
    let phi = std::fs::read(dir.join("npy/phi_g.npy")).unwrap();
    let hlen = u16::from_le_bytes([phi[8], phi[9]]) as usize;
    assert_eq!(&phi[..6], b"\x93NUMPY");
    assert!(std::str::from_utf8(&phi[10..10 + hlen]).unwrap().contains("'fortran_order': True"));
    assert_eq!(phi.len() - 10 - hlen, 8 * res.n_g_dofs * res.n_modes);

    // Flat binary: magic, directory, payloads at the advertised offsets.
    let mut fb = Vec::new();
    flatbin::write_flat_binary(res, &mut fb).unwrap();
    assert_eq!(&fb[..8], flatbin::MAGIC);
    let n_arr = u32::from_le_bytes(fb[12..16].try_into().unwrap()) as usize;
    assert_eq!(n_arr, result_arrays(res).len());
    let entry = |k: usize| &fb[16 + 64 * k..16 + 64 * (k + 1)];
    let e0 = entry(0);
    assert_eq!(&e0[..11], b"eigenvalues");
    let off = u64::from_le_bytes(e0[56..64].try_into().unwrap()) as usize;
    assert_eq!(off % 8, 0);
    let lam0 = f64::from_le_bytes(fb[off..off + 8].try_into().unwrap());
    assert_eq!(lam0, res.eigenvalues[0]);

    // .op2: every record Fortran-framed, LAMA per subcase + OUGV1 + OQG1 present.
    let pairs: Vec<_> = subcases.iter().map(|s| (s.subcase_id, &s.result)).collect();
    let mut buf = Vec::new();
    op2::write_op2(&pairs, (12, 21, 2026), &mut buf).unwrap();
    let mut i = 0usize;
    let mut names = Vec::new();
    while i < buf.len() {
        let n = i32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
        let m = i32::from_le_bytes(buf[i + 4 + n..i + 8 + n].try_into().unwrap()) as usize;
        assert_eq!(n, m, "record at {i}");
        if n == 8 {
            names.push(String::from_utf8_lossy(&buf[i + 4..i + 12]).trim().to_string());
        }
        i += 8 + n;
    }
    assert_eq!(i, buf.len());
    assert_eq!(names.iter().filter(|n| *n == "LAMA").count(), 2); // one LAMA table per subcase
    assert!(names.iter().any(|n| n == "OUGV1"));
    assert!(names.iter().any(|n| n == "OQG1"));
    let _ = std::fs::remove_dir_all(&dir);
}
