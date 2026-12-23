//! Regression tests for the bugs confirmed in the second audit,
//! `reviews/RUST_SOL103_AUDIT_ROUND2.md` (review of commit `b461b85`, 2026-12-22), as
//! classified in `reviews/RUST_SOL103_AUDIT_ROUND2_CLASSIFICATION.md`.
//!
//! Every test was written before its fix and failed on the unfixed code. Each doc comment
//! records the finding: severity, location (at commit `b461b85`), defect, consequence, and
//! where the expected value comes from. Expected values never come from this solver, except
//! for C-4, where the dense path plus the Sturm count is the reference.
//!
//! C-7b, C-14a and C-17a were classified as needing no fix. C-14a has a warning check here.

use std::f64::consts::{PI, TAU};
use std::process::Command;

use nastran_core::{CancellationToken, NastranError, SolveConfig, SturmStatus};
use nastran_sol103::{Sol103Result, SubcaseResult, run_sol103_deck};

/// Forces the sparse multi-shift Lanczos path.
const SPARSE: usize = 0;
/// Forces the dense path.
const DENSE: usize = 100_000;
/// The CLI default.
const DEFAULT: usize = 500;

fn deck(case: &str, bulk: &str) -> String {
    format!("SOL 103\nCEND\n{case}BEGIN BULK\n{bulk}ENDDATA\n")
}

fn try_solve(deck: &str, dense_threshold: usize) -> Result<Vec<SubcaseResult>, NastranError> {
    let cfg = SolveConfig { dense_threshold, ..SolveConfig::default() };
    let d = nastran_bdf::parse_bdf_str(deck, None)?;
    run_sol103_deck(&d, &cfg, &CancellationToken::new())
}

#[track_caller]
fn solve(deck: &str, dense_threshold: usize) -> Sol103Result {
    try_solve(deck, dense_threshold).unwrap_or_else(|e| panic!("solve failed: {e}")).remove(0).result
}

/// Error text of a deck that must be refused.
#[track_caller]
fn refusal(deck: &str, what: &str) -> String {
    match try_solve(deck, DEFAULT) {
        Err(e) => e.to_string(),
        Ok(r) => panic!("{what}: accepted, frequencies {:?}, warnings {:?}", r[0].result.frequencies_hz, r[0].result.warnings),
    }
}

/// Run the CLI; returns success, stderr and the f06 text.
fn cli(name: &str, deck: &str) -> (bool, String, String) {
    let dir = std::env::temp_dir().join(format!("nastran_audit2_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (bdf, f06) = (dir.join("a.bdf"), dir.join("a.f06"));
    std::fs::write(&bdf, deck).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nastran-cli")).arg(&bdf).arg("--f06").arg(&f06).output().unwrap();
    let text = std::fs::read_to_string(&f06).unwrap_or_default();
    std::fs::remove_dir_all(&dir).unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned(), text)
}

#[track_caller]
fn assert_close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs(), "{what}: got {got}, expected {want} (tolerance {rel:e})");
}

/// Mode shape component `comp` (1 to 6) of grid `gid` in mode `mode`.
fn phi(r: &Sol103Result, mode: usize, gid: u32, comp: u8) -> f64 {
    let row = r.g_dof_map.iter().position(|&(id, c, _)| id == gid && c == comp).unwrap();
    r.phi_g_col_major[mode * r.n_g_dofs + row]
}

/// `nx x ny` shell mesh of `lx x ly` in the XY plane, PID 1, grids numbered along X first.
/// `ps` gives the permanent constraints of grid `(i, j)`; `tail` is appended to each element.
fn shell_mesh(card: &str, nx: usize, ny: usize, lx: f64, ly: f64, tail: &str, ps: impl Fn(usize, usize) -> &'static str) -> String {
    let id = |i: usize, j: usize| j * (nx + 1) + i + 1;
    let mut s = String::new();
    for j in 0..=ny {
        for i in 0..=nx {
            s += &format!("GRID,{},,{:?},{:?},0.,,{}\n", id(i, j), lx * i as f64 / nx as f64, ly * j as f64 / ny as f64, ps(i, j));
        }
    }
    let mut eid = 0;
    for j in 0..ny {
        for i in 0..nx {
            let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let faces: &[&[usize]] = if card == "CQUAD4" { &[&[0, 1, 2, 3]] } else { &[&[0, 1, 2], &[0, 2, 3]] };
            for f in faces {
                eid += 1;
                let g: Vec<String> = f.iter().map(|&k| q[k].to_string()).collect();
                s += &format!("{card},{eid},1,{}{tail}\n", g.join(","));
            }
        }
    }
    s
}

/// Straight CBAR line along X with `n` equal elements and grids `1..=n+1`.
fn bar_line(n: usize, len: f64) -> String {
    let mut s: String = (0..=n).map(|i| format!("GRID,{},,{:?},0.,0.\n", i + 1, len * i as f64 / n as f64)).collect();
    s.extend((1..=n).map(|i| format!("CBAR,{i},1,{i},{},0.,1.,0.\n", i + 1)));
    s
}

/// Three independent spring-mass systems: 0.5033, 5.0329 and 15.0988 Hz.
const SPRINGS: &str = "GRID,1,,0.,0.,0.,,23456\nGRID,2,,1.,0.,0.,,23456\nGRID,3,,2.,0.,0.,,23456\n\
CELAS2,1,10.,1,1\nCELAS2,2,1000.,2,1\nCELAS2,3,9000.,3,1\nCONM2,11,1,,1.\nCONM2,12,2,,1.\nCONM2,13,3,,1.\n";

fn spring_hz(k: f64) -> f64 {
    k.sqrt() / TAU
}

/// AUDIT 2 FINDING C-3 (Critical): Case Control commands were dropped without a message.
///
/// - Location: `nastran-bdf/src/case_control.rs:210` (`_ => {}`); lines without `=` were
///   dropped even earlier.
/// - Defect: any command the parser did not know was ignored, including those that add
///   stiffness or mass (`STATSUB`, `K2GG`, `M2GG`) or start a new solution (`SUBCOM`), and
///   abbreviations such as `METH`.
/// - Consequence: a prestressed beam was solved unstressed (23.45 Hz instead of 61.11 Hz),
///   and `METH=2` solved with a different eigenvalue request, both reported VERIFIED.
/// - Expected: unsupported commands that change the answer stop the run, other unknown ones
///   warn, output requests stay quiet. Commands may be shortened to four unique letters
///   (Autodesk Nastran Reference, section 3, Case Control). Frequencies are sqrt(k/m)/2pi.
#[test]
fn audit2_c03_case_control_commands_are_not_dropped() {
    let bulk = format!("EIGRL,1,,,1\nEIGRL,2,1.,,2\n{SPRINGS}");
    for (line, name) in [
        ("STATSUB = 1", "STATSUB"),
        ("STATSUB(PRELOAD) = 1", "STATSUB"),
        ("STAT = 1", "STATSUB"),
        ("K2GG = KX", "K2GG"),
        ("M2GG = MX", "M2GG"),
        ("B2GG = BX", "B2GG"),
        ("NSM = 5", "NSM"),
        ("SUBCOM 5", "SUBCOM"),
        ("METHOD 2", "METHOD"),
    ] {
        let e = refusal(&deck(&format!("METHOD = 1\n{line}\n"), &bulk), line);
        assert!(e.contains(name), "{line}: the message does not name the command: {e}");
    }
    let r = solve(&deck("METH = 2\n", &bulk), DEFAULT);
    assert_eq!(r.n_modes, 2, "METH=2 was not read as METHOD=2: {:?}", r.frequencies_hz);
    assert_close(r.frequencies_hz[0], spring_hz(1000.0), 1e-6, "METH=2, mode 1");
    assert_close(r.frequencies_hz[1], spring_hz(9000.0), 1e-6, "METH=2, mode 2");

    let r = solve(&deck("METHOD = 1\nBOGUS = 3\n", &bulk), DEFAULT);
    assert!(r.warnings.iter().any(|w| w.contains("BOGUS")), "no warning for BOGUS: {:?}", r.warnings);

    // Output control is recognised and must neither stop the run nor add noise.
    let quiet = "ECHO = NONE\nSET 1 = 1, 2,\n 3 THRU 9\nDISPLACEMENT(PLOT,PRINT) = ALL\nVECTOR = 1\nSPCFORCE(PLOT) = ALL\n\
                 STRAIN(FIBER) = ALL\nESE = ALL\nEKE(PLOT) = ALL\nGPFORCE = ALL\nOLOAD = ALL\nMPCFORCES = ALL\nMETHOD = 1\n";
    let r = solve(&deck(quiet, &bulk), DEFAULT);
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
}

/// AUDIT 2 FINDING C-14b (Low): with several EIGRL cards and no METHOD, all were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:348-359`.
/// - Defect: a built-in "all modes" request replaced the cards without a message.
/// - Consequence: neither the range nor the number of modes was the one in the deck.
/// - Expected: the run stops and names METHOD, because EIGRL sets "must be selected with the
///   Case Control command METHOD" (Autodesk Nastran Reference, EIGRL, remark 1). With one
///   card there is only one candidate, so it is used, with a warning (C-14a).
#[test]
fn audit2_c14_missing_method_is_reported() {
    let e = refusal(&deck("TITLE = X\n", &format!("EIGRL,1,,,1\nEIGRL,2,1.,,2\n{SPRINGS}")), "two EIGRL, no METHOD");
    assert!(e.contains("METHOD"), "{e}");
    let r = solve(&deck("TITLE = X\n", &format!("EIGRL,2,1.,,2\n{SPRINGS}")), DEFAULT);
    assert_eq!(r.n_modes, 2);
    assert_close(r.frequencies_hz[0], spring_hz(1000.0), 1e-6, "mode 1");
    assert!(r.warnings.iter().any(|w| w.contains("METHOD")), "no warning: {:?}", r.warnings);
}

/// AUDIT 2 FINDING C-13 (Medium): a blank EIGRL gave a mode count that depended on model size.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:976-986`; the dense path has no cap.
/// - Defect: with V1, V2 and ND blank, the dense path returned every mode, the sparse path at
///   most 100, and the sparse path stopped with a fatal error for coupled mass.
/// - Consequence: a deck changed behavior on crossing 500 DOF, and a valid card was refused.
/// - Expected: the lowest root only (Autodesk Nastran Reference, EIGRL, remark 6 table), on
///   both paths and for both mass types. First mode of the springs: sqrt(10)/2pi.
#[test]
fn audit2_c13_blank_eigrl_returns_the_lowest_mode() {
    for path in [DENSE, SPARSE] {
        let r = solve(&deck("METHOD = 1\n", &format!("EIGRL,1\n{SPRINGS}")), path);
        assert_eq!(r.n_modes, 1, "springs: {:?}", r.frequencies_hz);
        assert_close(r.frequencies_hz[0], spring_hz(10.0), 1e-6, "springs");
        for coupmass in [-1, 1] {
            let mesh = shell_mesh("CQUAD4", 6, 6, 1.0, 1.0, "", |i, _| if i == 0 { "123456" } else { "" });
            let bulk = format!("EIGRL,1\nPARAM,COUPMASS,{coupmass}\nMAT1,1,2.+11,,.3,7800.\nPSHELL,1,1,.01,1,,1\n{mesh}");
            assert_eq!(solve(&deck("METHOD = 1\n", &bulk), path).n_modes, 1, "plate, COUPMASS {coupmass}");
        }
    }
}

/// AUDIT 2 FINDING C-1 (Critical): CTRIA3 without a transverse shear material locked.
///
/// - Location: `nastran-elements/src/shell.rs:518-523` (`shear_matrix`, `None` branch).
/// - Defect: the penalty `1e3 * 12 D / area` skipped the Lyly-Stenberg stabilization that the
///   branch with a shear material applies. A three-node triangle cannot bend without
///   parasitic shear, so the penalty stiffened bending.
/// - Consequence: 79.97 Hz instead of 49.17 Hz on this mesh, VERIFIED, for a blank MID3 and
///   for PCOMP plies without G1Z/G2Z.
/// - Expected: rigid shear is the Kirchhoff limit, so the simply supported plate gives
///   `pi sqrt(D / rho t)` = 49.17 Hz (Leissa). The 2 % tolerance is discretization error.
#[test]
fn audit2_c01_ctria3_without_shear_material_does_not_lock() {
    let n = 16;
    let (e, nu, rho, t) = (2.1e11f64, 0.3f64, 7850.0, 0.01f64);
    let exact = PI * (e * t.powi(3) / 12.0 / (1.0 - nu * nu) / (rho * t)).sqrt();
    let edge = |i: usize, j: usize| if i == 0 || i == n || j == 0 || j == n { "1236" } else { "126" };
    let pshell = "MAT1,1,2.1+11,,.3,7850.\nPSHELL,1,1,.01,1\n";
    let pcomp = "MAT8,1,2.1+11,2.1+11,.3,8.076923+10,,,7850.\nPCOMP,1\n,1,.01,0.\n";
    for (what, prop) in [("PSHELL, blank MID3", pshell), ("PCOMP, no G1Z/G2Z", pcomp)] {
        for card in ["CTRIA3", "CQUAD4"] {
            let mesh = shell_mesh(card, n, n, 1.0, 1.0, "", edge);
            let r = solve(&deck("METHOD = 1\n", &format!("EIGRL,1,,,1\n{prop}{mesh}")), DEFAULT);
            assert_close(r.frequencies_hz[0], exact, 0.02, &format!("{card}, {what}"));
        }
    }
}

/// AUDIT 2 FINDING C-18 (Medium): the same penalty amplified round-off on fine meshes.
///
/// - Location: `nastran-elements/src/shell.rs:520`.
/// - Defect: the penalty is about 1000 times larger than needed. Its rounding error acts like
///   springs to ground, so refining a thin strip made its first mode worse.
/// - Consequence: this 1 m x 4 mm x 1 mm strip with 1 mm elements was up to 24 % low, VERIFIED.
/// - Expected: Euler-Bernoulli cantilever, `1.8751^2 / 2 pi sqrt(E t^2 / 12 rho L^4)`, with
///   nu = 0 so that beam and plate theory agree.
#[test]
fn audit2_c18_rigid_shear_does_not_amplify_round_off() {
    let exact = 1.875_104_07f64.powi(2) / TAU * (2.1e11f64 * 1e-6 / 12.0 / 7850.0).sqrt();
    for nx in [1000, 1003] {
        let mesh = shell_mesh("CQUAD4", nx, 4, 1.0, 0.004, "", |i, _| if i == 0 { "123456" } else { "126" });
        let bulk = format!("EIGRL,1,,,1\nMAT1,1,2.1+11,,0.,7850.\nPSHELL,1,1,.001,1\n{mesh}");
        let r = solve(&deck("METHOD = 1\n", &bulk), DEFAULT);
        assert_close(r.frequencies_hz[0], exact, 0.005, &format!("{nx} elements"));
    }
}

/// AUDIT 2 FINDING C-18, guard on the fix: curing the round-off must not soften ordinary plates.
///
/// - Location: `nastran-elements/src/shell.rs`, `q4_shear_stiffness`.
/// - Background: a first version of the fix used a penalty 10 times smaller, also in twist. It
///   cured the round-off, but moved a supported 16x16 plate from 0.2 % to 1.3 % below theory.
///   The residual bending flexibility now used, as in MSC, puts it 0.6 to 0.8 % below theory with
///   lumped mass, and 0 to 0.8 % above with consistent mass (0.3 to 1.4 % above before).
/// - Expected: thin simply supported plate, `f = pi / 2 (m^2 + n^2) sqrt(D / rho t)`.
#[test]
fn audit2_c18_rigid_shear_keeps_plate_accuracy() {
    let n = 16;
    let f1 = PI * (2.1e11f64 * 0.01f64.powi(3) / 12.0 / 0.91 / 78.5).sqrt();
    let edge = |i: usize, j: usize| if i == 0 || i == n || j == 0 || j == n { "1236" } else { "126" };
    let mesh = shell_mesh("CQUAD4", n, n, 1.0, 1.0, "", edge);
    for coupmass in [-1, 1] {
        let bulk = format!("PARAM,COUPMASS,{coupmass}\nEIGRL,1,,,3\nMAT1,1,2.1+11,,.3,7850.\nPSHELL,1,1,.01,1\n{mesh}");
        let r = solve(&deck("METHOD = 1\n", &bulk), DEFAULT);
        for (m, ratio) in [(0, 1.0), (1, 2.5), (2, 2.5)] {
            assert_close(r.frequencies_hz[m], ratio * f1, 0.01, &format!("COUPMASS {coupmass}, mode {}", m + 1));
        }
    }
}

/// Coarse cantilever plate against MSC/NASTRAN: 5 x 2 x 0.1 in, 10 x 4 `CQUAD4`, consistent mass.
///
/// - Source: MSC/NASTRAN 102 Exercise Workbook, Workshop 1. The frequencies are those it prints.
/// - Guards the residual bending flexibility of `CQUAD4`; without it, mode 4 is 2 % high.
#[test]
fn msc_workbook_cantilever_plate() {
    let mesh = shell_mesh("CQUAD4", 10, 4, 5.0, 2.0, "", |i, _| if i == 0 { "12345" } else { "" });
    let bulk = format!(
        "PARAM,COUPMASS,1\nPARAM,WTMASS,.00259\nEIGRL,1,,,5\nMAT1,1,3.+7,,.3,.282\nPSHELL,1,1,.1,1,,1\n{mesh}"
    );
    let r = solve(&deck("METHOD = 1\n", &bulk), DEFAULT);
    for (m, msc) in [133.6996, 689.7916, 843.8915, 2212.030, 2379.052].into_iter().enumerate() {
        assert_close(r.frequencies_hz[m], msc, 0.004, &format!("mode {}", m + 1));
    }
}

/// AUDIT 2 FINDING C-8 (High): CQUAD4 was far too stiff in in-plane bending.
///
/// - Location: `nastran-elements/src/shell.rs:629` onward (`quad_local`, membrane part).
/// - Defect: a plain bilinear membrane, whose parasitic shear multiplies the bending stiffness
///   of a slender element by `(1 + a^2 (1 - nu) / 2) / (1 - nu^2)`, `a` = aspect ratio.
/// - Consequence: a web or flange one element deep reached 0.093 of the correct displacement,
///   i.e. 3.3 times the frequency, although the plan asks for elements free of locking.
/// - Expected: Timoshenko tip displacement `L^3 / 3EI + L / kGA` under a 1 kg tip mass
///   (MacNeal-Harder beam, 6 x 0.2 x 0.1, E = 1e7), giving 0.4843 Hz. Altair publishes 0.992
///   of theory for its QUAD4 on this beam, so 5 % is a loose tolerance.
#[test]
fn audit2_c08_cquad4_in_plane_bending_one_element_deep() {
    let (e, l, h, t) = (1.0e7f64, 6.0f64, 0.2f64, 0.1f64);
    let flex = l.powi(3) / (3.0 * e * t * h.powi(3) / 12.0) + l / (5.0 / 6.0 * e / 2.6 * t * h);
    let exact = (1.0 / flex).sqrt() / TAU;
    for (nx, tol) in [(6usize, 0.05), (30, 0.02)] {
        let mesh = shell_mesh("CQUAD4", nx, 1, l, h, "", |i, _| if i == 0 { "123456" } else { "345" });
        let tip = format!("CONM2,901,{},,.5\nCONM2,902,{},,.5\n", nx + 1, 2 * (nx + 1));
        let bulk = format!("EIGRL,1,,,1\nMAT1,1,1.+7,,.3,0.\nPSHELL,1,1,.1,1,,1\n{mesh}{tip}");
        assert_close(solve(&deck("METHOD = 1\n", &bulk), DENSE).frequencies_hz[0], exact, tol, &format!("{nx} x 1 mesh"));
    }
}

/// AUDIT 2 FINDING C-11 (Medium): PSHELL bending stress used MID1 instead of MID2.
///
/// - Location: `nastran-elements/src/shell.rs:216-219`.
/// - Defect: both recovery points used the MID1 matrix, and none were made if MID1 was blank.
/// - Consequence: stress wrong by E1/E2, or missing, with frequencies unaffected.
/// - Expected: MID2 alone carries the moment, so with MID2 fixed the outer-fiber stress
///   `6 M / t^2` cannot depend on MID1. A plate bent in its free first mode gives the moment
///   from the curvature: `sigma_x = E2 / (1 - nu^2) (kx + nu ky) t / 2`, here computed from the
///   grid rotations. ZOFFS moves the grid plane but not the physical stress.
#[test]
fn audit2_c11_bending_stress_uses_mid2() {
    let (e2, nu, t) = (4.0e11, 0.3, 0.01);
    let run = |mid1: &str, zoffs: &str| {
        let bulk = format!(
            "MAT1,1,2.+11,,.3,7800.\nMAT1,2,4.+11,,.3,7800.\nMAT1,3,1.+11,,.3,0.\nEIGRL,1,,,1\nPARAM,COUPMASS,1\n\
             PSHELL,1,{mid1},.01,2,,1\nGRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.,,6\nGRID,3,,1.,1.,0.,,6\n\
             GRID,4,,0.,1.,0.,,123456\nCQUAD4,1,1,1,2,3,4,,{zoffs}\nCONM2,9,2,,50.\nCONM2,10,3,,50.\n"
        );
        solve(&deck("METHOD = 1\nSTRESS = ALL\n", &bulk), DENSE)
    };
    for mid1 in ["2", "1", ""] {
        let r = run(mid1, "");
        let s = r.element_stresses.get(&1).cloned().unwrap_or_default();
        assert_eq!(s.len(), 6, "MID1 = '{mid1}': no stress returned");
        // beta_x = theta_y, beta_y = -theta_x; bilinear at the centroid of the unit square.
        let ry = |g| phi(&r, 0, g, 5);
        let rx = |g| phi(&r, 0, g, 4);
        let kx = 0.5 * (ry(2) + ry(3) - ry(1) - ry(4));
        let ky = -0.5 * (rx(3) + rx(4) - rx(1) - rx(2));
        let sx = e2 / (1.0 - nu * nu) * (kx + nu * ky) * t / 2.0;
        assert_close(s[3], sx, 1e-6, &format!("MID1 = '{mid1}', sigma_x at Z2"));
        assert_close(s[0], -sx, 1e-6, &format!("MID1 = '{mid1}', sigma_x at Z1"));
    }
    // With an offset, membrane strain at mid-surface is u_ref + z0 kappa; MID1 = 1, MID2 = 2.
    let r = run("1", ".02");
    let (u, ry, rx, v) = (|g| phi(&r, 0, g, 1), |g| phi(&r, 0, g, 5), |g| phi(&r, 0, g, 4), |g| phi(&r, 0, g, 2));
    let kx = 0.5 * (ry(2) + ry(3) - ry(1) - ry(4));
    let ky = -0.5 * (rx(3) + rx(4) - rx(1) - rx(2));
    let ex = 0.5 * (u(2) + u(3) - u(1) - u(4)) + 0.02 * kx;
    let ey = 0.5 * (v(3) + v(4) - v(1) - v(2)) + 0.02 * ky;
    let sx = (2.0e11 * (ex + nu * ey) + e2 * (kx + nu * ky) * t / 2.0) / (1.0 - nu * nu);
    assert_close(r.element_stresses[&1][3], sx, 1e-6, "offset plate, sigma_x at Z2");
}

/// AUDIT 2 FINDING C-10 (Medium): shell offsets were ignored in the default lumped mass.
///
/// - Location: `nastran-elements/src/shell.rs:425-438` (`shell_transform_lumped`).
/// - Defect: ZOFFS and PCOMP Z0 moved the stiffness off the grid plane but left the mass on it.
/// - Consequence: CG wrong by the full offset; frequencies up to 28 % low at large offsets.
/// - Expected: offsetting every element of a free plate by the same amount only renames the
///   reference plane, so elastic frequencies stay the same and the CG moves by the offset.
///   The tolerance covers the small drilling penalty, which is evaluated on the grid plane.
#[test]
fn audit2_c10_lumped_shell_mass_includes_the_offset() {
    let run = |prop: &str, zoffs: &str, path: usize| {
        let mesh = shell_mesh("CQUAD4", 6, 6, 1.0, 1.0, zoffs, |_, _| "");
        let r = solve(&deck("METHOD = 1\n", &format!("EIGRL,1,,,12\nMAT1,1,2.+11,,.3,7800.\n{prop}{mesh}")), path);
        assert_eq!(r.is_rigid_body.iter().filter(|&&b| b).count(), 6, "{:?}", r.frequencies_hz);
        r
    };
    let pshell = "PSHELL,1,1,.05,1,,1\n";
    for path in [DENSE, SPARSE] {
        let base = run(pshell, "", path);
        // (property, element tail, mid-surface position)
        for (prop, tail, z) in [(pshell, ",,.05", 0.05), (pshell, ",,-.025", -0.025), ("PCOMP,1,0.\n,1,.05,0.\n", "", 0.025)] {
            let r = run(prop, tail, path);
            assert!((r.gpwg_cg[2] - z).abs() < 1e-9, "CG z = {}, expected {z}", r.gpwg_cg[2]);
            let tol = if prop == pshell { 1e-4 } else { 0.02 }; // PCOMP has no shear flexibility
            for m in 6..12 {
                assert_close(r.frequencies_hz[m], base.frequencies_hz[m], tol, &format!("offset {z}, mode {}", m + 1));
            }
        }
    }
}

/// Companion to C-10: the offset mass must not put round-off in rotations that have no
/// physical inertia. The largest `K_ii / M_ii` sets the starting shift, so a mass of 1e-30
/// ruins the search. The plate is tilted, where direction cosines carry round-off, and
/// PCOMP has a blank Z0, where the ply sum leaves an offset near 1e-19.
#[test]
fn audit2_c10_offset_mass_leaves_no_round_off() {
    use nastran_core::{CQuad4, Mat1, Model, PComp, PShell, Ply, ShellOrient, build_geometry_and_uset};
    for deg in [0.0f64, 30.0, 90.0, 180.0, 37.3] {
        let (s, c) = deg.to_radians().sin_cos();
        let mut m = Model::default();
        for (i, p) in [[0.0, 0.0], [0.1, 0.0], [0.11, 0.09], [-0.01, 0.1]].iter().enumerate() {
            m.grids.push(i as u32 + 1, [p[0], p[1] * c, p[1] * s], 0, 0, &[]);
        }
        m.materials.insert(1, Mat1 { mid: 1, e: 7.0e10, nu: 0.3, rho: 2700.0, ..Default::default() });
        m.pshells.insert(1, PShell::isotropic(1, 1, 0.001));
        let plies = (0..7).map(|k| Ply { mid: 1, t: 1.1e-4, theta_deg: 13.0 * k as f64 }).collect();
        m.pcomps.insert(2, PComp { pid: 2, z0: None, nsm: 0.0, plies });
        let (geom, uset) = build_geometry_and_uset(&m, false).unwrap();
        for (pid, zoffs) in [(1u32, 0.0), (1, 0.0005), (2, 0.0), (2, 0.0005)] {
            let q = CQuad4 { eid: 1, pid, g: [1, 2, 3, 4], orient: ShellOrient::Theta(0.0), zoffs, ..Default::default() };
            let mass = nastran_elements::shell::cquad4_matrices(&q, &m, &geom, &uset).unwrap().m.unwrap();
            let trans = mass.at(0, 0);
            for i in (0..24).filter(|i| i % 6 >= 3) {
                let d = mass.at(i, i);
                let floor = 1e-12 * trans * 0.0005 * 0.0005;
                assert!(d == 0.0 || d > floor, "{deg} deg, PID {pid}, ZOFFS {zoffs}: M[{i},{i}] = {d:e} is round-off");
                assert!(zoffs != 0.0 || d == 0.0, "{deg} deg, PID {pid}: M[{i},{i}] = {d:e} without an offset");
            }
        }
    }
}

/// Free beam held by a SUPORT card; steel in the given units.
fn suport_beam(n: usize, len: f64, props: &str, extra: &str) -> String {
    deck("METHOD = 1\n", &format!("EIGRL,1,,,8\nPARAM,COUPMASS,1\n{props}{}{extra}", bar_line(n, len)))
}

const BEAM_M: &str = "MAT1,1,2.+11,,.3,7800.\nPBAR,1,1,1.-3,1.-7,2.-7,1.-7\n";
const BEAM_MM: &str = "MAT1,1,210000.,,.3,7.85-9\nPBAR,1,1,200.,6666.6667,1666.6667,8333.3333\n";

/// AUDIT 2 FINDING C-5 (High): SUPORT stopped the run on valid models with fine meshes.
///
/// - Location: `nastran-sol103/src/rbmg.rs:248, 279` (dense: 209).
/// - Defect: K_ll was called singular at a reciprocal condition number of 1e-11. For a beam
///   that number falls as n^-4, so it measured mesh density, not support.
/// - Consequence: 400 elements gave a fatal error blaming a correct SUPORT card.
/// - Expected: one fully supported grid restrains a connected free body, so the run passes
///   and returns the free-free beam modes `4.7300^2 / 2 pi sqrt(EI / rho A L^4)`. A SUPORT that
///   leaves rigid-body motions free must still stop.
#[test]
fn audit2_c05_suport_accepts_fine_meshes_and_still_finds_singular_ones() {
    let hz = |i: f64| 4.730_040_74f64.powi(2) / TAU * (2.0e11 * i / (7800.0 * 1e-3 * 1e4)).sqrt();
    for n in [400, 1000] {
        let r = solve(&suport_beam(n, 10.0, BEAM_M, "SUPORT,1,123456\n"), DEFAULT);
        assert!(r.rbmg.passed, "{n} elements: {}", r.rbmg.status_msg);
        if n == 400 {
            assert_close(r.frequencies_hz[6], hz(1.0e-7), 1e-4, "mode 7");
            assert_close(r.frequencies_hz[7], hz(2.0e-7), 1e-4, "mode 8");
        }
    }
    for (n, len, props) in [(20, 10.0, BEAM_M), (83, 10.0, BEAM_M), (400, 10.0, BEAM_M), (1000, 10.0, BEAM_M), (300, 1000.0, BEAM_MM)] {
        for comps in ["123", "12345", "23456", "12356"] {
            for path in [DEFAULT, SPARSE] {
                match try_solve(&suport_beam(n, len, props, &format!("SUPORT,1,{comps}\n")), path) {
                    Err(e) => assert!(e.to_string().contains("K_ll is singular"), "{n} elements, SUPORT {comps}: {e}"),
                    Ok(_) => panic!("{n} elements: SUPORT {comps} leaves a free motion but was accepted"),
                }
            }
        }
    }
}

/// AUDIT 2 FINDING C-6 (High): the SUPORT check reported FAIL for a valid free beam.
///
/// - Location: `nastran-sol103/src/rbmg.rs:329-337`.
/// - Defect: `max |X| / max K_rr` was compared with a fixed 1e-10. It mixes forces and
///   moments, so in mm the round-off in the moments is multiplied by the lever arm squared.
/// - Consequence: a correct model was called "over-constrained or grounded" from 100 elements
///   in mm, while the same beam in metres passed.
/// - Expected: PASS, because an unsupported beam has six stress-free motions, whatever the
///   units. A spring to ground of 1e-3 N/mm is real and must still FAIL.
#[test]
fn audit2_c06_suport_check_does_not_mistake_round_off_for_grounding() {
    let si = "MAT1,1,2.1+11,,.3,7850.\nPBAR,1,1,2.-4,6.6666667-9,1.6666667-9,8.3333333-9\n";
    for n in [40, 100, 300, 600] {
        for (len, props) in [(1000.0, BEAM_MM), (1.0, si)] {
            let r = solve(&suport_beam(n, len, props, "SUPORT,1,123456\n"), DEFAULT);
            assert!(r.rbmg.passed, "{n} elements, length {len}: {}", r.rbmg.status_msg);
        }
    }
    for n in [20, 100, 300] {
        let r = solve(&suport_beam(n, 1000.0, BEAM_MM, "SUPORT,1,123456\nCELAS2,9999,1.-3,15,2\n"), DEFAULT);
        assert!(!r.rbmg.passed, "{n} elements: grounded beam reported as {}", r.rbmg.status_msg);
    }
}

/// AUDIT 2 FINDING C-4 (High): the sparse eigensolver returned lists with modes missing.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:976, 1250, 1569-1745`.
/// - Defect: the search around each shift used a small space and stopped when it stalled. The
///   repair step used even smaller searches and gave up after 8 restarts.
/// - Consequence: V2 = 5000 Hz returned 118 of 188 modes, with the first gap at mode 24.
///   ND = 100 and 120 filled the gaps with higher modes, so the count looked right. The
///   earlier fix for audit 1 finding 11 was incomplete for the same reason.
/// - Expected: the dense path on the same matrices, whose count agrees with the independent
///   Sturm count, and a VERIFIED status.
#[test]
fn audit2_c04_sparse_solver_returns_every_mode() {
    let props = "MAT1,1,2.1+11,,.3,7850.\nPSHELL,1,1,.01,1,,1\n";
    let free = shell_mesh("CQUAD4", 20, 20, 1.0, 1.0, "", |_, _| "126");
    let clamped = shell_mesh("CQUAD4", 12, 12, 1.0, 1.0, "", |_, j| if j == 0 { "123456" } else { "" });
    let mixed = shell_mesh("CQUAD4", 12, 12, 1.0, 1.0, "", |i, _| match i { 0 => "123456", 12 => "3", _ => "" });
    for (what, eigrl, mesh) in [
        ("free plate, V2 = 5000", "EIGRL,1,,5000.\n", &free),
        ("free plate, ND = 100", "EIGRL,1,,,100\n", &free),
        ("clamped plate, ND = 120", "EIGRL,1,,,120\n", &clamped),
        ("clamped plate, ND = 150", "EIGRL,1,,,150\n", &clamped),
        ("mixed supports, ND = 120", "EIGRL,1,,,120\n", &mixed),
    ] {
        let d = deck("METHOD = 1\n", &format!("{eigrl}{props}{mesh}"));
        let (sparse, dense) = (solve(&d, DEFAULT), solve(&d, DENSE));
        let (a, b) = (&sparse.frequencies_hz, &dense.frequencies_hz);
        let gap = a.iter().zip(b).position(|(x, y)| (x - y).abs() > 1e-5 * y.abs() + 1e-2);
        assert!(gap.is_none(), "{what}: mode {} is {}, expected {}", gap.unwrap() + 1, a[gap.unwrap()], b[gap.unwrap()]);
        assert_eq!(a.len(), b.len(), "{what}: mode count");
        assert_eq!(sparse.sturm_status, SturmStatus::Verified, "{what}: {}", sparse.sturm_detail);
    }
}

/// AUDIT 2 FINDING C-17b (Medium): modes destroyed by round-off looked fully checked.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:480-487`; `nastran-sol103/src/ofp.rs:47`.
/// - Defect: the f06 printed only a residual relative to the norm of K, near 1e-18, while a
///   floor and a waiver hid the mode-relative residual.
/// - Consequence: a clamped beam with one 0.01 mm bar, 1000 times stiffer, reported a wrong
///   first mode as VERIFIED (0.000 Hz in the audit, 36.16 Hz with this mesh). The exact finite element value is 12.63 Hz, from a
///   50-digit solution made for the audit. Double precision cannot represent this model
///   (C-17a), so the fix is to say so.
/// - Expected: a warning in the result and the f06, and none for a uniform 1000-element beam,
///   whose modes match theory to 1e-5.
#[test]
fn audit2_c17_round_off_loss_is_reported() {
    let line = |xs: &[f64], stiff: usize| {
        let mut s = String::from(
            "MAT1,1,2.+11,,.3,7850.\nPBAR,1,1,1.-4,1.-8,2.-9,1.-9\nPBAR,2,1,1.-4,1.-5,2.-6,1.-6\nEIGRL,1,,,2\n",
        );
        for (i, x) in xs.iter().enumerate() {
            s += &format!("GRID,{},,{x:?},0.,0.,,{}\n", i + 1, if i == 0 { "123456" } else { "" });
        }
        for i in 1..xs.len() {
            s += &format!("CBAR,{i},{},{i},{},0.,1.,0.\n", if i == stiff { 2 } else { 1 }, i + 1);
        }
        deck("METHOD = 1\n", &s)
    };
    let mut xs: Vec<f64> = (0..=40).map(|i| i as f64 / 40.0).collect();
    xs.insert(21, xs[20] + 1e-5);
    let has = |s: &str| s.to_lowercase().contains("round-off");
    for path in [DEFAULT, SPARSE] {
        let r = solve(&line(&xs, 21), path);
        assert!(r.warnings.iter().any(|w| has(w)), "modes {:?}, residuals {:?}, no round-off warning: {:?}", r.frequencies_hz, r.residuals, r.warnings);
    }
    let (_, err, f06) = cli("c17", &line(&xs, 21));
    assert!(has(&err) && has(&f06), "stderr: {err}");

    let fine: Vec<f64> = (0..=1000).map(|i| i as f64 / 1000.0).collect();
    let r = solve(&line(&fine, 0), DEFAULT);
    assert_close(r.frequencies_hz[0], 1.875_104_07f64.powi(2) / TAU * (2.0e11f64 * 2e-9 / 7850.0 / 1e-4).sqrt(), 1e-4, "uniform beam");
    assert!(!r.warnings.iter().any(|w| has(w)), "{:?}", r.warnings);
}

/// AUDIT 2 FINDING C-7a (High): SPC1 with THRU stopped if the range had gaps.
///
/// - Location: `nastran-core/src/uset.rs:61-75, 269`; expansion in `nastran-bdf/src/lib.rs`.
/// - Defect: every ID in the range had to exist.
/// - Consequence: valid decks from preprocessors that write THRU ranges did not run.
/// - Expected: missing points inside the range are skipped (Autodesk Nastran Reference, SPC1,
///   remark 3; Altair requires only the two ends to exist), so the result equals the explicit
///   list of existing grids. A grid that is named individually must exist.
#[test]
fn audit2_c07_spc1_thru_skips_missing_grids() {
    let bulk = |spc: &str| {
        deck(
            "METHOD = 1\nSPC = 1\n",
            &format!(
                "EIGRL,1,,,2\nMAT1,1,2.+11,,.3,7800.\nPBAR,1,1,1.-3,1.-7,2.-7,1.-7\nGRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.\n\
                 GRID,5,,2.,0.,0.\nCBAR,1,1,1,2,0.,1.,0.\nCBAR,2,1,2,5,0.,1.,0.\n{spc}"
            ),
        )
    };
    let list = solve(&bulk("SPC1,1,3,2,5\n"), DEFAULT);
    let thru = solve(&bulk("SPC1,1,3,2,THRU,5\n"), DEFAULT);
    assert_eq!(thru.n_s_dofs, list.n_s_dofs);
    for (a, b) in thru.frequencies_hz.iter().zip(&list.frequencies_hz) {
        assert_close(*a, *b, 1e-12, "THRU against list");
    }
    for spc in ["SPC1,1,3,2,7\n", "SPC1,1,3,2,THRU,7\n", "SPC1,1,3,2,THRU,5,9\n"] {
        let e = refusal(&bulk(spc), spc);
        assert!(e.contains('7') || e.contains('9'), "{spc}: {e}");
    }
}

/// AUDIT 2 FINDING C-9 (High): duplicate property, material and EIGRL IDs were accepted.
///
/// - Location: `nastran-bdf/src/lib.rs:477, 491, 715, 728, 744, 787, 834, 890, 940, 990`.
/// - Defect: plain map inserts, so the last card won.
/// - Consequence: an ID clash in a merged deck changed 19.74 Hz to 59.22 Hz without a message,
///   although duplicate grids and elements were already fatal.
/// - Expected: a fatal error that names the ID, as Autodesk Nastran (errors T2204 to T2207 and
///   T2214) and Altair document. Property IDs are unique across all property cards, and
///   material IDs across all material cards.
#[test]
fn audit2_c09_duplicate_ids_are_fatal() {
    let base = "EIGRL,77,,,1\nMAT1,77,2.+11,,.3,7800.\nMAT8,78,1.+11,1.+10,.3,5.+9\nPBAR,77,77,1.-3,1.-7,2.-7,1.-7\n\
                PELAS,81,1.\nPROD,82,77,1.-3\nPSHELL,83,77,.01\nPSOLID,84,77\nPCOMP,85\n,77,.01,0.\nPBUSH,86,K,1.\n\
                PBEAM,87,77,1.-3,1.-7,2.-7,,1.-7\nGRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.\nCBAR,1,77,1,2,0.,1.,0.\n";
    solve(&deck("METHOD = 77\n", base), DEFAULT);
    for (card, id) in [
        ("PBAR,77,77,1.-3,9.-7,9.-7,1.-7", "77"),
        ("MAT1,77,7.+10,,.3,2700.", "77"),
        ("EIGRL,77,,,2", "77"),
        ("MAT8,78,1.+11,1.+10,.3,5.+9", "78"),
        ("MAT8,77,1.+11,1.+10,.3,5.+9", "77"),
        ("MAT1,78,7.+10,,.3,2700.", "78"),
        ("PELAS,81,2.", "81"),
        ("PELAS,90,2.,,,90,3.", "90"),
        ("PROD,82,77,2.-3", "82"),
        ("PSHELL,83,77,.02", "83"),
        ("PSOLID,84,77", "84"),
        ("PCOMP,85\n,77,.02,0.", "85"),
        ("PBUSH,86,K,2.", "86"),
        ("PBEAM,87,77,1.-3,1.-7,2.-7,,1.-7", "87"),
        ("PROD,77,77,1.-3", "77"),
        ("PCOMP,83\n,77,.02,0.", "83"),
        ("PBEAM,82,77,1.-3,1.-7,2.-7,,1.-7", "82"),
    ] {
        let e = refusal(&deck("METHOD = 77\n", &format!("{base}{card}\n")), card);
        assert!(e.contains(id) && e.to_lowercase().contains("duplicate"), "{card}: {e}");
    }
}

/// AUDIT 2 FINDING C-12 (Low): MAT1 with only E was given NU = 0.3 silently.
///
/// - Location: `nastran-bdf/src/lib.rs:469`.
/// - Defect: a value was invented for a required constant.
/// - Consequence: torsion and plate results depended on a number that is not in the deck.
/// - Expected: Autodesk and Altair set both G and NU to 0.0, which leaves no shear or torsional
///   stiffness. The owner chose to stop with a clear message instead of either value.
#[test]
fn audit2_c12_mat1_without_g_and_nu_is_refused() {
    let bulk = |mat: &str| {
        deck(
            "METHOD = 1\n",
            &format!("EIGRL,1,,,1\n{mat}\nPBAR,1,1,1.-3,1.-7,2.-7,1.-7\nGRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.\nCBAR,1,1,1,2,0.,1.,0.\n"),
        )
    };
    let e = refusal(&bulk("MAT1,1,2.+11,,,7800."), "MAT1 with only E");
    assert!(e.contains("MAT1 1") && e.contains("NU") && e.contains('G'), "{e}");
    for ok in ["MAT1,1,2.+11,,0.,7800.", "MAT1,1,2.+11,1.+11,,7800.", "MAT1,1,,1.+11,0.,7800."] {
        solve(&bulk(ok), DEFAULT);
    }
}

/// AUDIT 2 FINDING C-15 (Medium): a bare `+` attached a continuation to the wrong card.
///
/// - Location: `nastran-bdf/src/lexer.rs:319-372` (`pending_tags`).
/// - Defect: a `+` in field 10 of a card without a continuation stayed open and captured the
///   next `+` line in the deck, however far away.
/// - Consequence: here the CONM2 lost its inertia, and with it the 2.25 Hz rotation mode.
/// - Expected: a continuation belongs to the card directly above it (Altair, Guidelines for
///   Bulk Data Entries), giving sqrt(1000/5)/2pi and sqrt(1000/1)/2pi. Named tags still match
///   by name, also when the lines are apart.
#[test]
fn audit2_c15_bare_plus_continues_the_card_above() {
    let run = |stray: &str, conm2: &str| {
        solve(
            &deck(
                "METHOD = 1\n",
                &format!(
                    "EIGRL,1,,,5\nGRID,1,,0.,0.,0.,,2356\nGRID,2,,9.,0.,0.,,123456,,{stray}\n\
                     CELAS2,1,1000.,1,4\nCELAS2,3,1000.,1,1\n{conm2}"
                ),
            ),
            DEFAULT,
        )
        .frequencies_hz
    };
    let data = "5.,0.,5.,0.,0.,5.";
    let bare = format!("CONM2,2,1,,1.,0.,0.,0.\n+,{data}\n");
    let tagged = format!("CONM2,2,1,,1.,0.,0.,0.,,+C1\nGRID,3,,1.,0.,0.,,123456\n+C1,{data}\n");
    let star = format!("CONM2,2,1,,1.,0.,0.,0.,,+\n+,{data}\n");
    for (what, stray, conm2) in [
        ("no stray tag", "", &bare),
        ("stray +", "+", &bare),
        ("stray *", "*", &bare),
        ("stray + and a used +", "+", &star),
        ("named tag, apart", "+", &tagged),
    ] {
        let f = run(stray, conm2);
        assert_eq!(f.len(), 2, "{what}: {f:?}");
        assert_close(f[0], (1000.0f64 / 5.0).sqrt() / TAU, 1e-6, what);
        assert_close(f[1], spring_hz(1000.0), 1e-6, what);
    }
}

/// AUDIT 2 FINDING C-20 (Low): an MPC component of `23` was read as `2`.
///
/// - Location: `nastran-bdf/src/lib.rs:619`.
/// - Defect: only the first digit was kept.
/// - Consequence: a constraint the user believed to be active was missing, silently.
/// - Expected: a fatal error. The field takes one digit, 0 to 6 (Autodesk and Altair, MPC).
#[test]
fn audit2_c20_mpc_component_with_several_digits_is_fatal() {
    let bulk = |c1: &str, c2: &str| {
        deck("METHOD = 1\nMPC = 1\n", &format!("EIGRL,1,,,1\n{}MPC,1,1,{c1},1.,2,{c2},-1.\n", SPRINGS.replace("23456", "3456").replace("CONM2,13", "CELAS2,21,1.,1,2\nCELAS2,22,1.,2,2\nCELAS2,23,1.,3,2\nCONM2,13")))
    };
    solve(&bulk("2", "2"), DEFAULT);
    for (c1, c2) in [("12", "1"), ("2", "12"), ("21", "2")] {
        let e = refusal(&bulk(c1, c2), &format!("MPC components {c1} and {c2}"));
        assert!(e.contains("MPC") && e.contains("component"), "{e}");
    }
}

/// AUDIT 2 FINDING C-2 (Critical): a CBEAM neutral-axis offset added false twist.
///
/// - Location: `nastran-elements/src/line.rs:363-364`.
/// - Defect: the rigid link to the neutral axis (N1/N2) was applied to transverse shear as
///   well as to the axial force. Shear acts through the shear center, so a load there must not
///   twist the beam. Only `u_na = u + N2 theta_y - N1 theta_z` belongs in the stiffness.
/// - Consequence: 19.21 Hz instead of 38.98 Hz here, with zero recovered torque.
/// - Expected: `sqrt(3 E I / m L^3) / 2 pi` for a massless cantilever with a tip mass at the
///   shear center, and no twist. With the mass at the centroid of a free-to-twist beam, bending
///   and torsion must couple, so the lowest mode lies below the uncoupled one.
#[test]
fn audit2_c02_neutral_axis_offset_does_not_twist_the_beam() {
    let bulk = |n: usize, n1: &str, n2: &str, rho: &str, ps: &str, tail: String| {
        let mut s = format!(
            "MAT1,1,2.+11,,.3,{rho}\nPBEAM,1,1,1.-3,1.-6,2.-6,0.,1.-9,0.\n,0.,0.,0.,0.,0.,0.,0.,0.\n,0.,0.,0.,0.,0.,0.,0.,0.\n\
             ,0.,0.,0.,0.,{n1},{n2},{n1},{n2}\nGRID,1,,0.,0.,0.,,123456\n"
        );
        for i in 1..=n {
            s += &format!("GRID,{},,{:?},0.,0.,,{ps}\nCBEAM,{i},1,{i},{},0.,1.,0.\n", i + 1, i as f64 / n as f64, i + 1);
        }
        deck("METHOD = 1\n", &(s + &tail))
    };
    let hz = |i: f64| (3.0 * 2.0e11 * i / 10.0).sqrt() / TAU;
    for n in [1, 4] {
        let tip = format!("EIGRL,1,,,1\nCONM2,900,{},,10.\n", n + 1);
        // Plane 1 (Y) with N2, then plane 2 (Z) with N1.
        for (n1, n2, ps, want, t, tw) in [("0.", ".02", "135", hz(1e-6), 2u8, 4u8), (".02", "0.", "126", hz(2e-6), 3, 4)] {
            let r = solve(&bulk(n, n1, n2, "0.", ps, tip.clone()), DENSE);
            assert_close(r.frequencies_hz[0], want, 1e-6, &format!("{n} elements, N1 = {n1}, N2 = {n2}"));
            let ratio = phi(&r, 0, n as u32 + 1, tw) / phi(&r, 0, n as u32 + 1, t);
            assert!(ratio.abs() < 1e-8, "tip twist per unit deflection is {ratio}");
        }
    }
    let own = |n2: &str| solve(&bulk(10, "0.", n2, "7800.", "", "EIGRL,1,,,1\n".into()), DENSE).frequencies_hz[0];
    assert!(own(".05") < 0.999 * own("0."), "centroid mass does not couple bending and twist: {} and {}", own(".05"), own("0."));
}

/// The MacNeal-Harder solid patch: a unit cube of seven distorted hexahedra (MacNeal and
/// Harder, "A proposed standard set of problems to test finite element accuracy", 1985).
const PATCH_GRIDS: [(u32, [f64; 3]); 16] = [
    (1, [0.249, 0.342, 0.192]), (2, [0.826, 0.288, 0.288]), (3, [0.850, 0.649, 0.263]), (4, [0.273, 0.750, 0.230]),
    (5, [0.320, 0.186, 0.643]), (6, [0.677, 0.305, 0.683]), (7, [0.788, 0.693, 0.644]), (8, [0.165, 0.745, 0.702]),
    (11, [0.0, 0.0, 0.0]), (12, [1.0, 0.0, 0.0]), (13, [1.0, 1.0, 0.0]), (14, [0.0, 1.0, 0.0]),
    (15, [0.0, 0.0, 1.0]), (16, [1.0, 0.0, 1.0]), (17, [1.0, 1.0, 1.0]), (18, [0.0, 1.0, 1.0]),
];
const PATCH_HEXAS: [[u32; 8]; 7] = [
    [1, 2, 3, 4, 5, 6, 7, 8], [5, 6, 7, 8, 15, 16, 17, 18], [11, 12, 2, 1, 15, 16, 6, 5], [12, 13, 3, 2, 16, 17, 7, 6],
    [13, 14, 4, 3, 17, 18, 8, 7], [14, 11, 1, 4, 18, 15, 5, 8], [11, 12, 13, 14, 1, 2, 3, 4],
];

/// AUDIT 2 FINDING C-16 (Medium): a published benchmark mesh was refused.
///
/// - Location: `nastran-elements/src/solid.rs:313-326` (`check_jacobians`).
/// - Defect: the Jacobian had to be positive at the corners as well as at the integration
///   points. Element 3 of this mesh has -1.58e-3 at a corner but at least +6.34e-3 at every
///   integration point, which is all the stiffness uses.
/// - Consequence: distorted but computable meshes did not run.
/// - Expected: the mesh is accepted with a warning and passes the patch test: a linear
///   displacement field leaves no force on the interior grids. An element that is inside out
///   stays fatal.
#[test]
fn audit2_c16_negative_corner_jacobian_is_a_warning() {
    use nastran_core::{CSolid, Mat1, Model, SolidKind, build_geometry_and_uset};
    let mut m = Model::default();
    for (id, x) in PATCH_GRIDS {
        m.grids.push(id, x, 0, 0, &[]);
    }
    let mat = Mat1 { mid: 1, e: 1.0e6, nu: 0.25, rho: 1.0, ..Default::default() };
    let (geom, uset) = build_geometry_and_uset(&m, false).unwrap();
    let u = |g: usize| {
        let (id, c, _) = uset.index_dof[g];
        let x = PATCH_GRIDS.iter().find(|p| p.0 == id).unwrap().1;
        1e-3 * match c {
            1 => 2.0 * x[0] + x[1] + x[2],
            2 => x[0] + 2.0 * x[1] + x[2],
            3 => x[0] + x[1] + 2.0 * x[2],
            _ => 0.0,
        }
    };
    let mut force = vec![0.0f64; uset.ng];
    for (i, h) in PATCH_HEXAS.iter().enumerate() {
        let el = CSolid { eid: i as u32 + 1, pid: 1, kind: SolidKind::Hexa8, nodes: h.to_vec() };
        let em = nastran_elements::solid::csolid_matrices(&el, &mat, &geom, &uset, -1).unwrap_or_else(|e| panic!("{e}"));
        let ue: Vec<f64> = em.dofs.iter().map(|d| u(d.as_usize())).collect();
        for (d, f) in em.dofs.iter().zip(em.k.unwrap().matvec(&ue)) {
            force[d.as_usize()] += f;
        }
    }
    let scale = force.iter().fold(0.0f64, |a, f| a.max(f.abs()));
    for (g, f) in force.iter().enumerate() {
        let (id, c, _) = uset.index_dof[g];
        assert!(id > 8 || f.abs() < 1e-10 * scale, "interior grid {id}, component {c}: residual force {f:e} of {scale:e}");
    }

    let hexa = |i: usize, h: &[u32; 8]| format!("CHEXA,{},1,{},{},{},{},{},{},+\n+,{},{}\n", i + 1, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    let mut bulk = String::from("EIGRL,1,,,1\nMAT1,1,1.+6,,.25,1.\nPSOLID,1,1\nSPC1,1,123,11,THRU,14\n");
    bulk.extend(PATCH_GRIDS.iter().map(|(id, x)| format!("GRID,{id},,{:?},{:?},{:?}\n", x[0], x[1], x[2])));
    let good: String = PATCH_HEXAS.iter().enumerate().map(|(i, h)| hexa(i, h)).collect();
    let r = solve(&deck("METHOD = 1\nSPC = 1\n", &format!("{bulk}{good}")), DEFAULT);
    assert!(r.warnings.iter().any(|w| w.contains("CHEXA 3") && w.contains("Jacobian")), "{:?}", r.warnings);
    let mut flipped = PATCH_HEXAS;
    flipped[0] = [5, 6, 7, 8, 1, 2, 3, 4];
    let bad: String = flipped.iter().enumerate().map(|(i, h)| hexa(i, h)).collect();
    assert!(refusal(&deck("METHOD = 1\nSPC = 1\n", &format!("{bulk}{bad}")), "inverted element").contains("Jacobian"));
}

/// AUDIT 2 FINDING C-19 (Low): the f06 left out requested results and mass digits.
///
/// - Location: `nastran-sol103/src/ofp.rs:87-97, 142`; `nastran-sol103/src/output/mod.rs:209-212`.
/// - Defect: (a) SPCFORCES, ELFORCE, STRESS and MEFFMASS requests gave no table and no notice;
///   (b) the eigenvector table of small models skipped scalar points; (c) mass, CG and inertia
///   had six fixed decimals.
/// - Consequence: missing results looked like an unsupported request or a zero, and a mass of
///   4.565e-5 t printed as 0.000046. The npy files hold no total mass.
/// - Expected: (a) a notice naming each table; (b) the static shape of the spring chain, 0.75
///   and 0.5 of the grid motion; (c) at least four correct digits of 4.56e-5 + 6.37 x 7.85e-9.
#[test]
fn audit2_c19_f06_reports_missing_tables_spoints_and_small_masses() {
    let chain = "GRID,1,,0.,0.,0.,,23456\nSPOINT,10,11\nCELAS2,1,1000.,1,1,10\nCELAS2,2,1000.,10,,11\nCELAS2,3,500.,11\n\
                 CONM2,4,1,,1.\nEIGRL,1,,,1\n";
    let case = "METHOD = 1\nDISP = ALL\nSPCFORCES = ALL\nELFORCE = ALL\nSTRESS = ALL\nMEFFMASS = ALL\nESE = ALL\n";
    let (ok, err, f06) = cli("c19a", &deck(case, chain));
    assert!(ok, "{err}");
    let rows: Vec<(u32, f64)> = f06
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            (w.len() > 2 && w[1] == "S").then(|| (w[0].parse().unwrap(), w[2].parse().unwrap()))
        })
        .collect();
    let ids: Vec<u32> = rows.iter().map(|r| r.0).collect();
    assert_eq!(ids, [10, 11], "scalar points in the f06");
    assert_close(rows[0].1.abs(), 0.75, 1e-5, "SPOINT 10");
    assert_close(rows[1].1.abs(), 0.5, 1e-5, "SPOINT 11");
    for table in ["SPCFORCES", "ELFORCE", "STRESS", "MEFFMASS", "ESE"] {
        assert!(f06.lines().any(|l| l.contains("NOTICE") && l.contains(table)), "no notice for {table}");
    }
    let (_, _, plain) = cli("c19b", &deck("METHOD = 1\nDISP = ALL\n", chain));
    assert!(!plain.contains("NOTICE"), "notice without a request");

    let small = "MAT1,1,2.1+5,,.3,7.85-9\nPBAR,1,1,6.37,1.,1.,1.\nEIGRL,1,,,1\nGRID,1,,0.,0.,0.,,123456\nGRID,2,,1.,0.,0.\n\
                 CBAR,1,1,1,2,0.,1.,0.\nCONM2,2,2,,4.56-5\n,4.-6,,4.-6,,,4.-6\n";
    let (_, _, f06) = cli("c19c", &deck("METHOD = 1\n", small));
    let line = f06.lines().find(|l| l.contains("Total Weight/Mass")).unwrap();
    let mass: f64 = line.split("Mass:").nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
    assert_close(mass, 4.56e-5 + 6.37 * 7.85e-9, 1e-5, "printed mass");
    let line = f06.lines().find(|l| l.contains("Principal Inertias")).unwrap();
    assert!(!line.contains("0.000004"), "inertia printed with one digit: {line}");
}

/// MSC COMPARISON FINDING 1 (Critical): a mass left over from rounding stopped valid models.
///
/// - Source: `docs/msc_sol103_comparison.md`, finding 1 (two MSC rod decks). Not an audit finding.
/// - Location: starting shift in `nastran-linalg/src/{multi_shift,lanczos,dense_solvers}.rs`;
///   clean-up order in `dense_generalized_eigh_shift_invert`.
/// - Defect: (a) the shift had a floor of 1e-15 times the largest `K_ii / M_ii`, so a rotational
///   mass of 1e-27 put it 1e14 below the spectrum; (b) the dense solver orthogonalized the modes
///   in an order that could start with the meaningless mode of that mass.
/// - Consequence: (a) "No eigenvalues found" on large models; (b) wrong frequencies marked
///   `VERIFIED` on small ones, for example 12.4 Hz instead of 8.6 Hz.
/// - Expected: the frequencies of the same plate without the extra mass, which is far too small
///   to matter, in both solvers. The first one also agrees with cantilever plate theory,
///   `f = 3.47 / (2 pi a^2) sqrt(D / rho t)` (Leissa, nu = 0.3), within the mesh error.
#[test]
fn msc_c1_rounding_level_mass_does_not_hide_the_modes() {
    let n = 8;
    let plate = |clamped: bool, inertia: &str| {
        let ps = move |i: usize, _: usize| if clamped && i == 0 { "123456" } else { "" };
        let mesh = shell_mesh("CQUAD4", n, n, 1.0, 1.0, "", ps);
        let extra = if inertia.is_empty() {
            String::new()
        } else {
            format!("CONM2,9001,{},,0.\n,{inertia},,{inertia},,,{inertia}\n", (n / 2) * (n + 1) + n / 2 + 1)
        };
        deck("METHOD = 1\n", &format!("EIGRL,1,,,9\nMAT1,1,2.1+11,,.3,7850.\nPSHELL,1,1,.01,1,,1\n{mesh}{extra}"))
    };
    let theory = 3.47 / (2.0 * PI) * (2.1e11f64 * 0.01f64.powi(3) / 12.0 / 0.91 / 78.5).sqrt();
    for solver in [SPARSE, DENSE] {
        for clamped in [true, false] {
            let want = solve(&plate(clamped, ""), solver).frequencies_hz;
            if clamped {
                assert_close(want[0], theory, 0.02, "plate without the mass");
            }
            for inertia in ["1.-20", "1.64-27", "1.-32"] {
                let what = format!("threshold {solver}, clamped {clamped}, inertia {inertia}");
                let got = match try_solve(&plate(clamped, inertia), solver) {
                    Ok(r) => r[0].result.frequencies_hz.clone(),
                    Err(e) => panic!("{what}: {e}"),
                };
                assert_eq!(got.len(), 9, "{what}");
                for (m, (g, w)) in got.iter().zip(&want).enumerate() {
                    // Rigid-body modes are zero within round-off.
                    assert!((g - w).abs() < 1e-6 * w + 1e-2 * f64::from(u8::from(!clamped && m < 6)), "{what}, mode {}: {g}, expected {w}", m + 1);
                }
            }
        }
    }
}
