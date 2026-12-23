//! Regression tests for the bugs confirmed in `RUST_SOL103_ADVERSARIAL_REVIEW.md`
//! (review of commit `2e8793e`, 2026-12-22).
//!
//! Every bug test here was written before its fix and failed on the unfixed code (the one
//! companion check that already passed says so in its comment). Each doc
//! comment records the audit finding: severity, location, defect, consequence, evidence
//! and what the test expects. Line numbers refer to commit `2e8793e`.
//!
//! Finding 20 (incomplete indefinite factor) is tested in
//! `crates/nastran-linalg/tests/audit_regressions.rs` because a deck cannot reach it.
//! Finding 9 concerned an optional component that has since been removed.
//!
//! Findings 16, 17 and 21 to 24 were triaged as valid but minor and have no test here.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::process::Command;

use nastran_core::{CancellationToken, NastranError, SolveConfig, SturmStatus};
use nastran_sol103::{Sol103Result, SubcaseResult, run_sol103_deck};

// ---------------------------------------------------------------------------
// Deck helpers
// ---------------------------------------------------------------------------

const MAT: &str = "MAT1,1,2.+11,,.3,7850.\n";
const PBAR: &str = "PBAR,1,1,1.-4,1.-8,2.-9,1.-9\n";
const CLAMP: &str = "SPC1,1,123456,1\n";
/// Forces the sparse multi-shift Lanczos path.
const SPARSE: usize = 0;
/// Forces the dense path.
const DENSE: usize = 100_000;

fn deck(case: &str, bulk: &str) -> String {
    format!("SOL 103\nCEND\n{case}BEGIN BULK\n{bulk}ENDDATA\n")
}

fn try_solve_with(deck: &str, dense_threshold: usize) -> Result<Vec<SubcaseResult>, NastranError> {
    let cfg = SolveConfig { dense_threshold, ..SolveConfig::default() };
    let d = nastran_bdf::parse_bdf_str(deck, None)?;
    run_sol103_deck(&d, &cfg, &CancellationToken::new())
}

fn solve_with(deck: &str, dense_threshold: usize) -> Sol103Result {
    try_solve_with(deck, dense_threshold).expect("solve").remove(0).result
}

fn solve(deck: &str) -> Sol103Result {
    solve_with(deck, 500)
}

/// 1 m beam along X with `n` equal elements and grids `1..=n+1`, orientation Y.
/// `tail` appends raw fields to selected elements; the first tail field is `OFFT`.
fn beam_mesh(card: &str, n: usize, v: [f64; 3], tail: &BTreeMap<usize, &str>) -> String {
    let mut s = String::new();
    for i in 0..=n {
        s += &format!("GRID,{},,{:?},0.,0.\n", i + 1, i as f64 / n as f64);
    }
    for i in 1..=n {
        let t = tail.get(&i).copied().unwrap_or("");
        s += &format!("{card},{i},1,{i},{},{:?},{:?},{:?}{t}\n", i + 1, v[0], v[1], v[2]);
    }
    s
}

const Y: [f64; 3] = [0.0, 1.0, 0.0];

/// The review's baseline: a 10-element cantilever solved for 8 modes.
fn cantilever(card: &str, prop: &str, tail: &BTreeMap<usize, &str>, extra: &str) -> String {
    let mesh = beam_mesh(card, 10, Y, tail);
    deck("SPC = 1\nMETHOD = 1\n", &format!("EIGRL,1,,,8\n{mesh}{MAT}{prop}{CLAMP}{extra}"))
}

fn cbar(extra: &str) -> String {
    cantilever("CBAR", PBAR, &BTreeMap::new(), extra)
}

/// `nx x ny` CQUAD4 plate in the XY plane; `clamped` lists the rows clamped at X = 0.
fn plate(nx: usize, ny: usize, lx: f64, ly: f64, t: f64, tail: &str, clamped: std::ops::Range<usize>) -> String {
    let id = |i: usize, j: usize| j * (nx + 1) + i + 1;
    let mut s = String::from(MAT);
    s += &format!("PSHELL,1,1,{t:?},1,,1\n");
    for j in 0..=ny {
        for i in 0..=nx {
            s += &format!("GRID,{},,{:?},{:?},0.\n", id(i, j), i as f64 * lx / nx as f64, j as f64 * ly / ny as f64);
        }
    }
    let mut eid = 0;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            s += &format!(
                "CQUAD4,{eid},1,{},{},{},{}{tail}\n",
                id(i, j),
                id(i + 1, j),
                id(i + 1, j + 1),
                id(i, j + 1)
            );
        }
    }
    for j in clamped {
        s += &format!("SPC1,1,123456,{}\n", id(0, j));
    }
    s
}

#[track_caller]
fn assert_same(a: &[f64], b: &[f64], rel: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: mode counts differ\n  {a:?}\n  {b:?}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let tol = rel * y.abs().max(1e-2);
        assert!((x - y).abs() <= tol, "{what}: mode {} is {x}, expected {y}\n  {a:?}\n  {b:?}", i + 1);
    }
}

fn differs(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-3 * y.abs())
}

// ---------------------------------------------------------------------------
// Critical
// ---------------------------------------------------------------------------

/// AUDIT FINDING 1 (Critical): VERIFIED mode lists could have modes missing.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:923`; only truncation at line 1720.
/// - Defect: with ND and V2 blank, about 100 modes are certified, but every other
///   converged mode above the certified shift was returned as well.
/// - Consequence: the extra modes can have gaps, yet the list was labelled VERIFIED.
/// - Evidence: this deck (12 x 12 plate, 984 a-set DOFs) returned 106 modes and skipped
///   2088.14 Hz. The review describes the whole edge as clamped, but its 984 DOFs and its
///   certified shift of 1.650e8 match five clamped grids, as used here.
/// - Expected: the returned count equals an independent Sturm count just above the last
///   returned frequency.
#[test]
fn audit_01_verified_list_has_no_missing_modes() {
    let p = plate(12, 12, 1.3, 1.0, 0.01, "", 0..5);
    let case = "SPC = 1\nMETHOD = 1\n";
    // A blank EIGRL card now asks for one mode (audit 2, C-13), so the open-ended request that
    // this finding is about is made through the API.
    let mut d = nastran_bdf::parse_bdf_str(&deck(case, &format!("EIGRL,1\n{p}")), None).unwrap();
    d.subcases[0].eigrl.nd = None;
    let r = run_sol103_deck(&d, &SolveConfig::default(), &CancellationToken::new()).unwrap().remove(0).result;
    assert!(r.n_modes > 90, "{} modes", r.n_modes);
    assert_eq!(r.sturm_status, SturmStatus::Verified, "{}", r.sturm_detail);
    let last = *r.frequencies_hz.last().unwrap();
    let band = solve(&deck(case, &format!("EIGRL,1,,{:?}\n{p}", last * (1.0 + 1e-6))));
    assert_eq!(band.sturm_status, SturmStatus::Verified, "{}", band.sturm_detail);
    let exact = band.sturm_high_count.unwrap() - band.sturm_low_count;
    assert_eq!(r.n_modes, exact, "returned {} modes up to {last} Hz, but {exact} exist", r.n_modes);
}

/// Consistent mass for the CBAR/CBEAM comparisons: with lumped mass a CBEAM has torsional
/// inertia and a CBAR has none, so their mode lists differ for a legitimate reason.
const COUPMASS: &str = "PARAM,COUPMASS,1\n";

/// PBEAM equal to [`PBAR`], rigid in shear like a CBAR with blank K1/K2.
const PBEAM_EB: &str = "PBEAM,1,1,1.-4,1.-8,2.-9,,1.-9\n,,,,,,,,\n,0.,0.\n";

/// AUDIT FINDING 2 (Critical): CBAR pin flags were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:437`; `CBar` had no fields for PA/PB.
/// - Defect: PA and PB were never read and no warning was given.
/// - Consequence: hinges behaved as rigid joints, so the model was too stiff.
/// - Evidence: PB = 56 on element 5 left all six frequencies unchanged.
/// - Expected: same result as the equivalent CBEAM; releasing a moment in a cantilever
///   creates a mechanism, i.e. a 0 Hz mode.
#[test]
fn audit_02_cbar_pin_flags_are_applied() {
    for pins in [",\n,,5", ",\n,,56", ",\n,6"] {
        let tail = BTreeMap::from([(5, pins)]);
        let bar = solve(&cantilever("CBAR", PBAR, &tail, COUPMASS)).frequencies_hz;
        let beam = solve(&cantilever("CBEAM", PBEAM_EB, &tail, COUPMASS)).frequencies_hz;
        assert!(bar[0] < 1e-2, "pins {pins:?} must create a mechanism, got {bar:?}");
        assert_same(&bar, &beam, 1e-6, "pinned CBAR vs CBEAM");
    }
}

/// AUDIT FINDING 2 (Critical), second half: CBAR offsets were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:437`; `CBar` had no fields for WA/WB/OFFT.
/// - Consequence: no bending/axial coupling or offset inertia from eccentric beams.
/// - Evidence: 0.1 m offsets in Z had no effect. (The review offset every element equally.
///   That is the same physical structure, so its frequencies must not change; this test
///   offsets only elements 6 to 10, which puts a rigid crank at grid 6.)
/// - Expected: same result as the equivalent CBEAM, and different from no offset.
///   An OFFT other than GGG is refused, not silently treated as GGG.
#[test]
fn audit_02_cbar_offsets_are_applied() {
    let off = ",\n,,,0.,0.,.1,0.,0.,.1";
    let tail: BTreeMap<usize, &str> = (6..=10).map(|i| (i, off)).collect();
    let bar = solve(&cantilever("CBAR", PBAR, &tail, COUPMASS)).frequencies_hz;
    let beam = solve(&cantilever("CBEAM", PBEAM_EB, &tail, COUPMASS)).frequencies_hz;
    assert!(differs(&bar, &solve(&cbar(COUPMASS)).frequencies_hz), "offsets had no effect: {bar:?}");
    assert_same(&bar, &beam, 1e-6, "offset CBAR vs CBEAM");
    let uniform: BTreeMap<usize, &str> = (1..=10).map(|i| (i, off)).collect();
    let moved = solve(&cantilever("CBAR", PBAR, &uniform, COUPMASS)).frequencies_hz;
    assert_same(&moved, &solve(&cbar(COUPMASS)).frequencies_hz, 1e-6, "uniform offset = same structure");
    let bgg = BTreeMap::from([(5, ",BGG")]);
    assert!(try_solve_with(&cantilever("CBAR", PBAR, &bgg, ""), 500).is_err());
}

/// AUDIT FINDING 3 (Critical): a subcase could reuse a stiffness built with another K6ROT.
///
/// - Location: `nastran-sol103/src/lib.rs:338`.
/// - Defect: the key for sharing K and M was `(mpc_sid, coupmass > 0, wtmass)`. K6ROT
///   changes the shell drilling stiffness but was not part of it.
/// - Consequence: subcase 2 silently got the results of subcase 1, still VERIFIED.
/// - Evidence: 0.3185 Hz in both subcases; subcase 2 run alone gives 3.1526 Hz.
/// - Expected: each subcase matches the same deck run alone, and subcases that differ in
///   nothing relevant still share matrices.
#[test]
fn audit_03_k6rot_is_part_of_the_matrix_reuse_key() {
    let bulk = format!(
        "EIGRL,1,,,3\n{}CONM2,900,25,,.001\n,,,,,,1000.\n",
        plate(4, 4, 1.0, 1.0, 0.01, "", 0..5)
    );
    let sub = |id: u32, k: &str| format!("SUBCASE {id}\nSPC = 1\nMETHOD = 1\nPARAM,K6ROT,{k}\n");
    let both = try_solve_with(&deck(&(sub(1, "100.") + &sub(2, "1.+4") + &sub(3, "1.+4")), &bulk), 500).unwrap();
    let a = solve(&deck(&sub(1, "100."), &bulk)).frequencies_hz;
    let b = solve(&deck(&sub(2, "1.+4"), &bulk)).frequencies_hz;
    assert!(differs(&a, &b), "the deck must be sensitive to K6ROT");
    assert_same(&both[0].result.frequencies_hz, &a, 1e-9, "subcase 1");
    assert_same(&both[1].result.frequencies_hz, &b, 1e-9, "subcase 2");
    assert!(both[2].ema_reused, "identical K6ROT must still share K and M");
}

fn i12_beam(i12: &str, tail_line: &str, pins: &str) -> String {
    let prop = format!("PBEAM,1,1,1.-2,1.-6,4.-6,{i12},1.-6\n,,,,,,,,\n{tail_line}\n");
    let tail = if pins.is_empty() { BTreeMap::new() } else { BTreeMap::from([(5, pins)]) };
    cantilever("CBEAM", &prop, &tail, "").replace("METHOD = 1\n", "METHOD = 1\nFORCE = ALL\n")
}

/// AUDIT FINDING 4 (Critical): CBEAM with nonzero I12 used the wrong axes.
///
/// - Location: `nastran-elements/src/line.rs:310`, 342, 447 and 515.
/// - Defect: the section was rotated to principal axes, but K1/K2, the pin flags and the
///   recovered forces were not converted. With I1 < I2 a tiny I12 rotates by about 90
///   degrees, so everything moved to the other plane.
/// - Consequence: wrong shear flexibility, wrong released moment, forces in wrong axes.
/// - Evidence: I12 = 1e-14 instead of 0 changed the pinned modes from 28.1 to 56.1 Hz and
///   moved the element 3 shear from y to z.
/// - Expected: a negligible I12 changes nothing: not pins, not K1/K2, not forces.
#[test]
fn audit_04_negligible_i12_changes_nothing() {
    for (what, k, pins) in [("K1/K2", ",1.,.1", ""), ("pins", ",0.,0.", ",\n,,5"), ("plain", ",0.,0.", "")] {
        let a = solve(&i12_beam("", k, pins));
        let b = solve(&i12_beam("1.-14", k, pins));
        assert_same(&b.frequencies_hz, &a.frequencies_hz, 1e-6, what);
        if pins.is_empty() {
            let (fa, fb) = (&a.element_forces[&3][..12], &b.element_forces[&3][..12]);
            let scale = fa.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let same = |s: f64| fa.iter().zip(fb).all(|(x, y)| (x - s * y).abs() <= 1e-4 * scale);
            assert!(same(1.0) || same(-1.0), "{what}: element 3 forces moved\n  {fa:?}\n  {fb:?}");
        }
    }
}

/// AUDIT FINDING 4, companion check: a large I12 must equal the same section described in
/// its principal axes with the orientation vector turned by the principal angle. This held
/// before the fix (the review notes "the rotation itself is right") and must keep holding.
#[test]
fn audit_04_large_i12_equals_rotated_principal_section() {
    let (i1, i2, i12) = (3e-8f64, 1e-8f64, 0.8e-8f64);
    let th = 0.5 * (2.0 * i12).atan2(i1 - i2);
    let (c, s) = (th.cos(), th.sin());
    let p1 = c * c * i1 + 2.0 * c * s * i12 + s * s * i2;
    let p2 = s * s * i1 - 2.0 * c * s * i12 + c * c * i2;
    let run = |a: f64, b: f64, ab: f64, v: [f64; 3]| {
        let mesh = beam_mesh("CBEAM", 10, v, &BTreeMap::new());
        let prop = format!("PBEAM,1,1,1.-4,{a:?},{b:?},{ab:?},1.-9\n,,,,,,,,\n,0.,0.\n");
        solve(&deck("SPC = 1\nMETHOD = 1\n", &format!("EIGRL,1,,,8\n{mesh}{MAT}{prop}{CLAMP}"))).frequencies_hz
    };
    assert_same(&run(i1, i2, i12, Y), &run(p1, p2, 0.0, [0.0, c, s]), 1e-7, "I12 vs principal axes");
}

/// Scalar points 101 (free) and 102, sprung to ground and to the beam tip.
const SPOINTS: &str = "SPOINT,101,102\nCELAS2,201,1.+4,101,,11,2\nCELAS2,202,1.+4,102,,11,2\n\
CELAS2,203,1.+4,101\nCELAS2,204,1.,102\nCONM2,900,11,,1.\n";

/// AUDIT FINDING 5 (Critical): SPC on a scalar point was dropped if C was blank or 0.
///
/// - Location: `nastran-bdf/src/lib.rs:496` (SPC1) and 476 (SPC).
/// - Defect: blank or 0 is the normal way to name a scalar point's only DOF, but it became
///   an empty component list. OMIT, OMIT1, SUPORT and SUPORT1 had the same pattern.
/// - Consequence: the constraint silently vanished.
/// - Evidence: mode 2 was 37.6 Hz instead of 50.8 Hz in the triage deck.
/// - Expected: blank, 0 and 1 are the same constraint on a scalar point.
#[test]
fn audit_05_blank_or_zero_component_constrains_a_scalar_point() {
    let f = |c: &str| solve(&cbar(&format!("{SPOINTS}{c}\n"))).frequencies_hz;
    let expected = f("SPC1,1,1,102");
    assert!(differs(&expected, &f("$")), "the constraint must matter in this deck");
    for card in ["SPC1,1,0,102", "SPC1,1,,102", "SPC,1,102,0", "SPC,1,102", "SPC,1,102,1", "SPC1,1,0,102,THRU,102"] {
        assert_same(&f(card), &expected, 1e-9, card);
    }
    let parse = |c: &str| nastran_bdf::parse_bdf_str(&cbar(&format!("{SPOINTS}{c}\n")), None).unwrap().base_model;
    assert_eq!(parse("OMIT1,0,102").omits.len(), 1);
    assert!(!parse("OMIT1,0,102").omits[0].1.is_empty());
    assert_eq!(parse("SUPORT,102,0").suports.len(), 1);
}

/// AUDIT FINDING 6 (Critical): CONM2 with CID = -1 treated a position as an offset.
///
/// - Location: `nastran-bdf/src/lib.rs:450`.
/// - Defect: with CID = -1, X1..X3 are the centre of gravity in the basic system. The
///   parser changed -1 to 0 and used them as an offset from the grid.
/// - Consequence: an exaggerated lever arm and so a wrong `m d^2` inertia.
/// - Evidence: 2.057 Hz instead of 5.012 Hz.
/// - Expected: equals CID = 0 with `offset = X - X_grid`, also when the CONM2 comes before
///   its GRID and the grid is defined in another coordinate system.
#[test]
fn audit_06_conm2_cid_minus_one_is_an_absolute_position() {
    let expected = solve(&cbar("CONM2,900,11,0,1.,0.,0.,.1\n")).frequencies_hz;
    assert_same(&solve(&cbar("CONM2,900,11,-1,1.,1.,0.,.1\n")).frequencies_hz, &expected, 1e-9, "CID=-1");

    let bulk = "CONM2,900,50,-1,1.,1.,0.,.1\nCORD2R,7,,.5,0.,0.,.5,0.,1.\n,1.5,0.,0.\nGRID,50,7,.5,0.,0.\n\
RBE2,901,11,123456,50\n";
    assert_same(&solve(&cbar(bulk)).frequencies_hz, &expected, 1e-7, "CID=-1, grid in CORD2R");
}

/// AUDIT FINDING 7 (Critical): free-field large format lost fields.
///
/// - Location: `split_bulk_line`, `nastran-bdf/src/lexer.rs:273`.
/// - Defect: large format has 4 data fields per line, but every comma-separated line was
///   padded to 8, so continuation fields landed four places too late.
/// - Consequence: silently wrong data; here a grid's Z coordinate became 0.
/// - Evidence: `GRID*,50,0,1.,2.` + `*,3.,0` gave (1, 2, 0).
/// - Expected: same card as in fixed columns, with and without a continuation tag.
#[test]
fn audit_07_free_field_large_format_keeps_every_field() {
    for card in [
        "GRID*,50,0,1.,2.\n*,3.,0\n",
        "GRID*,50,0,1.,2.,*A\n*A,3.,0\n",
        "GRID*   50              0               1.              2.\n*       3.              0\n",
    ] {
        let g = nastran_bdf::parse_bdf_str(&deck("", card), None).unwrap().base_model.grids.clone();
        assert_eq!((g.x[0], g.y[0], g.z[0]), (1.0, 2.0, 3.0), "{card}");
    }
}

/// AUDIT FINDING 8a (Critical): PBAR NSM was ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:412`.
/// - Consequence: nonstructural mass was missing, so frequencies were too high.
/// - Expected: NSM equal to the beam mass (rho A = 0.785 kg/m) lowers every frequency by
///   exactly sqrt(2), for lumped and consistent mass alike when rho supplies no rotary
///   inertia of its own (lumped mass here).
#[test]
fn audit_08_pbar_nsm_adds_mass() {
    let base = solve(&cbar("")).frequencies_hz;
    let nsm = solve(&cantilever("CBAR", "PBAR,1,1,1.-4,1.-8,2.-9,1.-9,.785\n", &BTreeMap::new(), "")).frequencies_hz;
    let expected: Vec<f64> = base.iter().map(|f| f / 2f64.sqrt()).collect();
    assert_same(&nsm, &expected, 1e-7, "NSM = rho A");
}

/// AUDIT FINDING 8b (Critical): PBAR I12 was ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:412`.
/// - Consequence: no coupling between the two bending planes of unsymmetric sections.
/// - Expected: same result as a PBEAM with the same I12. An impossible section
///   (I1 I2 < I12^2) is refused.
#[test]
fn audit_08_pbar_i12_couples_the_bending_planes() {
    let bar = |i12: &str| format!("PBAR,1,1,1.-4,1.-8,2.-9,1.-9\n,,,,,,,,\n,,,{i12}\n");
    let beam = "PBEAM,1,1,1.-4,1.-8,2.-9,3.-9,1.-9\n,,,,,,,,\n,0.,0.\n";
    let none = BTreeMap::new();
    let a = solve(&cantilever("CBAR", &bar("3.-9"), &none, COUPMASS)).frequencies_hz;
    assert!(differs(&a, &solve(&cbar(COUPMASS)).frequencies_hz), "I12 had no effect: {a:?}");
    assert_same(&a, &solve(&cantilever("CBEAM", beam, &none, COUPMASS)).frequencies_hz, 1e-6, "PBAR vs PBEAM I12");
    assert!(try_solve_with(&cantilever("CBAR", &bar("9.-9"), &none, ""), 500).is_err());
}

/// AUDIT FINDING 8c (Critical): corner thicknesses T1..T4 on shells were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:862` (shared by CQUAD4 and CTRIA3).
/// - Consequence: the PSHELL thickness was used, here half the real one.
/// - Evidence: 8.41 Hz instead of 16.81 Hz with all four corners at twice the thickness.
/// - Expected: equal corners match a PSHELL of that thickness; TFLAG = 1 means the values
///   are factors on the PSHELL thickness; a blank corner uses the PSHELL thickness.
#[test]
fn audit_08_shell_corner_thicknesses_override_pshell() {
    let f = |t: f64, tail: &str| {
        let p = plate(6, 6, 1.0, 1.0, t, tail, 0..7);
        solve(&deck("SPC = 1\nMETHOD = 1\n", &format!("EIGRL,1,,,6\n{p}"))).frequencies_hz
    };
    let expected = f(0.02, "");
    assert_same(&f(0.01, ",,\n,,,.02,.02,.02,.02"), &expected, 1e-9, "T1..T4 = 0.02");
    assert_same(&f(0.01, ",,\n,,1,2.,2.,2.,2."), &expected, 1e-9, "TFLAG = 1, factor 2");
    assert_same(&f(0.02, ",,\n,,,.02,,.02,"), &expected, 1e-9, "blank corners");

    let tria = |t: &str, tail: &str| {
        let b = format!(
            "GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,1.,1.,0.\nGRID,4,,0.,1.,0.\n{MAT}PSHELL,1,1,{t},1,,1\n\
CTRIA3,1,1,1,2,3{tail}\nCTRIA3,2,1,1,3,4{tail}\nSPC1,1,123456,1,4\nEIGRL,1,,,4\n"
        );
        solve(&deck("SPC = 1\nMETHOD = 1\n", &b)).frequencies_hz
    };
    assert_same(&tria(".01", ",,,\n,,,.02,.02,.02"), &tria(".02", ""), 1e-9, "CTRIA3 T1..T3");
}

/// AUDIT FINDING 8d (Critical): MAT1 G was ignored when E, G and NU were all given.
///
/// - Location: `nastran-bdf/src/lib.rs:397` (`(e, _g, nu)`).
/// - Consequence: torsion and transverse shear used E / 2(1 + NU) instead of the input G.
/// - Evidence: the review measured 1.974 Hz where hand calculation gives 0.712 Hz.
/// - Expected: with a 1 kg m^2 tip inertia on a massless-in-torsion 1 m bar,
///   `f = sqrt(G J / (L I)) / 2 pi` = 0.5033 Hz for G = 1e10 and J = 1e-9.
#[test]
fn audit_08_mat1_g_is_used_when_e_g_nu_are_all_given() {
    let mesh = beam_mesh("CBAR", 10, Y, &BTreeMap::new());
    let tip = "CONM2,900,11\n,1.,,1.,,,1.\n";
    let b = format!("EIGRL,1,,,3\n{mesh}MAT1,1,2.+11,1.+10,.3,7850.\n{PBAR}{CLAMP}{tip}");
    let f = solve(&deck("SPC = 1\nMETHOD = 1\n", &b)).frequencies_hz[0];
    let hand = (1e10f64 * 1e-9).sqrt() / TAU;
    assert!((f - hand).abs() < 1e-5 * hand, "torsion at {f} Hz, hand calculation {hand} Hz");
}

/// AUDIT FINDING 8e (Critical): PBEAM taper was lost when the stress line was omitted.
///
/// - Location: `nastran-bdf/src/lib.rs:1005`.
/// - Defect: the C1..F2 line is optional, but stations were only looked for after it.
/// - Consequence: end B was ignored and its fields were read as K1, K2 and so on.
/// - Evidence: 12.57 Hz instead of the solver's own 23.5 Hz with the line present.
/// - Expected: identical results with and without the blank stress lines.
#[test]
fn audit_08_pbeam_taper_without_stress_line() {
    let head = "PBEAM,1,1,1.-4,1.-8,2.-9,,1.-9\n";
    let end_b = "1.,1.-4,6.-8,1.2-8,,1.-9\n";
    let f = |p: String| solve(&cantilever("CBEAM", &p, &BTreeMap::new(), "")).frequencies_hz;
    let expected = f(format!("{head},,,,,,,,\n,YES,{end_b},,,,,,,,\n,.5,.5\n"));
    assert!(differs(&expected, &f(head.to_string())));
    assert_same(&f(format!("{head},NO,{end_b},.5,.5\n")), &expected, 1e-9, "no stress line at A, SO = NO");
    assert_same(&f(format!("{head},YESA,{end_b},.5,.5\n")), &expected, 1e-9, "SO = YESA");
}

/// AUDIT FINDING 8f (Critical): PBEAM intermediate stations were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:1006`.
/// - Consequence: a beam thick in the middle was analysed as uniform, without a warning.
/// - Expected: the documented constant-section approximation uses the length-weighted
///   average. For I = 1, 6, 1 (x 1e-8) at x = 0, 0.5, 1 that is 3.5e-8. It also warns.
#[test]
fn audit_08_pbeam_intermediate_stations_are_averaged() {
    let head = "PBEAM,1,1,1.-4,1.-8,2.-9,,1.-9\n";
    let stations = ",NO,1.,1.-4,1.-8,2.-9,,1.-9\n,NO,.5,1.-4,6.-8,1.2-8,,1.-9\n,0.,0.\n";
    let none = BTreeMap::new();
    let d = cantilever("CBEAM", &format!("{head}{stations}"), &none, "");
    let uniform = "PBEAM,1,1,1.-4,3.5-8,7.-9,,1.-9\n,,,,,,,,\n,0.,0.\n";
    let r = solve(&d);
    assert_same(&r.frequencies_hz, &solve(&cantilever("CBEAM", uniform, &none, "")).frequencies_hz, 1e-9, "stations");
    assert!(r.warnings.iter().any(|w| w.contains("PBEAM 1")), "{:?}", r.warnings);
}

/// Tip mass on grid 50, 0.2 m beyond the beam tip, attached through a CBUSH.
fn bush(pbush: &str, tail: &str, extra: &str) -> Vec<f64> {
    solve(&cbar(&format!(
        "GRID,50,,1.2,0.,0.\nCONM2,900,50,,1.\nPBUSH,9,K,1.+5,1.+5,1.+5,1.+3,1.+3,1.+3\n{pbush}\
CBUSH,801,9,11,50,0.,1.,0.\n{tail}{extra}"
    )))
    .frequencies_hz
}

/// AUDIT FINDING 8g (Critical): CBUSH OCID and S1..S3 were ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:755`.
/// - Consequence: the spring stayed at S = 0.5 on the GA-GB line, so the moment arm of its
///   shear stiffness was wrong.
/// - Expected: S1 = 0.05 m from GA along a 0.2 m bush equals S = 0.25. OCID = -1 keeps S.
#[test]
fn audit_08_cbush_offset_location_is_used() {
    let expected = bush("", ",.25\n", "");
    assert!(differs(&expected, &bush("", "", "")));
    assert_same(&bush("", ",,0,.05,0.,0.\n", ""), &expected, 1e-9, "OCID = 0");
    assert_same(&bush("", ",.25,-1,.05,0.,0.\n", ""), &expected, 1e-9, "OCID = -1");
}

/// AUDIT FINDING 8h (Critical): PBUSH mass (`M`) was ignored.
///
/// - Location: `nastran-bdf/src/lib.rs:741`.
/// - Consequence: the bushing mass was missing from the model.
/// - Expected: the mass is lumped half to each end, i.e. the same as two CONM2s. The even
///   split is this solver's choice; the audit did not check it against the NASTRAN manual.
#[test]
fn audit_08_pbush_mass_is_used() {
    let expected = bush("", "", "CONM2,901,11,,2.5\nCONM2,902,50,,2.5\n");
    assert!(differs(&expected, &bush("", "", "")));
    assert_same(&bush(",,M,5.\n", "", ""), &expected, 1e-9, "PBUSH M = 5");
}

// ---------------------------------------------------------------------------
// High
// ---------------------------------------------------------------------------

/// AUDIT FINDING 10 (High): skipped cards were never reported by the CLI or the f06.
///
/// - Location: `nastran-bdf/src/lib.rs:965`, `nastran-cli/src/main.rs`,
///   `nastran-sol103/src/ofp.rs`.
/// - Defect: unsupported cards were skipped with a warning that only API users could see.
/// - Consequence: an incomplete structure was reported as VERIFIED with no visible hint.
/// - Evidence: dropping an RBAR that held a 10 kg mass gave the bare beam's frequencies.
/// - Expected: the card is named on stderr and in the f06 file. A clean deck stays quiet.
///   The test uses an RROD, as RBAR is supported since.
#[test]
fn audit_10_cli_and_f06_report_skipped_cards() {
    let dir = std::env::temp_dir().join(format!("nastran_audit_10_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = |name: &str, extra: &str| {
        let (bdf, f06) = (dir.join(format!("{name}.bdf")), dir.join(format!("{name}.f06")));
        std::fs::write(&bdf, cbar(extra)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_nastran-cli")).arg(&bdf).arg("--f06").arg(&f06).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        (String::from_utf8_lossy(&out.stderr).into_owned(), std::fs::read_to_string(&f06).unwrap())
    };
    let (err, f06) = run("rrod", "GRID,50,,1.,0.,.1,,123456\nRROD,901,11,50,1\n");
    let (clean_err, clean_f06) = run("clean", "");
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(err.contains("WARNING") && err.contains("RROD"), "stderr: {err:?}");
    assert!(f06.contains("WARNING") && f06.contains("RROD"), "no RROD warning in the f06");
    assert!(!clean_err.contains("WARNING") && !clean_f06.contains("WARNING"), "{clean_err}");
}

/// AUDIT FINDING 11 (High): moderately large mode requests failed on small models.
///
/// - Location: residual gate at `nastran-linalg/src/multi_shift.rs:1809`.
/// - Defect: low modes lost accuracy as more shifts were added, then failed the
///   mode-relative residual gate, which stopped the whole solve.
/// - Consequence: no result at all, although the dense solver returned all 300 modes.
/// - Evidence: fatal for ND = 120, 200 and 300 on this 12 x 12 clamped plate.
/// - Expected: every request returns ND modes, and the lowest ones agree with a small
///   request that needs a single shift.
#[test]
fn audit_11_large_nd_keeps_low_modes_accurate() {
    let p = plate(12, 12, 1.0, 1.0, 0.01, "", 0..13);
    let f = |nd: usize| try_solve_with(&deck("SPC = 1\nMETHOD = 1\n", &format!("EIGRL,1,,,{nd}\n{p}")), 500);
    let low = f(20).unwrap().remove(0).result.frequencies_hz;
    for nd in [120, 200, 300] {
        let r = f(nd).unwrap_or_else(|e| panic!("ND={nd}: {e}")).remove(0).result;
        assert_eq!(r.n_modes, nd, "{}", r.sturm_detail);
        assert_same(&r.frequencies_hz[..20], &low, 1e-7, &format!("ND={nd}"));
    }
}

/// AUDIT FINDING 12 (High): a solve that found 0 modes exited as a success.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:1671`.
/// - Defect: the first shift had a floor of `1e-15 max(K_ii / M_ii) n`. For short beam
///   elements `K_ii / M_ii` grows like `1 / h^4`, so the shift was -2e10 while the first
///   bending eigenvalue is 2.6e5. Lanczos then saw all wanted modes as one cluster.
/// - Consequence: 0 modes, exit code 0 and an empty warnings list.
/// - Evidence: free 1 m beam, 5000 elements, COUPMASS = 1, ND = 12, sparse path.
/// - Expected: six rigid-body modes, then `f = 4.730^2 / 2 pi sqrt(E I2 / (rho A L^4))` =
///   80.4 Hz. Double precision limits this very fine mesh, hence the 2 % tolerance.
#[test]
fn audit_12_fine_free_beam_does_not_return_zero_modes() {
    let mesh = beam_mesh("CBAR", 5000, Y, &BTreeMap::new());
    let d = deck("METHOD = 1\n", &format!("EIGRL,1,,,12\nPARAM,COUPMASS,1\n{mesh}{MAT}{PBAR}"));
    let r = solve_with(&d, SPARSE);
    assert_eq!(r.n_modes, 12, "{}", r.sturm_detail);
    let hand = 4.730_040_74f64.powi(2) / TAU * (2e11 * 2e-9 / 0.785f64).sqrt();
    assert!(r.frequencies_hz[5] < 0.1 * hand, "{:?}", r.frequencies_hz);
    assert!((r.frequencies_hz[6] - hand).abs() < 0.02 * hand, "{:?} vs {hand}", r.frequencies_hz);
}

/// AUDIT FINDING 13 (High): large groups of identical modes stopped the search early.
///
/// - Location: upward march at `nastran-linalg/src/multi_shift.rs:1231`.
/// - Consequence: 50 of 53 requested modes, correctly labelled UNCERTIFIED but short.
/// - Evidence: 50 identical oscillators plus 8 stiffer ones; the dense path found all 53.
/// - Expected: all ND = 53 eigenvalues, exact and VERIFIED, on the sparse path.
#[test]
fn audit_13_large_multiplicity_does_not_stop_the_search() {
    let mut b = String::from("EIGRL,1,,,53\n");
    let mut exact = Vec::new();
    for i in 1..=58 {
        let k = if i <= 50 { 1e4 } else { 2e4 + 1e3 * i as f64 };
        exact.push(k);
        b += &format!("GRID,{i},,{i}.,0.,0.,,23456\nCELAS2,{i},{k:?},{i},1\nCONM2,{},{i},,1.\n", 100 + i);
    }
    let r = solve_with(&deck("METHOD = 1\n", &b), SPARSE);
    assert_same(&r.eigenvalues, &exact[..53], 1e-9, "eigenvalues");
    assert_eq!(r.sturm_status, SturmStatus::Verified, "{}", r.sturm_detail);
}

/// AUDIT FINDING 14 (High in the review, medium in triage): one mechanism removed every
/// rigid-body flag.
///
/// - Location: `nastran-linalg/src/multi_shift.rs:1787` and `dense_solvers.rs:899`.
/// - Defect: any combination of zero-frequency modes is also a mode, so the solver may
///   return rigid-body motion mixed with the mechanism. Each mode was tested on its own and
///   every mixed one failed.
/// - Consequence: frequencies were right, but none of the six rigid-body modes was flagged
///   and zero modes with a negative round-off eigenvalue were reported as `[NEG EIG]`.
/// - Evidence: two free beams joined by an RBE2 without R3 (one hinge) or without R1..R3
///   (three hinges).
/// - Expected: exactly six rigid-body flags, no negative-eigenvalue flag, one or three
///   unflagged zero modes, on both solver paths.
#[test]
fn audit_14_mechanism_does_not_hide_rigid_body_modes() {
    let mut mesh = String::new();
    for i in 0..11 {
        let x = i as f64;
        mesh += &format!("GRID,{},,{:?},{:?},{:?}\n", i + 1, 0.1 * x, 0.03 * x, 0.002 * x * x);
        mesh += &format!("GRID,{},,{:?},{:?},.2\n", i + 21, 1.0 + 0.07 * x, 0.3 + 0.1 * x);
        for (e, g) in [(500, i + 1), (520, i + 21)] {
            mesh += &format!("CONM2,{},{g},,.01\n,1.-5,,1.-5,,,1.-5\n", e + i);
        }
    }
    for i in 1..=10 {
        mesh += &format!("CBAR,{i},1,{i},{},0.,0.,1.\nCBAR,{},1,{},{},0.,0.,1.\n", i + 1, i + 20, i + 20, i + 21);
    }
    for (cm, n_mech) in [("123456", 0usize), ("12345", 1), ("123", 3)] {
        let b = format!("EIGRL,1,,,12\nPARAM,COUPMASS,1\n{mesh}{MAT}{PBAR}RBE2,901,11,{cm},21\n");
        for path in [DENSE, SPARSE] {
            let r = solve_with(&deck("METHOD = 1\n", &b), path);
            let zero: Vec<usize> = (0..r.n_modes).filter(|&i| r.frequencies_hz[i] < 1e-2).collect();
            let what = format!("CM={cm} dense_threshold={path} f={:?}", r.frequencies_hz);
            assert_eq!(zero.len(), 6 + n_mech, "{what}");
            assert_eq!(zero.iter().filter(|&&i| r.is_rigid_body[i]).count(), 6, "rigid flags, {what}");
            assert_eq!(r.is_rigid_body.iter().filter(|&&f| f).count(), 6, "{what}");
            assert!(!r.is_negative_eig.iter().any(|&f| f), "NEG EIG flags, {what}");
        }
    }
}

// ---------------------------------------------------------------------------
// Medium and low
// ---------------------------------------------------------------------------

/// AUDIT FINDING 15 (Medium): results were not bit-identical with RBE/MPC.
///
/// - Location: `nastran-linalg/src/mce.rs:344`.
/// - Defect: `G_m^T A_mm G_m` was summed in `HashMap` order, which changes on every run.
/// - Consequence: broke the documented contract "bitwise reproducible for the same binary,
///   thread count and seed". Accuracy was fine (differences up to 7e-11 relative).
/// - Evidence: 6 different result hashes in 6 runs of a plate with an RBE2 and an RBE3.
/// - Expected: identical bits for eigenvalues and eigenvectors on every run.
#[test]
fn audit_15_rbe_results_are_bitwise_reproducible() {
    let p = plate(6, 6, 1.0, 1.0, 0.01, "", 0..7);
    let d = deck(
        "SPC = 1\nMETHOD = 1\n",
        &format!(
            "EIGRL,1,,,6\n{p}GRID,900,,.5,.5,.3\nCONM2,901,900,,5.\nRBE3,902,,900,123456,1.,123,17,18\n\
,19,24,25,26,31,32,33\nGRID,910,,.9,.9,.2\nCONM2,911,910,,3.\nRBE2,912,910,123456,40,41,47,48\n"
        ),
    );
    let bits = || {
        let r = solve(&d);
        r.eigenvalues.iter().chain(&r.phi_g_col_major).map(|v| v.to_bits()).collect::<Vec<u64>>()
    };
    let first = bits();
    for run in 1..6 {
        assert!(bits() == first, "run {run} differs from run 0");
    }
}

/// AUDIT FINDING 18 (Medium): long free-field lines were cut off.
///
/// - Location: `split_bulk_line`, `nastran-bdf/src/lexer.rs:273`.
/// - Defect: fields after the 10th were discarded, and a number in field 10 was taken for a
///   continuation tag.
/// - Consequence: an SPC1 with 10 grids on one line constrained only some of them, giving a
///   false 151.5 Hz mode.
/// - Expected: data that does not fit is a fatal error naming the line, never a silent
///   loss. Real continuation tags, blank extra fields and correct continuations still work.
#[test]
fn audit_18_overlong_free_field_line_is_an_error() {
    for card in ["SPC1,1,2,2,3,4,5,6,7,8,9,10,11\n", "SPC1,1,2,2,3,4,5,6,7,8\n", "GRID*,50,0,1.,2.,3.\n"] {
        let e = nastran_bdf::parse_bdf_str(&cbar(card), None).err().unwrap_or_else(|| panic!("accepted {card}"));
        assert!(e.to_string().contains("line "), "{e}");
    }
    let expected = solve(&cbar("SPC1,1,2,2,THRU,11\n")).frequencies_hz;
    for card in [
        "SPC1,1,2,2,3,4,5,6,7,+A\n+A,8,9,10,11\n",
        "SPC1,1,2,2,3,4,5,6,7,8\n8,8,9,10,11\n",
        "SPC1,1,2,2,3,4,5,6,7,,,,\n,8,9,10,11\n",
    ] {
        assert_same(&solve(&cbar(card)).frequencies_hz, &expected, 1e-9, card);
    }
}

/// AUDIT FINDING 19 (Medium): invalid UTF-8 in a card crashed the parser.
///
/// - Location: `slice_cols`, `nastran-bdf/src/lexer.rs:262`.
/// - Defect: fixed columns were cut by byte offset, which panics inside a multi-byte
///   character (a Latin-1 byte is first replaced by the 3-byte U+FFFD).
/// - Consequence: exit code 101 and a Rust panic message instead of a parse error.
/// - Expected: an ordinary fatal error. Non-ASCII text in comments stays legal.
#[test]
fn audit_19_non_ascii_card_is_an_error_not_a_panic() {
    for line in ["GRID   \u{e9}99      0       0.      0.      0.\n", "GRID   \u{fffd} 99      0       0.\n"] {
        let e = nastran_bdf::parse_bdf_str(&deck("", line), None).expect_err("non-ASCII card must be refused");
        assert!(e.to_string().contains("line "), "{e}");
    }
    let ok = "$ Tr\u{e4}ger\nGRID    99      0       1.      0.      0.      $ \u{e9}\n";
    assert_eq!(nastran_bdf::parse_bdf_str(&deck("", ok), None).unwrap().base_model.grids.len(), 1);
}

/// AUDIT FINDING 25 (Low): MPC on a scalar point with component 0 was rejected.
///
/// - Location: `nastran-bdf/src/lib.rs:531`. Same root cause as finding 5.
/// - Consequence: a valid deck stopped with "missing DOF component".
/// - Expected: 0 and blank mean the scalar point's DOF, like 1. A grid still needs a
///   component.
#[test]
fn audit_25_mpc_accepts_component_zero_on_a_scalar_point() {
    let f = |c: &str| {
        let d = cbar(&format!("SPOINT,101\nCELAS2,203,1.+4,101\nMPC,1,101,{c},1.,11,2,-1.\n"));
        try_solve_with(&d.replace("METHOD = 1\n", "METHOD = 1\nMPC = 1\n"), 500).map(|mut r| r.remove(0).result.frequencies_hz)
    };
    let expected = f("1").unwrap();
    assert!(differs(&expected, &solve(&cbar("")).frequencies_hz));
    for c in ["0", ""] {
        assert_same(&f(c).unwrap_or_else(|e| panic!("C={c:?}: {e}")), &expected, 1e-9, c);
    }
    let grid = cbar("MPC,1,10,0,1.,11,2,-1.\n").replace("METHOD = 1\n", "METHOD = 1\nMPC = 1\n");
    assert!(try_solve_with(&grid, 500).is_err());
}
