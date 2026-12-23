//! Reduced-basis sweep over one or two material properties (`nastran_sol103::sweep`).

use std::sync::atomic::{AtomicUsize, Ordering};

use std::sync::Arc;

use faer::{Mat, Par};
use nastran_core::{CancellationToken, DeckRequest, Model, NastranError, NoProgress, SolveConfig};
use nastran_sol103::Sol103Result;
use nastran_sol103::edit::edited;
use nastran_sol103::sweep::{Axis, MaterialSweep, Property, SweepModes, SweepResult, edits, run_sweep, track_modes};
use nastran_sol103::viewer::{RetainedModel, ViewerSource};

/// L-shaped frame: bars of material 1 with shear flexibility (not linear in E and G), a plate of
/// material 1, and bars of material 2 that stay as they are.
fn deck_text(clamped: bool) -> String {
    let mut s = String::from("SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nBEGIN BULK\nEIGRL,1,,,8\nPARAM,K6ROT,100.\n");
    s += "MAT1,1,7.+10,,0.33,2700.\nMAT1,2,2.1+11,,0.3,7850.\n";
    s += "PSHELL,1,1,0.01,1,,1\nPBAR,2,1,1.-3,2.-7,1.-7,3.-7,,,+\n+,,,,,,,,,+\n+,0.8,0.8\nPBAR,3,2,5.-4,5.-8,5.-8,1.-7\n";
    let id = |i: usize, j: usize| 1 + i + 10 * j;
    for j in 0..4 {
        for i in 0..6 {
            s += &format!("GRID,{},,{:.2},{:.2},0.\n", id(i, j), 0.2 * i as f64, 0.25 * j as f64);
        }
    }
    let mut eid = 0;
    let mut next = || {
        eid += 1;
        eid
    };
    for j in 0..3 {
        for i in 0..5 {
            s += &format!("CQUAD4,{},1,{},{},{},{}\n", next(), id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
        }
    }
    // A mast of both materials on the free corner.
    for k in 1..=6 {
        s += &format!("GRID,{},,1.,0.75,{:.2}\n", 100 + k, 0.2 * k as f64);
        let a = if k == 1 { id(5, 3) } else { 99 + k };
        s += &format!("CBAR,{},{},{},{},1.,0.,0.\n", next(), if k <= 3 { 2 } else { 3 }, a, 100 + k);
    }
    if clamped {
        s += "SPC1,1,123456,1,11,21,31\n";
    } else {
        s = s.replace("SPC = 1\n", "");
    }
    s += "ENDDATA\n";
    s
}

fn parse(text: &str) -> DeckRequest {
    static COUNT: AtomicUsize = AtomicUsize::new(0); // the tests run in parallel
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("material_sweep_{}_{n}.bdf", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let m = nastran_bdf::parse_bdf_file(&path);
    std::fs::remove_file(&path).unwrap();
    m.unwrap()
}

/// The model with its constraints; it has no rigid elements to expand.
fn deck(clamped: bool) -> Model {
    let d = parse(&deck_text(clamped));
    let mut m = Model::clone(&d.base_model);
    m.spcs.extend(d.subcases[0].spcs.iter().cloned());
    (m.eigrl, m.params) = (d.subcases[0].eigrl, d.subcases[0].params);
    m
}

fn property(card: &str, id: u32, name: &str) -> Property {
    Property { card: card.into(), id, name: name.into() }
}

fn e_and_g() -> [Property; 2] {
    [property("MAT1", 1, "E"), property("MAT1", 1, "G")]
}

const E: f64 = 7e10;
const G: f64 = E / 2.66;

/// A sweep of `E` and `G` that starts at the deck.
fn new(model: &Model, n_modes: usize, n_extra: usize) -> Result<(MaterialSweep, SweepModes), NastranError> {
    MaterialSweep::new(model.clone(), &e_and_g(), &[E, G], n_modes, n_extra, &config(), &CancellationToken::new(), Par::Seq)
}

fn config() -> SolveConfig {
    SolveConfig { num_threads: Some(1), ..SolveConfig::default() }
}

/// Small models would take the dense path, on which results are solved anew.
fn sparse() -> SolveConfig {
    SolveConfig { dense_threshold: 20, ..config() }
}

const POINTS: [[f64; 2]; 5] =
    [[0.1 * E, 10.0 * G], [10.0 * E, 0.1 * G], [0.3 * E, 0.5 * G], [4.0 * E, 2.0 * G], [E, 7.0 * G]];

fn check_against_full(clamped: bool) {
    let model = deck(clamped);
    let (mut sweep, _) = new(&model, 8, 4).unwrap();
    let tol = 2e-5;
    for at in POINTS {
        let (red, _) = sweep.reduced_to_tol(&at, tol, 12).unwrap();
        let full = sweep.full(&at).unwrap();
        assert!(full.certified());
        assert!(red.max_error() <= tol, "{at:?}: {:?}", red.error);
        assert_eq!(red.read.eigenvalues.len(), 8);
        let scale = full.read.eigenvalues[7];
        for (i, (r, f)) in red.read.eigenvalues.iter().zip(&full.read.eigenvalues).enumerate() {
            let floor = 1e-9 * scale;
            // Restricting the shapes can only raise an eigenvalue.
            assert!(r - f > -floor, "{at:?} mode {i}: {r} is below {f}");
            assert!((r - f).abs() <= 1e-4 * f.abs() + floor, "{at:?} mode {i}: {r} against {f}");
        }
        let low = sweep.shape_agreement(&full, &red, 1e-2).into_iter().fold(1.0, f64::min);
        assert!(low > 0.999, "{at:?}: shapes agree to {low}");
    }
}

#[test]
fn clamped_structure_matches_full_solves() {
    check_against_full(true);
}

/// Six rigid-body modes, which make `K` singular at every point.
#[test]
fn free_structure_matches_full_solves() {
    check_against_full(false);
}

/// The estimate has to notice a basis that is too small, and an anchor has to fix it.
#[test]
fn error_estimate_flags_a_poor_basis_and_an_anchor_repairs_it() {
    let model = deck(true);
    let (mut sweep, _) = new(&model, 8, 0).unwrap();
    let at = [0.1 * E, 10.0 * G];
    let full = sweep.full(&at).unwrap();
    let real = |red: &SweepModes| {
        red.read.eigenvalues.iter().zip(&full.read.eigenvalues).map(|(r, f)| r / f - 1.0).fold(0.0, f64::max)
    };
    let poor = sweep.reduced(&at).unwrap();
    assert!(real(&poor) > 1e-4, "the test needs a poor basis: {}", real(&poor));
    assert!(poor.max_error() > 0.3 * real(&poor), "{} against {}", poor.max_error(), real(&poor));
    sweep.add_anchor(&at).unwrap();
    let good = sweep.reduced(&at).unwrap();
    assert!(real(&good) < 1e-8 && good.max_error() < 1e-8);
}

/// The unscaled deck must give what the normal pipeline gives.
#[test]
fn unscaled_point_equals_the_normal_pipeline() {
    let model = deck(true);
    let (_, base) = new(&model, 8, 4).unwrap();
    let run = nastran_sol103::run_sol103(&model, &config(), &nastran_core::CancellationToken::new()).unwrap();
    for (a, b) in base.read.eigenvalues.iter().zip(&run.eigenvalues) {
        assert!((a / b - 1.0).abs() < 1e-9, "{a} against {b}");
    }
}

#[test]
fn bad_input_is_refused() {
    let try_new = |m: &Model, p: Property, v: f64| {
        MaterialSweep::new(m.clone(), &[p], &[v], 8, 0, &config(), &CancellationToken::new(), Par::Seq).err().map(|e| e.to_string())
    };
    let clamped = deck(true);
    assert!(try_new(&clamped, property("MAT1", 99, "E"), E).unwrap().contains("there is no MAT1 99"));
    assert!(try_new(&clamped, property("MAT1", 1, "E1"), E).unwrap().contains("only E, G, NU, RHO"));
    assert!(try_new(&clamped, property("PSHELL", 1, "T"), 0.1).unwrap().contains("only values of MAT1 and MAT8"));
    let mut banded = deck(true);
    banded.eigrl.v2 = Some(100.0);
    assert!(try_new(&banded, property("MAT1", 1, "E"), E).unwrap().contains("frequency range"));
    let (sweep, _) = new(&clamped, 8, 0).unwrap();
    assert!(sweep.reduced(&[0.0, G]).is_err());
}

fn sweep(text: &str, axes: &[(Property, &[f64])], tol: f64) -> Result<(DeckRequest, SweepResult), NastranError> {
    let deck = parse(text);
    let source = ViewerSource::new(RetainedModel::Deck(Arc::new(deck.clone())), &sparse());
    let axes = axes.iter().map(|(p, v)| Axis { property: p.clone(), values: v.to_vec() }).collect();
    let out = run_sweep(deck.clone(), source, axes, tol, &sparse(), &CancellationToken::new(), &NoProgress)?;
    Ok((deck, out))
}

/// Compare every point with the normal solve of the deck with its values.
fn check_results(text: &str, axes: &[(Property, &[f64])]) {
    let tol = 1e-4; // as coarse as in use: the results must be better
    let (deck, s) = sweep(text, axes, tol).unwrap();
    let properties: Vec<Property> = axes.iter().map(|(p, _)| p.clone()).collect();
    assert!(s.points.iter().any(|p| !p.full), "the test needs reduced points");
    for (i, p) in s.points.iter().enumerate() {
        let ours = s.result(i, &CancellationToken::new(), &NoProgress).unwrap();
        let mut there = deck.clone();
        there.base_model = Arc::new(edited(&deck.base_model, &edits(&deck.base_model, &properties, &s.values(i))).unwrap());
        let theirs = nastran_sol103::run_sol103_deck_shared(Arc::new(there), &sparse(), &CancellationToken::new(), &NoProgress);
        compare(&ours, &theirs.unwrap().remove(0).result, p.full, &format!("{properties:?} = {:?}", s.values(i)));
        assert_eq!(ours.solver_used.starts_with("Reduced basis"), !p.full, "{}", ours.solver_used);
        for (i, (a, b)) in p.modes.frequencies_hz().iter().zip(&ours.frequencies_hz).enumerate() {
            assert!(ours.is_rigid_body[i] || (a / b - 1.0).abs() <= tol, "mode {i}: {a} against {b}");
        }
    }
}

fn compare(ours: &Sol103Result, theirs: &Sol103Result, full: bool, what: &str) {
    assert_eq!(ours.n_modes, theirs.n_modes, "{what}");
    assert_eq!(ours.is_rigid_body, theirs.is_rigid_body, "{what}");
    assert_eq!(ours.autospc_dofs.len(), theirs.autospc_dofs.len());
    assert!((ours.total_mass_input_units / theirs.total_mass_input_units - 1.0).abs() < 1e-12, "{what}");
    assert_eq!(ours.sturm_status == nastran_core::SturmStatus::Verified, full, "{what}");
    let (energy, energy_there) = (ours.strain_energy().unwrap(), theirs.strain_energy().unwrap());
    for m in (0..ours.n_modes).filter(|&m| !ours.is_rigid_body[m]) {
        let (f, g) = (ours.frequencies_hz[m], theirs.frequencies_hz[m]);
        assert!((f / g - 1.0).abs() < 1e-9, "{what} mode {m}: {f} against {g}");
        let gap = theirs.frequencies_hz.iter().enumerate().filter(|(k, _)| *k != m).map(|(_, x)| (x / g - 1.0).abs());
        if gap.fold(1.0, f64::min) < 0.01 {
            continue; // close modes may mix
        }
        // Column m of each table, up to the sign of the mode.
        let close = |a: &[f64], b: &[f64], name: &str| {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let (off, size) = a.iter().zip(b).fold((0.0, 0.0), |(o, s), (x, y)| (o + (dot.signum() * x - y).powi(2), s + y * y));
            assert!(off <= 1e-10 * size, "{what} mode {m}: {name} differ by {:.1e}", (off / size).sqrt());
        };
        let ng = ours.n_g_dofs;
        close(&ours.phi_g_col_major[m * ng..][..ng], &theirs.phi_g_col_major[m * ng..][..ng], "shapes");
        close(&ours.q_g_col_major[m * ng..][..ng], &theirs.q_g_col_major[m * ng..][..ng], "reactions");
        for (a, b, name) in [
            (&ours.element_forces, &theirs.element_forces, "forces"),
            (&ours.element_stresses, &theirs.element_stresses, "stresses"),
        ] {
            let mut ids: Vec<&u32> = b.keys().collect();
            ids.sort_unstable();
            let column = |t: &std::collections::HashMap<u32, Vec<f64>>| -> Vec<f64> {
                ids.iter().flat_map(|e| { let n = t[*e].len() / ours.n_modes; t[*e][m * n..][..n].to_vec() }).collect()
            };
            close(&column(a), &column(b), name);
        }
        close(&energy.totals[m..=m], &energy_there.totals[m..=m], "strain energies");
    }
}

#[test]
fn results_equal_normal_solves_for_two_moduli() {
    for clamped in [true, false] {
        check_results(&deck_text(clamped), &[
            (property("MAT1", 1, "E"), &[0.2 * E, 0.6 * E, E, 3.0 * E]),
            (property("MAT1", 1, "G"), &[0.5 * G, G, 4.0 * G]),
        ]);
    }
}

/// `G` is blank on the card, so it follows `E` and `NU`.
#[test]
fn results_equal_normal_solves_for_one_modulus_and_for_poissons_ratio() {
    check_results(&deck_text(true), &[(property("MAT1", 1, "E"), &[0.2 * E, 0.5 * E, 2.0 * E, 5.0 * E])]);
    check_results(&deck_text(true), &[(property("MAT1", 1, "NU"), &[-0.2, 0.0, 0.2, 0.3, 0.45])]);
}

/// The mass matrix changes too, for clamped and free models.
#[test]
fn results_equal_normal_solves_for_a_density() {
    for clamped in [true, false] {
        check_results(&deck_text(clamped), &[
            (property("MAT1", 1, "RHO"), &[270.0, 1000.0, 2700.0, 9000.0]),
            (property("MAT1", 2, "E"), &[1e11, 2.1e11, 4e11]),
        ]);
    }
}

#[test]
fn results_equal_normal_solves_for_an_orthotropic_plate() {
    let text = deck_text(true).replace("PSHELL,1,1,0.01,1,,1\n", "MAT8,7,1.4+11,9.+9,0.3,5.+9,5.+9,3.+9,1600.\nPSHELL,1,7,0.01,7,,7\n");
    check_results(&text, &[
        (property("MAT8", 7, "E1"), &[3e10, 7e10, 1.4e11, 3e11]),
        (property("MAT8", 7, "G12"), &[1e9, 5e9, 1.5e10]),
    ]);
}

/// The estimate has to hold whatever is varied.
#[test]
fn error_estimates_are_not_too_low() {
    for (card, name, reference, at) in [("MAT1", "NU", 0.0, 0.45), ("MAT1", "RHO", 2700.0, 270.0), ("MAT1", "RHO", 2700.0, 2e4), ("MAT1", "E", E, 0.1 * E)] {
        let model = deck(true);
        let p = [property(card, 1, name)];
        let (s, _) = MaterialSweep::new(model, &p, &[reference], 8, 2, &config(), &CancellationToken::new(), Par::Seq).unwrap();
        let (red, full) = (s.reduced(&[at]).unwrap(), s.full(&[at]).unwrap());
        for (i, (r, f)) in red.read.eigenvalues.iter().zip(&full.read.eigenvalues).enumerate() {
            assert!(red.error[i] > 0.3 * (r / f - 1.0) - 1e-9, "{name} mode {i}: {:.1e} for {:.1e}", red.error[i], r / f - 1.0);
        }
    }
}

#[test]
fn sweeps_that_make_no_sense_are_refused() {
    let text = deck_text(true);
    let fails = |axes: &[(Property, &[f64])]| sweep(&text, axes, 1e-3).err().unwrap().to_string();
    assert!(fails(&[]).contains("one or two"));
    assert!(fails(&[(property("MAT1", 1, "E"), &[E])]).contains("at least two values"));
    assert!(fails(&[(property("MAT1", 1, "E"), &[E, 0.5 * E])]).contains("ascending"));
    assert!(fails(&[(property("MAT1", 1, "NU"), &[0.1, 0.6])]).contains("at most 0.5"));
    assert!(fails(&[(property("MAT1", 1, "E"), &[E, 2.0 * E]), (property("MAT1", 1, "E"), &[E, 2.0 * E])]).contains("given twice"));
}

#[test]
fn a_sweep_can_be_cancelled() {
    let token = CancellationToken::new();
    token.cancel();
    let deck = parse(&deck_text(true));
    let source = ViewerSource::new(RetainedModel::Deck(Arc::new(deck.clone())), &sparse());
    let axes = vec![Axis { property: property("MAT1", 1, "E"), values: vec![E, 2.0 * E] }];
    assert!(matches!(run_sweep(deck, source, axes, 1e-3, &config(), &token, &NoProgress), Err(NastranError::Cancelled)));
}

/// What is saved for the viewer (basis translations and coefficients) must give the shapes of the
/// normal pipeline, on every grid.
#[test]
fn saved_shapes_equal_the_normal_pipeline() {
    for clamped in [true, false] {
        let model = deck(clamped);
        let (sweep, base) = new(&model, 8, 4).unwrap();
        let run = nastran_sol103::run_sol103(&model, &config(), &nastran_core::CancellationToken::new()).unwrap();
        let basis = sweep.basis_translations();
        let n = basis.len() / sweep.basis_size();
        // Rigid-body modes may be any combination of each other.
        for mode in (if clamped { 0 } else { 6 })..8 {
            let ours: Vec<f64> = (0..n)
                .map(|i| (0..base.q.nrows()).map(|b| f64::from(basis[b * n + i]) * base.q[(b, mode)]).sum())
                .collect();
            let theirs: Vec<f64> =
                nastran_sol103::viz::mode_translations_basic(&run, mode).unwrap().into_iter().flatten().collect();
            assert_eq!(ours.len(), theirs.len());
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let sign = dot(&ours, &theirs).signum();
            let off: Vec<f64> = ours.iter().zip(&theirs).map(|(x, y)| sign * x - y).collect();
            assert!(dot(&off, &off) < 1e-10 * dot(&theirs, &theirs), "mode {mode}");
        }
    }
}

/// Modes of two uncoupled oscillators cross: the track follows the shape, not the position.
#[test]
fn tracks_follow_shapes_through_a_crossing() {
    let swap = Mat::from_fn(2, 2, |i, j| if i == j { 0.1 } else { -0.99 });
    let same = Mat::from_fn(2, 2, |i, j| if i == j { 0.98 } else { 0.05 });
    let t = track_modes(&[vec![1.0, 2.0], vec![1.9, 2.1], vec![2.0, 3.0]], &[(0, 1, same), (1, 2, swap)], 0.3);
    assert_eq!(t[0], t[1]);
    assert_eq!([t[1][0], t[1][1]], [t[2][1], t[2][0]]);
    assert_ne!(t[0][0], t[0][1]);
}

/// Equal eigenvalues have arbitrary axes: a rotation between two points is not a change of shape.
#[test]
fn tracks_ignore_the_axes_of_a_repeated_mode() {
    let (s, c) = 0.8f64.sin_cos();
    let turned = Mat::from_fn(2, 2, |i, j| [[c, -s], [s, c]][i][j]);
    let t = track_modes(&[vec![5.0, 5.0], vec![6.0, 6.0]], &[(0, 1, turned)], 0.9);
    assert_eq!(t[0], t[1]);
}

/// A mode that leaves the list, and is found again on another way round, is still one track. One
/// that is like nothing else has its own.
#[test]
fn tracks_go_around_a_gap_and_new_modes_start_new_ones() {
    let one = || Mat::from_fn(1, 1, |_, _| 0.99);
    let none = || Mat::from_fn(1, 1, |_, _| 0.1);
    let t = track_modes(&vec![vec![1.0]; 5], &[(0, 1, none()), (0, 2, one()), (2, 3, one()), (1, 3, one()), (3, 4, none())], 0.3);
    assert_eq!(t[0], t[1]);
    assert_ne!(t[0], t[4]);
}

/// The strongest likeness wins, and two modes of one point never share a track.
#[test]
fn tracks_hold_one_mode_per_point() {
    let o = Mat::from_fn(1, 2, |_, j| [0.6, 0.75][j]);
    let t = track_modes(&[vec![1.0], vec![1.0, 2.0]], &[(0, 1, o)], 0.3);
    assert_eq!(t[0][0], t[1][1]);
    assert_ne!(t[1][0], t[1][1]);
}
