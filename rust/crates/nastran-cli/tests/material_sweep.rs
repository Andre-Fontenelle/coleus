//! Reduced-basis sweep over `E` and `G` of one `MAT1` (`nastran_sol103::sweep`).

use std::sync::atomic::{AtomicUsize, Ordering};

use faer::{Mat, Par};
use nastran_core::{Model, SolveConfig};
use nastran_sol103::sweep::{MaterialSweep, Scale, track_modes};

/// L-shaped frame: bars of material 1 with shear flexibility (not linear in E and G), a plate of
/// material 1, and bars of material 2 that stay as they are.
fn deck(clamped: bool) -> Model {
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
    static COUNT: AtomicUsize = AtomicUsize::new(0); // the tests run in parallel
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("material_sweep_{}_{n}.bdf", std::process::id()));
    std::fs::write(&path, s).unwrap();
    let m = nastran_bdf::parse_bdf_file_single(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    m
}

fn config() -> SolveConfig {
    SolveConfig { num_threads: Some(1), ..SolveConfig::default() }
}

const POINTS: [Scale; 5] = [
    Scale { e: 0.1, g: 10.0 },
    Scale { e: 10.0, g: 0.1 },
    Scale { e: 0.3, g: 0.5 },
    Scale { e: 4.0, g: 2.0 },
    Scale { e: 1.0, g: 7.0 },
];

fn check_against_full(clamped: bool) {
    let model = deck(clamped);
    let (mut sweep, _) = MaterialSweep::new(&model, 1, 8, 4, &config(), Par::Seq).unwrap();
    let tol = 2e-5;
    for at in POINTS {
        let (red, _) = sweep.reduced_to_tol(at, tol, 12).unwrap();
        let full = sweep.full(at).unwrap();
        assert!(full.certified);
        assert!(red.max_error() <= tol, "{at:?}: {:?}", red.error);
        assert_eq!(red.eigenvalues.len(), 8);
        let scale = full.eigenvalues[7];
        for (i, (r, f)) in red.eigenvalues.iter().zip(&full.eigenvalues).enumerate() {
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
    let (mut sweep, _) = MaterialSweep::new(&model, 1, 8, 0, &config(), Par::Seq).unwrap();
    let at = Scale { e: 0.1, g: 10.0 };
    let full = sweep.full(at).unwrap();
    let real = |red: &nastran_sol103::sweep::SweepModes| {
        red.eigenvalues.iter().zip(&full.eigenvalues).map(|(r, f)| r / f - 1.0).fold(0.0, f64::max)
    };
    let poor = sweep.reduced(at).unwrap();
    assert!(real(&poor) > 1e-4, "the test needs a poor basis: {}", real(&poor));
    assert!(poor.max_error() > 0.3 * real(&poor), "{} against {}", poor.max_error(), real(&poor));
    sweep.add_anchor(at).unwrap();
    let good = sweep.reduced(at).unwrap();
    assert!(real(&good) < 1e-8 && good.max_error() < 1e-8);
}

/// The unscaled deck must give what the normal pipeline gives.
#[test]
fn unscaled_point_equals_the_normal_pipeline() {
    let model = deck(true);
    let (_, base) = MaterialSweep::new(&model, 1, 8, 4, &config(), Par::Seq).unwrap();
    let run = nastran_sol103::run_sol103(&model, &config(), &nastran_core::CancellationToken::new()).unwrap();
    for (a, b) in base.eigenvalues.iter().zip(&run.eigenvalues) {
        assert!((a / b - 1.0).abs() < 1e-9, "{a} against {b}");
    }
}

#[test]
fn bad_input_is_refused() {
    let new = |m: &Model, mid| MaterialSweep::new(m, mid, 8, 0, &config(), Par::Seq).map(|_| ());
    assert!(new(&deck(true), 99).is_err());
    let mut banded = deck(true);
    banded.eigrl.v2 = Some(100.0);
    assert!(new(&banded, 1).is_err());
    let (sweep, _) = MaterialSweep::new(&deck(true), 1, 8, 0, &config(), Par::Seq).unwrap();
    assert!(sweep.reduced(Scale { e: 0.0, g: 1.0 }).is_err());
}

/// What is saved for the viewer (basis translations and coefficients) must give the shapes of the
/// normal pipeline, on every grid.
#[test]
fn saved_shapes_equal_the_normal_pipeline() {
    for clamped in [true, false] {
        let model = deck(clamped);
        let (sweep, base) = MaterialSweep::new(&model, 1, 8, 4, &config(), Par::Seq).unwrap();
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
