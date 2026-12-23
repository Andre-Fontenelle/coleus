//! `PCOMP` transverse shear and the bending modes of `CQUAD4`, against MSC Nastran.

use nastran_core::{CancellationToken, SolveConfig};
use nastran_sol103::run_sol103_deck;

fn frequencies(bulk: &str) -> Vec<f64> {
    let deck = format!("SOL 103\nCEND\nMETHOD = 1\nBEGIN BULK\nEIGRL,1,,,4\n{bulk}ENDDATA\n");
    let deck = nastran_bdf::parse_bdf_str(&deck, None).unwrap();
    run_sol103_deck(&deck, &SolveConfig::default(), &CancellationToken::new()).unwrap()[0].result.frequencies_hz.clone()
}

/// Cantilever 0.5 x 0.25 of 4 x 2 `CQUAD4`. `theta` turns the laminate axes from element x, and
/// `turned` numbers each element from its second grid, which turns its axes by 90 degrees.
fn plate(plies: &str, theta: f64, turned: bool) -> Vec<f64> {
    let mut bulk = format!("MAT1,1,120000.,,.5,7850.\nMAT1,2,2200000.,,.5,7850.\nPCOMP,1\n{plies}");
    let g = |i: usize, j: usize| 1 + i + 5 * j;
    for j in 0..3 {
        for i in 0..5 {
            let ps = if i == 0 { ",,123456" } else { "" };
            bulk += &format!("GRID,{},,{:?},{:?},0.{ps}\n", g(i, j), 0.125 * i as f64, 0.125 * j as f64);
        }
    }
    for j in 0..2 {
        for i in 0..4 {
            let mut c = [g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)];
            c.rotate_left(turned as usize);
            bulk += &format!("CQUAD4,{},1,{},{},{},{},{:?}\n", 1 + i + 4 * j, c[0], c[1], c[2], c[3], theta);
        }
    }
    frequencies(&bulk)
}

const PLIES: &str = ",2,1.2,30.6,NO,1,.5,45.,NO\n,1,2.,50.4,NO\n";

/// Thick, unsymmetric plies with moduli 18 times apart. Adding up the shear stiffness of the plies
/// puts mode 2 at 2.5158, and without linear curvature mode 1 comes out at 0.7924.
///
/// MSC Nastran 2021.3 output: `NastranCompositePlate.f06` of the Engineering Sketch Pad.
#[test]
fn thick_unsymmetric_laminate_matches_msc() {
    let msc = [0.7609935, 1.439918, 2.671895, 2.768722];
    let got = plate(PLIES, 0.0, false);
    for (g, m) in got.iter().zip(msc) {
        assert!((g / m - 1.0).abs() < 3e-4, "{got:?}, MSC {msc:?}");
    }
}

/// The laminate axes decide the stiffness, not the element axes.
#[test]
fn laminate_does_not_depend_on_element_numbering() {
    let ortho = "MAT8,3,1.4+6,9.+4,.3,5.+4,5.+4,3.+4,7850.\n";
    let plies = format!(",3,.02,20.,NO,2,.05,0.,NO\n,3,.03,70.,NO\n{ortho}");
    let (a, b) = (plate(&plies, 25.0, false), plate(&plies, 25.0 - 90.0, true));
    for (x, y) in a.iter().zip(&b) {
        assert!((x / y - 1.0).abs() < 1e-8, "{a:?} and {b:?}");
    }
}
