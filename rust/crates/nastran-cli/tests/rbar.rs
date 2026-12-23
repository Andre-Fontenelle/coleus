//! `RBAR` from the deck to the frequencies. The reference is an `RBE2`, which is the same
//! element when all six independent components are at one end.

use nastran_core::{CancellationToken, NastranError, SolveConfig};
use nastran_sol103::{Sol103Result, run_sol103_deck};

const SPARSE: usize = 0;
const DENSE: usize = 100_000;

/// A cantilever from GRID 1 to 6 and a beam from GRID 11 to 16 that only `link` holds. The
/// second beam starts 0.2 away in X and 0.1 in Z, and its grids have a rotated CD frame.
fn try_solve(link: &str, dense_threshold: usize) -> Result<Sol103Result, NastranError> {
    let mut bulk = String::from(
        "EIGRL,1,,,8\nMAT1,1,2.+11,,.3,7850.\nPBAR,1,1,1.-4,1.-8,2.-9,1.-9\nSPC1,1,123456,1\n\
         CORD2R,5,,0.,0.,0.,.3,.2,1.\n,1.,.4,0.\nCONM2,90,11,,2.\n,.01,,.02,,,.03\n\
         GRID,50,,.5,9.,0.,,123456\n",
    );
    for i in 0..6 {
        let x = 0.1 * f64::from(i);
        bulk += &format!("GRID,{},,{x:?},0.,0.\nGRID,{},,{:?},0.,.1,5\n", 1 + i, 11 + i, 0.7 + x);
    }
    for i in (1..6).chain(11..16) {
        bulk += &format!("CBAR,{i},1,{i},{},50\n", i + 1);
    }
    let deck = format!("SOL 103\nCEND\nSPC = 1\nMETHOD = 1\nBEGIN BULK\n{bulk}{link}ENDDATA\n");
    let cfg = SolveConfig { dense_threshold, ..SolveConfig::default() };
    let deck = nastran_bdf::parse_bdf_str(&deck, None)?;
    Ok(run_sol103_deck(&deck, &cfg, &CancellationToken::new())?.remove(0).result)
}

#[track_caller]
fn assert_same(link: &str, reference: &str) {
    for path in [DENSE, SPARSE] {
        let (a, b) = (try_solve(link, path).unwrap(), try_solve(reference, path).unwrap());
        assert_eq!(a.n_modes, 8);
        for (a, b) in a.frequencies_hz.iter().zip(&b.frequencies_hz) {
            assert!((a / b - 1.0).abs() < 1e-7 || (a.abs() < 1e-2 && b.abs() < 1e-2), "{link} {a} {b}");
        }
    }
}

#[test]
fn rbar_has_the_frequencies_of_an_rbe2_for_any_split() {
    let rbe2 = "RBE2,901,6,123456,11\n";
    assert_same("RBAR,901,6,11,123456\n", rbe2);
    assert_same("RBAR,901,11,6,,123456\n", rbe2);
    assert_same("RBAR,901,6,11,123456,,,123456,6.5-6\n", rbe2);
    assert_same("RBAR    901     6       11      123456\n", rbe2);
    assert_same("RBAR,901,6,11,123,456\n", rbe2);
    assert_same("RBAR,901,6,11,1235,46\n", rbe2);
    // The other end is dependent, which the first beam then follows.
    assert_same("RBAR,901,6,11,,123456\n", rbe2);
}

#[test]
fn rbar_ties_only_the_dependent_components_it_names() {
    assert_same("RBAR,901,6,11,123456,,,12356\n", "RBE2,901,6,12356,11\n");
    let (hinged, rigid) = (try_solve("RBAR,901,6,11,123456,,,1235\n", DENSE).unwrap(), try_solve("RBAR,901,6,11,123456\n", DENSE).unwrap());
    assert!(hinged.frequencies_hz[0] < 0.5 * rigid.frequencies_hz[0]);
}

#[test]
fn rbar_that_is_not_valid_stops_the_run() {
    for (link, what) in [
        ("RBAR,901,6,11,123\n", "6 independent components"),
        ("RBAR,901,6,11,123,123\n", "every rigid body motion"),
        ("RBAR,901,6,77,123456\n", "undefined GRID 77"),
    ] {
        let e = try_solve(link, DENSE).err().expect(link).to_string();
        assert!(e.contains(what), "{link} {e}");
    }
}

/// MSC Nastran runs decks in which a rigid element or a `CONM2` has the ID of another element
/// (NASA's BSCW, the Pazy wing with a rigid tip, HA144DS). Two of the same kind are an error.
#[test]
fn rigid_elements_and_masses_can_share_an_id_with_another_element() {
    // 1 is a CBAR and 90 a CONM2.
    for id in [1, 90] {
        assert_same(&format!("RBE2,{id},6,123456,11\n"), "RBE2,901,6,123456,11\n");
        assert_same(&format!("RBAR,{id},6,11,123456\n"), "RBAR,901,6,11,123456\n");
        assert_same(&format!("RBE3,{id},,11,123456,1.,123456,6\n"), "RBE3,901,,11,123456,1.,123456,6\n");
    }
    let link = "RBE2,901,6,123456,11\n";
    assert_same(&format!("{link}CONM2,1,16,,3.\n"), &format!("{link}CONM2,91,16,,3.\n"));

    let third = "GRID,60,,2.,0.,0.\n";
    for (cards, id) in [
        (format!("{link}{third}RBAR,901,16,60,123456\n"), 901),
        (format!("{link}CONM2,90,16,,3.\n"), 90),
        (format!("{link}CROD,1,1,1,2\nPROD,2,1,1.-4\n"), 1),
    ] {
        let e = try_solve(&cards, DENSE).err().expect(&cards).to_string();
        assert!(e.contains(&format!("Duplicate element ID {id}")), "{cards} {e}");
    }
}
