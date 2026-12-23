//! On-demand viewer data: what a result keeps of its model, and when it computes.

use std::path::Path;
use std::sync::Arc;

use nastran_core::{CancellationToken, NoProgress, SolveConfig};
use nastran_sol103::viewer::ViewerHandle;
use nastran_sol103::{Sol103Result, SubcaseResult, run_sol103_deck, run_sol103_deck_shared, run_sol103_shared};

fn deck(name: &str) -> nastran_core::DeckRequest {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/decks").join(name);
    nastran_bdf::parse_bdf_file(&path).unwrap()
}

fn solve(name: &str) -> Vec<SubcaseResult> {
    run_sol103_deck_shared(Arc::new(deck(name)), &SolveConfig::default(), &CancellationToken::new(), &NoProgress).unwrap()
}

/// Largest relative difference between summed strain energy and half the generalized stiffness.
fn imbalance(r: &Sol103Result) -> f64 {
    let e = r.strain_energy().unwrap();
    (0..r.n_modes)
        .filter(|&m| !r.is_rigid_body[m])
        .map(|m| (e.totals[m] / (0.5 * r.gen_stiff[m]) - 1.0).abs())
        .fold(0.0, f64::max)
}

#[test]
fn energies_use_the_k6rot_of_their_own_subcase() {
    let mut out = solve("viewer_shells.bdf");
    let [a, b] = [0, 1].map(|i| out[i].result.viewer.clone().unwrap());
    assert!(Arc::ptr_eq(a.source(), b.source()), "subcases must share one model");
    assert!(imbalance(&out[0].result) < 1e-9 && imbalance(&out[1].result) < 1e-9);
    // With the other subcase's value the balance is visibly off.
    out[1].result.viewer = Some(ViewerHandle::new(b.source().clone(), *a.params()));
    assert!(imbalance(&out[1].result) > 1e-3);
}

#[test]
fn concurrent_requests_share_one_computation() {
    let r = &solve("viewer_solids.bdf")[0].result;
    assert!(r.strain_energy_if_ready().is_none());
    let all: Vec<_> = std::thread::scope(|s| {
        let t: Vec<_> = (0..8).map(|_| s.spawn(|| r.strain_energy().unwrap())).collect();
        t.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(all.iter().all(|e| Arc::ptr_eq(e, &all[0])));
}

#[test]
fn single_model_runs_keep_the_model_and_borrowed_ones_do_not() {
    let d = deck("viewer_lines.bdf");
    let sc = &d.subcases[0];
    let model = Arc::new(nastran_bdf::materialize_subcase_model(&d, sc));
    let cfg = SolveConfig::default();
    let r = run_sol103_shared(model.clone(), &cfg, &CancellationToken::new(), &NoProgress).unwrap();
    assert!(imbalance(&r) < 1e-9);
    assert_eq!(r.viewer_data().unwrap().elem_ids.len(), 20);
    let borrowed = run_sol103_deck(&d, &cfg, &CancellationToken::new()).unwrap();
    assert!(borrowed[0].result.viewer_data().is_err() && borrowed[0].result.strain_energy().is_err());
}
