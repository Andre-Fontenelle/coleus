//! Regression tests for bugs confirmed in `RUST_SOL103_ADVERSARIAL_REVIEW.md` that are only
//! observable at the linear-algebra level. Deck-level findings are covered in
//! `crates/nastran-cli/tests/audit_regressions.rs`.

use faer::{Mat, Par, Side};
use nastran_linalg::{IndefiniteFactor, MultifrontalLdlt, MultifrontalSymbolic, OrderingKind, SymCsc};

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// AUDIT FINDING 20 (Medium): an incomplete indefinite factor still solved "successfully".
///
/// - Source: `RUST_SOL103_ADVERSARIAL_REVIEW.md`, finding 20. Triage: true bug (latent).
/// - Location: root-supernode pivoting in `multifrontal_ldlt.rs` (about line 805).
/// - Defect: at the root, delayed columns were re-opened only if the *last* candidate was
///   also delayed. If it was accepted, the loop ended and the earlier delayed columns were
///   never eliminated.
/// - Consequence: `solve_in_place` returned `Ok` with a wrong solution. Inertia was
///   correctly withheld and in-tree callers check it, so no wrong mode count was seen, but
///   each such factor wasted a Sturm probe.
/// - Evidence: in triage, 625 of 3000 matrices built like these had a large residual.
/// - Expected: every factor eliminates all columns, so each solve is backward stable and
///   each nonsingular matrix gets a certified inertia equal to the dense eigenvalue signs.
///   A few of the random matrices are singular; those may stay uncertified.
#[test]
fn audit_20_indefinite_factor_eliminates_every_root_column() {
    let mut r = XorShift(12345);
    let (mut bad_solve, mut uncertified, mut worst) = (0usize, 0usize, 0.0f64);
    let total = 1000;
    for t in 0..total {
        let n = 5 + (r.next() * 40.0) as usize;
        let scale = if t % 2 == 0 { 0.0 } else { 1e-3 };
        let mut trip: Vec<(u32, u32, f64)> = Vec::new();
        let mut d = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            let v = if r.next() < 0.6 { 0.0 } else { scale * (r.next() - 0.5) };
            trip.push((j as u32, j as u32, v));
            d[(j, j)] = v;
            for i in j + 1..n {
                if r.next() < 0.25 || i == j + 1 {
                    let v = (r.next() - 0.5) * 10f64.powf(4.0 * r.next() - 2.0);
                    trip.push((i as u32, j as u32, v));
                    d[(i, j)] = v;
                    d[(j, i)] = v;
                }
            }
        }
        let a = SymCsc::<u32>::from_triplets(n, &trip, false);
        let sym = MultifrontalSymbolic::analyze(&a, OrderingKind::Amd).unwrap();
        let fac = MultifrontalLdlt::factorize(&sym, &a, Par::Seq, None).unwrap();
        let eigs = d.self_adjoint_eigenvalues(Side::Lower).unwrap();
        let max_abs = eigs.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let singular = eigs.iter().any(|e| e.abs() <= 1e-13 * max_abs);
        match fac.inertia() {
            Some(i) => {
                let neg = eigs.iter().filter(|&&e| e < 0.0).count();
                assert!(singular || (i.total(), i.neg) == (n, neg), "matrix {t}: {i:?}, {neg}");
            }
            None if singular => {}
            None => uncertified += 1,
        }
        let x0 = Mat::<f64>::from_fn(n, 1, |_, _| r.next() - 0.5);
        let b = &d * &x0;
        let mut x = b.clone();
        fac.solve_in_place(x.as_mut()).unwrap();
        // Normwise backward error: independent of the conditioning of the random matrix.
        let err = (&d * &x - &b).norm_l2() / (d.norm_l2() * x.norm_l2() + b.norm_l2());
        worst = worst.max(err);
        if err > 1e-9 {
            bad_solve += 1;
        }
    }
    assert_eq!(
        (bad_solve, uncertified),
        (0, 0),
        "(bad solves, uncertified) of {total}; worst backward error {worst:.2e}"
    );
}

/// Companion to finding 20: a factor that cannot be completed must be an error, not a hang
/// or an `Ok` with a wrong solution.
#[test]
fn audit_20_non_finite_matrix_is_an_error() {
    let trip = [(0u32, 0u32, f64::NAN), (1, 0, 1.0), (1, 1, 2.0), (2, 1, 1.0), (2, 2, 3.0)];
    let a = SymCsc::<u32>::from_triplets(3, &trip, false);
    let sym = MultifrontalSymbolic::analyze(&a, OrderingKind::Amd).unwrap();
    if let Ok(fac) = MultifrontalLdlt::factorize(&sym, &a, Par::Seq, None) {
        assert!(fac.inertia().is_none());
        assert!(fac.solve_in_place(Mat::<f64>::full(3, 1, 1.0).as_mut()).is_err());
    }
}
