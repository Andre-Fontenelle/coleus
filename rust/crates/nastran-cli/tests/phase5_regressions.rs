//! Phase 5 regressions found while building the 1M-DOF benchmark meshes.

use nastran_core::{CQuad4, CancellationToken, Mat1, Model, PShell, ShellOrient, SolveConfig};
use nastran_sol103::run_sol103;

/// Clamped `n x n` lumped-mass `CQUAD4` plate in the plane spanned by Basic X and
/// `(0, cos rot, sin rot)`.
fn rotated_plate(n: usize, rot_deg: f64) -> Model {
    let r = rot_deg.to_radians();
    let mut m = Model::default();
    let id = |i: usize, k: usize| (1 + i + k * (n + 1)) as u32;
    for k in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f64 / n as f64, k as f64 / n as f64);
            m.grids.push(id(i, k), [u, v * r.cos(), v * r.sin()], 0, 0, &[]);
        }
    }
    m.materials.insert(1, Mat1 { mid: 1, e: 2.1e11, nu: 0.3, rho: 7850.0, ..Default::default() });
    m.pshells.insert(1, PShell::isotropic(1, 1, 0.002));
    let mut eid = 1;
    for k in 0..n {
        for i in 0..n {
            let g = [id(i, k), id(i + 1, k), id(i + 1, k + 1), id(i, k + 1)];
            m.cquad4s.push(CQuad4 { eid, pid: 1, g, orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() });
            eid += 1;
        }
    }
    for i in 0..=n {
        m.spcs.push((id(i, 0), vec![1, 2, 3, 4, 5, 6]));
    }
    m.eigrl.nd = Some(4);
    m
}

/// Before the fix, the lumped shell mass went through the warping rigid-offset link, so a
/// flat plate outside the Basic XY plane got ~1e-37 round-off "mass" on its rotational
/// DOFs: the dense path returned 0 Hz modes (Sturm MISMATCH) and the sparse path returned
/// 0 modes. Frequencies must be invariant under rigid rotation of the model.
#[test]
fn lumped_shell_frequencies_invariant_under_rotation_dense_and_sparse() {
    for dense_threshold in [500usize, 0] {
        let cfg = SolveConfig { dense_threshold, ..SolveConfig::default() };
        let solve = |rot: f64| run_sol103(&rotated_plate(6, rot), &cfg, &CancellationToken::new()).unwrap();
        let flat = solve(0.0);
        assert_eq!(flat.n_modes, 4);
        for rot in [1.0, 30.0, 90.0, 180.0] {
            let r = solve(rot);
            assert_eq!(r.n_modes, 4, "rot={rot} dense_threshold={dense_threshold}");
            assert_eq!(r.sturm_status, flat.sturm_status, "rot={rot}: {}", r.sturm_detail);
            for (a, b) in r.frequencies_hz.iter().zip(&flat.frequencies_hz) {
                assert!((a - b).abs() <= 1e-8 * b, "rot={rot} dense_threshold={dense_threshold}: {a} vs {b}");
            }
        }
    }
}
