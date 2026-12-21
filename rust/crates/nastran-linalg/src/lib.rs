//! Sparse linear algebra, batched deterministic `EMA`, sparse `MCE1`/`MCE2`,
//! structural node-compressed orderings, split `SpdFactor`/`IndefiniteFactor` traits,
//! dense `faer` Step 8 path, and Thick-Restart Block Lanczos (`REIGL`).

pub mod assembly;
pub mod dense_solvers;
pub mod factor;
pub mod faer_spd;
pub mod lanczos;
pub mod mce;
pub mod multi_shift;
pub mod multifrontal_ldlt;
pub mod ordering;
pub mod plugin_abi;
pub mod rect_csc;
pub mod sym_csc;

pub use assembly::{ElemEval, assemble_batched_ema};
pub use dense_solvers::{
    ReadOutput, build_rigid_body_basis, dense_generalized_eigh_spd, dense_step8_solve,
    dense_sturm_count_lblt, dense_sym_solve, equilibrated_eigh, freq_to_eig_bound,
    symmetrize_dense,
};
pub use factor::{IndefiniteFactor, MemoryBudgetEstimate, SpdFactor};
pub use faer_spd::{
    FaerIndexMode, FaerRegLdlt, FaerSpdCholesky, FaerSymbolic, IndefiniteProbeResult,
    SymbolicStats, backward_error, probe_faer_indefinite,
};
pub use lanczos::{
    MassStructure, analyze_mass_structure, default_core_ordering, sparse_step8_lanczos,
};
pub use mce::{SparseMceResult, sparse_mce_eliminate};
pub use multi_shift::{IndefiniteBackend, sparse_step8_multi_shift_lanczos};
pub use multifrontal_ldlt::{
    DUFF_REID_THRESHOLD, MultifrontalLdlt, MultifrontalSymbolic,
};
pub use ordering::{CompressedGraph, OrderingKind, Permutation, compress_supervariables};
pub use plugin_abi::{
    DynamicIndefiniteFactor, DynamicIndefinitePlugin, NASTRAN_INDEF_ABI_VERSION,
    NastranIndefPluginV1,
};
pub use rect_csc::{
    Csc, UnionSymPattern, count_connected_components, extract_dense_principal_block,
    partition_sym_csc, sym_csc_from_dense, sym_csc_to_dense,
};
pub use sym_csc::SymCsc;

#[cfg(test)]
mod tests {
    use faer::{Mat, Par};

    use super::*;

    /// Build a small 3D brick-like SPD block matrix with 3 DOFs per node.
    fn make_block3_spd(nx: usize, ny: usize, nz: usize) -> SymCsc<u32> {
        let n_nodes = nx * ny * nz;
        let n = n_nodes * 3;
        let mut triplets = Vec::new();
        let node_id = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = node_id(x, y, z);
                    for a in 0..3 {
                        for b in 0..=a {
                            let val = if a == b { 12.0 } else { 0.5 };
                            triplets.push(((3 * u + a) as u32, (3 * u + b) as u32, val));
                        }
                    }
                    for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                        if x + dx < nx && y + dy < ny && z + dz < nz {
                            let v = node_id(x + dx, y + dy, z + dz);
                            for a in 0..3 {
                                for b in 0..3 {
                                    let val = if a == b { -1.5 } else { -0.1 };
                                    triplets.push(((3 * v + a) as u32, (3 * u + b) as u32, val));
                                }
                            }
                        }
                    }
                }
            }
        }
        SymCsc::from_triplets(n, &triplets, false)
    }

    #[test]
    fn node_compression_recovers_exact_3dof_blocks() {
        let a = make_block3_spd(4, 4, 4);
        let (xadj, adjncy) = a.to_undirected_adjacency();
        let cg = compress_supervariables(a.nrows, &xadj, &adjncy);
        assert_eq!(a.nrows, 64 * 3);
        assert_eq!(cg.n_nodes, 64);
        assert!(cg.vwgt.iter().all(|&w| w == 3));
    }

    #[test]
    fn faer_spd_solves_7_and_8_rhs_under_all_orderings() {
        let a = make_block3_spd(5, 5, 5);
        let a_norm = a.frobenius_norm();
        let mut orderings = vec![
            OrderingKind::Amd,
            OrderingKind::NodeCompressedNestedDissection,
            OrderingKind::Identity,
        ];
        #[cfg(feature = "metis")]
        orderings.push(OrderingKind::NodeCompressedMetis);

        for ord in orderings {
            let sym = FaerSymbolic::analyze(&a, ord).expect("symbolic analysis");
            assert_eq!(sym.stats.index_mode, FaerIndexMode::U32);
            let fac = FaerSpdCholesky::factorize(sym, &a, Par::Seq, None).expect("factorize");
            for nrhs in [7usize, 8usize] {
                let b = Mat::from_fn(a.nrows, nrhs, |r, c| {
                    ((r * 17 + c * 31 + 1) as f64).sin()
                });
                let mut x = b.clone();
                fac.solve_in_place(x.as_mut()).expect("solve");
                let err = backward_error(&a, a_norm, x.as_ref(), b.as_ref());
                assert!(
                    err < 1e-13,
                    "ordering {} nrhs {} backward error too large: {:e}",
                    ord.as_str(),
                    nrhs,
                    err
                );
            }
        }
    }

    #[test]
    fn memory_budget_guard_rejects_oversized_factor() {
        let a = make_block3_spd(5, 5, 5);
        let sym = FaerSymbolic::analyze(&a, OrderingKind::Amd).unwrap();
        let err = FaerSpdCholesky::factorize(sym, &a, Par::Seq, Some(16))
            .err()
            .expect("must reject tiny 16-byte budget");
        assert!(matches!(err, nastran_core::NastranError::MemoryBudgetExceeded { .. }));
    }

    #[test]
    fn dense_sturm_count_lblt_matches_exact_eigenvalues() {
        let a = make_block3_spd(3, 3, 3);
        let k_dense = sym_csc_to_dense(&a);
        let n = a.nrows;
        let m_dense = Mat::<f64>::identity(n, n);
        let eig = k_dense.self_adjoint_eigen(faer::Side::Lower).unwrap();
        let s = eig.S().column_vector();
        // Pick a genuine spectral gap (skipping symmetric cubic degeneracies)
        let k_gap = (5..n - 1)
            .find(|&k| s[k + 1] - s[k] > 1e-3)
            .expect("spectral gap");
        let sigma = 0.5 * (s[k_gap] + s[k_gap + 1]);
        let count = dense_sturm_count_lblt(k_dense.as_ref(), m_dense.as_ref(), sigma);
        assert_eq!(count, k_gap + 1);
    }

    #[cfg(feature = "fault-injection")]
    #[test]
    fn perturbed_indefinite_pivots_downgrade_sturm_to_uncertified() {
        use factor::fault_injection::{MockIndefiniteFactor, evaluate_sturm_interval_status};
        use nastran_core::{Inertia, SturmStatus};

        let clean = MockIndefiniteFactor {
            nrows: 100,
            reported_inertia: Inertia { pos: 90, neg: 10, zero: 0 },
            perturbed_pivots: 0,
        };
        let perturbed = MockIndefiniteFactor {
            nrows: 100,
            reported_inertia: Inertia { pos: 90, neg: 10, zero: 0 },
            perturbed_pivots: 1,
        };

        assert_eq!(clean.inertia(), Some(Inertia { pos: 90, neg: 10, zero: 0 }));
        assert_eq!(perturbed.inertia(), None);
        assert_eq!(evaluate_sturm_interval_status(true, Some(&clean)), SturmStatus::Verified);
        assert_eq!(evaluate_sturm_interval_status(true, Some(&perturbed)), SturmStatus::Uncertified);
        assert_eq!(evaluate_sturm_interval_status(true, None), SturmStatus::LowerCertified);
        assert_eq!(evaluate_sturm_interval_status(false, Some(&clean)), SturmStatus::Uncertified);
    }
}
