//! Split sparse direct solver traits (`SpdFactor` vs. `IndefiniteFactor`) and
//! `MemoryBudgetGuard` per RUST_SOL103_IMPLEMENTATION_PLAN.md.

use faer::MatMut;
use nastran_core::{Inertia, NastranError, SturmStatus};

/// Symbolic pre-allocation memory estimate for a sparse factorization.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MemoryBudgetEstimate {
    /// Bytes needed to store numeric factor values `L` (`len_val * size_of::<f64>()`).
    pub factor_values_bytes: usize,
    /// Bytes needed for numeric factorization workspace (`MemBuffer` scratch).
    pub numeric_scratch_bytes: usize,
    /// Bytes retained by the symbolic structure itself.
    pub symbolic_bytes: usize,
    /// Total factor + workspace peak bytes (`factor_values_bytes + numeric_scratch_bytes`).
    pub factor_plus_workspace_bytes: usize,
}

impl MemoryBudgetEstimate {
    /// Check estimated factor+workspace peak against an optional memory limit.
    pub fn check_budget(
        &self,
        module: &'static str,
        limit_bytes: Option<usize>,
    ) -> Result<(), NastranError> {
        if let Some(limit) = limit_bytes
            && self.factor_plus_workspace_bytes > limit
        {
            return Err(NastranError::MemoryBudgetExceeded {
                module,
                estimated_bytes: self.factor_plus_workspace_bytes,
                limit_bytes: limit,
                detail: format!(
                    "factor={:.2} MiB + workspace={:.2} MiB",
                    self.factor_values_bytes as f64 / (1024.0 * 1024.0),
                    self.numeric_scratch_bytes as f64 / (1024.0 * 1024.0),
                ),
            });
        }
        Ok(())
    }
}

/// Phase 1 core sparse direct solver contract for symmetric positive-definite matrices
/// ($K_\sigma$ below $\lambda_{\min}$ and SPD $K_{ll}$ in `RBMG2`).
///
/// A successful `SpdFactor` proves exact Sylvester inertia `(nrows, 0, 0)`.
pub trait SpdFactor: Send + Sync {
    /// Matrix dimension.
    fn nrows(&self) -> usize;

    /// Number of stored numeric entries in factor $L$.
    fn nnz_factor(&self) -> usize;

    /// Symbolic pre-allocation memory budget estimate.
    fn memory_estimate(&self) -> MemoryBudgetEstimate;

    /// Solve $A X = B$ in-place for one or more right-hand sides.
    fn solve_in_place(&self, rhs: MatMut<'_, f64>) -> Result<(), NastranError>;

    /// Exact Sylvester inertia proven by Cholesky success: `(n, 0, 0)`.
    #[inline]
    fn inertia(&self) -> Inertia {
        Inertia {
            pos: self.nrows(),
            neg: 0,
            zero: 0,
        }
    }
}

/// Phase 2 sparse direct solver contract for symmetric indefinite matrices
/// (interior shifts $\sigma > \lambda_1$, `V1 > 0` bands, indefinite $K_{ll}$,
/// and full `VERIFIED` multi-shift Sturm certification).
pub trait IndefiniteFactor: Send + Sync {
    /// Matrix dimension.
    fn nrows(&self) -> usize;

    /// Number of stored numeric entries in factor $L$.
    fn nnz_factor(&self) -> usize;

    /// Solve $A X = B$ in-place for one or more right-hand sides.
    fn solve_in_place(&self, rhs: MatMut<'_, f64>) -> Result<(), NastranError>;

    /// Exact Sylvester inertia `(n_pos, n_neg, n_zero)`.
    ///
    /// **Safety invariant:** MUST return `None` whenever any pivot was perturbed,
    /// regularized (e.g., MKL `iparm(14) > 0`), or delayed without exact inertia tracking.
    fn inertia(&self) -> Option<Inertia>;

    /// Certification status implied by this factor for a Sturm endpoint.
    #[inline]
    fn sturm_endpoint_status(&self) -> SturmStatus {
        if self.inertia().is_some() {
            SturmStatus::Verified
        } else {
            SturmStatus::Uncertified
        }
    }
}

/// Fault-injection mock implementations enabled exclusively under the
/// `fault-injection` Cargo feature for testing Sturm certification and
/// perturbed-pivot downgrading invariants.
#[cfg(feature = "fault-injection")]
pub mod fault_injection {
    use super::*;

    /// Deterministic mock `IndefiniteFactor` simulating clean vs. perturbed-pivot
    /// (e.g., MKL `iparm(14) > 0`) factorizations.
    #[derive(Clone, Debug)]
    pub struct MockIndefiniteFactor {
        pub nrows: usize,
        pub reported_inertia: Inertia,
        pub perturbed_pivots: usize,
    }

    impl IndefiniteFactor for MockIndefiniteFactor {
        fn nrows(&self) -> usize {
            self.nrows
        }

        fn nnz_factor(&self) -> usize {
            self.nrows
        }

        fn solve_in_place(&self, _rhs: MatMut<'_, f64>) -> Result<(), NastranError> {
            Ok(())
        }

        fn inertia(&self) -> Option<Inertia> {
            if self.perturbed_pivots > 0 {
                None
            } else {
                Some(self.reported_inertia)
            }
        }
    }

    /// Evaluate combined Sturm interval status from lower and upper endpoint factors.
    pub fn evaluate_sturm_interval_status(
        lower_certified_spd: bool,
        upper_factor: Option<&dyn IndefiniteFactor>,
    ) -> SturmStatus {
        match (lower_certified_spd, upper_factor) {
            (true, Some(u)) if u.inertia().is_some() => SturmStatus::Verified,
            (true, Some(_)) => SturmStatus::Uncertified,
            (true, None) => SturmStatus::LowerCertified,
            (false, _) => SturmStatus::Uncertified,
        }
    }
}

/// Threads for a sparse factorization. Its blocks are too small to share between more: the
/// time to start and join the threads then exceeds the time saved.
pub(crate) fn factor_par(par: faer::Par) -> faer::Par {
    match par.degree() {
        0 | 1 => faer::Par::Seq,
        n => faer::Par::rayon(n.min(4)),
    }
}
