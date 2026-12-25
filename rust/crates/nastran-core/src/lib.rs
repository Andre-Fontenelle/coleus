//! Core data structures, typed DOF set indices, USET bitflags, `CORD2x` transforms,
//! `DiagnosticRecorder`, and error types for the NASTRAN SOL 103 Rust core solver.

pub mod coord;
pub mod dense;
pub mod diagnostic;
pub mod model;
pub mod rigid;
pub mod uset;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use bitflags::bitflags;
use thiserror::Error;

pub use coord::{CoordCard, CoordKind, CoordSingularityFallback, CoordTable, EYE3, ResolvedCoord};
pub use diagnostic::DiagnosticRecorder;
pub use model::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CSolid, CTria3, Conm2, CornerThickness,
    DOF_LABELS, DeckRequest, Derived, EigrlCard, GridTable, Mat1, Mat2, Mat8, Mat9, Model, ModelParams, MpcEquation, MpcTerm, NormMethod,
    Orient, PBar, PBeam, PBush, PComp, PElas, PRod, PShell, PSolid, Ply, Rbar, Rbe2, Rbe3, Rbe3Group,
    ShellOrient, SolidKind, SubcaseSpec,
};
pub use rigid::{check_rigid_ids, expand_rigid_elements, model_with_rigid_mpcs};
pub use uset::{ResolvedGeometry, USetTable, build_geometry_and_uset};

macro_rules! define_set_index {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
        #[repr(transparent)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn new(idx: u32) -> Self {
                Self(idx)
            }

            #[inline]
            pub const fn as_usize(self) -> usize {
                self.0 as usize
            }

            #[inline]
            pub const fn as_u32(self) -> u32 {
                self.0
            }
        }
    };
}

define_set_index!(/// Global g-set DOF index (built from USET, supporting 6-DOF GRIDs and 1-DOF SPOINTs).
GIdx);
define_set_index!(/// Independent n-set DOF index (after MPC elimination: n = g - m).
NIdx);
define_set_index!(/// Free f-set DOF index (after SPC elimination: f = n - s).
FIdx);
define_set_index!(/// Analysis a-set DOF index (after Guyan/OMIT condensation: a = f - o).
AIdx);
define_set_index!(/// Leftover l-set DOF index (after SUPORT partition: l = a - r).
LIdx);
define_set_index!(/// Reference r-set DOF index (SUPORT rigid-body reference DOFs).
RIdx);
define_set_index!(/// Dependent m-set DOF index (MPC/RBE dependent DOFs).
MIdx);
define_set_index!(/// Constrained s-set DOF index (SPC + AUTOSPC DOFs).
SIdx);
define_set_index!(/// Omitted o-set DOF index (OMIT/Guyan DOFs).
OIdx);

bitflags! {
    /// NASTRAN USET bitmask classifying every g-set DOF into mutually exclusive
    /// base sets (`M`, `SB`, `SG`, `O`, `R`, `L`) and their standard unions.
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default)]
    pub struct USetMask: u16 {
        /// Dependent MPC / RBE2 / RBAR / RBE3 DOF.
        const M  = 1 << 0;
        /// User-specified SPC / SPC1 / GRID PS single-point constraint.
        const SB = 1 << 1;
        /// AUTOSPC (GPSP) singularity constraint.
        const SG = 1 << 2;
        /// Omitted (OMIT / OMIT1) Guyan condensation DOF.
        const O  = 1 << 3;
        /// Reference (SUPORT) rigid-body DOF.
        const R  = 1 << 4;
        /// Leftover structural analysis DOF.
        const L  = 1 << 5;
        /// Scalar point (`SPOINT`) marker bit (1-DOF scalar vs 6-DOF GRID).
        const SPOINT = 1 << 8;

        /// All single-point constraints (`s = sb U sg`).
        const S = Self::SB.bits() | Self::SG.bits();
        /// Analysis set (`a = l U r`).
        const A = Self::L.bits() | Self::R.bits();
        /// Free set (`f = a U o`).
        const F = Self::A.bits() | Self::O.bits();
        /// Independent set (`n = f U s`).
        const N = Self::F.bits() | Self::S.bits();
        /// Global set (`g = n U m`).
        const G = Self::N.bits() | Self::M.bits();
    }
}

/// Execution profile controlling intermediate matrix retention vs. drop-as-you-go memory.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum SolveMode {
    /// Drop-as-you-go ownership targeting up to 1M+ DOFs on 16–32 GB RAM.
    #[default]
    Production,
    /// Retains requested intermediate blocks for educational inspection (<= ~20k DOFs).
    Diagnostic,
}

/// Certification status of Sturm-sequence eigenvalue counting.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SturmStatus {
    /// Both lower and upper endpoints certified by `SpdFactor` or an unperturbed
    /// delayed-pivot `IndefiniteFactor`.
    Verified,
    /// Lower endpoint certified (`nu(sigma_low) == 0` via Cholesky), upper endpoint
    /// uncertified (Phase 1 sparse path for `n_a > dense_threshold`).
    LowerCertified,
    /// Uncertified (pivot perturbed/regularized, probe budget exhausted, or skipped).
    Uncertified,
}

impl SturmStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "VERIFIED",
            Self::LowerCertified => "LOWER_CERTIFIED",
            Self::Uncertified => "UNCERTIFIED",
        }
    }
}

/// Sylvester inertia `(n_pos, n_neg, n_zero)` of a symmetric matrix.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Inertia {
    pub pos: usize,
    pub neg: usize,
    pub zero: usize,
}

impl Inertia {
    #[inline]
    pub const fn total(self) -> usize {
        self.pos + self.neg + self.zero
    }
}

/// Cooperative cancellation token checked at solver phase boundaries.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// One phase-boundary progress report emitted by the SOL 103 orchestrator.
///
/// Events are emitted only *between* numeric kernels: an individual factorization,
/// `SpMV` batch or Lanczos block step is atomic and never reports or cancels midway.
/// The sparse Step 8, which takes most of the time of a large model, reports before each
/// factorization and after each block step (see [`ReadProgress`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressEvent {
    /// DMAP step number `1..=12` (`0` for run-level events such as subcase start).
    pub step: u8,
    /// Short phase name (`"GP1/GP4"`, `"EMG/EMA"`, `"READ"`, ...).
    pub phase: &'static str,
    /// Free-form detail (subcase id, set sizes, ...).
    pub detail: String,
    /// Coarse completed fraction of the whole run in `[0, 1]`.
    pub fraction: f64,
}

/// What the sparse Step 8 is about to do.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReadActivity {
    /// Factorization number `number`: the longest time without a report. With `check` it is for the
    /// Sturm count, which tells whether modes are missing.
    Factorizing { number: usize, check: bool },
    /// Block Lanczos at shift number `shift`, after `iteration` block steps.
    Searching { shift: usize, iteration: usize },
    /// Combining the modes of all shifts, and comparing them with the Sturm count.
    Checking,
}

/// State of the sparse Step 8. The modes are provisional until the Sturm count was checked.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReadProgress {
    pub activity: ReadActivity,
    /// Converged modes in the wanted range. Never decreases, and never exceeds `wanted`.
    pub found: usize,
    /// `None` while the number of modes in the wanted range is not known.
    pub wanted: Option<usize>,
}

impl std::fmt::Display for ReadProgress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.wanted {
            Some(wanted) => write!(f, "{} of {wanted} modes found, ", self.found)?,
            None => write!(f, "{} modes found, ", self.found)?,
        }
        match self.activity {
            ReadActivity::Factorizing { number, check: false } => write!(f, "factorization {number}"),
            ReadActivity::Factorizing { number, check: true } => {
                write!(f, "checking that none is missing, factorization {number}")
            }
            ReadActivity::Searching { shift, iteration } => write!(f, "shift {shift}, iteration {iteration}"),
            ReadActivity::Checking => write!(f, "checking that none is missing"),
        }
    }
}

/// Receiver of phase-boundary [`ProgressEvent`]s. Must be cheap and non-blocking:
/// it is called from solver worker threads.
pub trait ProgressSink: Sync {
    fn report(&self, event: ProgressEvent);
}

/// A [`ProgressSink`] that discards every event.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoProgress;

impl ProgressSink for NoProgress {
    #[inline]
    fn report(&self, _event: ProgressEvent) {}
}

impl<F: Fn(ProgressEvent) + Sync> ProgressSink for F {
    #[inline]
    fn report(&self, event: ProgressEvent) {
        self(event)
    }
}

/// Reproducibility, memory, and threading controls for a single SOL 103 solve.
#[derive(Clone, Debug)]
pub struct SolveConfig {
    pub mode: SolveMode,
    /// Worker thread count for the scoped `rayon` pool (`None` => all logical processors).
    pub num_threads: Option<usize>,
    /// Deterministic PRNG seed for Lanczos starting blocks (default `103`).
    pub seed: u64,
    /// Hard limit in bytes for the estimated size of a factorization and its workspace (`None` => no
    /// limit). It does not include the basis of the mode search.
    pub memory_budget_bytes: Option<usize>,
    /// Fail instead of falling back to Basic frame on `CORD2C`/`CORD2S` axis/pole.
    pub strict_coord_singularity: bool,
    /// Threshold `n_a <= dense_threshold` for dense `faer` eigensolver fallback (default `500`).
    /// Set to `0` to force the sparse `SpdFactor` / `IndefiniteFactor` + Multi-Shift Block Lanczos path.
    pub dense_threshold: usize,
    /// Production-mode cutoff on `n_o * n_a` during Guyan static condensation (`SMP1`).
    pub smp_max_no_na: usize,
    /// Hard cap on sparse Sturm/shift factorizations during Step 8 (default `24`).
    pub max_sturm_probes: usize,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            mode: SolveMode::Production,
            num_threads: None,
            seed: 103,
            memory_budget_bytes: None,
            strict_coord_singularity: false,
            dense_threshold: 500,
            smp_max_no_na: 50_000_000,
            max_sturm_probes: 24,
        }
    }
}

/// Standard NASTRAN-compatible fatal and operational errors.
#[derive(Debug, Error)]
pub enum NastranError {
    #[error("USER FATAL MESSAGE {code} ({module}): {message}")]
    Fatal {
        code: u32,
        module: &'static str,
        message: String,
    },

    #[error("MEMORY BUDGET EXCEEDED ({module}): estimated {estimated_bytes} B > limit {limit_bytes} B ({detail})")]
    MemoryBudgetExceeded {
        module: &'static str,
        estimated_bytes: usize,
        limit_bytes: usize,
        detail: String,
    },

    #[error("SOLVE CANCELLED")]
    Cancelled,

    #[error("NOT IMPLEMENTED: {0}")]
    NotImplemented(&'static str),
}

impl NastranError {
    /// `USER FATAL MESSAGE 9137 (READ)` — massless mechanism / singular pencil.
    pub fn fatal_9137(message: impl Into<String>) -> Self {
        Self::Fatal {
            code: 9137,
            module: "READ",
            message: message.into(),
        }
    }

    /// `USER FATAL MESSAGE 2101` — conflicting set assignment / invalid model.
    pub fn fatal_2101(module: &'static str, message: impl Into<String>) -> Self {
        Self::Fatal {
            code: 2101,
            module,
            message: message.into(),
        }
    }

    /// Generic module-tagged fatal (`GPSP/AUTOSPC`, `SMP1`, `RBMG2`, `READ`, `GPWG`, etc.).
    pub fn fatal_module(module: &'static str, message: impl Into<String>) -> Self {
        Self::Fatal {
            code: 2101,
            module,
            message: message.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uset_unions_match_nastran_hierarchy() {
        assert_eq!(USetMask::S, USetMask::SB | USetMask::SG);
        assert_eq!(USetMask::A, USetMask::L | USetMask::R);
        assert_eq!(USetMask::F, USetMask::A | USetMask::O);
        assert_eq!(USetMask::N, USetMask::F | USetMask::S);
        assert_eq!(USetMask::G, USetMask::N | USetMask::M);
        assert!(!USetMask::G.contains(USetMask::SPOINT));
    }

    #[test]
    fn fatal_message_formatting_preserves_nastran_prefixes() {
        let err = NastranError::fatal_9137("massless mechanism detected");
        assert!(err.to_string().starts_with("USER FATAL MESSAGE 9137 (READ):"));
    }

    #[test]
    fn cancellation_token_transitions_cleanly() {
        let tok = CancellationToken::new();
        assert!(!tok.is_cancelled());
        tok.cancel();
        assert!(tok.is_cancelled());
    }
}
