//! Phase 2 Sparse Step 8 (`READ` / `REIGL`): Certified Multi-Shift Thick-Restart
//! Block Lanczos backed by `SpdFactor` (`FaerSpdCholesky`) and `IndefiniteFactor`
//! (`MultifrontalLdlt`).
//!
//! Guarantees:
//! - Certified Sturm sequence counts (`SturmStatus::Verified`) at both lower and upper
//!   endpoints using exact unperturbed Sylvester inertia (`SpdFactor` or `IndefiniteFactor`).
//! - Any zero/perturbed pivot (`inertia() == None`) or exhausted factorization probe cap
//!   strictly downgrades to `SturmStatus::Uncertified`.
//! - Cross-shift locking in `f64` with double-pass DGKS $M$-orthogonalization and
//!   **principal-angle deduplication ($\sin\theta \ge 10^{-6}$ rad)** against ghost re-entries.
//! - Sturm-triggered bisection & normal-path interior-shift restarts for multiplicity $> b$
//!   clusters (e.g., forced multiplicity-12 degeneracy or disconnected RB multiplicity $> 6$).
//! - Only ONE numeric sparse factor is ever live at a time (previous factor is explicitly
//!   dropped before factoring the next shift).

use std::cell::Cell;
use std::collections::VecDeque;

use faer::{Mat, MatRef, Par};
use nastran_core::{
    CancellationToken, EigrlCard, Inertia, NastranError, ReadActivity, ReadProgress, SturmStatus,
};

use crate::dense_solvers::{
    ComponentRbBasis, ReadOutput, ZeroModes, dense_generalized_eigh_spd, freq_to_eig_bound,
    graded_generalized_eigh, split_rigid_body_modes, symmetrize_dense,
};
use crate::factor::IndefiniteFactor;
use crate::faer_spd::{FaerSpdCholesky, FaerSymbolic};
use crate::lanczos::{
    DetRng, MassOp, Stage2Diagnosis, analyze_mass_structure, build_equilibration_vec,
    deflate_and_orthonormalize, eval_mechanism_ratios, format_dominant_dofs, hstack,
    mean_diag_ratio, stage2_lobpcg_diagnose, sym_row_max,
};
use crate::multifrontal_ldlt::{MultifrontalLdlt, MultifrontalSymbolic};
use crate::ordering::OrderingKind;
use crate::par_mat::{mul, mul_sub, orthogonalize, rotate_in_place, sym_eigen, tmul};
use crate::rect_csc::UnionSymPattern;
use crate::sym_csc::SymCsc;

/// Minimum principal-angle sine ($\sin\theta \ge 10^{-6}$ rad) required to accept a
/// newly converged eigenvector against the globally locked `f64` subspace.
const PRINCIPAL_ANGLE_DEDUP_SIN: f64 = 1e-6;

/// Found modes whose `theta` exceeds all others by this factor count as near zero. Solves that
/// carry them have errors of about `1e-16 * ratio` in the other modes, so this stays well below the
/// convergence tolerance of 1e-8.
const NEAR_ZERO_THETA_RATIO: f64 = 1e6;

/// A search may pass its step limit by this many steps when, at its pace so far, that is enough to
/// find the last few modes.
const EXTRA_STEPS: usize = 40;

/// Missing modes that one search looks for, however they are spread over the interval.
const ONE_SEARCH: usize = 60;

/// Rounds of shift-inverted Rayleigh–Ritz allowed to bring all modes within the residual gate.
const MAX_REFINEMENTS: usize = 4;

/// Sends [`ReadProgress`] to the caller. It only reads the state of the solver.
struct Reporter<'a> {
    sink: &'a dyn Fn(ReadProgress),
    /// The modes that count as found: `(low, high]`.
    window: Cell<(f64, f64)>,
    wanted: Cell<Option<usize>>,
    found: Cell<usize>,
    shift: Cell<usize>,
    checking: Cell<bool>,
}

impl Reporter<'_> {
    fn send(&self, activity: ReadActivity) {
        let wanted = self.wanted.get();
        let found = self.found.get().min(wanted.unwrap_or(usize::MAX));
        (self.sink)(ReadProgress { activity, found, wanted });
    }

    /// After `iteration` block steps at the current shift.
    fn searching(&self, iteration: usize, pool: &GlobalLockedPool) {
        self.count(pool);
        self.send(ReadActivity::Searching { shift: self.shift.get(), iteration });
    }

    /// From here on, factorizations are for the Sturm count.
    fn checking(&self, pool: &GlobalLockedPool) {
        self.checking.set(true);
        self.count(pool);
        self.send(ReadActivity::Checking);
    }

    fn count(&self, pool: &GlobalLockedPool) {
        let (low, high) = self.window.get();
        let found = pool.approx_lams.iter().filter(|&&l| l > low && l <= high).count();
        // The estimates of locked modes can still move across the ends of the range.
        self.found.set(self.found.get().max(found));
    }
}

/// Active numeric shift factor (either fast `SpdFactor` or certified `IndefiniteFactor`).
enum ShiftFactor {
    Spd {
        fac: FaerSpdCholesky,
        buf: (usize, faer::dyn_stack::MemBuffer),
    },
    Indef {
        fac: MultifrontalLdlt,
    },
}

impl ShiftFactor {
    /// Apply equilibrated shift-invert operator $y = (K_\sigma)^{-1} M v$.
    fn apply_shift_invert(
        &mut self,
        s_vec: &[f64],
        m_aa: &SymCsc<u32>,
        m_indices: Option<&[usize]>,
        mv: MatRef<'_, f64>,
        return_full: bool,
    ) -> Result<(Mat<f64>, Option<Mat<f64>>), NastranError> {
        let na = m_aa.nrows;
        let k = mv.ncols();
        let mut rhs = Mat::<f64>::zeros(na, k);
        match m_indices {
            None => {
                for c in 0..k {
                    for r in 0..na {
                        rhs[(r, c)] = s_vec[r] * mv[(r, c)];
                    }
                }
            }
            Some(idx) => {
                for c in 0..k {
                    for (loc, &g) in idx.iter().enumerate() {
                        rhs[(g, c)] = s_vec[g] * mv[(loc, c)];
                    }
                }
            }
        }

        match self {
            Self::Spd { fac, buf } => {
                if k > buf.0 {
                    buf.1 = fac.solve_scratch_buffer(k);
                    buf.0 = k;
                }
                fac.solve_in_place_with_buffer(rhs.as_mut(), &mut buf.1);
            }
            Self::Indef { fac } => {
                fac.solve_in_place(rhs.as_mut())?;
            }
        }

        for c in 0..k {
            for r in 0..na {
                rhs[(r, c)] *= s_vec[r];
            }
        }

        match m_indices {
            None => {
                if return_full {
                    let full = rhs.clone();
                    Ok((rhs, Some(full)))
                } else {
                    Ok((rhs, None))
                }
            }
            Some(idx) => {
                let mut out_m = Mat::<f64>::zeros(idx.len(), k);
                for c in 0..k {
                    for (loc, &g) in idx.iter().enumerate() {
                        out_m[(loc, c)] = rhs[(g, c)];
                    }
                }
                if return_full {
                    Ok((out_m, Some(rhs)))
                } else {
                    Ok((out_m, None))
                }
            }
        }
    }

    /// Release numeric factor values and return the `FaerSymbolic` if this was an `Spd` factor.
    fn into_spd_symbolic(self) -> Option<FaerSymbolic> {
        match self {
            Self::Spd { fac, .. } => Some(fac.into_symbolic()),
            Self::Indef { fac } => {
                drop(fac);
                None
            }
        }
    }
}

/// Manages symbolic reuse (`FaerSymbolic` + lazy `MultifrontalSymbolic`), probe cap,
/// and equilibrated shifted matrix assembly across all shifts in Step 8.
struct ShiftEngine<'a> {
    k_aa: &'a SymCsc<u32>,
    m_aa: &'a SymCsc<u32>,
    union: &'a UnionSymPattern,
    k_diag: &'a [f64],
    m_diag: &'a [f64],
    k_rmax: &'a [f64],
    m_rmax: &'a [f64],
    ordering: OrderingKind,
    spd_sym: Option<FaerSymbolic>,
    mf_sym: Option<MultifrontalSymbolic>,
    par: Par,
    memory_budget_bytes: Option<usize>,
    probes_used: usize,
    max_probes: usize,
    reporter: &'a Reporter<'a>,
    factorizations: usize,
}

impl<'a> ShiftEngine<'a> {
    /// To call before each numeric factorization.
    fn report_factorization(&mut self) {
        self.factorizations += 1;
        self.reporter.send(ReadActivity::Factorizing {
            number: self.factorizations,
            check: self.reporter.checking.get(),
        });
    }

    fn reclaim_spd_sym(&mut self, fac: ShiftFactor) {
        if let Some(sym) = fac.into_spd_symbolic() {
            self.spd_sym = Some(sym);
        }
    }

    fn ensure_mf_symbolic(&mut self, sample: &SymCsc<u32>) -> Result<(), NastranError> {
        if self.mf_sym.is_none() {
            // Free FaerSymbolic before building MultifrontalSymbolic if memory is tight;
            // actually FaerSymbolic is tiny (~1% of factor), keep it if we might still need SPD.
            let sym = MultifrontalSymbolic::analyze(sample, self.ordering)?;
            self.mf_sym = Some(sym);
        }
        Ok(())
    }

    /// Factor `S (K_aa - sigma M_aa) S` via `IndefiniteFactor`, respecting `max_probes`.
    /// Returns `Ok(None)` when the probe budget is exhausted. Without `keep`, only the inertia is
    /// computed, and the factor cannot solve.
    fn factor_indefinite(
        &mut self,
        sigma: f64,
        keep: bool,
    ) -> Result<Option<(ShiftFactor, Vec<f64>, Option<Inertia>)>, NastranError> {
        if self.probes_used >= self.max_probes {
            return Ok(None);
        }
        self.probes_used += 1;
        self.report_factorization();

        let s_vec =
            build_equilibration_vec(self.k_diag, self.m_diag, self.k_rmax, self.m_rmax, sigma);
        let k_sig_eq = self.union.build_shifted(self.k_aa, self.m_aa, sigma, Some(&s_vec));

        self.ensure_mf_symbolic(&k_sig_eq)?;
        let mf_sym = self.mf_sym.as_ref().unwrap();
        let factorize = if keep { MultifrontalLdlt::factorize } else { MultifrontalLdlt::inertia_only };
        let fac = factorize(mf_sym, &k_sig_eq, self.par, self.memory_budget_bytes)?;
        let inrt = fac.inertia();
        Ok(Some((ShiftFactor::Indef { fac }, s_vec, inrt)))
    }

    /// Probe certified Sturm count $\nu(\sigma)$ (number of eigenvalues strictly $< \sigma$).
    /// If `sigma` lands on an exact eigenvalue (`inertia() == None`), attempts up to 2 tiny
    /// nudges (`±1e-6 * max(|sigma|, 1)` in `nudge_dir`) before returning `None` (`Uncertified`).
    fn probe_sturm_count(
        &mut self,
        sigma: f64,
        nudge_dir: f64,
    ) -> Result<Option<(f64, usize, ShiftFactor, Vec<f64>)>, NastranError> {
        self.probe(sigma, nudge_dir, true)
    }

    /// As [`Self::probe_sturm_count`], without the factor, which needs less memory.
    fn count_only(&mut self, sigma: f64, nudge_dir: f64) -> Result<Option<(f64, usize)>, NastranError> {
        Ok(self.probe(sigma, nudge_dir, false)?.map(|(s, nu, _, _)| (s, nu)))
    }

    fn probe(
        &mut self,
        sigma: f64,
        nudge_dir: f64,
        keep: bool,
    ) -> Result<Option<(f64, usize, ShiftFactor, Vec<f64>)>, NastranError> {
        let mut s_try = sigma;
        for attempt in 0..3 {
            let Some((fac, s_vec, inrt_opt)) = self.factor_indefinite(s_try, keep)? else {
                return Ok(None);
            };
            if let Some(inrt) = inrt_opt {
                return Ok(Some((s_try, inrt.neg, fac, s_vec)));
            }
            // Exact zero / perturbed pivot -> drop factor and nudge slightly if attempts remain
            self.reclaim_spd_sym(fac);
            if attempt < 2 && nudge_dir != 0.0 {
                let step = 1e-5 * s_try.abs().max(1.0) * (attempt + 1) as f64;
                s_try += nudge_dir.signum() * step;
            } else {
                return Ok(None);
            }
        }
        Ok(None)
    }
}

/// Global cross-shift `f64` locked subspace with principal-angle deduplication ($\ge 10^{-6}$ rad)
/// and full-`na` purified basis for global Rayleigh–Ritz projection.
struct GlobalLockedPool {
    na: usize,
    n_store: usize,
    /// `M`-orthonormal locked vectors in storage coordinates (`m`-set or full `na`).
    q_blocks: Vec<Mat<f64>>,
    /// Purified unit-`M`-norm vectors in full `na` coordinates (for global Rayleigh–Ritz).
    x_full_cols: Vec<Mat<f64>>,
    /// Approximate Rayleigh quotients of each locked vector (updated by global Rayleigh–Ritz).
    approx_lams: Vec<f64>,
}

impl GlobalLockedPool {
    fn new(na: usize, n_store: usize) -> Self {
        Self {
            na,
            n_store,
            q_blocks: Vec::new(),
            x_full_cols: Vec::new(),
            approx_lams: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.x_full_cols.len()
    }

    /// The locked blocks from `first_block` on.
    fn views(&self, first_block: usize) -> Vec<MatRef<'_, f64>> {
        self.q_blocks[first_block..].iter().map(|q| q.as_ref()).collect()
    }

    /// Deduplicate candidate vectors `y_cand` (`n_store x k`) against the global `f64` locked pool
    /// using double-pass DGKS and principal-angle threshold ($\sin\theta \ge 10^{-6}$ rad).
    /// Accepted vectors are purified via `fac` into full `na` coordinates and locked.
    /// Returns the approximate Rayleigh quotients of the newly accepted vectors.
    #[allow(clippy::too_many_arguments)]
    fn try_lock_candidates(
        &mut self,
        fac: &mut ShiftFactor,
        s_vec: &[f64],
        k_aa: &SymCsc<u32>,
        m_aa: &SymCsc<u32>,
        m_idx_opt: Option<&[usize]>,
        mass: &MassOp,
        m_scale: f64,
        y_cand: MatRef<'_, f64>,
        my_cand: MatRef<'_, f64>,
    ) -> Result<Vec<f64>, NastranError> {
        let k = y_cand.ncols();
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut accepted_q: Vec<Mat<f64>> = Vec::new();
        let mut accepted_mq: Vec<Mat<f64>> = Vec::new();

        for c in 0..k {
            // Normalize candidate column to unit M-norm first so residual M-norm == sin(theta)!
            let mut m2_init = 0.0f64;
            let mut e2_init = 0.0f64;
            for r in 0..self.n_store {
                let yr = y_cand[(r, c)];
                m2_init += yr * my_cand[(r, c)];
                e2_init += yr * yr;
            }
            if m2_init <= 1e-13 * e2_init * m_scale || m2_init <= 1e-300 {
                continue;
            }
            let inv_init = 1.0 / m2_init.sqrt();
            let mut v = Mat::<f64>::zeros(self.n_store, 1);
            let mut mv = Mat::<f64>::zeros(self.n_store, 1);
            for r in 0..self.n_store {
                v[(r, 0)] = y_cand[(r, c)] * inv_init;
                mv[(r, 0)] = my_cand[(r, c)] * inv_init;
            }

            // Double-pass DGKS orthogonalization against global pool + already accepted in batch
            let mut against = self.views(0);
            against.extend(accepted_q.iter().map(|q| q.as_ref()));
            orthogonalize(&mut v, &mut mv, &against, 2, &|v| mass.apply(v));

            let mut m2_perp = 0.0f64;
            let mut e2_perp = 0.0f64;
            for r in 0..self.n_store {
                let vr = v[(r, 0)];
                m2_perp += vr * mv[(r, 0)];
                e2_perp += vr * vr;
            }
            let sin_theta = m2_perp.max(0.0).sqrt();

            // Principal-angle deduplication gate: reject ghost re-entries (< 1e-6 rad)
            if sin_theta < PRINCIPAL_ANGLE_DEDUP_SIN
                || m2_perp <= 1e-13 * e2_perp * m_scale
            {
                continue;
            }

            let inv_perp = 1.0 / sin_theta;
            for r in 0..self.n_store {
                v[(r, 0)] *= inv_perp;
                mv[(r, 0)] *= inv_perp;
            }
            accepted_q.push(v);
            accepted_mq.push(mv);
        }

        if accepted_q.is_empty() {
            return Ok(Vec::new());
        }

        let q_new = hstack(self.n_store, &accepted_q);
        let mq_new = hstack(self.n_store, &accepted_mq);
        let k_acc = q_new.ncols();

        // Purify newly accepted vectors into full `na` via one batched FBS (recovers exact z-set!)
        let (_, x_full_opt) =
            fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, mq_new.as_ref(), true)?;
        let mut x_full = x_full_opt.unwrap();

        let mut mx = Mat::<f64>::zeros(self.na, k_acc);
        let mut kx = Mat::<f64>::zeros(self.na, k_acc);
        m_aa.spmv_dense(x_full.as_ref(), mx.as_mut());
        k_aa.spmv_dense(x_full.as_ref(), kx.as_mut());

        let mut new_lams = Vec::with_capacity(k_acc);
        for c in 0..k_acc {
            let mut xmx = 0.0f64;
            let mut xkx = 0.0f64;
            for r in 0..self.na {
                let xr = x_full[(r, c)];
                xmx += xr * mx[(r, c)];
                xkx += xr * kx[(r, c)];
            }
            let lam = if xmx > 1e-300 { xkx / xmx } else { 0.0 };
            if xmx > 1e-300 {
                let inv = 1.0 / xmx.sqrt();
                for r in 0..self.na {
                    x_full[(r, c)] *= inv;
                }
            }
            let mut col = Mat::<f64>::zeros(self.na, 1);
            for r in 0..self.na {
                col[(r, 0)] = x_full[(r, c)];
            }
            self.x_full_cols.push(col);
            self.approx_lams.push(lam);
            new_lams.push(lam);
        }

        self.q_blocks.push(q_new);
        Ok(new_lams)
    }

    /// Run exact small dense Rayleigh–Ritz `(X^T K X) c = lam (X^T M X) c` over all globally
    /// locked vectors to produce sorted eigenvalues and exact `M`-orthonormal eigenvectors!
    fn global_rayleigh_ritz(
        &self,
        k_aa: &SymCsc<u32>,
        m_aa: &SymCsc<u32>,
    ) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
        let n_cand = self.x_full_cols.len();
        if n_cand == 0 {
            return Ok((Vec::new(), Mat::zeros(self.na, 0)));
        }
        let x_all = hstack(self.na, &self.x_full_cols);
        let mut kx = Mat::<f64>::zeros(self.na, n_cand);
        let mut mx = Mat::<f64>::zeros(self.na, n_cand);
        k_aa.spmv_dense(x_all.as_ref(), kx.as_mut());
        m_aa.spmv_dense(x_all.as_ref(), mx.as_mut());

        let k_proj = symmetrize_dense(tmul(x_all.as_ref(), kx.as_ref()).as_ref());
        let m_proj = symmetrize_dense(tmul(x_all.as_ref(), mx.as_ref()).as_ref());

        // Handle any near-dependent columns gracefully via equilibrated M-basis reduction
        let (rr_lams, rr_vecs) = dense_generalized_eigh_spd(k_proj.as_ref(), m_proj.as_ref())?;
        let phi_all = mul(x_all.as_ref(), rr_vecs.as_ref());

        let mut ord: Vec<usize> = (0..rr_lams.len()).collect();
        ord.sort_by(|&a, &b| rr_lams[a].total_cmp(&rr_lams[b]));
        let mut sorted_lams = Vec::with_capacity(ord.len());
        let mut sorted_phi = Mat::<f64>::zeros(self.na, ord.len());
        for (dst, &src) in ord.iter().enumerate() {
            sorted_lams.push(rr_lams[src]);
            for r in 0..self.na {
                sorted_phi[(r, dst)] = phi_all[(r, src)];
            }
        }
        Ok((sorted_lams, sorted_phi))
    }
}

/// Rayleigh–Ritz over the columns of `x` with the shift-inverted operator
/// `A = (K - sigma M)^-1 M` instead of `K`. Returns `(lams, phi, A phi)`, ascending.
///
/// Projecting `K` leaves an absolute error proportional to the largest stiffness, which can
/// swamp the lowest modes when `x` spans many decades. Here the lowest modes have the largest
/// `theta = 1 / (lambda - sigma)`, so the error is relative to them instead.
fn shift_invert_rayleigh_ritz(
    x: &Mat<f64>,
    fac: &mut ShiftFactor,
    s_vec: &[f64],
    sigma: f64,
    m_aa: &SymCsc<u32>,
    m_idx_opt: Option<&[usize]>,
) -> Result<(Vec<f64>, Mat<f64>, Mat<f64>), NastranError> {
    let na = x.nrows();
    let mut mx = Mat::<f64>::zeros(na, x.ncols());
    m_aa.spmv_dense(x.as_ref(), mx.as_mut());
    let mx_store = match m_idx_opt {
        Some(idx) => Mat::<f64>::from_fn(idx.len(), x.ncols(), |r, c| mx[(idx[r], c)]),
        None => mx.clone(),
    };
    let (_, y) = fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, mx_store.as_ref(), true)?;
    let y = y.unwrap();
    let h = symmetrize_dense(tmul(mx.as_ref(), y.as_ref()).as_ref());
    let g = symmetrize_dense(tmul(x.as_ref(), mx.as_ref()).as_ref());
    let (theta, v) = graded_generalized_eigh(h.as_ref(), g.as_ref())?;
    let lams: Vec<f64> =
        theta.iter().map(|&t| if t == 0.0 { f64::INFINITY } else { sigma + 1.0 / t }).collect();
    let mut ord: Vec<usize> = (0..lams.len()).collect();
    ord.sort_by(|&a, &b| lams[a].total_cmp(&lams[b]));
    let v = Mat::<f64>::from_fn(v.nrows(), ord.len(), |r, c| v[(r, ord[c])]);
    Ok((ord.iter().map(|&i| lams[i]).collect(), mul(x.as_ref(), v.as_ref()), mul(y.as_ref(), v.as_ref())))
}

/// Backward error of one eigenpair: `(global, mode_relative)`. `global` is relative to
/// `||K|| + |lam| ||M||`, `mode_relative` to the mode's own inertia force `lam M phi`.
fn eigenpair_residuals(
    lam: f64,
    c: usize,
    phi: &Mat<f64>,
    k_phi: &Mat<f64>,
    m_phi: &Mat<f64>,
    k_frob: f64,
    m_frob: f64,
) -> (f64, f64) {
    let (mut phi2, mut res2, mut mphi2) = (0.0, 0.0, 0.0);
    for r in 0..phi.nrows() {
        let (p, mp) = (phi[(r, c)], m_phi[(r, c)]);
        let d = k_phi[(r, c)] - lam * mp;
        phi2 += p * p;
        res2 += d * d;
        mphi2 += mp * mp;
    }
    let (phi_norm, res_norm) = (phi2.sqrt(), res2.sqrt());
    let global = res_norm / ((k_frob + lam.abs() * m_frob) * phi_norm).max(1e-300);
    let mode_denom = (lam.abs() * mphi2.sqrt()).max(1e-12 * k_frob * phi_norm).max(1e-300);
    (global, res_norm / mode_denom)
}

/// Acceptance gate for elastic modes, waived when `global` is already at round-off level.
fn fails_elastic_gate((global, mode_rel): (f64, f64)) -> bool {
    global > 1e-13 && mode_rel > 1e-6
}

/// `phi^T K phi / sum(|K_ii| phi_i^2) <= 1e-11`, as for rigid-body motions and mechanisms.
fn has_no_strain(c: usize, phi: &Mat<f64>, k_phi: &Mat<f64>, k_diag: &[f64]) -> bool {
    let (mut num, mut den) = (0.0, 0.0);
    for r in 0..phi.nrows() {
        let p = phi[(r, c)];
        num += p * k_phi[(r, c)];
        den += k_diag[r].abs() * p * p;
    }
    den <= 0.0 || num.abs() / den <= 1e-11
}

/// Direction policy for Ritz selection at a given shift $\sigma$.
#[derive(Copy, Clone, PartialEq)]
enum ShiftFocus {
    /// Lower-end SPD shift: only $\theta > 0$ ($\lambda > \sigma$) exist; take largest $\theta$.
    AboveOnly,
    /// Interior shift: target modes in `[win_low, win_high]` closest to $\sigma$ on either side
    /// (sorted by $|\theta|$ descending so near-shift modes on both sides converge cleanly and
    /// are deflated out, while counting target progress inside `[win_low, win_high]`).
    Interior { win_low: f64, win_high: f64 },
}

/// Active Lanczos basis: `Q`, `A Q` and `H = Q^T M A Q`, in one allocation each.
struct Basis {
    q: Mat<f64>,
    aq: Mat<f64>,
    h: Mat<f64>,
    dim: usize,
    /// `M A Q` of the last block, if nothing changed since it was added.
    m_last: Option<Mat<f64>>,
}

impl Basis {
    fn new(n: usize, capacity: usize) -> Self {
        Self {
            q: Mat::zeros(n, capacity),
            aq: Mat::zeros(n, capacity),
            h: Mat::zeros(capacity, capacity),
            dim: 0,
            m_last: None,
        }
    }

    fn clear(&mut self) {
        self.dim = 0;
        self.m_last = None;
    }

    fn q(&self) -> MatRef<'_, f64> {
        self.q.as_ref().subcols(0, self.dim)
    }

    fn aq(&self) -> MatRef<'_, f64> {
        self.aq.as_ref().subcols(0, self.dim)
    }

    /// `H` of the vectors in use, without the round-off that makes it unsymmetric.
    fn h(&self) -> Mat<f64> {
        symmetrize_dense(self.h.as_ref().submatrix(0, 0, self.dim, self.dim))
    }

    /// Appends a block `q` with `aq = A q` and `maq = M A q`.
    fn push(&mut self, q: Mat<f64>, aq: Mat<f64>, maq: Mat<f64>) {
        let (at, k) = (self.dim, q.ncols());
        assert!(at + k <= self.q.ncols(), "Lanczos basis is full");
        self.q.as_mut().subcols_mut(at, k).copy_from(&q);
        self.aq.as_mut().subcols_mut(at, k).copy_from(&aq);
        self.dim += k;
        let c = tmul(self.q(), maq.as_ref());
        for j in 0..k {
            for i in 0..at + k {
                self.h[(i, at + j)] = c[(i, j)];
                if i < at {
                    self.h[(at + j, i)] = c[(i, j)];
                }
            }
        }
        self.m_last = Some(maq);
    }

    /// `W = A Q` of the last block, at most `b` columns, and `M W`.
    fn last_image(&mut self, b: usize, mass: &MassOp) -> (Mat<f64>, Mat<f64>) {
        let Some(mw) = self.m_last.take() else {
            // Only Ritz vectors are left. The first ones are those closest to the shift.
            let w = self.aq().subcols(0, self.dim.min(b)).to_owned();
            let mw = mass.apply(w.as_ref());
            return (w, mw);
        };
        let k = mw.ncols();
        let w = self.aq.as_ref().subcols(self.dim - k, k.min(b)).to_owned();
        (w, if k > b { mw.as_ref().subcols(0, b).to_owned() } else { mw })
    }

    /// Replaces the basis by the Ritz vectors `kept`, without the newly locked vectors in `A Q`.
    fn rotate(&mut self, u: MatRef<'_, f64>, s: &[f64], kept: &[usize], locked: &[MatRef<'_, f64>], mass: &MassOp) {
        let u = Mat::<f64>::from_fn(self.dim, kept.len(), |r, c| u[(r, kept[c])]);
        rotate_in_place(&mut self.q, u.as_ref());
        rotate_in_place(&mut self.aq, u.as_ref());
        self.dim = kept.len();
        self.m_last = None;
        if !locked.is_empty() {
            for start in (0..self.dim).step_by(32) {
                let k = 32.min(self.dim - start);
                let mut part = self.aq.as_ref().subcols(start, k).to_owned();
                let mut m_part = mass.apply(part.as_ref());
                orthogonalize(&mut part, &mut m_part, locked, 1, &|v| mass.apply(v));
                self.aq.as_mut().subcols_mut(start, k).copy_from(&part);
            }
        }
        for (j, &col) in kept.iter().enumerate() {
            for i in 0..self.dim {
                self.h[(i, j)] = if i == j { s[col] } else { 0.0 };
            }
        }
    }
}

/// Factors at `sigma`, or closer to the modes found so far if far more than the `wanted` modes are
/// missing below it. Returns the shift, how many modes are missing below it, and the factor.
///
/// The position of a shift is a guess from modes that have not converged or from the mode density,
/// and can be far too high. Finding all modes below it would then take long, and stopping before
/// would leave gaps between the found modes.
fn next_shift(
    engine: &mut ShiftEngine<'_>,
    pool: &GlobalLockedPool,
    sigma_low: f64,
    nu_low: usize,
    sigma: f64,
    nudge_dir: f64,
    wanted: usize,
) -> Result<Option<(f64, usize, ShiftFactor, Vec<f64>)>, NastranError> {
    let most = wanted + (wanted / 2).max(20);
    let mut low = pool.approx_lams.iter().copied().fold(sigma_low, f64::max);
    let mut missing_low = 0;
    let mut high = f64::INFINITY;
    let mut at = sigma;
    let mut moves = 0;
    loop {
        let Some((s, nu, fac, s_vec)) = engine.probe_sturm_count(at, nudge_dir)? else {
            return Ok(None);
        };
        let found = pool.approx_lams.iter().filter(|&&l| l > sigma_low && l < s).count();
        let missing = nu.saturating_sub(nu_low).saturating_sub(found);
        let too_low = moves > 0 && missing < wanted / 4;
        // Keep some factorizations for the final check and for repairs.
        if (missing <= most && !too_low) || s <= low || moves == 3 || engine.probes_used + 6 > engine.max_probes {
            return Ok(Some((s, missing, fac, s_vec)));
        }
        engine.reclaim_spd_sym(fac);
        moves += 1;
        if too_low {
            // The modes are not spread evenly: half way back to the last shift that was too high.
            (low, missing_low) = (s, missing);
            at = 0.5 * (s + high);
        } else {
            high = s;
            at = low + (s - low) * (wanted.saturating_sub(missing_low).max(1) as f64 / (missing - missing_low) as f64);
        }
    }
}

/// Everything that a new block must be orthogonal to.
fn locked_and_active<'a>(pool: &'a GlobalLockedPool, basis: &'a Basis) -> Vec<MatRef<'a, f64>> {
    let mut views = pool.views(0);
    views.push(basis.q());
    views
}

/// Execute Thick-Restart Block Lanczos at a single shift $\sigma$, $M$-deflated against all
/// globally locked vectors in `pool`, locking newly converged vectors with principal-angle
/// deduplication ($\ge 10^{-6}$ rad).
#[allow(clippy::too_many_arguments)]
fn run_single_shift_lanczos(
    sigma: f64,
    focus: ShiftFocus,
    target_new_in_window: usize,
    missing_below: usize,
    fac: &mut ShiftFactor,
    s_vec: &[f64],
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
    m_idx_opt: Option<&[usize]>,
    n_store: usize,
    m_rank_bound: usize,
    m_scale: f64,
    k_diag: &[f64],
    m_diag: &[f64],
    k_rmax: &[f64],
    m_rmax: &[f64],
    a_dof_labels: &[String],
    b: usize,
    pool: &mut GlobalLockedPool,
    rng: &mut DetRng,
    token: &CancellationToken,
    reporter: &Reporter<'_>,
) -> Result<(usize, Option<f64>), NastranError> {
    reporter.shift.set(reporter.shift.get() + 1);
    reporter.searching(0, pool);
    if target_new_in_window == 0 || pool.len() >= m_rank_bound {
        return Ok((0, None));
    }

    let remaining_rank = m_rank_bound.saturating_sub(pool.len());
    let missing_below = missing_below.min(remaining_rank);
    let goal = target_new_in_window.min(remaining_rank).max(missing_below);
    let m_max = (4 * goal + 4 * b).clamp(4 * b, 160).min(remaining_rank.max(b));
    let max_outer_steps = ((goal + 2 * b) * 14).clamp(40, 220);
    let ritz_tol = 1e-8f64;

    let mass = &MassOp::new(m_aa, m_idx_opt);
    // A step starts with fewer than `m_max + b` vectors and adds at most `b`. The previous step
    // ended with fewer than `m_max`, plus one block if it locked modes, or it reached `m_max` and
    // restarted with at most `m_max / 2 + b`.
    let mut basis = Basis::new(n_store, m_max + 2 * b);

    let make_fresh_block = |rng: &mut DetRng,
                            fac: &mut ShiftFactor,
                            pool: &GlobalLockedPool,
                            basis: &Basis|
     -> Result<(Mat<f64>, Mat<f64>), NastranError> {
        let r_mat = Mat::<f64>::from_fn(n_store, b, |_, _| rng.next_normal());
        let mr = mass.apply(r_mat.as_ref());
        let (v, _) = fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, mr.as_ref(), false)?;
        let mv = mass.apply(v.as_ref());
        let against = locked_and_active(pool, basis);
        Ok(deflate_and_orthonormalize(mass, m_scale, v, mv, &against))
    };

    // Appends `q` with its image `A q`. The locked vectors are taken out of `A q`, which holds
    // them only through round-off. `A` scales that round-off by their `theta`. For rigid-body
    // modes it is some 1e8 times the wanted ones, enough to keep the residuals above the tolerance
    // and to bring locked modes back.
    let extend = |basis: &mut Basis,
                  fac: &mut ShiftFactor,
                  pool: &GlobalLockedPool,
                  q: Mat<f64>,
                  mq: Mat<f64>|
     -> Result<(), NastranError> {
        let (mut aq, _) = fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, mq.as_ref(), false)?;
        drop(mq);
        let mut maq = mass.apply(aq.as_ref());
        orthogonalize(&mut aq, &mut maq, &pool.views(0), 1, &|v| mass.apply(v));
        basis.push(q, aq, maq);
        Ok(())
    };
    // M-norms of the columns of `x`, given `mx = M x`.
    let m_norms = |x: &Mat<f64>, mx: &Mat<f64>| -> Vec<f64> {
        (0..x.ncols())
            .map(|c| (0..n_store).map(|r| x[(r, c)] * mx[(r, c)]).sum::<f64>().max(1e-300).sqrt())
            .collect()
    };

    let (q1, mq1) = make_fresh_block(rng, fac, pool, &basis)?;
    if q1.ncols() == 0 {
        return Ok((0, None));
    }
    extend(&mut basis, fac, pool, q1, mq1)?;

    let mut locked_in_window = 0usize;
    let mut locked_below = 0usize;
    // Modes on both sides of the shift converge, the closest first. So the goal alone could be met
    // while modes further below are still missing.
    let still_missing = |in_window: usize, below: usize| {
        goal.saturating_sub(in_window).max(missing_below.saturating_sub(below))
    };
    let mut total_locked_this_shift = 0usize;
    let mut stall_projects = 0usize;
    // Whether the current stall was already answered with a fresh random block.
    let mut refreshed = false;
    let mut best_unconv_lam: Option<f64> = None;

    let in_window = |lam: f64| -> bool {
        match focus {
            ShiftFocus::AboveOnly => true,
            ShiftFocus::Interior { win_low, win_high } => lam >= win_low && lam <= win_high,
        }
    };

    // Steps since the start, or since the restart that follows the near-zero modes.
    let mut basis_age = 0usize;
    for step in 0..max_outer_steps + EXTRA_STEPS {
        basis_age += 1;
        if token.is_cancelled() {
            return Err(NastranError::Cancelled);
        }
        if step > 0 {
            reporter.searching(step, pool);
        }

        // Expand Krylov subspace by applying A_sigma to the last active block
        let (w, mw) = basis.last_image(b, mass);
        let against = locked_and_active(pool, &basis);
        let (mut q_new, mut mq_new) = deflate_and_orthonormalize(mass, m_scale, w, mw, &against);

        // Deflation-triggered fresh random block ONLY when the Krylov frontier completely deflates
        // (`q_new.ncols() == 0`, e.g., after exhausting `b` modes of a multiplicity > b cluster!)
        if q_new.ncols() == 0 && pool.len() + basis.dim < m_rank_bound {
            let (qf, mqf) = make_fresh_block(rng, fac, pool, &basis)?;
            q_new = qf;
            mq_new = mqf;
        }

        let exhausted = q_new.ncols() == 0;
        if !exhausted {
            extend(&mut basis, fac, pool, q_new, mq_new)?;
        }

        let active_dim = basis.dim;
        // Another shift needs a factorization and has slower solves. That pays off for many missing
        // modes, not for the last few.
        let nearly_done = still_missing(locked_in_window, locked_below) * step <= EXTRA_STEPS * locked_in_window;
        let is_last_step = step + 1 == max_outer_steps + EXTRA_STEPS
            || (step + 1 >= max_outer_steps && !nearly_done);
        let should_project = exhausted
            || is_last_step
            // Near-zero modes converge within a few steps; see `near_zero_found`.
            || (basis_age == 3 && matches!(focus, ShiftFocus::AboveOnly))
            || active_dim >= m_max
            // Not at every step: each projection also computes the residuals of all candidates.
            || (active_dim >= still_missing(locked_in_window, locked_below) + b && step % 4 == 3);

        if !should_project {
            continue;
        }

        // Rayleigh–Ritz projection on the active basis: H = Q^T M A Q
        let h = basis.h();
        let eig = sym_eigen(h.as_ref()).ok_or_else(|| {
            NastranError::fatal_2101("READ", "Dense Rayleigh-Ritz eigensolve failed in Lanczos.")
        })?;
        let s = &eig.s;
        let u = eig.u.as_ref();

        let mut ritz_ord: Vec<usize> = (0..active_dim).collect();
        match focus {
            ShiftFocus::AboveOnly => {
                ritz_ord.sort_by(|&a, &c| s[c].total_cmp(&s[a]));
            }
            ShiftFocus::Interior { .. } => {
                // Largest |theta| (closest to sigma on either side) converge fastest!
                ritz_ord.sort_by(|&a, &c| s[c].abs().total_cmp(&s[a].abs()));
            }
        }

        let need = still_missing(locked_in_window, locked_below);
        let check_count = (need + 2 * b).min(active_dim);
        let mut newly_conv: Vec<usize> = Vec::new();
        let mut keep_unconv: Vec<usize> = Vec::new();

        // Residuals of the leading Ritz pairs, outside the span of the locked vectors. A locked
        // vector may hold a small part of a close neighbor that is still missing. That part
        // shows up in the neighbor's residual at every shift and would keep it from converging
        // for good, but the global Rayleigh-Ritz separates the two once both are locked.
        let n_check = check_count.min(ritz_ord.len());
        let u_check = Mat::<f64>::from_fn(active_dim, n_check, |r, c| u[(r, ritz_ord[c])]);
        let u_theta = Mat::<f64>::from_fn(active_dim, n_check, |r, c| u_check[(r, c)] * s[ritz_ord[c]]);
        let mut res = mul_sub(basis.aq(), u_check.as_ref(), basis.q(), u_theta.as_ref());
        let mut m_res = mass.apply(res.as_ref());
        orthogonalize(&mut res, &mut m_res, &pool.views(0), 1, &|v| mass.apply(v));
        let res_norm = m_norms(&res, &m_res);

        for (rank_i, &col_i) in ritz_ord.iter().enumerate() {
            let theta = s[col_i];
            if matches!(focus, ShiftFocus::AboveOnly) && theta <= 0.0 {
                continue;
            }
            if theta.abs() <= 1e-300 {
                continue;
            }
            if rank_i < check_count {
                let rel_ritz = res_norm[rank_i] / theta.abs().max(1e-300);

                // Stage 1 -> Stage 2 floating-point mechanism screen (only on lower-end negative shift)
                if matches!(focus, ShiftFocus::AboveOnly) && theta > 1e6 / sigma.abs().max(1e-300) {
                    let y = mul(basis.q(), u_check.as_ref().subcols(rank_i, 1));
                    let my = mass.apply(y.as_ref());
                    let (_, full_y_opt) =
                        fac.apply_shift_invert(s_vec, m_aa, m_idx_opt, my.as_ref(), true)?;
                    let cand_full = full_y_opt.unwrap();
                    let (rho_k, rho_m, _, _) = eval_mechanism_ratios(
                        k_aa,
                        m_aa,
                        k_diag,
                        m_diag,
                        k_rmax,
                        m_rmax,
                        cand_full.as_ref(),
                    );
                    if rho_k <= 1e-11 && rho_m <= 1e-12 {
                        return Err(NastranError::fatal_9137(format!(
                            "Massless mechanism detected in null(K) ∩ null(M) (DOFs: {}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ.",
                            format_dominant_dofs(cand_full.as_ref(), a_dof_labels)
                        )));
                    }
                }

                let contiguous_ok = match focus {
                    ShiftFocus::AboveOnly => newly_conv.len() == rank_i || exhausted,
                    ShiftFocus::Interior { .. } => true,
                };
                if rel_ritz <= ritz_tol && contiguous_ok {
                    newly_conv.push(col_i);
                    continue;
                }
            }
            keep_unconv.push(col_i);
        }

        // Record best unconverged Ritz eigenvalue estimate in case multi-shift wants to jump closer!
        if let Some(&top_col) = keep_unconv.first() {
            let th = s[top_col];
            if th.abs() > 1e-300 {
                best_unconv_lam = Some(sigma + 1.0 / th);
            }
        }

        // Lock newly converged Ritz vectors into the global pool with principal-angle dedup!
        let prev_total = total_locked_this_shift;
        let prev_blocks = pool.q_blocks.len();
        if !newly_conv.is_empty() {
            let k_lock = newly_conv.len();
            let mut u_lock = Mat::<f64>::zeros(active_dim, k_lock);
            for (dst, &src) in newly_conv.iter().enumerate() {
                for r in 0..active_dim {
                    u_lock[(r, dst)] = u[(r, src)];
                }
            }
            let y_lock = mul(basis.q(), u_lock.as_ref());
            let my_lock = mass.apply(y_lock.as_ref());
            let new_lams = pool.try_lock_candidates(
                fac,
                s_vec,
                k_aa,
                m_aa,
                m_idx_opt,
                mass,
                m_scale,
                y_lock.as_ref(),
                my_lock.as_ref(),
            )?;
            total_locked_this_shift += new_lams.len();
            for lam in new_lams {
                if in_window(lam) {
                    locked_in_window += 1;
                    locked_below += usize::from(lam < sigma);
                }
            }
        }
        let found_all = still_missing(locked_in_window, locked_below) == 0;

        if total_locked_this_shift == prev_total && active_dim >= m_max {
            stall_projects += 1;
        } else if total_locked_this_shift > prev_total {
            stall_projects = 0;
            refreshed = false;
        }

        // Modes far closer to zero than the rest, such as rigid-body modes, were just locked. The
        // solves so far carried them, with errors that are small only next to their huge `theta`.
        // Start over without them.
        let theta_locked = newly_conv.iter().map(|&c| s[c].abs()).fold(0.0, f64::max);
        let theta_left = keep_unconv.first().map_or(0.0, |&c| s[c].abs());
        let near_zero_found = theta_locked > NEAR_ZERO_THETA_RATIO * theta_left;

        // A block of width `b` sees at most `b` copies of a repeated eigenvalue. The others, such
        // as the rigid-body modes of several loose parts, enter only through round-off, too
        // inaccurate to converge, and block every mode above them. New random vectors contain
        // them, so restart from a fresh block before giving up on this shift.
        // Keeping the old basis would carry the inaccuracy along and stall again.
        let stalled = stall_projects >= 2 && !refreshed;
        if (near_zero_found || stalled) && !exhausted && !is_last_step && !found_all {
            if near_zero_found {
                basis_age = 0;
            } else {
                refreshed = true;
            }
            stall_projects = 0;
            basis.clear();
            let (qf, mqf) = make_fresh_block(rng, fac, pool, &basis)?;
            if qf.ncols() == 0 {
                break;
            }
            extend(&mut basis, fac, pool, qf, mqf)?;
            continue;
        }

        if found_all || exhausted || is_last_step || stall_projects >= 4 {
            // An exhausted space is invariant, so its remaining Ritz vectors are exact enough to
            // lock. At the step limit they are not: locked, they would pass for found modes.
            if exhausted
                && locked_in_window < goal
                && !keep_unconv.is_empty()
                && matches!(focus, ShiftFocus::AboveOnly)
            {
                let take = (goal - locked_in_window).min(keep_unconv.len());
                let mut u_rem = Mat::<f64>::zeros(active_dim, take);
                for (dst, &src) in keep_unconv.iter().take(take).enumerate() {
                    for r in 0..active_dim {
                        u_rem[(r, dst)] = u[(r, src)];
                    }
                }
                let y_rem = mul(basis.q(), u_rem.as_ref());
                let my_rem = mass.apply(y_rem.as_ref());
                let new_lams = pool.try_lock_candidates(
                    fac,
                    s_vec,
                    k_aa,
                    m_aa,
                    m_idx_opt,
                    mass,
                    m_scale,
                    y_rem.as_ref(),
                    my_rem.as_ref(),
                )?;
                for lam in new_lams {
                    if in_window(lam) {
                        locked_in_window += 1;
                    }
                }
            }
            break;
        }

        // Wu–Simon thick restart when active_dim >= m_max OR deflate newly locked vectors
        if active_dim >= m_max || !newly_conv.is_empty() {
            let keep_max = if active_dim >= m_max {
                (still_missing(locked_in_window, locked_below) + 2 * b)
                    .min(m_max / 2)
                    .min(keep_unconv.len())
            } else {
                keep_unconv.len()
            };
            // Continue with the residuals of the leading unconverged Ritz vectors. In exact
            // arithmetic all Ritz residuals lie in one block of width `b`, so the restarted
            // basis is still a Krylov space. `A Q_last` spans the same block, but only after
            // orthogonalization against the whole old basis, and round-off can then lose it
            // when the wanted `theta` are far smaller than the locked ones.
            // Residuals of nearly converged vectors are mostly round-off, so take the block from
            // the directions that all scaled residuals share, not from the first few of them.
            orthogonalize(&mut res, &mut m_res, &pool.views(prev_blocks), 1, &|v| mass.apply(v));
            let res_norm = m_norms(&res, &m_res);
            let left: Vec<usize> = (0..n_check).filter(|&c| keep_unconv.contains(&ritz_ord[c])).collect();
            let r_blk = if left.is_empty() {
                Mat::zeros(n_store, 0)
            } else {
                let scaled =
                    |x: &Mat<f64>| Mat::<f64>::from_fn(n_store, left.len(), |r, c| x[(r, left[c])] / res_norm[left[c]]);
                let unit = scaled(&res);
                let gram = symmetrize_dense(tmul(unit.as_ref(), scaled(&m_res).as_ref()).as_ref());
                let e = sym_eigen(gram.as_ref()).ok_or_else(|| {
                    NastranError::fatal_2101("READ", "Dense eigensolve of the Lanczos residuals failed.")
                })?;
                let mut ord: Vec<usize> = (0..left.len()).collect();
                ord.sort_by(|&x, &y| e.s[y].total_cmp(&e.s[x]));
                ord.truncate(b);
                let v = Mat::<f64>::from_fn(left.len(), ord.len(), |r, c| e.u[(r, ord[c])]);
                mul(unit.as_ref(), v.as_ref())
            };
            drop((res, m_res));
            let mr_blk = mass.apply(r_blk.as_ref());

            let kept: Vec<usize> = keep_unconv.iter().copied().take(keep_max).collect();
            // `Q` and `A Q` turn together, so no new solves are needed.
            basis.rotate(u, s, &kept, &pool.views(prev_blocks), mass);

            let against = locked_and_active(pool, &basis);
            let (qr, mqr) = deflate_and_orthonormalize(mass, m_scale, r_blk, mr_blk, &against);
            if qr.ncols() > 0 {
                extend(&mut basis, fac, pool, qr, mqr)?;
            }

            if basis.dim == 0 {
                let (qf, mqf) = make_fresh_block(rng, fac, pool, &basis)?;
                if qf.ncols() == 0 {
                    break;
                }
                extend(&mut basis, fac, pool, qf, mqf)?;
            }
        }
    }

    Ok((locked_in_window, best_unconv_lam))
}

/// Phase 2 Sparse Step 8: Certified Multi-Shift Thick-Restart Block Lanczos (`REIGL`)
/// with `SpdFactor` + `IndefiniteFactor`, principal-angle cross-shift locking, and
/// Sturm-triggered bisection & interior-shift restarts.
#[allow(clippy::too_many_arguments)]
pub fn sparse_step8_multi_shift_lanczos(
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
    union: &UnionSymPattern,
    symbolic: FaerSymbolic,
    eigrl: &EigrlCard,
    node_block_id: &[u32],
    a_dof_labels: &[String],
    d_a: Option<MatRef<'_, f64>>,
    max_sturm_probes: usize,
    par: Par,
    seed: u64,
    memory_budget_bytes: Option<usize>,
    token: &CancellationToken,
    progress: &dyn Fn(ReadProgress),
) -> Result<ReadOutput, NastranError> {
    let na = k_aa.nrows;
    if na == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Analysis a-set is empty (0 DOFs) — no eigenvalue problem to solve.",
        ));
    }

    // `M_aa` is stored on the pattern of `K_aa`, which `build_shifted` relies on. Every product
    // with `M` uses a copy without the stored zeros: with lumped mass they are nearly all of it.
    let m_full = m_aa;
    let m_compact = m_full.without_zeros();
    let m_aa = &m_compact;
    let k_diag = k_aa.diagonal();
    let m_diag = m_aa.diagonal();
    let k_rmax = sym_row_max(k_aa);
    let mass_info = analyze_mass_structure(m_aa, node_block_id);
    let m_rmax = &mass_info.m_row_max;

    let tr_m: f64 = m_diag.iter().map(|v| v.abs()).sum();
    let m_abs_max = m_rmax.iter().copied().fold(0.0f64, f64::max);
    if tr_m <= 0.0 || m_abs_max <= 0.0 || mass_info.rank_bound == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Mass matrix M_aa has zero mass — no dynamic modes exist.",
        ));
    }

    // Fast exact check for uncoupled zero-row mechanism (e.g. unstiffened SPOINT)
    let mut zero_dofs = Vec::new();
    for i in 0..na {
        if k_rmax[i] == 0.0 && m_rmax[i] == 0.0 {
            zero_dofs.push(
                a_dof_labels
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("a[{i}]")),
            );
        }
    }
    if !zero_dofs.is_empty() {
        zero_dofs.sort();
        zero_dofs.truncate(8);
        return Err(NastranError::fatal_9137(format!(
            "Massless mechanism detected in null(K) ∩ null(M) (DOFs: {}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ.",
            zero_dofs.join(", ")
        )));
    }

    // Determine requested number of roots (when V2 is set without ND, extract all modes up to V2)
    let nd_req_opt = eigrl.nd.map(|nd| nd.min(mass_info.rank_bound));
    let nd_target = match nd_req_opt {
        Some(nd) => nd,
        None => {
            if eigrl.v2.is_some() {
                mass_info.rank_bound.min(200)
            } else {
                if !mass_info.is_block_diagonal {
                    return Err(NastranError::fatal_2101(
                        "READ",
                        "Full-spectrum extraction (ND omitted) on sparse models with coupled mass requires explicit ND or V2.",
                    ));
                }
                mass_info.rank_bound.min(100)
            }
        }
    };

    // Unit-invariant initial negative base shift sigma_base < 0
    let mut lam_diag_min = f64::INFINITY;
    let mut lam_diag_max = 0.0f64;
    let tr_k: f64 = k_diag.iter().map(|v| v.abs()).sum();
    for i in 0..na {
        if k_diag[i] > 0.0 && m_diag[i] > 0.0 {
            let r = k_diag[i] / m_diag[i];
            lam_diag_min = lam_diag_min.min(r);
            lam_diag_max = lam_diag_max.max(r);
        }
    }
    if !lam_diag_min.is_finite() {
        lam_diag_min = if tr_k > 0.0 { tr_k / tr_m } else { 1.0 };
        lam_diag_max = lam_diag_min;
    }
    let lam_mean = mean_diag_ratio(k_diag.iter().copied().zip(m_diag.iter().copied())).unwrap_or(lam_diag_max);
    let ne_est = mass_info.rank_bound.max(1);
    let mesh_factor = ((ne_est as f64) / 6.0).max(1.0).powi(2);
    let sigma_base_neg = -(1e-4 * lam_diag_min / mesh_factor)
        // Round-off of `K` relative to `M`. Not multiplied by the model size: on fine beam
        // meshes that put the shift far below the first elastic mode, where Lanczos cannot
        // tell the lowest modes apart. If this is too small, the x10 ladder below fixes it.
        .max(1e-15 * lam_mean)
        .max(1e-300 * lam_diag_min.max(1.0));

    let reporter = Reporter {
        sink: progress,
        window: Cell::new((f64::NEG_INFINITY, f64::INFINITY)),
        wanted: Cell::new(eigrl.v2.is_none().then_some(nd_target)),
        found: Cell::new(0),
        shift: Cell::new(0),
        checking: Cell::new(false),
    };
    let ordering = symbolic.stats.ordering;
    let mut engine = ShiftEngine {
        k_aa,
        m_aa: m_full,
        union,
        k_diag: &k_diag,
        m_diag: &m_diag,
        k_rmax: &k_rmax,
        m_rmax,
        ordering,
        spd_sym: Some(symbolic),
        mf_sym: None,
        par,
        memory_budget_bytes,
        probes_used: 0,
        max_probes: max_sturm_probes.max(2),
        reporter: &reporter,
        factorizations: 0,
    };

    // m-set storage optimization when null(M) is coordinate-aligned
    let use_m_set = mass_info.coord_aligned_null && mass_info.m_indices.len() < na;
    let m_idx_opt: Option<&[usize]> = if use_m_set {
        Some(&mass_info.m_indices)
    } else {
        None
    };
    let n_store = m_idx_opt.map(|s| s.len()).unwrap_or(na);
    let m_scale = m_abs_max.max(1e-300);

    let maxset = eigrl.maxset.clamp(1, 16);
    let b = maxset.min(mass_info.rank_bound).max(1);
    let mut rng = DetRng::new(seed);
    let mut pool = GlobalLockedPool::new(na, n_store);

    // =========================================================================
    // PHASE A: Establish Lower Endpoint `sigma_low` + Certified `nu_low`
    // =========================================================================
    let has_pos_v1 = eigrl.v1.is_some_and(|v1| v1 > 0.0);
    let sigma_low: f64;
    let nu_low: usize;
    let nu_low_certified: bool;
    let mut first_fac_opt: Option<(ShiftFactor, Vec<f64>)>;
    let mut cached_v2: Option<(f64, usize)> = None;

    // With V2, count the modes below it first: every search below then knows how many modes to
    // look for, instead of guessing or looking for ND modes when fewer exist below V2.
    if let Some(v2) = eigrl.v2.filter(|&v2| v2 > 0.0)
        && let Some((s_v2, nu_v2, fac_v2, _)) =
            engine.probe_sturm_count(freq_to_eig_bound(v2, sigma_base_neg, false), 1.0)?
    {
        cached_v2 = Some((s_v2, nu_v2));
        engine.reclaim_spd_sym(fac_v2);
    }

    if has_pos_v1 {
        let v1 = eigrl.v1.unwrap();
        let sigma_v1 = freq_to_eig_bound(v1, sigma_base_neg, true);
        match engine.probe_sturm_count(sigma_v1, -1.0)? {
            Some((s_used, nu, fac, s_vec)) => {
                sigma_low = s_used;
                nu_low = nu;
                nu_low_certified = true;
                first_fac_opt = Some((fac, s_vec));
            }
            None => {
                return Err(NastranError::fatal_2101(
                    "READ",
                    format!(
                        "IndefiniteFactor failed to establish certified lower shift at V1={v1} Hz (sigma={sigma_v1:.4e})."
                    ),
                ));
            }
        }
    } else {
        // Standard V1 == None or V1 <= 0: Stage 1 SPD Cholesky + Stage 2 9137 LOBPCG + Indefinite-K ladder
        let sigma_try = sigma_base_neg;
        engine
            .spd_sym
            .as_ref()
            .unwrap()
            .memory_estimate(par)
            .check_budget("DCMP", memory_budget_bytes)?;

        let try_spd = |eng: &mut ShiftEngine<'_>,
                       s_try: f64|
         -> Result<(ShiftFactor, Vec<f64>), (Vec<f64>, SymCsc<u32>)> {
            eng.report_factorization();
            let s_v = build_equilibration_vec(
                eng.k_diag,
                eng.m_diag,
                eng.k_rmax,
                eng.m_rmax,
                s_try,
            );
            let k_sig_eq = eng.union.build_shifted(eng.k_aa, eng.m_aa, s_try, Some(&s_v));
            let sym_taken = eng.spd_sym.take().unwrap();
            let ord = sym_taken.stats.ordering;
            match FaerSpdCholesky::factorize(sym_taken, &k_sig_eq, eng.par, eng.memory_budget_bytes)
            {
                Ok(f) => {
                    let buf_cols = b.max(8);
                    let buf = f.solve_scratch_buffer(buf_cols);
                    Ok((ShiftFactor::Spd { fac: f, buf: (buf_cols, buf) }, s_v))
                }
                Err(_) => {
                    let sym_re = FaerSymbolic::analyze(&k_sig_eq, ord).unwrap();
                    eng.spd_sym = Some(sym_re);
                    Err((s_v, k_sig_eq))
                }
            }
        };

        let mut spd_found: Option<(ShiftFactor, Vec<f64>, f64)> = None;
        engine.probes_used += 1;
        match try_spd(&mut engine, sigma_try) {
            Ok((f, sv)) => {
                spd_found = Some((f, sv, sigma_try));
            }
            Err((s_v, k_sig_eq)) => {
                let diag = stage2_lobpcg_diagnose(
                    engine.spd_sym.as_ref().unwrap(),
                    k_aa,
                    m_aa,
                    &k_sig_eq,
                    &s_v,
                    &k_diag,
                    &m_diag,
                    &k_rmax,
                    m_rmax,
                    a_dof_labels,
                    None,
                    par,
                    seed,
                );
                match diag {
                    Stage2Diagnosis::MasslessMechanism(dofs) => {
                        return Err(NastranError::fatal_9137(format!(
                            "Massless mechanism detected in null(K) ∩ null(M) (DOFs: {dofs}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ."
                        )));
                    }
                    Stage2Diagnosis::IndefiniteStiffness { min_rayleigh_lam } => {
                        let mut s_lad = (2.0 * min_rayleigh_lam).min(sigma_try * 10.0) - 1.0;
                        for _ in 0..12 {
                            if token.is_cancelled() {
                                return Err(NastranError::Cancelled);
                            }
                            if let Ok((f, sv)) = try_spd(&mut engine, s_lad) {
                                spd_found = Some((f, sv, s_lad));
                                break;
                            }
                            s_lad *= 10.0;
                            if s_lad.abs() > (1e4 * lam_diag_max).max(1e18) {
                                break;
                            }
                        }
                    }
                    Stage2Diagnosis::NoMechanismFound => {
                        let mut s_lad = sigma_try;
                        for _ in 0..12 {
                            if token.is_cancelled() {
                                return Err(NastranError::Cancelled);
                            }
                            s_lad *= 10.0;
                            if s_lad.abs() > (1e4 * lam_diag_max).max(1e18) {
                                break;
                            }
                            if let Ok((f, sv)) = try_spd(&mut engine, s_lad) {
                                spd_found = Some((f, sv, s_lad));
                                break;
                            }
                        }
                    }
                }
                // Gershgorin lower-bound push if ladder didn't find SPD yet
                if spd_found.is_none() {
                    let mut gersh_min = 0.0f64;
                    for j in 0..na {
                        if m_diag[j] <= 0.0 {
                            continue;
                        }
                        let mut off = 0.0;
                        for idx in k_aa.col_ptr[j] as usize..k_aa.col_ptr[j + 1] as usize {
                            let i = k_aa.row_idx[idx] as usize;
                            if i != j {
                                off += k_aa.values[idx].abs();
                            }
                        }
                        let lb = (k_diag[j] - 2.0 * off) / m_diag[j];
                        if lb < gersh_min {
                            gersh_min = lb;
                        }
                    }
                    if gersh_min < 0.0 {
                        let s_g = 2.0 * gersh_min - 1.0;
                        if let Ok((f, sv)) = try_spd(&mut engine, s_g) {
                            spd_found = Some((f, sv, s_g));
                        }
                    }
                }
            }
        }

        if let Some((f, sv, s_used)) = spd_found {
            sigma_low = s_used;
            nu_low = 0;
            nu_low_certified = true;
            first_fac_opt = Some((f, sv));
        } else {
            // Even if SPD failed across all base shifts (e.g. deeply indefinite K), fall back to IndefiniteFactor!
            match engine.probe_sturm_count(sigma_try, -1.0)? {
                Some((s_used, nu, f, sv)) => {
                    sigma_low = s_used;
                    nu_low = nu;
                    nu_low_certified = true;
                    first_fac_opt = Some((f, sv));
                }
                None => {
                    return Err(NastranError::fatal_2101(
                        "READ",
                        "Failed to factor shifted stiffness matrix at lower shift with both SpdFactor and IndefiniteFactor.",
                    ));
                }
            }
        }
    }

    let sigma_v2_opt = cached_v2
        .map(|(s, _)| s)
        .or_else(|| eigrl.v2.map(|v2| freq_to_eig_bound(v2, sigma_low, false)));

    // =========================================================================
    // PHASE B: Initial Shift + Multi-Shift Marching
    // =========================================================================
    let target_with_guard = if let Some((_, nu_v2)) = cached_v2 {
        let in_band = nu_v2.saturating_sub(nu_low).min(mass_info.rank_bound);
        nd_req_opt.map_or(in_band, |nd| in_band.min(nd + b.min(4)))
    } else if eigrl.v2.is_some() && nd_req_opt.is_none() {
        mass_info.rank_bound.min(200)
    } else {
        (nd_target + b.min(4)).min(mass_info.rank_bound)
    };

    // With V2 the number of wanted modes is known once those below V2 were counted.
    let wanted_below_v2 = |nu_v2: usize| {
        let in_band = nu_v2.saturating_sub(nu_low);
        nd_req_opt.map_or(in_band, |nd| nd.min(in_band))
    };
    reporter.window.set((sigma_low, sigma_v2_opt.unwrap_or(f64::INFINITY)));
    reporter.wanted.set(match (cached_v2, sigma_v2_opt) {
        (Some((_, nu_v2)), _) => Some(wanted_below_v2(nu_v2)),
        (None, Some(_)) => None,
        (None, None) => Some(nd_target.min(mass_info.rank_bound.saturating_sub(nu_low))),
    });

    // Run Shift 0 at `sigma_low` using `first_fac_opt`
    let mut shifts_used = 1usize;
    let best_unconv_shift0 = {
        let (mut fac0, sv0) = first_fac_opt.take().unwrap();
        let focus0 = if has_pos_v1 || nu_low > 0 {
            ShiftFocus::Interior {
                win_low: sigma_low,
                win_high: sigma_v2_opt.unwrap_or(f64::INFINITY),
            }
        } else {
            ShiftFocus::AboveOnly
        };
        let (_, best_unconv) = run_single_shift_lanczos(
            sigma_low,
            focus0,
            target_with_guard,
            0,
            &mut fac0,
            &sv0,
            k_aa,
            m_aa,
            m_idx_opt,
            n_store,
            mass_info.rank_bound,
            m_scale,
            &k_diag,
            &m_diag,
            &k_rmax,
            m_rmax,
            a_dof_labels,
            b,
            &mut pool,
            &mut rng,
            token,
            &reporter,
        )?;
        // Drop numeric factor 0 immediately before any subsequent factorization!
        engine.reclaim_spd_sym(fac0);
        best_unconv
    };

    // Multi-shift interior jump if Shift 0 stalled before reaching `nd_target` (e.g. stiffly
    // grounded spectrum where lambda_1 >> sigma_low and relative gaps at sigma_low are tiny!)
    if pool.len() < nd_target.min(target_with_guard)
        && let Some(est_lam) = best_unconv_shift0
        && est_lam > sigma_low
        && sigma_v2_opt.is_none_or(|sv2| est_lam < sv2)
    {
        // Place interior shift just below the unconverged Ritz estimate
        let sigma_jump = est_lam - 1e-2 * (est_lam - sigma_low).max(1e-3);
        let wanted = target_with_guard.saturating_sub(pool.len());
        if let Some((s_j, missing_below, mut fac_j, sv_j)) =
            next_shift(&mut engine, &pool, sigma_low, nu_low, sigma_jump, -1.0, wanted)?
        {
            shifts_used += 1;
            let _ = run_single_shift_lanczos(
                s_j,
                ShiftFocus::Interior {
                    win_low: sigma_low,
                    win_high: sigma_v2_opt.unwrap_or(f64::INFINITY),
                },
                wanted,
                missing_below,
                &mut fac_j,
                &sv_j,
                k_aa,
                m_aa,
                m_idx_opt,
                n_store,
                mass_info.rank_bound,
                m_scale,
                &k_diag,
                &m_diag,
                &k_rmax,
                m_rmax,
                a_dof_labels,
                b,
                &mut pool,
                &mut rng,
                token,
                &reporter,
            )?;
            engine.reclaim_spd_sym(fac_j);
        }
    }

    // ND requested without V2 and still under-delivered after Shift 0 (+ interior jump): march
    // upward with shifts placed just above the highest locked eigenvalue. Without this, the upper
    // Sturm probe below would be placed just above the highest *found* mode and certify a short
    // result (fewer than ND modes although more exist) as VERIFIED.
    if sigma_v2_opt.is_none() {
        let want_above = nd_target.min(mass_info.rank_bound.saturating_sub(nu_low));
        let mut marches = 0usize;
        loop {
            let found_above = pool.approx_lams.iter().filter(|&&l| l > sigma_low).count();
            if found_above >= want_above
                || marches >= 12
                || engine.probes_used + 2 >= engine.max_probes
                || pool.len() >= mass_info.rank_bound
            {
                break;
            }
            let lam_hi = pool.approx_lams.iter().copied().fold(sigma_low, f64::max);
            // Phase 5: step relative to the spectrum found so far. `min K_ii / M_ii` is only a
            // fallback when nothing is locked yet: on a thin shell it sat ~3e4x above the
            // highest locked mode, putting the march shift past ~8,500 eigenvalues.
            let span = if lam_hi > sigma_low {
                (lam_hi - sigma_low).max(1e-3 * lam_hi.abs()).max(1e-3)
            } else {
                lam_diag_min.abs().max(1e-3)
            };
            // Step by local mode density (linear count model): aim about mid-way through the
            // band the missing modes should occupy, but expect at most ~60 new modes per march
            // so one shift can close its band. Clamped to [5%, 100%] of the span.
            let missing = want_above.saturating_sub(found_above) as f64;
            let frac = if found_above > 0 {
                (0.5 * missing / found_above as f64).min(60.0 / found_above as f64).clamp(0.05, 1.0)
            } else {
                0.05
            };
            let sigma_m = lam_hi + frac * span;
            // Modes far below the shift are less accurate. If they miss the residual gate, the
            // refinement at `sigma_low` corrects them.
            let wanted = want_above.saturating_sub(found_above) + b;
            let Some((s_m, missing_below, mut fac_m, sv_m)) =
                next_shift(&mut engine, &pool, sigma_low, nu_low, sigma_m, 1.0, wanted)?
            else {
                break;
            };
            shifts_used += 1;
            marches += 1;
            let (n_new, _) = run_single_shift_lanczos(
                s_m,
                ShiftFocus::Interior { win_low: sigma_low, win_high: f64::INFINITY },
                wanted,
                missing_below,
                &mut fac_m,
                &sv_m,
                k_aa,
                m_aa,
                m_idx_opt,
                n_store,
                mass_info.rank_bound,
                m_scale,
                &k_diag,
                &m_diag,
                &k_rmax,
                m_rmax,
                a_dof_labels,
                b,
                &mut pool,
                &mut rng,
                token,
                &reporter,
            )?;
            engine.reclaim_spd_sym(fac_m);
            if n_new == 0 && pool.approx_lams.iter().copied().fold(sigma_low, f64::max) <= lam_hi {
                break; // no progress at this shift; certification below will report honestly
            }
        }
    }

    // Check if V2 is specified and we need interior shifts to march across `[sigma_low, sigma_v2]`
    if let Some(sigma_v2) = sigma_v2_opt {
        let need_v2_shift = match cached_v2 {
            Some((s_v2_c, nu_v2_c)) => {
                let expected = nu_v2_c.saturating_sub(nu_low);
                let want = nd_req_opt.map(|nd| nd.min(expected)).unwrap_or(expected);
                let cur = pool
                    .approx_lams
                    .iter()
                    .filter(|&&l| l > sigma_low && l <= s_v2_c)
                    .count();
                cur < want
            }
            None => true,
        };
        if need_v2_shift
            && let Some((s_v2_used, nu_v2, mut fac_v2, sv_v2)) =
                engine.probe_sturm_count(sigma_v2, 1.0)?
        {
            cached_v2 = Some((s_v2_used, nu_v2));
            reporter.wanted.set(Some(wanted_below_v2(nu_v2)));
            let expected_in_v1_v2 = nu_v2.saturating_sub(nu_low);
            let want_in_band = nd_req_opt
                .map(|nd| nd.min(expected_in_v1_v2))
                .unwrap_or(expected_in_v1_v2);
            let cur_in_band = pool
                .approx_lams
                .iter()
                .filter(|&&l| l > sigma_low && l <= s_v2_used)
                .count();
            if cur_in_band < want_in_band {
                shifts_used += 1;
                let _ = run_single_shift_lanczos(
                    s_v2_used,
                    ShiftFocus::Interior {
                        win_low: sigma_low,
                        win_high: s_v2_used,
                    },
                    // Exactly the missing modes: the window holds no more, so a larger goal could
                    // not be met and the search would run on to its step limit.
                    want_in_band.saturating_sub(cur_in_band),
                    0,
                    &mut fac_v2,
                    &sv_v2,
                    k_aa,
                    m_aa,
                    m_idx_opt,
                    n_store,
                    mass_info.rank_bound,
                    m_scale,
                    &k_diag,
                    &m_diag,
                    &k_rmax,
                    m_rmax,
                    a_dof_labels,
                    b,
                    &mut pool,
                    &mut rng,
                    token,
                    &reporter,
                )?;
            }
            engine.reclaim_spd_sym(fac_v2);
        }
    }

    // =========================================================================
    // PHASE C: Certified Upper Sturm Probe + Sturm-Triggered Bisection & Restarts
    // =========================================================================
    reporter.checking(&pool);
    let (mut rr_lams, mut phi_all) = pool.global_rayleigh_ritz(k_aa, m_aa)?;

    // Determine the exact upper Sturm shift `sigma_high`
    let in_low_range: Vec<f64> = rr_lams
        .iter()
        .copied()
        .filter(|&l| l > sigma_low && sigma_v2_opt.is_none_or(|sv2| l <= sv2))
        .collect();

    let mut sigma_high: f64;
    let mut nu_high_opt: Option<usize> = None;
    let mut sturm_restarts = 0usize;

    let want_count = match (nd_req_opt, sigma_v2_opt) {
        (Some(nd), Some(_)) => nd.min(in_low_range.len().max(nd)),
        (Some(nd), None) => nd.min(mass_info.rank_bound.saturating_sub(nu_low)),
        (None, Some(_)) => in_low_range.len(),
        (None, None) => nd_target.min(mass_info.rank_bound.saturating_sub(nu_low)),
    };

    // Pick certified upper endpoint `sigma_high` (following sol103_beam.py gap/midpoint/safe_cap rules)
    if let Some(sv2) = sigma_v2_opt
        && (nd_req_opt.is_none() || in_low_range.len() < nd_req_opt.unwrap())
    {
        sigma_high = sv2;
    } else if want_count > 0 && in_low_range.len() >= want_count {
        let lam_last = in_low_range[want_count - 1];
        // Find next guard eigenvalue separated by relative gap >= 1e-5
        let guard_opt = in_low_range[want_count..]
            .iter()
            .copied()
            .find(|&lg| lg - lam_last >= 1e-5 * lam_last.abs().max(1.0));
        if let Some(lam_guard) = guard_opt {
            sigma_high = 0.5 * (lam_last + lam_guard);
        } else {
            // No guard mode yet: step modestly above lam_last (with RB-noise safe_cap if near 0)
            let delta = if lam_last.abs() <= 1e-6 * lam_diag_min.max(1.0) {
                (1e-3 * lam_diag_min).min(1.0).max(1e-4)
            } else {
                (1e-3 * lam_last.abs()).max(1e-3)
            };
            sigma_high = lam_last + delta;
        }
        if let Some(sv2) = sigma_v2_opt {
            sigma_high = sigma_high.min(sv2);
        }
    } else if let Some(&lam_last) = in_low_range.last() {
        let delta = (1e-3 * lam_last.abs()).max(1e-3);
        sigma_high = lam_last + delta;
        if let Some(sv2) = sigma_v2_opt {
            sigma_high = sigma_high.min(sv2);
        }
    } else {
        sigma_high = sigma_v2_opt.unwrap_or(sigma_low + 1.0);
    }

    // Probe certified upper Sturm count `nu(sigma_high)` (reusing cached_v2 if identical!)
    let upper_probe_res: Option<(f64, usize)> =
        if let Some((s_c, nu_c)) = cached_v2
            && (sigma_high - s_c).abs() <= 1e-12 * s_c.abs().max(1.0)
        {
            Some((s_c, nu_c))
        } else {
            // The count is almost always as expected. If not, the bisection factors other shifts.
            engine.count_only(sigma_high, 1.0)?
        };

    if let Some((s_hi_used, nu_hi)) = upper_probe_res {
        sigma_high = s_hi_used;
        nu_high_opt = Some(nu_hi);

        // Count found modes in (sigma_low, sigma_high]
        let mut n_found = rr_lams
            .iter()
            .filter(|&&l| l > sigma_low && l <= sigma_high)
            .count();
        let n_expected = nu_hi.saturating_sub(nu_low);

        // Sturm-triggered bisection & interior-shift restart loop (recovers multiplicity > b clusters!)
        let mut suspect_queue: VecDeque<(f64, f64, usize, usize)> = VecDeque::new();
        if n_found < n_expected {
            suspect_queue.push_back((sigma_low, sigma_high, nu_low, nu_hi));
        }

        while n_found < n_expected && !suspect_queue.is_empty() && engine.probes_used < engine.max_probes {
            if token.is_cancelled() {
                return Err(NastranError::Cancelled);
            }
            let (mut a, mut b_hi, mut nu_a, mut nu_b) = suspect_queue.pop_front().unwrap();
            let cur_in_ab = rr_lams.iter().filter(|&&l| l > a && l <= b_hi).count();
            if cur_in_ab >= nu_b.saturating_sub(nu_a) {
                continue;
            }

            // Bisect (a, b_hi) up to 4 times (or until narrow) to localize the missing cluster,
            // retaining the last certified nonsingular factor for zero-waste Lanczos restart!
            let mut restart_fac: Option<(f64, ShiftFactor, Vec<f64>)> = None;
            let mut bisect_steps = 0usize;
            while bisect_steps < 4
                && (b_hi - a) > 1e-3 * a.abs().max(b_hi.abs()).max(1.0)
                && engine.probes_used + 1 < engine.max_probes
            {
                // Drop any previously held factor BEFORE factoring midpoint!
                if let Some((_, f, _)) = restart_fac.take() {
                    engine.reclaim_spd_sym(f);
                }

                let mid = 0.5 * (a + b_hi);
                let Some((s_mid, nu_mid, fac_mid, sv_mid)) =
                    engine.probe_sturm_count(mid, 1.0)?
                else {
                    break;
                };
                if s_mid <= a || s_mid >= b_hi {
                    engine.reclaim_spd_sym(fac_mid);
                    break;
                }
                let found_left = rr_lams.iter().filter(|&&l| l > a && l <= s_mid).count();
                let exp_left = nu_mid.saturating_sub(nu_a);
                let found_right = rr_lams.iter().filter(|&&l| l > s_mid && l <= b_hi).count();
                let exp_right = nu_b.saturating_sub(nu_mid);

                restart_fac = Some((s_mid, fac_mid, sv_mid));
                let missing_left = exp_left.saturating_sub(found_left);
                let missing_right = exp_right.saturating_sub(found_right);
                if missing_left > 0 && missing_right > 0 && missing_left + missing_right <= ONE_SEARCH {
                    // This shift lies between the missing modes, so one search can find them all.
                    break;
                } else if missing_left > 0 && missing_right > 0 {
                    // Both halves have missing modes: queue right half and narrow into left half
                    suspect_queue.push_back((s_mid, b_hi, nu_mid, nu_b));
                    b_hi = s_mid;
                    nu_b = nu_mid;
                } else if missing_left > 0 {
                    b_hi = s_mid;
                    nu_b = nu_mid;
                } else if missing_right > 0 {
                    a = s_mid;
                    nu_a = nu_mid;
                } else {
                    break;
                }
                bisect_steps += 1;
            }

            let missing = nu_b.saturating_sub(nu_a).saturating_sub(
                rr_lams.iter().filter(|&&l| l > a && l <= b_hi).count(),
            );
            if missing == 0 {
                if let Some((_, f, _)) = restart_fac.take() {
                    engine.reclaim_spd_sym(f);
                }
                continue;
            }

            // Use the already-factored certified midpoint factor (or factor near bracket)
            let (s_res, mut fac_res, sv_res) = if let Some(held) = restart_fac.take() {
                held
            } else {
                let s_pick = if (b_hi - a) > 1e-6 {
                    // Offset slightly below b_hi so it stays strictly away from exact eigenvalues
                    b_hi
                } else {
                    b_hi + 1e-3 * b_hi.abs().max(1.0)
                };
                match engine.probe_sturm_count(s_pick, 1.0)? {
                    Some((su, _, f, sv)) => (su, f, sv),
                    None => break,
                }
            };

            sturm_restarts += 1;
            shifts_used += 1;
            let pad = 1e-4 * a.abs().max(b_hi.abs()).max(1.0);
            let _ = run_single_shift_lanczos(
                s_res,
                ShiftFocus::Interior {
                    win_low: a - pad,
                    win_high: b_hi + pad,
                },
                missing, // no more than the interval holds, or the search could not finish early
                0,
                &mut fac_res,
                &sv_res,
                k_aa,
                m_aa,
                m_idx_opt,
                n_store,
                mass_info.rank_bound,
                m_scale,
                &k_diag,
                &m_diag,
                &k_rmax,
                m_rmax,
                a_dof_labels,
                b,
                &mut pool,
                &mut rng,
                token,
                &reporter,
            )?;
            engine.reclaim_spd_sym(fac_res);

            // Recompute global Rayleigh–Ritz on enlarged locked pool
            let (new_lams, new_phi) = pool.global_rayleigh_ritz(k_aa, m_aa)?;
            rr_lams = new_lams;
            phi_all = new_phi;
            let found_before = n_found;
            n_found = rr_lams
                .iter()
                .filter(|&&l| l > sigma_low && l <= sigma_high)
                .count();

            // Still missing modes inside (a, b_hi): try again while that helps, within the
            // probe limit. A few fruitless restarts are allowed, as each uses new random vectors.
            let still_in_ab = rr_lams.iter().filter(|&&l| l > a && l <= b_hi).count();
            if still_in_ab < nu_b.saturating_sub(nu_a) && (n_found > found_before || sturm_restarts < 8) {
                suspect_queue.push_back((a, b_hi, nu_a, nu_b));
            }
        }
    }

    // Modes returned to the caller. Without ND and V2 only the certified interval counts:
    // converged modes above `sigma_high` may have gaps between them.
    let sigma_v1_filter = eigrl.v1.map(|v1| freq_to_eig_bound(v1, sigma_low, true));
    let certified_only = nd_req_opt.is_none() && sigma_v2_opt.is_none();
    let select = |lams: &[f64]| -> Vec<usize> {
        let mut kept: Vec<usize> = (0..lams.len())
            .filter(|&i| {
                sigma_v1_filter.is_none_or(|sv1| lams[i] >= sv1)
                    && sigma_v2_opt.is_none_or(|sv2| lams[i] <= sv2)
                    && !(certified_only && lams[i] > sigma_high)
            })
            .collect();
        if let Some(nd) = nd_req_opt {
            kept.truncate(nd);
        }
        kept
    };
    let lam_zero = 1e-2 * sigma_base_neg.abs();
    let k_frob = k_aa.frobenius_norm();
    let m_frob = m_aa.frobenius_norm();

    // If the K-projected Rayleigh–Ritz left a mode short of the residual gate, repeat it with
    // the shift-inverted operator at `sigma_low`.
    let images = |phi: &Mat<f64>| {
        let mut k_phi = Mat::<f64>::zeros(na, phi.ncols());
        let mut m_phi = Mat::<f64>::zeros(na, phi.ncols());
        k_aa.spmv_dense(phi.as_ref(), k_phi.as_mut());
        m_aa.spmv_dense(phi.as_ref(), m_phi.as_mut());
        (k_phi, m_phi)
    };
    let (mut k_phi_all, mut m_phi_all) = images(&phi_all);
    let inaccurate = |lams: &[f64], phi: &Mat<f64>, k_phi: &Mat<f64>, m_phi: &Mat<f64>| {
        select(lams).into_iter().any(|c| {
            fails_elastic_gate(eigenpair_residuals(lams[c], c, phi, k_phi, m_phi, k_frob, m_frob))
                && !(lams[c].abs() <= lam_zero && has_no_strain(c, phi, k_phi, &k_diag))
        })
    };
    if inaccurate(&rr_lams, &phi_all, &k_phi_all, &m_phi_all) {
        engine.max_probes = engine.max_probes.max(engine.probes_used + 3);
        if let Some((s_used, _, mut fac, sv)) = engine.probe_sturm_count(sigma_low, -1.0)? {
            shifts_used += 1;
            let mut x = hstack(na, &pool.x_full_cols);
            for _ in 0..MAX_REFINEMENTS {
                let (lams, phi, a_phi) =
                    shift_invert_rayleigh_ritz(&x, &mut fac, &sv, s_used, m_aa, m_idx_opt)?;
                (rr_lams, phi_all) = (lams, phi);
                (k_phi_all, m_phi_all) = images(&phi_all);
                if !inaccurate(&rr_lams, &phi_all, &k_phi_all, &m_phi_all) {
                    break;
                }
                // Block inverse iteration: damps what the pool does not contain.
                x = a_phi;
                for col in x.col_iter_mut() {
                    let norm = col.norm_l2();
                    if norm > 0.0 {
                        col.iter_mut().for_each(|v| *v /= norm);
                    }
                }
            }
            engine.reclaim_spd_sym(fac);
        }
    }

    reporter.checking(&pool);

    // Drop symbolic structures explicitly before Step 9!
    drop(engine);

    // =========================================================================
    // PHASE D: Filter Band/ND, Certify Sturm Status & Validate RB-Safe Residuals
    // =========================================================================
    let n_found_interval = rr_lams
        .iter()
        .filter(|&&l| l > sigma_low && l <= sigma_high)
        .count();

    // Phase 5: a Sturm-consistent interval that holds fewer than the requested ND modes
    // (although the mass rank allows more) is a short result, never VERIFIED.
    let n_short = match (nd_req_opt, sigma_v2_opt) {
        (Some(_), None) if in_low_range.len() < want_count => {
            let found_now = rr_lams.iter().filter(|&&l| l > sigma_low).count();
            (found_now < want_count).then_some(found_now)
        }
        _ => None,
    };
    let (sturm_status, sturm_detail) = match (nu_low_certified, nu_high_opt) {
        (true, Some(nu_hi)) if let Some(found_now) = n_short => (
            SturmStatus::Uncertified,
            format!(
                "UNCERTIFIED (short: found {found_now} of ND={want_count} modes above sigma_low; interval Sturm-consistent: nu({sigma_low:.3e})={nu_low}, nu({sigma_high:.3e})={nu_hi}, found={n_found_interval}; shifts={shifts_used}, sturm_restarts={sturm_restarts})"
            ),
        ),
        (true, Some(nu_hi)) => {
            let expected = nu_hi.saturating_sub(nu_low);
            if n_found_interval == expected {
                (
                    SturmStatus::Verified,
                    format!(
                        "VERIFIED (nu({sigma_low:.3e})={nu_low}, nu({sigma_high:.3e})={nu_hi}, expected={expected}, found={n_found_interval}; shifts={shifts_used}, sturm_restarts={sturm_restarts})"
                    ),
                )
            } else {
                (
                    SturmStatus::Uncertified,
                    format!(
                        "UNCERTIFIED (Sturm mismatch after probe cap: nu({sigma_low:.3e})={nu_low}, nu({sigma_high:.3e})={nu_hi}, expected={expected}, found={n_found_interval})"
                    ),
                )
            }
        }
        (true, None) => (
            SturmStatus::Uncertified,
            format!(
                "UNCERTIFIED (upper Sturm probe at {sigma_high:.3e} uncertified or probe cap reached; nu_low={nu_low})"
            ),
        ),
        _ => (
            SturmStatus::Uncertified,
            "UNCERTIFIED (lower Sturm probe uncertified)".to_string(),
        ),
    };

    // Separate rigid-body motions from mechanisms before the ND cut, so ND cannot split them.
    let no_strain: Vec<bool> =
        (0..rr_lams.len()).map(|c| has_no_strain(c, &phi_all, &k_phi_all, &k_diag)).collect();
    drop((k_phi_all, m_phi_all));
    let rb_basis = ComponentRbBasis::build(k_aa, d_a);
    let ZeroModes { zero, rigid } = split_rigid_body_modes(
        &no_strain,
        lam_zero,
        &mut rr_lams,
        &mut phi_all,
        rb_basis.as_ref(),
        k_aa,
        m_aa,
    );

    let kept = select(&rr_lams);
    let n_ext = kept.len();
    if n_ext == 0 && sturm_status != SturmStatus::Verified {
        return Err(NastranError::fatal_2101(
            "READ",
            format!("No eigenvalues found, although modes exist or could not be ruled out: {sturm_detail}"),
        ));
    }
    let eigenvalues: Vec<f64> = kept.iter().map(|&i| rr_lams[i]).collect();
    let phi_a = Mat::<f64>::from_fn(na, n_ext, |r, c| phi_all[(r, kept[c])]);
    let (k_phi, m_phi) = images(&phi_a);

    let mut is_rigid_body = Vec::with_capacity(n_ext);
    let mut is_negative_eig = Vec::with_capacity(n_ext);
    let mut residuals = Vec::with_capacity(n_ext);
    let mut extraction_order = vec![0usize; n_ext];

    let mut theta_ord: Vec<(usize, f64)> = (0..n_ext)
        .map(|i| (i, 1.0 / (eigenvalues[i] - sigma_low).abs().max(1e-300)))
        .collect();
    theta_ord.sort_by(|a, c| c.1.total_cmp(&a.1));
    for (rank0, &(orig, _)) in theta_ord.iter().enumerate() {
        extraction_order[orig] = rank0 + 1;
    }

    for c in 0..n_ext {
        let lam = eigenvalues[c];
        let is_zero = zero[kept[c]];
        let res = eigenpair_residuals(lam, c, &phi_a, &k_phi, &m_phi, k_frob, m_frob);
        let (global_res, mode_rel) = res;
        residuals.push(global_res);
        is_rigid_body.push(rigid[kept[c]]);
        is_negative_eig.push(lam < 0.0 && !is_zero);

        if global_res > 1e-6 {
            return Err(NastranError::fatal_2101(
                "READ",
                format!(
                    "Multi-Shift Block Lanczos mode {} failed global residual gate ({global_res:.2e} > 1e-6).",
                    c + 1
                ),
            ));
        }
        if !is_zero && fails_elastic_gate(res) {
            return Err(NastranError::fatal_2101(
                "READ",
                format!(
                    "Multi-Shift Block Lanczos elastic mode {} (lam={lam:.4e}, global_res={global_res:.2e}) failed mode-relative residual gate ({mode_rel:.2e} > 1e-6).",
                    c + 1,
                ),
            ));
        }
    }

    let solver_used = format!(
        "Certified Multi-Shift Block Lanczos (SpdFactor + MultifrontalLdlt, b={b}, shifts={shifts_used}{})",
        if use_m_set { ", m-set" } else { "" }
    );

    Ok(ReadOutput {
        eigenvalues,
        phi_a,
        extraction_order,
        solver_used,
        shift_used: sigma_low,
        sturm_low_count: nu_low,
        sturm_high_count: nu_high_opt,
        sturm_high_shift: Some(sigma_high),
        sturm_status,
        sturm_detail,
        is_rigid_body,
        is_negative_eig,
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense_solvers::dense_step8_solve;
    use crate::lanczos::default_core_ordering;

    fn make_3d_block_k_m(nx: usize, ny: usize, nz: usize) -> (SymCsc<u32>, SymCsc<u32>, Vec<u32>) {
        let n_nodes = nx * ny * nz;
        let n = n_nodes * 3;
        let node = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let mut kt = Vec::new();
        let mut mt = Vec::new();
        let mut nbid = Vec::with_capacity(n);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = node(x, y, z);
                    for a in 0..3 {
                        nbid.push(u as u32);
                        mt.push(((3 * u + a) as u32, (3 * u + a) as u32, 1.0 + 0.05 * (a as f64)));
                        for b in 0..=a {
                            let val = if a == b { 14.0 } else { 0.4 };
                            kt.push(((3 * u + a) as u32, (3 * u + b) as u32, val));
                        }
                    }
                    for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                        if x + dx < nx && y + dy < ny && z + dz < nz {
                            let v = node(x + dx, y + dy, z + dz);
                            for a in 0..3 {
                                for b in 0..3 {
                                    let val = if a == b { -1.8 } else { -0.1 };
                                    kt.push(((3 * v + a) as u32, (3 * u + b) as u32, val));
                                }
                            }
                        }
                    }
                }
            }
        }
        (
            SymCsc::from_triplets(n, &kt, false),
            SymCsc::from_triplets(n, &mt, false),
            nbid,
        )
    }

    #[test]
    fn certified_multi_shift_recovers_multiplicity_12_cluster_with_small_block_width() {
        // 12 identical decoupled 3-DOF oscillators + 10 distinct oscillators (total 46 DOFs)
        // Each identical 3-DOF block has eigenvalues 10, 100, 500 -> multiplicity-12 cluster at 100.0!
        let n_ident = 12usize;
        let n_extra = 10usize;
        let n = n_ident * 3 + n_extra;
        let mut kt = Vec::new();
        let mut mt = Vec::new();
        let mut nbid = Vec::with_capacity(n);

        for c in 0..n_ident {
            let base = c * 3;
            let diag = [10.0, 100.0, 500.0];
            for a in 0..3 {
                nbid.push(c as u32);
                kt.push(((base + a) as u32, (base + a) as u32, diag[a]));
                mt.push(((base + a) as u32, (base + a) as u32, 1.0));
            }
        }
        for e in 0..n_extra {
            let idx = n_ident * 3 + e;
            nbid.push((n_ident + e) as u32);
            let lam = 25.0 + 5.0 * (e as f64); // 25..70, sitting below the 100.0 cluster
            kt.push((idx as u32, idx as u32, lam));
            mt.push((idx as u32, idx as u32, 1.0));
        }
        let k = SymCsc::from_triplets(n, &kt, false);
        let m = SymCsc::from_triplets(n, &mt, false);
        let union = UnionSymPattern::build(&k, &m);
        let sample = union.build_shifted(&k, &m, -1.0, None);
        let sym = FaerSymbolic::analyze(&sample, default_core_ordering()).unwrap();
        let labels: Vec<String> = (0..n).map(|i| format!("DOF{i}")).collect();

        // Force small block width MAXSET=4 (< 12!) and request V1..V2 spanning ONLY the 12-fold cluster at lam=100!
        // f = sqrt(100)/(2*pi) = 1.59155 Hz, while the next-lower mode lam=70 sits at 1.3316 Hz -> [1.4, 2.0] Hz!
        let eigrl = EigrlCard {
            v1: Some(1.4),
            v2: Some(2.0),
            nd: None,
            maxset: 4,
            norm: nastran_core::NormMethod::Mass,
        };
        let out = sparse_step8_multi_shift_lanczos(
            &k,
            &m,
            &union,
            sym,
            &eigrl,
            &nbid,
            &labels,
            None,
            24,
            Par::Seq,
            103,
            None,
            &CancellationToken::new(),
            &|_| {},
        )
        .expect("multi-shift solve on multiplicity-12 cluster");

        assert_eq!(out.sturm_status, SturmStatus::Verified, "{}", out.sturm_detail);
        assert_eq!(
            out.eigenvalues.len(),
            12,
            "must recover ALL 12 modes of the degenerate cluster! got {:?}",
            out.eigenvalues
        );
        for &lam in &out.eigenvalues {
            assert!((lam - 100.0).abs() < 1e-8, "bad eigenvalue {lam}");
        }
        // Check M-orthonormality of the 12 recovered vectors
        let mut m_phi = Mat::<f64>::zeros(n, 12);
        m.spmv_dense(out.phi_a.as_ref(), m_phi.as_mut());
        let gram = out.phi_a.transpose() * &m_phi;
        for i in 0..12 {
            for j in 0..12 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram[(i, j)] - target).abs() < 1e-10,
                    "M-orthogonality broken at ({i},{j}): {}",
                    gram[(i, j)]
                );
            }
        }
    }

    #[test]
    fn certified_interior_v1_v2_band_on_3d_solid_matches_dense_oracle() {
        let (k, m, nbid) = make_3d_block_k_m(4, 4, 3);
        let n = k.nrows;
        let labels: Vec<String> = (0..n).map(|i| format!("G{i}")).collect();

        let eigrl_all = EigrlCard {
            v1: None,
            v2: None,
            nd: Some(n),
            maxset: 7,
            norm: nastran_core::NormMethod::Mass,
        };
        let dense_all = dense_step8_solve(&k, &m, &eigrl_all, &labels, None).unwrap();

        // Pick an interior window [V1, V2] spanning eigenvalues ~[12..25]
        let f_lo = dense_all.eigenvalues[11].sqrt() / std::f64::consts::TAU;
        let f_lo_mid = 0.5 * (f_lo + dense_all.eigenvalues[12].sqrt() / std::f64::consts::TAU);
        let f_hi_mid = 0.5
            * (dense_all.eigenvalues[24].sqrt() / std::f64::consts::TAU
                + dense_all.eigenvalues[25].sqrt() / std::f64::consts::TAU);
        let eigrl_band = EigrlCard {
            v1: Some(f_lo_mid),
            v2: Some(f_hi_mid),
            nd: None,
            maxset: 5,
            norm: nastran_core::NormMethod::Mass,
        };
        let dense_band = dense_step8_solve(&k, &m, &eigrl_band, &labels, None).unwrap();

        let union = UnionSymPattern::build(&k, &m);
        let sample = union.build_shifted(&k, &m, -1.0, None);
        let sym = FaerSymbolic::analyze(&sample, default_core_ordering()).unwrap();
        let sparse_band = sparse_step8_multi_shift_lanczos(
            &k,
            &m,
            &union,
            sym,
            &eigrl_band,
            &nbid,
            &labels,
            None,
            24,
            Par::Seq,
            103,
            None,
            &CancellationToken::new(),
            &|_| {},
        )
        .expect("sparse V1..V2 band");

        assert_eq!(
            sparse_band.sturm_status,
            SturmStatus::Verified,
            "{}",
            sparse_band.sturm_detail
        );
        assert_eq!(sparse_band.eigenvalues.len(), dense_band.eigenvalues.len());
        for (i, (&ls, &ld)) in sparse_band
            .eigenvalues
            .iter()
            .zip(dense_band.eigenvalues.iter())
            .enumerate()
        {
            let rel = (ls - ld).abs() / ld.abs().max(1.0);
            assert!(rel < 1e-10, "mode {i}: sparse={ls} vs dense={ld} (rel={rel:.2e})");
        }
    }

    /// Solve for `loose` free spring chains (one zero mode each) next to one grounded
    /// oscillator per entry of `lams`. Returns the output and the block steps at each shift.
    fn solve_parts(loose: usize, lams: &[f64], nd: Option<usize>, v2: Option<f64>) -> (ReadOutput, Vec<usize>) {
        const LINKS: usize = 12;
        let mut kt: Vec<(u32, u32, f64)> = Vec::new();
        for part in 0..loose {
            let stiff = 1e10 * (1.0 + 0.13 * part as f64);
            for link in 0..LINKS {
                let i = (part * (LINKS + 1) + link) as u32;
                kt.extend([(i, i, stiff), (i + 1, i + 1, stiff), (i + 1, i, -stiff)]);
            }
        }
        let n_loose = loose * (LINKS + 1);
        kt.extend(lams.iter().enumerate().map(|(i, &lam)| ((n_loose + i) as u32, (n_loose + i) as u32, lam)));
        let n = n_loose + lams.len();
        let mt: Vec<_> = (0..n as u32).map(|i| (i, i, 1.0)).collect();
        let k = SymCsc::<u32>::from_triplets(n, &kt, false);
        let m = SymCsc::<u32>::from_triplets(n, &mt, false);
        let union = UnionSymPattern::build(&k, &m);
        let sample = union.build_shifted(&k, &m, -1.0, None);
        let sym = FaerSymbolic::analyze(&sample, default_core_ordering()).unwrap();
        let labels: Vec<String> = (0..n).map(|i| format!("DOF{i}")).collect();
        let nbid: Vec<u32> = (0..n as u32).collect();
        let eigrl = EigrlCard { v1: None, v2, nd, maxset: 7, norm: nastran_core::NormMethod::Mass };
        let steps = std::cell::RefCell::new(Vec::<usize>::new());
        let sink = |p: ReadProgress| {
            if let ReadActivity::Searching { shift, iteration } = p.activity {
                let mut steps = steps.borrow_mut();
                let len = steps.len().max(shift);
                steps.resize(len, 0);
                steps[shift - 1] = iteration;
            }
        };
        let out = sparse_step8_multi_shift_lanczos(
            &k, &m, &union, sym, &eigrl, &nbid, &labels, None, 24, Par::Seq, 103, None,
            &CancellationToken::new(), &sink,
        )
        .unwrap();
        (out, steps.into_inner())
    }

    fn hz(lam: f64) -> f64 {
        lam.sqrt() / std::f64::consts::TAU
    }

    /// The rigid-body modes of several loose parts repeat far more often than the block is wide.
    #[test]
    fn many_zero_modes_do_not_need_extra_shifts() {
        let lams: Vec<f64> = (0..1500).map(|i| 1.0e4 * (1.0 + 0.002 * i as f64)).collect();
        let v2 = hz(1.0e4 * (1.0 + 0.002 * 59.5));
        for (nd, v2, want) in [(None, Some(v2), 84), (Some(84), None, 84)] {
            let (out, steps) = solve_parts(24, &lams, nd, v2);
            assert_eq!(out.sturm_status, SturmStatus::Verified, "{}", out.sturm_detail);
            assert_eq!(out.eigenvalues.len(), want);
            for (got, exact) in out.eigenvalues[24..].iter().zip(&lams) {
                assert!((got - exact).abs() < 1e-8 * exact, "{got} vs {exact}");
            }
            assert_eq!(steps.len(), 1, "steps per shift: {steps:?}");
        }
    }

    /// Round-off along found rigid-body modes must not slow down the search for the other modes.
    /// It used to run into its step limit a few modes short and need a second shift.
    #[test]
    fn rigid_body_modes_do_not_slow_down_the_other_modes() {
        let lams: Vec<f64> = (0..1500).map(|i| 1.0e4 * (1.0 + 0.002 * i as f64)).collect();
        for (rigid, below_v2) in [(6, 61), (3, 61), (6, 101)] {
            let v2 = hz(1.0e4 * (1.0 + 0.002 * (below_v2 as f64 - 0.5)));
            let (out, steps) = solve_parts(rigid, &lams, None, Some(v2));
            assert_eq!(out.sturm_status, SturmStatus::Verified, "{}", out.sturm_detail);
            assert_eq!(out.eigenvalues.len(), rigid + below_v2);
            for (got, exact) in out.eigenvalues[rigid..].iter().zip(&lams) {
                assert!((got - exact).abs() < 1e-8 * exact, "{got} vs {exact}");
            }
            assert_eq!(steps.len(), 1, "{rigid} rigid-body modes, steps per shift: {steps:?}");
        }
    }

    /// A search that is a few modes short at its step limit finishes them at the same shift.
    #[test]
    fn a_nearly_finished_search_passes_its_step_limit() {
        // Round-off decides on the exact number of steps, so try several cases.
        let mut passed = Vec::new();
        for (gap, modes) in [(0.0012, 150), (0.0016, 150), (0.002, 170)] {
            let lams: Vec<f64> = (0..1500).map(|i| 1.0e4 * (1.0 + gap * i as f64)).collect();
            let (out, steps) = solve_parts(6, &lams, None, Some(hz(1.0e4 * (1.0 + gap * (modes as f64 + 0.5)))));
            assert_eq!(out.sturm_status, SturmStatus::Verified, "{}", out.sturm_detail);
            assert_eq!(out.eigenvalues.len(), modes + 7);
            passed.push(steps);
        }
        assert!(passed.iter().any(|s| s.len() == 1 && s[0] >= 220), "no case passes the limit any more: {passed:?}");
    }

    /// `ND` larger than the number of modes below `V2` must not cost a search beyond `V2`.
    #[test]
    fn nd_beyond_v2_takes_no_more_steps_than_v2_alone() {
        let lams: Vec<f64> = (0..1500).map(|i| 1.0e4 * (1.0 + 0.02 * i as f64)).collect();
        let v2 = Some(hz(1.0e4 * (1.0 + 0.02 * 39.5)));
        let (alone, steps_alone) = solve_parts(0, &lams, None, v2);
        let (both, steps_both) = solve_parts(0, &lams, Some(200), v2);
        assert_eq!(both.sturm_status, SturmStatus::Verified, "{}", both.sturm_detail);
        assert_eq!(both.eigenvalues.len(), 40);
        assert_eq!(both.eigenvalues, alone.eigenvalues);
        assert_eq!(steps_both, steps_alone);
        // Fewer modes than V2 allows: ND still decides.
        let (few, _) = solve_parts(0, &lams, Some(10), v2);
        assert_eq!(few.sturm_status, SturmStatus::Verified, "{}", few.sturm_detail);
        assert_eq!(few.eigenvalues.len(), 10);
    }

    /// When the first search stops short, the next shift is only a guess. The searches must not end
    /// with modes missing below it, however far off it is: filling such gaps later used up the
    /// limit on factorizations.
    #[test]
    fn a_shift_that_is_too_high_leaves_no_gaps() {
        let even: Vec<f64> = (0..1500).map(|i| 1.0e4 * (1.0 + 0.0003 * i as f64)).collect();
        let growing: Vec<f64> = (0..1500).map(|i| 1.0e4 * (0.0012 * i as f64).exp()).collect();
        for lams in [even, growing] {
            let (out, steps) = solve_parts(0, &lams, Some(300), None);
            assert_eq!(out.sturm_status, SturmStatus::Verified, "{}", out.sturm_detail);
            assert_eq!(out.eigenvalues.len(), 300);
            for (found, exact) in out.eigenvalues.iter().zip(&lams) {
                assert!((found - exact).abs() <= 1e-9 * exact, "{found} {exact}");
            }
            assert!(steps.len() <= 4, "steps per shift: {steps:?}");
        }
    }
}
