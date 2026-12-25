//! Pure-Rust `faer` 0.24 supernodal/simplicial Cholesky backend implementing `SpdFactor`,
//! with verified `u32` end-to-end indexing and automatic `usize` fallback on
//! `FaerError::IndexOverflow` (> `i32::MAX` = 2.147B nonzeros = 17.18 GB `f64` values).

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::{LdltParams, LdltRegularization};
use faer::linalg::cholesky::llt::factor::{LltParams, LltRegularization};
use faer::linalg::cholesky::lblt::factor::LbltParams;
use faer::perm::PermRef;
use faer::sparse::FaerError;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, IntranodeLbltRef, LltRef, SymbolicCholesky, SymbolicCholeskyRaw,
    SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::{Conj, MatMut, Par, Side, Spec};
use nastran_core::NastranError;

use crate::factor::{MemoryBudgetEstimate, SpdFactor, factor_par};
use crate::ordering::{OrderingKind, Permutation, compute_custom_ordering};
use crate::sym_csc::SymCsc;
use crate::tree_solve::SolvePlan;

/// Which `faer::sparse::Index` type was used for `SymbolicCholesky<I>`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaerIndexMode {
    /// Canonical `u32` end-to-end (zero widening copy; supports up to `i32::MAX` = 2.147B nnz = 17.18 GB).
    U32,
    /// Automatic `usize` fallback triggered only when `L_nnz > i32::MAX` (> 17.18 GB factor values).
    UsizeFallback,
}

impl FaerIndexMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::UsizeFallback => "usize-fallback",
        }
    }
}

/// Symbolic analysis metadata returned by [`FaerSymbolic::analyze`].
#[derive(Copy, Clone, Debug)]
pub struct SymbolicStats {
    pub nrows: usize,
    pub nnz_a_lower: usize,
    pub nnz_factor: usize,
    pub is_supernodal: bool,
    pub n_supernodes: usize,
    pub compressed_nodes: usize,
    pub index_mode: FaerIndexMode,
    pub ordering: OrderingKind,
}

enum SymbolicInner {
    U32(SymbolicCholesky<u32>),
    Usize(SymbolicCholesky<usize>),
}

/// Reusable symbolic Cholesky structure (computed once per sparsity pattern).
pub struct FaerSymbolic {
    inner: SymbolicInner,
    /// For supernodal factors with `u32` indices. Others are solved by `faer`.
    solve_plan: Option<SolvePlan>,
    pub stats: SymbolicStats,
}

impl FaerSymbolic {
    /// Perform fill-reducing ordering + symbolic Cholesky analysis on `a`.
    ///
    /// Attempts `u32` end-to-end first; if `faer` reports `FaerError::IndexOverflow`
    /// (`L_nnz > i32::MAX`), transparently widens to `SymbolicCholesky<usize>`.
    pub fn analyze(a: &SymCsc<u32>, ordering: OrderingKind) -> Result<Self, NastranError> {
        let custom_perm: Option<Permutation> = compute_custom_ordering(a, ordering)?;
        let compressed_nodes = custom_perm
            .as_ref()
            .map(|p| p.compressed_nodes)
            .unwrap_or(a.nrows);

        let sym_params = CholeskySymbolicParams::default();
        let sym_a = a.as_faer_symbolic();

        let ord_u32 = match (&ordering, &custom_perm) {
            (OrderingKind::Amd, _) => SymmetricOrdering::Amd,
            (_, Some(p)) => {
                SymmetricOrdering::Custom(PermRef::new_checked(&p.fwd, &p.inv, a.nrows))
            }
            (_, None) => SymmetricOrdering::Amd,
        };

        let (inner, index_mode) =
            match factorize_symbolic_cholesky(sym_a, Side::Lower, ord_u32, sym_params) {
                Ok(sym) => (SymbolicInner::U32(sym), FaerIndexMode::U32),
                Err(FaerError::IndexOverflow) => {
                    let wide = a.widen_to_usize();
                    let wide_perm = custom_perm.as_ref().map(|p| p.to_usize_vecs());
                    let ord_usize = match (&ordering, &wide_perm) {
                        (OrderingKind::Amd, _) => SymmetricOrdering::Amd,
                        (_, Some((fwd, inv))) => {
                            SymmetricOrdering::Custom(PermRef::new_checked(fwd, inv, a.nrows))
                        }
                        (_, None) => SymmetricOrdering::Amd,
                    };
                    let sym = factorize_symbolic_cholesky(
                        wide.as_faer_symbolic(),
                        Side::Lower,
                        ord_usize,
                        sym_params,
                    )
                    .map_err(|e| {
                        NastranError::fatal_2101(
                            "DCMP",
                            format!("faer symbolic analysis (usize fallback) failed: {e:?}"),
                        )
                    })?;
                    (SymbolicInner::Usize(sym), FaerIndexMode::UsizeFallback)
                }
                Err(e) => {
                    return Err(NastranError::fatal_2101(
                        "DCMP",
                        format!("faer symbolic analysis failed: {e:?}"),
                    ));
                }
            };

        let (nnz_factor, is_supernodal, n_supernodes) = match &inner {
            SymbolicInner::U32(s) => match s.raw() {
                SymbolicCholeskyRaw::Supernodal(sup) => (s.len_val(), true, sup.n_supernodes()),
                SymbolicCholeskyRaw::Simplicial(_) => (s.len_val(), false, 0),
            },
            SymbolicInner::Usize(s) => match s.raw() {
                SymbolicCholeskyRaw::Supernodal(sup) => (s.len_val(), true, sup.n_supernodes()),
                SymbolicCholeskyRaw::Simplicial(_) => (s.len_val(), false, 0),
            },
        };

        let solve_plan = match &inner {
            SymbolicInner::U32(s) => SolvePlan::new(s),
            SymbolicInner::Usize(_) => None,
        };

        Ok(Self {
            inner,
            solve_plan,
            stats: SymbolicStats {
                nrows: a.nrows,
                nnz_a_lower: a.nnz_lower(),
                nnz_factor,
                is_supernodal,
                n_supernodes,
                compressed_nodes,
                index_mode,
                ordering,
            },
        })
    }

    /// Exact pre-allocation memory budget estimate (`MemoryBudgetGuard` input).
    pub fn memory_estimate(&self, par: Par) -> MemoryBudgetEstimate {
        let factor_values_bytes = self.stats.nnz_factor.saturating_mul(size_of::<f64>());
        let (numeric_scratch_bytes, symbolic_bytes) = match &self.inner {
            SymbolicInner::U32(s) => {
                let scratch = s
                    .factorize_numeric_llt_scratch::<f64>(par, Spec::default())
                    .size_bytes();
                let sym_b = estimate_symbolic_bytes_u32(s);
                (scratch, sym_b)
            }
            SymbolicInner::Usize(s) => {
                let scratch = s
                    .factorize_numeric_llt_scratch::<f64>(par, Spec::default())
                    .size_bytes();
                let sym_b = estimate_symbolic_bytes_usize(s);
                (scratch, sym_b)
            }
        };
        let symbolic_bytes = symbolic_bytes + self.solve_plan.as_ref().map_or(0, SolvePlan::size_bytes);

        MemoryBudgetEstimate {
            factor_values_bytes,
            numeric_scratch_bytes,
            symbolic_bytes,
            factor_plus_workspace_bytes: factor_values_bytes.saturating_add(numeric_scratch_bytes),
        }
    }
}

fn estimate_symbolic_bytes_u32(s: &SymbolicCholesky<u32>) -> usize {
    let idx = size_of::<u32>();
    let perm_b = if s.perm().is_some() { 2 * s.nrows() * idx } else { 0 };
    let raw_b = match s.raw() {
        SymbolicCholeskyRaw::Supernodal(sup) => {
            (sup.col_ptr_for_row_idx().len()
                + sup.col_ptr_for_val().len()
                + sup.row_idx().len()
                + sup.nnz_per_super().len()
                + sup.n_supernodes()
                + 1)
                * idx
        }
        SymbolicCholeskyRaw::Simplicial(sim) => {
            (sim.col_ptr().len() + sim.row_idx().len()) * idx
        }
    };
    perm_b + raw_b
}

fn estimate_symbolic_bytes_usize(s: &SymbolicCholesky<usize>) -> usize {
    let idx = size_of::<usize>();
    let perm_b = if s.perm().is_some() { 2 * s.nrows() * idx } else { 0 };
    let raw_b = match s.raw() {
        SymbolicCholeskyRaw::Supernodal(sup) => {
            (sup.col_ptr_for_row_idx().len()
                + sup.col_ptr_for_val().len()
                + sup.row_idx().len()
                + sup.nnz_per_super().len()
                + sup.n_supernodes()
                + 1)
                * idx
        }
        SymbolicCholeskyRaw::Simplicial(sim) => {
            (sim.col_ptr().len() + sim.row_idx().len()) * idx
        }
    };
    perm_b + raw_b
}

/// Numeric Cholesky $L L^T$ factor backed by `faer` 0.24.
pub struct FaerSpdCholesky {
    symbolic: FaerSymbolic,
    l_values: Vec<f64>,
    estimate: MemoryBudgetEstimate,
}

impl FaerSpdCholesky {
    /// Perform numeric Cholesky factorization after enforcing `MemoryBudgetGuard`.
    pub fn factorize(
        symbolic: FaerSymbolic,
        a: &SymCsc<u32>,
        par: Par,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, NastranError> {
        let par = factor_par(par);
        let estimate = symbolic.memory_estimate(par);
        estimate.check_budget("DCMP", memory_budget_bytes)?;

        let mut l_values = vec![0.0f64; symbolic.stats.nnz_factor];
        let reg = LltRegularization::default();
        let params: Spec<LltParams, f64> = Spec::default();

        match &symbolic.inner {
            SymbolicInner::U32(sym) => {
                let req = sym.factorize_numeric_llt_scratch::<f64>(par, params);
                let mut mem = MemBuffer::new(req);
                let stack = MemStack::new(&mut mem);
                sym.factorize_numeric_llt(
                    &mut l_values,
                    a.as_faer(),
                    Side::Lower,
                    reg,
                    par,
                    stack,
                    params,
                )
                .map_err(|e| {
                    NastranError::fatal_2101(
                        "DCMP",
                        format!("SPD Cholesky breakdown (non-positive pivot): {e:?}"),
                    )
                })?;
            }
            SymbolicInner::Usize(sym) => {
                let wide = a.widen_to_usize();
                let req = sym.factorize_numeric_llt_scratch::<f64>(par, params);
                let mut mem = MemBuffer::new(req);
                let stack = MemStack::new(&mut mem);
                sym.factorize_numeric_llt(
                    &mut l_values,
                    wide.as_faer(),
                    Side::Lower,
                    reg,
                    par,
                    stack,
                    params,
                )
                .map_err(|e| {
                    NastranError::fatal_2101(
                        "DCMP",
                        format!("SPD Cholesky breakdown (non-positive pivot): {e:?}"),
                    )
                })?;
            }
        }

        Ok(Self {
            symbolic,
            l_values,
            estimate,
        })
    }

    #[inline]
    pub fn symbolic_stats(&self) -> SymbolicStats {
        self.symbolic.stats
    }

    /// Drop numeric factor values `L` and return the reusable [`FaerSymbolic`]
    /// (enables Step 7 `RBMG` -> Step 8 `READ` symbolic reuse with zero second `analyze()`).
    #[inline]
    pub fn into_symbolic(self) -> FaerSymbolic {
        drop(self.l_values);
        self.symbolic
    }

    /// Allocate a reusable `MemBuffer` sized for multi-RHS `FBS` of width `rhs_ncols`.
    pub fn solve_scratch_buffer(&self, rhs_ncols: usize) -> MemBuffer {
        let req = match &self.symbolic.inner {
            _ if self.symbolic.solve_plan.is_some() => StackReq::EMPTY,
            SymbolicInner::U32(sym) => sym.solve_in_place_scratch::<f64>(rhs_ncols, Par::Seq),
            SymbolicInner::Usize(sym) => sym.solve_in_place_scratch::<f64>(rhs_ncols, Par::Seq),
        };
        MemBuffer::new(req)
    }

    /// Solve $A X = B$ in-place using a caller-supplied reusable `MemBuffer`.
    pub fn solve_in_place_with_buffer(&self, rhs: MatMut<'_, f64>, buf: &mut MemBuffer) {
        if let (Some(plan), SymbolicInner::U32(sym)) = (&self.symbolic.solve_plan, &self.symbolic.inner) {
            return plan.solve_in_place(sym, &self.l_values, rhs);
        }
        let stack = MemStack::new(buf);
        match &self.symbolic.inner {
            SymbolicInner::U32(sym) => {
                let llt = LltRef::new(sym, &self.l_values);
                llt.solve_in_place_with_conj(Conj::No, rhs, Par::Seq, stack);
            }
            SymbolicInner::Usize(sym) => {
                let llt = LltRef::new(sym, &self.l_values);
                llt.solve_in_place_with_conj(Conj::No, rhs, Par::Seq, stack);
            }
        }
    }
}

impl SpdFactor for FaerSpdCholesky {
    fn nrows(&self) -> usize {
        self.symbolic.stats.nrows
    }

    fn nnz_factor(&self) -> usize {
        self.symbolic.stats.nnz_factor
    }

    fn memory_estimate(&self) -> MemoryBudgetEstimate {
        self.estimate
    }

    fn solve_in_place(&self, rhs: MatMut<'_, f64>) -> Result<(), NastranError> {
        let mut buf = self.solve_scratch_buffer(rhs.ncols());
        self.solve_in_place_with_buffer(rhs, &mut buf);
        Ok(())
    }
}

/// Regularized sparse $LDL^T$ factor (`signs = None`, $\delta = \sqrt{\epsilon}$)
/// used strictly as a Stage 2 LOBPCG preconditioner for `USER FATAL MESSAGE 9137`
/// confirmation vs. genuine indefinite $K$ detection.
pub struct FaerRegLdlt<'a> {
    symbolic: &'a FaerSymbolic,
    l_values: Vec<f64>,
}

impl<'a> FaerRegLdlt<'a> {
    pub fn factorize(
        symbolic: &'a FaerSymbolic,
        a_eq: &SymCsc<u32>,
        par: Par,
    ) -> Result<Self, NastranError> {
        let par = factor_par(par);
        let mut l_values = vec![0.0f64; symbolic.stats.nnz_factor];
        let params: Spec<LdltParams, f64> = Spec::default();
        let reg = LdltRegularization {
            dynamic_regularization_signs: None,
            dynamic_regularization_delta: f64::EPSILON.sqrt(),
            dynamic_regularization_epsilon: f64::EPSILON,
        };
        match &symbolic.inner {
            SymbolicInner::U32(sym) => {
                let mut mem =
                    MemBuffer::new(sym.factorize_numeric_ldlt_scratch::<f64>(par, params));
                sym.factorize_numeric_ldlt(
                    &mut l_values,
                    a_eq.as_faer(),
                    Side::Lower,
                    reg,
                    par,
                    MemStack::new(&mut mem),
                    params,
                )
                .map_err(|e| NastranError::fatal_2101("DCMP", format!("regularized ldlt failed: {e:?}")))?;
            }
            SymbolicInner::Usize(sym) => {
                let wide = a_eq.widen_to_usize();
                let mut mem =
                    MemBuffer::new(sym.factorize_numeric_ldlt_scratch::<f64>(par, params));
                sym.factorize_numeric_ldlt(
                    &mut l_values,
                    wide.as_faer(),
                    Side::Lower,
                    reg,
                    par,
                    MemStack::new(&mut mem),
                    params,
                )
                .map_err(|e| NastranError::fatal_2101("DCMP", format!("regularized ldlt failed: {e:?}")))?;
            }
        }
        Ok(Self {
            symbolic,
            l_values,
        })
    }

    pub fn solve_in_place(&self, rhs: MatMut<'_, f64>) {
        match &self.symbolic.inner {
            SymbolicInner::U32(sym) => {
                let mut buf =
                    MemBuffer::new(sym.solve_in_place_scratch::<f64>(rhs.ncols(), Par::Seq));
                let ldlt = faer::sparse::linalg::cholesky::LdltRef::new(sym, &self.l_values);
                ldlt.solve_in_place_with_conj(Conj::No, rhs, Par::Seq, MemStack::new(&mut buf));
            }
            SymbolicInner::Usize(sym) => {
                let mut buf =
                    MemBuffer::new(sym.solve_in_place_scratch::<f64>(rhs.ncols(), Par::Seq));
                let ldlt = faer::sparse::linalg::cholesky::LdltRef::new(sym, &self.l_values);
                ldlt.solve_in_place_with_conj(Conj::No, rhs, Par::Seq, MemStack::new(&mut buf));
            }
        }
    }
}

/// Phase 0 diagnostic probe result for `faer`'s `ldlt` (regularized, `signs = None`)
/// and `intranode_lblt` on shifted interior indefinite matrices.
#[derive(Clone, Debug)]
pub struct IndefiniteProbeResult {
    pub ldlt_ok: bool,
    pub ldlt_rel_residual: Option<f64>,
    pub intranode_lblt_rel_residual: f64,
    pub intranode_lblt_has_nan: bool,
}

/// Probe `faer` 0.24's unpivoted regularized `ldlt` (`signs = None`) and
/// `intranode_lblt` on a shifted indefinite matrix `a_shifted`.
///
/// Used in the Phase 0 Go/No-Go spike to verify Stage 2 regularization behavior
/// and empirically demonstrate why `IndefiniteFactor` (Phase 2) is required for
/// certified interior shifts.
pub fn probe_faer_indefinite(
    symbolic: &FaerSymbolic,
    a_shifted: &SymCsc<u32>,
    rhs_orig: faer::MatRef<'_, f64>,
    par: Par,
) -> IndefiniteProbeResult {
    let n = a_shifted.nrows;
    let a_norm = a_shifted.frobenius_norm();

    let SymbolicInner::U32(sym) = &symbolic.inner else {
        return IndefiniteProbeResult {
            ldlt_ok: false,
            ldlt_rel_residual: None,
            intranode_lblt_rel_residual: f64::NAN,
            intranode_lblt_has_nan: true,
        };
    };

    // 1. Regularized LDL^T with signs = None (Stage 2 LOBPCG preconditioner config).
    let mut ldlt_vals = vec![0.0f64; sym.len_val()];
    let ldlt_params: Spec<LdltParams, f64> = Spec::default();
    let reg = LdltRegularization {
        dynamic_regularization_signs: None,
        dynamic_regularization_delta: f64::EPSILON.sqrt(),
        dynamic_regularization_epsilon: f64::EPSILON,
    };
    let mut mem = MemBuffer::new(sym.factorize_numeric_ldlt_scratch::<f64>(par, ldlt_params));
    let ldlt_res = sym.factorize_numeric_ldlt(
        &mut ldlt_vals,
        a_shifted.as_faer(),
        Side::Lower,
        reg,
        par,
        MemStack::new(&mut mem),
        ldlt_params,
    );
    let (ldlt_ok, ldlt_rel_residual) = match ldlt_res {
        Ok(ldlt) => {
            let mut x = rhs_orig.to_owned();
            let mut sbuf = MemBuffer::new(sym.solve_in_place_scratch::<f64>(x.ncols(), par));
            ldlt.solve_in_place_with_conj(
                Conj::No,
                x.as_mut(),
                par,
                MemStack::new(&mut sbuf),
            );
            let res = backward_error(a_shifted, a_norm, x.as_ref(), rhs_orig);
            (true, Some(res))
        }
        Err(_) => (false, None),
    };

    // 2. Intranode LBL^T (pivots only within supernodes; no delayed pivots to parents).
    let mut lblt_vals = vec![0.0f64; sym.len_val()];
    let mut subdiag = vec![0.0f64; n];
    let mut p_fwd = vec![0u32; n];
    let mut p_inv = vec![0u32; n];
    let lblt_params: Spec<LbltParams, f64> = Spec::default();
    let mut mem2 =
        MemBuffer::new(sym.factorize_numeric_intranode_lblt_scratch::<f64>(par, lblt_params));
    let lblt: IntranodeLbltRef<'_, u32, f64> = sym.factorize_numeric_intranode_lblt(
        &mut lblt_vals,
        &mut subdiag,
        &mut p_fwd,
        &mut p_inv,
        a_shifted.as_faer(),
        Side::Lower,
        par,
        MemStack::new(&mut mem2),
        lblt_params,
    );
    let mut x2 = rhs_orig.to_owned();
    let mut sbuf2 = MemBuffer::new(sym.solve_in_place_scratch::<f64>(x2.ncols(), par));
    lblt.solve_in_place_with_conj(Conj::No, x2.as_mut(), par, MemStack::new(&mut sbuf2));
    let has_nan = (0..x2.ncols()).any(|c| (0..n).any(|r| !x2[(r, c)].is_finite()));
    let lblt_res = if has_nan {
        f64::NAN
    } else {
        backward_error(a_shifted, a_norm, x2.as_ref(), rhs_orig)
    };

    IndefiniteProbeResult {
        ldlt_ok,
        ldlt_rel_residual,
        intranode_lblt_rel_residual: lblt_res,
        intranode_lblt_has_nan: has_nan,
    }
}

/// Compute max-column relative backward error `||A x - b||_2 / (||A||_F ||x||_2 + ||b||_2)`.
pub fn backward_error(
    a: &SymCsc<u32>,
    a_frobenius: f64,
    x: faer::MatRef<'_, f64>,
    b: faer::MatRef<'_, f64>,
) -> f64 {
    let mut ax = faer::Mat::<f64>::zeros(a.nrows, x.ncols());
    a.spmv_dense(x, ax.as_mut());
    let mut worst = 0.0f64;
    for c in 0..x.ncols() {
        let mut r2 = 0.0f64;
        let mut x2 = 0.0f64;
        let mut b2 = 0.0f64;
        for r in 0..a.nrows {
            let diff = ax[(r, c)] - b[(r, c)];
            r2 += diff * diff;
            x2 += x[(r, c)] * x[(r, c)];
            b2 += b[(r, c)] * b[(r, c)];
        }
        let denom = a_frobenius * x2.sqrt() + b2.sqrt();
        let err = if denom > 0.0 { r2.sqrt() / denom } else { 0.0 };
        if err > worst {
            worst = err;
        }
    }
    worst
}
