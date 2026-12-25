//! Phase 1 Sparse Step 8 (`READ` / `REIGL`): Single-Shift Thick-Restart Block Lanczos
//! backed by `FaerSpdCholesky` + `UnionSymPattern` + `node-METIS`.
//!
//! Features:
//! - Per-node-block mass rank & coordinate-alignment detection (handles offset `CONM2`)
//! - `m`-set Lanczos storage optimization when `null(M)` is coordinate-aligned
//! - Diagonal congruence equilibration $S K_\sigma S$
//! - Two-stage `USER FATAL MESSAGE 9137` (LOBPCG with `signs = None` regularized `ldlt`
//!   and exact `|diag| -> row_max -> 1.0` denominators) + indefinite-$K$ ladder
//! - Thick-restart block Lanczos (`MAXSET = 7`, adaptive $b_k$, double-pass DGKS,
//!   deflation-triggered fresh random blocks for multiplicity > $b$ clusters)
//! - Ritz purification + mandatory small dense Rayleigh–Ritz projection
//! - Rigid-body-safe residuals and `SturmStatus::LowerCertified`

use std::collections::HashMap;

use faer::{Mat, MatRef, Par};
use nastran_core::{CancellationToken, EigrlCard, NastranError, SturmStatus};
use rayon::prelude::*;

use crate::dense_solvers::{
    ComponentRbBasis, ReadOutput, dense_generalized_eigh_spd, equilibrated_eigh,
    freq_to_eig_bound, symmetrize_dense,
};
use crate::faer_spd::{FaerRegLdlt, FaerSpdCholesky, FaerSymbolic};
use crate::ordering::OrderingKind;
use crate::par_mat::{m_orthogonalize, mul, orthogonalize, sym_eigen, tmul};
use crate::rect_csc::{UnionSymPattern, extract_dense_principal_block};
use crate::sym_csc::SymCsc;

/// Deterministic splitmix64 PRNG (zero external RNG state drift across platforms).
pub(crate) struct DetRng {
    state: u64,
}

impl DetRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Standard normal draw via Box–Muller.
    #[inline]
    pub(crate) fn next_normal(&mut self) -> f64 {
        let u1 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Result of $O(\text{nnz})$ mass matrix block-rank & coordinate-alignment inspection.
#[derive(Clone, Debug)]
pub struct MassStructure {
    /// True if `M_aa` is strictly block-diagonal across structural nodes (grids / SPOINTs).
    pub is_block_diagonal: bool,
    /// Exact rank if `is_block_diagonal`, otherwise upper bound (number of nonzero rows).
    pub rank_bound: usize,
    /// True iff `null(M_aa)` consists purely of zero coordinate rows (`M = blkdiag(M_mm, 0)`).
    pub coord_aligned_null: bool,
    /// Indices of rows in `0..na` with nonzero mass entries (the `m`-set for storage optimization).
    pub m_indices: Vec<usize>,
    /// Row-max absolute value of `M_aa` for every row `0..na`.
    pub m_row_max: Vec<f64>,
}

/// Analyze `M_aa` per-node-block rank and coordinate alignment in $O(\text{nnz})$.
/// `node_block_id[i]` maps each `a`-set DOF to its owning grid/SPOINT ID.
pub fn analyze_mass_structure(m_aa: &SymCsc<u32>, node_block_id: &[u32]) -> MassStructure {
    let na = m_aa.nrows;
    assert_eq!(node_block_id.len(), na);

    let mut m_row_max = vec![0.0f64; na];
    let mut is_block_diagonal = true;

    for j in 0..na {
        let bj = node_block_id[j];
        for idx in m_aa.col_ptr[j] as usize..m_aa.col_ptr[j + 1] as usize {
            let i = m_aa.row_idx[idx] as usize;
            let v = m_aa.values[idx].abs();
            if v > 0.0 {
                if node_block_id[i] != bj {
                    is_block_diagonal = false;
                }
                if v > m_row_max[i] {
                    m_row_max[i] = v;
                }
                if v > m_row_max[j] {
                    m_row_max[j] = v;
                }
            }
        }
    }

    let m_indices: Vec<usize> = (0..na).filter(|&i| m_row_max[i] > 0.0).collect();

    if !is_block_diagonal {
        return MassStructure {
            is_block_diagonal: false,
            rank_bound: m_indices.len(),
            coord_aligned_null: false,
            m_indices,
            m_row_max,
        };
    }

    // Group active DOFs by structural node block and compute exact equilibrated block rank!
    let mut blocks: HashMap<u32, Vec<usize>> = HashMap::new();
    for &i in &m_indices {
        blocks.entry(node_block_id[i]).or_default().push(i);
    }

    let mut exact_rank = 0usize;
    let mut coord_aligned = true;
    for dofs in blocks.values() {
        if dofs.len() == 1 {
            exact_rank += 1;
            continue;
        }
        let blk = extract_dense_principal_block(m_aa, dofs);
        if let Ok((evals, _, _)) = equilibrated_eigh(blk.as_ref()) {
            let emax = evals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let r = evals.iter().filter(|&&v| v > 1e-12 * emax).count();
            exact_rank += r;
            if r < dofs.len() {
                // Nonzero rows inside this block are linearly dependent (e.g. offset CONM2 with I=0)
                coord_aligned = false;
            }
        } else {
            exact_rank += dofs.len();
            coord_aligned = false;
        }
    }

    MassStructure {
        is_block_diagonal: true,
        rank_bound: exact_rank,
        coord_aligned_null: coord_aligned,
        m_indices,
        m_row_max,
    }
}

/// Compute row-max absolute value for every row of a symmetric lower-triangle `SymCsc<u32>`.
pub(crate) fn sym_row_max(a: &SymCsc<u32>) -> Vec<f64> {
    let n = a.nrows;
    let mut rmax = vec![0.0f64; n];
    for j in 0..n {
        for idx in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            let i = a.row_idx[idx] as usize;
            let v = a.values[idx].abs();
            if v > rmax[i] {
                rmax[i] = v;
            }
            if v > rmax[j] {
                rmax[j] = v;
            }
        }
    }
    rmax
}

/// Size of the round-off of `K` in the eigenvalue of a rigid-body mode, over machine epsilon:
/// total stiffness over total mass, summed over the DOFs that carry mass.
///
/// The starting shift must stay above this level. It is not the largest `K_ii / M_ii`: a mass
/// left over from rounding (say 1e-27) makes that ratio huge, and a shift that far below the
/// spectrum hides the lowest modes. Here such a mass has no weight.
pub(crate) fn mean_diag_ratio(diag: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let (k, m) = diag
        .filter(|&(k, m)| k > 0.0 && m > 0.0)
        .fold((0.0, 0.0), |(sk, sm), (k, m)| (sk + k, sm + m));
    (m > 0.0).then(|| k / m)
}

/// Build diagonal congruence equilibration vector `s_i = 1 / sqrt(d_i)` using exact fallback
/// `|K_ii| + |sigma| |M_ii| -> row_max(K_sigma) -> 1.0`.
pub(crate) fn build_equilibration_vec(
    k_diag: &[f64],
    m_diag: &[f64],
    k_rmax: &[f64],
    m_rmax: &[f64],
    sigma: f64,
) -> Vec<f64> {
    let n = k_diag.len();
    let s_abs = sigma.abs();
    let mut s = vec![1.0f64; n];
    for i in 0..n {
        let d = k_diag[i].abs() + s_abs * m_diag[i].abs();
        let sc = if d > 0.0 {
            d
        } else {
            let rm = k_rmax[i] + s_abs * m_rmax[i];
            if rm > 0.0 { rm } else { 1.0 }
        };
        s[i] = 1.0 / sc.sqrt();
    }
    s
}

/// Evaluate exact equilibrated Rayleigh ratios `(rho_K, rho_M)` using Python's fallback
/// denominators (`|diag| -> row_max -> 1.0`) to prevent `0/0 = NaN` on zero rows and
/// diagonal-scaling false positives after `RBE2`/MPC congruence.
pub(crate) fn eval_mechanism_ratios(
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
    k_diag: &[f64],
    m_diag: &[f64],
    k_rmax: &[f64],
    m_rmax: &[f64],
    x: MatRef<'_, f64>,
) -> (f64, f64, f64, f64) {
    let n = k_aa.nrows;
    let mut kx = Mat::<f64>::zeros(n, 1);
    let mut mx = Mat::<f64>::zeros(n, 1);
    k_aa.spmv_dense(x, kx.as_mut());
    m_aa.spmv_dense(x, mx.as_mut());

    let mut xkx = 0.0;
    let mut xmx = 0.0;
    let mut dk = 0.0;
    let mut dm = 0.0;
    for i in 0..n {
        let xi = x[(i, 0)];
        let xi2 = xi * xi;
        xkx += xi * kx[(i, 0)];
        xmx += xi * mx[(i, 0)];
        let fk = if k_diag[i].abs() > 0.0 {
            k_diag[i].abs()
        } else if k_rmax[i] > 0.0 {
            k_rmax[i]
        } else {
            1.0
        };
        let fm = if m_diag[i].abs() > 0.0 {
            m_diag[i].abs()
        } else if m_rmax[i] > 0.0 {
            m_rmax[i]
        } else {
            1.0
        };
        dk += fk * xi2;
        dm += fm * xi2;
    }
    let rho_k = if dk > 0.0 { xkx.abs() / dk } else { 0.0 };
    let rho_m = if dm > 0.0 { xmx.abs() / dm } else { 0.0 };
    (rho_k, rho_m, xkx, xmx)
}

pub(crate) fn format_dominant_dofs(x: MatRef<'_, f64>, labels: &[String]) -> String {
    let n = x.nrows();
    let vmax = (0..n).map(|i| x[(i, 0)].abs()).fold(0.0f64, f64::max);
    if vmax <= 0.0 {
        return "unknown".to_string();
    }
    let mut dom: Vec<String> = Vec::new();
    for i in 0..n {
        if x[(i, 0)].abs() >= 0.25 * vmax {
            let lbl = labels.get(i).cloned().unwrap_or_else(|| format!("a[{i}]"));
            if !dom.contains(&lbl) {
                dom.push(lbl);
            }
        }
    }
    dom.sort();
    dom.truncate(8);
    dom.join(", ")
}

pub(crate) enum Stage2Diagnosis {
    MasslessMechanism(String),
    IndefiniteStiffness { min_rayleigh_lam: f64 },
    NoMechanismFound,
}

/// Stage 2: Regularized `faer` `ldlt` (`signs = None`, $\delta = \sqrt{\epsilon}$) used strictly
/// as a preconditioner for small block LOBPCG on the smallest eigenpairs of $S K_\sigma S$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage2_lobpcg_diagnose(
    sym: &FaerSymbolic,
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
    k_sigma_eq: &SymCsc<u32>,
    s_vec: &[f64],
    k_diag: &[f64],
    m_diag: &[f64],
    k_rmax: &[f64],
    m_rmax: &[f64],
    a_dof_labels: &[String],
    candidate: Option<MatRef<'_, f64>>,
    par: Par,
    seed: u64,
) -> Stage2Diagnosis {
    let n = k_aa.nrows;

    // Fast path: check any explicit candidate vector first (e.g. from Stage 1 screen)
    if let Some(cand) = candidate {
        let (rho_k, rho_m, xkx, xmx) =
            eval_mechanism_ratios(k_aa, m_aa, k_diag, m_diag, k_rmax, m_rmax, cand);
        if rho_k <= 1e-11 && rho_m <= 1e-12 {
            return Stage2Diagnosis::MasslessMechanism(format_dominant_dofs(cand, a_dof_labels));
        }
        if xmx > 0.0 && xkx / xmx < 0.0 {
            return Stage2Diagnosis::IndefiniteStiffness {
                min_rayleigh_lam: xkx / xmx,
            };
        }
    }

    // Also check exact zero rows in both K_aa and M_aa (e.g. uncoupled unstiffened SPOINT)
    let mut zero_dofs = Vec::new();
    for i in 0..n {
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
        return Stage2Diagnosis::MasslessMechanism(zero_dofs.join(", "));
    }

    let reg_ldlt = match FaerRegLdlt::factorize(sym, k_sigma_eq, par) {
        Ok(f) => f,
        Err(_) => return Stage2Diagnosis::NoMechanismFound,
    };

    // Run 6 inverse-iteration / Rayleigh–Ritz steps (equivalent to preconditioned LOBPCG
    // targeting smallest |mu| and most-negative mu of S K_sigma S) with block size b = 4.
    let b = 4usize.min(n);
    let mut rng = DetRng::new(seed ^ 0x517cc1b727220a95);
    let mut x = Mat::<f64>::from_fn(n, b, |_, _| rng.next_normal());
    orthonormalize_euclidean(&mut x);

    for _iter in 0..6 {
        // Apply regularized inverse preconditioner: W = (S K_sigma S + reg)^{-1} X
        let mut w = x.clone();
        reg_ldlt.solve_in_place(w.as_mut());
        // Check for NaN/Inf from extreme singularity
        for c in 0..w.ncols() {
            let mut n2 = 0.0;
            for r in 0..n {
                if !w[(r, c)].is_finite() {
                    w[(r, c)] = 0.0;
                }
                n2 += w[(r, c)] * w[(r, c)];
            }
            if n2 > 0.0 {
                let inv = 1.0 / n2.sqrt();
                for r in 0..n {
                    w[(r, c)] *= inv;
                }
            }
        }

        // Build subspace Z = [X, W], orthonormalize, solve small Rayleigh–Ritz for S K_sigma S
        let mut z = Mat::<f64>::zeros(n, x.ncols() + w.ncols());
        for c in 0..x.ncols() {
            for r in 0..n {
                z[(r, c)] = x[(r, c)];
            }
        }
        for c in 0..w.ncols() {
            for r in 0..n {
                z[(r, x.ncols() + c)] = w[(r, c)];
            }
        }
        let z_rank = orthonormalize_euclidean(&mut z);
        if z_rank == 0 {
            break;
        }
        let z_sub = z.subcols(0, z_rank);
        let mut az = Mat::<f64>::zeros(n, z_rank);
        k_sigma_eq.spmv_dense(z_sub, az.as_mut());
        let h = symmetrize_dense(tmul(z_sub.as_ref(), az.as_ref()).as_ref());
        let Some(eig) = sym_eigen(h.as_ref()) else {
            break;
        };
        let s = &eig.s;
        let u = eig.u.as_ref();
        // Keep the `b` smallest algebraic eigenvalues (catches both negative AND ~0 pivots!)
        let mut idx: Vec<usize> = (0..z_rank).collect();
        idx.sort_by(|&a, &c| s[a].total_cmp(&s[c]));
        // Also prioritize smallest |mu| in half the slots so zero mechanisms are never crowded out
        let mut picked: Vec<usize> = Vec::with_capacity(b);
        for &id in idx.iter().take((b + 1) / 2) {
            picked.push(id);
        }
        let mut abs_idx: Vec<usize> = (0..z_rank).collect();
        abs_idx.sort_by(|&a, &c| s[a].abs().total_cmp(&s[c].abs()));
        for &id in &abs_idx {
            if picked.len() >= b {
                break;
            }
            if !picked.contains(&id) {
                picked.push(id);
            }
        }
        let mut u_keep = Mat::<f64>::zeros(z_rank, picked.len());
        for (dst, &src) in picked.iter().enumerate() {
            for r in 0..z_rank {
                u_keep[(r, dst)] = u[(r, src)];
            }
        }
        x = mul(z_sub.as_ref(), u_keep.as_ref());
        orthonormalize_euclidean(&mut x);
    }

    // Inspect all converged candidate vectors in unscaled coordinates x_orig = S * y
    let mut min_indef_lam = f64::INFINITY;
    for c in 0..x.ncols() {
        let mut x_orig = Mat::<f64>::zeros(n, 1);
        for r in 0..n {
            x_orig[(r, 0)] = s_vec[r] * x[(r, c)];
        }
        let (rho_k, rho_m, xkx, xmx) = eval_mechanism_ratios(
            k_aa,
            m_aa,
            k_diag,
            m_diag,
            k_rmax,
            m_rmax,
            x_orig.as_ref(),
        );
        if rho_k <= 1e-11 && rho_m <= 1e-12 {
            return Stage2Diagnosis::MasslessMechanism(format_dominant_dofs(
                x_orig.as_ref(),
                a_dof_labels,
            ));
        }
        if xmx > 0.0 {
            let lam = xkx / xmx;
            if lam < min_indef_lam {
                min_indef_lam = lam;
            }
        }
    }

    if min_indef_lam.is_finite() && min_indef_lam < 0.0 {
        Stage2Diagnosis::IndefiniteStiffness {
            min_rayleigh_lam: min_indef_lam,
        }
    } else {
        Stage2Diagnosis::NoMechanismFound
    }
}

/// Rank-revealing Euclidean modified Gram–Schmidt with double pass; returns numeric rank.
fn orthonormalize_euclidean(v: &mut Mat<f64>) -> usize {
    let n = v.nrows();
    let k = v.ncols();
    let mut rank = 0usize;
    for j in 0..k {
        let mut col_norm2 = 0.0;
        for r in 0..n {
            col_norm2 += v[(r, j)] * v[(r, j)];
        }
        let init_norm = col_norm2.sqrt();
        if init_norm <= 1e-300 {
            continue;
        }
        // Double-pass MGS
        for _pass in 0..2 {
            for i in 0..rank {
                let mut dot = 0.0;
                for r in 0..n {
                    dot += v[(r, i)] * v[(r, j)];
                }
                for r in 0..n {
                    v[(r, j)] -= dot * v[(r, i)];
                }
            }
        }
        let mut new_norm2 = 0.0;
        for r in 0..n {
            new_norm2 += v[(r, j)] * v[(r, j)];
        }
        let new_norm = new_norm2.sqrt();
        if new_norm > 1e-12 * init_norm {
            let inv = 1.0 / new_norm;
            for r in 0..n {
                v[(r, rank)] = v[(r, j)] * inv;
            }
            rank += 1;
        }
    }
    rank
}

/// Sparse matrix multiply `out_sub = M * v_sub` where `m_indices` is `Some` for `m`-set
/// storage optimization or `None` for full `na` storage.
pub(crate) fn apply_mass(m_aa: &SymCsc<u32>, m_indices: Option<&[usize]>, v: MatRef<'_, f64>) -> Mat<f64> {
    let k = v.ncols();
    match m_indices {
        None => {
            let mut out = Mat::<f64>::zeros(m_aa.nrows, k);
            m_aa.spmv_dense(v, out.as_mut());
            out
        }
        Some(idx) => {
            let mut full_v = Mat::<f64>::zeros(m_aa.nrows, k);
            for (loc, &g) in idx.iter().enumerate() {
                for c in 0..k {
                    full_v[(g, c)] = v[(loc, c)];
                }
            }
            let mut full_out = Mat::<f64>::zeros(m_aa.nrows, k);
            m_aa.spmv_dense(full_v.as_ref(), full_out.as_mut());
            let mut out = Mat::<f64>::zeros(idx.len(), k);
            for (loc, &g) in idx.iter().enumerate() {
                for c in 0..k {
                    out[(loc, c)] = full_out[(g, c)];
                }
            }
            out
        }
    }
}

/// `M` on the stored rows of the Lanczos vectors: all entries of each row, so that the rows can be
/// shared between threads.
pub(crate) struct MassOp {
    row_ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
    /// `val` is the diagonal, as with lumped mass.
    is_diagonal: bool,
}

impl MassOp {
    pub(crate) fn new(m_aa: &SymCsc<u32>, m_indices: Option<&[usize]>) -> Self {
        const NONE: u32 = u32::MAX;
        let n = m_indices.map_or(m_aa.nrows, |idx| idx.len());
        let mut local: Vec<u32> = vec![NONE; m_aa.nrows];
        match m_indices {
            Some(idx) => idx.iter().enumerate().for_each(|(l, &g)| local[g] = l as u32),
            None => local.iter_mut().enumerate().for_each(|(g, l)| *l = g as u32),
        }
        let entries = |f: &mut dyn FnMut(usize, usize, f64)| {
            for j in 0..m_aa.nrows {
                for k in m_aa.col_ptr[j] as usize..m_aa.col_ptr[j + 1] as usize {
                    let (r, c, v) = (local[m_aa.row_idx[k] as usize], local[j], m_aa.values[k]);
                    if v != 0.0 && r != NONE && c != NONE {
                        f(r as usize, c as usize, v);
                    }
                }
            }
        };
        let mut row_ptr = vec![0usize; n + 1];
        entries(&mut |r, c, _| {
            row_ptr[r + 1] += 1;
            if r != c {
                row_ptr[c + 1] += 1;
            }
        });
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }
        let nnz = row_ptr[n];
        let (mut col, mut val, mut at) = (vec![0u32; nnz], vec![0.0; nnz], row_ptr.clone());
        entries(&mut |r, c, v| {
            let mut put = |r: usize, c: usize| {
                (col[at[r]], val[at[r]]) = (c as u32, v);
                at[r] += 1;
            };
            put(r, c);
            if r != c {
                put(c, r);
            }
        });
        let is_diagonal = nnz == n && (0..n).all(|i| row_ptr[i] == i && col[i] as usize == i);
        Self { row_ptr, col, val, is_diagonal }
    }

    /// `M V`, for up to `W` columns at a time.
    pub(crate) fn apply(&self, v: MatRef<'_, f64>) -> Mat<f64> {
        const W: usize = 8;
        const ROWS: usize = 4096;
        let (n, k) = v.shape();
        let mut out = Mat::<f64>::zeros(n, k);
        if self.is_diagonal {
            out.as_mut().par_col_iter_mut().zip(v.par_col_iter()).for_each(|(o, x)| {
                let x = x.try_as_col_major().unwrap().as_slice();
                let o = o.try_as_col_major_mut().unwrap().as_slice_mut();
                for ((o, x), d) in o.iter_mut().zip(x).zip(&self.val) {
                    *o = d * x;
                }
            });
            return out;
        }
        for first in (0..k).step_by(W) {
            let w = W.min(k - first);
            let mut x = vec![[0.0f64; W]; n];
            for c in 0..w {
                let col = v.col(first + c).try_as_col_major().unwrap().as_slice();
                x.iter_mut().zip(col).for_each(|(x, v)| x[c] = *v);
            }
            out.as_mut().subcols_mut(first, w).par_row_chunks_mut(ROWS).enumerate().for_each(|(i, mut o)| {
                for r in 0..o.nrows() {
                    let row = i * ROWS + r;
                    let entries = self.row_ptr[row]..self.row_ptr[row + 1];
                    let mut sum = [0.0f64; W];
                    for (&j, &a) in self.col[entries.clone()].iter().zip(&self.val[entries]) {
                        let xj = &x[j as usize];
                        for c in 0..W {
                            sum[c] += a * xj[c];
                        }
                    }
                    for c in 0..w {
                        o[(r, c)] = sum[c];
                    }
                }
            });
        }
        out
    }
}

/// Deflate `(v, mv)` against the bases in `against` and `M`-orthonormalize the rest.
///
/// When a block lies (almost) entirely in the deflated space, what is left after the projection is
/// round-off. Normalizing it alone would bring back copies of the vectors just removed. In
/// that case the normalized block is deflated once more, and columns that lose most of their
/// norm are dropped, so a truly exhausted space returns zero columns.
pub(crate) fn deflate_and_orthonormalize(
    mass: &MassOp,
    m_scale: f64,
    mut v: Mat<f64>,
    mut mv: Mat<f64>,
    against: &[MatRef<'_, f64>],
) -> (Mat<f64>, Mat<f64>) {
    let col_m2 = |v: &Mat<f64>, mv: &Mat<f64>| -> Vec<f64> {
        (0..v.ncols()).map(|c| (0..v.nrows()).map(|r| v[(r, c)] * mv[(r, c)]).sum()).collect()
    };
    let apply = |v: MatRef<'_, f64>| mass.apply(v);
    let before = col_m2(&v, &mv);
    orthogonalize(&mut v, &mut mv, against, 2, &apply);
    let after = col_m2(&v, &mv);
    // M-norm reduced below 1e-8 of the original: fewer than half of the digits are left.
    let mostly_noise = before.iter().zip(&after).any(|(b, a)| *a <= 1e-16 * b);
    let (mut q, mut mq) = m_orthonormalize(&apply, m_scale, v.as_ref(), mv.as_ref());
    if !mostly_noise || q.ncols() == 0 {
        return (q, mq);
    }
    orthogonalize(&mut q, &mut mq, against, 2, &apply);
    let left = col_m2(&q, &mq);
    let keep: Vec<usize> = (0..q.ncols()).filter(|&c| left[c] > 0.25).collect();
    let pick = |a: &Mat<f64>| Mat::<f64>::from_fn(a.nrows(), keep.len(), |r, c| a[(r, keep[c])]);
    let (qk, mqk) = (pick(&q), pick(&mq));
    m_orthonormalize(&apply, m_scale, qk.as_ref(), mqk.as_ref())
}

/// Apply shift-invert operator $y = (K_\sigma)^{-1} M v$ via equilibrated `FaerSpdCholesky`.
/// Returns `(y_storage, full_y_opt)` where `y_storage` lives on `m`-set (if enabled) or full `na`.
fn apply_shift_invert(
    fac: &FaerSpdCholesky,
    s_vec: &[f64],
    m_aa: &SymCsc<u32>,
    m_indices: Option<&[usize]>,
    mv: MatRef<'_, f64>,
    solve_buf: &mut (usize, faer::dyn_stack::MemBuffer),
    return_full: bool,
) -> (Mat<f64>, Option<Mat<f64>>) {
    let na = m_aa.nrows;
    let k = mv.ncols();
    if k > solve_buf.0 {
        solve_buf.1 = fac.solve_scratch_buffer(k);
        solve_buf.0 = k;
    }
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
    fac.solve_in_place_with_buffer(rhs.as_mut(), &mut solve_buf.1);
    for c in 0..k {
        for r in 0..na {
            rhs[(r, c)] *= s_vec[r];
        }
    }

    match m_indices {
        None => {
            if return_full {
                let full = rhs.clone();
                (rhs, Some(full))
            } else {
                (rhs, None)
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
                (out_m, Some(rhs))
            } else {
                (out_m, None)
            }
        }
    }
}

/// Rank-revealing $M$-orthonormalization of `(v, mv)` using column-scaled Gram
/// eigendecomposition `G = V^T M V` (SVQB), with strict `null(M)` noise rejection
/// so zero-mass residual vectors are never amplified into `q_active`.
pub(crate) fn m_orthonormalize_block(
    m_aa: &SymCsc<u32>,
    m_idx_opt: Option<&[usize]>,
    m_scale: f64,
    v: MatRef<'_, f64>,
    mv: MatRef<'_, f64>,
) -> (Mat<f64>, Mat<f64>) {
    m_orthonormalize(&|x| apply_mass(m_aa, m_idx_opt, x), m_scale, v, mv)
}

/// [`m_orthonormalize_block`] for any function that multiplies by `M`.
fn m_orthonormalize(
    mass: &dyn Fn(MatRef<'_, f64>) -> Mat<f64>,
    m_scale: f64,
    v: MatRef<'_, f64>,
    mv: MatRef<'_, f64>,
) -> (Mat<f64>, Mat<f64>) {
    let n = v.nrows();
    let k = v.ncols();
    if k == 0 {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    }
    let mut col_m2 = vec![0.0f64; k];
    let mut col_e2 = vec![0.0f64; k];
    let mut max_m2 = 0.0f64;
    for c in 0..k {
        let mut m2 = 0.0f64;
        let mut e2 = 0.0f64;
        for r in 0..n {
            m2 += v[(r, c)] * mv[(r, c)];
            e2 += v[(r, c)] * v[(r, c)];
        }
        col_m2[c] = m2;
        col_e2[c] = e2;
        if m2 > max_m2 {
            max_m2 = m2;
        }
    }
    if max_m2 <= 1e-300 {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    }

    // Drop any column whose M-norm is null(M) roundoff relative to Euclidean norm * ||M||
    // or relative to the dominant column in this block.
    let mut keep_cols = Vec::with_capacity(k);
    let mut col_scales = Vec::with_capacity(k);
    for c in 0..k {
        let m2 = col_m2[c];
        let null_floor = 1e-13 * col_e2[c] * m_scale;
        if m2 > null_floor && m2 > 1e-16 * max_m2 {
            keep_cols.push(c);
            col_scales.push(1.0 / m2.sqrt());
        }
    }
    let kc = keep_cols.len();
    if kc == 0 {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    }
    let mut vs = Mat::<f64>::zeros(n, kc);
    let mut mvs = Mat::<f64>::zeros(n, kc);
    for (dst, (&src, &sc)) in keep_cols.iter().zip(col_scales.iter()).enumerate() {
        for r in 0..n {
            vs[(r, dst)] = v[(r, src)] * sc;
            mvs[(r, dst)] = mv[(r, src)] * sc;
        }
    }

    let g = symmetrize_dense(tmul(vs.as_ref(), mvs.as_ref()).as_ref());
    let Some(eig) = sym_eigen(g.as_ref()) else {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    };
    let s = &eig.s;
    let u = eig.u.as_ref();
    let smax = (0..kc).map(|i| s[i]).fold(0.0f64, f64::max);
    if smax <= 1e-300 {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    }
    let keep: Vec<usize> = (0..kc).filter(|&i| s[i] > 1e-12 * smax).collect();
    if keep.is_empty() {
        return (Mat::zeros(n, 0), Mat::zeros(n, 0));
    }
    let mut t = Mat::<f64>::zeros(kc, keep.len());
    for (dst, &src) in keep.iter().enumerate() {
        let inv_sqrt = 1.0 / s[src].sqrt();
        for r in 0..kc {
            t[(r, dst)] = u[(r, src)] * inv_sqrt;
        }
    }
    let q_out = mul(vs.as_ref(), t.as_ref());
    // Recompute M * q_out fresh so mq never accumulates floating-point subtraction drift
    let mq_out = mass(q_out.as_ref());
    // Dividing by a small `sqrt(s)` magnifies round-off by `smax / s`, up to 1e-4 here. A second
    // pass on the now well-conditioned block restores orthonormality; without it, Rayleigh-Ritz
    // residuals stall at that level.
    if keep.iter().any(|&i| s[i] < 1e-3 * smax) {
        return m_orthonormalize(mass, m_scale, q_out.as_ref(), mq_out.as_ref());
    }
    (q_out, mq_out)
}

/// Concatenate a slice of column blocks into a single contiguous `Mat<f64>`.
pub(crate) fn hstack(nrows: usize, blocks: &[Mat<f64>]) -> Mat<f64> {
    let total_cols: usize = blocks.iter().map(|b| b.ncols()).sum();
    let mut out = Mat::<f64>::zeros(nrows, total_cols);
    let mut off = 0usize;
    for blk in blocks {
        for c in 0..blk.ncols() {
            for r in 0..nrows {
                out[(r, off + c)] = blk[(r, c)];
            }
        }
        off += blk.ncols();
    }
    out
}

/// Phase 1 Sparse Step 8: Single-Shift Thick-Restart Block Lanczos (`REIGL`)
/// with precomputed `UnionSymPattern` + `FaerSymbolic` (shared with Step 7 `RBMG`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_step8_lanczos(
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
    union: &UnionSymPattern,
    symbolic: FaerSymbolic,
    eigrl: &EigrlCard,
    node_block_id: &[u32],
    a_dof_labels: &[String],
    d_a: Option<MatRef<'_, f64>>,
    par: Par,
    seed: u64,
    memory_budget_bytes: Option<usize>,
    token: &CancellationToken,
) -> Result<ReadOutput, NastranError> {
    let na = k_aa.nrows;
    if na == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Analysis a-set is empty (0 DOFs) — no eigenvalue problem to solve.",
        ));
    }

    // Phase 1 policy: V1 > 0 bands on sparse path require IndefiniteFactor (Phase 2).
    if let Some(v1) = eigrl.v1
        && v1 > 0.0
    {
        return Err(NastranError::fatal_2101(
            "READ",
            format!(
                "EIGRL V1={v1} > 0 on sparse path (n_a={na}) requires IndefiniteFactor (Phase 2)."
            ),
        ));
    }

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

    // Determine requested number of roots
    let nd_req = match eigrl.nd {
        Some(nd) => nd.min(mass_info.rank_bound),
        None => {
            if !mass_info.is_block_diagonal {
                return Err(NastranError::fatal_2101(
                    "READ",
                    "Full-spectrum extraction (ND omitted) on sparse models with coupled mass requires explicit ND.",
                ));
            }
            mass_info.rank_bound.min(100)
        }
    };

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

    // 1. Unit-invariant initial negative base shift sigma < 0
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
    let mut sigma = -(1e-4 * lam_diag_min / mesh_factor)
        .max(1e-15 * lam_mean * (ne_est as f64))
        .max(1e-300 * lam_diag_min.max(1.0));

    // 2. Stage 1 (Base-shift SPD Cholesky) + Stage 2 (9137 LOBPCG) + Indefinite-K ladder
    let mut cur_sym = Some(symbolic);
    let (fac, s_vec) = {
        let mut found: Option<(FaerSpdCholesky, Vec<f64>)> = None;

        // Helper closure to try factoring at `sigma_try`
        let try_factor = |sym_opt: &mut Option<FaerSymbolic>,
                          sigma_try: f64|
         -> Result<(FaerSpdCholesky, Vec<f64>), (FaerSymbolic, Vec<f64>, SymCsc<u32>)> {
            let s_v = build_equilibration_vec(&k_diag, &m_diag, &k_rmax, m_rmax, sigma_try);
            let k_sig_eq = union.build_shifted(k_aa, m_aa, sigma_try, Some(&s_v));
            let sym_taken = sym_opt.take().unwrap();
            let stats = sym_taken.stats;
            match FaerSpdCholesky::factorize(sym_taken, &k_sig_eq, par, memory_budget_bytes) {
                Ok(f) => Ok((f, s_v)),
                Err(NastranError::MemoryBudgetExceeded { .. }) => {
                    // Propagate budget error directly by returning a dummy; handled below
                    let sym_re = FaerSymbolic::analyze(&k_sig_eq, stats.ordering).unwrap();
                    Err((sym_re, s_v, k_sig_eq))
                }
                Err(_) => {
                    // Rebuild symbolic cheaply only if needed; actually keep pattern cached!
                    let sym_re = FaerSymbolic::analyze(&k_sig_eq, stats.ordering).unwrap();
                    Err((sym_re, s_v, k_sig_eq))
                }
            }
        };

        // Check budget up front before any loop
        cur_sym
            .as_ref()
            .unwrap()
            .memory_estimate(par)
            .check_budget("DCMP", memory_budget_bytes)?;

        match try_factor(&mut cur_sym, sigma) {
            Ok(res) => found = Some(res),
            Err((sym_back, s_v, k_sig_eq)) => {
                // Stage 2: distinguish true massless mechanism (9137) from indefinite K
                let diag = stage2_lobpcg_diagnose(
                    &sym_back,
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
                        // Try jumping directly below detected negative eigenvalue first,
                        // then fall through to the 10x ladder.
                        cur_sym = Some(sym_back);
                        let mut sigma_try = (2.0 * min_rayleigh_lam).min(sigma * 10.0) - 1.0;
                        for _ in 0..12 {
                            if token.is_cancelled() {
                                return Err(NastranError::Cancelled);
                            }
                            match try_factor(&mut cur_sym, sigma_try) {
                                Ok(res) => {
                                    sigma = sigma_try;
                                    found = Some(res);
                                    break;
                                }
                                Err((sb, _, _)) => {
                                    cur_sym = Some(sb);
                                    sigma_try *= 10.0;
                                    if sigma_try.abs() > (1e4 * lam_diag_max).max(1e18) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    Stage2Diagnosis::NoMechanismFound => {
                        cur_sym = Some(sym_back);
                        let mut sigma_try = sigma;
                        for _ in 0..12 {
                            if token.is_cancelled() {
                                return Err(NastranError::Cancelled);
                            }
                            sigma_try *= 10.0;
                            if sigma_try.abs() > (1e4 * lam_diag_max).max(1e18) {
                                break;
                            }
                            match try_factor(&mut cur_sym, sigma_try) {
                                Ok(res) => {
                                    sigma = sigma_try;
                                    found = Some(res);
                                    break;
                                }
                                Err((sb, _, _)) => {
                                    cur_sym = Some(sb);
                                }
                            }
                        }
                    }
                }

                // Gershgorin lower-bound fallback push if ladder still failed
                if found.is_none() {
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
                        let sigma_gersh = 2.0 * gersh_min - 1.0;
                        if let Ok(res) = try_factor(&mut cur_sym, sigma_gersh) {
                            sigma = sigma_gersh;
                            found = Some(res);
                        }
                    }
                }
            }
        }

        match found {
            Some(pair) => pair,
            None => {
                return Err(NastranError::fatal_2101(
                    "READ",
                    "indefinite K_aa requires IndefiniteFactor (Phase 2) — SPD Cholesky failed across all base shifts.",
                ));
            }
        }
    };

    // 3. Set up m-set storage optimization when null(M) is coordinate-aligned
    let use_m_set = mass_info.coord_aligned_null && mass_info.m_indices.len() < na;
    let m_idx_opt: Option<&[usize]> = if use_m_set {
        Some(&mass_info.m_indices)
    } else {
        None
    };
    let n_store = m_idx_opt.map(|s| s.len()).unwrap_or(na);

    // Block size b = min(MAXSET, rank(M))
    let maxset = eigrl.maxset.clamp(1, 16);
    let b = maxset.min(mass_info.rank_bound).max(1);
    let target_with_guard = (nd_req + b.min(4)).min(mass_info.rank_bound);
    let m_max = (4 * target_with_guard + 4 * b)
        .clamp(4 * b, 180)
        .min(mass_info.rank_bound.max(b));

    let init_buf_cols = b.max(target_with_guard);
    let mut solve_buf = (init_buf_cols, fac.solve_scratch_buffer(init_buf_cols));
    let mut rng = DetRng::new(seed);

    // Locked converged eigenvectors (in storage coordinates) and their M-products
    let mut q_locked: Vec<Mat<f64>> = Vec::new();
    let mut mq_locked: Vec<Mat<f64>> = Vec::new();
    let mut locked_thetas: Vec<f64> = Vec::new();
    let mut n_locked = 0usize;

    // Active basis blocks Q_active, MQ_active, and AQ_active (= A_sigma * Q_active)
    let mut q_active: Vec<Mat<f64>> = Vec::new();
    let mut mq_active: Vec<Mat<f64>> = Vec::new();
    let mut aq_active: Vec<Mat<f64>> = Vec::new();

    let m_scale = m_abs_max.max(1e-300);

    // Helper: create a fresh starting block V = A_sigma * R, M-orthogonalized against locked+active
    let make_fresh_block = |rng: &mut DetRng,
                            q_locked: &[Mat<f64>],
                            mq_locked: &[Mat<f64>],
                            q_active: &[Mat<f64>],
                            mq_active: &[Mat<f64>],
                            solve_buf: &mut (usize, faer::dyn_stack::MemBuffer)|
     -> (Mat<f64>, Mat<f64>) {
        let r_mat = Mat::<f64>::from_fn(n_store, b, |_, _| rng.next_normal());
        let mr = apply_mass(m_aa, m_idx_opt, r_mat.as_ref());
        let (mut v, _) =
            apply_shift_invert(&fac, &s_vec, m_aa, m_idx_opt, mr.as_ref(), solve_buf, false);
        let mut mv = apply_mass(m_aa, m_idx_opt, v.as_ref());
        m_orthogonalize(&mut v, &mut mv, q_locked, mq_locked);
        m_orthogonalize(&mut v, &mut mv, q_active, mq_active);
        m_orthonormalize_block(m_aa, m_idx_opt, m_scale, v.as_ref(), mv.as_ref())
    };

    // Initialize Q_1
    let (q1, mq1) = make_fresh_block(
        &mut rng,
        &q_locked,
        &mq_locked,
        &q_active,
        &mq_active,
        &mut solve_buf,
    );
    if q1.ncols() == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Block Lanczos failed to initialize starting subspace (rank 0).",
        ));
    }
    let (aq1, _) =
        apply_shift_invert(&fac, &s_vec, m_aa, m_idx_opt, mq1.as_ref(), &mut solve_buf, false);
    q_active.push(q1);
    mq_active.push(mq1);
    aq_active.push(aq1);

    let max_outer_steps = (8 * (target_with_guard / b + 4)).clamp(40, 240);
    let ritz_tol = 1e-11f64;

    for step in 0..max_outer_steps {
        if token.is_cancelled() {
            return Err(NastranError::Cancelled);
        }
        if n_locked >= target_with_guard {
            break;
        }

        // Expand Krylov basis using at most `b` columns from the latest AQ block
        // (keeps each step a crisp degree-1 block Krylov expansion of width <= b).
        let last_aq = aq_active.last().unwrap();
        let expand_w = last_aq.ncols().min(b);
        let mut v_next = Mat::<f64>::zeros(n_store, expand_w);
        for c in 0..expand_w {
            for r in 0..n_store {
                v_next[(r, c)] = last_aq[(r, c)];
            }
        }
        let mut mv_next = apply_mass(m_aa, m_idx_opt, v_next.as_ref());
        m_orthogonalize(&mut v_next, &mut mv_next, &q_locked, &mq_locked);
        m_orthogonalize(&mut v_next, &mut mv_next, &q_active, &mq_active);
        let (mut q_new, mut mq_new) =
            m_orthonormalize_block(m_aa, m_idx_opt, m_scale, v_next.as_ref(), mv_next.as_ref());

        // If invariant subspace deflated (e.g. after exhausting 7 of 12 disconnected RB modes!),
        // inject a fresh random block M-orthogonalized against all locked + active vectors.
        if q_new.ncols() == 0 {
            let (qf, mqf) = make_fresh_block(
                &mut rng,
                &q_locked,
                &mq_locked,
                &q_active,
                &mq_active,
                &mut solve_buf,
            );
            q_new = qf;
            mq_new = mqf;
        }

        let exhausted = q_new.ncols() == 0;
        if !exhausted {
            let (aq_new, _) = apply_shift_invert(
                &fac,
                &s_vec,
                m_aa,
                m_idx_opt,
                mq_new.as_ref(),
                &mut solve_buf,
                false,
            );
            q_active.push(q_new);
            mq_active.push(mq_new);
            aq_active.push(aq_new);
        }

        let active_dim: usize = q_active.iter().map(|m| m.ncols()).sum();
        let is_last_step = step + 1 == max_outer_steps;
        let should_project = exhausted
            || is_last_step
            || active_dim >= m_max
            || (active_dim >= (target_with_guard - n_locked) + b && step % 2 == 1);

        if !should_project {
            continue;
        }

        // Rayleigh–Ritz projection on active basis: H = Q^T * M * (A_sigma Q) = (MQ)^T * AQ
        let q_mat = hstack(n_store, &q_active);
        let mq_mat = hstack(n_store, &mq_active);
        let aq_mat = hstack(n_store, &aq_active);
        let h = symmetrize_dense(tmul(mq_mat.as_ref(), aq_mat.as_ref()).as_ref());
        let eig = sym_eigen(h.as_ref()).ok_or_else(|| {
            NastranError::fatal_2101("READ", "Dense Rayleigh-Ritz eigensolve failed in Lanczos.")
        })?;
        let s = &eig.s;
        let u = eig.u.as_ref();

        // Sort Ritz values descending by theta (largest theta => smallest lambda = sigma + 1/theta)
        let mut ritz_ord: Vec<usize> = (0..active_dim).collect();
        ritz_ord.sort_by(|&a, &c| s[c].total_cmp(&s[a]));

        // Compute exact M-norm Ritz residual for top candidates: ||A_sigma y - theta y||_M / |theta|
        let need = target_with_guard - n_locked;
        let check_count = (need + b).min(active_dim);
        let mut newly_conv: Vec<usize> = Vec::new();
        let mut keep_unconv: Vec<usize> = Vec::new();

        for (rank_i, &col_i) in ritz_ord.iter().enumerate() {
            let theta = s[col_i];
            if theta <= 0.0 {
                continue;
            }
            if rank_i < check_count {
                // Residual in A_sigma-operator space: r = AQ * u - theta * Q * u
                let mut u_col = Mat::<f64>::zeros(active_dim, 1);
                for r in 0..active_dim {
                    u_col[(r, 0)] = u[(r, col_i)];
                }
                let y = mul(q_mat.as_ref(), u_col.as_ref());
                let ay = mul(aq_mat.as_ref(), u_col.as_ref());
                let mut res_v = Mat::<f64>::zeros(n_store, 1);
                for r in 0..n_store {
                    res_v[(r, 0)] = ay[(r, 0)] - theta * y[(r, 0)];
                }
                let m_res = apply_mass(m_aa, m_idx_opt, res_v.as_ref());
                let mut r_m2 = 0.0f64;
                for r in 0..n_store {
                    r_m2 += res_v[(r, 0)] * m_res[(r, 0)];
                }
                let rel_ritz = r_m2.max(0.0).sqrt() / theta.abs().max(1e-300);

                // Stage 1 -> Stage 2 floating-point mechanism screen: theta >> |1/sigma|
                if theta > 1e6 / sigma.abs().max(1e-300) {
                    let my = apply_mass(m_aa, m_idx_opt, y.as_ref());
                    let (_, full_y_opt) = apply_shift_invert(
                        &fac,
                        &s_vec,
                        m_aa,
                        m_idx_opt,
                        my.as_ref(),
                        &mut solve_buf,
                        true,
                    );
                    let cand_full = full_y_opt.unwrap();
                    let (rho_k, rho_m, _, _) = eval_mechanism_ratios(
                        k_aa,
                        m_aa,
                        &k_diag,
                        &m_diag,
                        &k_rmax,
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

                // Lock contiguous converged Ritz pairs from the top (or any tightly converged pair
                // when exhausted)
                if rel_ritz <= ritz_tol && (newly_conv.len() == rank_i || exhausted) {
                    newly_conv.push(col_i);
                    continue;
                }
            }
            keep_unconv.push(col_i);
        }

        // Lock converged Ritz vectors in f64
        if !newly_conv.is_empty() {
            let k_lock = newly_conv.len();
            let mut u_lock = Mat::<f64>::zeros(active_dim, k_lock);
            for (dst, &src) in newly_conv.iter().enumerate() {
                locked_thetas.push(s[src]);
                for r in 0..active_dim {
                    u_lock[(r, dst)] = u[(r, src)];
                }
            }
            let mut y_lock = mul(q_mat.as_ref(), u_lock.as_ref());
            let mut my_lock = mul(mq_mat.as_ref(), u_lock.as_ref());
            m_orthogonalize(&mut y_lock, &mut my_lock, &q_locked, &mq_locked);
            let (ql, mql) =
                m_orthonormalize_block(m_aa, m_idx_opt, m_scale, y_lock.as_ref(), my_lock.as_ref());
            n_locked += ql.ncols();
            if ql.ncols() > 0 {
                q_locked.push(ql);
                mq_locked.push(mql);
            }
        }

        if n_locked >= target_with_guard || exhausted || is_last_step {
            // If exhausted or at final step before locking all desired modes, also take best remaining Ritz vectors
            if (exhausted || is_last_step) && n_locked < target_with_guard && !keep_unconv.is_empty() {
                let take = (target_with_guard - n_locked).min(keep_unconv.len());
                let mut u_rem = Mat::<f64>::zeros(active_dim, take);
                for (dst, &src) in keep_unconv.iter().take(take).enumerate() {
                    locked_thetas.push(s[src]);
                    for r in 0..active_dim {
                        u_rem[(r, dst)] = u[(r, src)];
                    }
                }
                let mut y_rem = mul(q_mat.as_ref(), u_rem.as_ref());
                let mut my_rem = mul(mq_mat.as_ref(), u_rem.as_ref());
                m_orthogonalize(&mut y_rem, &mut my_rem, &q_locked, &mq_locked);
                let (ql, mql) =
                    m_orthonormalize_block(m_aa, m_idx_opt, m_scale, y_rem.as_ref(), my_rem.as_ref());
                n_locked += ql.ncols();
                if ql.ncols() > 0 {
                    q_locked.push(ql);
                    mq_locked.push(mql);
                }
            }
            if n_locked >= target_with_guard || exhausted || is_last_step {
                break;
            }
        }

        // Wu–Simon thick restart ONLY when active basis reaches m_max (keep locked vectors
        // deflated cleanly; retain Ritz vectors + explicit Krylov residual block!)
        if active_dim >= m_max {
            let keep_max = ((target_with_guard - n_locked) + 2 * b)
                .min(m_max / 2)
                .min(keep_unconv.len());
            // Save the newest Krylov residual directions before clearing active basis
            let last_aq_saved = aq_active.last().unwrap().clone();
            q_active.clear();
            mq_active.clear();
            aq_active.clear();

            if keep_max > 0 {
                let mut u_keep = Mat::<f64>::zeros(active_dim, keep_max);
                for (dst, &src) in keep_unconv.iter().take(keep_max).enumerate() {
                    for r in 0..active_dim {
                        u_keep[(r, dst)] = u[(r, src)];
                    }
                }
                let mut yk = mul(q_mat.as_ref(), u_keep.as_ref());
                let mut myk = mul(mq_mat.as_ref(), u_keep.as_ref());
                m_orthogonalize(&mut yk, &mut myk, &q_locked, &mq_locked);
                let (qk, mqk) =
                    m_orthonormalize_block(m_aa, m_idx_opt, m_scale, yk.as_ref(), myk.as_ref());
                if qk.ncols() > 0 {
                    let (aqk, _) = apply_shift_invert(
                        &fac,
                        &s_vec,
                        m_aa,
                        m_idx_opt,
                        mqk.as_ref(),
                        &mut solve_buf,
                        false,
                    );
                    q_active.push(qk);
                    mq_active.push(mqk);
                    aq_active.push(aqk);
                }
            }

            // Append the Krylov residual block orthogonalized against locked + kept Ritz vectors
            let rw = last_aq_saved.ncols().min(b);
            let mut r_blk = Mat::<f64>::zeros(n_store, rw);
            for c in 0..rw {
                for r in 0..n_store {
                    r_blk[(r, c)] = last_aq_saved[(r, c)];
                }
            }
            let mut mr_blk = apply_mass(m_aa, m_idx_opt, r_blk.as_ref());
            m_orthogonalize(&mut r_blk, &mut mr_blk, &q_locked, &mq_locked);
            m_orthogonalize(&mut r_blk, &mut mr_blk, &q_active, &mq_active);
            let (qr, mqr) =
                m_orthonormalize_block(m_aa, m_idx_opt, m_scale, r_blk.as_ref(), mr_blk.as_ref());
            if qr.ncols() > 0 {
                let (aqr, _) = apply_shift_invert(
                    &fac,
                    &s_vec,
                    m_aa,
                    m_idx_opt,
                    mqr.as_ref(),
                    &mut solve_buf,
                    false,
                );
                q_active.push(qr);
                mq_active.push(mqr);
                aq_active.push(aqr);
            }

            // Ensure active basis is non-empty for the next expansion step
            if q_active.is_empty() {
                let (qf, mqf) = make_fresh_block(
                    &mut rng,
                    &q_locked,
                    &mq_locked,
                    &q_active,
                    &mq_active,
                    &mut solve_buf,
                );
                if qf.ncols() == 0 {
                    break;
                }
                let (aqf, _) = apply_shift_invert(
                    &fac,
                    &s_vec,
                    m_aa,
                    m_idx_opt,
                    mqf.as_ref(),
                    &mut solve_buf,
                    false,
                );
                q_active.push(qf);
                mq_active.push(mqf);
                aq_active.push(aqf);
            }
        } else if !newly_conv.is_empty() {
            // Deflate newly locked directions out of the current active basis without restarting,
            // keeping the last Krylov frontier block intact!
            let keep_count = keep_unconv.len();
            let last_aq_saved = aq_active.last().unwrap().clone();
            q_active.clear();
            mq_active.clear();
            aq_active.clear();
            if keep_count > 0 {
                let mut u_keep = Mat::<f64>::zeros(active_dim, keep_count);
                for (dst, &src) in keep_unconv.iter().enumerate() {
                    for r in 0..active_dim {
                        u_keep[(r, dst)] = u[(r, src)];
                    }
                }
                let mut yk = mul(q_mat.as_ref(), u_keep.as_ref());
                let mut myk = mul(mq_mat.as_ref(), u_keep.as_ref());
                m_orthogonalize(&mut yk, &mut myk, &q_locked, &mq_locked);
                let (qk, mqk) =
                    m_orthonormalize_block(m_aa, m_idx_opt, m_scale, yk.as_ref(), myk.as_ref());
                if qk.ncols() > 0 {
                    let (aqk, _) = apply_shift_invert(
                        &fac,
                        &s_vec,
                        m_aa,
                        m_idx_opt,
                        mqk.as_ref(),
                        &mut solve_buf,
                        false,
                    );
                    q_active.push(qk);
                    mq_active.push(mqk);
                    aq_active.push(aqk);
                }
            }
            let rw = last_aq_saved.ncols().min(b);
            let mut r_blk = Mat::<f64>::zeros(n_store, rw);
            for c in 0..rw {
                for r in 0..n_store {
                    r_blk[(r, c)] = last_aq_saved[(r, c)];
                }
            }
            let mut mr_blk = apply_mass(m_aa, m_idx_opt, r_blk.as_ref());
            m_orthogonalize(&mut r_blk, &mut mr_blk, &q_locked, &mq_locked);
            m_orthogonalize(&mut r_blk, &mut mr_blk, &q_active, &mq_active);
            let (qr, mqr) =
                m_orthonormalize_block(m_aa, m_idx_opt, m_scale, r_blk.as_ref(), mr_blk.as_ref());
            if qr.ncols() > 0 {
                let (aqr, _) = apply_shift_invert(
                    &fac,
                    &s_vec,
                    m_aa,
                    m_idx_opt,
                    mqr.as_ref(),
                    &mut solve_buf,
                    false,
                );
                q_active.push(qr);
                mq_active.push(mqr);
                aq_active.push(aqr);
            } else if q_active.is_empty() {
                let (qf, mqf) = make_fresh_block(
                    &mut rng,
                    &q_locked,
                    &mq_locked,
                    &q_active,
                    &mq_active,
                    &mut solve_buf,
                );
                if qf.ncols() == 0 {
                    break;
                }
                let (aqf, _) = apply_shift_invert(
                    &fac,
                    &s_vec,
                    m_aa,
                    m_idx_opt,
                    mqf.as_ref(),
                    &mut solve_buf,
                    false,
                );
                q_active.push(qf);
                mq_active.push(mqf);
                aq_active.push(aqf);
            }
        }
    }

    // 4. Ritz purification (one batched FBS -> also recovers exact full na z-entries!)
    //    followed by MANDATORY small dense Rayleigh–Ritz projection (X^T K X) c = lam (X^T M X) c
    let y_all = hstack(n_store, &q_locked);
    let my_all = hstack(n_store, &mq_locked);
    let n_cand = y_all.ncols();
    if n_cand == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Sparse Block Lanczos converged 0 eigenpairs.",
        ));
    }

    let mut purify_buf = (n_cand, fac.solve_scratch_buffer(n_cand));
    let (_, x_full_opt) = apply_shift_invert(
        &fac,
        &s_vec,
        m_aa,
        m_idx_opt,
        my_all.as_ref(),
        &mut purify_buf,
        true,
    );
    let mut x_full = x_full_opt.unwrap();

    // Scale each purified column to unit M-norm (equivalent to multiplying by Theta^{-1})
    // so X^T M X has condition number ~1 instead of (theta_max / theta_min)^2!
    let mut mx = Mat::<f64>::zeros(na, n_cand);
    m_aa.spmv_dense(x_full.as_ref(), mx.as_mut());
    for c in 0..n_cand {
        let mut xmx = 0.0f64;
        for r in 0..na {
            xmx += x_full[(r, c)] * mx[(r, c)];
        }
        if xmx > 1e-300 {
            let inv = 1.0 / xmx.sqrt();
            for r in 0..na {
                x_full[(r, c)] *= inv;
                mx[(r, c)] *= inv;
            }
        }
    }

    // Small dense Rayleigh–Ritz on purified block X (n_cand x n_cand)
    let mut kx = Mat::<f64>::zeros(na, n_cand);
    k_aa.spmv_dense(x_full.as_ref(), kx.as_mut());

    let k_proj = symmetrize_dense(tmul(x_full.as_ref(), kx.as_ref()).as_ref());
    let m_proj = symmetrize_dense(tmul(x_full.as_ref(), mx.as_ref()).as_ref());
    let (rr_lams, rr_vecs) = dense_generalized_eigh_spd(k_proj.as_ref(), m_proj.as_ref())?;
    let phi_all = mul(x_full.as_ref(), rr_vecs.as_ref());

    // 5. Sort ascending, classify RB modes, apply band/ND filter & RB-safe residual gate
    let mut order: Vec<usize> = (0..rr_lams.len()).collect();
    order.sort_by(|&a, &c| rr_lams[a].total_cmp(&rr_lams[c]));

    let sigma_v2_high = eigrl.v2.map(|v2| freq_to_eig_bound(v2, sigma, false));
    let sigma_v1_low = eigrl.v1.map(|v1| freq_to_eig_bound(v1, sigma, true));

    let mut kept: Vec<usize> = Vec::new();
    for &idx in &order {
        let lam = rr_lams[idx];
        if let Some(sv1) = sigma_v1_low
            && lam < sv1
        {
            continue;
        }
        if let Some(sv2) = sigma_v2_high
            && lam > sv2
        {
            continue;
        }
        kept.push(idx);
    }
    if let Some(nd) = eigrl.nd {
        kept.truncate(nd);
    }

    let n_ext = kept.len();
    let mut eigenvalues = Vec::with_capacity(n_ext);
    let mut phi_a = Mat::<f64>::zeros(na, n_ext);
    for (dst, &src) in kept.iter().enumerate() {
        eigenvalues.push(rr_lams[src]);
        for r in 0..na {
            phi_a[(r, dst)] = phi_all[(r, src)];
        }
    }

    // Compute K * Phi_a and M * Phi_a once for RB classification + residuals
    let mut k_phi = Mat::<f64>::zeros(na, n_ext);
    let mut m_phi = Mat::<f64>::zeros(na, n_ext);
    if n_ext > 0 {
        k_aa.spmv_dense(phi_a.as_ref(), k_phi.as_mut());
        m_aa.spmv_dense(phi_a.as_ref(), m_phi.as_mut());
    }

    let rb_basis = ComponentRbBasis::build(k_aa, d_a);
    let k_frob = k_aa.frobenius_norm();
    let m_frob = m_aa.frobenius_norm();

    let mut is_rigid_body = Vec::with_capacity(n_ext);
    let mut is_negative_eig = Vec::with_capacity(n_ext);
    let mut residuals = Vec::with_capacity(n_ext);
    let mut extraction_order = vec![0usize; n_ext];

    let mut theta_ord: Vec<(usize, f64)> = (0..n_ext)
        .map(|i| (i, 1.0 / (eigenvalues[i] - sigma).abs().max(1e-300)))
        .collect();
    theta_ord.sort_by(|a, c| c.1.total_cmp(&a.1));
    for (rank0, &(orig, _)) in theta_ord.iter().enumerate() {
        extraction_order[orig] = rank0 + 1;
    }

    for c in 0..n_ext {
        let lam = eigenvalues[c];
        let mut strain_num = 0.0;
        let mut strain_den = 0.0;
        let mut phi_norm2 = 0.0;
        let mut res2 = 0.0;
        let mut mphi2 = 0.0;

        for r in 0..na {
            let p = phi_a[(r, c)];
            let kp = k_phi[(r, c)];
            let mp = m_phi[(r, c)];
            strain_num += p * kp;
            strain_den += k_diag[r].abs() * p * p;
            phi_norm2 += p * p;
            let d = kp - lam * mp;
            res2 += d * d;
            mphi2 += mp * mp;
        }
        let phi_norm = phi_norm2.sqrt();
        let res_norm = res2.sqrt();
        let global_res = res_norm / ((k_frob + lam.abs() * m_frob) * phi_norm).max(1e-300);
        residuals.push(global_res);

        let eta = if strain_den > 0.0 {
            strain_num.abs() / strain_den
        } else {
            0.0
        };
        let mut rb = eta <= 1e-11;
        if rb && let Some(ref basis) = rb_basis {
            let r_kin = basis.relative_kinematic_error(|r| phi_a[(r, c)], phi_norm);
            rb &= r_kin <= 1e-4;
        }
        is_rigid_body.push(rb);
        is_negative_eig.push(lam < 0.0 && !rb);

        // RB-safe acceptance gate: global residual on ALL modes, mode-relative ONLY on elastic
        // modes (with IEEE-754 machine-precision floor: if global_res <= 1e-13, the eigenvector
        // is already at floating-point roundoff of K*phi even on high-aspect-ratio slender meshes).
        if global_res > 1e-6 {
            return Err(NastranError::fatal_2101(
                "READ",
                format!(
                    "Sparse Block Lanczos mode {} failed global residual gate ({global_res:.2e} > 1e-6).",
                    c + 1
                ),
            ));
        }
        if !rb && global_res > 1e-13 {
            let mode_denom = (lam.abs() * mphi2.sqrt())
                .max(1e-12 * k_frob * phi_norm)
                .max(1e-300);
            let mode_rel = res_norm / mode_denom;
            if mode_rel > 1e-6 {
                return Err(NastranError::fatal_2101(
                    "READ",
                    format!(
                        "Sparse Block Lanczos elastic mode {} (lam={lam:.4e}, sigma={sigma:.4e}, n_cand={n_cand}, m_rank={}, global_res={global_res:.2e}) failed mode-relative residual gate ({mode_rel:.2e} > 1e-6).",
                        c + 1,
                        mass_info.rank_bound
                    ),
                ));
            }
        }
    }

    // Explicitly drop Step 8 sparse factor before returning!
    drop(fac);

    let solver_used = if use_m_set {
        format!("faer SpdFactor + Thick-Restart Block Lanczos (b={b}, m-set optimized)")
    } else {
        format!("faer SpdFactor + Thick-Restart Block Lanczos (b={b})")
    };

    Ok(ReadOutput {
        eigenvalues,
        phi_a,
        extraction_order,
        solver_used,
        shift_used: sigma,
        sturm_low_count: 0,
        sturm_high_count: None,
        sturm_high_shift: None,
        sturm_status: SturmStatus::LowerCertified,
        sturm_detail: format!(
            "LOWER_CERTIFIED (nu({sigma:.3e})=0 via SpdFactor Cholesky; {n_ext} modes extracted; upper Sturm requires IndefiniteFactor Phase 2)"
        ),
        is_rigid_body,
        is_negative_eig,
        residuals,
    })
}

/// Default core ordering locked by Phase 0 spike (`node-METIS` when enabled, else `faer-AMD`).
#[inline]
pub fn default_core_ordering() -> OrderingKind {
    #[cfg(feature = "metis")]
    {
        OrderingKind::NodeCompressedMetis
    }
    #[cfg(not(feature = "metis"))]
    {
        OrderingKind::Amd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_op_matches_the_sparse_product() {
        let n = 5000;
        let diagonal = |i: usize| if i % 6 < 3 { 1.0 + (i % 7) as f64 } else { 0.0 };
        let lumped: Vec<(u32, u32, f64)> = (0..n).map(|i| (i as u32, i as u32, diagonal(i))).collect();
        let mut coupled = lumped.clone();
        coupled.extend((6..n).filter(|&i| i % 6 < 3).map(|i| (i as u32, i as u32 - 6, 0.1 + (i % 5) as f64)));
        let with_mass: Vec<usize> = (0..n).filter(|i| i % 6 < 3).collect();
        for (triplets, is_diagonal) in [(&lumped, true), (&coupled, false)] {
            let m = SymCsc::<u32>::from_triplets(n, triplets, false);
            for idx in [None, Some(with_mass.as_slice())] {
                let op = MassOp::new(&m, idx);
                assert_eq!(op.is_diagonal, is_diagonal && idx.is_some());
                let rows = idx.map_or(n, |i| i.len());
                for k in [1, 8, 11] {
                    let v = Mat::<f64>::from_fn(rows, k, |i, j| ((i * (j + 2)) as f64 * 0.37).sin());
                    let diff = op.apply(v.as_ref()) - apply_mass(&m, idx, v.as_ref());
                    assert!(diff.norm_max() <= 1e-14, "{k} columns");
                }
            }
        }
    }
}
