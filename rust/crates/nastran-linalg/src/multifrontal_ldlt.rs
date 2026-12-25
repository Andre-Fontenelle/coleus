//! Pure-Rust Duff–Reid Delayed-Pivot Multifrontal $L B L^T$ (`MultifrontalLdlt`)
//! implementing [`IndefiniteFactor`] with certified exact Sylvester inertia.
//!
//! Reuses `faer` 0.24's `node-METIS` symbolic supernodal elimination tree and
//! `faer`'s SIMD GEMM (`faer::linalg::matmul::matmul`) for BLAS-3 frontal updates.
//!
//! Key properties:
//! - True inter-supernode **delayed pivoting**: any candidate column failing the
//!   Duff–Reid threshold test (`u = 0.01`) for both 1×1 and 2×2 Bunch–Kaufman pivots
//!   is deferred into the parent supernode's frontal matrix rather than perturbed.
//! - **Exact Sylvester inertia** `(n_pos, n_neg, n_zero)` computed directly from
//!   exact 1×1 and 2×2 pivots across all fronts; `inertia()` returns `None`
//!   (`UNCERTIFIED`) if any zero/regularized pivot occurs.
//! - Independent branches of the tree are eliminated in parallel, with the same result for any
//!   number of threads.
//! - Symbolic pre-allocation `MemoryBudgetEstimate` checked before numeric allocation.

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::perm::PermRef;
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use nastran_core::{Inertia, NastranError};
use rayon::prelude::*;

use crate::factor::{IndefiniteFactor, MemoryBudgetEstimate};
use crate::ordering::{OrderingKind, compute_custom_ordering};
use crate::sym_csc::SymCsc;

/// Default Duff–Reid pivoting threshold (as in MA57).
pub const DUFF_REID_THRESHOLD: f64 = 0.01;

/// Panel size for blocked BLAS-3 trailing updates inside large frontal matrices.
const PANEL_BLOCK: usize = 64;

/// Reusable symbolic multifrontal assembly tree built from `faer`'s supernodal analysis.
#[derive(Debug)]
pub struct MultifrontalSymbolic {
    pub nrows: usize,
    pub perm_fwd: Vec<u32>,
    pub perm_inv: Vec<u32>,
    pub n_supernodes: usize,
    pub s_begin: Vec<u32>,
    pub s_end: Vec<u32>,
    pub col_ptr_row: Vec<u32>,
    pub row_idx: Vec<u32>,
    /// Parent supernode index (`u32::MAX` for root supernodes).
    pub parent: Vec<u32>,
    /// Children supernodes per supernode (in post-order).
    pub children: Vec<Vec<u32>>,
    /// Symbolic factor value count (`sum_s front_rows_s * k_s`).
    pub symbolic_nnz_factor: usize,
    /// Estimated peak contribution-stack + active-front bytes along DFS traversal.
    pub estimated_workspace_bytes: usize,
    pub ordering: OrderingKind,
}

impl MultifrontalSymbolic {
    /// Compute fill-reducing ordering and build the supernodal assembly tree.
    pub fn analyze(a: &SymCsc<u32>, ordering: OrderingKind) -> Result<Self, NastranError> {
        let n = a.nrows;
        let custom_perm = compute_custom_ordering(a, ordering)?;

        let mut sym_params = CholeskySymbolicParams::default();
        // Force supernodal structure so every model uses the unified assembly tree.
        sym_params.supernodal_flop_ratio_threshold = SupernodalThreshold::FORCE_SUPERNODAL;

        let ord_u32 = match (&ordering, &custom_perm) {
            (OrderingKind::Amd, _) => SymmetricOrdering::Amd,
            (_, Some(p)) => SymmetricOrdering::Custom(PermRef::new_checked(&p.fwd, &p.inv, n)),
            (_, None) => SymmetricOrdering::Amd,
        };

        let sym: SymbolicCholesky<u32> =
            factorize_symbolic_cholesky(a.as_faer_symbolic(), Side::Lower, ord_u32, sym_params)
                .map_err(|e| {
                    NastranError::fatal_2101(
                        "DCMP",
                        format!("Multifrontal symbolic analysis failed: {e:?}"),
                    )
                })?;

        let (perm_fwd, perm_inv) = match sym.perm() {
            Some(p) => (p.arrays().0.to_vec(), p.arrays().1.to_vec()),
            None => ((0..n as u32).collect(), (0..n as u32).collect()),
        };

        let SymbolicCholeskyRaw::Supernodal(sup) = sym.raw() else {
            return Err(NastranError::fatal_2101(
                "DCMP",
                "Expected supernodal symbolic Cholesky structure.",
            ));
        };

        let n_super = sup.n_supernodes();
        let s_begin = sup.supernode_begin().to_vec();
        let s_end = sup.supernode_end().to_vec();

        // Map each permuted column -> owning supernode
        let mut col_to_super = vec![0u32; n];
        for s in 0..n_super {
            for c in s_begin[s] as usize..s_end[s] as usize {
                col_to_super[c] = s as u32;
            }
        }

        // Copy compact per-supernode off-diagonal sorted row patterns
        let mut col_ptr_row = Vec::with_capacity(n_super + 1);
        let mut row_idx = Vec::new();
        col_ptr_row.push(0u32);
        let mut parent = vec![u32::MAX; n_super];
        let mut children = vec![Vec::new(); n_super];

        let mut sym_nnz_factor = 0usize;
        for s in 0..n_super {
            let sn = sup.supernode(s);
            let pat = sn.pattern();
            let k_s = (s_end[s] - s_begin[s]) as usize;
            let m_f = k_s + pat.len();
            sym_nnz_factor = sym_nnz_factor.saturating_add(m_f * k_s);
            if !pat.is_empty() {
                // Pattern is sorted; pat[0] is the smallest off-diagonal row => parent supernode!
                let p_s = col_to_super[pat[0] as usize];
                debug_assert!(p_s as usize > s, "supernodes must be in post-order");
                parent[s] = p_s;
                children[p_s as usize].push(s as u32);
            }
            row_idx.extend_from_slice(pat);
            col_ptr_row.push(row_idx.len() as u32);
        }

        // Simulate exact post-order peak total memory (accumulated factor + live stack + current front + cb)
        let perm_a_bytes = a.nnz_lower() * (size_of::<f64>() + size_of::<u32>())
            + (n + 1) * size_of::<u32>();
        let mut stack_bytes = 0usize;
        let mut accum_factor_bytes = 0usize;
        let mut peak_total_bytes = perm_a_bytes;
        let mut peak_workspace_only = perm_a_bytes;
        let mut child_cb_bytes = vec![0usize; n_super];

        for s in 0..n_super {
            let k_s = (s_end[s] - s_begin[s]) as usize;
            let r_s = (col_ptr_row[s + 1] - col_ptr_row[s]) as usize;
            let m_f = k_s + r_s;
            let front_bytes = m_f * m_f * size_of::<f64>();
            let l_bytes = m_f * k_s * size_of::<f64>()
                + m_f * size_of::<u32>()
                + 2 * k_s * size_of::<f64>();
            // Peak 1: front F allocated while children are still live on stack
            let ws_1 = perm_a_bytes
                .saturating_add(stack_bytes)
                .saturating_add(front_bytes);
            peak_workspace_only = peak_workspace_only.max(ws_1);
            peak_total_bytes = peak_total_bytes.max(accum_factor_bytes.saturating_add(ws_1));

            // Children consumed and dropped before L & CB are extracted
            for &ch in &children[s] {
                stack_bytes = stack_bytes.saturating_sub(child_cb_bytes[ch as usize]);
            }

            // Peak 2: front F + panel W21 + newly extracted l_vals + newly extracted cb_vals live together
            let panel_bytes = m_f * PANEL_BLOCK.min(k_s) * size_of::<f64>();
            let cb_b = if parent[s] != u32::MAX && r_s > 0 {
                r_s * r_s * size_of::<f64>()
            } else {
                0
            };
            let ws_2 = perm_a_bytes
                .saturating_add(stack_bytes)
                .saturating_add(front_bytes)
                .saturating_add(panel_bytes.max(cb_b));
            peak_workspace_only = peak_workspace_only.max(ws_2);
            peak_total_bytes = peak_total_bytes
                .max(accum_factor_bytes.saturating_add(l_bytes).saturating_add(ws_2));

            accum_factor_bytes = accum_factor_bytes.saturating_add(l_bytes);
            if cb_b > 0 {
                child_cb_bytes[s] = cb_b;
                stack_bytes = stack_bytes.saturating_add(cb_b);
            }
        }
        // Final factor + perm_a before perm_a drops
        let final_factor_bytes = sym_nnz_factor.saturating_mul(size_of::<f64>());
        let extra_above_factor = peak_total_bytes.saturating_sub(final_factor_bytes);

        Ok(Self {
            nrows: n,
            perm_fwd,
            perm_inv,
            n_supernodes: n_super,
            s_begin,
            s_end,
            col_ptr_row,
            row_idx,
            parent,
            children,
            symbolic_nnz_factor: sym_nnz_factor,
            estimated_workspace_bytes: extra_above_factor.max(peak_workspace_only.min(peak_total_bytes.saturating_sub(final_factor_bytes))),
            ordering,
        })
    }

    /// Pre-allocation symbolic memory estimate (`MemoryBudgetGuard` input).
    pub fn memory_estimate(&self) -> MemoryBudgetEstimate {
        let factor_values_bytes = self.symbolic_nnz_factor.saturating_mul(size_of::<f64>());
        let symbolic_bytes = (self.perm_fwd.len()
            + self.perm_inv.len()
            + self.s_begin.len()
            + self.s_end.len()
            + self.col_ptr_row.len()
            + self.row_idx.len()
            + self.parent.len())
            * size_of::<u32>();
        MemoryBudgetEstimate {
            factor_values_bytes,
            numeric_scratch_bytes: self.estimated_workspace_bytes,
            symbolic_bytes,
            factor_plus_workspace_bytes: factor_values_bytes
                .saturating_add(self.estimated_workspace_bytes),
        }
    }
}

/// Stored numeric factor for a single eliminated front.
#[derive(Debug)]
struct FrontFactor {
    /// Local row indices in permuted global ordering (`len = m_f`).
    /// First `n_piv` entries are the eliminated pivot rows (in pivot order).
    rows: Vec<u32>,
    /// Number of columns eliminated in this front (`<= cand_count`).
    n_piv: usize,
    /// Column-major `m_f x n_piv` unit-lower factor `L` (upper triangle unused, diagonal = 1).
    l_vals: Vec<f64>,
    /// Diagonal entries of 1×1 / 2×2 block-diagonal `B` (length = `n_piv`).
    piv_d: Vec<f64>,
    /// Subdiagonal entries of `B`: `0.0` for 1×1 pivot; `b = B[k+1, k]` at index `k` for 2×2 pivot.
    piv_sub: Vec<f64>,
}

/// Contribution block passed from a child supernode to its parent.
struct ContribBlock {
    /// Remaining permuted row indices (`n_delayed` delayed cols first, then update rows).
    rows: Vec<u32>,
    /// Number of leading entries in `rows` that are delayed pivot columns from the child.
    n_delayed: usize,
    /// Dense `m x m` column-major symmetric contribution block (lower triangle authoritative).
    vals: Vec<f64>,
}

/// Permute lower-triangle `SymCsc<u32>` into permuted lower-triangle CSC `P A P^T`.
fn permute_sym_lower(a: &SymCsc<u32>, perm_inv: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let n = a.nrows;
    let mut counts = vec![0usize; n];
    for j in 0..n {
        let pj = perm_inv[j] as usize;
        for idx in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            let pi = perm_inv[a.row_idx[idx] as usize] as usize;
            let c = pi.min(pj);
            counts[c] += 1;
        }
    }
    let mut col_ptr = vec![0u32; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + counts[j] as u32;
    }
    let total = col_ptr[n] as usize;
    let mut row_idx = vec![0u32; total];
    let mut values = vec![0.0f64; total];
    let mut cur: Vec<usize> = col_ptr[..n].iter().map(|&x| x as usize).collect();

    for j in 0..n {
        let pj = perm_inv[j];
        for idx in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            let pi = perm_inv[a.row_idx[idx] as usize];
            let (r, c) = if pi >= pj { (pi, pj) } else { (pj, pi) };
            let pos = cur[c as usize];
            row_idx[pos] = r;
            values[pos] = a.values[idx];
            cur[c as usize] = pos + 1;
        }
    }
    (col_ptr, row_idx, values)
}

/// Swap rows & columns `a` and `b` (`a < b`) in a symmetric column-major matrix `F` (`m x m`)
/// whose lower triangle is authoritative.
#[inline]
fn sym_swap_front(f: &mut [f64], m: usize, a: usize, b: usize) {
    if a == b {
        return;
    }
    debug_assert!(a < b);
    // 1. Diagonal entries
    f.swap(a * m + a, b * m + b);
    // 2. Entries in columns < a: rows a and b
    for j in 0..a {
        f.swap(j * m + a, j * m + b);
    }
    // 3. Entries strictly between a and b: col a row k <-> row b col k
    for k in (a + 1)..b {
        f.swap(a * m + k, k * m + b);
    }
    // 4. Entries below b: col a row i <-> col b row i
    for i in (b + 1)..m {
        f.swap(a * m + i, b * m + i);
    }
}

/// Pure-Rust Duff–Reid Delayed-Pivot Multifrontal $L B L^T$ factor implementing `IndefiniteFactor`.
pub struct MultifrontalLdlt {
    nrows: usize,
    perm_fwd: Vec<u32>,
    fronts: Vec<FrontFactor>,
    nnz_factor: usize,
    total_delayed_pivots: usize,
    inertia: Option<Inertia>,
    estimate: MemoryBudgetEstimate,
}

impl MultifrontalLdlt {
    /// Factor a symmetric (possibly indefinite) matrix `a` with Duff–Reid threshold pivoting
    /// (`threshold = DUFF_REID_THRESHOLD = 0.01`) and inter-supernode delayed pivots.
    pub fn factorize(
        sym: &MultifrontalSymbolic,
        a: &SymCsc<u32>,
        par: Par,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, NastranError> {
        Self::factorize_with_threshold(sym, a, DUFF_REID_THRESHOLD, par, memory_budget_bytes)
    }

    /// Factor with a custom Duff–Reid threshold `u in (0, 0.5]`.
    pub fn factorize_with_threshold(
        sym: &MultifrontalSymbolic,
        a: &SymCsc<u32>,
        threshold: f64,
        par: Par,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, NastranError> {
        Self::run(sym, a, threshold, par, memory_budget_bytes, true)
    }

    /// Only the inertia. The factor is not stored, so [`IndefiniteFactor::solve_in_place`] fails.
    pub fn inertia_only(
        sym: &MultifrontalSymbolic,
        a: &SymCsc<u32>,
        par: Par,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, NastranError> {
        Self::run(sym, a, DUFF_REID_THRESHOLD, par, memory_budget_bytes, false)
    }

    fn run(
        sym: &MultifrontalSymbolic,
        a: &SymCsc<u32>,
        threshold: f64,
        par: Par,
        memory_budget_bytes: Option<usize>,
        keep: bool,
    ) -> Result<Self, NastranError> {
        let n = sym.nrows;
        assert_eq!(a.nrows, n);

        let mut estimate = sym.memory_estimate();
        if keep {
            // Branches that are eliminated at the same time have more fronts alive. Measured on
            // solids and plates: up to 0.6 times the workspace with 4 threads, 1.6 with 8. Without
            // the factor, the total stays below the estimate for one thread.
            let more = estimate.numeric_scratch_bytes / 4 * (par.degree().clamp(1, 16) - 1);
            estimate.numeric_scratch_bytes += more;
            estimate.factor_plus_workspace_bytes = estimate.factor_plus_workspace_bytes.saturating_add(more);
        }
        estimate.check_budget("DCMP/LBLT", memory_budget_bytes)?;

        // Matrix scale for exact-zero detection (never regularize valid tiny pivots;
        // only detect exact structural/numeric zeros -> inertia = None!)
        let a_max = a
            .values
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        let zero_tol = 1e-300 * a_max.max(1.0);
        let pa = permute_sym_lower(a, &sym.perm_inv);

        // Multiply-adds of each subtree.
        let mut work = vec![0.0f64; sym.n_supernodes];
        for s in 0..sym.n_supernodes {
            let k = (sym.s_end[s] - sym.s_begin[s]) as f64;
            let m = k + (sym.col_ptr_row[s + 1] - sym.col_ptr_row[s]) as f64;
            work[s] += k * m * m;
            if sym.parent[s] != u32::MAX {
                work[sym.parent[s] as usize] += work[s];
            }
        }
        let total: f64 = (0..sym.n_supernodes).filter(|&s| sym.parent[s] == u32::MAX).map(|s| work[s]).sum();
        let min_work = (total * MIN_TASK_FRACTION).max(MIN_TASK_WORK);
        let elim = Elimination { sym, pa, threshold, zero_tol, keep, shared: par.degree() > 1, work, min_work };
        let roots: Vec<u32> = (0..sym.n_supernodes as u32).filter(|&s| sym.parent[s as usize] == u32::MAX).collect();
        let mut out = Eliminated::default();
        for (part, _) in elim.subtrees(&roots) {
            out.append(part);
        }
        out.fronts.sort_unstable_by_key(|f| f.0);

        let inertia = if out.perturbed || out.n_zero > 0 || (out.n_pos + out.n_neg != n) {
            None
        } else {
            Some(Inertia { pos: out.n_pos, neg: out.n_neg, zero: out.n_zero })
        };
        Ok(Self {
            nrows: n,
            perm_fwd: sym.perm_fwd.clone(),
            fronts: out.fronts.into_iter().map(|f| f.1).collect(),
            nnz_factor: out.nnz_factor,
            total_delayed_pivots: out.delayed_pivots,
            inertia,
            estimate,
        })
    }

    #[inline]
    pub fn delayed_pivots(&self) -> usize {
        self.total_delayed_pivots
    }

    #[inline]
    pub fn memory_estimate(&self) -> MemoryBudgetEstimate {
        self.estimate
    }
}

/// Subtrees with fewer multiply-adds than this are eliminated by one task.
const MIN_TASK_WORK: f64 = 2e7;
/// The same as a fraction of all work. It bounds the depth of the recursion by its inverse.
const MIN_TASK_FRACTION: f64 = 1.0 / 256.0;
/// Columns of one task in the update of a front.
const UPDATE_COLS: usize = 128;

/// What the elimination of some supernodes gives.
#[derive(Default)]
struct Eliminated {
    fronts: Vec<(u32, FrontFactor)>,
    nnz_factor: usize,
    n_pos: usize,
    n_neg: usize,
    n_zero: usize,
    perturbed: bool,
    delayed_pivots: usize,
}

impl Eliminated {
    fn append(&mut self, mut other: Self) {
        self.fronts.append(&mut other.fronts);
        self.nnz_factor += other.nnz_factor;
        self.n_pos += other.n_pos;
        self.n_neg += other.n_neg;
        self.n_zero += other.n_zero;
        self.perturbed |= other.perturbed;
        self.delayed_pivots += other.delayed_pivots;
    }
}

struct Elimination<'a> {
    sym: &'a MultifrontalSymbolic,
    pa: (Vec<u32>, Vec<u32>, Vec<f64>),
    threshold: f64,
    zero_tol: f64,
    /// Store the factor.
    keep: bool,
    /// Use several threads.
    shared: bool,
    /// Multiply-adds of each subtree.
    work: Vec<f64>,
    /// Subtrees with less work are eliminated by one task.
    min_work: f64,
}

impl Elimination<'_> {
    /// Eliminates the subtrees of `nodes`. The result has their order, whichever finishes first.
    fn subtrees(&self, nodes: &[u32]) -> Vec<(Eliminated, Option<ContribBlock>)> {
        // Many small subtrees share a task, and the scratch space that comes with it.
        let mut groups: Vec<&[u32]> = Vec::new();
        let (mut start, mut sum) = (0, 0.0);
        for (i, &s) in nodes.iter().enumerate() {
            sum += self.work[s as usize];
            if sum >= self.min_work || i + 1 == nodes.len() {
                groups.push(&nodes[start..=i]);
                (start, sum) = (i + 1, 0.0);
            }
        }
        let group = |g: &&[u32]| {
            let mut to_local = Vec::new();
            g.iter().map(|&s| self.subtree(s as usize, &mut to_local)).collect::<Vec<_>>()
        };
        let parts: Vec<Vec<_>> = if self.shared && groups.len() > 1 {
            groups.par_iter().with_max_len(1).map(group).collect()
        } else {
            groups.iter().map(group).collect()
        };
        parts.into_iter().flatten().collect()
    }

    fn subtree(&self, s: usize, to_local: &mut Vec<u32>) -> (Eliminated, Option<ContribBlock>) {
        let sym = self.sym;
        let mut out = Eliminated::default();
        if self.work[s] >= self.min_work {
            // A tree can be as deep as the matrix is large. So go down in a loop as long as only
            // one child is large, and recurse only where at least two large branches join.
            let mut path = vec![s as u32];
            loop {
                let children = &sym.children[path[path.len() - 1] as usize];
                let mut large = children.iter().filter(|&&c| self.work[c as usize] >= self.min_work);
                match (large.next(), large.next()) {
                    (Some(&c), None) => path.push(c),
                    _ => break,
                }
            }
            let mut below: Option<(u32, Option<ContribBlock>)> = None;
            for &node in path.iter().rev() {
                let on_path = below.as_ref().map(|b| b.0);
                let children = &sym.children[node as usize];
                let others: Vec<u32> = children.iter().copied().filter(|&c| Some(c) != on_path).collect();
                let mut parts = self.subtrees(&others).into_iter();
                // In the order of the children, on which the round-off depends.
                let mut cbs = Vec::with_capacity(children.len());
                for &c in children {
                    if Some(c) == on_path {
                        cbs.extend(below.take().and_then(|b| b.1));
                    } else if let Some((part, cb)) = parts.next() {
                        out.append(part);
                        cbs.extend(cb);
                    }
                }
                to_local.resize(sym.nrows, u32::MAX);
                below = Some((node, self.eliminate(node as usize, cbs, to_local, &mut out)));
            }
            return (out, below.and_then(|b| b.1));
        }
        // Children before parents, without recursion: a chain of supernodes can be long.
        to_local.resize(sym.nrows, u32::MAX);
        let mut order = vec![s as u32];
        let mut at = 0;
        while at < order.len() {
            order.extend(&sym.children[order[at] as usize]);
            at += 1;
        }
        order.sort_unstable();
        let mut child_cbs: Vec<Option<ContribBlock>> = order.iter().map(|_| None).collect();
        for i in 0..order.len() {
            let node = order[i] as usize;
            let cbs = sym.children[node]
                .iter()
                .filter_map(|ch| child_cbs[order.binary_search(ch).unwrap()].take())
                .collect();
            child_cbs[i] = self.eliminate(node, cbs, to_local, &mut out);
        }
        (out, child_cbs.pop().unwrap())
    }

    /// Assembles and eliminates the front of supernode `s`. `global_to_local` is `u32::MAX`
    /// everywhere, before and after.
    fn eliminate(
        &self,
        s: usize,
        active_cbs: Vec<ContribBlock>,
        global_to_local: &mut [u32],
        out: &mut Eliminated,
    ) -> Option<ContribBlock> {
        let Self { sym, threshold, zero_tol, shared, .. } = *self;
        let (pa_ptr, pa_row, pa_val) = &self.pa;
        let sb = sym.s_begin[s] as usize;
        let se = sym.s_end[s] as usize;
        let pat = &sym.row_idx[sym.col_ptr_row[s] as usize..sym.col_ptr_row[s + 1] as usize];
        let is_root = sym.parent[s] == u32::MAX;

        // Build front_rows:
        //   [0..n_elim]     = supernode's own cols (sb..se) + all delayed cols from children
        //   [n_elim..m_f]   = off-diagonal pattern `pat` + any extra non-eliminated child rows
        let mut front_rows: Vec<u32> = Vec::with_capacity((se - sb) + pat.len() + 16);
        for c in sb..se {
            global_to_local[c] = front_rows.len() as u32;
            front_rows.push(c as u32);
        }
        for cb in &active_cbs {
            for &r in &cb.rows[..cb.n_delayed] {
                if global_to_local[r as usize] == u32::MAX {
                    global_to_local[r as usize] = front_rows.len() as u32;
                    front_rows.push(r);
                }
            }
        }
        let n_elim = front_rows.len();

        for &r in pat {
            if global_to_local[r as usize] == u32::MAX {
                global_to_local[r as usize] = front_rows.len() as u32;
                front_rows.push(r);
            }
        }
        for cb in &active_cbs {
            for &r in &cb.rows[cb.n_delayed..] {
                if global_to_local[r as usize] == u32::MAX {
                    global_to_local[r as usize] = front_rows.len() as u32;
                    front_rows.push(r);
                }
            }
        }
        let m_f = front_rows.len();

        // Allocate dense column-major frontal matrix F (m_f x m_f)
        let mut f = vec![0.0f64; m_f * m_f];

        // 1. Assemble original P A P^T entries for columns sb..se into lower triangle of F
        for c in sb..se {
            let lc = global_to_local[c] as usize;
            for idx in pa_ptr[c] as usize..pa_ptr[c + 1] as usize {
                let lr = global_to_local[pa_row[idx] as usize] as usize;
                let (r_i, c_j) = if lr >= lc { (lr, lc) } else { (lc, lr) };
                f[c_j * m_f + r_i] += pa_val[idx];
            }
        }

        // 2. Extend-add child contribution blocks into lower triangle of F, then drop each cb
        for cb in active_cbs {
            let cm = cb.rows.len();
            let loc_map: Vec<usize> = cb
                .rows
                .iter()
                .map(|&r| global_to_local[r as usize] as usize)
                .collect();
            for cj in 0..cm {
                let fj = loc_map[cj];
                let col_off = cj * cm;
                for ci in cj..cm {
                    let fi = loc_map[ci];
                    let val = cb.vals[col_off + ci];
                    if val != 0.0 {
                        let (r_i, c_j) = if fi >= fj { (fi, fj) } else { (fj, fi) };
                        f[c_j * m_f + r_i] += val;
                    }
                }
            }
            drop(cb);
        }

        // Clear global_to_local before pivoting (we have front_rows!)
        for &r in &front_rows {
            global_to_local[r as usize] = u32::MAX;
        }

        // 3. Duff–Reid Threshold-Pivoted Partial Factorization of columns 0..n_elim
        let mut piv_d: Vec<f64> = Vec::with_capacity(n_elim);
        let mut piv_sub: Vec<f64> = Vec::with_capacity(n_elim);

        let mut p = 0usize;
        let mut cand_end = n_elim;
        let mut panel_start = 0usize;

        // Helper to flush a completed panel [p_start..p_end) into trailing lower triangle
        // F[gemm_start..m_f, gemm_start..m_f] in-place using SIMD triangular BLAS-3 GEMM
        // (zero `rem x rem` temporary allocation!).
        let flush_panel_from = |f: &mut [f64],
                                p_start: usize,
                                p_end: usize,
                                gemm_start: usize,
                                piv_d: &[f64],
                                piv_sub: &[f64]| {
            let kp = p_end - p_start;
            let rem = m_f - gemm_start;
            if kp == 0 || rem == 0 {
                return;
            }
            // Build W_21 = L_21 * B_panel (rem x kp) directly from column-major F
            let mut w21 = Mat::<f64>::zeros(rem, kp);
            let mut jj = 0usize;
            while jj < kp {
                let col = p_start + jj;
                let sub = piv_sub[col];
                if sub == 0.0 {
                    let d = piv_d[col];
                    let off = col * m_f + gemm_start;
                    for ii in 0..rem {
                        w21[(ii, jj)] = f[off + ii] * d;
                    }
                    jj += 1;
                } else {
                    let a = piv_d[col];
                    let b = sub;
                    let c = piv_d[col + 1];
                    let off0 = col * m_f + gemm_start;
                    let off1 = (col + 1) * m_f + gemm_start;
                    for ii in 0..rem {
                        let l0 = f[off0 + ii];
                        let l1 = f[off1 + ii];
                        w21[(ii, jj)] = l0 * a + l1 * b;
                        w21[(ii, jj + 1)] = l0 * b + l1 * c;
                    }
                    jj += 2;
                }
            }

            // Split mutable slice `f` cleanly into disjoint read-only panel cols `[0..gemm_start)`
            // and mutable trailing cols `[gemm_start..m_f)` for zero-copy in-place triangular GEMM!
            let (left_slice, right_slice) = f.split_at_mut(gemm_start * m_f);
            let l_full = MatRef::from_column_major_slice(left_slice, m_f, gemm_start);
            let l21 = l_full.submatrix(gemm_start, p_start, rem, kp);
            let f_right = MatMut::from_column_major_slice_mut(right_slice, m_f, rem);
            let mut f_trail = f_right.subrows_mut(gemm_start, rem);

            let update = |first: usize, mut cols: MatMut<'_, f64>| {
                let k = cols.ncols();
                let w = w21.subrows(first, k).transpose();
                let (_, below) = cols.as_mut().split_at_row_mut(first);
                let (diag, below) = below.split_at_row_mut(k);
                tri_matmul(
                    diag,
                    BlockStructure::TriangularLower,
                    Accum::Add,
                    l21.subrows(first, k),
                    BlockStructure::Rectangular,
                    w,
                    BlockStructure::Rectangular,
                    -1.0,
                    Par::Seq,
                );
                matmul(below, Accum::Add, l21.subrows(first + k, rem - first - k), w, -1.0, Par::Seq);
            };
            // The slices depend only on the size of the front, so results do not depend on
            // the number of threads.
            if shared && rem > 2 * UPDATE_COLS {
                f_trail
                    .par_col_chunks_mut(UPDATE_COLS)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, cols)| update(i * UPDATE_COLS, cols));
            } else {
                for first in (0..rem).step_by(UPDATE_COLS) {
                    update(first, f_trail.as_mut().subcols_mut(first, UPDATE_COLS.min(rem - first)));
                }
            }
        };

        // The root has no parent to delay to. Columns delayed there are retried after the
        // others are eliminated; if a whole pass accepts nothing, the threshold is relaxed
        // to 1e-8, at which the largest remaining entry always gives a 1x1 or 2x2 pivot
        // unless the matrix holds non-finite values.
        let mut u_root = threshold;
        let mut pass_start = 0usize;

        // Clean, exact, BLAS-3 blocked Duff–Reid factorization using `updated_to` per column:
        let mut updated_to = vec![0usize; m_f];

        // Helper: bring column `col` (rows `col..m_f`) up to date with accepted pivots `[updated_to[col]..p)`.
        let update_col = |f: &mut [f64],
                          updated_to: &mut [usize],
                          col: usize,
                          p_now: usize,
                          piv_d: &[f64],
                          piv_sub: &[f64]| {
            let mut k = updated_to[col];
            if k >= p_now {
                return;
            }
            let col_off = col * m_f;
            while k < p_now {
                let sub = piv_sub[k];
                if sub == 0.0 {
                    let lk_c = f[k * m_f + col];
                    if lk_c != 0.0 {
                        let mult = lk_c * piv_d[k];
                        let k_off = k * m_f;
                        for i in col..m_f {
                            f[col_off + i] -= f[k_off + i] * mult;
                        }
                    }
                    k += 1;
                } else {
                    let l0_c = f[k * m_f + col];
                    let l1_c = f[(k + 1) * m_f + col];
                    if l0_c != 0.0 || l1_c != 0.0 {
                        let a = piv_d[k];
                        let b = sub;
                        let c = piv_d[k + 1];
                        let w0 = l0_c * a + l1_c * b;
                        let w1 = l0_c * b + l1_c * c;
                        let k0_off = k * m_f;
                        let k1_off = (k + 1) * m_f;
                        for i in col..m_f {
                            f[col_off + i] -= f[k0_off + i] * w0 + f[k1_off + i] * w1;
                        }
                    }
                    k += 2;
                }
            }
            updated_to[col] = p_now;
        };

        let swap_front_with_meta = |f: &mut [f64],
                                    front_rows: &mut [u32],
                                    updated_to: &mut [usize],
                                    a_idx: usize,
                                    b_idx: usize| {
            if a_idx == b_idx {
                return;
            }
            sym_swap_front(f, m_f, a_idx, b_idx);
            front_rows.swap(a_idx, b_idx);
            updated_to.swap(a_idx, b_idx);
        };

        // Flush all columns `[p..m_f]` against `[panel_start..p)` using SIMD BLAS-3 GEMM
        // (handling any column that was already partially updated up to `p_cur`).
        let flush_trailing_gemm = |f: &mut [f64],
                                   updated_to: &mut [usize],
                                   p_start: usize,
                                   p_end: usize,
                                   piv_d: &[f64],
                                   piv_sub: &[f64]| {
            if p_end <= p_start || p_end >= m_f {
                return;
            }
            // Find the earliest column `gemm_start >= p_end` such that ALL columns in
            // `[gemm_start..m_f)` are untouched (`updated_to[j] == p_start`).
            // Update any columns in `[p_end..gemm_start)` individually, then blast
            // `[gemm_start..m_f)` with a single zero-copy triangular SIMD BLAS-3 GEMM!
            let mut gemm_start = m_f;
            for j in (p_end..m_f).rev() {
                if updated_to[j] == p_start {
                    gemm_start = j;
                } else {
                    break;
                }
            }
            for j in p_end..gemm_start {
                if updated_to[j] < p_end {
                    update_col(f, updated_to, j, p_end, piv_d, piv_sub);
                }
            }
            if gemm_start < m_f {
                flush_panel_from(f, p_start, p_end, gemm_start, piv_d, piv_sub);
                for j in gemm_start..m_f {
                    updated_to[j] = p_end;
                }
            }
        };

        loop {
            if p >= cand_end {
                if !is_root || p >= n_elim {
                    break;
                }
                if p == pass_start {
                    if u_root <= 1e-8 {
                        break; // non-finite front: reported by `solve_in_place`
                    }
                    u_root = 1e-8;
                }
                pass_start = p;
                cand_end = n_elim;
            }

            // Flush trailing block via SIMD BLAS-3 GEMM every PANEL_BLOCK accepted pivots!
            if p - panel_start >= PANEL_BLOCK {
                flush_trailing_gemm(&mut f, &mut updated_to, panel_start, p, &piv_d, &piv_sub);
                panel_start = p;
            }

            // Update column p to current pivot step
            update_col(&mut f, &mut updated_to, p, p, &piv_d, &piv_sub);

            let u_cur = if is_root { u_root } else { threshold };
            let app = f[p * m_f + p];

            // Scan column p across all remaining rows (p+1..m_f)
            let mut col_max_all = 0.0f64;
            let mut best_cand_q = None;
            let mut best_cand_val = 0.0f64;
            for i in (p + 1)..m_f {
                let v = f[p * m_f + i].abs();
                if v > col_max_all {
                    col_max_all = v;
                }
                if i < cand_end && v > best_cand_val {
                    best_cand_val = v;
                    best_cand_q = Some(i);
                }
            }

            // Case A: Exact zero column
            if app.abs() <= zero_tol && col_max_all <= zero_tol {
                if !is_root {
                    // Delay zero column to parent (parent may contribute nonzero stiffness!)
                    cand_end -= 1;
                    if p < cand_end {
                        update_col(&mut f, &mut updated_to, cand_end, p, &piv_d, &piv_sub);
                        swap_front_with_meta(&mut f, &mut front_rows, &mut updated_to, p, cand_end);
                    }
                    continue;
                } else {
                    // Root supernode has an exact zero column => singular matrix!
                    out.n_zero += 1;
                    out.perturbed = true;
                    piv_d.push(0.0);
                    piv_sub.push(0.0);
                    for i in (p + 1)..m_f {
                        f[p * m_f + i] = 0.0;
                    }
                    p += 1;
                    continue;
                }
            }

            // Case B: 1×1 Duff–Reid threshold pivot
            if app.abs() >= u_cur * col_max_all && app.abs() > zero_tol {
                if app > 0.0 {
                    out.n_pos += 1;
                } else {
                    out.n_neg += 1;
                }
                piv_d.push(app);
                piv_sub.push(0.0);
                let inv_d = 1.0 / app;
                let col_off = p * m_f;
                for i in (p + 1)..m_f {
                    f[col_off + i] *= inv_d;
                }
                p += 1;
                continue;
            }

            // Case C: Try 2×2 Duff–Reid threshold pivot with partner q in (p+1..cand_end)
            let mut accepted_2x2 = false;
            if let Some(q) = best_cand_q {
                // Bring column q up to date (and inspect row q entries for cols p+1..q!)
                // Wait: row q entries in columns (p+1..q) live in those columns' lower triangles!
                // To know the full column q norm across all rows (p..m_f), we only need to update
                // columns [p+1..q] up to `p` OR flush the tiny active panel `[panel_start..p)` first!
                if p > panel_start {
                    flush_trailing_gemm(
                        &mut f,
                        &mut updated_to,
                        panel_start,
                        p,
                        &piv_d,
                        &piv_sub,
                    );
                    panel_start = p;
                }
                // Now EVERY entry in `F[p..m_f, p..m_f]` is 100% up to date at step `p`!
                let a_val = f[p * m_f + p];
                let b_val = f[p * m_f + q];
                let c_val = f[q * m_f + q];
                let det = a_val * c_val - b_val * b_val;

                // Compute max off-diagonal in col q across all rows in (p..m_f) \ {p, q}
                let mut col_max_q = 0.0f64;
                for i in (p + 1)..q {
                    col_max_q = col_max_q.max(f[i * m_f + q].abs());
                }
                for i in (q + 1)..m_f {
                    col_max_q = col_max_q.max(f[q * m_f + i].abs());
                }
                // Exclude entry q from col_max_p
                let mut col_max_p_excl = 0.0f64;
                for i in (p + 1)..m_f {
                    if i != q {
                        col_max_p_excl = col_max_p_excl.max(f[p * m_f + i].abs());
                    }
                }

                // Exact Duff–Reid 2×2 threshold criterion:
                // || B^{-1} * [col_p_rest, col_q_rest] ||_inf <= 1 / u_cur
                let lhs1 = c_val.abs() * col_max_p_excl + b_val.abs() * col_max_q;
                let lhs2 = b_val.abs() * col_max_p_excl + a_val.abs() * col_max_q;
                let rhs_bound = det.abs() / u_cur;

                if det.abs() > zero_tol * zero_tol && lhs1 <= rhs_bound && lhs2 <= rhs_bound {
                    // Swap q into position p + 1
                    if q != p + 1 {
                        swap_front_with_meta(&mut f, &mut front_rows, &mut updated_to, p + 1, q);
                    }
                    let a2 = f[p * m_f + p];
                    let b2 = f[p * m_f + (p + 1)];
                    let c2 = f[(p + 1) * m_f + (p + 1)];
                    let det2 = a2 * c2 - b2 * b2;

                    // Exact 2×2 Sylvester inertia
                    let half_tr = 0.5 * (a2 + c2);
                    let rad = (0.5 * (a2 - c2)).hypot(b2);
                    for lam in [half_tr - rad, half_tr + rad] {
                        if lam > 0.0 {
                            out.n_pos += 1;
                        } else if lam < 0.0 {
                            out.n_neg += 1;
                        } else {
                            out.n_zero += 1;
                            out.perturbed = true;
                        }
                    }

                    piv_d.push(a2);
                    piv_sub.push(b2);
                    piv_d.push(c2);
                    piv_sub.push(0.0);

                    // Scale L[p+2..m_f, p..p+2] = F[p+2..m_f, p..p+2] * B^{-1}
                    let inv_det = 1.0 / det2;
                    let p0_off = p * m_f;
                    let p1_off = (p + 1) * m_f;
                    for i in (p + 2)..m_f {
                        let f0 = f[p0_off + i];
                        let f1 = f[p1_off + i];
                        f[p0_off + i] = (c2 * f0 - b2 * f1) * inv_det;
                        f[p1_off + i] = (-b2 * f0 + a2 * f1) * inv_det;
                    }
                    p += 2;
                    accepted_2x2 = true;
                }
            }

            if accepted_2x2 {
                continue;
            }

            // Case D: Neither 1×1 nor 2×2 met threshold -> DELAY column p!
            if p > panel_start {
                flush_trailing_gemm(&mut f, &mut updated_to, panel_start, p, &piv_d, &piv_sub);
                panel_start = p;
            }
            cand_end -= 1;
            if p < cand_end {
                swap_front_with_meta(&mut f, &mut front_rows, &mut updated_to, p, cand_end);
            }
        }

        // Flush final accepted panel `[panel_start..p)` into remaining `[p..m_f, p..m_f]`!
        if p > panel_start {
            flush_trailing_gemm(&mut f, &mut updated_to, panel_start, p, &piv_d, &piv_sub);
        }

        let n_piv = p;
        let n_delayed = n_elim - n_piv;
        out.delayed_pivots += n_delayed;

        // Extract contribution block F[n_piv..m_f, n_piv..m_f] for parent supernode
        let m_rem = m_f - n_piv;
        let mut contrib = None;
        if !is_root && m_rem > 0 {
            let mut cb_vals = vec![0.0f64; m_rem * m_rem];
            for cj in 0..m_rem {
                let src_off = (n_piv + cj) * m_f + n_piv;
                let dst_off = cj * m_rem;
                cb_vals[dst_off + cj..dst_off + m_rem].copy_from_slice(&f[src_off + cj..src_off + m_rem]);
            }
            contrib = Some(ContribBlock { rows: front_rows[n_piv..m_f].to_vec(), n_delayed, vals: cb_vals });
        }

        out.nnz_factor += m_f * n_piv;
        if self.keep {
            // The columns of L are the first ones of F.
            f.truncate(m_f * n_piv);
            f.shrink_to_fit();
            out.fronts.push((s as u32, FrontFactor { rows: front_rows, n_piv, l_vals: f, piv_d, piv_sub }));
        }
        contrib
    }
}

impl IndefiniteFactor for MultifrontalLdlt {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn nnz_factor(&self) -> usize {
        self.nnz_factor
    }

    fn inertia(&self) -> Option<Inertia> {
        self.inertia
    }

    fn solve_in_place(&self, mut rhs: MatMut<'_, f64>) -> Result<(), NastranError> {
        let n = self.nrows;
        let nrhs = rhs.ncols();
        assert_eq!(rhs.nrows(), n);
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let eliminated: usize = self.fronts.iter().map(|f| f.n_piv).sum();
        if eliminated != n {
            return Err(NastranError::fatal_2101(
                "DCMP",
                format!("Indefinite factorization is incomplete ({eliminated} of {n} columns)."),
            ));
        }

        // 1. Permute RHS: x_perm[new] = rhs[perm_fwd[new]]
        let mut x = Mat::<f64>::zeros(n, nrhs);
        for c in 0..nrhs {
            for new_i in 0..n {
                x[(new_i, c)] = rhs[(self.perm_fwd[new_i] as usize, c)];
            }
        }

        // Reusable front gather/scatter buffer (zero per-supernode heap allocation!)
        let max_front = self
            .fronts
            .iter()
            .map(|fr| fr.rows.len())
            .max()
            .unwrap_or(0);
        let mut xf_buf = Mat::<f64>::zeros(max_front, nrhs);

        // 2. Forward solve L * y = x (supernodes s = 0..n_super)
        for front in &self.fronts {
            let n_piv = front.n_piv;
            if n_piv == 0 {
                continue;
            }
            let m_f = front.rows.len();
            let mut xf = xf_buf.subrows_mut(0, m_f);
            for c in 0..nrhs {
                for i in 0..m_f {
                    xf[(i, c)] = x[(front.rows[i] as usize, c)];
                }
            }

            // Unit lower triangular solve on rows 0..n_piv
            for j in 0..n_piv {
                let col_off = j * m_f;
                let sub = front.piv_sub[j];
                let start_i = if sub != 0.0 { j + 2 } else { j + 1 };
                for c in 0..nrhs {
                    let xj = xf[(j, c)];
                    if xj != 0.0 {
                        for i in start_i..n_piv {
                            xf[(i, c)] -= front.l_vals[col_off + i] * xj;
                        }
                    }
                }
            }

            // Update rows n_piv..m_f via zero-copy BLAS-3 GEMM: xf_2 -= L_21 * xf_1
            let m_rem = m_f - n_piv;
            if m_rem > 0 {
                let l_full = MatRef::from_column_major_slice(&front.l_vals, m_f, n_piv);
                let l21 = l_full.subrows(n_piv, m_rem);
                let (xf1, mut xf2) = xf.as_mut().split_at_row_mut(n_piv);
                matmul(
                    xf2.as_mut(),
                    Accum::Add,
                    l21,
                    xf1.as_ref(),
                    -1.0,
                    Par::Seq,
                );
            }

            for c in 0..nrhs {
                for i in 0..m_f {
                    x[(front.rows[i] as usize, c)] = xf[(i, c)];
                }
            }
        }

        // 3. Block-diagonal solve B * z = y
        for front in &self.fronts {
            let n_piv = front.n_piv;
            let mut j = 0usize;
            while j < n_piv {
                let r0 = front.rows[j] as usize;
                let sub = front.piv_sub[j];
                if sub == 0.0 {
                    let d = front.piv_d[j];
                    if d != 0.0 {
                        let inv_d = 1.0 / d;
                        for c in 0..nrhs {
                            x[(r0, c)] *= inv_d;
                        }
                    } else {
                        for c in 0..nrhs {
                            x[(r0, c)] = 0.0;
                        }
                    }
                    j += 1;
                } else {
                    let r1 = front.rows[j + 1] as usize;
                    let a = front.piv_d[j];
                    let b = sub;
                    let c_val = front.piv_d[j + 1];
                    let inv_det = 1.0 / (a * c_val - b * b);
                    for col in 0..nrhs {
                        let y0 = x[(r0, col)];
                        let y1 = x[(r1, col)];
                        x[(r0, col)] = (c_val * y0 - b * y1) * inv_det;
                        x[(r1, col)] = (-b * y0 + a * y1) * inv_det;
                    }
                    j += 2;
                }
            }
        }

        // 4. Backward solve L^T * w = z (supernodes s = (0..n_super).rev())
        for front in self.fronts.iter().rev() {
            let n_piv = front.n_piv;
            if n_piv == 0 {
                continue;
            }
            let m_f = front.rows.len();
            let mut xf = xf_buf.subrows_mut(0, m_f);
            for c in 0..nrhs {
                for i in 0..m_f {
                    xf[(i, c)] = x[(front.rows[i] as usize, c)];
                }
            }

            let m_rem = m_f - n_piv;
            if m_rem > 0 {
                let l_full = MatRef::from_column_major_slice(&front.l_vals, m_f, n_piv);
                let l21 = l_full.subrows(n_piv, m_rem);
                let (mut xf1, xf2) = xf.as_mut().split_at_row_mut(n_piv);
                matmul(
                    xf1.as_mut(),
                    Accum::Add,
                    l21.transpose(),
                    xf2.as_ref(),
                    -1.0,
                    Par::Seq,
                );
            }

            // Unit upper triangular solve on rows (0..n_piv).rev()
            for j in (0..n_piv).rev() {
                let col_off = j * m_f;
                let sub = front.piv_sub[j];
                let start_i = if sub != 0.0 { j + 2 } else { j + 1 };
                for c in 0..nrhs {
                    let mut acc = xf[(j, c)];
                    for i in start_i..n_piv {
                        acc -= front.l_vals[col_off + i] * xf[(i, c)];
                    }
                    xf[(j, c)] = acc;
                }
            }

            for c in 0..nrhs {
                for i in 0..n_piv {
                    x[(front.rows[i] as usize, c)] = xf[(i, c)];
                }
            }
        }

        // 5. Unpermute: rhs[perm_fwd[new]] = x[new]
        for c in 0..nrhs {
            for new_i in 0..n {
                rhs[(self.perm_fwd[new_i] as usize, c)] = x[(new_i, c)];
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense_solvers::dense_sturm_count_lblt;
    use crate::faer_spd::backward_error;
    use crate::rect_csc::sym_csc_to_dense;

    fn make_3d_grid_spd(nx: usize, ny: usize, nz: usize) -> SymCsc<u32> {
        let n = nx * ny * nz * 3;
        let node = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let mut trips = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = node(x, y, z);
                    for a in 0..3 {
                        for b in 0..=a {
                            let val = if a == b { 14.0 } else { 0.4 };
                            trips.push(((3 * u + a) as u32, (3 * u + b) as u32, val));
                        }
                    }
                    for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                        if x + dx < nx && y + dy < ny && z + dz < nz {
                            let v = node(x + dx, y + dy, z + dz);
                            for a in 0..3 {
                                for b in 0..3 {
                                    let val = if a == b { -1.5 } else { -0.08 };
                                    trips.push(((3 * v + a) as u32, (3 * u + b) as u32, val));
                                }
                            }
                        }
                    }
                }
            }
        }
        SymCsc::from_triplets(n, &trips, false)
    }

    #[test]
    fn multifrontal_ldlt_exact_inertia_and_solve_on_shifted_indefinite_3d_solid() {
        let k = make_3d_grid_spd(4, 4, 4);
        let n = k.nrows;
        let mass_diag = vec![1.0f64; n];
        let k_dense = sym_csc_to_dense(&k);
        let m_dense = Mat::<f64>::identity(n, n);
        let eig = k_dense.self_adjoint_eigen(Side::Lower).unwrap();
        let evals = eig.S().column_vector();

        let sym = MultifrontalSymbolic::analyze(&k, crate::lanczos::default_core_ordering())
            .expect("symbolic");

        // Test 3 distinct interior shifts strictly between known eigenvalues
        for target_neg in [5usize, 25usize, 80usize] {
            let k_gap = (target_neg..n - 1)
                .find(|&i| evals[i + 1] - evals[i] > 1e-3)
                .unwrap();
            let sigma = 0.5 * (evals[k_gap] + evals[k_gap + 1]);
            let expected_neg = dense_sturm_count_lblt(k_dense.as_ref(), m_dense.as_ref(), sigma);
            assert_eq!(expected_neg, k_gap + 1);

            let k_sig = k.shifted_diagonal_mass(&mass_diag, sigma);
            let fac = MultifrontalLdlt::factorize(&sym, &k_sig, Par::Seq, None).unwrap();
            let inertia = fac.inertia().expect("must return certified exact inertia");
            assert_eq!(inertia.neg, expected_neg);
            assert_eq!(inertia.pos, n - expected_neg);
            assert_eq!(inertia.zero, 0);

            // Multi-RHS solve accuracy (7 RHS)
            let b = Mat::from_fn(n, 7, |r, c| ((r * 13 + c * 29 + 1) as f64).sin());
            let mut x = b.clone();
            fac.solve_in_place(x.as_mut()).unwrap();
            let err = backward_error(&k_sig, k_sig.frobenius_norm(), x.as_ref(), b.as_ref());
            assert!(err < 1e-12, "shift sigma={sigma} backward error too large: {err:e}");
        }
    }

    #[test]
    fn multifrontal_ldlt_handles_zero_diagonals_via_delayed_pivoting_and_detects_singular() {
        // Saddle-point indefinite matrix with exact zeros on diagonal (forces 2x2 / delayed pivots!)
        // [ A   B^T ]
        // [ B    0  ]
        let n_a = 18;
        let n_b = 6;
        let n = n_a + n_b;
        let mut trips = Vec::new();
        for i in 0..n_a {
            trips.push((i as u32, i as u32, 4.0 + (i as f64) * 0.1));
            if i + 1 < n_a {
                trips.push(((i + 1) as u32, i as u32, -0.5));
            }
        }
        for j in 0..n_b {
            let row = (n_a + j) as u32;
            trips.push((row, row, 0.0)); // exact zero diagonal!
            trips.push((row, (3 * j) as u32, 1.0));
            trips.push((row, (3 * j + 1) as u32, -0.7));
            trips.push((row, (3 * j + 2) as u32, 0.3));
        }
        let saddle = SymCsc::from_triplets(n, &trips, false);
        let sym = MultifrontalSymbolic::analyze(&saddle, OrderingKind::Amd).unwrap();
        let fac = MultifrontalLdlt::factorize(&sym, &saddle, Par::Seq, None).unwrap();
        let inertia = fac.inertia().expect("saddle point must have exact inertia");
        assert_eq!(inertia.pos, n_a);
        assert_eq!(inertia.neg, n_b);
        assert_eq!(inertia.zero, 0);

        let b = Mat::from_fn(n, 4, |r, c| ((r * 7 + c * 11 + 1) as f64).cos());
        let mut x = b.clone();
        fac.solve_in_place(x.as_mut()).unwrap();
        let err = backward_error(&saddle, saddle.frobenius_norm(), x.as_ref(), b.as_ref());
        assert!(err < 1e-13, "saddle-point solve err: {err:e}");

        // Truly singular matrix -> inertia MUST return None (UNCERTIFIED)!
        let mut trips_sing = Vec::new();
        for i in 0..6 {
            trips_sing.push((i as u32, i as u32, if i == 3 { 0.0 } else { 5.0 }));
        }
        let sing = SymCsc::from_triplets(6, &trips_sing, false);
        let sym_s = MultifrontalSymbolic::analyze(&sing, OrderingKind::Identity).unwrap();
        let fac_s = MultifrontalLdlt::factorize(&sym_s, &sing, Par::Seq, None).unwrap();
        assert_eq!(fac_s.inertia(), None);
    }

    #[test]
    fn factor_does_not_depend_on_the_number_of_threads() {
        // Large enough for several tasks and for sliced updates.
        let k = make_3d_grid_spd(14, 14, 14);
        let k_sig = k.shifted_diagonal_mass(&vec![1.0; k.nrows], 9.0);
        let sym = MultifrontalSymbolic::analyze(&k_sig, crate::lanczos::default_core_ordering()).unwrap();
        let run = |threads: usize| {
            let par = if threads == 1 { Par::Seq } else { Par::rayon(threads) };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let kept = MultifrontalLdlt::factorize(&sym, &k_sig, par, None).unwrap();
                (kept, MultifrontalLdlt::inertia_only(&sym, &k_sig, par, None).unwrap())
            })
        };
        let (one, _) = run(1);
        assert!(one.fronts.iter().any(|f| f.rows.len() > 2 * UPDATE_COLS + PANEL_BLOCK));
        let inertia = one.inertia().unwrap();
        assert!(inertia.neg > 0 && inertia.pos > 0);
        for threads in [1, 4] {
            let (kept, count) = run(threads);
            assert_eq!(kept.fronts.len(), one.fronts.len());
            for (a, b) in kept.fronts.iter().zip(&one.fronts) {
                assert!(a.rows == b.rows && a.n_piv == b.n_piv);
                assert!(a.l_vals == b.l_vals && a.piv_d == b.piv_d && a.piv_sub == b.piv_sub);
            }
            assert_eq!(kept.inertia(), Some(inertia));
            // Without the factor: the same count, and an error instead of a wrong solution.
            assert_eq!(count.inertia(), Some(inertia));
            assert_eq!(count.nnz_factor(), one.nnz_factor());
            assert!(count.solve_in_place(Mat::<f64>::zeros(k.nrows, 1).as_mut()).is_err());
        }
    }

    /// Elimination trees as deep as the matrix is long must not overflow a small stack.
    #[test]
    fn deep_trees_need_little_stack() {
        // Blocks of `w` columns, each coupled to the next: a chain, with large work in every
        // branch. With `side`, each block of the chain also has a large branch of its own.
        let solve = |blocks: usize, w: usize, side: usize| {
            let n = blocks * (w + side);
            let at = |b: usize| b * (w + side) + side;
            let mut t: Vec<(u32, u32, f64)> =
                (0..n).map(|i| (i as u32, i as u32, if i % 3 == 0 { -900.0 } else { 900.0 })).collect();
            for b in 0..blocks {
                let (lo, hi) = (at(b) - side, at(b) + w);
                for j in lo..hi {
                    for i in j + 1..hi {
                        t.push((i as u32, j as u32, ((i * 7 + j * 3) % 11) as f64 / 11.0));
                    }
                }
                if b + 1 < blocks {
                    for k in 0..w {
                        t.push(((at(b + 1) + k) as u32, (at(b) + k) as u32, 1.0));
                    }
                }
            }
            let a = SymCsc::<u32>::from_triplets(n, &t, false);
            let sym = MultifrontalSymbolic::analyze(&a, OrderingKind::Identity).unwrap();
            let mut depth = vec![1usize; sym.n_supernodes];
            for s in (0..sym.n_supernodes).rev() {
                if sym.parent[s] != u32::MAX {
                    depth[s] = depth[sym.parent[s] as usize] + 1;
                }
            }
            let results: Vec<_> = [1usize, 4]
                .iter()
                .map(|&t| {
                    let pool =
                        rayon::ThreadPoolBuilder::new().num_threads(t).stack_size(512 << 10).build().unwrap();
                    let fac = pool.install(|| MultifrontalLdlt::inertia_only(&sym, &a, Par::rayon(4), None));
                    fac.unwrap().inertia().unwrap()
                })
                .collect();
            for i in &results {
                assert_eq!((i.neg, i.pos), (n.div_ceil(3), n - n.div_ceil(3)));
            }
            *depth.iter().max().unwrap()
        };
        assert!(solve(3000, 30, 0) >= 2500);
        assert!(solve(150, 60, 220) >= 140);
    }
}
