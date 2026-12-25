//! Solves with a supernodal Cholesky factor, in parallel over the branches of its elimination tree.
//!
//! Supernodes in separate branches do not depend on each other, so each task solves a whole
//! branch on its own. Threads meet only where branches join, instead of inside every block. The
//! split depends only on the factor, so results do not depend on the number of threads.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::reborrow::*;
use faer::sparse::linalg::cholesky::supernodal::SymbolicSupernodalCholesky;
use faer::sparse::linalg::cholesky::{SymbolicCholesky, SymbolicCholeskyRaw};
use faer::{Accum, Mat, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::par_mat::tmul_narrow;

/// Branches with less than this fraction of the work are not divided further.
const MIN_FRACTION: f64 = 1.0 / 128.0;
/// Work, in multiply-adds per right-hand side, that is not worth a task of its own.
const MIN_WORK: f64 = 20_000.0;

/// Connected supernodes that one thread solves in sequence, after the branches below them.
struct Task {
    /// In ascending order. All of them are below the last one in the tree.
    supers: Vec<usize>,
    children: Vec<usize>,
    /// Columns of this task, and of the branches below it too.
    own_cols: usize,
    branch_cols: usize,
    /// Position of the first column of this task.
    own_start: usize,
}

/// How to divide the solves of one symbolic factorization.
///
/// It stores the unknowns in its own order. Those of a branch are contiguous: first the branches
/// below its top task, then the task itself. Each task can then own its part of the solution.
pub(crate) struct SolvePlan {
    tasks: Vec<Task>,
    roots: Vec<usize>,
    /// Position of each column of the factor.
    position: Vec<u32>,
    /// Row of the original matrix at each position.
    original_row: Vec<u32>,
    /// Where each row index of the factor points to, seen from a task: a row of the task itself,
    /// or an index in the rows above its branch. That is the task of the supernode, or for its last
    /// supernode, whose rows are all above it, the parent task.
    targets: Vec<u32>,
    /// For each supernode, how many of its rows are in the task that `targets` refers to. They
    /// come first.
    n_inside: Vec<u32>,
}

fn supernodal(sym: &SymbolicCholesky<u32>) -> Option<&SymbolicSupernodalCholesky<u32>> {
    match sym.raw() {
        SymbolicCholeskyRaw::Supernodal(s) => Some(s),
        SymbolicCholeskyRaw::Simplicial(_) => None,
    }
}

/// Rows of supernode `i` below its diagonal block, in ascending order.
fn rows_below(s: &SymbolicSupernodalCholesky<u32>, i: usize) -> &[u32] {
    let start = s.col_ptr_for_row_idx()[i] as usize;
    &s.row_idx()[start..start + s.nnz_per_super()[i] as usize]
}

impl SolvePlan {
    /// `None` if the factor is not supernodal.
    pub(crate) fn new(sym: &SymbolicCholesky<u32>) -> Option<Self> {
        const NONE: usize = usize::MAX;
        let s = supernodal(sym)?;
        let (fwd, _) = sym.perm()?.arrays();
        let n = sym.nrows();
        let n_supers = s.n_supernodes();
        let (begin, end) = (s.supernode_begin(), s.supernode_end());

        let mut super_of = vec![0usize; n];
        for i in 0..n_supers {
            super_of[begin[i] as usize..end[i] as usize].fill(i);
        }
        let parent: Vec<usize> =
            (0..n_supers).map(|i| rows_below(s, i).first().map_or(NONE, |&r| super_of[r as usize])).collect();

        // Work of each branch. A parent always comes after its children.
        let mut work: Vec<f64> = (0..n_supers)
            .map(|i| {
                let (c, r) = ((end[i] - begin[i]) as f64, rows_below(s, i).len() as f64);
                c * (c + 2.0 * r) + 4.0 * r + 40.0
            })
            .collect();
        let min_work = (work.iter().sum::<f64>() * MIN_FRACTION).max(MIN_WORK);
        for i in 0..n_supers {
            if parent[i] != NONE {
                work[parent[i]] += work[i];
            }
        }
        let mut large_children = vec![0usize; n_supers];
        for i in 0..n_supers {
            if parent[i] != NONE && work[i] > min_work {
                large_children[parent[i]] += 1;
            }
        }

        // A task starts only where at least two large branches join. A chain of supernodes is
        // thus one task, which bounds the depth of the recursion by `1 / MIN_FRACTION`.
        let mut task_of = vec![NONE; n_supers];
        let mut tasks: Vec<Task> = Vec::new();
        let mut roots = Vec::new();
        for i in (0..n_supers).rev() {
            let p = parent[i];
            let cols = (end[i] - begin[i]) as usize;
            if p != NONE && (work[i] <= min_work || large_children[p] < 2) {
                let t = task_of[p];
                task_of[i] = t;
                tasks[t].supers.push(i);
                tasks[t].own_cols += cols;
                continue;
            }
            let t = tasks.len();
            task_of[i] = t;
            tasks.push(Task { supers: vec![i], children: vec![], own_cols: cols, branch_cols: 0, own_start: 0 });
            if p == NONE {
                roots.push(t);
            } else {
                tasks[task_of[p]].children.push(t);
            }
        }

        // Children have higher numbers than their parent.
        for t in (0..tasks.len()).rev() {
            tasks[t].supers.reverse();
            tasks[t].branch_cols = tasks[t].own_cols + tasks[t].children.iter().map(|&c| tasks[c].branch_cols).sum::<usize>();
        }
        let mut branch_start = vec![0usize; tasks.len()];
        let mut next = 0;
        for &r in &roots {
            branch_start[r] = next;
            next += tasks[r].branch_cols;
        }
        let mut position = vec![0u32; n];
        let mut original_row = vec![0u32; n];
        for t in 0..tasks.len() {
            let mut at = branch_start[t];
            for k in 0..tasks[t].children.len() {
                let c = tasks[t].children[k];
                branch_start[c] = at;
                at += tasks[c].branch_cols;
            }
            tasks[t].own_start = at;
            for &i in &tasks[t].supers {
                for col in begin[i] as usize..end[i] as usize {
                    position[col] = at as u32;
                    original_row[at] = fwd[col];
                    at += 1;
                }
            }
        }

        let mut targets = vec![0u32; s.row_idx().len()];
        let mut n_inside = vec![0u32; n_supers];
        for i in 0..n_supers {
            if parent[i] == NONE {
                continue;
            }
            let t = task_of[parent[i]];
            let last = *tasks[t].supers.last().unwrap();
            let rows = rows_below(s, i);
            let inside = rows.partition_point(|&r| r < end[last]);
            n_inside[i] = inside as u32;
            let first = s.col_ptr_for_row_idx()[i] as usize;
            let to = &mut targets[first..first + rows.len()];
            let (to_own, to_above) = to.split_at_mut(inside);
            for (to, &r) in to_own.iter_mut().zip(rows) {
                *to = position[r as usize] - tasks[t].own_start as u32;
            }
            let above = rows_below(s, last);
            let mut at = 0;
            for (to, &r) in to_above.iter_mut().zip(&rows[inside..]) {
                while above[at] != r {
                    at += 1;
                }
                *to = at as u32;
            }
        }
        Some(Self { tasks, roots, position, original_row, targets, n_inside })
    }

    pub(crate) fn size_bytes(&self) -> usize {
        let supers: usize = self.tasks.iter().map(|t| t.supers.len() + t.children.len()).sum();
        (self.position.len() + self.original_row.len() + self.targets.len() + self.n_inside.len()) * size_of::<u32>()
            + supers * size_of::<usize>()
            + self.tasks.len() * size_of::<Task>()
    }

    /// Solves `A X = B` in place, with the values of `L` in `A = L L^T`.
    pub(crate) fn solve_in_place(&self, sym: &SymbolicCholesky<u32>, l_values: &[f64], mut rhs: MatMut<'_, f64>) {
        let symbolic = supernodal(sym).expect("a plan exists only for supernodal factors");
        assert_eq!(rhs.nrows(), self.position.len());
        let mut x = Mat::<f64>::zeros(rhs.nrows(), rhs.ncols());
        x.as_mut().par_col_iter_mut().zip(rhs.rb().par_col_iter()).for_each(|(x, b)| {
            for (x, &r) in x.iter_mut().zip(&self.original_row) {
                *x = b[r as usize];
            }
        });
        let solve = Solve { symbolic, l_values, plan: self };
        solve.split(&self.roots, x.as_mut()).0.into_par_iter().for_each(|(t, mut x)| {
            solve.forward(t, x.rb_mut());
            solve.backward(t, x, &[]);
        });
        rhs.rb_mut().par_col_iter_mut().zip(x.as_ref().par_col_iter()).for_each(|(mut b, x)| {
            for (x, &r) in x.iter().zip(&self.original_row) {
                b[r as usize] = *x;
            }
        });
    }
}

struct Supernode<'a> {
    /// First column.
    begin: usize,
    diagonal: MatRef<'a, f64>,
    below: MatRef<'a, f64>,
}

struct Solve<'a> {
    symbolic: &'a SymbolicSupernodalCholesky<u32>,
    l_values: &'a [f64],
    plan: &'a SolvePlan,
}

impl<'a> Solve<'a> {
    fn supernode(&self, i: usize) -> Supernode<'a> {
        let s = self.symbolic;
        let begin = s.supernode_begin()[i] as usize;
        let cols = s.supernode_end()[i] as usize - begin;
        let rows = s.nnz_per_super()[i] as usize;
        let val = s.col_ptr_for_val();
        let values = &self.l_values[val[i] as usize..val[i + 1] as usize];
        let (diagonal, below) = MatRef::from_column_major_slice(values, cols + rows, cols).split_at_row(cols);
        Supernode { begin, diagonal, below }
    }

    /// Targets of the rows of supernode `i`: those in the task itself, and those above it.
    fn targets(&self, i: usize) -> (&'a [u32], &'a [u32]) {
        let start = self.symbolic.col_ptr_for_row_idx()[i] as usize;
        let rows = self.symbolic.nnz_per_super()[i] as usize;
        self.plan.targets[start..start + rows].split_at(self.plan.n_inside[i] as usize)
    }

    /// Last supernode of task `t`. Its rows are those above the branch that it is coupled to.
    fn last(&self, t: usize) -> usize {
        *self.plan.tasks[t].supers.last().unwrap()
    }

    fn n_above(&self, t: usize) -> usize {
        self.symbolic.nnz_per_super()[self.last(t)] as usize
    }

    fn max_rows(&self, t: usize) -> usize {
        self.plan.tasks[t].supers.iter().map(|&i| self.symbolic.nnz_per_super()[i] as usize).max().unwrap_or(0)
    }

    /// The parts of `x` that belong to the branches `ids`, and what is left after them.
    fn split<'x>(&self, ids: &[usize], mut x: MatMut<'x, f64>) -> (Vec<(usize, MatMut<'x, f64>)>, MatMut<'x, f64>) {
        let mut parts = Vec::with_capacity(ids.len());
        for &t in ids {
            let (part, rest) = x.split_at_row_mut(self.plan.tasks[t].branch_cols);
            parts.push((t, part));
            x = rest;
        }
        (parts, x)
    }

    /// Solves `L Y = B` in a branch. Returns what to subtract from the rows above it.
    fn forward(&self, t: usize, x: MatMut<'_, f64>) -> Mat<f64> {
        let task = &self.plan.tasks[t];
        let k = x.ncols();
        let (parts, mut own) = self.split(&task.children, x);
        let from_children: Vec<Mat<f64>> =
            parts.into_par_iter().with_max_len(1).map(|(c, x)| self.forward(c, x)).collect();

        let mut out = Mat::<f64>::zeros(self.n_above(t), k);
        let mut subtract = |own: MatMut<'_, f64>, (inside, above): (&[u32], &[u32]), update: MatRef<'_, f64>| {
            for (j, x) in own.col_iter_mut().enumerate() {
                let x = x.try_as_col_major_mut().unwrap().as_slice_mut();
                let (u_inside, u_above) = update.col(j).try_as_col_major().unwrap().as_slice().split_at(inside.len());
                for (&to, u) in inside.iter().zip(u_inside) {
                    x[to as usize] -= u;
                }
                let out = out.col_as_slice_mut(j);
                for (&to, u) in above.iter().zip(u_above) {
                    out[to as usize] += u;
                }
            }
        };
        // Always in the same order, whichever branch finishes first.
        for (&c, update) in task.children.iter().zip(&from_children) {
            subtract(own.rb_mut(), self.targets(self.last(c)), update.as_ref());
        }
        drop(from_children);
        let mut buf = Mat::<f64>::zeros(self.max_rows(t), k);
        let (&last, others) = task.supers.split_last().unwrap();
        for &i in others {
            let s = self.supernode(i);
            let at = self.plan.position[s.begin] as usize - task.own_start;
            let mut x = own.rb_mut().subrows_mut(at, s.diagonal.ncols());
            solve_lower_triangular_in_place(s.diagonal, x.rb_mut(), Par::Seq);
            let mut update = buf.as_mut().subrows_mut(0, s.below.nrows());
            matmul(update.rb_mut(), Accum::Replace, s.below, x.rb(), 1.0, Par::Seq);
            subtract(own.rb_mut(), self.targets(i), update.rb());
        }
        let s = self.supernode(last);
        let at = self.plan.position[s.begin] as usize - task.own_start;
        let mut x = own.rb_mut().subrows_mut(at, s.diagonal.ncols());
        solve_lower_triangular_in_place(s.diagonal, x.rb_mut(), Par::Seq);
        matmul(out.as_mut(), Accum::Add, s.below, x.rb(), 1.0, Par::Seq);
        out
    }

    /// Solves `L^T X = Y` in a branch, from the solution `above` it, by columns.
    fn backward(&self, t: usize, x: MatMut<'_, f64>, above: &[f64]) {
        let task = &self.plan.tasks[t];
        let k = x.ncols();
        let n_above = self.n_above(t);
        let (parts, mut own) = self.split(&task.children, x);
        let gather = |own: MatRef<'_, f64>, (inside, outside): (&[u32], &[u32]), out: &mut [f64]| {
            for (j, out) in out.chunks_exact_mut((inside.len() + outside.len()).max(1)).enumerate() {
                let x = own.col(j).try_as_col_major().unwrap().as_slice();
                let above = &above[j * n_above..(j + 1) * n_above];
                let (out_inside, out_outside) = out.split_at_mut(inside.len());
                for (o, &from) in out_inside.iter_mut().zip(inside) {
                    *o = x[from as usize];
                }
                for (o, &from) in out_outside.iter_mut().zip(outside) {
                    *o = above[from as usize];
                }
            }
        };
        let mut buf = vec![0.0; self.max_rows(t) * k];
        let last = self.last(t);
        for &i in task.supers.iter().rev() {
            let s = self.supernode(i);
            let rows = s.below.nrows();
            let solved = if i == last {
                above
            } else {
                gather(own.rb(), self.targets(i), &mut buf[..rows * k]);
                &buf[..rows * k]
            };
            let solved = MatRef::from_column_major_slice(solved, rows, k);
            let at = self.plan.position[s.begin] as usize - task.own_start;
            let mut x = own.rb_mut().subrows_mut(at, s.diagonal.ncols());
            tmul_narrow(x.rb_mut(), Accum::Add, s.below, solved, -1.0);
            solve_upper_triangular_in_place(s.diagonal.transpose(), x, Par::Seq);
        }
        drop(buf);
        let own = own.rb();
        parts.into_par_iter().with_max_len(1).for_each(|(c, x)| {
            let mut above = vec![0.0; self.n_above(c) * k];
            gather(own, self.targets(self.last(c)), &mut above);
            self.backward(c, x, &above);
        });
    }
}

#[cfg(test)]
mod tests {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::perm::PermRef;
    use faer::sparse::linalg::SupernodalThreshold;
    use faer::sparse::linalg::cholesky::{CholeskySymbolicParams, LltRef, SymmetricOrdering, factorize_symbolic_cholesky};
    use faer::{Conj, Side, Spec};

    use super::*;
    use crate::sym_csc::SymCsc;

    /// Positive definite matrix with the given entries off the diagonal.
    fn matrix(n: usize, off: impl Iterator<Item = (usize, usize)>) -> SymCsc<u32> {
        let mut cols: Vec<Vec<(u32, f64)>> = vec![vec![]; n];
        let mut diag = vec![0.5; n];
        for (i, j) in off {
            let v = 0.1 + ((i * 7 + j * 13) % 10) as f64 / 10.0;
            cols[i.min(j)].push((i.max(j) as u32, -v));
            diag[i] += v;
            diag[j] += v;
        }
        let mut a = SymCsc::<u32> { nrows: n, col_ptr: vec![0], row_idx: vec![], values: vec![] };
        for (j, col) in cols.iter_mut().enumerate() {
            col.push((j as u32, diag[j]));
            col.sort_by_key(|e| e.0);
            a.row_idx.extend(col.iter().map(|e| e.0));
            a.values.extend(col.iter().map(|e| e.1));
            a.col_ptr.push(a.row_idx.len() as _);
        }
        a
    }

    /// Checks the solution against `faer`, with one thread and with five. Returns the plan.
    fn check(a: &SymCsc<u32>, natural: bool) -> SolvePlan {
        let n = a.nrows;
        let id: Vec<u32> = (0..n as u32).collect();
        let order = if natural { SymmetricOrdering::Custom(PermRef::new_checked(&id, &id, n)) } else { SymmetricOrdering::Amd };
        let params = CholeskySymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
            ..Default::default()
        };
        let sym = factorize_symbolic_cholesky(a.as_faer_symbolic(), Side::Lower, order, params).unwrap();
        let mut l = vec![0.0; sym.len_val()];
        let mut mem = MemBuffer::new(sym.factorize_numeric_llt_scratch::<f64>(Par::Seq, Spec::default()));
        sym.factorize_numeric_llt(&mut l, a.as_faer(), Side::Lower, Default::default(), Par::Seq, MemStack::new(&mut mem), Spec::default())
            .unwrap();

        let plan = SolvePlan::new(&sym).unwrap();
        let mut seen = plan.position.clone();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, &p)| i == p as usize));

        for k in [1, 7] {
            let b = Mat::<f64>::from_fn(n, k, |i, j| ((i * 31 + j * 17) % 101) as f64 - 50.0);
            let mut expected = b.clone();
            let mut mem = MemBuffer::new(sym.solve_in_place_scratch::<f64>(k, Par::Seq));
            LltRef::new(&sym, &l).solve_in_place_with_conj(Conj::No, expected.as_mut(), Par::Seq, MemStack::new(&mut mem));
            let run = |threads: usize| {
                let mut x = b.clone();
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| plan.solve_in_place(&sym, &l, x.as_mut()));
                x
            };
            let x = run(1);
            assert!(x == run(5));
            assert!((&x - &expected).norm_max() <= 1e-10 * expected.norm_max());
        }
        plan
    }

    fn grid(nx: usize, ny: usize, first: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..nx * ny).flat_map(move |i| {
            let right = (i % nx + 1 < nx).then_some((first + i, first + i + 1));
            let up = (i + nx < nx * ny).then_some((first + i, first + i + nx));
            right.into_iter().chain(up)
        })
    }

    #[test]
    fn branches_give_the_same_solution_as_faer() {
        let plan = check(&matrix(120 * 110, grid(120, 110, 0)), false);
        assert!(plan.tasks.len() > 8, "{} tasks", plan.tasks.len());
    }

    #[test]
    fn separate_parts_and_single_unknowns_are_solved() {
        // Two parts, and 50 unknowns without any connection.
        let n = 60 * 60 + 40 * 40;
        let plan = check(&matrix(n + 50, grid(60, 60, 0).chain(grid(40, 40, 3600))), false);
        assert!(plan.roots.len() >= 52);
    }

    #[test]
    fn a_long_chain_is_a_single_task() {
        // In natural order, each supernode of a banded matrix is the parent of the one before it.
        let n = 60_000;
        let plan = check(&matrix(n, (0..n).flat_map(|i| (i + 1..(i + 4).min(n)).map(move |j| (i, j)))), true);
        assert_eq!(plan.tasks.len(), 1);
        assert!(plan.tasks[0].supers.len() > 1_000, "{} supernodes", plan.tasks[0].supers.len());
    }
}
