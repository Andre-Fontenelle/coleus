//! Canonical symmetric sparse CSC matrix (`SymCsc`) storing the lower triangle
//! (column-major, sorted row indices `row >= col`), matching `faer`'s supernodal
//! Cholesky native lower-triangular storage (`Side::Lower`).

use faer::MatMut;
use faer::MatRef;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};

/// Symmetric sparse matrix stored in lower-triangular CSC format (`row >= col`).
#[derive(Clone, Debug)]
pub struct SymCsc<I = u32> {
    pub nrows: usize,
    pub col_ptr: Vec<I>,
    pub row_idx: Vec<I>,
    pub values: Vec<f64>,
}

impl SymCsc<u32> {
    /// Build a canonical lower-triangular `SymCsc<u32>` from symmetric triplets.
    ///
    /// Upper-triangle entries (`row < col`) are ignored if `mirror_upper` is false,
    /// or folded into the lower triangle if `mirror_upper` is true. Duplicate
    /// `(row, col)` entries are summed deterministically.
    pub fn from_triplets(
        nrows: usize,
        triplets: &[(u32, u32, f64)],
        fold_upper_to_lower: bool,
    ) -> Self {
        let mut counts = vec![0usize; nrows];
        for &(r, c, _) in triplets {
            let (r, c) = if fold_upper_to_lower && r < c {
                (c as usize, r as usize)
            } else if r >= c {
                (r as usize, c as usize)
            } else {
                continue;
            };
            debug_assert!(r < nrows && c < nrows);
            counts[c] += 1;
        }

        let mut col_ptr = vec![0usize; nrows + 1];
        for j in 0..nrows {
            col_ptr[j + 1] = col_ptr[j] + counts[j];
        }
        let total = col_ptr[nrows];

        let mut entries: Vec<(u32, f64)> = vec![(0, 0.0); total];
        let mut cursor = col_ptr[..nrows].to_vec();
        for &(r, c, v) in triplets {
            let (r, c) = if fold_upper_to_lower && r < c {
                (c, r)
            } else if r >= c {
                (r, c)
            } else {
                continue;
            };
            let pos = cursor[c as usize];
            entries[pos] = (r, v);
            cursor[c as usize] = pos + 1;
        }

        let mut out_col_ptr = Vec::with_capacity(nrows + 1);
        let mut out_row_idx = Vec::with_capacity(total);
        let mut out_values = Vec::with_capacity(total);
        out_col_ptr.push(0u32);

        for j in 0..nrows {
            let slice = &mut entries[col_ptr[j]..col_ptr[j + 1]];
            slice.sort_unstable_by_key(|&(r, _)| r);
            let mut k = 0;
            while k < slice.len() {
                let row = slice[k].0;
                let mut sum = slice[k].1;
                k += 1;
                while k < slice.len() && slice[k].0 == row {
                    sum += slice[k].1;
                    k += 1;
                }
                out_row_idx.push(row);
                out_values.push(sum);
            }
            out_col_ptr.push(
                u32::try_from(out_row_idx.len())
                    .expect("SymCsc<u32> nnz exceeds u32::MAX"),
            );
        }

        let mat = Self {
            nrows,
            col_ptr: out_col_ptr,
            row_idx: out_row_idx,
            values: out_values,
        };
        mat.debug_check_invariants();
        mat
    }

    /// Borrow as a `faer::sparse::SparseColMatRef<'_, u32, f64>`.
    #[inline]
    pub fn as_faer(&self) -> SparseColMatRef<'_, u32, f64> {
        let sym = SymbolicSparseColMatRef::new_checked(
            self.nrows,
            self.nrows,
            &self.col_ptr,
            None,
            &self.row_idx,
        );
        SparseColMatRef::new(sym, &self.values)
    }

    /// Borrow symbolic pattern as a `faer::sparse::SymbolicSparseColMatRef<'_, u32>`.
    #[inline]
    pub fn as_faer_symbolic(&self) -> SymbolicSparseColMatRef<'_, u32> {
        SymbolicSparseColMatRef::new_checked(
            self.nrows,
            self.nrows,
            &self.col_ptr,
            None,
            &self.row_idx,
        )
    }

    /// Number of stored lower-triangle entries (including diagonal).
    #[inline]
    pub fn nnz_lower(&self) -> usize {
        self.values.len()
    }

    /// Widen index arrays to `usize` (only used as fallback if `L_nnz > i32::MAX`).
    pub fn widen_to_usize(&self) -> SymCsc<usize> {
        SymCsc {
            nrows: self.nrows,
            col_ptr: self.col_ptr.iter().map(|&x| x as usize).collect(),
            row_idx: self.row_idx.iter().map(|&x| x as usize).collect(),
            values: self.values.clone(),
        }
    }

    /// Extract the diagonal entries of the symmetric matrix.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut diag = vec![0.0; self.nrows];
        for j in 0..self.nrows {
            let start = self.col_ptr[j] as usize;
            let end = self.col_ptr[j + 1] as usize;
            for idx in start..end {
                if self.row_idx[idx] as usize == j {
                    diag[j] = self.values[idx];
                    break;
                }
            }
        }
        diag
    }

    /// Build a new `SymCsc<u32>` with `diag[i] -= sigma * mass_diag[i]` (same pattern).
    pub fn shifted_diagonal_mass(&self, mass_diag: &[f64], sigma: f64) -> Self {
        assert_eq!(mass_diag.len(), self.nrows);
        let mut out = self.clone();
        for j in 0..self.nrows {
            let start = out.col_ptr[j] as usize;
            let end = out.col_ptr[j + 1] as usize;
            let mut found = false;
            for idx in start..end {
                if out.row_idx[idx] as usize == j {
                    out.values[idx] -= sigma * mass_diag[j];
                    found = true;
                    break;
                }
            }
            assert!(
                found,
                "SymCsc::shifted_diagonal_mass requires explicit diagonal entries (missing col {j})"
            );
        }
        out
    }

    /// Compute full symmetric Frobenius norm `||A||_F` from the lower triangle.
    pub fn frobenius_norm(&self) -> f64 {
        let mut sum_sq = 0.0f64;
        for j in 0..self.nrows {
            let start = self.col_ptr[j] as usize;
            let end = self.col_ptr[j + 1] as usize;
            for idx in start..end {
                let r = self.row_idx[idx] as usize;
                let v = self.values[idx];
                if r == j {
                    sum_sq += v * v;
                } else {
                    sum_sq += 2.0 * v * v;
                }
            }
        }
        sum_sq.sqrt()
    }

    /// The same matrix without the stored entries that are exactly zero.
    pub fn without_zeros(&self) -> Self {
        let nnz = self.values.iter().filter(|&&v| v != 0.0).count();
        let mut col_ptr = Vec::with_capacity(self.nrows + 1);
        let mut row_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        col_ptr.push(0);
        for j in 0..self.nrows {
            for idx in self.col_ptr[j] as usize..self.col_ptr[j + 1] as usize {
                if self.values[idx] != 0.0 {
                    row_idx.push(self.row_idx[idx]);
                    values.push(self.values[idx]);
                }
            }
            col_ptr.push(values.len() as u32);
        }
        Self { nrows: self.nrows, col_ptr, row_idx, values }
    }

    /// Symmetric sparse-dense matrix multiply: `out = A * x`.
    pub fn spmv_dense(&self, x: MatRef<'_, f64>, mut out: MatMut<'_, f64>) {
        assert_eq!(x.nrows(), self.nrows);
        assert_eq!(out.nrows(), self.nrows);
        assert_eq!(x.ncols(), out.ncols());
        let ncols = x.ncols();

        // Phase 5: one independent pass per right-hand-side column over contiguous slices.
        // For every output entry the sequence of floating-point additions is the same as
        // the former interleaved loop, so results are bitwise identical; columns run in
        // parallel. Stored exact zeros are skipped: `M_aa` shares the `K_aa` pattern, so a
        // lumped (diagonal) mass otherwise pays ~27 multiply-adds per column for nothing.
        let col_pass = |xs: &[f64], os: &mut [f64]| {
            os.fill(0.0);
            for j in 0..self.nrows {
                let start = self.col_ptr[j] as usize;
                let end = self.col_ptr[j + 1] as usize;
                let xj = xs[j];
                let mut acc_j = os[j];
                for idx in start..end {
                    let aij = self.values[idx];
                    if aij == 0.0 {
                        continue;
                    }
                    let i = self.row_idx[idx] as usize;
                    if i == j {
                        acc_j += aij * xj;
                    } else {
                        os[i] += aij * xj;
                        acc_j += aij * xs[i];
                    }
                }
                os[j] = acc_j;
            }
        };

        let x_cols: Vec<Option<&[f64]>> =
            (0..ncols).map(|c| x.col(c).try_as_col_major().map(|v| v.as_slice())).collect();
        if x_cols.iter().any(|c| c.is_none()) || out.row_stride() != 1 {
            // Non-contiguous views (never produced by the solver): copy through owned columns.
            let xo = x.to_owned();
            let mut oo = faer::Mat::<f64>::zeros(self.nrows, ncols);
            self.spmv_dense(xo.as_ref(), oo.as_mut());
            out.copy_from(&oo);
            return;
        }
        let parallel = ncols > 1 && self.nnz_lower() >= 20_000;
        if parallel {
            use rayon::prelude::*;
            out.par_col_iter_mut().zip(x_cols.par_iter()).for_each(|(oc, xc)| {
                col_pass(xc.unwrap(), oc.try_as_col_major_mut().unwrap().as_slice_mut());
            });
        } else {
            for (c, xc) in x_cols.iter().enumerate() {
                col_pass(xc.unwrap(), out.as_mut().col_mut(c).try_as_col_major_mut().unwrap().as_slice_mut());
            }
        }
    }

    /// Build the symmetric undirected CSR adjacency graph (no self-loops, sorted neighbors).
    pub fn to_undirected_adjacency(&self) -> (Vec<usize>, Vec<u32>) {
        let n = self.nrows;
        let mut deg = vec![0usize; n];
        for j in 0..n {
            let start = self.col_ptr[j] as usize;
            let end = self.col_ptr[j + 1] as usize;
            for idx in start..end {
                let i = self.row_idx[idx] as usize;
                if i != j {
                    deg[i] += 1;
                    deg[j] += 1;
                }
            }
        }

        let mut xadj = vec![0usize; n + 1];
        for i in 0..n {
            xadj[i + 1] = xadj[i] + deg[i];
        }
        let mut adjncy = vec![0u32; xadj[n]];
        let mut cursor = xadj[..n].to_vec();

        for j in 0..n {
            let start = self.col_ptr[j] as usize;
            let end = self.col_ptr[j + 1] as usize;
            for idx in start..end {
                let i = self.row_idx[idx] as usize;
                if i != j {
                    let pi = cursor[i];
                    adjncy[pi] = j as u32;
                    cursor[i] = pi + 1;

                    let pj = cursor[j];
                    adjncy[pj] = i as u32;
                    cursor[j] = pj + 1;
                }
            }
        }

        for i in 0..n {
            adjncy[xadj[i]..xadj[i + 1]].sort_unstable();
        }
        (xadj, adjncy)
    }

    /// Verify lower-triangle CSC structural invariants in debug builds.
    pub fn debug_check_invariants(&self) {
        if cfg!(debug_assertions) {
            assert_eq!(self.col_ptr.len(), self.nrows + 1);
            assert_eq!(self.row_idx.len(), self.values.len());
            assert_eq!(self.col_ptr[0], 0);
            assert_eq!(self.col_ptr[self.nrows] as usize, self.row_idx.len());
            for j in 0..self.nrows {
                let start = self.col_ptr[j] as usize;
                let end = self.col_ptr[j + 1] as usize;
                assert!(start <= end);
                let mut prev: Option<u32> = None;
                for idx in start..end {
                    let r = self.row_idx[idx];
                    assert!((r as usize) >= j, "upper entry ({r}, {j}) in lower SymCsc");
                    assert!((r as usize) < self.nrows);
                    if let Some(p) = prev {
                        assert!(r > p, "unsorted or duplicate row index in col {j}");
                    }
                    prev = Some(r);
                }
            }
        }
    }
}

impl SymCsc<usize> {
    #[inline]
    pub fn as_faer(&self) -> SparseColMatRef<'_, usize, f64> {
        let sym = SymbolicSparseColMatRef::new_checked(
            self.nrows,
            self.nrows,
            &self.col_ptr,
            None,
            &self.row_idx,
        );
        SparseColMatRef::new(sym, &self.values)
    }

    #[inline]
    pub fn as_faer_symbolic(&self) -> SymbolicSparseColMatRef<'_, usize> {
        SymbolicSparseColMatRef::new_checked(
            self.nrows,
            self.nrows,
            &self.col_ptr,
            None,
            &self.row_idx,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn without_zeros_keeps_products_bitwise_equal() {
        // Stored zeros on and off the diagonal, and an empty last column.
        let a = SymCsc::<u32> {
            nrows: 4,
            col_ptr: vec![0, 3, 5, 7, 8],
            row_idx: vec![0, 1, 3, 1, 2, 2, 3, 3],
            values: vec![2.5, 0.0, -0.7, 0.0, 0.3, 1.1, 0.0, 0.0],
        };
        let c = a.without_zeros();
        assert_eq!(c.col_ptr, [0, 2, 3, 4, 4]);
        assert_eq!(c.row_idx, [0, 3, 2, 2]);
        assert_eq!(c.values, [2.5, -0.7, 0.3, 1.1]);

        let x = Mat::<f64>::from_fn(4, 3, |i, j| 0.1 + (i * 3 + j) as f64 / 7.0);
        let (mut ya, mut yc) = (Mat::<f64>::zeros(4, 3), Mat::<f64>::zeros(4, 3));
        a.spmv_dense(x.as_ref(), ya.as_mut());
        c.spmv_dense(x.as_ref(), yc.as_mut());
        for j in 0..3 {
            for i in 0..4 {
                assert_eq!(ya[(i, j)].to_bits(), yc[(i, j)].to_bits());
            }
        }
    }
}
