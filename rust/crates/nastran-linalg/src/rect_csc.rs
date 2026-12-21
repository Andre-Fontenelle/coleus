//! General rectangular sparse CSC matrix (`Csc`), $O(\text{nnz})$ symmetric
//! submatrix partitioning, connected-component analysis, and the `K`/`M` union
//! sparsity pattern (`UnionSymPattern`).

use std::collections::VecDeque;

use faer::{Mat, MatMut, MatRef};

use crate::sym_csc::SymCsc;

/// General rectangular sparse matrix in Compressed Sparse Column (CSC) format (`u32` indices).
#[derive(Clone, Debug)]
pub struct Csc {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptr: Vec<u32>,
    pub row_idx: Vec<u32>,
    pub values: Vec<f64>,
}

impl Csc {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0u32; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Build a sorted, duplicate-summed `Csc` from `(row, col, val)` triplets.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[(u32, u32, f64)]) -> Self {
        let mut counts = vec![0usize; ncols];
        for &(_, c, _) in triplets {
            counts[c as usize] += 1;
        }
        let mut col_ptr = vec![0usize; ncols + 1];
        for j in 0..ncols {
            col_ptr[j + 1] = col_ptr[j] + counts[j];
        }
        let mut buf: Vec<(u32, f64)> = vec![(0, 0.0); col_ptr[ncols]];
        let mut cur = col_ptr[..ncols].to_vec();
        for &(r, c, v) in triplets {
            let p = cur[c as usize];
            buf[p] = (r, v);
            cur[c as usize] = p + 1;
        }

        let mut out_ptr = Vec::with_capacity(ncols + 1);
        let mut out_row = Vec::with_capacity(buf.len());
        let mut out_val = Vec::with_capacity(buf.len());
        out_ptr.push(0u32);
        for j in 0..ncols {
            let slice = &mut buf[col_ptr[j]..col_ptr[j + 1]];
            slice.sort_unstable_by_key(|&(r, _)| r);
            let mut k = 0;
            while k < slice.len() {
                let r = slice[k].0;
                let mut sum = slice[k].1;
                k += 1;
                while k < slice.len() && slice[k].0 == r {
                    sum += slice[k].1;
                    k += 1;
                }
                if sum != 0.0 {
                    out_row.push(r);
                    out_val.push(sum);
                }
            }
            out_ptr.push(u32::try_from(out_row.len()).expect("Csc nnz exceeds u32::MAX"));
        }

        Self {
            nrows,
            ncols,
            col_ptr: out_ptr,
            row_idx: out_row,
            values: out_val,
        }
    }

    /// Sparse-dense product `out = self * x`.
    pub fn spmv_dense(&self, x: MatRef<'_, f64>, mut out: MatMut<'_, f64>) {
        assert_eq!(x.nrows(), self.ncols);
        assert_eq!(out.nrows(), self.nrows);
        assert_eq!(x.ncols(), out.ncols());
        let k = x.ncols();
        for c in 0..k {
            for r in 0..self.nrows {
                out[(r, c)] = 0.0;
            }
        }
        for j in 0..self.ncols {
            let s = self.col_ptr[j] as usize;
            let e = self.col_ptr[j + 1] as usize;
            if s == e {
                continue;
            }
            for idx in s..e {
                let i = self.row_idx[idx] as usize;
                let aij = self.values[idx];
                for c in 0..k {
                    out[(i, c)] += aij * x[(j, c)];
                }
            }
        }
    }

    /// Transposed sparse-dense product `out = self^T * x`.
    pub fn spmv_t_dense(&self, x: MatRef<'_, f64>, mut out: MatMut<'_, f64>) {
        assert_eq!(x.nrows(), self.nrows);
        assert_eq!(out.nrows(), self.ncols);
        assert_eq!(x.ncols(), out.ncols());
        let k = x.ncols();
        for c in 0..k {
            for j in 0..self.ncols {
                let s = self.col_ptr[j] as usize;
                let e = self.col_ptr[j + 1] as usize;
                let mut sum = 0.0;
                for idx in s..e {
                    let i = self.row_idx[idx] as usize;
                    sum += self.values[idx] * x[(i, c)];
                }
                out[(j, c)] = sum;
            }
        }
    }

    /// Convert to a dense `faer::Mat<f64>` (small/medium blocks only).
    pub fn to_dense(&self) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(self.nrows, self.ncols);
        for j in 0..self.ncols {
            for idx in self.col_ptr[j] as usize..self.col_ptr[j + 1] as usize {
                out[(self.row_idx[idx] as usize, j)] = self.values[idx];
            }
        }
        out
    }
}

/// Partition a symmetric lower-triangle `SymCsc<u32>` into:
/// - `A_aa`: symmetric lower-triangle principal block on `a_indices` (`len = na`)
/// - `A_ba`: rectangular `nb x na` cross block (rows in `b_indices`, cols in `a_indices`)
/// - `A_bb`: symmetric lower-triangle principal block on `b_indices` (`len = nb`)
///
/// Runs in $O(\text{nnz})$ total time without ever allocating dense arrays.
pub fn partition_sym_csc(
    a: &SymCsc<u32>,
    a_indices: &[usize],
    b_indices: &[usize],
) -> (SymCsc<u32>, Csc, SymCsc<u32>) {
    let n = a.nrows;
    let na = a_indices.len();
    let nb = b_indices.len();

    // Map global index -> (is_b, local_index)
    let mut map_a = vec![u32::MAX; n];
    for (loc, &g) in a_indices.iter().enumerate() {
        map_a[g] = loc as u32;
    }
    let mut map_b = vec![u32::MAX; n];
    for (loc, &g) in b_indices.iter().enumerate() {
        map_b[g] = loc as u32;
    }

    let mut trip_aa: Vec<(u32, u32, f64)> = Vec::new();
    let mut trip_ba: Vec<(u32, u32, f64)> = Vec::new();
    let mut trip_bb: Vec<(u32, u32, f64)> = Vec::new();

    for j in 0..n {
        let ja = map_a[j];
        let jb = map_b[j];
        let s = a.col_ptr[j] as usize;
        let e = a.col_ptr[j + 1] as usize;
        for idx in s..e {
            let i = a.row_idx[idx] as usize;
            let v = a.values[idx];
            let ia = map_a[i];
            let ib = map_b[i];

            if ja != u32::MAX && ia != u32::MAX {
                let (r, c) = if ia >= ja { (ia, ja) } else { (ja, ia) };
                trip_aa.push((r, c, v));
            } else if jb != u32::MAX && ib != u32::MAX {
                let (r, c) = if ib >= jb { (ib, jb) } else { (jb, ib) };
                trip_bb.push((r, c, v));
            } else if ib != u32::MAX && ja != u32::MAX {
                // Lower entry (i in B, j in A) -> A_ba[ib, ja]
                trip_ba.push((ib, ja, v));
            } else if ia != u32::MAX && jb != u32::MAX {
                // Lower entry (i in A, j in B) -> symmetric mirror A_ba[jb, ia]
                trip_ba.push((jb, ia, v));
            }
        }
    }

    // Ensure explicit diagonal entries in A_aa and A_bb
    for k in 0..na as u32 {
        trip_aa.push((k, k, 0.0));
    }
    for k in 0..nb as u32 {
        trip_bb.push((k, k, 0.0));
    }

    (
        SymCsc::from_triplets(na, &trip_aa, false),
        Csc::from_triplets(nb, na, &trip_ba),
        SymCsc::from_triplets(nb, &trip_bb, false),
    )
}

/// Extract a small dense symmetric submatrix on `indices` (e.g., 3×3 block for `GPSP`).
pub fn extract_dense_principal_block(a: &SymCsc<u32>, indices: &[usize]) -> Mat<f64> {
    let k = indices.len();
    let mut out = Mat::<f64>::zeros(k, k);
    for c in 0..k {
        let jc = indices[c];
        let s = a.col_ptr[jc] as usize;
        let e = a.col_ptr[jc + 1] as usize;
        let rows = &a.row_idx[s..e];
        for r in 0..k {
            let ir = indices[r];
            if ir >= jc {
                if let Ok(pos) = rows.binary_search(&(ir as u32)) {
                    let v = a.values[s + pos];
                    out[(r, c)] = v;
                    out[(c, r)] = v;
                }
            }
        }
    }
    out
}

/// Convert `SymCsc<u32>` to a full symmetric dense `faer::Mat<f64>` (used only for $n \le 500$).
pub fn sym_csc_to_dense(a: &SymCsc<u32>) -> Mat<f64> {
    let n = a.nrows;
    let mut out = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for idx in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            let i = a.row_idx[idx] as usize;
            let v = a.values[idx];
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    out
}

/// Build a lower-triangular `SymCsc<u32>` from a dense symmetric matrix (dropping exact off-diagonal zeros).
pub fn sym_csc_from_dense(m: MatRef<'_, f64>) -> SymCsc<u32> {
    let n = m.nrows();
    assert_eq!(n, m.ncols());
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_ptr.push(0u32);
    for j in 0..n {
        for i in j..n {
            let v = 0.5 * (m[(i, j)] + m[(j, i)]);
            if i == j || v != 0.0 {
                row_idx.push(i as u32);
                values.push(v);
            }
        }
        col_ptr.push(u32::try_from(row_idx.len()).expect("nnz exceeds u32::MAX"));
    }
    SymCsc {
        nrows: n,
        col_ptr,
        row_idx,
        values,
    }
}

/// Count structurally connected components in a symmetric sparse matrix using BFS
/// (counts components with nonzero connectivity or isolated DOFs).
pub fn count_connected_components(a: &SymCsc<u32>) -> usize {
    let n = a.nrows;
    if n == 0 {
        return 0;
    }
    let (xadj, adjncy) = a.to_undirected_adjacency();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comps = 0usize;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        comps += 1;
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &nb in &adjncy[xadj[u]..xadj[u + 1]] {
                let nb_u = nb as usize;
                if !visited[nb_u] {
                    visited[nb_u] = true;
                    queue.push_back(nb_u);
                }
            }
        }
    }
    comps
}

/// Precomputed lower-triangle union sparsity pattern of `K_aa` and `M_aa` so
/// $K_\sigma = K_{aa} - \sigma M_{aa}$ and Step 7's $\tilde{K} = \operatorname{blkdiag}(K_{ll}, I_{rr})$
/// update numeric values in-place on a single symbolic Cholesky analysis.
#[derive(Clone, Debug)]
pub struct UnionSymPattern {
    pub nrows: usize,
    pub col_ptr: Vec<u32>,
    pub row_idx: Vec<u32>,
    /// For each entry in `K_aa`, its destination index in `values`.
    pub k_to_union: Vec<u32>,
    /// For each entry in `M_aa`, its destination index in `values`.
    pub m_to_union: Vec<u32>,
    /// Destination index of each diagonal entry `(j, j)` in `values`.
    pub diag_pos: Vec<u32>,
}

impl UnionSymPattern {
    pub fn build(k: &SymCsc<u32>, m: &SymCsc<u32>) -> Self {
        assert_eq!(k.nrows, m.nrows);
        let n = k.nrows;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(k.nnz_lower().max(m.nnz_lower()));
        let mut k_to_union = vec![0u32; k.nnz_lower()];
        let mut m_to_union = vec![0u32; m.nnz_lower()];
        let mut diag_pos = vec![0u32; n];
        col_ptr.push(0u32);

        for j in 0..n {
            let ks = k.col_ptr[j] as usize;
            let ke = k.col_ptr[j + 1] as usize;
            let ms = m.col_ptr[j] as usize;
            let me = m.col_ptr[j + 1] as usize;

            let mut ki = ks;
            let mut mi = ms;
            let mut wrote_diag = false;

            while ki < ke || mi < me {
                let kr = if ki < ke { k.row_idx[ki] } else { u32::MAX };
                let mr = if mi < me { m.row_idx[mi] } else { u32::MAX };
                let r = kr.min(mr);
                if !wrote_diag && r > j as u32 {
                    let pos = row_idx.len() as u32;
                    row_idx.push(j as u32);
                    diag_pos[j] = pos;
                    wrote_diag = true;
                }
                let pos = row_idx.len() as u32;
                row_idx.push(r);
                if r == j as u32 {
                    diag_pos[j] = pos;
                    wrote_diag = true;
                }
                if kr == r {
                    k_to_union[ki] = pos;
                    ki += 1;
                }
                if mr == r {
                    m_to_union[mi] = pos;
                    mi += 1;
                }
            }
            if !wrote_diag {
                let pos = row_idx.len() as u32;
                row_idx.push(j as u32);
                diag_pos[j] = pos;
            }
            col_ptr.push(u32::try_from(row_idx.len()).expect("union nnz exceeds u32::MAX"));
        }

        Self {
            nrows: n,
            col_ptr,
            row_idx,
            k_to_union,
            m_to_union,
            diag_pos,
        }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Materialize a `SymCsc<u32>` with `values = K - sigma * M` (optionally equilibrated by `s_vec`).
    pub fn build_shifted(
        &self,
        k: &SymCsc<u32>,
        m: &SymCsc<u32>,
        sigma: f64,
        s_vec: Option<&[f64]>,
    ) -> SymCsc<u32> {
        let mut values = vec![0.0f64; self.nnz()];
        for (ki, &u) in self.k_to_union.iter().enumerate() {
            values[u as usize] += k.values[ki];
        }
        if sigma != 0.0 {
            for (mi, &u) in self.m_to_union.iter().enumerate() {
                values[u as usize] -= sigma * m.values[mi];
            }
        }
        if let Some(s) = s_vec {
            for j in 0..self.nrows {
                let sj = s[j];
                let start = self.col_ptr[j] as usize;
                let end = self.col_ptr[j + 1] as usize;
                for idx in start..end {
                    let i = self.row_idx[idx] as usize;
                    values[idx] *= s[i] * sj;
                }
            }
        }
        SymCsc {
            nrows: self.nrows,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            values,
        }
    }

    /// Materialize Step 7's augmented $\tilde{K} = \begin{bmatrix} K_{ll} & 0 \\ 0 & I_{rr} \end{bmatrix}$
    /// directly inside the exact same Step 8 union sparsity pattern (optionally equilibrated on `l`).
    pub fn build_rbmg_tilde(
        &self,
        k: &SymCsc<u32>,
        is_r_dof: &[bool],
        s_vec: Option<&[f64]>,
    ) -> SymCsc<u32> {
        let mut values = vec![0.0f64; self.nnz()];
        for (ki, &u) in self.k_to_union.iter().enumerate() {
            values[u as usize] = k.values[ki];
        }
        for j in 0..self.nrows {
            let start = self.col_ptr[j] as usize;
            let end = self.col_ptr[j + 1] as usize;
            for idx in start..end {
                let i = self.row_idx[idx] as usize;
                if is_r_dof[i] || is_r_dof[j] {
                    values[idx] = if i == j { 1.0 } else { 0.0 };
                } else if let Some(s) = s_vec {
                    values[idx] *= s[i] * s[j];
                }
            }
        }
        SymCsc {
            nrows: self.nrows,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            values,
        }
    }
}
