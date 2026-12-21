//! Fortran 77 C-ABI BLAS shim backed by `faer` SIMD kernels so sequential MUMPS
//! (`libseq`, zero OpenMP) shares `rayon` threads without oversubscription or
//! external OpenBLAS/libgomp linkage.

use std::ffi::{c_char, c_int};

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, MatMut, MatRef, Par};

#[inline]
fn is_trans(c: c_char) -> bool {
    let u = (c as u8).to_ascii_uppercase();
    u == b'T' || u == b'C'
}

#[inline]
fn is_upper(c: c_char) -> bool {
    (c as u8).to_ascii_uppercase() == b'U'
}

#[inline]
fn is_left(c: c_char) -> bool {
    (c as u8).to_ascii_uppercase() == b'L'
}

#[inline]
fn is_unit(c: c_char) -> bool {
    (c as u8).to_ascii_uppercase() == b'U'
}

/// Core `dgemm` implementation forwarding to `faer::linalg::matmul::matmul`.
pub unsafe fn dgemm_impl(
    transa: c_char,
    transb: c_char,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: *const f64,
    lda: c_int,
    b: *const f64,
    ldb: c_int,
    beta: f64,
    c: *mut f64,
    ldc: c_int,
) {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let (lda, ldb, ldc) = (lda as usize, ldb as usize, ldc as usize);
    if m == 0 || n == 0 {
        return;
    }

    let c_slice = unsafe { std::slice::from_raw_parts_mut(c, ldc * n) };
    let c_full = MatMut::from_column_major_slice_mut(c_slice, ldc, n);
    let mut c_mat = c_full.subrows_mut(0, m);

    if beta == 0.0 {
        for j in 0..n {
            for i in 0..m {
                c_mat[(i, j)] = 0.0;
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            for i in 0..m {
                c_mat[(i, j)] *= beta;
            }
        }
    }

    if k == 0 || alpha == 0.0 {
        return;
    }

    let ta = is_trans(transa);
    let tb = is_trans(transb);
    let (a_rows, a_cols) = if ta { (k, m) } else { (m, k) };
    let (b_rows, b_cols) = if tb { (n, k) } else { (k, n) };

    let a_slice = unsafe { std::slice::from_raw_parts(a, lda * a_cols) };
    let b_slice = unsafe { std::slice::from_raw_parts(b, ldb * b_cols) };
    let a_raw = MatRef::from_column_major_slice(a_slice, lda, a_cols).subrows(0, a_rows);
    let b_raw = MatRef::from_column_major_slice(b_slice, ldb, b_cols).subrows(0, b_rows);

    let a_op = if ta { a_raw.transpose() } else { a_raw };
    let b_op = if tb { b_raw.transpose() } else { b_raw };

    matmul(
        c_mat.as_mut(),
        Accum::Add,
        a_op,
        b_op,
        alpha,
        Par::rayon(0),
    );
}

/// Core `dsyrk` implementation forwarding to `faer`'s triangular SIMD GEMM.
pub unsafe fn dsyrk_impl(
    uplo: c_char,
    trans: c_char,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: *const f64,
    lda: c_int,
    beta: f64,
    c: *mut f64,
    ldc: c_int,
) {
    let (n, k) = (n as usize, k as usize);
    let (lda, ldc) = (lda as usize, ldc as usize);
    if n == 0 {
        return;
    }
    let upper = is_upper(uplo);
    let tr = is_trans(trans);

    let c_slice = unsafe { std::slice::from_raw_parts_mut(c, ldc * n) };
    let c_full = MatMut::from_column_major_slice_mut(c_slice, ldc, n);
    let mut c_mat = c_full.subrows_mut(0, n);

    if beta == 0.0 {
        for j in 0..n {
            if upper {
                for i in 0..=j {
                    c_mat[(i, j)] = 0.0;
                }
            } else {
                for i in j..n {
                    c_mat[(i, j)] = 0.0;
                }
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            if upper {
                for i in 0..=j {
                    c_mat[(i, j)] *= beta;
                }
            } else {
                for i in j..n {
                    c_mat[(i, j)] *= beta;
                }
            }
        }
    }

    if k == 0 || alpha == 0.0 {
        return;
    }

    let (a_rows, a_cols) = if tr { (k, n) } else { (n, k) };
    let a_slice = unsafe { std::slice::from_raw_parts(a, lda * a_cols) };
    let a_raw = MatRef::from_column_major_slice(a_slice, lda, a_cols).subrows(0, a_rows);
    let lhs = if tr { a_raw.transpose() } else { a_raw };
    let rhs = lhs.transpose();
    let dst_struct = if upper {
        BlockStructure::TriangularUpper
    } else {
        BlockStructure::TriangularLower
    };

    tri_matmul(
        c_mat.as_mut(),
        dst_struct,
        Accum::Add,
        lhs,
        BlockStructure::Rectangular,
        rhs,
        BlockStructure::Rectangular,
        alpha,
        Par::rayon(0),
    );
}

/// Core `dtrsm` implementation forwarding to `faer::linalg::triangular_solve`.
pub unsafe fn dtrsm_impl(
    side: c_char,
    uplo: c_char,
    transa: c_char,
    diag: c_char,
    m: c_int,
    n: c_int,
    alpha: f64,
    a: *const f64,
    lda: c_int,
    b: *mut f64,
    ldb: c_int,
) {
    let (m, n) = (m as usize, n as usize);
    let (lda, ldb) = (lda as usize, ldb as usize);
    if m == 0 || n == 0 {
        return;
    }
    let b_slice = unsafe { std::slice::from_raw_parts_mut(b, ldb * n) };
    let b_full = MatMut::from_column_major_slice_mut(b_slice, ldb, n);
    let mut b_mat = b_full.subrows_mut(0, m);

    if alpha == 0.0 {
        for j in 0..n {
            for i in 0..m {
                b_mat[(i, j)] = 0.0;
            }
        }
        return;
    }
    if alpha != 1.0 {
        for j in 0..n {
            for i in 0..m {
                b_mat[(i, j)] *= alpha;
            }
        }
    }

    let left = is_left(side);
    let upper = is_upper(uplo);
    let tr = is_trans(transa);
    let unit = is_unit(diag);
    let dim_a = if left { m } else { n };

    let a_slice = unsafe { std::slice::from_raw_parts(a, lda * dim_a) };
    let a_raw = MatRef::from_column_major_slice(a_slice, lda, dim_a).subrows(0, dim_a);
    let a_op = if tr { a_raw.transpose() } else { a_raw };
    let eff_upper = upper ^ tr;

    let par = Par::rayon(0);
    use faer::linalg::triangular_solve as ts;
    if left {
        match (eff_upper, unit) {
            (false, false) => ts::solve_lower_triangular_in_place(a_op, b_mat.as_mut(), par),
            (false, true) => ts::solve_unit_lower_triangular_in_place(a_op, b_mat.as_mut(), par),
            (true, false) => ts::solve_upper_triangular_in_place(a_op, b_mat.as_mut(), par),
            (true, true) => ts::solve_unit_upper_triangular_in_place(a_op, b_mat.as_mut(), par),
        }
    } else {
        // Right solve: X * A = B  <=>  A^T * X^T = B^T
        let mut bt = b_mat.as_mut().transpose_mut();
        let at = a_op.transpose();
        match (!eff_upper, unit) {
            (false, false) => ts::solve_lower_triangular_in_place(at, bt.as_mut(), par),
            (false, true) => ts::solve_unit_lower_triangular_in_place(at, bt.as_mut(), par),
            (true, false) => ts::solve_upper_triangular_in_place(at, bt.as_mut(), par),
            (true, true) => ts::solve_unit_upper_triangular_in_place(at, bt.as_mut(), par),
        }
    }
}

/// Core `dgemv` implementation.
pub unsafe fn dgemv_impl(
    trans: c_char,
    m: c_int,
    n: c_int,
    alpha: f64,
    a: *const f64,
    lda: c_int,
    x: *const f64,
    incx: c_int,
    beta: f64,
    y: *mut f64,
    incy: c_int,
) {
    let (m, n, lda) = (m as usize, n as usize, lda as usize);
    let tr = is_trans(trans);
    let (len_x, len_y) = if tr { (m, n) } else { (n, m) };
    let a_slice = unsafe { std::slice::from_raw_parts(a, lda * n) };

    let idx = |i: usize, len: usize, inc: c_int| -> isize {
        if inc > 0 {
            (i as isize) * (inc as isize)
        } else {
            ((len - 1 - i) as isize) * (-inc as isize)
        }
    };

    for i in 0..len_y {
        let yi = unsafe { y.offset(idx(i, len_y, incy)) };
        unsafe {
            *yi = if beta == 0.0 { 0.0 } else { (*yi) * beta };
        }
    }
    if alpha == 0.0 || m == 0 || n == 0 {
        return;
    }
    if !tr {
        for j in 0..n {
            let xj = unsafe { *x.offset(idx(j, len_x, incx)) } * alpha;
            if xj != 0.0 {
                let col = &a_slice[j * lda..j * lda + m];
                for i in 0..m {
                    unsafe {
                        *y.offset(idx(i, len_y, incy)) += col[i] * xj;
                    }
                }
            }
        }
    } else {
        for j in 0..n {
            let col = &a_slice[j * lda..j * lda + m];
            let mut acc = 0.0;
            for i in 0..m {
                let xi = unsafe { *x.offset(idx(i, len_x, incx)) };
                acc += col[i] * xi;
            }
            unsafe {
                *y.offset(idx(j, len_y, incy)) += alpha * acc;
            }
        }
    }
}

#[cfg(any(feature = "system-mumps", feature = "export-blas-shim"))]
mod exported {
    use super::*;

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dgemm_(
        transa: *const c_char,
        transb: *const c_char,
        m: *const c_int,
        n: *const c_int,
        k: *const c_int,
        alpha: *const f64,
        a: *const f64,
        lda: *const c_int,
        b: *const f64,
        ldb: *const c_int,
        beta: *const f64,
        c: *mut f64,
        ldc: *const c_int,
    ) {
        unsafe {
            dgemm_impl(
                *transa, *transb, *m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc,
            );
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dsyrk_(
        uplo: *const c_char,
        trans: *const c_char,
        n: *const c_int,
        k: *const c_int,
        alpha: *const f64,
        a: *const f64,
        lda: *const c_int,
        beta: *const f64,
        c: *mut f64,
        ldc: *const c_int,
    ) {
        unsafe {
            dsyrk_impl(*uplo, *trans, *n, *k, *alpha, a, *lda, *beta, c, *ldc);
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dtrsm_(
        side: *const c_char,
        uplo: *const c_char,
        transa: *const c_char,
        diag: *const c_char,
        m: *const c_int,
        n: *const c_int,
        alpha: *const f64,
        a: *const f64,
        lda: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
    ) {
        unsafe {
            dtrsm_impl(
                *side, *uplo, *transa, *diag, *m, *n, *alpha, a, *lda, b, *ldb,
            );
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dgemv_(
        trans: *const c_char,
        m: *const c_int,
        n: *const c_int,
        alpha: *const f64,
        a: *const f64,
        lda: *const c_int,
        x: *const f64,
        incx: *const c_int,
        beta: *const f64,
        y: *mut f64,
        incy: *const c_int,
    ) {
        unsafe {
            dgemv_impl(*trans, *m, *n, *alpha, a, *lda, x, *incx, *beta, y, *incy);
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dscal_(n: *const c_int, da: *const f64, dx: *mut f64, incx: *const c_int) {
        let (n, da, incx) = unsafe { (*n as usize, *da, *incx as isize) };
        if incx == 1 {
            for i in 0..n {
                unsafe { *dx.add(i) *= da };
            }
        } else {
            for i in 0..n {
                unsafe { *dx.offset((i as isize) * incx) *= da };
            }
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn daxpy_(
        n: *const c_int,
        da: *const f64,
        dx: *const f64,
        incx: *const c_int,
        dy: *mut f64,
        incy: *const c_int,
    ) {
        let (n, da, incx, incy) = unsafe { (*n as usize, *da, *incx as isize, *incy as isize) };
        if da == 0.0 {
            return;
        }
        for i in 0..n {
            unsafe {
                let xv = *dx.offset((i as isize) * incx);
                *dy.offset((i as isize) * incy) += da * xv;
            }
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn dcopy_(
        n: *const c_int,
        dx: *const f64,
        incx: *const c_int,
        dy: *mut f64,
        incy: *const c_int,
    ) {
        let (n, incx, incy) = unsafe { (*n as usize, *incx as isize, *incy as isize) };
        for i in 0..n {
            unsafe {
                *dy.offset((i as isize) * incy) = *dx.offset((i as isize) * incx);
            }
        }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn idamax_(n: *const c_int, dx: *const f64, incx: *const c_int) -> c_int {
        let (n, incx) = unsafe { (*n as usize, *incx as isize) };
        if n == 0 {
            return 0;
        }
        let mut best_idx = 0usize;
        let mut best_val = unsafe { (*dx).abs() };
        for i in 1..n {
            let v = unsafe { (*dx.offset((i as isize) * incx)).abs() };
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        (best_idx + 1) as c_int
    }
}
