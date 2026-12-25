//! Dense products and small factorizations for the sparse solver, without `faer`'s own threads.
//!
//! On x86, `faer` shares every product above a small size between all threads, which then wait
//! for each other in spin loops. If one of them is not running, because there are more threads
//! than processors or another program is busy, all the others burn time until it is back. With
//! twice as many threads as processors, that made the solver more than 10 times slower.
//!
//! Here each task computes one slice of rows on its own, and `rayon` threads without work sleep.
//! The slices depend only on the size of the matrices, so results do not depend on the number
//! of threads. Dense factorizations run on one thread, whatever their size: with several, `faer`
//! gives other bits for some matrices.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as llt;
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};
use rayon::prelude::*;

/// Rows of one task.
const ROWS: usize = 4096;
/// Multiply-adds below which a product is not worth sharing.
const MIN_SHARED: usize = 1 << 20;

/// A pool for one solve. Also stops `faer` from starting threads unless it is told to, in the whole
/// process: its operators, such as `a * b`, and its dense factorizations otherwise use all threads
/// of the pool, and the results of some of them depend on how many there are.
pub fn thread_pool(threads: usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    faer::set_global_parallelism(Par::Seq);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build()
}

fn is_shared(rows: usize, a: usize, b: usize) -> bool {
    rows > ROWS && rows.saturating_mul(a).saturating_mul(b) >= MIN_SHARED
}

/// `A B`, for a tall `A`.
pub fn mul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
    if is_shared(a.nrows(), a.ncols(), b.ncols()) {
        out.as_mut().par_row_chunks_mut(ROWS).zip(a.par_row_chunks(ROWS)).for_each(|(o, a)| {
            matmul(o, Accum::Replace, a, b, 1.0, Par::Seq);
        });
    } else {
        matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    }
    out
}

/// Writes `A^T B`, or adds a multiple of it, for a `B` with few columns.
///
/// The product runs as `(B^T A)^T`. Of the two factors only the left one is copied to a packed
/// buffer, and that is then the small `B` instead of all of `A`.
pub(crate) fn tmul_narrow(mut out: MatMut<'_, f64>, accum: Accum, a: MatRef<'_, f64>, b: MatRef<'_, f64>, alpha: f64) {
    /// Entries of the buffer for `B^T A`, small enough for the stack.
    const BUFFER: usize = 512;
    let (p, k) = out.shape();
    if k > 16 || p < 8 {
        return matmul(out, accum, a.transpose(), b, alpha, Par::Seq);
    }
    let mut t = [0.0f64; BUFFER];
    let step = BUFFER / k.max(1);
    for first in (0..p).step_by(step) {
        let cols = step.min(p - first);
        let mut t = MatMut::from_column_major_slice_mut(&mut t[..k * cols], k, cols);
        matmul(t.as_mut(), Accum::Replace, b.transpose(), a.subcols(first, cols), alpha, Par::Seq);
        for c in 0..k {
            for i in 0..cols {
                match accum {
                    Accum::Replace => out[(first + i, c)] = t[(c, i)],
                    Accum::Add => out[(first + i, c)] += t[(c, i)],
                }
            }
        }
    }
}

/// `A^T B`, for tall `A` and `B`.
pub fn tmul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    assert_eq!(a.nrows(), b.nrows());
    let part = |a: MatRef<'_, f64>, b: MatRef<'_, f64>| {
        let mut out = Mat::<f64>::zeros(a.ncols(), b.ncols());
        tmul_narrow(out.as_mut(), Accum::Replace, a, b, 1.0);
        out
    };
    if !is_shared(a.nrows(), a.ncols(), b.ncols()) {
        return part(a, b);
    }
    // Added in order, whichever task finishes first.
    let parts: Vec<Mat<f64>> =
        a.par_row_chunks(ROWS).zip(b.par_row_chunks(ROWS)).map(|(a, b)| part(a, b)).collect();
    let mut parts = parts.into_iter();
    let mut out = parts.next().unwrap();
    for p in parts {
        out += &p;
    }
    out
}

/// Removes the part of `v` in the space of the `M`-orthonormal blocks `q`, and updates `mv = M v`.
///
/// This is classical Gram-Schmidt against all blocks at once, twice, because one pass leaves
/// round-off behind. Each pass goes through the memory of `q` and `mq` only once.
pub(crate) fn m_orthogonalize(v: &mut Mat<f64>, mv: &mut Mat<f64>, q: &[Mat<f64>], mq: &[Mat<f64>]) {
    let (n, k) = (v.nrows(), v.ncols());
    let blocks: Vec<(&Mat<f64>, &Mat<f64>)> = q.iter().zip(mq).filter(|(q, _)| q.ncols() > 0).collect();
    let p: usize = blocks.iter().map(|(q, _)| q.ncols()).sum();
    if n == 0 || k == 0 || p == 0 {
        return;
    }
    let starts: Vec<usize> = (0..n).step_by(ROWS).collect();
    let min_len = if is_shared(n, p, k) { 1 } else { starts.len() };
    for _pass in 0..2 {
        // C = Q^T (M V), added in order.
        let parts: Vec<Mat<f64>> = starts
            .par_iter()
            .with_min_len(min_len)
            .map(|&start| {
                let rows = ROWS.min(n - start);
                let mv = mv.as_ref().subrows(start, rows);
                let mut c = Mat::<f64>::zeros(p, k);
                let mut at = 0;
                for (q, _) in &blocks {
                    let q = q.as_ref().subrows(start, rows);
                    let c = c.as_mut().subrows_mut(at, q.ncols());
                    matmul(c, Accum::Replace, q.transpose(), mv, 1.0, Par::Seq);
                    at += q.ncols();
                }
                c
            })
            .collect();
        let mut parts = parts.into_iter();
        let mut c = parts.next().unwrap();
        for part in parts {
            c += &part;
        }
        // V -= Q C,  MV -= MQ C
        v.as_mut()
            .par_row_chunks_mut(ROWS)
            .zip(mv.as_mut().par_row_chunks_mut(ROWS))
            .zip(&starts)
            .with_min_len(min_len)
            .for_each(|((mut v, mut mv), &start)| {
                let (mut at, rows) = (0, v.nrows());
                for (q, mq) in &blocks {
                    let c = c.as_ref().subrows(at, q.ncols());
                    matmul(v.as_mut(), Accum::Add, q.as_ref().subrows(start, rows), c, -1.0, Par::Seq);
                    matmul(mv.as_mut(), Accum::Add, mq.as_ref().subrows(start, rows), c, -1.0, Par::Seq);
                    at += q.ncols();
                }
            });
    }
}

/// `A[:, 0..k] = A[:, 0..U.nrows()] U` in place, one slice of rows at a time.
pub(crate) fn rotate_in_place(a: &mut Mat<f64>, u: MatRef<'_, f64>) {
    let (m, k) = u.shape();
    if a.nrows() == 0 || k == 0 {
        return;
    }
    let one = |mut a: MatMut<'_, f64>| {
        let mut t = Mat::<f64>::zeros(a.nrows(), k);
        matmul(t.as_mut(), Accum::Replace, a.as_ref().subcols(0, m), u, 1.0, Par::Seq);
        a.as_mut().subcols_mut(0, k).copy_from(&t);
    };
    if is_shared(a.nrows(), m, k) {
        a.as_mut().par_row_chunks_mut(ROWS).for_each(one);
    } else {
        for start in (0..a.nrows()).step_by(ROWS) {
            let rows = ROWS.min(a.nrows() - start);
            one(a.as_mut().subrows_mut(start, rows));
        }
    }
}

/// `A U - B V`, for tall `A` and `B` of the same shape.
pub(crate) fn mul_sub(a: MatRef<'_, f64>, u: MatRef<'_, f64>, b: MatRef<'_, f64>, v: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), u.ncols());
    let one = |mut o: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>| {
        matmul(o.as_mut(), Accum::Replace, a, u, 1.0, Par::Seq);
        matmul(o, Accum::Add, b, v, -1.0, Par::Seq);
    };
    if is_shared(a.nrows(), 2 * a.ncols(), u.ncols()) {
        out.as_mut()
            .par_row_chunks_mut(ROWS)
            .zip(a.par_row_chunks(ROWS))
            .zip(b.par_row_chunks(ROWS))
            .for_each(|((o, a), b)| one(o, a, b));
    } else {
        one(out.as_mut(), a, b);
    }
    out
}

/// One pass of `V -= Q (Q^T MV)` over all blocks `q`. `M V` must then be updated by the caller.
fn project_out_once(v: &mut Mat<f64>, mv: MatRef<'_, f64>, q: &[MatRef<'_, f64>], p: usize) {
    let (n, k) = (v.nrows(), v.ncols());
    let starts: Vec<usize> = (0..n).step_by(ROWS).collect();
    let min_len = if is_shared(n, p, k) { 1 } else { starts.len() };
    let parts: Vec<Mat<f64>> = starts
        .par_iter()
        .with_min_len(min_len)
        .map(|&start| {
            let rows = ROWS.min(n - start);
            let mv = mv.subrows(start, rows);
            let mut c = Mat::<f64>::zeros(p, k);
            let mut at = 0;
            for q in q {
                let q = q.subrows(start, rows);
                tmul_narrow(c.as_mut().subrows_mut(at, q.ncols()), Accum::Replace, q, mv, 1.0);
                at += q.ncols();
            }
            c
        })
        .collect();
    let mut parts = parts.into_iter();
    let mut c = parts.next().unwrap();
    for part in parts {
        c += &part;
    }
    v.as_mut().par_row_chunks_mut(ROWS).zip(&starts).with_min_len(min_len).for_each(|(mut v, &start)| {
        let (mut at, rows) = (0, v.nrows());
        for q in q {
            let c = c.as_ref().subrows(at, q.ncols());
            matmul(v.as_mut(), Accum::Add, q.subrows(start, rows), c, -1.0, Par::Seq);
            at += q.ncols();
        }
    });
}

/// Like [`m_orthogonalize`], for a basis stored without `M Q`: `mass` computes `M V` after each of
/// the `passes`.
pub(crate) fn orthogonalize(
    v: &mut Mat<f64>,
    mv: &mut Mat<f64>,
    q: &[MatRef<'_, f64>],
    passes: usize,
    mass: &dyn Fn(MatRef<'_, f64>) -> Mat<f64>,
) {
    let q: Vec<MatRef<'_, f64>> = q.iter().copied().filter(|q| q.ncols() > 0).collect();
    let p: usize = q.iter().map(|q| q.ncols()).sum();
    if v.nrows() == 0 || v.ncols() == 0 || p == 0 {
        return;
    }
    for _ in 0..passes {
        project_out_once(v, mv.as_ref(), &q, p);
        *mv = mass(v.as_ref());
    }
}

/// Eigenvalues in ascending order, and the eigenvectors in the columns of `u`.
pub struct SymEigen {
    pub s: Vec<f64>,
    pub u: Mat<f64>,
}

/// Eigendecomposition of a symmetric matrix from its lower triangle, or `None` without convergence.
pub fn sym_eigen(a: MatRef<'_, f64>) -> Option<SymEigen> {
    let n = a.nrows();
    if n == 0 {
        return Some(SymEigen { s: vec![], u: Mat::zeros(0, 0) });
    }
    let par = Par::Seq;
    // `faer` treats some entries below an absolute limit of about 1e-15 as zero. The matrices of
    // the mode search have entries of 1e-9 and less, so bring the largest one near 1.
    let largest = (0..n).flat_map(|j| (j..n).map(move |i| a[(i, j)].abs())).fold(0.0f64, f64::max);
    let scale = power_of_two_below(largest);
    let a = Mat::<f64>::from_fn(n, n, |i, j| if i >= j { a[(i, j)] / scale } else { 0.0 });
    let a = a.as_ref();
    let mut s = faer::diag::Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(n, ComputeEigenvectors::Yes, par, Spec::default()));
    self_adjoint_evd(a, s.as_mut(), Some(u.as_mut()), par, MemStack::new(&mut mem), Spec::default()).ok()?;
    Some(SymEigen { s: s.column_vector().iter().map(|v| v * scale).collect(), u })
}

/// The largest power of two that is not above `x`, from the exponent bits, so that dividing by it
/// is exact. 1 for zero, infinity and NaN.
fn power_of_two_below(x: f64) -> f64 {
    let exponent = x.abs().to_bits() & f64::INFINITY.to_bits();
    if exponent == 0 || exponent == f64::INFINITY.to_bits() { 1.0 } else { f64::from_bits(exponent) }
}

/// Singular values in descending order and the left singular vectors, one column for each, or
/// `None` without convergence.
pub(crate) fn left_svd(a: MatRef<'_, f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let par = Par::Seq;
    let (thin, none) = (ComputeSvdVectors::Thin, ComputeSvdVectors::No);
    let mut s = faer::diag::Diag::<f64>::zeros(k);
    let mut u = Mat::<f64>::zeros(m, k);
    let mut mem = MemBuffer::new(svd_scratch::<f64>(m, n, thin, none, par, Spec::default()));
    svd(a, s.as_mut(), Some(u.as_mut()), None, par, MemStack::new(&mut mem), Spec::default()).ok()?;
    Some((s.column_vector().iter().copied().collect(), u))
}

/// `L` of `A = L L^T` from the lower triangle, zero above the diagonal, or `None` if `A` is not
/// positive definite.
pub(crate) fn cholesky(a: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    let par = Par::Seq;
    let mut l = Mat::<f64>::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { 0.0 });
    let mut mem = MemBuffer::new(llt::cholesky_in_place_scratch::<f64>(n, par, Spec::default()));
    llt::cholesky_in_place(l.as_mut(), Default::default(), par, MemStack::new(&mut mem), Spec::default()).ok()?;
    for j in 1..n {
        for i in 0..j {
            l[(i, j)] = 0.0;
        }
    }
    Some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tall(n: usize, k: usize, seed: usize) -> Mat<f64> {
        Mat::from_fn(n, k, |i, j| (((i * 31 + j * 17 + seed) % 101) as f64 - 50.0) / 7.0)
    }

    fn max_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        (a - b).norm_max()
    }

    #[test]
    fn products_match_faer_and_do_not_depend_on_the_number_of_threads() {
        // Shared and not shared, with an incomplete last slice, and empty.
        for (n, p, q) in [(3 * ROWS + 123, 40, 7), (3 * ROWS, 30, 30), (500, 6, 7), (ROWS + 1, 0, 3), (0, 2, 2)] {
            let (a, b, c) = (tall(n, p, 1), tall(n, q, 2), tall(p, q, 3));
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| (tmul(a.as_ref(), b.as_ref()), mul(a.as_ref(), c.as_ref())))
            };
            let (t1, m1) = run(1);
            let (t5, m5) = run(5);
            assert!(t1 == t5 && m1 == m5);
            assert!(max_diff(&t1, &(a.transpose() * &b)) <= 1e-9 * n.max(1) as f64);
            assert!(max_diff(&m1, &(&a * &c)) <= 1e-9);
        }
    }

    #[test]
    fn m_orthogonalize_removes_all_blocks_whatever_the_number_of_threads() {
        for (n, sizes) in [(3 * ROWS + 123, vec![7, 0, 5, 7]), (300, vec![3, 2]), (300, vec![])] {
            let p: usize = sizes.iter().sum();
            let mass = |a: &Mat<f64>| Mat::from_fn(n, a.ncols(), |i, j| a[(i, j)] * (1.0 + (i % 5) as f64));
            // An M-orthonormal basis, cut into blocks.
            let a = Mat::<f64>::from_fn(n, p, |i, j| ((i * (j + 2)) as f64 * 0.37).sin());
            let e = sym_eigen(tmul(a.as_ref(), mass(&a).as_ref()).as_ref()).unwrap();
            let basis = mul(a.as_ref(), Mat::from_fn(p, p, |i, j| e.u[(i, j)] / e.s[j].sqrt()).as_ref());
            let mut at = 0;
            let q: Vec<Mat<f64>> = sizes
                .iter()
                .map(|&c| {
                    at += c;
                    basis.as_ref().subcols(at - c, c).to_owned()
                })
                .collect();
            let mq: Vec<Mat<f64>> = q.iter().map(mass).collect();

            let v0 = tall(n, 7, 4);
            let run = |threads: usize| {
                let (mut v, mut mv) = (v0.clone(), mass(&v0));
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| m_orthogonalize(&mut v, &mut mv, &q, &mq));
                (v, mv)
            };
            let (v, mv) = run(1);
            assert!((v.clone(), mv.clone()) == run(5));
            assert!(max_diff(&mv, &mass(&v)) <= 1e-10);
            let size = tmul(v0.as_ref(), mass(&v0).as_ref()).norm_max().sqrt();
            assert!(tmul(basis.as_ref(), mv.as_ref()).norm_max() <= 1e-13 * size);
            // Only parts along the basis were removed.
            let c = tmul(basis.as_ref(), mass(&v0).as_ref());
            assert!(max_diff(&(&v + mul(basis.as_ref(), c.as_ref())), &v0) <= 1e-10);
        }
    }

    #[test]
    fn products_for_the_stored_basis_match_the_plain_ones_whatever_the_number_of_threads() {
        // With an incomplete last slice: shared, and not shared.
        for (n, p, k) in [(3 * ROWS + 123, 40, 9), (300, 6, 4)] {
            let (a, b) = (tall(n, p + 2, 1), tall(n, p, 2));
            let (u, w) = (tall(p, k, 3), tall(p, k, 4));
            let mass = |a: MatRef<'_, f64>| Mat::from_fn(n, a.ncols(), |i, j| a[(i, j)] * (1.0 + (i % 5) as f64));
            // An M-orthonormal basis in two blocks and an empty one.
            let c = Mat::<f64>::from_fn(n, p, |i, j| ((i * (j + 2)) as f64 * 0.37).sin());
            let e = sym_eigen(tmul(c.as_ref(), mass(c.as_ref()).as_ref()).as_ref()).unwrap();
            let q = mul(c.as_ref(), Mat::from_fn(p, p, |i, j| e.u[(i, j)] / e.s[j].sqrt()).as_ref());
            let q = q.as_ref();
            let blocks = [q.subcols(0, 2), q.subcols(2, 0), q.subcols(2, p - 2)];

            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let mut turned = a.clone();
                    rotate_in_place(&mut turned, u.as_ref());
                    let difference = mul_sub(a.as_ref().subcols(0, p), u.as_ref(), b.as_ref(), w.as_ref());
                    let (mut v, mut mv) = (tall(n, k, 5), mass(tall(n, k, 5).as_ref()));
                    orthogonalize(&mut v, &mut mv, &blocks, 2, &mass);
                    (turned, difference, v, mv)
                })
            };
            let (turned, difference, v, mv) = run(1);
            assert!((turned.clone(), difference.clone(), v.clone(), mv.clone()) == run(5));
            let au = a.as_ref().subcols(0, p) * &u;
            assert!(max_diff(&turned.as_ref().subcols(0, k).to_owned(), &au) <= 1e-9);
            assert!(turned.as_ref().subcols(k, p + 2 - k) == a.as_ref().subcols(k, p + 2 - k));
            assert!(max_diff(&difference, &(&au - &b * &w)) <= 1e-9);
            assert!(mv == mass(v.as_ref()));
            assert!(tmul(q, mv.as_ref()).norm_max() <= 1e-11);
            let c = tmul(q, mass(tall(n, k, 5).as_ref()).as_ref());
            assert!(max_diff(&(&v + q * &c), &tall(n, k, 5)) <= 1e-10);
        }
    }

    #[test]
    fn small_factorizations_reproduce_the_matrix() {
        let b = tall(60, 20, 5);
        let mut a = b.transpose() * &b;
        for i in 0..20 {
            a[(i, i)] += 1.0;
        }
        let l = cholesky(a.as_ref()).unwrap();
        assert!(max_diff(&(&l * l.transpose()), &a) <= 1e-9 * a.norm_max());
        assert_eq!(l[(0, 1)], 0.0);

        let e = sym_eigen(a.as_ref()).unwrap();
        assert!(e.s.windows(2).all(|w| w[0] <= w[1]));
        let us = Mat::<f64>::from_fn(20, 20, |i, j| e.u[(i, j)] * e.s[j]);
        assert!(max_diff(&(&us * e.u.transpose()), &a) <= 1e-9 * a.norm_max());

        // A tall matrix: U^T U = I, and U U^T B = B.
        let (s, u) = left_svd(b.as_ref()).unwrap();
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
        assert!(max_diff(&(u.transpose() * &u), &Mat::identity(20, 20)) <= 1e-12);
        assert!(max_diff(&(&u * (u.transpose() * &b)), &b) <= 1e-10 * b.norm_max());
        assert!((s[0] * s[0] + 1.0 - e.s[19]).abs() <= 1e-9 * e.s[19]);

        a[(3, 3)] = -1.0;
        assert!(cholesky(a.as_ref()).is_none());
    }

    #[test]
    fn large_factorizations_do_not_depend_on_the_number_of_threads() {
        for n in [513, 700] {
            let a = Mat::<f64>::from_fn(n, n, |i, j| {
                let (i, j) = (i.max(j), i.min(j));
                ((i * (j + 3)) as f64 * 0.7).sin() + if i == j { n as f64 } else { 0.0 }
            });
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let e = sym_eigen(a.as_ref()).unwrap();
                    let (s, u) = left_svd(a.as_ref()).unwrap();
                    (e.s, e.u, s, u, cholesky(a.as_ref()).unwrap())
                })
            };
            let (one, four) = (run(1), run(4));
            assert!(one.0 == four.0 && one.1 == four.1, "eigenvectors, n = {n}");
            assert!(one.2 == four.2 && one.3 == four.3, "singular vectors, n = {n}");
            assert!(one.4 == four.4, "Cholesky factor, n = {n}");
        }
    }

    #[test]
    fn eigenvectors_of_a_matrix_with_tiny_entries_are_accurate() {
        for x in [1.0, 1.5, 2.0, 3e-9, 1e-300, 1e300] {
            let p = power_of_two_below(x);
            assert!(p <= x && x < 2.0 * p && p.to_bits() << 12 == 0, "{x} {p}");
        }
        assert_eq!([0.0, f64::INFINITY, f64::NAN].map(power_of_two_below), [1.0; 3]);

        // Eigenvalues 1 / lambda over some decades, as in the mode search.
        for n in [100, 160, 300] {
            let mut v = tall(n, n, 3);
            v = Mat::from_fn(n, n, |i, j| ((i * (j + 3)) as f64 * 0.7 + v[(i, j)]).sin());
            let q = v.qr().compute_thin_Q();
            let theta: Vec<f64> = (0..n).map(|j| 1e-9 * 0.93f64.powi(j as i32)).collect();
            let a = Mat::<f64>::from_fn(n, n, |i, j| q[(i, j)] * theta[j]) * q.transpose();
            let a = Mat::from_fn(n, n, |i, j| 0.5 * (a[(i, j)] + a[(j, i)]));
            let e = sym_eigen(a.as_ref()).unwrap();
            let us = Mat::<f64>::from_fn(n, n, |i, j| e.u[(i, j)] * e.s[j]);
            let residual = max_diff(&(&a * &e.u), &us) / 1e-9;
            assert!(residual <= 1e-13, "n = {n}: {residual:e}");
        }
    }
}
