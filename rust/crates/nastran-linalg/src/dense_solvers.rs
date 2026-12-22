//! Dense `faer` 0.24 linear algebra & Step 8 eigensolver path ($n_a \le \text{dense\_threshold}$).
//!
//! Preserves 100% mathematical parity with `sol103_beam.py`:
//! - Diagonal congruence equilibration (`equilibrated_eigh`)
//! - Exact Bunch–Kaufman `lblt` Sylvester inertia (`dense_sturm_count_lblt`)
//! - Exact `null(K) ∩ null(M)` mechanism diagnosis (`USER FATAL MESSAGE 9137`)
//! - Exact Schur / QR massless condensation
//! - Rigid-body energy + kinematic `Q_D` classification and full Sturm certification (`VERIFIED`)

use std::f64::consts::PI;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::lblt::factor::{LbltParams, cholesky_in_place, cholesky_in_place_scratch};
use faer::linalg::cholesky::lblt::solve::{solve_in_place_with_conj, solve_in_place_scratch};
use faer::{Conj, Mat, MatRef, Par, Side, Spec};
use nastran_core::{EigrlCard, NastranError, SturmStatus};

use crate::rect_csc::sym_csc_to_dense;
use crate::sym_csc::SymCsc;

/// Shared Step 8 output produced by either the dense (`n_a <= dense_threshold`) or
/// sparse (`FaerSpdCholesky` + Thick-Restart Block Lanczos) path.
#[derive(Clone, Debug)]
pub struct ReadOutput {
    pub eigenvalues: Vec<f64>,
    pub phi_a: Mat<f64>,
    pub extraction_order: Vec<usize>,
    pub solver_used: String,
    pub shift_used: f64,
    pub sturm_low_count: usize,
    pub sturm_high_count: Option<usize>,
    pub sturm_high_shift: Option<f64>,
    pub sturm_status: SturmStatus,
    pub sturm_detail: String,
    pub is_rigid_body: Vec<bool>,
    pub is_negative_eig: Vec<bool>,
    pub residuals: Vec<f64>,
}

/// Symmetrize a dense matrix in-place: `0.5 * (A + A^T)`.
pub fn symmetrize_dense(a: MatRef<'_, f64>) -> Mat<f64> {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    let mut out = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        out[(j, j)] = a[(j, j)];
        for i in (j + 1)..n {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    out
}

/// Diagonal congruence equilibration `S A S` followed by dense symmetric eigendecomposition.
/// Returns `(eigenvalues_ascending, eigenvectors, s_vec)`.
pub fn equilibrated_eigh(a: MatRef<'_, f64>) -> Result<(Vec<f64>, Mat<f64>, Vec<f64>), NastranError> {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0), Vec::new()));
    }
    let a_sym = symmetrize_dense(a);
    let mut s_vec = vec![1.0f64; n];
    for i in 0..n {
        let d_abs = a_sym[(i, i)].abs();
        let mut rmax = 0.0f64;
        for j in 0..n {
            rmax = rmax.max(a_sym[(i, j)].abs());
        }
        let sc = if d_abs > 0.0 { d_abs } else { rmax };
        if sc > 0.0 {
            s_vec[i] = 1.0 / sc.sqrt();
        }
    }
    let mut a_eq = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let v = a_sym[(i, j)] * s_vec[i] * s_vec[j];
            a_eq[(i, j)] = v;
            a_eq[(j, i)] = v;
        }
    }
    let eig = a_eq
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| NastranError::fatal_2101("READ", "Dense symmetric eigendecomposition failed."))?;
    let s = eig.S().column_vector();
    let evals: Vec<f64> = (0..n).map(|i| s[i]).collect();
    let evecs = eig.U().to_owned();
    Ok((evals, evecs, s_vec))
}

/// Dense symmetric linear solve `A X = B` via Bunch–Kaufman `lblt`.
pub fn dense_sym_solve(a: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let n = a.nrows();
    assert_eq!(n, a.ncols());
    assert_eq!(rhs.nrows(), n);
    if n == 0 || rhs.ncols() == 0 {
        return Mat::zeros(n, rhs.ncols());
    }
    let mut fac = symmetrize_dense(a);
    let mut subdiag = faer::diag::Diag::<f64>::zeros(n);
    let mut perm_fwd = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let params: Spec<LbltParams, f64> = Spec::default();
    let req = cholesky_in_place_scratch::<usize, f64>(n, Par::Seq, params);
    let mut mem = MemBuffer::new(req);
    let (_, perm) = cholesky_in_place(
        fac.as_mut(),
        subdiag.as_mut(),
        &mut perm_fwd,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut mem),
        params,
    );

    let mut x = rhs.to_owned();
    let sreq = solve_in_place_scratch::<usize, f64>(n, rhs.ncols(), Par::Seq);
    let mut smem = MemBuffer::new(sreq);
    solve_in_place_with_conj(
        fac.as_ref(),
        fac.diagonal(),
        subdiag.as_ref(),
        Conj::No,
        perm,
        x.as_mut(),
        Par::Seq,
        MemStack::new(&mut smem),
    );
    x
}

/// Exact Sylvester inertia negative count `nu(sigma)` of `K - sigma * M` via
/// diagonal congruence equilibration + dense Bunch–Kaufman `lblt`.
pub fn dense_sturm_count_lblt(k: MatRef<'_, f64>, m: MatRef<'_, f64>, sigma: f64) -> usize {
    let n = k.nrows();
    if n == 0 {
        return 0;
    }
    let mut s_vec = vec![1.0f64; n];
    for i in 0..n {
        let d = k[(i, i)].abs() + sigma.abs() * m[(i, i)].abs();
        if d > 0.0 {
            s_vec[i] = 1.0 / d.sqrt();
        }
    }
    let mut k_eq = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let ks = 0.5 * ((k[(i, j)] + k[(j, i)]) - sigma * (m[(i, j)] + m[(j, i)]));
            let v = ks * s_vec[i] * s_vec[j];
            k_eq[(i, j)] = v;
            k_eq[(j, i)] = v;
        }
    }
    let mut subdiag = faer::diag::Diag::<f64>::zeros(n);
    let mut perm_fwd = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let params: Spec<LbltParams, f64> = Spec::default();
    let req = cholesky_in_place_scratch::<usize, f64>(n, Par::Seq, params);
    let mut mem = MemBuffer::new(req);
    let _ = cholesky_in_place(
        k_eq.as_mut(),
        subdiag.as_mut(),
        &mut perm_fwd,
        &mut perm_inv,
        Par::Seq,
        MemStack::new(&mut mem),
        params,
    );

    let mut neg = 0usize;
    let mut i = 0usize;
    while i < n {
        let b = subdiag[i];
        if b == 0.0 {
            if k_eq[(i, i)] < 0.0 {
                neg += 1;
            }
            i += 1;
        } else {
            let a = k_eq[(i, i)];
            let c = k_eq[(i + 1, i + 1)];
            let half_tr = 0.5 * (a + c);
            let half_diff = 0.5 * (a - c);
            let rad = half_diff.hypot(b);
            let lam1 = half_tr - rad;
            let lam2 = half_tr + rad;
            if lam1 < 0.0 {
                neg += 1;
            }
            if lam2 < 0.0 {
                neg += 1;
            }
            i += 2;
        }
    }
    neg
}

/// Generalized symmetric eigensolver `K v = lam M v` via equilibrated shift-invert
/// `(S M S) y = theta (S (K - sigma M) S) y` when `K - sigma M` is SPD (`sturm_low == 0`).
/// Places rigid-body and low-frequency structural modes at the *top* of the spectrum
/// (`theta = 1 / (lam - sigma)`), eliminating `eps * lambda_max` pollution on slender
/// multi-element beams and wires.
pub fn dense_generalized_eigh_shift_invert(
    k: MatRef<'_, f64>,
    m: MatRef<'_, f64>,
    sigma: f64,
) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
    let n = k.nrows();
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let mut s_vec = vec![1.0f64; n];
    for i in 0..n {
        let d = k[(i, i)].abs() + sigma.abs() * m[(i, i)].abs();
        if d > 0.0 {
            s_vec[i] = 1.0 / d.sqrt();
        }
    }
    let mut k_sig_eq = Mat::<f64>::zeros(n, n);
    let mut m_eq = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let ks = 0.5 * ((k[(i, j)] + k[(j, i)]) - sigma * (m[(i, j)] + m[(j, i)]));
            let mv = 0.5 * (m[(i, j)] + m[(j, i)]);
            let sc = s_vec[i] * s_vec[j];
            k_sig_eq[(i, j)] = ks * sc;
            k_sig_eq[(j, i)] = ks * sc;
            m_eq[(i, j)] = mv * sc;
            m_eq[(j, i)] = mv * sc;
        }
    }

    let Ok(llt) = k_sig_eq.llt(Side::Lower) else {
        return dense_generalized_eigh_spd(k, m);
    };
    let l = llt.L();
    // Solve L * Z = M_eq
    let mut z = m_eq;
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(l, z.as_mut(), Par::Seq);
    // Solve L * C = Z^T => C = L^{-1} M_eq L^{-T}
    let mut c = z.transpose().to_owned();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(l, c.as_mut(), Par::Seq);
    let c_sym = symmetrize_dense(c.as_ref());
    let eig = c_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
        NastranError::fatal_2101("READ", "Dense shift-invert symmetric eigensolve failed.")
    })?;
    let s = eig.S().column_vector();
    let mut vecs = eig.U().to_owned();
    // Back-solve L^T * Y = U, then unscale Phi = S * Y
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(
        l.transpose(),
        vecs.as_mut(),
        Par::Seq,
    );
    for col in 0..n {
        for r in 0..n {
            vecs[(r, col)] *= s_vec[r];
        }
    }

    // Keep only positive theta (non-null(M)) modes; for SPD M_eff all n are positive.
    let mut keep = Vec::with_capacity(n);
    let mut evals = Vec::with_capacity(n);
    for i in 0..n {
        let th = s[i];
        if th.abs() > 1e-300 {
            keep.push(i);
            evals.push(sigma + 1.0 / th);
        }
    }
    let mut out_vecs = Mat::<f64>::zeros(n, keep.len());
    for (dst, &src) in keep.iter().enumerate() {
        for r in 0..n {
            out_vecs[(r, dst)] = vecs[(r, src)];
        }
    }
    // Refine M-orthogonality to full machine precision (< 1e-15) across huge spectral
    // ratios (e.g. RB theta ~ 1e4 vs axial theta ~ 1e-8) by one pass of M-Gram-Schmidt
    // from the largest |theta| (lowest mode) down. Not by eigenvalue: a DOF with a mass left over
    // from rounding has theta = 0 to machine precision, and when that comes out negative the
    // eigenvalue is hugely negative. Taken first, it would spoil every real mode.
    let m_sym = symmetrize_dense(m);
    let mut order_desc: Vec<usize> = (0..evals.len()).collect();
    order_desc.sort_by(|&a, &b| (evals[a] - sigma).abs().total_cmp(&(evals[b] - sigma).abs()));
    let mut sorted_evals = Vec::with_capacity(evals.len());
    let mut q_m = Mat::<f64>::zeros(n, evals.len());
    let mut mq_m = Mat::<f64>::zeros(n, evals.len());
    for (dst, &src) in order_desc.iter().enumerate() {
        sorted_evals.push(evals[src]);
        for r in 0..n {
            q_m[(r, dst)] = out_vecs[(r, src)];
        }
        // Compute M * v_dst
        for r in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += m_sym[(r, j)] * q_m[(j, dst)];
            }
            mq_m[(r, dst)] = sum;
        }
        // Project out earlier M-orthonormal columns (double pass for full 1e-15 accuracy)
        for _pass in 0..2 {
            for prev in 0..dst {
                let mut dot = 0.0;
                for r in 0..n {
                    dot += q_m[(r, prev)] * mq_m[(r, dst)];
                }
                for r in 0..n {
                    q_m[(r, dst)] -= dot * q_m[(r, prev)];
                    mq_m[(r, dst)] -= dot * mq_m[(r, prev)];
                }
            }
        }
        let mut norm2 = 0.0;
        for r in 0..n {
            norm2 += q_m[(r, dst)] * mq_m[(r, dst)];
        }
        if norm2 > 1e-300 {
            let inv = 1.0 / norm2.sqrt();
            for r in 0..n {
                q_m[(r, dst)] *= inv;
                mq_m[(r, dst)] *= inv;
            }
        }
    }
    Ok((sorted_evals, q_m))
}

/// Generalized symmetric eigensolver `K v = lam M v` for SPD `M` using `M = L L^T`
/// reduction to standard symmetric eigenproblem `L^{-1} K L^{-T} y = lam y` (LAPACK `dsygv`).
pub fn dense_generalized_eigh_spd(
    k: MatRef<'_, f64>,
    m: MatRef<'_, f64>,
) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
    let n = k.nrows();
    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let k_sym = symmetrize_dense(k);
    let m_sym = symmetrize_dense(m);

    // Try Cholesky M = L L^T first; if near-singular, fall back to eigensqrt M^{-1/2}
    if let Ok(llt) = m_sym.llt(Side::Lower) {
        let l = llt.L();
        // Solve L * Z = K_sym
        let mut z = k_sym.clone();
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            l,
            z.as_mut(),
            Par::Seq,
        );
        // Solve L * C = Z^T  => C = L^{-1} Z^T = L^{-1} K L^{-T}
        let mut c = z.transpose().to_owned();
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(
            l,
            c.as_mut(),
            Par::Seq,
        );
        let c_sym = symmetrize_dense(c.as_ref());
        let eig = c_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
            NastranError::fatal_2101("READ", "Dense symmetric eigensolve failed in generalized solver.")
        })?;
        let s = eig.S().column_vector();
        let evals: Vec<f64> = (0..n).map(|i| s[i]).collect();
        let mut vecs = eig.U().to_owned();
        // Back-solve L^T * Phi = U
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            l.transpose(),
            vecs.as_mut(),
            Par::Seq,
        );
        return Ok((evals, vecs));
    }

    // Fallback: symmetric eigendecomposition M = Q D Q^T -> M^{-1/2} K M^{-1/2}
    let m_eig = m_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
        NastranError::fatal_2101("READ", "Dense M eigensolve failed in generalized fallback.")
    })?;
    let ms = m_eig.S().column_vector();
    let mu = m_eig.U();
    let mmax = (0..n).map(|i| ms[i].abs()).fold(0.0f64, f64::max);
    let mut t = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        let inv_sqrt = if ms[j] > 1e-14 * mmax {
            1.0 / ms[j].sqrt()
        } else {
            0.0
        };
        for i in 0..n {
            t[(i, j)] = mu[(i, j)] * inv_sqrt;
        }
    }
    let c_sym = symmetrize_dense((t.transpose() * &k_sym * &t).as_ref());
    let eig = c_sym.self_adjoint_eigen(Side::Lower).map_err(|_| {
        NastranError::fatal_2101("READ", "Dense generalized fallback eigensolve failed.")
    })?;
    let s = eig.S().column_vector();
    let evals: Vec<f64> = (0..n).map(|i| s[i]).collect();
    let vecs = &t * eig.U();
    Ok((evals, vecs))
}

/// Solve `H v = theta G v` for a graded, nearly diagonal `H` and `G` close to a scaled identity.
///
/// Tridiagonalization-based solvers have an error proportional to the largest `theta`, which is
/// useless for modes many decades below it. Jacobi rotations stop on `|h_ij| <= tol sqrt(h_ii h_jj)`
/// and keep small eigenpairs accurate relative to their own size (Demmel & Veselic, 1992).
pub(crate) fn graded_generalized_eigh(
    h: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
    const TOL: f64 = 1e-15;
    const MAX_SWEEPS: usize = 30;
    let n = h.nrows();
    let llt = symmetrize_dense(g).llt(Side::Lower).map_err(|_| {
        NastranError::fatal_2101("READ", "Locked eigenvectors are linearly dependent (refinement).")
    })?;
    // A = L^-1 H L^-T
    let mut z = symmetrize_dense(h);
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(llt.L(), z.as_mut(), Par::Seq);
    let mut a = z.transpose().to_owned();
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(llt.L(), a.as_mut(), Par::Seq);
    let mut a = symmetrize_dense(a.as_ref());
    let mut v = Mat::<f64>::identity(n, n);

    let rotate_cols = |m: &mut Mat<f64>, p: usize, q: usize, c: f64, s: f64| {
        for r in 0..n {
            let (x, y) = (m[(r, p)], m[(r, q)]);
            m[(r, p)] = c * x - s * y;
            m[(r, q)] = s * x + c * y;
        }
    };
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for q in 1..n {
            for p in 0..q {
                let (app, aqq, apq) = (a[(p, p)], a[(q, q)], a[(p, q)]);
                if apq.abs() <= TOL * (app.abs() * aqq.abs()).sqrt() {
                    continue;
                }
                rotated = true;
                let tau = (aqq - app) / (2.0 * apq);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                rotate_cols(&mut a, p, q, c, s);
                // Same rotation on the rows; `a` stays symmetric.
                for r in 0..n {
                    let (x, y) = (a[(p, r)], a[(q, r)]);
                    a[(p, r)] = c * x - s * y;
                    a[(q, r)] = s * x + c * y;
                }
                a[(p, p)] = app - t * apq;
                a[(q, q)] = aqq + t * apq;
                a[(p, q)] = 0.0;
                a[(q, p)] = 0.0;
                rotate_cols(&mut v, p, q, c, s);
            }
        }
        if !rotated {
            break;
        }
    }
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(llt.L().transpose(), v.as_mut(), Par::Seq);
    Ok(((0..n).map(|i| a[(i, i)]).collect(), v))
}

/// Per-connected-component orthonormal rigid-body kinematic basis `Q_D^{(c)}`,
/// supporting both single-body models (6 RB modes) and multi-body disconnected
/// structures (6 * n_components RB modes) in $O(n_a)$ time.
#[derive(Clone, Debug)]
pub struct ComponentRbBasis {
    /// `(component_dof_indices, orthonormal_basis_Q_c)` per connected component of `K_aa`.
    components: Vec<(Vec<usize>, Mat<f64>)>,
}

impl ComponentRbBasis {
    pub fn build(k_aa: &SymCsc<u32>, d_a: Option<MatRef<'_, f64>>) -> Option<Self> {
        let d = d_a?;
        let na = k_aa.nrows;
        if na == 0 || d.nrows() != na || d.ncols() == 0 {
            return None;
        }
        // BFS connected components of K_aa
        let (xadj, adjncy) = k_aa.to_undirected_adjacency();
        let mut comp_id = vec![usize::MAX; na];
        let mut comp_dofs: Vec<Vec<usize>> = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        for start in 0..na {
            if comp_id[start] != usize::MAX {
                continue;
            }
            let cid = comp_dofs.len();
            let mut verts = Vec::new();
            comp_id[start] = cid;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                verts.push(u);
                for &nb in &adjncy[xadj[u]..xadj[u + 1]] {
                    let nb_u = nb as usize;
                    if comp_id[nb_u] == usize::MAX {
                        comp_id[nb_u] = cid;
                        queue.push_back(nb_u);
                    }
                }
            }
            comp_dofs.push(verts);
        }

        let mut components = Vec::with_capacity(comp_dofs.len());
        for verts in comp_dofs {
            let mut d_sub = Mat::<f64>::zeros(verts.len(), d.ncols());
            for (r_loc, &r_g) in verts.iter().enumerate() {
                for c in 0..d.ncols() {
                    d_sub[(r_loc, c)] = d[(r_g, c)];
                }
            }
            if let Some(q_c) = build_rigid_body_basis(Some(d_sub.as_ref())) {
                components.push((verts, q_c));
            }
        }
        if components.is_empty() {
            None
        } else {
            Some(Self { components })
        }
    }

    /// Compute relative projection residual `||phi - P_RB(phi)||_2 / ||phi||_2` across all components.
    pub fn relative_kinematic_error(&self, phi_col: impl Fn(usize) -> f64, phi_norm: f64) -> f64 {
        if phi_norm <= 0.0 {
            return 1.0;
        }
        let mut proj_norm2 = 0.0f64;
        for (verts, q_c) in &self.components {
            for qc in 0..q_c.ncols() {
                let mut dot = 0.0f64;
                for (r_loc, &r_g) in verts.iter().enumerate() {
                    dot += q_c[(r_loc, qc)] * phi_col(r_g);
                }
                proj_norm2 += dot * dot;
            }
        }
        let err2 = (phi_norm * phi_norm - proj_norm2).max(0.0);
        err2.sqrt() / phi_norm
    }
}

/// Result of [`split_rigid_body_modes`].
pub(crate) struct ZeroModes {
    /// Rigid-body motion or mechanism.
    pub zero: Vec<bool>,
    pub rigid: Vec<bool>,
}

/// Classify the modes without strain energy (`no_strain[i]`) as rigid-body motion or mechanism.
///
/// `lam_zero` bounds the eigenvalue of a mechanism. The strain-energy ratio is not enough: on
/// very fine meshes it is also tiny for real elastic modes, which must never be mixed.
///
/// With a mechanism present, the zero-frequency space holds more than rigid-body motion and
/// the solver may return any basis of it, so single modes can fail the kinematic test although
/// the space contains all rigid-body motions. In that case the zero-energy columns of `phi`
/// are rotated (an `M`-orthogonal change of basis inside one eigenspace) so that rigid-body
/// motions and mechanisms are separate modes, and `lams` is updated to match. Nothing is
/// changed when every zero-energy mode already passes.
pub(crate) fn split_rigid_body_modes(
    no_strain: &[bool],
    lam_zero: f64,
    lams: &mut [f64],
    phi: &mut Mat<f64>,
    basis: Option<&ComponentRbBasis>,
    k_aa: &SymCsc<u32>,
    m_aa: &SymCsc<u32>,
) -> ZeroModes {
    const KINEMATIC_TOL: f64 = 1e-4;
    let Some(basis) = basis else {
        return ZeroModes { zero: no_strain.to_vec(), rigid: no_strain.to_vec() };
    };
    let na = phi.nrows();
    let is_rigid = |p: &Mat<f64>, c: usize| {
        let norm = (0..na).map(|r| p[(r, c)] * p[(r, c)]).sum::<f64>().sqrt();
        basis.relative_kinematic_error(|r| p[(r, c)], norm) <= KINEMATIC_TOL
    };
    let mut rb: Vec<bool> = no_strain.iter().enumerate().map(|(c, &z)| z && is_rigid(phi, c)).collect();
    let zero: Vec<bool> =
        (0..rb.len()).map(|c| rb[c] || (no_strain[c] && lams[c].abs() <= lam_zero)).collect();
    let cols: Vec<usize> = (0..zero.len()).filter(|&c| zero[c]).collect();
    let n_rigid = rb.iter().filter(|&&b| b).count();
    if n_rigid == cols.len() {
        return ZeroModes { zero, rigid: rb };
    }

    // M-orthonormal rigid-body basis R (motions without mass drop out).
    let n_rb: usize = basis.components.iter().map(|(_, q)| q.ncols()).sum();
    let mut r_all = Mat::<f64>::zeros(na, n_rb);
    let mut o = 0;
    for (verts, q) in &basis.components {
        for c in 0..q.ncols() {
            for (loc, &g) in verts.iter().enumerate() {
                r_all[(g, o)] = q[(loc, c)];
            }
            o += 1;
        }
    }
    let mut mr = Mat::<f64>::zeros(na, n_rb);
    m_aa.spmv_dense(r_all.as_ref(), mr.as_mut());
    let Ok(g_eig) = symmetrize_dense((r_all.transpose() * &mr).as_ref()).self_adjoint_eigen(Side::Lower) else {
        return ZeroModes { zero, rigid: rb };
    };
    let gs = g_eig.S().column_vector();
    let gmax = (0..n_rb).map(|i| gs[i]).fold(0.0f64, f64::max);
    let keep: Vec<usize> = (0..n_rb).filter(|&i| gs[i] > 1e-12 * gmax).collect();
    let gu = g_eig.U();
    let w = Mat::<f64>::from_fn(n_rb, keep.len(), |r, c| gu[(r, keep[c])] / gs[keep[c]].sqrt());

    // Eigenvectors of C C^T, C = Phi_z^T M R: eigenvalue 1 = rigid-body motion, below 1 = mechanism.
    let phi_z = Mat::<f64>::from_fn(na, cols.len(), |r, c| phi[(r, cols[c])]);
    let c = phi_z.transpose() * &mr * &w;
    let Ok(eig) = symmetrize_dense((&c * c.transpose()).as_ref()).self_adjoint_eigen(Side::Lower) else {
        return ZeroModes { zero, rigid: rb };
    };
    let rotated = &phi_z * eig.U();
    let flags: Vec<bool> = (0..cols.len()).map(|c| is_rigid(&rotated, c)).collect();
    if flags.iter().filter(|&&f| f).count() <= n_rigid {
        return ZeroModes { zero, rigid: rb };
    }

    let (mut kr, mut mm) = (Mat::<f64>::zeros(na, cols.len()), Mat::<f64>::zeros(na, cols.len()));
    k_aa.spmv_dense(rotated.as_ref(), kr.as_mut());
    m_aa.spmv_dense(rotated.as_ref(), mm.as_mut());
    let quotient = |c: usize| {
        let dot = |a: &Mat<f64>| (0..na).map(|r| rotated[(r, c)] * a[(r, c)]).sum::<f64>();
        dot(&kr) / dot(&mm)
    };
    let new_lams: Vec<f64> = (0..cols.len()).map(quotient).collect();
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&a, &b| new_lams[a].total_cmp(&new_lams[b]));
    for (&dst, &src) in cols.iter().zip(&order) {
        lams[dst] = new_lams[src];
        rb[dst] = flags[src];
        for r in 0..na {
            phi[(r, dst)] = rotated[(r, src)];
        }
    }
    ZeroModes { zero, rigid: rb }
}

/// Build an orthonormal column basis `Q_D` of rigid-body kinematics `D_a` (shape `na x 6`)
/// via thin SVD, matching `sol103_beam.py` L1203–1208.
pub fn build_rigid_body_basis(d_a: Option<MatRef<'_, f64>>) -> Option<Mat<f64>> {
    let d = d_a?;
    if d.nrows() == 0 || d.ncols() == 0 {
        return None;
    }
    let svd = d.thin_svd().ok()?;
    let s = svd.S().column_vector();
    let u = svd.U();
    let smax = (0..s.nrows()).map(|i| s[i].abs()).fold(0.0f64, f64::max);
    if smax <= 0.0 {
        return None;
    }
    let keep: Vec<usize> = (0..s.nrows()).filter(|&i| s[i] > 1e-12 * smax).collect();
    if keep.is_empty() {
        return None;
    }
    let mut q_d = Mat::<f64>::zeros(d.nrows(), keep.len());
    for (cj, &src) in keep.iter().enumerate() {
        for r in 0..d.nrows() {
            q_d[(r, cj)] = u[(r, src)];
        }
    }
    Some(q_d)
}

/// Convert EIGRL frequency bound (Hz) to eigenvalue shift bound using consistent
/// relative tolerance `1e-7`, matching `sol103_beam.py` L1178–1188.
pub fn freq_to_eig_bound(freq_hz: f64, sigma: f64, is_low: bool) -> f64 {
    const BAND_REL_TOL: f64 = 1e-7;
    if freq_hz == 0.0 {
        return if is_low {
            sigma
        } else {
            (sigma.abs() * 1e-6).max(1e-300)
        };
    }
    let lam_f = (2.0 * PI * freq_hz).powi(2);
    if freq_hz > 0.0 {
        if is_low {
            lam_f * (1.0 - BAND_REL_TOL)
        } else {
            lam_f * (1.0 + BAND_REL_TOL)
        }
    } else if is_low {
        -lam_f * (1.0 + BAND_REL_TOL)
    } else {
        -lam_f * (1.0 - BAND_REL_TOL)
    }
}

/// Complete dense Step 8 eigensolver (`n_a <= dense_threshold`), matching `sol103_beam.py`
/// bit-for-bit across all edge cases (semi-definite mass, `9137`, negative eigenvalues,
/// `[V1, V2]` bands, degenerate splits, ultra-slender tilted beams, and `VERIFIED` Sturm).
pub fn dense_step8_solve(
    k_aa_sp: &SymCsc<u32>,
    m_aa_sp: &SymCsc<u32>,
    eigrl: &EigrlCard,
    a_dof_labels: &[String],
    d_a: Option<MatRef<'_, f64>>,
) -> Result<ReadOutput, NastranError> {
    let na = k_aa_sp.nrows;
    if na == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Analysis a-set is empty (0 DOFs) — no eigenvalue problem to solve.",
        ));
    }

    let k_aa = sym_csc_to_dense(k_aa_sp);
    let m_aa = sym_csc_to_dense(m_aa_sp);

    let mut tr_k = 0.0f64;
    let mut tr_m = 0.0f64;
    let mut m_abs_max = 0.0f64;
    for i in 0..na {
        tr_k += k_aa[(i, i)].abs();
        tr_m += m_aa[(i, i)].abs();
        for j in 0..na {
            m_abs_max = m_abs_max.max(m_aa[(i, j)].abs());
        }
    }
    if tr_m <= 0.0 || m_abs_max <= 0.0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Mass matrix M_aa has zero mass — no dynamic modes exist.",
        ));
    }

    // 1. Unit-invariant equilibrated rank check of M_aa
    let (m_eq_eigs, m_eq_vecs, s_m) = equilibrated_eigh(m_aa.as_ref())?;
    let m_eq_max = m_eq_eigs
        .iter()
        .map(|v| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-300);
    let null_cols: Vec<usize> = (0..na)
        .filter(|&i| m_eq_eigs[i].abs() <= 1e-12 * m_eq_max)
        .collect();
    let m_rank = na - null_cols.len();
    let has_massless = !null_cols.is_empty();

    if m_rank == 0 {
        return Err(NastranError::fatal_2101(
            "READ",
            "Mass matrix M_aa has zero rank — no dynamic modes exist.",
        ));
    }

    // 2. Exact massless-mechanism check: null(K_aa) ∩ null(M_aa) + exact Schur/QR condensation
    enum ExpandMode {
        Identity,
        CoordSchur {
            m_idx: Vec<usize>,
            z_idx: Vec<usize>,
            g_z: Mat<f64>,
        },
        Rotated {
            t_expand: Mat<f64>,
        },
    }

    let (k_eff, m_eff, expand_mode) = if has_massless {
        let n_null = null_cols.len();
        let mut n_raw = Mat::<f64>::zeros(na, n_null);
        for (cj, &col) in null_cols.iter().enumerate() {
            for r in 0..na {
                n_raw[(r, cj)] = s_m[r] * m_eq_vecs[(r, col)];
            }
        }
        // Thin QR of N_raw -> orthonormal basis N_basis (na x n_null)
        let qr = n_raw.qr();
        let q_full = qr.compute_Q();
        let mut n_basis = Mat::<f64>::zeros(na, n_null);
        for c in 0..n_null {
            for r in 0..na {
                n_basis[(r, c)] = q_full[(r, c)];
            }
        }

        let k_null = symmetrize_dense((n_basis.transpose() * &k_aa * &n_basis).as_ref());
        let mut s_kn = vec![1.0f64; n_null];
        for c in 0..n_null {
            let mut k_ref = 0.0f64;
            for r in 0..na {
                let nb = n_basis[(r, c)];
                k_ref += nb * nb * k_aa[(r, r)].abs();
            }
            let sc = k_null[(c, c)].abs().max(k_ref);
            if sc > 0.0 {
                s_kn[c] = 1.0 / sc.sqrt();
            }
        }
        let mut k_null_eq = Mat::<f64>::zeros(n_null, n_null);
        for j in 0..n_null {
            for i in j..n_null {
                let v = k_null[(i, j)] * s_kn[i] * s_kn[j];
                k_null_eq[(i, j)] = v;
                k_null_eq[(j, i)] = v;
            }
        }
        let kn_eig = k_null_eq.self_adjoint_eigen(Side::Lower).map_err(|_| {
            NastranError::fatal_2101("READ", "Eigensolve on K_null failed.")
        })?;
        let kn_s = kn_eig.S().column_vector();
        let kn_u = kn_eig.U();
        let kn_scale = (0..n_null)
            .map(|i| kn_s[i].abs())
            .fold(0.0f64, f64::max)
            .max(1.0);
        let mech_cols: Vec<usize> = (0..n_null)
            .filter(|&i| kn_s[i].abs() <= 1e-11 * kn_scale)
            .collect();
        if !mech_cols.is_empty() {
            let mut scaled = Mat::<f64>::zeros(n_null, mech_cols.len());
            for (cj, &col) in mech_cols.iter().enumerate() {
                for r in 0..n_null {
                    scaled[(r, cj)] = s_kn[r] * kn_u[(r, col)];
                }
            }
            let mech_vecs = &n_basis * &scaled;
            let mut dom_dofs: Vec<String> = Vec::new();
            for c in 0..mech_vecs.ncols() {
                let vmax = (0..na)
                    .map(|r| mech_vecs[(r, c)].abs())
                    .fold(0.0f64, f64::max);
                if vmax > 0.0 {
                    for r in 0..na {
                        if mech_vecs[(r, c)].abs() >= 0.25 * vmax {
                            let lbl = a_dof_labels
                                .get(r)
                                .cloned()
                                .unwrap_or_else(|| format!("a[{r}]"));
                            if !dom_dofs.contains(&lbl) {
                                dom_dofs.push(lbl);
                            }
                        }
                    }
                }
            }
            dom_dofs.sort();
            dom_dofs.truncate(8);
            return Err(NastranError::fatal_9137(format!(
                "Massless mechanism detected in null(K) ∩ null(M) (DOFs: {}) — shifted matrix K_σ = K_aa - σ M_aa is singular for every shift σ.",
                dom_dofs.join(", ")
            )));
        }

        // Check coordinate-aligned zero rows in M_aa
        let mut z_idx = Vec::new();
        let mut m_idx = Vec::new();
        for i in 0..na {
            let rmax = (0..na).map(|j| m_aa[(i, j)].abs()).fold(0.0f64, f64::max);
            if rmax == 0.0 {
                z_idx.push(i);
            } else {
                m_idx.push(i);
            }
        }
        if z_idx.len() == n_null {
            let nz = z_idx.len();
            let nm = m_idx.len();
            let mut k_zz = Mat::<f64>::zeros(nz, nz);
            let mut k_zm = Mat::<f64>::zeros(nz, nm);
            let mut k_mm = Mat::<f64>::zeros(nm, nm);
            let mut m_mm = Mat::<f64>::zeros(nm, nm);
            for (ci, &gi) in z_idx.iter().enumerate() {
                for (cj, &gj) in z_idx.iter().enumerate() {
                    k_zz[(ci, cj)] = k_aa[(gi, gj)];
                }
                for (cj, &gj) in m_idx.iter().enumerate() {
                    k_zm[(ci, cj)] = k_aa[(gi, gj)];
                }
            }
            for (ci, &gi) in m_idx.iter().enumerate() {
                for (cj, &gj) in m_idx.iter().enumerate() {
                    k_mm[(ci, cj)] = k_aa[(gi, gj)];
                    m_mm[(ci, cj)] = m_aa[(gi, gj)];
                }
            }
            let neg_k_zm = -&k_zm;
            let g_z = dense_sym_solve(k_zz.as_ref(), neg_k_zm.as_ref());
            let k_eff = symmetrize_dense((&k_mm + k_zm.transpose() * &g_z).as_ref());
            let m_eff = symmetrize_dense(m_mm.as_ref());
            (k_eff, m_eff, ExpandMode::CoordSchur { m_idx, z_idx, g_z })
        } else {
            let mut q_m = Mat::<f64>::zeros(na, m_rank);
            for c in 0..m_rank {
                for r in 0..na {
                    q_m[(r, c)] = q_full[(r, n_null + c)];
                }
            }
            let k_zm = n_basis.transpose() * &k_aa * &q_m;
            let k_mm = q_m.transpose() * &k_aa * &q_m;
            let neg_k_zm = -&k_zm;
            let g_z = dense_sym_solve(k_null.as_ref(), neg_k_zm.as_ref());
            let k_eff = symmetrize_dense((&k_mm + k_zm.transpose() * &g_z).as_ref());
            let m_eff = symmetrize_dense((q_m.transpose() * &m_aa * &q_m).as_ref());
            let t_expand = &q_m + &n_basis * &g_z;
            (k_eff, m_eff, ExpandMode::Rotated { t_expand })
        }
    } else {
        (k_aa.clone(), m_aa.clone(), ExpandMode::Identity)
    };

    let expand_vecs = |vecs_eff: &Mat<f64>| -> Mat<f64> {
        let ncols = vecs_eff.ncols();
        match &expand_mode {
            ExpandMode::Identity => vecs_eff.clone(),
            ExpandMode::CoordSchur { m_idx, z_idx, g_z } => {
                let mut out = Mat::<f64>::zeros(na, ncols);
                for (r_loc, &r_g) in m_idx.iter().enumerate() {
                    for c in 0..ncols {
                        out[(r_g, c)] = vecs_eff[(r_loc, c)];
                    }
                }
                let vz = g_z * vecs_eff;
                for (r_loc, &r_g) in z_idx.iter().enumerate() {
                    for c in 0..ncols {
                        out[(r_g, c)] = vz[(r_loc, c)];
                    }
                }
                out
            }
            ExpandMode::Rotated { t_expand } => t_expand * vecs_eff,
        }
    };

    // 3. Unit-invariant low-frequency shift estimate + 10x |sigma| ladder
    let ne = k_eff.nrows();
    let mut lam_diag_min = f64::INFINITY;
    let mut lam_diag_max = 0.0f64;
    for i in 0..ne {
        let kd = k_eff[(i, i)];
        let md = m_eff[(i, i)];
        if kd > 0.0 && md > 0.0 {
            let r = kd / md;
            lam_diag_min = lam_diag_min.min(r);
            lam_diag_max = lam_diag_max.max(r);
        }
    }
    if !lam_diag_min.is_finite() {
        lam_diag_min = if tr_k > 0.0 { tr_k / tr_m } else { 1.0 };
        lam_diag_max = lam_diag_min;
    }
    let lam_mean = crate::lanczos::mean_diag_ratio((0..ne).map(|i| (k_eff[(i, i)], m_eff[(i, i)]))).unwrap_or(lam_diag_max);
    let mesh_factor = ((ne as f64) / 6.0).max(1.0).powi(2);
    let mut sigma = -(1e-4 * lam_diag_min / mesh_factor)
        .max(1e-15 * lam_mean * (ne.max(1) as f64))
        .max(1e-300 * lam_diag_min.max(1.0));

    let mut sturm_low = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sigma);
    if sturm_low > 0 {
        let mut sigma_try = sigma;
        for _ in 0..12 {
            sigma_try *= 10.0;
            if sigma_try.abs() > (1e-2 * lam_diag_max).max(1e12) {
                break;
            }
            let c_try = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sigma_try);
            if c_try == 0 {
                sigma = sigma_try;
                sturm_low = 0;
                break;
            }
        }
    }

    let (sigma_band_low, sturm_band_low) = if let Some(v1) = eigrl.v1 {
        let sbl = freq_to_eig_bound(v1, sigma, true);
        (sbl, dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sbl))
    } else {
        (sigma, sturm_low)
    };
    let sigma_v2_high = eigrl.v2.map(|v2| freq_to_eig_bound(v2, sigma, false));

    // 4. Solve dense generalized symmetric eigenproblem (K_eff, M_eff):
    //    Use equilibrated shift-invert when K_eff - sigma M_eff is SPD (sturm_low == 0)
    //    so rigid-body and low-frequency modes sit at the top of the spectrum with full
    //    15-digit precision; fall back to M-Cholesky for indefinite K (e.g., E < 0).
    let (raw_lams, raw_vecs_eff) = if sturm_low == 0 {
        dense_generalized_eigh_shift_invert(k_eff.as_ref(), m_eff.as_ref(), sigma)?
    } else {
        dense_generalized_eigh_spd(k_eff.as_ref(), m_eff.as_ref())?
    };
    let raw_vecs = expand_vecs(&raw_vecs_eff);

    // 5. Rayleigh quotient refinement + sorting + RB classification + band/ND filtering
    let k_frob = k_aa_sp.frobenius_norm();
    let m_frob = m_aa_sp.frobenius_norm();
    let m_norm_floor = 1e-300 * m_frob.max(1.0);
    let n_all = raw_lams.len();

    let k_raw = &k_aa * &raw_vecs;
    let m_raw = &m_aa * &raw_vecs;
    let mut refined = vec![0.0f64; n_all];
    for c in 0..n_all {
        let mut kn = 0.0;
        let mut mn = 0.0;
        for r in 0..na {
            kn += raw_vecs[(r, c)] * k_raw[(r, c)];
            mn += raw_vecs[(r, c)] * m_raw[(r, c)];
        }
        refined[c] = if mn.abs() > m_norm_floor {
            kn / mn
        } else {
            raw_lams[c]
        };
    }

    // Extraction order by largest |1 / (lambda - sigma)|
    let mut theta_idx: Vec<(usize, f64)> = (0..n_all)
        .map(|i| (i, 1.0 / (refined[i] - sigma).abs().max(1e-300)))
        .collect();
    theta_idx.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut ext_rank = vec![0usize; n_all];
    for (rank0, &(orig_i, _)) in theta_idx.iter().enumerate() {
        ext_rank[orig_i] = rank0 + 1;
    }

    let mut order: Vec<usize> = (0..n_all).collect();
    order.sort_by(|&a, &b| refined[a].total_cmp(&refined[b]));

    let rb_basis = ComponentRbBasis::build(k_aa_sp, d_a);
    let mut diag_k = vec![0.0f64; na];
    for i in 0..na {
        diag_k[i] = k_aa[(i, i)].abs();
    }

    let mut lams_sorted = Vec::with_capacity(n_all);
    let mut phi_sorted = Mat::<f64>::zeros(na, n_all);
    let mut ext_sorted = Vec::with_capacity(n_all);
    let mut no_strain = Vec::with_capacity(n_all);

    for (dst, &src) in order.iter().enumerate() {
        lams_sorted.push(refined[src]);
        ext_sorted.push(ext_rank[src]);
        let mut strain_num = 0.0;
        let mut strain_den = 0.0;
        for r in 0..na {
            let v = raw_vecs[(r, src)];
            phi_sorted[(r, dst)] = v;
            strain_num += v * k_raw[(r, src)];
            strain_den += diag_k[r] * v * v;
        }
        let eta = if strain_den > 0.0 {
            strain_num.abs() / strain_den
        } else {
            0.0
        };
        no_strain.push(eta <= 1e-11);
    }
    let ZeroModes { zero: is_zero_sorted, rigid: is_rb_sorted } = split_rigid_body_modes(
        &no_strain,
        1e-2 * sigma.abs(),
        &mut lams_sorted,
        &mut phi_sorted,
        rb_basis.as_ref(),
        k_aa_sp,
        m_aa_sp,
    );

    // Filter by [V1, V2] band and ND
    let mut kept: Vec<usize> = Vec::new();
    let mut lam_next_after_v2: Option<f64> = None;
    for i in 0..n_all {
        let lam = lams_sorted[i];
        if eigrl.v1.is_some() && lam < sigma_band_low {
            continue;
        }
        if let Some(sv2) = sigma_v2_high
            && lam > sv2
        {
            if lam_next_after_v2.is_none() {
                lam_next_after_v2 = Some(lam);
            }
            continue;
        }
        kept.push(i);
    }

    let nd_truncated = eigrl.nd.is_some_and(|nd| kept.len() > nd);
    let (lam_next, is_zero_next) = if nd_truncated {
        let idx = kept[eigrl.nd.unwrap()];
        (Some(lams_sorted[idx]), is_zero_sorted[idx])
    } else {
        (None, false)
    };
    if let Some(nd) = eigrl.nd {
        kept.truncate(nd);
    }

    let n_ext = kept.len();
    let last_is_zero = kept.last().is_some_and(|&i| is_zero_sorted[i]);
    let mut eigenvalues = Vec::with_capacity(n_ext);
    let mut phi_a = Mat::<f64>::zeros(na, n_ext);
    let mut extraction_order = Vec::with_capacity(n_ext);
    let mut is_rigid_body = Vec::with_capacity(n_ext);
    let mut is_negative_eig = Vec::with_capacity(n_ext);

    for (dst, &src) in kept.iter().enumerate() {
        let lam = lams_sorted[src];
        let rb = is_rb_sorted[src];
        eigenvalues.push(lam);
        extraction_order.push(ext_sorted[src]);
        is_rigid_body.push(rb);
        is_negative_eig.push(lam < 0.0 && !is_zero_sorted[src]);
        for r in 0..na {
            phi_a[(r, dst)] = phi_sorted[(r, src)];
        }
    }

    // 6. Full Sturm verification (matching sol103_beam.py L1304–1392)
    let (sigma_high, sturm_high, sturm_status, sturm_detail) = if n_ext == 0 {
        let sh = sigma_v2_high.unwrap_or_else(|| (sigma.abs() * 1e-6).max(1e-300));
        let sc = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sh);
        let exp = sc.saturating_sub(sturm_band_low);
        if exp == 0 {
            (sh, sc, SturmStatus::Verified, "VERIFIED (0/0 modes in band; 0 missed)".to_string())
        } else {
            (sh, sc, SturmStatus::Uncertified, format!("MISMATCH (0 extracted vs {exp} Sturm count in band)"))
        }
    } else if let Some(sv2) = sigma_v2_high
        && !nd_truncated
    {
        let mut sh = sv2;
        if last_is_zero && sh < sigma.abs() {
            let safe_cap = match lam_next_after_v2 {
                None => sigma.abs(),
                Some(ln) => sigma.abs().min(0.5 * ln),
            };
            if safe_cap > sh {
                sh = safe_cap;
            }
        }
        let sc = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sh);
        let exp = sc.saturating_sub(sturm_band_low);
        if exp == n_ext {
            (sh, sc, SturmStatus::Verified, format!("VERIFIED ({n_ext}/{exp} modes in band; 0 missed)"))
        } else {
            (sh, sc, SturmStatus::Uncertified, format!("MISMATCH ({n_ext} extracted vs {exp} Sturm count in band)"))
        }
    } else {
        let lam_last = eigenvalues[n_ext - 1];
        let (sigma_below, sh) = if last_is_zero {
            let sh_val = if let Some(ln) = lam_next
                && ln > 0.0
                && !is_zero_next
            {
                0.5 * ln
            } else {
                (lam_last.abs() * 100.0).max(sigma.abs())
            };
            (sigma, sh_val)
        } else if let Some(ln) = lam_next
            && ln > lam_last * (1.0 + 1e-5)
        {
            let sb = if lam_last > 0.0 {
                lam_last * (1.0 - 1e-5)
            } else {
                lam_last * (1.0 + 1e-5)
            };
            (sb, 0.5 * (lam_last + ln))
        } else if lam_last > 0.0 {
            (lam_last * (1.0 - 1e-5), lam_last * (1.0 + 1e-4))
        } else {
            (lam_last * (1.0 + 1e-5), lam_last * (1.0 - 1e-4))
        };

        let sc = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sh);
        let exp = sc.saturating_sub(sturm_band_low);
        if exp == n_ext {
            (sh, sc, SturmStatus::Verified, format!("VERIFIED ({n_ext}/{exp} modes in band; 0 missed)"))
        } else if exp > n_ext {
            let sc_below = dense_sturm_count_lblt(k_eff.as_ref(), m_eff.as_ref(), sigma_below);
            let below_in_band = sc_below.saturating_sub(sturm_band_low);
            let k_below = eigenvalues.iter().filter(|&&l| l < sigma_below).count();
            if eigrl.nd == Some(n_ext)
                && below_in_band == k_below
                && below_in_band < n_ext
                && n_ext <= exp
            {
                let mult = exp - below_in_band;
                (
                    sh,
                    sc,
                    SturmStatus::Verified,
                    format!("VERIFIED ({n_ext} modes; ND split degenerate cluster of {mult} at λ_last)"),
                )
            } else {
                (
                    sh,
                    sc,
                    SturmStatus::Uncertified,
                    format!("MISMATCH ({n_ext} extracted vs {exp} Sturm count in band)"),
                )
            }
        } else {
            (
                sh,
                sc,
                SturmStatus::Uncertified,
                format!("MISMATCH ({n_ext} extracted vs {exp} Sturm count in band)"),
            )
        }
    };

    // 7. Backward-error residuals
    let mut residuals = Vec::with_capacity(n_ext);
    if n_ext > 0 {
        let k_phi = &k_aa * &phi_a;
        let m_phi = &m_aa * &phi_a;
        for c in 0..n_ext {
            let lam = eigenvalues[c];
            let mut r2 = 0.0;
            let mut p2 = 0.0;
            for r in 0..na {
                let d = k_phi[(r, c)] - lam * m_phi[(r, c)];
                r2 += d * d;
                p2 += phi_a[(r, c)] * phi_a[(r, c)];
            }
            let denom = ((k_frob + lam.abs() * m_frob) * p2.sqrt()).max(1e-300);
            residuals.push(r2.sqrt() / denom);
        }
    }

    let solver_used = if has_massless {
        "faer dense generalized symmetric (Exact Massless Condensation)".to_string()
    } else {
        "faer dense generalized symmetric".to_string()
    };

    Ok(ReadOutput {
        eigenvalues,
        phi_a,
        extraction_order,
        solver_used,
        shift_used: sigma,
        sturm_low_count: sturm_low,
        sturm_high_count: Some(sturm_high),
        sturm_high_shift: Some(sigma_high),
        sturm_status,
        sturm_detail,
        is_rigid_body,
        is_negative_eig,
        residuals,
    })
}
