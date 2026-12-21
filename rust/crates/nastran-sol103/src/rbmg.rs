//! Step 7 (`RBMG1`–`RBMG4`): Rigid-body support check (`SUPORT`) reusing Step 8's
//! `UnionSymPattern` + `FaerSymbolic` via augmented $\tilde{K} = \operatorname{blkdiag}(K_{ll}, I_{rr})$,
//! Hager–Higham 1-norm condition estimation, and per-component RB redundancy check.

use std::collections::HashSet;

use faer::{Mat, MatMut, Par};
use nastran_core::{GIdx, NastranError, USetTable};
use nastran_linalg::{
    FaerSpdCholesky, FaerSymbolic, IndefiniteFactor, MultifrontalLdlt, MultifrontalSymbolic,
    SpdFactor, SymCsc, UnionSymPattern, count_connected_components, dense_sym_solve,
    equilibrated_eigh, partition_sym_csc, sym_csc_to_dense, symmetrize_dense,
};

use crate::smp::SparseSmpResult;

/// Output of Step 7 (`RBMG1`–`RBMG4`).
#[derive(Clone, Debug)]
pub struct RbmgResult {
    pub active: bool,
    pub passed: bool,
    pub status_msg: String,
    pub r_in_a: Vec<usize>,
    pub l_in_a: Vec<usize>,
    pub max_epsilon: f64,
    pub mr: Mat<f64>,
    pub x_error: Mat<f64>,
}

/// Sparse Hager–Higham 1-norm condition number estimate `rcond = 1 / (||A||_1 * ||A^{-1}||_1)`
/// for symmetric equilibrated `A = K_tilde_eq` using any SPD or indefinite solver.
fn hager_higham_rcond<F>(a_eq: &SymCsc<u32>, mut solve_in_place: F, is_r_dof: &[bool]) -> f64
where
    F: FnMut(MatMut<'_, f64>) -> Result<(), NastranError>,
{
    let n = a_eq.nrows;
    // Compute ||A_eq||_1 on l-set rows/cols
    let mut col_sums = vec![0.0f64; n];
    for j in 0..n {
        if is_r_dof[j] {
            continue;
        }
        for idx in a_eq.col_ptr[j] as usize..a_eq.col_ptr[j + 1] as usize {
            let i = a_eq.row_idx[idx] as usize;
            if is_r_dof[i] {
                continue;
            }
            let v = a_eq.values[idx].abs();
            col_sums[j] += v;
            if i != j {
                col_sums[i] += v;
            }
        }
    }
    let norm_a_1 = col_sums.into_iter().fold(0.0f64, f64::max);
    if norm_a_1 <= 0.0 {
        return 0.0;
    }

    let nl = is_r_dof.iter().filter(|&&r| !r).count();
    if nl == 0 {
        return 1.0;
    }

    // Hager–Higham 1-norm estimator for ||A^{-1}||_1 (up to 5 iterations)
    let mut x = Mat::<f64>::zeros(n, 1);
    let init_val = 1.0 / (nl as f64);
    for i in 0..n {
        if !is_r_dof[i] {
            x[(i, 0)] = init_val;
        }
    }

    let mut est_inv_norm = 0.0f64;
    let mut best_j: Option<usize> = None;

    for _ in 0..5 {
        let mut y = x.clone();
        if solve_in_place(y.as_mut()).is_err() {
            return 0.0;
        }
        let mut y_norm1 = 0.0;
        let mut xi = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            if !is_r_dof[i] {
                let v = y[(i, 0)];
                if !v.is_finite() {
                    return 0.0;
                }
                y_norm1 += v.abs();
                xi[(i, 0)] = if v >= 0.0 { 1.0 } else { -1.0 };
            }
        }
        if y_norm1 <= est_inv_norm {
            break;
        }
        est_inv_norm = y_norm1;

        let mut z = xi;
        if solve_in_place(z.as_mut()).is_err() {
            return 0.0;
        }
        let mut max_z = 0.0f64;
        let mut max_idx = 0usize;
        let mut z_dot_x = 0.0f64;
        for i in 0..n {
            if !is_r_dof[i] {
                let zv = z[(i, 0)];
                z_dot_x += zv * x[(i, 0)];
                if zv.abs() > max_z {
                    max_z = zv.abs();
                    max_idx = i;
                }
            }
        }
        if max_z <= z_dot_x || best_j == Some(max_idx) {
            break;
        }
        best_j = Some(max_idx);
        for i in 0..n {
            x[(i, 0)] = 0.0;
        }
        x[(max_idx, 0)] = 1.0;
    }

    if est_inv_norm <= 0.0 {
        1.0
    } else {
        1.0 / (norm_a_1 * est_inv_norm)
    }
}

/// Run Step 7 (`RBMG1`–`RBMG4`).
///
/// For `n_a <= dense_threshold`, uses exact dense equilibrated `eigh` + `lblt` solve.
/// For `n_a > dense_threshold`, reuses Step 8's `UnionSymPattern` and `FaerSymbolic`
/// via $\tilde{K} = \operatorname{blkdiag}(K_{ll}, I_{rr})$, returning `symbolic` back
/// (after dropping the Step 7 numeric factor!) so Step 8 pays zero second `analyze()`.
#[allow(clippy::too_many_arguments)]
pub fn step7_rigid_body_support(
    uset: &USetTable,
    smp: &SparseSmpResult,
    dense_threshold: usize,
    union_opt: Option<&UnionSymPattern>,
    symbolic_opt: &mut Option<FaerSymbolic>,
    par: Par,
    memory_budget_bytes: Option<usize>,
) -> Result<RbmgResult, NastranError> {
    let r_flags: HashSet<GIdx> = uset.r_user_set.iter().copied().collect();
    let mut r_in_a = Vec::new();
    let mut l_in_a = Vec::new();
    for (a_idx, &g) in smp.a_global.iter().enumerate() {
        if r_flags.contains(&g) {
            r_in_a.push(a_idx);
        } else {
            l_in_a.push(a_idx);
        }
    }

    if r_in_a.is_empty() {
        return Ok(RbmgResult {
            active: false,
            passed: true,
            status_msg: "Inactive (no SUPORT DOFs; a-set = l-set)".to_string(),
            r_in_a,
            l_in_a,
            max_epsilon: 0.0,
            mr: Mat::zeros(0, 0),
            x_error: Mat::zeros(0, 0),
        });
    }

    if l_in_a.is_empty() {
        return Ok(RbmgResult {
            active: false,
            passed: false,
            status_msg: "WARNING: l-set is empty (all a-set DOFs are in SUPORT — RBMG skipped)"
                .to_string(),
            r_in_a,
            l_in_a,
            max_epsilon: 0.0,
            mr: Mat::zeros(0, 0),
            x_error: Mat::zeros(0, 0),
        });
    }

    let na = smp.k_aa.nrows;
    let nr = r_in_a.len();
    let nl = l_in_a.len();

    // Per-component rigid-body redundancy bound: 6 * n_components
    // (preserves test_r1_h3's nr > 6 failure on single-body models while supporting multi-body!)
    let n_components = count_connected_components(&smp.k_aa).max(1);
    let max_nonredundant_r = 6 * n_components;

    let (k_ll_sp, k_rl_sp, k_rr_sp) = partition_sym_csc(&smp.k_aa, &l_in_a, &r_in_a);
    let (m_ll_sp, m_rl_sp, m_rr_sp) = partition_sym_csc(&smp.m_aa, &l_in_a, &r_in_a);

    let dm: Mat<f64> = if na <= dense_threshold || union_opt.is_none() || symbolic_opt.is_none() {
        let k_ll = sym_csc_to_dense(&k_ll_sp);
        let k_rl = k_rl_sp.to_dense();
        let (kll_eigs, _, _) = equilibrated_eigh(k_ll.as_ref())?;
        let kll_scale = kll_eigs
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max)
            .max(1e-300);
        let kll_min = kll_eigs.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
        if kll_min <= 1e-11 * kll_scale {
            return Err(NastranError::fatal_module(
                "RBMG2",
                "Supported elastic stiffness K_ll is singular — SUPORT (r-set) is under-determined and does not restrain all rigid-body motions.",
            ));
        }
        let neg_k_lr = -k_rl.transpose();
        dense_sym_solve(k_ll.as_ref(), neg_k_lr.as_ref())
    } else {
        // Sparse path: factor K_tilde = blkdiag(K_ll_eq, I_rr) inside Step 8's union pattern!
        let union = union_opt.unwrap();
        let mut is_r_dof = vec![false; na];
        for &ri in &r_in_a {
            is_r_dof[ri] = true;
        }
        let k_diag = smp.k_aa.diagonal();
        let mut s_vec = vec![1.0f64; na];
        for i in 0..na {
            if !is_r_dof[i] && k_diag[i].abs() > 0.0 {
                s_vec[i] = 1.0 / k_diag[i].abs().sqrt();
            }
        }
        let k_tilde_eq = union.build_rbmg_tilde(&smp.k_aa, &is_r_dof, Some(&s_vec));

        let sym_taken = symbolic_opt.take().unwrap();
        let stats = sym_taken.stats;
        let k_rl = k_rl_sp.to_dense();
        let mut rhs_full = Mat::<f64>::zeros(na, nr);
        for (l_loc, &a_i) in l_in_a.iter().enumerate() {
            let si = s_vec[a_i];
            for c in 0..nr {
                rhs_full[(a_i, c)] = -si * k_rl[(c, l_loc)];
            }
        }

        match FaerSpdCholesky::factorize(sym_taken, &k_tilde_eq, par, memory_budget_bytes) {
            Ok(fac) => {
                // Hager–Higham 1-norm condition check on equilibrated K_ll (<= 1e-11 => singular)
                let rcond = hager_higham_rcond(&k_tilde_eq, |m| fac.solve_in_place(m), &is_r_dof);
                if rcond <= 1e-11 {
                    return Err(NastranError::fatal_module(
                        "RBMG2",
                        format!(
                            "Supported elastic stiffness K_ll is singular (Hager-Higham rcond={rcond:.2e} <= 1e-11) — SUPORT (r-set) is under-determined and does not restrain all rigid-body motions."
                        ),
                    ));
                }
                fac.solve_in_place(rhs_full.as_mut())?;
                // Drop numeric Step 7 factor values and hand exact FaerSymbolic back to Step 8!
                *symbolic_opt = Some(fac.into_symbolic());
            }
            Err(NastranError::MemoryBudgetExceeded { .. }) => {
                return Err(NastranError::MemoryBudgetExceeded {
                    module: "RBMG2",
                    estimated_bytes: stats.nnz_factor * size_of::<f64>(),
                    limit_bytes: memory_budget_bytes.unwrap_or(0),
                    detail: "RBMG2 K_tilde exceeded memory budget".to_string(),
                });
            }
            Err(_) => {
                // Indefinite or singular K_ll: factor with certified delayed-pivot MultifrontalLdlt!
                let mf_sym = MultifrontalSymbolic::analyze(&k_tilde_eq, stats.ordering)?;
                let mf_fac = MultifrontalLdlt::factorize(&mf_sym, &k_tilde_eq, par, memory_budget_bytes)?;
                if mf_fac.inertia().is_none() {
                    return Err(NastranError::fatal_module(
                        "RBMG2",
                        "Supported elastic stiffness K_ll is singular — SUPORT (r-set) is under-determined and does not restrain all rigid-body motions.",
                    ));
                }
                let rcond = hager_higham_rcond(&k_tilde_eq, |m| mf_fac.solve_in_place(m), &is_r_dof);
                if rcond <= 1e-11 {
                    return Err(NastranError::fatal_module(
                        "RBMG2",
                        format!(
                            "Supported elastic stiffness K_ll is singular (Hager-Higham rcond={rcond:.2e} <= 1e-11) — SUPORT (r-set) is under-determined and does not restrain all rigid-body motions."
                        ),
                    ));
                }
                mf_fac.solve_in_place(rhs_full.as_mut())?;
                drop(mf_fac);
                drop(mf_sym);
                *symbolic_opt = Some(FaerSymbolic::analyze(&k_tilde_eq, stats.ordering)?);
            }
        }

        let mut dm_out = Mat::<f64>::zeros(nl, nr);
        for (l_loc, &a_i) in l_in_a.iter().enumerate() {
            let si = s_vec[a_i];
            for c in 0..nr {
                dm_out[(l_loc, c)] = si * rhs_full[(a_i, c)];
            }
        }
        dm_out
    };

    // RBMG3: X = K_rr + K_rl * DM
    let k_rr = sym_csc_to_dense(&k_rr_sp);
    let mut k_rl_dm = Mat::<f64>::zeros(nr, nr);
    k_rl_sp.spmv_dense(dm.as_ref(), k_rl_dm.as_mut());
    let x_error = symmetrize_dense((&k_rr + &k_rl_dm).as_ref());

    let mut k_scale = 1e-30f64;
    for i in 0..nr {
        k_scale = k_scale.max(k_rr[(i, i)].abs());
    }
    let mut x_max = 0.0f64;
    for i in 0..nr {
        for j in 0..nr {
            x_max = x_max.max(x_error[(i, j)].abs());
        }
    }
    let max_epsilon = x_max / k_scale;

    let (passed, status_msg) = if nr > max_nonredundant_r {
        (
            false,
            format!(
                "FAIL (redundant SUPORT: {nr} > {max_nonredundant_r} DOFs; ε = {max_epsilon:.3e})"
            ),
        )
    } else if max_epsilon < 1e-10 {
        (
            true,
            format!("PASS (ε = {max_epsilon:.3e} < 1e-10 — stress-free rigid-body modes)"),
        )
    } else {
        (
            false,
            format!("FAIL (ε = {max_epsilon:.3e} >= 1e-10 — over-constrained or grounded!)"),
        )
    };

    // RBMG4: MR = M_rr + M_rl DM + DM^T M_lr + DM^T M_ll DM
    let m_rr = sym_csc_to_dense(&m_rr_sp);
    let mut m_rl_dm = Mat::<f64>::zeros(nr, nr);
    m_rl_sp.spmv_dense(dm.as_ref(), m_rl_dm.as_mut());
    let mut m_ll_dm = Mat::<f64>::zeros(nl, nr);
    m_ll_sp.spmv_dense(dm.as_ref(), m_ll_dm.as_mut());
    let dm_mll_dm = dm.transpose() * &m_ll_dm;
    let mr = symmetrize_dense((&m_rr + &m_rl_dm + m_rl_dm.transpose() + &dm_mll_dm).as_ref());

    Ok(RbmgResult {
        active: true,
        passed,
        status_msg,
        r_in_a,
        l_in_a,
        max_epsilon,
        mr,
        x_error,
    })
}
