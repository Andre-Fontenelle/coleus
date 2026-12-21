//! Step 6 (`SMP1`, `SMP2`): Guyan static condensation of `o`-set DOFs into `a`-set.
//!
//! Pass-through with zero allocation when `o = empty`. When `o != empty`, enforces
//! a `Production`-mode budget cutoff on `n_o * n_a` since `G_o` and `M_aa` are dense,
//! checks unit-invariant nonsingularity of `K_oo`, and drops `K_ff`, `M_ff`.

use std::collections::HashSet;

use faer::Mat;
use nastran_core::{GIdx, NastranError, SolveConfig, SolveMode, USetTable};
use nastran_linalg::{
    SymCsc, dense_sym_solve, equilibrated_eigh, partition_sym_csc, sym_csc_from_dense,
    sym_csc_to_dense, symmetrize_dense,
};

use crate::gpsp_sce::SparseSceResult;

/// Output of Step 6 (`SMP1` + `SMP2`).
#[derive(Clone, Debug)]
pub struct SparseSmpResult {
    pub a_in_f: Vec<usize>,
    pub o_in_f: Vec<usize>,
    pub a_global: Vec<GIdx>,
    pub o_global: Vec<GIdx>,
    /// Static condensation matrix `G_o` (`no x na`): `u_o = G_o * u_a` (empty when `no == 0`).
    pub g_o: Mat<f64>,
    pub k_aa: SymCsc<u32>,
    pub m_aa: SymCsc<u32>,
}

/// Run Step 6 (`SMP1`/`SMP2`), consuming `sce.k_ff` and `sce.m_ff`.
pub fn step6_guyan_reduction(
    uset: &USetTable,
    sce: &mut SparseSceResult,
    config: &SolveConfig,
) -> Result<SparseSmpResult, NastranError> {
    let o_flags: HashSet<GIdx> = uset.o_user_set.iter().copied().collect();
    let mut o_in_f = Vec::new();
    let mut a_in_f = Vec::new();
    let mut o_global = Vec::new();
    let mut a_global = Vec::new();

    for (f_idx, &g) in sce.f_global.iter().enumerate() {
        if o_flags.contains(&g) {
            o_in_f.push(f_idx);
            o_global.push(g);
        } else {
            a_in_f.push(f_idx);
            a_global.push(g);
        }
    }

    if a_in_f.is_empty() {
        return Err(NastranError::fatal_module(
            "SMP1",
            "Analysis a-set is empty (0 DOFs remaining after SPC/OMIT) — at least one unconstrained, non-omitted DOF is required for SOL 103 normal modes.",
        ));
    }

    // Move K_ff and M_ff out of `sce` to preserve drop-as-you-go memory ownership!
    let k_ff = std::mem::replace(
        &mut sce.k_ff,
        SymCsc {
            nrows: 0,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        },
    );
    let m_ff = std::mem::replace(
        &mut sce.m_ff,
        SymCsc {
            nrows: 0,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        },
    );

    if o_in_f.is_empty() {
        let na = a_global.len();
        return Ok(SparseSmpResult {
            a_in_f,
            o_in_f,
            a_global,
            o_global,
            g_o: Mat::zeros(0, na),
            k_aa: k_ff,
            m_aa: m_ff,
        });
    }

    let no = o_in_f.len();
    let na = a_in_f.len();

    // Production-mode hard budget cutoff on dense n_o * n_a Guyan fill
    if matches!(config.mode, SolveMode::Production)
        && no.saturating_mul(na) > config.smp_max_no_na
    {
        return Err(NastranError::fatal_module(
            "SMP1",
            format!(
                "Guyan reduction dense fill budget exceeded: n_o * n_a = {no} * {na} = {} > limit {}. Remove OMIT cards to run direct sparse Lanczos without static condensation.",
                no.saturating_mul(na),
                config.smp_max_no_na
            ),
        ));
    }

    let (k_aa_bar_sp, k_oa_sp, k_oo_sp) = partition_sym_csc(&k_ff, &a_in_f, &o_in_f);
    drop(k_ff);
    let (m_aa_bar_sp, m_oa_sp, m_oo_sp) = partition_sym_csc(&m_ff, &a_in_f, &o_in_f);
    drop(m_ff);

    let k_oo = sym_csc_to_dense(&k_oo_sp);
    let k_oa = k_oa_sp.to_dense();
    let k_aa_bar = sym_csc_to_dense(&k_aa_bar_sp);

    // Unit-invariant equilibrated check of K_oo nonsingularity (catches o-set mechanisms)
    let (koo_eigs, koo_vecs, _) = equilibrated_eigh(k_oo.as_ref())?;
    let koo_scale = koo_eigs
        .iter()
        .map(|v| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-300);
    let sing_cols: Vec<usize> = (0..no)
        .filter(|&i| koo_eigs[i].abs() <= 1e-11 * koo_scale)
        .collect();
    if !sing_cols.is_empty() {
        let mut dom_dofs: Vec<String> = Vec::new();
        for &col in &sing_cols {
            let vmax = (0..no)
                .map(|r| koo_vecs[(r, col)].abs())
                .fold(0.0f64, f64::max);
            if vmax > 0.0 {
                for r in 0..no {
                    if koo_vecs[(r, col)].abs() >= 0.25 * vmax {
                        let lbl = uset.dof_label(o_global[r]);
                        if !dom_dofs.contains(&lbl) {
                            dom_dofs.push(lbl);
                        }
                    }
                }
            }
        }
        dom_dofs.sort();
        dom_dofs.truncate(8);
        return Err(NastranError::fatal_module(
            "SMP1",
            format!(
                "Omitted stiffness matrix K_oo is singular or severely ill-conditioned (o-set mechanism on DOFs: {}) — Guyan reduction cannot invert K_oo.",
                dom_dofs.join(", ")
            ),
        ));
    }

    // SMP1: K_oo G_o = -K_oa, K_aa = K_aa_bar + K_ao G_o
    let neg_k_oa = -&k_oa;
    let g_o = dense_sym_solve(k_oo.as_ref(), neg_k_oa.as_ref());
    let k_aa_dense = symmetrize_dense((&k_aa_bar + k_oa.transpose() * &g_o).as_ref());

    // SMP2: Consistent Guyan mass condensation
    let m_oo = sym_csc_to_dense(&m_oo_sp);
    let m_oa = m_oa_sp.to_dense();
    let m_aa_bar = sym_csc_to_dense(&m_aa_bar_sp);
    let m_ao_go = m_oa.transpose() * &g_o;
    let go_moo_go = g_o.transpose() * &m_oo * &g_o;
    let m_aa_dense = symmetrize_dense((&m_aa_bar + &m_ao_go + m_ao_go.transpose() + &go_moo_go).as_ref());

    Ok(SparseSmpResult {
        a_in_f,
        o_in_f,
        a_global,
        o_global,
        g_o,
        k_aa: sym_csc_from_dense(k_aa_dense.as_ref()),
        m_aa: sym_csc_from_dense(m_aa_dense.as_ref()),
    })
}
