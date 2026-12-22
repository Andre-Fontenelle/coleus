//! Step 4 (`MCE1`, `MCE2`): Sparse BFS-clustered Multi-Point Constraint elimination
//! and partitioned congruence reduction on lower-triangular `SymCsc<u32>`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use faer::Mat;
use faer::prelude::Solve;
use nastran_core::{MpcEquation, NastranError, USetTable};
use rayon::prelude::*;

use crate::rect_csc::{Csc, partition_sym_csc};
use crate::sym_csc::SymCsc;

/// Result of Step 4 (`MCE1` + `MCE2`).
#[derive(Clone, Debug)]
pub struct SparseMceResult {
    /// Sparse transformation `G_m` (`nm x nn`): `u_m = G_m * u_n`.
    pub g_m: Csc,
    /// Independent-set stiffness `K_nn` (`nn x nn`).
    pub k_nn: SymCsc<u32>,
    /// Independent-set mass `M_nn` (`nn x nn`).
    pub m_nn: SymCsc<u32>,
    /// Clique-size warnings (e.g., dense `RBE` connections).
    pub warnings: Vec<String>,
}

const CLIQUE_WARN_THRESHOLD: usize = 500;

/// Execute Step 4 (`MCE1` + `MCE2`), consuming `k_gg` and `m_gg` (drop-as-you-go).
pub fn sparse_mce_eliminate(
    mpcs: &[MpcEquation],
    uset: &USetTable,
    k_gg: SymCsc<u32>,
    m_gg: SymCsc<u32>,
) -> Result<SparseMceResult, NastranError> {
    let nm = uset.m_set.len();
    let nn = uset.n_set.len();
    if nm == 0 {
        return Ok(SparseMceResult {
            g_m: Csc::zeros(0, nn),
            k_nn: k_gg,
            m_nn: m_gg,
            warnings: Vec::new(),
        });
    }

    // Map global g-index -> local m-index or n-index
    let mut g_to_m: HashMap<usize, usize> = HashMap::with_capacity(nm);
    for (mi, &g) in uset.m_set.iter().enumerate() {
        g_to_m.insert(g.as_usize(), mi);
    }

    // Build row-normalized sparse rows of R_mm (nm x nm) and R_mn (nm x nn)
    let mut r_mm_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nm);
    let mut r_mn_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nm);
    let mut warnings = Vec::new();

    for (eq_idx, eq) in mpcs.iter().enumerate() {
        let mut row_max = 0.0f64;
        for t in &eq.terms {
            row_max = row_max.max(t.coeff.abs());
        }
        if row_max <= 0.0 {
            return Err(NastranError::fatal_2101(
                "MCE1",
                "An MPC equation has all zero coefficients.",
            ));
        }
        let mut mm_entries = Vec::new();
        let mut mn_entries = Vec::new();
        for t in &eq.terms {
            let g = uset.resolve_dof(t.gid, t.comp, "MCE1")?.as_usize();
            let c = t.coeff / row_max;
            if let Some(&mi) = g_to_m.get(&g) {
                mm_entries.push((mi, c));
            } else if let Some(ni) = uset.g_to_n[g] {
                mn_entries.push((ni, c));
            }
        }
        if mn_entries.len() >= CLIQUE_WARN_THRESHOLD {
            warnings.push(format!(
                "USER WARNING (MCE2): MPC #{} couples {} independent DOFs (large clique may increase fill-in).",
                eq_idx + 1,
                mn_entries.len()
            ));
        }
        r_mm_rows.push(mm_entries);
        r_mn_rows.push(mn_entries);
    }

    // MCE1: BFS-decompose R_mm into independent connected clusters (bipartite graph of
    // equation rows `0..nm` and m-set columns `0..nm`).
    let mut col_to_rows: Vec<Vec<usize>> = vec![Vec::new(); nm];
    for (row, entries) in r_mm_rows.iter().enumerate() {
        for &(col, _) in entries {
            col_to_rows[col].push(row);
        }
    }

    let mut row_vis = vec![false; nm];
    let mut col_vis = vec![false; nm];
    let mut clusters: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut q_row = VecDeque::new();
    let mut q_col = VecDeque::new();

    for start_r in 0..nm {
        if row_vis[start_r] {
            continue;
        }
        let mut c_rows = Vec::new();
        let mut c_cols = Vec::new();
        row_vis[start_r] = true;
        q_row.push_back(start_r);

        while !q_row.is_empty() || !q_col.is_empty() {
            while let Some(r) = q_row.pop_front() {
                c_rows.push(r);
                for &(c, _) in &r_mm_rows[r] {
                    if !col_vis[c] {
                        col_vis[c] = true;
                        q_col.push_back(c);
                    }
                }
            }
            while let Some(c) = q_col.pop_front() {
                c_cols.push(c);
                for &r in &col_to_rows[c] {
                    if !row_vis[r] {
                        row_vis[r] = true;
                        q_row.push_back(r);
                    }
                }
            }
        }
        c_rows.sort_unstable();
        c_cols.sort_unstable();
        if c_rows.len() != c_cols.len() {
            return Err(NastranError::fatal_2101(
                "MCE1",
                "MPC dependent coefficient matrix R_mm is structurally singular (non-square cluster) — check for redundant or conflicting MPC equations.",
            ));
        }
        clusters.push((c_rows, c_cols));
    }

    // Solve each independent R_mm cluster in parallel using dense LU + condition check.
    let cluster_triplets: Vec<Vec<(u32, u32, f64)>> = clusters
        .par_iter()
        .map(|(c_rows, c_cols)| -> Result<Vec<(u32, u32, f64)>, NastranError> {
            let k = c_rows.len();
            let mut col_local: HashMap<usize, usize> = HashMap::with_capacity(k);
            for (loc, &c) in c_cols.iter().enumerate() {
                col_local.insert(c, loc);
            }

            // Collect unique n-columns touched by this cluster's R_mn rows
            let mut n_cols: Vec<usize> = Vec::new();
            for &r in c_rows {
                for &(nc, _) in &r_mn_rows[r] {
                    n_cols.push(nc);
                }
            }
            n_cols.sort_unstable();
            n_cols.dedup();
            let nrhs = n_cols.len();
            let mut n_local: HashMap<usize, usize> = HashMap::with_capacity(nrhs);
            for (loc, &nc) in n_cols.iter().enumerate() {
                n_local.insert(nc, loc);
            }

            let mut r_mm_blk = Mat::<f64>::zeros(k, k);
            for (lr, &gr) in c_rows.iter().enumerate() {
                for &(gc, val) in &r_mm_rows[gr] {
                    r_mm_blk[(lr, col_local[&gc])] += val;
                }
            }

            // Singular / ill-conditioned check via full SVD for small/medium clusters
            // or LU pivot-ratio check (exact match to sol103_beam.py 1e-12 threshold).
            let lu = r_mm_blk.partial_piv_lu();
            let u = lu.U();
            let mut u_max = 0.0f64;
            let mut u_min = f64::INFINITY;
            for i in 0..k {
                let d = u[(i, i)].abs();
                if d > u_max {
                    u_max = d;
                }
                if d < u_min {
                    u_min = d;
                }
            }
            let singular_lu = u_max <= 0.0 || u_min <= 1e-12 * u_max;
            let singular_svd = if !singular_lu && k <= 256 {
                let svd = r_mm_blk.thin_svd().map_err(|_| {
                    NastranError::fatal_2101("MCE1", "SVD failed while conditioning R_mm cluster.")
                })?;
                let s = svd.S().column_vector();
                let smax = s[0].abs();
                let smin = s[k - 1].abs();
                smax <= 0.0 || smin <= 1e-12 * smax
            } else {
                false
            };

            if singular_lu || singular_svd {
                return Err(NastranError::fatal_2101(
                    "MCE1",
                    "MPC dependent coefficient matrix R_mm is singular or linearly dependent — check for redundant or conflicting MPC equations.",
                ));
            }

            if nrhs == 0 {
                return Ok(Vec::new());
            }

            let mut rhs = Mat::<f64>::zeros(k, nrhs);
            for (lr, &gr) in c_rows.iter().enumerate() {
                for &(nc, val) in &r_mn_rows[gr] {
                    rhs[(lr, n_local[&nc])] -= val;
                }
            }
            let sol = lu.solve(&rhs);

            let mut out = Vec::with_capacity(k * nrhs);
            for lc in 0..k {
                let gm_row = c_cols[lc] as u32;
                for j in 0..nrhs {
                    let v = sol[(lc, j)];
                    if v.abs() > 0.0 {
                        out.push((gm_row, n_cols[j] as u32, v));
                    }
                }
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>, NastranError>>()?;

    let mut gm_triplets = Vec::new();
    for t in cluster_triplets {
        gm_triplets.extend_from_slice(&t);
    }
    let g_m = Csc::from_triplets(nm, nn, &gm_triplets);

    // MCE2: Partitioned sparse congruence on K_gg and M_gg, dropping K_gg & M_gg afterwards.
    let n_indices: Vec<usize> = uset.n_set.iter().map(|g| g.as_usize()).collect();
    let m_indices: Vec<usize> = uset.m_set.iter().map(|g| g.as_usize()).collect();

    let k_nn = congruence_reduce_sym(&k_gg, &n_indices, &m_indices, &g_m);
    drop(k_gg);
    let m_nn = congruence_reduce_sym(&m_gg, &n_indices, &m_indices, &g_m);
    drop(m_gg);

    Ok(SparseMceResult {
        g_m,
        k_nn,
        m_nn,
        warnings,
    })
}

/// Partitioned sparse congruence reduction on lower-triangle `SymCsc<u32>`:
/// $$A_{nn} = \bar{A}_{nn} + A_{nm} G_m + G_m^T A_{mn} + G_m^T A_{mm} G_m$$
/// Touching only $m$-adjacent columns of `G_m` (zero dense $n \times n$ allocation).
fn congruence_reduce_sym(
    a_gg: &SymCsc<u32>,
    n_indices: &[usize],
    m_indices: &[usize],
    g_m: &Csc,
) -> SymCsc<u32> {
    let nn = n_indices.len();
    let nm = m_indices.len();
    // partition_sym_csc(a_gg, n, m) -> (A_nn_bar, A_mn [nm x nn], A_mm [nm x nm])
    let (a_nn_bar, a_mn, a_mm) = partition_sym_csc(a_gg, n_indices, m_indices);

    // Build A_nm (nn x nm) as transpose of A_mn (nm x nn)
    let mut anm_trip = Vec::with_capacity(a_mn.nnz());
    for j in 0..nn {
        for idx in a_mn.col_ptr[j] as usize..a_mn.col_ptr[j + 1] as usize {
            anm_trip.push((j as u32, a_mn.row_idx[idx], a_mn.values[idx]));
        }
    }
    let a_nm = Csc::from_triplets(nn, nm, &anm_trip);

    // Collect only non-empty columns of G_m (the m-adjacent n-DOFs)
    let active_cols: Vec<usize> = (0..nn)
        .filter(|&j| g_m.col_ptr[j] < g_m.col_ptr[j + 1])
        .collect();

    if active_cols.is_empty() {
        return a_nn_bar;
    }

    // Collect triplets for the update delta = C + C^T + G_m^T A_mm G_m
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(a_nn_bar.nnz_lower() + active_cols.len() * 16);

    // 1. Seed with A_nn_bar lower triangle
    for j in 0..nn {
        for idx in a_nn_bar.col_ptr[j] as usize..a_nn_bar.col_ptr[j + 1] as usize {
            triplets.push((a_nn_bar.row_idx[idx], j as u32, a_nn_bar.values[idx]));
        }
    }

    // 2. C = A_nm * G_m (only for active columns j of G_m); fold C + C^T into lower triangle
    for &j in &active_cols {
        let gs = g_m.col_ptr[j] as usize;
        let ge = g_m.col_ptr[j + 1] as usize;
        for g_idx in gs..ge {
            let m_row = g_m.row_idx[g_idx] as usize;
            let g_mj = g_m.values[g_idx];
            let as_ = a_nm.col_ptr[m_row] as usize;
            let ae_ = a_nm.col_ptr[m_row + 1] as usize;
            for a_idx in as_..ae_ {
                let i = a_nm.row_idx[a_idx] as usize;
                let v = a_nm.values[a_idx] * g_mj;
                if i == j {
                    triplets.push((i as u32, j as u32, 2.0 * v));
                } else if i > j {
                    triplets.push((i as u32, j as u32, v));
                } else {
                    triplets.push((j as u32, i as u32, v));
                }
            }
        }
    }

    // 3. G_m^T * A_mm * G_m: compute W[:, k] = A_mm * G_m[:, active_cols[k]] sparsely,
    //    then accumulate dot(G_m[:, ci], W[:, cj]) for ci >= cj!
    //    Expand A_mm (nm x nm) to full CSR/CSC adjacency for fast sparse mat-vec.
    let mut amm_full_trip = Vec::with_capacity(a_mm.nnz_lower() * 2);
    for j in 0..nm {
        for idx in a_mm.col_ptr[j] as usize..a_mm.col_ptr[j + 1] as usize {
            let i = a_mm.row_idx[idx] as usize;
            let v = a_mm.values[idx];
            amm_full_trip.push((i as u32, j as u32, v));
            if i != j {
                amm_full_trip.push((j as u32, i as u32, v));
            }
        }
    }
    let a_mm_full = Csc::from_triplets(nm, nm, &amm_full_trip);

    // Precompute sparse columns w_cols[idx] = A_mm * G_m[:, active_cols[idx]]
    // (ordered maps: summation order must not depend on hashing, or results change per run)
    let mut w_cols: Vec<BTreeMap<u32, f64>> = Vec::with_capacity(active_cols.len());
    for &j in &active_cols {
        let mut col_map: BTreeMap<u32, f64> = BTreeMap::new();
        for g_idx in g_m.col_ptr[j] as usize..g_m.col_ptr[j + 1] as usize {
            let m_col = g_m.row_idx[g_idx] as usize;
            let g_mj = g_m.values[g_idx];
            for a_idx in a_mm_full.col_ptr[m_col] as usize..a_mm_full.col_ptr[m_col + 1] as usize {
                let m_row = a_mm_full.row_idx[a_idx];
                *col_map.entry(m_row).or_insert(0.0) += a_mm_full.values[a_idx] * g_mj;
            }
        }
        w_cols.push(col_map);
    }

    // Index which active_cols touch each m-row so we only compute nonzero dot products!
    let mut m_row_to_active: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nm];
    for (ac_idx, &j) in active_cols.iter().enumerate() {
        for g_idx in g_m.col_ptr[j] as usize..g_m.col_ptr[j + 1] as usize {
            let m_row = g_m.row_idx[g_idx] as usize;
            m_row_to_active[m_row].push((ac_idx, g_m.values[g_idx]));
        }
    }

    for (cj_idx, &j_col) in active_cols.iter().enumerate() {
        let w_j = &w_cols[cj_idx];
        if w_j.is_empty() {
            continue;
        }
        let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
        for (&m_row, &w_val) in w_j {
            for &(ci_idx, g_val) in &m_row_to_active[m_row as usize] {
                if ci_idx >= cj_idx {
                    *acc.entry(ci_idx).or_insert(0.0) += g_val * w_val;
                }
            }
        }
        for (ci_idx, val) in acc {
            if val != 0.0 {
                triplets.push((active_cols[ci_idx] as u32, j_col as u32, val));
            }
        }
    }

    SymCsc::from_triplets(nn, &triplets, false)
}
