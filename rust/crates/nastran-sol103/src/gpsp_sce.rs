//! Step 5 (`GPSP` / `AUTOSPC` & `SCE1`): Parallel grid-point singularity detection
//! on 3×3 GRID diagonal blocks and 1×1 `SPOINT` diagonals, followed by $O(\text{nnz})$
//! partitioning of `K_nn`, `M_nn` into `K_ff`, `M_ff`, `K_sf`, `M_sf`.

use std::collections::HashSet;

use faer::Side;
use nastran_core::{DOF_LABELS, GIdx, Model, NastranError, USetTable};
use nastran_linalg::{Csc, SymCsc, extract_dense_principal_block, partition_sym_csc};
use rayon::prelude::*;

/// Output of Step 5 (`GPSP` + `SCE1`).
#[derive(Clone, Debug)]
pub struct SparseSceResult {
    /// Grid Point Singularity Table entries `(id, comp, stiffness_ratio)`.
    pub autospc_dofs: Vec<(u32, u8, f64)>,
    pub warnings: Vec<String>,
    pub s_in_n: Vec<usize>,
    pub f_in_n: Vec<usize>,
    pub s_global: Vec<GIdx>,
    pub f_global: Vec<GIdx>,
    pub k_ff: SymCsc<u32>,
    pub m_ff: SymCsc<u32>,
    /// Retained in RAM for Step 11 modal SPC force recovery (`OQG1`).
    pub k_sf: Csc,
    pub m_sf: Csc,
}

struct GpspFinding {
    id: u32,
    comp: u8,
    g_idx: GIdx,
    ratio: f64,
    is_spoint: bool,
    skew_note: String,
}

/// Run parallel `GPSP` / `AUTOSPC` and $O(\text{nnz})$ `SCE1` partition, consuming `k_nn` and `m_nn`.
pub fn step5_gpsp_and_sce1(
    model: &Model,
    uset: &USetTable,
    k_nn: SymCsc<u32>,
    m_nn: SymCsc<u32>,
) -> Result<SparseSceResult, NastranError> {
    let mut s_global_flags: HashSet<GIdx> = uset
        .s_user_set
        .iter()
        .copied()
        .filter(|g| uset.g_to_n[g.as_usize()].is_some())
        .collect();
    let o_user_flags: HashSet<GIdx> = uset.o_user_set.iter().copied().collect();
    let r_user_flags: HashSet<GIdx> = uset.r_user_set.iter().copied().collect();

    let epzero = model.params.epzero;

    // 1. Parallel GPSP sweep over all GRIDs (3x3 T1..T3 & R1..R3 blocks)
    let grid_findings: Vec<Vec<GpspFinding>> = (0..model.grids.len())
        .into_par_iter()
        .map(|gi| {
            let gid = model.grids.ids[gi];
            let mut found = Vec::new();
            for block_offset in [0u8, 3u8] {
                let mut active: Vec<(u8, GIdx, usize)> = Vec::with_capacity(3);
                for comp in (block_offset + 1)..=(block_offset + 3) {
                    let g = uset.dof_index[&(gid, comp)];
                    if let Some(n_id) = uset.g_to_n[g.as_usize()]
                        && !s_global_flags.contains(&g)
                    {
                        active.push((comp, g, n_id));
                    }
                }
                if active.is_empty() {
                    continue;
                }
                let n_ids: Vec<usize> = active.iter().map(|p| p.2).collect();
                let k_blk = extract_dense_principal_block(&k_nn, &n_ids);
                let Ok(eig) = k_blk.self_adjoint_eigen(Side::Lower) else {
                    continue;
                };
                let s = eig.S().column_vector();
                let u = eig.U();
                let k = active.len();
                let max_eig = (0..k).map(|i| s[i].abs()).fold(0.0f64, f64::max);

                let mut chosen_in_block: HashSet<usize> = HashSet::new();
                for idx_ev in 0..k {
                    let ev = s[idx_ev];
                    let ratio = if max_eig == 0.0 {
                        0.0
                    } else {
                        ev.abs() / max_eig
                    };
                    if max_eig == 0.0 || ratio < epzero {
                        let mut ranked: Vec<usize> = (0..k).collect();
                        ranked.sort_by(|&a, &b| u[(b, idx_ev)].abs().total_cmp(&u[(a, idx_ev)].abs()));
                        let max_align = u[(ranked[0], idx_ev)].abs();
                        // Deduplicate 2-D nullspaces so two null vectors never collide on the same DOF
                        let dom = ranked
                            .iter()
                            .copied()
                            .find(|i| !chosen_in_block.contains(i))
                            .unwrap_or(ranked[0]);
                        chosen_in_block.insert(dom);
                        let (comp, g_idx, _) = active[dom];
                        let skew_note = if max_eig > 0.0 && max_align < 0.99 {
                            format!(
                                " [SKEWED SINGULARITY: axis alignment {max_align:.3} < 0.99 — pinning global {} may couple with and stiffen/alter non-aligned modes]",
                                DOF_LABELS[(comp - 1) as usize]
                            )
                        } else {
                            String::new()
                        };
                        found.push(GpspFinding {
                            id: gid,
                            comp,
                            g_idx,
                            ratio,
                            is_spoint: false,
                            skew_note,
                        });
                    }
                }
            }
            found
        })
        .collect();

    // 2. Parallel GPSP sweep over all SPOINTs (1x1 diagonal stiffness check!)
    let spoint_findings: Vec<Option<GpspFinding>> = model
        .spoint_ids
        .par_iter()
        .map(|&spid| {
            let g = uset.dof_index[&(spid, 1)];
            let n_id = uset.g_to_n[g.as_usize()]?;
            if s_global_flags.contains(&g) {
                return None;
            }
            let blk = extract_dense_principal_block(&k_nn, &[n_id]);
            if blk[(0, 0)].abs() == 0.0 {
                Some(GpspFinding {
                    id: spid,
                    comp: 1,
                    g_idx: g,
                    ratio: 0.0,
                    is_spoint: true,
                    skew_note: String::new(),
                })
            } else {
                None
            }
        })
        .collect();

    // 3. Apply AUTOSPC precedence rules deterministically (preserving grid/SPOINT order)
    let mut autospc_dofs = Vec::new();
    let mut warnings = Vec::new();

    let all_findings = grid_findings
        .into_iter()
        .flatten()
        .chain(spoint_findings.into_iter().flatten());

    for f in all_findings {
        autospc_dofs.push((f.id, f.comp, f.ratio));
        if model.params.autospc {
            let lbl = if f.is_spoint {
                format!("S{}", f.id)
            } else {
                format!("G{}:{}", f.id, DOF_LABELS[(f.comp - 1) as usize])
            };
            if r_user_flags.contains(&f.g_idx) {
                return Err(NastranError::fatal_module(
                    "GPSP/AUTOSPC",
                    format!(
                        "DOF {lbl} is assigned to SUPORT (r-set) but is singular (stiffness ratio {:.2e} < EPZERO={epzero:.1e}). AUTOSPC cannot silently override SUPORT — remove the singular DOF from SUPORT or fix model stiffness.",
                        f.ratio
                    ),
                ));
            }
            if o_user_flags.contains(&f.g_idx) {
                warnings.push(format!(
                    "USER WARNING (GPSP/AUTOSPC): Singular OMIT (o-set) DOF {lbl} (ratio {:.2e}) was reclassified into s-set.{}",
                    f.ratio, f.skew_note
                ));
            } else {
                warnings.push(format!(
                    "USER WARNING (GPSP/AUTOSPC): Free (f-set) DOF {lbl} (ratio {:.2e} < EPZERO={epzero:.1e}) was auto-constrained into s-set.{}",
                    f.ratio, f.skew_note
                ));
            }
            s_global_flags.insert(f.g_idx);
        }
    }

    // 4. SCE1: O(nnz) partition into f-set and s-set, dropping K_nn & M_nn!
    let mut s_in_n = Vec::new();
    let mut f_in_n = Vec::new();
    let mut s_global = Vec::new();
    let mut f_global = Vec::new();
    for (n_idx, &g) in uset.n_set.iter().enumerate() {
        if s_global_flags.contains(&g) {
            s_in_n.push(n_idx);
            s_global.push(g);
        } else {
            f_in_n.push(n_idx);
            f_global.push(g);
        }
    }

    let (k_ff, k_sf, _k_ss) = partition_sym_csc(&k_nn, &f_in_n, &s_in_n);
    drop(k_nn);
    let (m_ff, m_sf, _m_ss) = partition_sym_csc(&m_nn, &f_in_n, &s_in_n);
    drop(m_nn);

    Ok(SparseSceResult {
        autospc_dofs,
        warnings,
        s_in_n,
        f_in_n,
        s_global,
        f_global,
        k_ff,
        m_ff,
        k_sf,
        m_sf,
    })
}
