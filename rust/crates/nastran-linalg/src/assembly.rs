//! Batched two-phase deterministic parallel Element Matrix Assembly (`EMA`).
//!
//! Elements are sorted by ID and processed in fixed-size (~64 MB) batches:
//!   - Phase A: compute element `(k_e, m_e)` in parallel with `rayon` into a batch buffer.
//!   - Phase B: scatter in parallel by column owner in strict ascending element-ID order
//!     (locating row slots via binary search — zero persistent scatter map, single
//!     evaluation per element, **bitwise identical across any thread count**).

use rayon::prelude::*;

use crate::sym_csc::SymCsc;

/// Compact element stiffness/mass evaluation output for one element in a batch.
pub struct ElemEval {
    /// Element DOF global indices (length `d`).
    pub dofs: Vec<u32>,
    /// Row-major `d x d` element stiffness matrix (empty if pure mass element like `CONM2`).
    pub k_local_flat: Vec<f64>,
    /// Row-major `d x d` element mass matrix (already scaled by `wtmass` if desired, or unscaled).
    pub m_local_flat: Vec<f64>,
}

/// Assemble lower-triangular `K_gg` and `M_gg` deterministically in element-ID batches.
///
/// `element_dofs` provides the sorted element list's DOF connectivity (one slice per element,
/// ordered by ascending element ID). `eval_elem(elem_idx)` computes `(k_e, m_e)` on the fly
/// inside Phase A without ever materializing all elements simultaneously in RAM.
pub fn assemble_batched_ema<F, E>(
    ng: usize,
    element_dofs: &[Vec<u32>],
    wtmass: f64,
    batch_bytes_target: usize,
    eval_elem: F,
) -> Result<(SymCsc<u32>, SymCsc<u32>), E>
where
    F: Fn(usize) -> Result<ElemEval, E> + Sync,
    E: Send,
{
    // 1. Symbolic assembly: build canonical lower-triangle CSC sparsity pattern
    //    (explicit diagonal on every DOF 0..ng so shifting & GPSP are O(1) per col).
    let mut col_rows: Vec<Vec<u32>> = (0..ng).map(|j| vec![j as u32]).collect();
    for dofs in element_dofs {
        let d = dofs.len();
        for a in 0..d {
            let ra = dofs[a];
            for b in 0..d {
                let cb = dofs[b];
                if ra >= cb {
                    col_rows[cb as usize].push(ra);
                }
            }
        }
    }

    let mut col_ptr = Vec::with_capacity(ng + 1);
    let mut row_idx = Vec::new();
    col_ptr.push(0u32);
    for rows in &mut col_rows {
        rows.sort_unstable();
        rows.dedup();
        row_idx.extend_from_slice(rows);
        col_ptr.push(u32::try_from(row_idx.len()).expect("EMA nnz exceeds u32::MAX"));
    }
    drop(col_rows);

    let nnz = row_idx.len();
    let mut k_values = vec![0.0f64; nnz];
    let mut m_values = vec![0.0f64; nnz];

    if element_dofs.is_empty() {
        return Ok((
            SymCsc {
                nrows: ng,
                col_ptr: col_ptr.clone(),
                row_idx: row_idx.clone(),
                values: k_values,
            },
            SymCsc {
                nrows: ng,
                col_ptr,
                row_idx,
                values: m_values,
            },
        ));
    }

    // Estimate average bytes per evaluated element to size ~64 MB batches.
    let avg_d = (element_dofs.iter().map(|v| v.len()).sum::<usize>() / element_dofs.len()).max(6);
    let bytes_per_elem = (2 * avg_d * avg_d * size_of::<f64>()).max(256);
    let batch_len = (batch_bytes_target / bytes_per_elem).clamp(64, 65_536);

    // 2. Numeric assembly in fixed-memory element-ID batches.
    for batch_start in (0..element_dofs.len()).step_by(batch_len) {
        let batch_end = (batch_start + batch_len).min(element_dofs.len());

        // Phase A: parallel EMG evaluation for this batch.
        let batch_evals: Vec<ElemEval> = (batch_start..batch_end)
            .into_par_iter()
            .map(&eval_elem)
            .collect::<Result<Vec<_>, E>>()?;

        // Build per-column list of `(local_elem_idx, local_col_pos)` in strict ascending
        // element-ID order so parallel column scatter is bitwise deterministic.
        let mut col_touches: Vec<Vec<(u32, u16)>> = vec![Vec::new(); ng];
        for (local_e, ev) in batch_evals.iter().enumerate() {
            for (local_b, &dof_b) in ev.dofs.iter().enumerate() {
                col_touches[dof_b as usize].push((local_e as u32, local_b as u16));
            }
        }

        // Phase B: parallel column-owner scatter using disjoint column slices.
        // Split k_values and m_values into per-column mutable slices safely via par_iter
        // over column ranges? To avoid unsafe pointer sharing across uneven column lengths,
        // compute per-column deltas in parallel only for touched columns and copy into values,
        // OR chunk by columns. Wait: per-column delta Vec for only touched entries is tiny
        // (~batch size) OR we can partition columns into `P` disjoint contiguous column blocks!
        let n_chunks = rayon::current_num_threads().max(1) * 4;
        let cols_per_chunk = (ng + n_chunks - 1) / n_chunks.max(1);
        let mut col_ranges: Vec<(usize, usize)> = Vec::new();
        let mut c0 = 0usize;
        while c0 < ng {
            let c1 = (c0 + cols_per_chunk).min(ng);
            col_ranges.push((c0, c1));
            c0 = c1;
        }

        // Split mutable value slices cleanly along exact col_ptr boundaries (100% safe Rust!).
        let mut k_slices: Vec<(usize, usize, &mut [f64], &mut [f64])> =
            Vec::with_capacity(col_ranges.len());
        let mut k_rest = k_values.as_mut_slice();
        let mut m_rest = m_values.as_mut_slice();
        let mut consumed = 0usize;
        for (start_col, end_col) in col_ranges {
            let slice_end = col_ptr[end_col] as usize;
            let len = slice_end - consumed;
            let (k_head, k_tail) = k_rest.split_at_mut(len);
            let (m_head, m_tail) = m_rest.split_at_mut(len);
            k_rest = k_tail;
            m_rest = m_tail;
            consumed = slice_end;
            k_slices.push((start_col, end_col, k_head, m_head));
        }

        k_slices
            .into_par_iter()
            .for_each(|(start_col, end_col, k_chunk, m_chunk)| {
                let base_offset = col_ptr[start_col] as usize;
                for j in start_col..end_col {
                    let touches = &col_touches[j];
                    if touches.is_empty() {
                        continue;
                    }
                    let c_start = col_ptr[j] as usize;
                    let c_end = col_ptr[j + 1] as usize;
                    let rows = &row_idx[c_start..c_end];
                    let k_col = &mut k_chunk[(c_start - base_offset)..(c_end - base_offset)];
                    let m_col = &mut m_chunk[(c_start - base_offset)..(c_end - base_offset)];

                    // Strict ascending element-ID order -> bitwise identical across thread counts!
                    for &(local_e, local_b) in touches {
                        let ev = &batch_evals[local_e as usize];
                        let d = ev.dofs.len();
                        let b = local_b as usize;
                        let has_k = !ev.k_local_flat.is_empty();
                        let has_m = !ev.m_local_flat.is_empty();

                        for a in 0..d {
                            let row = ev.dofs[a];
                            if (row as usize) < j {
                                continue;
                            }
                            let slot = rows
                                .binary_search(&row)
                                .expect("EMA symbolic pattern missing assembled entry");
                            if has_k {
                                k_col[slot] += ev.k_local_flat[a * d + b];
                            }
                            if has_m {
                                m_col[slot] += wtmass * ev.m_local_flat[a * d + b];
                            }
                        }
                    }
                }
            });
    }

    let k_gg = SymCsc {
        nrows: ng,
        col_ptr: col_ptr.clone(),
        row_idx: row_idx.clone(),
        values: k_values,
    };
    let m_gg = SymCsc {
        nrows: ng,
        col_ptr,
        row_idx,
        values: m_values,
    };
    k_gg.debug_check_invariants();
    m_gg.debug_check_invariants();
    Ok((k_gg, m_gg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_ema_is_bitwise_identical_across_thread_counts() {
        let n_elem = 120usize;
        let ng = (n_elem + 1) * 6;
        let elem_dofs: Vec<Vec<u32>> = (0..n_elem)
            .map(|e| ((e * 6)..((e + 2) * 6)).map(|x| x as u32).collect())
            .collect();

        let eval = |e: usize| -> Result<ElemEval, ()> {
            let mut k = vec![0.0; 144];
            let mut m = vec![0.0; 144];
            let scale = 1.0 + 0.013 * (e as f64);
            for i in 0..12 {
                for j in 0..12 {
                    let v = if i == j {
                        10.0 * scale + (i as f64) * 0.1
                    } else {
                        -0.25 * scale / (1.0 + ((i as isize - j as isize).abs() as f64))
                    };
                    k[i * 12 + j] = v;
                    m[i * 12 + j] = if i == j { 0.5 * scale } else { 0.01 * scale };
                }
            }
            Ok(ElemEval {
                dofs: elem_dofs[e].clone(),
                k_local_flat: k,
                m_local_flat: m,
            })
        };

        let run_with_threads = |nt: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .build()
                .unwrap();
            pool.install(|| assemble_batched_ema(ng, &elem_dofs, 0.5, 16 * 1024, eval).unwrap())
        };

        let (k1, m1) = run_with_threads(1);
        let (k4, m4) = run_with_threads(4);
        let (k8, m8) = run_with_threads(8);

        assert_eq!(k1.col_ptr, k4.col_ptr);
        assert_eq!(k1.row_idx, k4.row_idx);
        assert_eq!(k1.values.len(), k4.values.len());
        for i in 0..k1.values.len() {
            assert_eq!(k1.values[i].to_bits(), k4.values[i].to_bits());
            assert_eq!(k1.values[i].to_bits(), k8.values[i].to_bits());
            assert_eq!(m1.values[i].to_bits(), m4.values[i].to_bits());
            assert_eq!(m1.values[i].to_bits(), m8.values[i].to_bits());
        }
    }
}
