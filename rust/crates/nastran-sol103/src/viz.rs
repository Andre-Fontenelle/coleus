//! Display topology and packed `f32`/`u32` buffers for the Three.js binary stream.
//!
//! The binary stream exists so `SolveMode::Production` results never pass through a
//! Python `.tolist()` / JSON path: every buffer here is a flat little-endian array that
//! the browser maps directly onto `Float32Array` / `Uint32Array`.

use std::collections::HashMap;

use nastran_core::{Model, NastranError, ResolvedGeometry, SolidKind, USetTable};

use crate::{OutputGeometry, Sol103Result};

/// Magic (`"NRVM"`, little-endian) and version of the packed mesh buffer.
pub const MESH_MAGIC: u32 = u32::from_le_bytes(*b"NRVM");
pub const MESH_VERSION: u32 = 1;

/// Corner-node face lists (local indices) of each solid topology.
pub(crate) fn solid_faces(kind: SolidKind) -> &'static [&'static [usize]] {
    match kind {
        SolidKind::Hexa8 | SolidKind::Hexa20 => &[
            &[0, 3, 2, 1],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ],
        SolidKind::Penta6 | SolidKind::Penta15 => &[
            &[0, 2, 1],
            &[3, 4, 5],
            &[0, 1, 4, 3],
            &[1, 2, 5, 4],
            &[2, 0, 3, 5],
        ],
        SolidKind::Tetra4 | SolidKind::Tetra10 => {
            &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]]
        }
    }
}

fn push_polygon(tris: &mut Vec<u32>, poly: &[u32]) {
    for k in 1..poly.len().saturating_sub(1) {
        tris.extend_from_slice(&[poly[0], poly[k], poly[k + 1]]);
    }
}

/// Build the per-grid output geometry and display topology for `model`.
///
/// Lines: `CBAR`, `CBEAM`, `CROD`, two-grid `CBUSH`/`CELAS`, `RBAR`, and `RBE2`/`RBE3` spokes
/// (when still present on the model). Triangles: `CQUAD4`/`CTRIA3` and solid faces that
/// belong to exactly one solid (the exterior skin; corner nodes only for quadratic solids).
pub fn build_output_geometry(
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
) -> Result<OutputGeometry, NastranError> {
    let n = model.grids.len();
    let mut grid_dof_offset = Vec::with_capacity(n);
    for &gid in &model.grids.ids {
        let base = uset.dof_index.get(&(gid, 1)).map(|g| g.as_u32()).ok_or_else(|| {
            NastranError::fatal_module("OFP", format!("GRID {gid} missing from USET."))
        })?;
        for c in 2..=6u8 {
            let gc = uset.dof_index.get(&(gid, c)).map(|g| g.as_u32());
            if gc != Some(base + (c as u32) - 1) {
                return Err(NastranError::fatal_module(
                    "OFP",
                    format!("GRID {gid} DOFs are not contiguous in the g-set."),
                ));
            }
        }
        grid_dof_offset.push(base);
    }

    let gi = |gid: u32| -> Option<u32> { geom.gid_to_idx.get(&gid).map(|&i| i as u32) };
    let mut lines: Vec<u32> = Vec::new();
    let mut push_line = |a: u32, b: u32| {
        if let (Some(ia), Some(ib)) = (gi(a), gi(b))
            && ia != ib
        {
            lines.extend_from_slice(&[ia, ib]);
        }
    };
    for e in &model.cbars {
        push_line(e.ga, e.gb);
    }
    for e in &model.cbeams {
        push_line(e.ga, e.gb);
    }
    for e in &model.crods {
        push_line(e.ga, e.gb);
    }
    for e in &model.cbushes {
        if let Some(gb) = e.gb {
            push_line(e.ga, gb);
        }
    }
    for e in &model.celas {
        if let Some(g2) = e.g2 {
            push_line(e.g1, g2);
        }
    }
    for r in &model.rbe2s {
        for &g in &r.gm {
            push_line(r.gn, g);
        }
    }
    for r in &model.rbars {
        push_line(r.ga, r.gb);
    }
    for r in &model.rbe3s {
        for grp in &r.groups {
            for &g in &grp.grids {
                push_line(r.refgrid, g);
            }
        }
    }

    let mut tris: Vec<u32> = Vec::new();
    let map_all = |gs: &[u32]| -> Option<Vec<u32>> { gs.iter().map(|&g| gi(g)).collect() };
    for e in &model.cquad4s {
        if let Some(p) = map_all(&e.g) {
            push_polygon(&mut tris, &p);
        }
    }
    for e in &model.ctria3s {
        if let Some(p) = map_all(&e.g) {
            push_polygon(&mut tris, &p);
        }
    }
    if !model.csolids.is_empty() {
        // Count each face by its sorted corner set; faces seen once are exterior.
        let mut faces: HashMap<Vec<u32>, (u32, Vec<u32>)> = HashMap::new();
        let mut order: Vec<Vec<u32>> = Vec::new();
        for e in &model.csolids {
            let Some(nodes) = map_all(&e.nodes) else { continue };
            for f in solid_faces(e.kind) {
                let poly: Vec<u32> = f.iter().map(|&k| nodes[k]).collect();
                let mut key = poly.clone();
                key.sort_unstable();
                let entry = faces.entry(key.clone()).or_insert_with(|| {
                    order.push(key);
                    (0, poly)
                });
                entry.0 += 1;
            }
        }
        for key in &order {
            let (count, poly) = &faces[key];
            if *count == 1 {
                push_polygon(&mut tris, poly);
            }
        }
    }

    Ok(OutputGeometry {
        grid_ids: model.grids.ids.clone(),
        grid_xyz_basic: geom.grid_basic_xyz.clone(),
        grid_t_cd: geom.grid_t_cd.clone(),
        grid_dof_offset,
        lines,
        tris,
    })
}

/// Packed mesh buffer: header `[magic, version, n_nodes, n_line_idx, n_tri_idx]` (`u32`),
/// then `positions: f32[3 n_nodes]` (Basic), `lines: u32[n_line_idx]`, `tris: u32[n_tri_idx]`.
/// All little-endian; every section is 4-byte aligned so JS can view it without copying.
pub fn pack_mesh(geo: &OutputGeometry) -> Vec<u8> {
    let n = geo.grid_xyz_basic.len();
    let mut out =
        Vec::with_capacity(20 + 12 * n + 4 * (geo.lines.len() + geo.tris.len()));
    for w in [MESH_MAGIC, MESH_VERSION, n as u32, geo.lines.len() as u32, geo.tris.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for p in &geo.grid_xyz_basic {
        for &c in p {
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    for &i in geo.lines.iter().chain(geo.tris.iter()) {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// Basic-frame translations `T_cd * [T1, T2, T3]` of mode `mode` (0-based) per grid, as `f64`.
pub fn mode_translations_basic(res: &Sol103Result, mode: usize) -> Result<Vec<[f64; 3]>, NastranError> {
    if mode >= res.n_modes {
        return Err(NastranError::fatal_module(
            "OFP",
            format!("Mode index {mode} out of range (n_modes = {}).", res.n_modes),
        ));
    }
    Ok(translations_basic(&res.geometry, &res.phi_g_col_major[mode * res.n_g_dofs..(mode + 1) * res.n_g_dofs]))
}

/// Basic-frame translations per grid of one g-set vector.
pub(crate) fn translations_basic(geo: &OutputGeometry, col: &[f64]) -> Vec<[f64; 3]> {
    geo.grid_dof_offset
        .iter()
        .zip(&geo.grid_t_cd)
        .map(|(&off, t)| {
            let o = off as usize;
            let u = [col[o], col[o + 1], col[o + 2]];
            [
                t[0][0] * u[0] + t[0][1] * u[1] + t[0][2] * u[2],
                t[1][0] * u[0] + t[1][1] * u[1] + t[1][2] * u[2],
                t[2][0] * u[0] + t[2][1] * u[1] + t[2][2] * u[2],
            ]
        })
        .collect()
}

/// Little-endian `f32[3 n_nodes]` Basic translations of mode `mode` (0-based).
pub fn pack_mode_f32(res: &Sol103Result, mode: usize) -> Result<Vec<u8>, NastranError> {
    let tr = mode_translations_basic(res, mode)?;
    let mut out = Vec::with_capacity(tr.len() * 12);
    for v in tr {
        for c in v {
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    Ok(out)
}
