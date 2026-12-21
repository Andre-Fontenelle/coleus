//! Fill-reducing symmetric orderings with structural node-block (supervariable)
//! compression for `faer::sparse::linalg::cholesky::SymmetricOrdering::Custom`.

use std::collections::{HashMap, VecDeque};

use nastran_core::NastranError;

use crate::sym_csc::SymCsc;

/// Available fill-reducing symmetric orderings.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OrderingKind {
    /// `faer` built-in Approximate Minimum Degree (`SymmetricOrdering::Amd`).
    Amd,
    /// Node-compressed pure-Rust Nested Dissection (`SymmetricOrdering::Custom`).
    NodeCompressedNestedDissection,
    /// Node-compressed vendored METIS 5.x `METIS_NodeND` (`SymmetricOrdering::Custom`).
    #[cfg(feature = "metis")]
    NodeCompressedMetis,
    /// No reordering (`SymmetricOrdering::Identity`).
    Identity,
}

impl OrderingKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Amd => "faer-AMD",
            Self::NodeCompressedNestedDissection => "node-ND (pure Rust)",
            #[cfg(feature = "metis")]
            Self::NodeCompressedMetis => "node-METIS",
            Self::Identity => "identity",
        }
    }
}

/// Symmetric permutation `(fwd, inv)` following `faer::perm::PermRef` & METIS convention:
/// `fwd[new_idx] = old_idx`, `inv[old_idx] = new_idx`.
#[derive(Clone, Debug)]
pub struct Permutation {
    pub fwd: Vec<u32>,
    pub inv: Vec<u32>,
    /// Number of compressed structural supervariables (nodes) if compression ran.
    pub compressed_nodes: usize,
}

impl Permutation {
    pub fn identity(n: usize) -> Self {
        let idx: Vec<u32> = (0..n as u32).collect();
        Self {
            fwd: idx.clone(),
            inv: idx,
            compressed_nodes: n,
        }
    }

    pub fn to_usize_vecs(&self) -> (Vec<usize>, Vec<usize>) {
        (
            self.fwd.iter().map(|&x| x as usize).collect(),
            self.inv.iter().map(|&x| x as usize).collect(),
        )
    }

    /// Verify permutation bijectivity in debug builds.
    pub fn validate(&self) {
        let n = self.fwd.len();
        assert_eq!(self.inv.len(), n);
        for (new_i, &old_i) in self.fwd.iter().enumerate() {
            let old = old_i as usize;
            assert!(old < n, "perm fwd out of range");
            assert_eq!(self.inv[old] as usize, new_i, "perm fwd/inv mismatch");
        }
    }
}

/// Compressed structural nodal graph where DOFs with identical closed neighborhoods
/// `N[u] = N(u) U {u}` are merged into a single supervariable with weight `vwgt`.
#[derive(Clone, Debug)]
pub struct CompressedGraph {
    pub n_nodes: usize,
    pub xadj: Vec<usize>,
    pub adjncy: Vec<u32>,
    /// Number of DOFs in each supervariable (e.g. 3 for 3D solids, 6 for shells).
    pub vwgt: Vec<u32>,
    /// CSR offsets into `node_dofs` for each supervariable.
    pub dof_ptr: Vec<usize>,
    /// Original DOF indices grouped contiguously per supervariable.
    pub node_dofs: Vec<u32>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Exact comparison of closed neighborhoods `N[u] == N[v]` where both `adj_u` and
/// `adj_v` are strictly sorted and omit their own self-loops (`u` and `v`).
#[inline]
fn same_closed_neighborhood(u: u32, adj_u: &[u32], v: u32, adj_v: &[u32]) -> bool {
    if adj_u.len() != adj_v.len() {
        return false;
    }
    let len = adj_u.len();
    let mut iu = 0usize;
    let mut iv = 0usize;
    let mut used_u = false;
    let mut used_v = false;

    for _ in 0..(len + 1) {
        let next_u = if !used_u && (iu == len || u < adj_u[iu]) {
            used_u = true;
            u
        } else {
            let val = adj_u[iu];
            iu += 1;
            val
        };

        let next_v = if !used_v && (iv == len || v < adj_v[iv]) {
            used_v = true;
            v
        } else {
            let val = adj_v[iv];
            iv += 1;
            val
        };

        if next_u != next_v {
            return false;
        }
    }
    true
}

/// Compress identical-adjacency DOFs into structural supervariables in $O(\text{nnz})$.
pub fn compress_supervariables(n: usize, xadj: &[usize], adjncy: &[u32]) -> CompressedGraph {
    let mut buckets: HashMap<(usize, u64), Vec<u32>> = HashMap::with_capacity(n / 3 + 1);
    let mut dof_to_node = vec![0u32; n];
    let mut reps: Vec<u32> = Vec::with_capacity(n / 3 + 1);
    let mut groups: Vec<Vec<u32>> = Vec::with_capacity(n / 3 + 1);

    for u in 0..n {
        let adj_u = &adjncy[xadj[u]..xadj[u + 1]];
        let deg = adj_u.len();
        let hu = splitmix64(u as u64);
        let mut h_sum = hu;
        let mut h_xor = hu;
        for &nb in adj_u {
            let h = splitmix64(nb as u64);
            h_sum = h_sum.wrapping_add(h);
            h_xor ^= h;
        }
        let sig = h_sum ^ h_xor.rotate_left(17);

        let entry = buckets.entry((deg, sig)).or_default();
        let mut matched: Option<u32> = None;
        for &node_id in entry.iter() {
            let rep = reps[node_id as usize];
            let adj_r = &adjncy[xadj[rep as usize]..xadj[rep as usize + 1]];
            if same_closed_neighborhood(u as u32, adj_u, rep, adj_r) {
                matched = Some(node_id);
                break;
            }
        }

        if let Some(node_id) = matched {
            dof_to_node[u] = node_id;
            groups[node_id as usize].push(u as u32);
        } else {
            let node_id = reps.len() as u32;
            reps.push(u as u32);
            groups.push(vec![u as u32]);
            dof_to_node[u] = node_id;
            entry.push(node_id);
        }
    }

    let n_nodes = reps.len();
    let mut vwgt = Vec::with_capacity(n_nodes);
    let mut dof_ptr = Vec::with_capacity(n_nodes + 1);
    let mut node_dofs = Vec::with_capacity(n);
    dof_ptr.push(0);
    for g in &groups {
        vwgt.push(g.len() as u32);
        node_dofs.extend_from_slice(g);
        dof_ptr.push(node_dofs.len());
    }

    // Build compressed undirected adjacency using timestamp deduplication.
    let mut c_xadj = Vec::with_capacity(n_nodes + 1);
    let mut c_adjncy = Vec::new();
    let mut seen = vec![0u32; n_nodes];
    let mut stamp = 0u32;
    c_xadj.push(0);

    for (node_id, &rep) in reps.iter().enumerate() {
        stamp += 1;
        seen[node_id] = stamp;
        let adj_r = &adjncy[xadj[rep as usize]..xadj[rep as usize + 1]];
        let start = c_adjncy.len();
        for &nb_dof in adj_r {
            let nb_node = dof_to_node[nb_dof as usize];
            if seen[nb_node as usize] != stamp {
                seen[nb_node as usize] = stamp;
                c_adjncy.push(nb_node);
            }
        }
        c_adjncy[start..].sort_unstable();
        c_xadj.push(c_adjncy.len());
    }

    CompressedGraph {
        n_nodes,
        xadj: c_xadj,
        adjncy: c_adjncy,
        vwgt,
        dof_ptr,
        node_dofs,
    }
}

fn expand_node_perm(graph: &CompressedGraph, node_fwd: &[u32]) -> Permutation {
    let n = graph.node_dofs.len();
    let mut fwd = Vec::with_capacity(n);
    for &node_old in node_fwd {
        let s = graph.dof_ptr[node_old as usize];
        let e = graph.dof_ptr[node_old as usize + 1];
        fwd.extend_from_slice(&graph.node_dofs[s..e]);
    }
    let mut inv = vec![0u32; n];
    for (new_i, &old_i) in fwd.iter().enumerate() {
        inv[old_i as usize] = new_i as u32;
    }
    let perm = Permutation {
        fwd,
        inv,
        compressed_nodes: graph.n_nodes,
    };
    perm.validate();
    perm
}

/// Compute a fill-reducing permutation for `SymCsc<u32>`.
/// Returns `Ok(None)` when `OrderingKind::Amd` or `Identity` (handled natively by `faer`).
pub fn compute_custom_ordering(
    a: &SymCsc<u32>,
    kind: OrderingKind,
) -> Result<Option<Permutation>, NastranError> {
    match kind {
        OrderingKind::Amd => Ok(None),
        // Pass an explicit identity permutation via `SymmetricOrdering::Custom` to avoid
        // a `faer 0.24.4` bug where `SymmetricOrdering::Identity` + `Side::Lower` skips
        // upper-triangle conversion during `prefactorize_symbolic_cholesky`.
        OrderingKind::Identity => Ok(Some(Permutation::identity(a.nrows))),
        OrderingKind::NodeCompressedNestedDissection => {
            let (xadj, adjncy) = a.to_undirected_adjacency();
            let cg = compress_supervariables(a.nrows, &xadj, &adjncy);
            let node_fwd = nested_dissection_compressed(&cg);
            Ok(Some(expand_node_perm(&cg, &node_fwd)))
        }
        #[cfg(feature = "metis")]
        OrderingKind::NodeCompressedMetis => {
            let (xadj, adjncy) = a.to_undirected_adjacency();
            let cg = compress_supervariables(a.nrows, &xadj, &adjncy);
            let node_fwd = metis_node_nd_compressed(&cg)?;
            Ok(Some(expand_node_perm(&cg, &node_fwd)))
        }
    }
}

#[cfg(feature = "metis")]
fn metis_node_nd_compressed(cg: &CompressedGraph) -> Result<Vec<u32>, NastranError> {
    let nv = cg.n_nodes;
    if nv <= 2 || cg.adjncy.is_empty() {
        return Ok((0..nv as u32).collect());
    }

    let mut nvtxs: metis_sys::idx_t = i32::try_from(nv).map_err(|_| {
        NastranError::fatal_2101("ORDERING", "compressed node count exceeds METIS i32::MAX")
    })?;
    let mut xadj: Vec<metis_sys::idx_t> = cg
        .xadj
        .iter()
        .map(|&v| {
            i32::try_from(v).map_err(|_| {
                NastranError::fatal_2101("ORDERING", "compressed edge count exceeds METIS i32::MAX")
            })
        })
        .collect::<Result<_, _>>()?;
    let mut adjncy: Vec<metis_sys::idx_t> = cg.adjncy.iter().map(|&v| v as i32).collect();
    let mut vwgt: Vec<metis_sys::idx_t> = cg.vwgt.iter().map(|&v| v as i32).collect();

    let mut options = [0 as metis_sys::idx_t; metis_sys::METIS_NOPTIONS as usize];
    let mut perm = vec![0 as metis_sys::idx_t; nv];
    let mut iperm = vec![0 as metis_sys::idx_t; nv];

    let status = unsafe {
        metis_sys::METIS_SetDefaultOptions(options.as_mut_ptr());
        options[metis_sys::moptions_et_METIS_OPTION_SEED as usize] = 103;
        options[metis_sys::moptions_et_METIS_OPTION_COMPRESS as usize] = 0; // already node-compressed
        metis_sys::METIS_NodeND(
            &mut nvtxs,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            vwgt.as_mut_ptr(),
            options.as_mut_ptr(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };

    if status != metis_sys::rstatus_et_METIS_OK {
        return Err(NastranError::fatal_2101(
            "ORDERING",
            format!("METIS_NodeND failed with status {status}"),
        ));
    }

    Ok(perm.into_iter().map(|v| v as u32).collect())
}

/// Pure-Rust recursive Nested Dissection on a compressed nodal graph using
/// George–Liu pseudo-peripheral BFS level sets + FM vertex-separator refinement.
fn nested_dissection_compressed(cg: &CompressedGraph) -> Vec<u32> {
    let n = cg.n_nodes;
    if n <= 2 {
        return (0..n as u32).collect();
    }

    let mut out = Vec::with_capacity(n);
    let mut active_stamp = vec![0u32; n];
    let mut side = vec![0u8; n];
    let mut dist = vec![u32::MAX; n];
    let mut queue = VecDeque::with_capacity(n);
    let mut stamp = 0u32;

    let all: Vec<u32> = (0..n as u32).collect();
    nd_recurse(
        cg,
        &all,
        &mut active_stamp,
        &mut side,
        &mut dist,
        &mut queue,
        &mut stamp,
        &mut out,
    );
    debug_assert_eq!(out.len(), n);
    out
}

const ND_LEAF_THRESHOLD: usize = 64;

#[allow(clippy::too_many_arguments)]
fn nd_recurse(
    cg: &CompressedGraph,
    verts: &[u32],
    active_stamp: &mut [u32],
    side: &mut [u8],
    dist: &mut [u32],
    queue: &mut VecDeque<u32>,
    stamp: &mut u32,
    out: &mut Vec<u32>,
) {
    if verts.len() <= ND_LEAF_THRESHOLD {
        // Order small leaf subdomain by ascending local degree (simple min-degree proxy).
        let mut leaf = verts.to_vec();
        leaf.sort_unstable_by_key(|&v| {
            let u = v as usize;
            (cg.xadj[u + 1] - cg.xadj[u], v)
        });
        out.extend_from_slice(&leaf);
        return;
    }

    // Mark active subgraph vertices with a fresh timestamp.
    *stamp = stamp.wrapping_add(1);
    let cur_stamp = *stamp;
    for &v in verts {
        active_stamp[v as usize] = cur_stamp;
        dist[v as usize] = u32::MAX;
    }

    // Split into connected components first.
    let mut components: Vec<Vec<u32>> = Vec::new();
    for &start in verts {
        if dist[start as usize] != u32::MAX {
            continue;
        }
        let mut comp = Vec::new();
        dist[start as usize] = 0;
        queue.clear();
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let s = cg.xadj[u as usize];
            let e = cg.xadj[u as usize + 1];
            for &nb in &cg.adjncy[s..e] {
                if active_stamp[nb as usize] == cur_stamp && dist[nb as usize] == u32::MAX {
                    dist[nb as usize] = 0;
                    queue.push_back(nb);
                }
            }
        }
        components.push(comp);
    }

    if components.len() > 1 {
        for comp in components {
            nd_recurse(cg, &comp, active_stamp, side, dist, queue, stamp, out);
        }
        return;
    }

    // Single connected component: George–Liu pseudo-peripheral BFS (up to 4 sweeps).
    let mut seed = *verts
        .iter()
        .min_by_key(|&&v| cg.xadj[v as usize + 1] - cg.xadj[v as usize])
        .unwrap();
    let mut best_ecc = 0u32;
    let mut bfs_order = Vec::with_capacity(verts.len());

    for _ in 0..4 {
        for &v in verts {
            dist[v as usize] = u32::MAX;
        }
        bfs_order.clear();
        queue.clear();
        dist[seed as usize] = 0;
        queue.push_back(seed);
        let mut max_d = 0u32;

        while let Some(u) = queue.pop_front() {
            bfs_order.push(u);
            let du = dist[u as usize];
            if du > max_d {
                max_d = du;
            }
            let s = cg.xadj[u as usize];
            let e = cg.xadj[u as usize + 1];
            for &nb in &cg.adjncy[s..e] {
                if active_stamp[nb as usize] == cur_stamp && dist[nb as usize] == u32::MAX {
                    dist[nb as usize] = du + 1;
                    queue.push_back(nb);
                }
            }
        }

        if max_d <= best_ecc {
            break;
        }
        best_ecc = max_d;
        // Pick minimum-degree vertex in the deepest BFS level.
        seed = *bfs_order
            .iter()
            .rev()
            .take_while(|&&v| dist[v as usize] == max_d)
            .min_by_key(|&&v| cg.xadj[v as usize + 1] - cg.xadj[v as usize])
            .unwrap();
    }

    // Weighted bisection along BFS level order.
    let total_w: u64 = verts.iter().map(|&v| cg.vwgt[v as usize] as u64).sum();
    let half_w = total_w / 2;
    let mut acc_w = 0u64;
    for &v in &bfs_order {
        if acc_w < half_w {
            side[v as usize] = 0;
            acc_w += cg.vwgt[v as usize] as u64;
        } else {
            side[v as usize] = 1;
        }
    }

    // Extract vertex separator S (side = 2): vertices in side 0 adjacent to side 1.
    let mut sep: Vec<u32> = Vec::new();
    for &v in verts {
        if side[v as usize] == 0 {
            let s = cg.xadj[v as usize];
            let e = cg.xadj[v as usize + 1];
            let touches_1 = cg.adjncy[s..e]
                .iter()
                .any(|&nb| active_stamp[nb as usize] == cur_stamp && side[nb as usize] == 1);
            if touches_1 {
                side[v as usize] = 2;
                sep.push(v);
            }
        }
    }

    // Lightweight FM vertex-separator refinement (up to 3 passes).
    let mut w0: u64 = verts
        .iter()
        .filter(|&&v| side[v as usize] == 0)
        .map(|&v| cg.vwgt[v as usize] as u64)
        .sum();
    let mut w1: u64 = verts
        .iter()
        .filter(|&&v| side[v as usize] == 1)
        .map(|&v| cg.vwgt[v as usize] as u64)
        .sum();
    let max_part_w = (total_w * 65) / 100;

    for _pass in 0..3 {
        let mut improved = false;
        let mut next_sep = Vec::with_capacity(sep.len());
        for &v in &sep {
            if side[v as usize] != 2 {
                continue;
            }
            let vw = cg.vwgt[v as usize] as u64;
            let s = cg.xadj[v as usize];
            let e = cg.xadj[v as usize + 1];
            let mut cost_to_0 = 0u64;
            let mut cost_to_1 = 0u64;
            for &nb in &cg.adjncy[s..e] {
                if active_stamp[nb as usize] != cur_stamp {
                    continue;
                }
                match side[nb as usize] {
                    1 => cost_to_0 += cg.vwgt[nb as usize] as u64,
                    0 => cost_to_1 += cg.vwgt[nb as usize] as u64,
                    _ => {}
                }
            }

            // Try moving v from S to the side that strictly shrinks (or preserves) |S|
            // while respecting part balance.
            let can_0 = cost_to_0 < vw && w0 + vw <= max_part_w;
            let can_1 = cost_to_1 < vw && w1 + vw <= max_part_w;
            let target = match (can_0, can_1) {
                (true, true) => {
                    if cost_to_0 < cost_to_1 || (cost_to_0 == cost_to_1 && w0 <= w1) {
                        Some(0u8)
                    } else {
                        Some(1u8)
                    }
                }
                (true, false) => Some(0u8),
                (false, true) => Some(1u8),
                (false, false) => None,
            };

            if let Some(t) = target {
                side[v as usize] = t;
                if t == 0 {
                    w0 += vw;
                    for &nb in &cg.adjncy[s..e] {
                        if active_stamp[nb as usize] == cur_stamp && side[nb as usize] == 1 {
                            side[nb as usize] = 2;
                            w1 -= cg.vwgt[nb as usize] as u64;
                            next_sep.push(nb);
                        }
                    }
                } else {
                    w1 += vw;
                    for &nb in &cg.adjncy[s..e] {
                        if active_stamp[nb as usize] == cur_stamp && side[nb as usize] == 0 {
                            side[nb as usize] = 2;
                            w0 -= cg.vwgt[nb as usize] as u64;
                            next_sep.push(nb);
                        }
                    }
                }
                improved = true;
            } else {
                next_sep.push(v);
            }
        }
        sep = next_sep;
        if !improved {
            break;
        }
    }

    let mut part0 = Vec::new();
    let mut part1 = Vec::new();
    let mut final_sep = Vec::new();
    for &v in verts {
        match side[v as usize] {
            0 => part0.push(v),
            1 => part1.push(v),
            _ => final_sep.push(v),
        }
    }

    // Degenerate split guard (e.g. dense clique where separator ate everything).
    if part0.is_empty() && part1.is_empty() {
        out.extend_from_slice(&final_sep);
        return;
    }

    if !part0.is_empty() {
        nd_recurse(cg, &part0, active_stamp, side, dist, queue, stamp, out);
    }
    if !part1.is_empty() {
        nd_recurse(cg, &part1, active_stamp, side, dist, queue, stamp, out);
    }
    out.extend_from_slice(&final_sep);
}
