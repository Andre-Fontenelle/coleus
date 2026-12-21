//! Phase 0 Go/No-Go SuiteSparse & `faer` 0.24 Sparse Direct Solver Backend Spike.
//!
//! Benchmarks:
//! - Public SuiteSparse structural matrices (`.mtx` or `.tar.gz`) and synthetic 3D
//!   structural FEA matrices (3-DOF/node 3D bricks & 6-DOF/node shells).
//! - Fill-reducing orderings: `faer-AMD`, pure-Rust `node-ND`, and vendored `node-METIS`.
//! - `SymbolicSupernodalCholesky<I>` index-type contract (`u32` vs `usize-fallback`).
//! - Counting global allocator peak bytes vs. symbolic `MemoryBudgetGuard` estimate.
//! - 7-RHS vs. 8-RHS multi-RHS `FBS` throughput & backward error.
//! - Shifted interior indefinite variants ($K_\sigma = K - \sigma M$): `SpdFactor`
//!   rejection, `faer` regularized `ldlt` (`signs = None`), and `intranode_lblt`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use faer::{Mat, Par};
use flate2::read::GzDecoder;
use nastran_linalg::{
    FaerSpdCholesky, FaerSymbolic, OrderingKind, SymCsc, backward_error, probe_faer_indefinite,
};
use tar::Archive;

struct CountingAlloc;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                let delta = layout.size() - new_size;
                LIVE_BYTES.fetch_sub(delta, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn reset_peak_to_live() -> usize {
    let live = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(live, Ordering::SeqCst);
    live
}

fn peak_delta_since(baseline: usize) -> usize {
    let peak = PEAK_BYTES.load(Ordering::SeqCst);
    peak.saturating_sub(baseline)
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Generate a synthetic 3D `CHEXA8`-like brick FEA stiffness matrix (3 DOFs/node,
/// 27-node stencil per interior node) with grounded face `z = 0` so K is strictly SPD.
fn generate_synthetic_3d_solid(nx: usize, ny: usize, nz: usize) -> SymCsc<u32> {
    let n_nodes = nx * ny * nz;
    let n = n_nodes * 3;
    let node_id = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(n * 24);

    // Assemble 8-node hexahedral elements (full 24x24 dense element connectivity per hex).
    for ez in 0..(nz - 1) {
        for ey in 0..(ny - 1) {
            for ex in 0..(nx - 1) {
                let nodes = [
                    node_id(ex, ey, ez),
                    node_id(ex + 1, ey, ez),
                    node_id(ex, ey + 1, ez),
                    node_id(ex + 1, ey + 1, ez),
                    node_id(ex, ey, ez + 1),
                    node_id(ex + 1, ey, ez + 1),
                    node_id(ex, ey + 1, ez + 1),
                    node_id(ex + 1, ey + 1, ez + 1),
                ];
                // Construct an SPD element stiffness matrix k_e = 8*I_24 - coupling
                // with realistic 3-DOF/node full 24x24 sparsity pattern.
                for a in 0..8 {
                    for b in 0..=a {
                        let na = nodes[a];
                        let nb = nodes[b];
                        for da in 0..3 {
                            for db in 0..3 {
                                let row = (3 * na + da) as u32;
                                let col = (3 * nb + db) as u32;
                                if row < col {
                                    continue;
                                }
                                let val = if a == b && da == db {
                                    14.0
                                } else if a == b {
                                    0.4
                                } else if da == db {
                                    -1.2
                                } else {
                                    -0.08
                                };
                                triplets.push((row, col, val));
                            }
                        }
                    }
                }
            }
        }
    }

    // Add grounding springs on z = 0 face (SPC penalty / foundation) so K is strictly SPD.
    for ey in 0..ny {
        for ex in 0..nx {
            let u = node_id(ex, ey, 0);
            for d in 0..3 {
                let idx = (3 * u + d) as u32;
                triplets.push((idx, idx, 50.0));
            }
        }
    }

    SymCsc::from_triplets(n, &triplets, true)
}

/// Generate a synthetic 2D `CQUAD4`-like shell FEA stiffness matrix (6 DOFs/node,
/// 4-node quad elements) with clamped edge `x = 0` so K is strictly SPD.
fn generate_synthetic_shell(nx: usize, ny: usize) -> SymCsc<u32> {
    let n_nodes = nx * ny;
    let n = n_nodes * 6;
    let node_id = |x: usize, y: usize| y * nx + x;
    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(n * 30);

    for ey in 0..(ny - 1) {
        for ex in 0..(nx - 1) {
            let nodes = [
                node_id(ex, ey),
                node_id(ex + 1, ey),
                node_id(ex, ey + 1),
                node_id(ex + 1, ey + 1),
            ];
            for a in 0..4 {
                for b in 0..=a {
                    let na = nodes[a];
                    let nb = nodes[b];
                    for da in 0..6 {
                        for db in 0..6 {
                            let row = (6 * na + da) as u32;
                            let col = (6 * nb + db) as u32;
                            if row < col {
                                continue;
                            }
                            let val = if a == b && da == db {
                                28.0
                            } else if a == b {
                                0.3
                            } else if da == db {
                                -4.5
                            } else {
                                -0.05
                            };
                            triplets.push((row, col, val));
                        }
                    }
                }
            }
        }
    }

    for ey in 0..ny {
        let u = node_id(0, ey);
        for d in 0..6 {
            let idx = (6 * u + d) as u32;
            triplets.push((idx, idx, 100.0));
        }
    }

    SymCsc::from_triplets(n, &triplets, true)
}

/// Parse a Matrix Market symmetric/general `.mtx` stream into lower-triangular `SymCsc<u32>`.
fn parse_mtx_reader<R: Read>(reader: R) -> Result<SymCsc<u32>, String> {
    let mut buf = BufReader::with_capacity(1 << 20, reader);
    let mut line = String::new();

    buf.read_line(&mut line).map_err(|e| e.to_string())?;
    let header = line.trim().to_ascii_lowercase();
    if !header.starts_with("%%matrixmarket") {
        return Err(format!("invalid Matrix Market header: {header}"));
    }
    let is_pattern = header.contains("pattern");

    // Skip comments and blank lines.
    loop {
        line.clear();
        let nread = buf.read_line(&mut line).map_err(|e| e.to_string())?;
        if nread == 0 {
            return Err("unexpected EOF before Matrix Market dimensions".into());
        }
        let t = line.trim();
        if !t.is_empty() && !t.starts_with('%') {
            break;
        }
    }

    let dims: Vec<&str> = line.split_whitespace().collect();
    if dims.len() < 3 {
        return Err(format!("invalid dimension line: {line}"));
    }
    let nrows: usize = dims[0].parse().map_err(|e| format!("nrows: {e}"))?;
    let ncols: usize = dims[1].parse().map_err(|e| format!("ncols: {e}"))?;
    let nnz_hint: usize = dims[2].parse().map_err(|e| format!("nnz: {e}"))?;
    if nrows != ncols {
        return Err(format!("matrix is not square: {nrows} x {ncols}"));
    }

    let mut triplets: Vec<(u32, u32, f64)> = Vec::with_capacity(nnz_hint);
    let mut has_diag = vec![false; nrows];

    loop {
        line.clear();
        let nread = buf.read_line(&mut line).map_err(|e| e.to_string())?;
        if nread == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with('%') {
            continue;
        }
        let mut it = t.split_whitespace();
        let r1: usize = it
            .next()
            .ok_or("missing row")?
            .parse()
            .map_err(|e| format!("row: {e}"))?;
        let c1: usize = it
            .next()
            .ok_or("missing col")?
            .parse()
            .map_err(|e| format!("col: {e}"))?;
        let val: f64 = if is_pattern {
            if r1 == c1 { 100.0 } else { -1.0 }
        } else {
            it.next()
                .ok_or("missing value")?
                .parse()
                .map_err(|e| format!("val: {e}"))?
        };
        let r = (r1 - 1) as u32;
        let c = (c1 - 1) as u32;
        if r >= c {
            if r == c {
                has_diag[r as usize] = true;
            }
            triplets.push((r, c, val));
        }
    }

    // Ensure every diagonal entry exists explicitly so diagonal mass shifting stays in-pattern.
    for (i, &present) in has_diag.iter().enumerate() {
        if !present {
            triplets.push((i as u32, i as u32, 0.0));
        }
    }

    Ok(SymCsc::from_triplets(nrows, &triplets, false))
}

fn load_matrix_file(path: &Path) -> Result<SymCsc<u32>, String> {
    let name = path.to_string_lossy();
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let gz = GzDecoder::new(file);
        let mut archive = Archive::new(gz);
        for entry in archive.entries().map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let ep = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            // Skip auxiliary coordinate/rhs files like *_coord.mtx or *_b.mtx
            if ep.ends_with(".mtx")
                && !ep.ends_with("_b.mtx")
                && !ep.ends_with("_x.mtx")
                && !ep.ends_with("_coord.mtx")
            {
                return parse_mtx_reader(entry);
            }
        }
        Err(format!("no primary .mtx entry found in {name}"))
    } else {
        let file = File::open(path).map_err(|e| e.to_string())?;
        parse_mtx_reader(file)
    }
}

fn benchmark_matrix(
    label: &str,
    a: &SymCsc<u32>,
    threads: usize,
    budget_bytes: Option<usize>,
    run_indefinite_probe: bool,
) {
    let n = a.nrows;
    let a_norm = a.frobenius_norm();
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };

    println!("\n======================================================================");
    println!(
        "MATRIX: {}  |  n = {}  |  nnz(lower) = {}  |  threads = {}",
        label,
        n,
        a.nnz_lower(),
        threads
    );
    println!("======================================================================");

    let mut orderings = vec![
        OrderingKind::Amd,
        OrderingKind::NodeCompressedNestedDissection,
    ];
    #[cfg(feature = "metis")]
    orderings.push(OrderingKind::NodeCompressedMetis);

    // Deterministic 7-RHS and 8-RHS test vectors
    let rhs7 = Mat::from_fn(n, 7, |r, c| ((r * 13 + c * 29 + 1) as f64).sin());
    let rhs8 = Mat::from_fn(n, 8, |r, c| ((r * 13 + c * 29 + 1) as f64).sin());

    // Build diagonal mass M scaled to median positive diagonal of K for interior-shift probe.
    let diag = a.diagonal();
    let mut pos_diag: Vec<f64> = diag.iter().copied().filter(|&d| d > 0.0).collect();
    pos_diag.sort_by(|x, y| x.total_cmp(y));
    let med_diag = pos_diag.get(pos_diag.len() / 2).copied().unwrap_or(1.0);
    let mass_diag = vec![1.0f64; n];
    // Interior shift: 0.35 * med_diag reliably puts eigenvalues on both sides of sigma
    // for structural stiffness matrices.
    let interior_sigma = 0.35 * med_diag;

    for ord in orderings {
        let t_sym0 = Instant::now();
        let sym = match FaerSymbolic::analyze(a, ord) {
            Ok(s) => s,
            Err(e) => {
                println!("  [{}] symbolic FAILED: {e}", ord.as_str());
                continue;
            }
        };
        let sym_ms = t_sym0.elapsed().as_secs_f64() * 1e3;
        let st = sym.stats;
        let est = sym.memory_estimate(par);

        println!(
            "  Ordering: {:<20} | idx={} | supernodal={} ({} sn) | nodes={} ({:.2}x comp)",
            ord.as_str(),
            st.index_mode.as_str(),
            st.is_supernodal,
            st.n_supernodes,
            st.compressed_nodes,
            n as f64 / st.compressed_nodes.max(1) as f64,
        );
        println!(
            "    Symbolic: {:.1} ms | nnz(L) = {} ({:.2}x fill) | est factor={:.2} MiB + scratch={:.2} MiB = {:.2} MiB",
            sym_ms,
            st.nnz_factor,
            st.nnz_factor as f64 / st.nnz_a_lower as f64,
            mib(est.factor_values_bytes),
            mib(est.numeric_scratch_bytes),
            mib(est.factor_plus_workspace_bytes),
        );

        if let Err(budget_err) = est.check_budget("SPIKE", budget_bytes) {
            println!("    Numeric: SKIPPED by MemoryBudgetGuard ({budget_err})");
            continue;
        }

        // Measure counting-allocator peak strictly across numeric factorization (factor + workspace).
        let base_live = reset_peak_to_live();
        let t_fac0 = Instant::now();
        let fac_res = FaerSpdCholesky::factorize(sym, a, par, budget_bytes);
        let fac_ms = t_fac0.elapsed().as_secs_f64() * 1e3;
        let actual_peak = peak_delta_since(base_live);
        let err_pct = if est.factor_plus_workspace_bytes > 0 {
            100.0 * (actual_peak as f64 - est.factor_plus_workspace_bytes as f64)
                / est.factor_plus_workspace_bytes as f64
        } else {
            0.0
        };

        let fac = match fac_res {
            Ok(f) => f,
            Err(e) => {
                println!(
                    "    Numeric: FAILED in {:.1} ms ({}) | alloc peak={:.2} MiB",
                    fac_ms,
                    e,
                    mib(actual_peak)
                );
                continue;
            }
        };

        // Benchmark 7-RHS vs 8-RHS FBS (3 timed runs each after 1 warmup).
        let mut buf7 = fac.solve_scratch_buffer(7);
        let mut x7 = rhs7.clone();
        fac.solve_in_place_with_buffer(x7.as_mut(), &mut buf7);
        let berr7 = backward_error(a, a_norm, x7.as_ref(), rhs7.as_ref());

        let n_reps = if n <= 50_000 { 5 } else { 3 };
        let t7 = Instant::now();
        for _ in 0..n_reps {
            x7.clone_from(&rhs7);
            fac.solve_in_place_with_buffer(x7.as_mut(), &mut buf7);
        }
        let fbs7_ms = t7.elapsed().as_secs_f64() * 1e3 / n_reps as f64;

        let mut buf8 = fac.solve_scratch_buffer(8);
        let mut x8 = rhs8.clone();
        fac.solve_in_place_with_buffer(x8.as_mut(), &mut buf8);
        let berr8 = backward_error(a, a_norm, x8.as_ref(), rhs8.as_ref());

        let t8 = Instant::now();
        for _ in 0..n_reps {
            x8.clone_from(&rhs8);
            fac.solve_in_place_with_buffer(x8.as_mut(), &mut buf8);
        }
        let fbs8_ms = t8.elapsed().as_secs_f64() * 1e3 / n_reps as f64;

        println!(
            "    Numeric:  {:.1} ms | alloc peak={:.2} MiB (vs est {:.2} MiB, diff {:+.1}%)",
            fac_ms,
            mib(actual_peak),
            mib(est.factor_plus_workspace_bytes),
            err_pct,
        );
        println!(
            "    FBS 7-RHS: {:.2} ms ({:.3} ms/col, err={:.2e}) | FBS 8-RHS: {:.2} ms ({:.3} ms/col, err={:.2e}) | 8/7 ratio={:.3}",
            fbs7_ms,
            fbs7_ms / 7.0,
            berr7,
            fbs8_ms,
            fbs8_ms / 8.0,
            berr8,
            (fbs8_ms / 8.0) / (fbs7_ms / 7.0).max(1e-12),
        );

        // Drop factor before optional shifted-indefinite probe so peak memory stays bounded.
        drop(fac);

        if run_indefinite_probe && ord == OrderingKind::Amd {
            let a_shifted = a.shifted_diagonal_mass(&mass_diag, interior_sigma);
            let sym_sh = FaerSymbolic::analyze(&a_shifted, ord).unwrap();
            let spd_rejected =
                FaerSpdCholesky::factorize(sym_sh, &a_shifted, par, budget_bytes).is_err();
            let sym_sh2 = FaerSymbolic::analyze(&a_shifted, ord).unwrap();
            let probe = probe_faer_indefinite(&sym_sh2, &a_shifted, rhs7.as_ref(), par);
            println!(
                "    Interior shift probe (sigma={:.3e}): SpdFactor rejected={} | faer ldlt(signs=None) ok={} err={:?} | intranode_lblt err={:.2e} nan={}",
                interior_sigma,
                spd_rejected,
                probe.ldlt_ok,
                probe.ldlt_rel_residual.map(|v| format!("{v:.2e}")),
                probe.intranode_lblt_rel_residual,
                probe.intranode_lblt_has_nan,
            );
        }
    }
}

/// Verify ground-truth Sylvester inertia via dense `faer` eigendecomposition vs.
/// `faer` sparse Cholesky / regularized LDLT / intranode LBLT on a small shifted matrix.
fn run_dense_inertia_sanity_check() {
    println!("\n======================================================================");
    println!("DENSE GROUND-TRUTH INERTIA SANITY CHECK (3D 4x4x4 brick, n=192)");
    println!("======================================================================");
    let a = generate_synthetic_3d_solid(4, 4, 4);
    let n = a.nrows;
    let mass_diag = vec![1.0f64; n];

    // Convert to dense Mat to compute exact eigenvalues as ground-truth inertia.
    let mut dense = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for idx in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            let i = a.row_idx[idx] as usize;
            let v = a.values[idx];
            dense[(i, j)] = v;
            dense[(j, i)] = v;
        }
    }
    let eig = dense
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("dense eigen");
    let evals = eig.S().column_vector();
    let lam_min = evals[0];
    let lam_10 = evals[10];
    let sigma_below = lam_min - 1.0;
    let sigma_interior = 0.5 * (evals[9] + evals[10]);

    let neg_below = (0..n).filter(|&i| evals[i] < sigma_below).count();
    let neg_interior = (0..n).filter(|&i| evals[i] < sigma_interior).count();
    println!(
        "  lambda_min={:.4}, lambda_10={:.4} | exact neg(sigma_below)={} | exact neg(sigma_interior)={}",
        lam_min, lam_10, neg_below, neg_interior
    );

    let rhs = Mat::from_fn(n, 7, |r, c| ((r * 7 + c * 11 + 1) as f64).cos());

    // Below-spectrum shift -> SpdFactor succeeds (certifies nu = 0).
    let a_below = a.shifted_diagonal_mass(&mass_diag, sigma_below);
    let sym_b = FaerSymbolic::analyze(&a_below, OrderingKind::Amd).unwrap();
    let spd_b = FaerSpdCholesky::factorize(sym_b, &a_below, Par::Seq, None);
    println!(
        "  sigma_below={:.4}: SpdFactor ok={} (certifies nu=0 == exact {})",
        sigma_below,
        spd_b.is_ok(),
        neg_below
    );

    // Interior shift -> SpdFactor rejects; probe faer ldlt & intranode_lblt.
    let a_int = a.shifted_diagonal_mass(&mass_diag, sigma_interior);
    let sym_i = FaerSymbolic::analyze(&a_int, OrderingKind::Amd).unwrap();
    let spd_i = FaerSpdCholesky::factorize(sym_i, &a_int, Par::Seq, None);
    let sym_i2 = FaerSymbolic::analyze(&a_int, OrderingKind::Amd).unwrap();
    let probe = probe_faer_indefinite(&sym_i2, &a_int, rhs.as_ref(), Par::Seq);
    println!(
        "  sigma_interior={:.4} (true neg={}): SpdFactor rejected={} | faer ldlt ok={} err={:?} | intranode_lblt err={:.2e} nan={} (note: no public inertia API)",
        sigma_interior,
        neg_interior,
        spd_i.is_err(),
        probe.ldlt_ok,
        probe.ldlt_rel_residual.map(|v| format!("{v:.2e}")),
        probe.intranode_lblt_rel_residual,
        probe.intranode_lblt_has_nan,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut budget_mib: Option<usize> = Some(4096);
    let mut matrix_paths: Vec<String> = Vec::new();
    let mut run_synthetic = false;
    let mut skip_indefinite = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("--threads <usize>");
            }
            "--budget-mib" => {
                i += 1;
                let v: usize = args[i].parse().expect("--budget-mib <usize>");
                budget_mib = if v == 0 { None } else { Some(v) };
            }
            "--synthetic" => {
                run_synthetic = true;
            }
            "--no-indefinite" => {
                skip_indefinite = true;
            }
            path => {
                matrix_paths.push(path.to_string());
            }
        }
        i += 1;
    }

    let budget_bytes = budget_mib.map(|m| m * 1024 * 1024);

    if matrix_paths.is_empty() && !run_synthetic {
        run_synthetic = true;
    }

    println!("Phase 0 Go/No-Go SuiteSparse/faer Backend Spike");
    println!(
        "  faer=0.24.4 | metis_enabled={} | threads={} | budget={:?} MiB",
        cfg!(feature = "metis"),
        threads,
        budget_mib
    );

    run_dense_inertia_sanity_check();

    if run_synthetic {
        let solid_small = generate_synthetic_3d_solid(12, 12, 12);
        benchmark_matrix(
            "synthetic-3d-solid-12x12x12 (3 DOF/node)",
            &solid_small,
            threads,
            budget_bytes,
            !skip_indefinite,
        );

        let solid_med = generate_synthetic_3d_solid(22, 22, 22);
        benchmark_matrix(
            "synthetic-3d-solid-22x22x22 (3 DOF/node)",
            &solid_med,
            threads,
            budget_bytes,
            !skip_indefinite,
        );

        let shell_med = generate_synthetic_shell(90, 90);
        benchmark_matrix(
            "synthetic-shell-90x90 (6 DOF/node)",
            &shell_med,
            threads,
            budget_bytes,
            !skip_indefinite,
        );
    }

    for mp in &matrix_paths {
        let path = Path::new(mp);
        let t0 = Instant::now();
        match load_matrix_file(path) {
            Ok(mat) => {
                println!(
                    "\nLoaded {} in {:.2}s (n={}, nnz_lower={})",
                    mp,
                    t0.elapsed().as_secs_f64(),
                    mat.nrows,
                    mat.nnz_lower()
                );
                benchmark_matrix(mp, &mat, threads, budget_bytes, !skip_indefinite);
            }
            Err(e) => {
                eprintln!("Failed to load {mp}: {e}");
            }
        }
    }
}
