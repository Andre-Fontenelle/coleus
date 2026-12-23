//! Phase 5 large-model benchmark (RUST_SOL103_IMPLEMENTATION_PLAN.md §5, Phase 5).
//!
//! Generates a thin-walled `CQUAD4` cylinder or a `CHEXA8` / `CTETRA10` solid block of a
//! requested size and runs it through the **full** 12-step `run_sol103` pipeline (EMG/EMA,
//! GPWG, MCE, GPSP, SMP, RBMG, multi-shift Lanczos, MODERS, SDR1/SDR2, OFP). A counting
//! global allocator reports the peak live heap bytes overall and per DMAP step; OS RSS is
//! not used (it is distorted by allocator arenas and macOS memory compression).
//!
//! ```text
//! phase5-bench shell --target-dof 250000 --modes 100 [--threads 8] [--budget-mib N]
//! phase5-bench solid --kind hexa8 --target-dof 250000 --modes 100
//! phase5-bench shell --nc 400 --nz 417 --modes 100        # explicit mesh
//! ```
//!
//! With `--budget-mib`, `MemoryBudgetGuard` rejects any factorization whose symbolic
//! estimate (`factor + workspace`) exceeds the budget before allocating it; the tool then
//! prints the estimate. `--budget-mib 1` is a cheap way to get the exact Step 7/8 factor
//! estimate of a model too large to factor on this machine.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::TAU;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use nastran_core::{
    CQuad4, CSolid, CancellationToken, Mat1, Model, NastranError, PShell, PSolid, ProgressEvent,
    ShellOrient, SolidKind, SolveConfig,
};
use nastran_sol103::run_sol103_with_progress;

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

struct CountingAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static STEP_PEAK: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn on_grow(delta: usize) {
    let live = LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
    PEAK.fetch_max(live, Ordering::Relaxed);
    STEP_PEAK.fetch_max(live, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            on_grow(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            on_grow(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                on_grow(new_size - layout.size());
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn mib(b: usize) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

// ---------------------------------------------------------------------------
// Mesh generators
// ---------------------------------------------------------------------------

fn steel() -> Mat1 {
    Mat1 { mid: 1, e: 2.1e11, nu: 0.3, rho: 7850.0, ..Default::default() }
}

/// Thin-walled circular cylinder (`CQUAD4`, 6 DOF/grid), radius `r`, length `len`,
/// wall thickness `t`; `nc` grids around, `nz` grid rings along; ring `z = 0` clamped.
/// Free DOFs = `6 * nc * (nz - 1)`.
fn gen_shell(nc: usize, nz: usize, r: f64, len: f64, t: f64) -> Model {
    let mut m = Model { title: format!("phase5 CQUAD4 cylinder {nc}x{nz}"), ..Model::default() };
    m.materials.insert(1, steel());
    m.pshells.insert(1, PShell::isotropic(1, 1, t));
    let gid = |i: usize, k: usize| (1 + i + k * nc) as u32;
    for k in 0..nz {
        let z = len * k as f64 / (nz - 1) as f64;
        for i in 0..nc {
            let th = TAU * i as f64 / nc as f64;
            m.grids.push(gid(i, k), [r * th.cos(), r * th.sin(), z], 0, 0, &[]);
        }
    }
    let mut eid = 1u32;
    for k in 0..nz - 1 {
        for i in 0..nc {
            let i1 = (i + 1) % nc;
            let g = [gid(i, k), gid(i1, k), gid(i1, k + 1), gid(i, k + 1)];
            m.cquad4s.push(CQuad4 { eid, pid: 1, g, orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() });
            eid += 1;
        }
    }
    for i in 0..nc {
        m.spcs.push((gid(i, 0), vec![1, 2, 3, 4, 5, 6]));
    }
    m
}

/// Solid block `lx * ly * lz` with `nx * ny * nz` corner-lattice grids, face `z = 0`
/// clamped. Hexa8: one element per cell. Tetra10: each cell split into 6 Kuhn tetrahedra
/// (conforming across cells) with mid-side grids. Rotations are removed with `PS = 456`.
fn gen_solid(kind: SolidKind, nx: usize, ny: usize, nz: usize, l: [f64; 3]) -> Model {
    let mut m = Model { title: format!("phase5 {kind:?} block {nx}x{ny}x{nz}"), ..Model::default() };
    m.materials.insert(1, steel());
    m.psolids.insert(1, PSolid { pid: 1, mid: 1, cordm: None });
    // Doubled lattice (for tetra10 mid-side nodes); grid ids assigned on first use.
    let (dx, dy, dz) = (2 * nx - 1, 2 * ny - 1, 2 * nz - 1);
    let mut ids = vec![0u32; dx * dy * dz];
    let mut next = 1u32;
    let mut node = |m: &mut Model, a: usize, b: usize, c: usize| -> u32 {
        let slot = &mut ids[(c * dy + b) * dx + a];
        if *slot == 0 {
            *slot = next;
            next += 1;
            let p = [
                l[0] * a as f64 / (dx - 1) as f64,
                l[1] * b as f64 / (dy - 1) as f64,
                l[2] * c as f64 / (dz - 1) as f64,
            ];
            m.grids.push(*slot, p, 0, 0, &[4, 5, 6]);
            if c == 0 {
                m.spcs.push((*slot, vec![1, 2, 3]));
            }
        }
        *slot
    };
    let mut eid = 1u32;
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let (a, b, c) = (2 * i, 2 * j, 2 * k);
                match kind {
                    SolidKind::Hexa8 => {
                        let n = [
                            node(&mut m, a, b, c),
                            node(&mut m, a + 2, b, c),
                            node(&mut m, a + 2, b + 2, c),
                            node(&mut m, a, b + 2, c),
                            node(&mut m, a, b, c + 2),
                            node(&mut m, a + 2, b, c + 2),
                            node(&mut m, a + 2, b + 2, c + 2),
                            node(&mut m, a, b + 2, c + 2),
                        ];
                        m.csolids.push(CSolid { eid, pid: 1, kind, nodes: n.to_vec() });
                        eid += 1;
                    }
                    SolidKind::Tetra10 => {
                        const PERMS: [[usize; 3]; 6] =
                            [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
                        for p in PERMS {
                            // Kuhn path 000 -> e_p0 -> e_p0+e_p1 -> 111 (doubled coords)
                            let mut v = [[a, b, c]; 4];
                            for s in 1..4 {
                                v[s] = v[s - 1];
                                v[s][p[s - 1]] += 2;
                            }
                            // Right-handed corner order (positive Jacobian).
                            let e = |q: usize| -> [f64; 3] {
                                [0, 1, 2].map(|d| v[q][d] as f64 - v[0][d] as f64)
                            };
                            let (e1, e2, e3) = (e(1), e(2), e(3));
                            let det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
                                - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
                                + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
                            if det < 0.0 {
                                v.swap(1, 2);
                            }
                            let mut n = Vec::with_capacity(10);
                            for q in v {
                                n.push(node(&mut m, q[0], q[1], q[2]));
                            }
                            for (x, y) in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)] {
                                let mid = [0, 1, 2].map(|d| (v[x][d] + v[y][d]) / 2);
                                n.push(node(&mut m, mid[0], mid[1], mid[2]));
                            }
                            m.csolids.push(CSolid { eid, pid: 1, kind, nodes: n });
                            eid += 1;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    m
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

struct StepRec {
    step: u8,
    phase: &'static str,
    t: f64,
    peak_since_prev: usize,
    live: usize,
}

fn arg<T: std::str::FromStr>(args: &[String], key: &str) -> Option<T> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad value for {key}")))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let what = args.get(1).map(String::as_str).unwrap_or("shell");
    let modes: usize = arg(&args, "--modes").unwrap_or(100);
    let threads: Option<usize> = arg(&args, "--threads");
    let budget: Option<usize> = arg::<usize>(&args, "--budget-mib").map(|b| b * 1024 * 1024);
    let target: Option<usize> = arg(&args, "--target-dof");
    let coupmass: i32 = arg(&args, "--coupmass").unwrap_or(-1);

    let t_gen = Instant::now();
    let mut model = match what {
        "shell" => {
            // Square elements on a cylinder r = 1, len = 2*pi*r (nc ~ nz).
            let (nc, nz) = match target {
                Some(n) => {
                    let s = ((n as f64) / 6.0).sqrt().round() as usize;
                    (s, s + 1)
                }
                None => (arg(&args, "--nc").unwrap_or(100), arg(&args, "--nz").unwrap_or(101)),
            };
            let t: f64 = arg(&args, "--t").unwrap_or(0.002);
            gen_shell(nc, nz, 1.0, TAU, t)
        }
        "plate" => {
            // Diagnostic: flat clamped square plate, rotated about x by --rot degrees.
            let n: usize = arg(&args, "--nc").unwrap_or(8);
            let rot: f64 = arg::<f64>(&args, "--rot").unwrap_or(0.0).to_radians();
            let mut m = gen_shell(n, n + 1, 1.0, 1.0, arg(&args, "--t").unwrap_or(0.002));
            for k in 0..m.grids.len() {
                let gid = m.grids.ids[k];
                let i = ((gid - 1) as usize) % n;
                let kk = ((gid - 1) as usize) / n;
                let (u, v) = (i as f64 / n as f64, kk as f64 / n as f64);
                m.grids.x[k] = u;
                m.grids.y[k] = v * rot.cos();
                m.grids.z[k] = v * rot.sin();
            }
            // open strip: drop the seam elements that wrap i = n-1 -> 0
            m.cquad4s.retain(|q| (q.g[1] - 1) as usize % n != 0);
            m
        }
        "solid" => {
            let kind = match arg::<String>(&args, "--kind").as_deref().unwrap_or("hexa8") {
                "hexa8" => SolidKind::Hexa8,
                "tetra10" => SolidKind::Tetra10,
                k => panic!("--kind must be hexa8|tetra10 (got {k})"),
            };
            // Block 1 x 1 x 4 (aspect 1:1:4) in corner-lattice cells.
            let (nx, ny, nz) = match target {
                Some(n) => {
                    // free DOFs ~ 3 * nodes; tetra10 has ~8x the nodes of the corner lattice.
                    let per_cell_nodes = if kind == SolidKind::Tetra10 { 8.0 } else { 1.0 };
                    let cells = n as f64 / (3.0 * per_cell_nodes);
                    let e = (cells / 4.0).cbrt();
                    let ex = e.round().max(2.0) as usize;
                    (ex + 1, ex + 1, 4 * ex + 1)
                }
                None => (
                    arg(&args, "--nx").unwrap_or(11),
                    arg(&args, "--ny").unwrap_or(11),
                    arg(&args, "--nz").unwrap_or(41),
                ),
            };
            gen_solid(kind, nx, ny, nz, [1.0, 1.0, 4.0])
        }
        _ => panic!("usage: phase5-bench shell|solid [--target-dof N] [--modes K] ..."),
    };
    model.eigrl.nd = Some(modes);
    model.params.coupmass = coupmass;
    if let Some(k6) = arg::<f64>(&args, "--k6rot") {
        model.params.k6rot = k6;
    }
    if args.iter().any(|a| a == "--no-autospc") {
        model.params.autospc = false;
    }
    if let Some(ms) = arg::<usize>(&args, "--maxset") {
        model.eigrl.maxset = ms;
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    let n_elem = model.cquad4s.len() + model.csolids.len();
    println!(
        "MODEL {} | grids={} elements={} g-DOFs={} | generated in {gen_s:.2}s | model heap={:.1} MiB",
        model.title,
        model.grids.len(),
        n_elem,
        model.n_g_dofs(),
        mib(LIVE.load(Ordering::SeqCst))
    );

    let mut config = SolveConfig { num_threads: threads, memory_budget_bytes: budget, ..SolveConfig::default() };
    if let Some(dt) = arg::<usize>(&args, "--dense-threshold") {
        config.dense_threshold = dt;
    }
    let recs: Mutex<Vec<StepRec>> = Mutex::new(Vec::new());
    let base_live = LIVE.load(Ordering::SeqCst);
    PEAK.store(base_live, Ordering::SeqCst);
    STEP_PEAK.store(base_live, Ordering::SeqCst);
    let t0 = Instant::now();
    let sink = |ev: ProgressEvent| {
        let live = LIVE.load(Ordering::SeqCst);
        let mut recs = recs.lock().unwrap();
        // Step 8 reports many times; the table has one row for it.
        if recs.last().is_none_or(|r| (r.step, r.phase) != (ev.step, ev.phase)) {
            recs.push(StepRec {
                step: ev.step,
                phase: ev.phase,
                t: t0.elapsed().as_secs_f64(),
                peak_since_prev: STEP_PEAK.swap(live, Ordering::SeqCst),
                live,
            });
        }
        eprintln!("  [{:>7.2}s] step {:>2} {:<10} {} live={:.0} MiB", t0.elapsed().as_secs_f64(), ev.step, ev.phase, ev.detail, mib(live));
    };
    let res = run_sol103_with_progress(&model, &config, &CancellationToken::new(), &sink);
    let total = t0.elapsed().as_secs_f64();
    let peak = PEAK.load(Ordering::SeqCst);

    // Per-step table: time spent and peak live heap *within* each step interval.
    let recs = recs.into_inner().unwrap();
    println!("\nSTEP  PHASE        seconds   peak-in-step MiB   live-at-end MiB");
    for w in recs.windows(2) {
        println!(
            "{:>4}  {:<10} {:>9.2}   {:>16.1}   {:>15.1}",
            w[0].step,
            w[0].phase,
            w[1].t - w[0].t,
            mib(w[1].peak_since_prev),
            mib(w[1].live)
        );
    }

    match res {
        Ok(r) => {
            let elastic: Vec<f64> =
                r.frequencies_hz.iter().zip(&r.is_rigid_body).filter(|(_, rb)| !**rb).map(|(f, _)| *f).collect();
            let max_res = r.residuals.iter().copied().fold(0.0f64, f64::max);
            println!(
                "\nRESULT ok n_a={} modes={} f1={:.5} Hz f_last={:.5} Hz status={} max_residual={:.2e} max_m_ortho_err={:.2e}",
                r.n_a_dofs,
                r.n_modes,
                elastic.first().copied().unwrap_or(f64::NAN),
                elastic.last().copied().unwrap_or(f64::NAN),
                r.sturm_status.as_str(),
                max_res,
                r.max_m_ortho_err
            );
            println!("  solver={} | {}", r.solver_used, r.sturm_detail);
            for w in r.warnings.iter().take(8) {
                println!("  warning: {}", w.chars().take(300).collect::<String>());
            }
            println!("  autospc_dofs={} eig[0..4]={:?}", r.autospc_dofs.len(), &r.eigenvalues[..r.eigenvalues.len().min(4)]);
            // Bitwise digests (FNV-1a over f64 bit patterns) to check that optimizations
            // leave results unchanged.
            let fnv = |vals: &mut dyn Iterator<Item = f64>| {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for v in vals {
                    for b in v.to_bits().to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x0100_0000_01b3);
                    }
                }
                h
            };
            let mut eids: Vec<&u32> = r.element_stresses.keys().collect();
            eids.sort();
            let mut feids: Vec<&u32> = r.element_forces.keys().collect();
            feids.sort();
            println!(
                "DIGEST eig={:016x} phi_g={:016x} stress={:016x} force={:016x} modal={:016x} q_g={:016x}",
                fnv(&mut r.eigenvalues.iter().copied()),
                fnv(&mut r.phi_g_col_major.iter().copied()),
                fnv(&mut eids.iter().flat_map(|e| r.element_stresses[e].iter().copied())),
                fnv(&mut feids.iter().flat_map(|e| r.element_forces[e].iter().copied())),
                fnv(&mut r
                    .participation_row_major
                    .iter()
                    .chain(&r.effective_mass_row_major)
                    .chain(&r.gen_mass)
                    .chain(&r.gen_stiff)
                    .copied()),
                fnv(&mut r.q_g_col_major.iter().copied()),
            );
            println!(
                "SUMMARY kind={what} n_a={} modes={} total_s={total:.2} peak_mib={:.1} model_mib={:.1} threads={}",
                r.n_a_dofs,
                r.n_modes,
                mib(peak),
                mib(base_live),
                threads.map(|t| t.to_string()).unwrap_or_else(|| "auto".into())
            );
        }
        Err(NastranError::MemoryBudgetExceeded { module, estimated_bytes, limit_bytes, detail }) => {
            println!(
                "\nRESULT budget-rejected module={module} estimate={:.1} MiB limit={:.1} MiB ({detail}) after {total:.2}s, peak so far={:.1} MiB",
                mib(estimated_bytes),
                mib(limit_bytes),
                mib(peak)
            );
        }
        Err(e) => {
            println!("\nRESULT error after {total:.2}s: {e}");
            std::process::exit(1);
        }
    }
}
