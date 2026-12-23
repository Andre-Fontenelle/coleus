//! Prototype: sweep `E` and `G` of one `MAT1` with a reduced basis. See `docs/reduced_basis_sweep.md`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use faer::{Mat, Par};
use nastran_core::{Model, NastranError, SolveConfig};
use nastran_sol103::sweep::{MaterialSweep, Scale, SweepModes, grouped_mac, track_modes};
use nastran_sol103::viewer::{RetainedModel, SECTION_NAMES, TYPE_NAMES, ViewerHandle, ViewerSource};

const USAGE: &str = "Usage: material-sweep <deck.bdf> --mid <id> [--min 0.1] [--max 10] [--grid 9]\n\
  [--modes <EIGRL ND>] [--extra 5] [--tol 1e-3] [--check 0] [--threads <n>] [--csv <path>]\n\
  [--out <folder>]\n\
  Multiplies E and G independently by <grid> x <grid> log-spaced factors from min to max.\n\
  --tol    largest estimated relative frequency error of a reduced point\n\
  --check  also solve this many points off the grid fully, and compare\n\
  --out    save the tracked modes and their shapes, for `python -m nastran_viewer <folder>`";

struct Args {
    deck: PathBuf,
    mid: u32,
    min: f64,
    max: f64,
    grid: usize,
    modes: Option<usize>,
    extra: usize,
    tol: f64,
    check: usize,
    threads: Option<usize>,
    csv: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        deck: argv.first().filter(|s| !s.starts_with('-')).ok_or("no deck given")?.into(),
        mid: 0,
        min: 0.1,
        max: 10.0,
        grid: 9,
        modes: None,
        extra: 5,
        tol: 1e-3,
        check: 0,
        threads: None,
        csv: None,
        out: None,
    };
    fn num<T: std::str::FromStr>(k: &str, v: &str) -> Result<T, String> {
        v.parse().map_err(|_| format!("bad value for {k}: {v}"))
    }
    for pair in argv[1..].chunks(2) {
        let [k, v] = pair else { return Err(format!("{} needs a value", pair[0])) };
        match k.as_str() {
            "--mid" => a.mid = num(k, v)?,
            "--min" => a.min = num(k, v)?,
            "--max" => a.max = num(k, v)?,
            "--grid" => a.grid = num(k, v)?,
            "--modes" => a.modes = Some(num(k, v)?),
            "--extra" => a.extra = num(k, v)?,
            "--tol" => a.tol = num(k, v)?,
            "--check" => a.check = num(k, v)?,
            "--threads" => a.threads = Some(num(k, v)?),
            "--csv" => a.csv = Some(v.into()),
            "--out" => a.out = Some(v.into()),
            _ => return Err(format!("unknown argument: {k}")),
        }
    }
    if a.mid == 0 {
        return Err("--mid is required".into());
    }
    if !(a.min > 0.0 && a.max > a.min) || a.grid < 2 {
        return Err("need 0 < min < max and grid >= 2".into());
    }
    Ok(a)
}

/// Basis growth steps at one point before a full solve is used.
const MAX_STEPS: usize = 8;

/// Base-`b` radical inverse: well spread points in (0, 1) that never land on the grid.
fn halton(mut i: usize, b: usize) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= b as f64;
        r += f * (i % b) as f64;
        i /= b;
    }
    r
}

fn csv_row(csv: &mut String, kind: &str, at: Scale, secs: f64, m: &SweepModes) {
    let _ = write!(csv, "{kind},{:.6},{:.6},{secs:.3},{:.3e}", at.e, at.g, 0.5 * m.max_error());
    for f in m.frequencies_hz() {
        let _ = write!(csv, ",{f:.9}");
    }
    csv.push('\n');
}

/// Shapes less alike than this are never taken for the same mode.
const MIN_MAC: f64 = 0.3;

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out + "\""
}

fn json_list<T>(items: impl IntoIterator<Item = T>, text: impl Fn(T) -> String) -> String {
    format!("[{}]", items.into_iter().map(text).collect::<Vec<_>>().join(","))
}

/// Write the folder that `nastran_viewer.show_sweep` reads:
///
/// - `mesh.bin`: the display mesh (`ViewerData::pack`);
/// - `basis.f32`: grid translations of each basis shape, `n_basis x 3 n_grids`;
/// - `coefficients.f64`: shapes in terms of the basis, `n_points x n_modes x n_basis`;
/// - `sweep.json`: everything else. Points are ordered by E, then G. `mac_e` and `mac_g` compare
///   each mode with the same track at the next E or G; null if it has none there.
fn save(
    dir: &Path,
    a: &Args,
    model: &Model,
    sweep: &MaterialSweep,
    scales: &[f64],
    points: &[(SweepModes, bool)],
    config: &SolveConfig,
) -> Result<(), NastranError> {
    let n = scales.len();
    let source = ViewerSource::new(RetainedModel::Model(Arc::new(model.clone())), config);
    let mesh = ViewerHandle::new(source, model.params.clone()).data()?;

    let mut pairs = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for (next, there) in [(i + 1, (i + 1) * n + j), (j + 1, i * n + j + 1)] {
                if next < n {
                    let here = i * n + j;
                    pairs.push((here, there, sweep.overlap(&points[here].0, &points[there].0)));
                }
            }
        }
    }
    let eigenvalues: Vec<Vec<f64>> = points.iter().map(|(m, _)| m.eigenvalues.clone()).collect();
    let tracks = track_modes(&eigenvalues, &pairs, MIN_MAC);
    let mut mac = vec![[const { Vec::new() }; 2]; points.len()];
    for (p, m) in mac.iter_mut().enumerate() {
        *m = [vec![None; tracks[p].len()], vec![None; tracks[p].len()]];
    }
    for (p, q, overlap) in &pairs {
        let likeness = grouped_mac(&eigenvalues[*p], &eigenvalues[*q], overlap);
        for (i, t) in tracks[*p].iter().enumerate() {
            if let Some(j) = tracks[*q].iter().position(|u| u == t) {
                mac[*p][usize::from(*q == p + 1)][i] = Some(likeness[(i, j)]);
            }
        }
    }

    let (n_basis, n_modes) = (sweep.basis_size(), points.iter().map(|(m, _)| m.eigenvalues.len()).max().unwrap_or(0));
    let mut json = format!(
        "{{\"version\":1,\"title\":{},\"deck\":{},\"mid\":{},\"n_basis\":{n_basis},\"n_modes\":{n_modes},\n",
        json_str(&model.title),
        json_str(&a.deck.file_name().unwrap_or_default().to_string_lossy()),
        a.mid,
    );
    let _ = writeln!(json, "\"types\":{},", json_list(TYPE_NAMES, json_str));
    let _ = writeln!(json, "\"sections\":{},", json_list(SECTION_NAMES, json_str));
    let _ = writeln!(json, "\"properties\":{},", json_list(&mesh.props, |p| format!("[{},{}]", json_str(p.card), p.pid)));
    let _ = writeln!(json, "\"scales\":{},\n\"points\":[", json_list(scales, |s| s.to_string()));
    let mut coefficients: Vec<u8> = Vec::new();
    for (p, (m, full)) in points.iter().enumerate() {
        let top = m.eigenvalues.last().copied().unwrap_or(0.0);
        let optional = |v: &Option<f64>| v.map_or("null".into(), |v| format!("{v:.4}"));
        let _ = writeln!(
            json,
            "{{\"full\":{full},\"certified\":{},\"frequencies\":{},\"rigid\":{},\"error\":{},\"track\":{},\"mac_e\":{},\"mac_g\":{}}}{}",
            m.certified,
            json_list(m.frequencies_hz(), |f| f.to_string()),
            json_list(&m.eigenvalues, |l| (*l <= 1e-8 * top).to_string()),
            json_list(&m.error, |e| format!("{:.3e}", 0.5 * e)),
            json_list(&tracks[p], |t| t.to_string()),
            json_list(&mac[p][0], optional),
            json_list(&mac[p][1], optional),
            if p + 1 < points.len() { "," } else { "]}" },
        );
        for j in 0..n_modes {
            for i in 0..n_basis {
                let known = j < m.q.ncols() && i < m.q.nrows();
                coefficients.extend_from_slice(&(if known { m.q[(i, j)] } else { 0.0 }).to_le_bytes());
            }
        }
    }
    let basis: Vec<u8> = sweep.basis_translations().iter().flat_map(|x| x.to_le_bytes()).collect();
    let failed = |e: std::io::Error| NastranError::fatal_2101("SWEEP", format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(failed)?;
    for (name, data) in [
        ("mesh.bin", &mesh.pack()),
        ("basis.f32", &basis),
        ("coefficients.f64", &coefficients),
        ("sweep.json", &json.into_bytes()),
    ] {
        std::fs::write(dir.join(name), data).map_err(failed)?;
    }
    Ok(())
}

fn run(a: &Args, par: Par, config: &SolveConfig) -> Result<(), NastranError> {
    let model = nastran_bdf::parse_bdf_file_single(&a.deck)?;
    let n_modes = a.modes.or(model.eigrl.nd).unwrap_or(10);
    let scale = |t: f64| a.min * (a.max / a.min).powf(t);
    let last = a.grid - 1;
    let mut csv = String::from("kind,e_scale,g_scale,seconds,est_rel_freq_error");
    for i in 1..=n_modes {
        let _ = write!(csv, ",f{i}_hz");
    }
    csv.push('\n');

    let start = Instant::now();
    let (mut sweep, base) = MaterialSweep::new(&model, a.mid, n_modes, a.extra, config, par)?;
    let mut uncertified = usize::from(!base.certified);
    csv_row(&mut csv, "anchor", Scale { e: 1.0, g: 1.0 }, start.elapsed().as_secs_f64(), &base);
    println!("{} DOFs, {n_modes} modes (+{} extra per anchor)", sweep.n_dofs(), a.extra);

    // Corners first, so that every later point lies inside the range the basis has seen.
    let is_corner = |i: usize, j: usize| (i == 0 || i == last) && (j == 0 || j == last);
    let mut points: Vec<(usize, usize)> = (0..a.grid).flat_map(|i| (0..a.grid).map(move |j| (i, j))).collect();
    points.sort_by_key(|&(i, j)| !is_corner(i, j));

    let mut found: Vec<Option<(SweepModes, bool)>> = (0..a.grid * a.grid).map(|_| None).collect();
    let mut keep = |i: usize, j: usize, mut m: SweepModes, full: bool| {
        m.phi_a = Mat::zeros(0, 0); // `q` says the same in far less memory
        found[i * a.grid + j] = Some((m, full));
    };
    let (mut n_reduced, mut n_grown, mut t_reduced, mut worst) = (0usize, 0usize, 0.0f64, 0.0f64);
    for (i, j) in points {
        let at = Scale { e: scale(i as f64 / last as f64), g: scale(j as f64 / last as f64) };
        if !is_corner(i, j) {
            let t = Instant::now();
            // The frequency has half the relative error of the eigenvalue.
            let (m, steps) = sweep.reduced_to_tol(at, 2.0 * a.tol, MAX_STEPS)?;
            let secs = t.elapsed().as_secs_f64();
            t_reduced += secs;
            n_reduced += 1;
            n_grown += usize::from(steps > 0);
            let est = 0.5 * m.max_error();
            if est <= a.tol && m.eigenvalues.len() == n_modes {
                worst = worst.max(est);
                csv_row(&mut csv, "reduced", at, secs, &m);
                keep(i, j, m, false);
                continue;
            }
            println!("  E x{:<7.4} G x{:<7.4} estimated error {est:.1e} > tolerance: full solve", at.e, at.g);
        }
        let t = Instant::now();
        let m = sweep.add_anchor(at)?;
        uncertified += usize::from(!m.certified);
        csv_row(&mut csv, "anchor", at, t.elapsed().as_secs_f64(), &m);
        keep(i, j, m, true);
    }
    let total = start.elapsed().as_secs_f64();
    println!(
        "{} points in {total:.1} s: {} full solves, basis of {} shapes, {:.2} s per reduced solve",
        a.grid * a.grid,
        sweep.n_anchors(),
        sweep.basis_size(),
        t_reduced / n_reduced.max(1) as f64
    );
    println!("the basis had to grow at {n_grown} of {n_reduced} reduced points");
    println!("largest estimated frequency error of a reduced point: {worst:.1e}");
    if uncertified > 0 {
        println!("WARNING: {uncertified} full solves have no Sturm certificate; they may miss modes");
    }

    if let Some(dir) = &a.out {
        let t = Instant::now();
        let points: Vec<_> = found.into_iter().map(|m| m.expect("every grid point was solved")).collect();
        let scales: Vec<f64> = (0..a.grid).map(|i| scale(i as f64 / last as f64)).collect();
        save(dir, a, &model, &sweep, &scales, &points, config)?;
        println!("saved {} in {:.1} s", dir.display(), t.elapsed().as_secs_f64());
    }

    if a.check > 0 {
        println!("\nHeld-out points, reduced against full:");
        println!("  E x      G x      max |df/f|  estimate   lowest shape cosine  reduced s  full s");
        let (mut max_err, mut t_full) = (0.0f64, 0.0f64);
        for i in 1..=a.check {
            let at = Scale { e: scale(halton(i, 2)), g: scale(halton(i, 3)) };
            let t = Instant::now();
            let red = sweep.reduced(at)?;
            let secs_red = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let full = sweep.full(at)?;
            let secs_full = t.elapsed().as_secs_f64();
            t_full += secs_full;
            let (fr, ff) = (red.frequencies_hz(), full.frequencies_hz());
            let err = fr.iter().zip(&ff).map(|(r, f)| (r / f - 1.0).abs()).fold(0.0, f64::max);
            max_err = max_err.max(err);
            // The last mode may have its partner just above the list.
            let cos = sweep.shape_agreement(&full, &red, 1e-2);
            let low = cos.iter().fold(1.0f64, |a, &b| a.min(b));
            println!(
                "  {:<8.4} {:<8.4} {err:<11.2e} {:<10.1e} {low:<20.8} {secs_red:<10.2} {secs_full:.2}{}",
                at.e,
                at.g,
                0.5 * red.max_error(),
                if fr.len() != ff.len() || !full.certified { "  NOT COMPARABLE (missing or uncertified modes)" } else { "" }
            );
            csv_row(&mut csv, "check_reduced", at, secs_red, &red);
            csv_row(&mut csv, "check_full", at, secs_full, &full);
        }
        let per_full = t_full / a.check as f64;
        println!("largest frequency error: {max_err:.2e}");
        println!(
            "all {} grid points by full solves: about {:.0} s; this sweep: {total:.0} s ({:.1}x faster)",
            a.grid * a.grid,
            per_full * (a.grid * a.grid) as f64,
            per_full * (a.grid * a.grid) as f64 / total
        );
    }
    if let Some(p) = &a.csv {
        std::fs::write(p, csv).map_err(|e| NastranError::fatal_2101("SWEEP", format!("{}: {e}", p.display())))?;
    }
    Ok(())
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}\n{USAGE}");
        std::process::exit(2);
    });
    let config = SolveConfig { num_threads: args.threads, ..SolveConfig::default() };
    let n = args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    let par = if n == 1 { Par::Seq } else { Par::rayon(n) };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("thread pool");
    if let Err(e) = pool.install(|| run(&args, par, &config)) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
