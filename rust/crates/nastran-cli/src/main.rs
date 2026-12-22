//! Standalone NASTRAN SOL 103 CLI composing `nastran-bdf` and `nastran-sol103`.

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use nastran_core::{CancellationToken, ProgressEvent, SolveConfig};
use nastran_sol103::output::{flatbin, npy, op2, write_f06};

const USAGE: &str = "Usage: nastran-cli <deck.bdf> [--plugin <path>] [--dense-threshold <n>] \
[--threads <n>] [--f06 <path>] [--op2 <path>] [--npy <dir>] [--bin <path>] [--progress]\n\
  --f06/--bin/--npy write one file (or directory) per subcase: a `_sc<ID>` suffix is added\n\
  when the deck has more than one subcase. --op2 writes all subcases to one file.";

fn suffixed(path: &std::path::Path, sc: u32, multi: bool) -> PathBuf {
    if !multi {
        return path.to_path_buf();
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let name = match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => format!("{stem}_sc{sc}.{ext}"),
        None => format!("{stem}_sc{sc}"),
    };
    path.with_file_name(name)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let mut cfg = SolveConfig::default();
    let (mut f06, mut op2_path, mut npy_dir, mut bin) = (None, None, None, None);
    let mut show_progress = false;
    let mut i = 2usize;
    while i < args.len() {
        let next = args.get(i + 1).cloned();
        match (args[i].as_str(), next) {
            ("--plugin", Some(v)) => cfg.indefinite_plugin_path = Some(v),
            ("--dense-threshold", Some(v)) => cfg.dense_threshold = v.parse().unwrap_or(500),
            ("--threads", Some(v)) => cfg.num_threads = v.parse().ok(),
            ("--f06", Some(v)) => f06 = Some(PathBuf::from(v)),
            ("--op2", Some(v)) => op2_path = Some(PathBuf::from(v)),
            ("--npy", Some(v)) => npy_dir = Some(PathBuf::from(v)),
            ("--bin", Some(v)) => bin = Some(PathBuf::from(v)),
            ("--progress", _) => {
                show_progress = true;
                i += 1;
                continue;
            }
            (other, _) => {
                eprintln!("unknown or incomplete argument: {other}\n{USAGE}");
                std::process::exit(2);
            }
        }
        i += 2;
    }

    let progress = |ev: ProgressEvent| {
        if show_progress {
            eprintln!("[{:5.1}%] step {:2} {:<10} {}", 100.0 * ev.fraction, ev.step, ev.phase, ev.detail);
        }
    };
    // Print each distinct warning once. Parser warnings come first, so that they are visible
    // even when the solve fails.
    let mut shown: Vec<String> = Vec::new();
    let mut warn = |msgs: &[String]| {
        for m in msgs {
            if !shown.contains(m) {
                eprintln!("USER WARNING MESSAGE: {m}");
                shown.push(m.clone());
            }
        }
    };
    let subcases = match nastran_bdf::parse_bdf_file(&path).and_then(|deck| {
        warn(&deck.parse_warnings);
        nastran_sol103::run_sol103_deck_with_progress(&deck, &cfg, &CancellationToken::new(), &progress)
    }) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    };

    for sc in &subcases {
        warn(&sc.result.warnings);
        println!(
            "SUBCASE {} ({}): {} modes | sturm={} | ema_reused={} | psi_grdpnt={}",
            sc.subcase_id,
            sc.label,
            sc.result.n_modes,
            sc.result.sturm_status.as_str(),
            sc.ema_reused,
            sc.psi_transformed_grdpnt
        );
    }

    let multi = subcases.len() > 1;
    let run = || -> std::io::Result<()> {
        for sc in &subcases {
            if let Some(p) = &f06 {
                write_f06(&sc.result, &mut BufWriter::new(File::create(suffixed(p, sc.subcase_id, multi))?))?;
            }
            if let Some(p) = &bin {
                flatbin::write_flat_binary(
                    &sc.result,
                    &mut BufWriter::new(File::create(suffixed(p, sc.subcase_id, multi))?),
                )?;
            }
            if let Some(d) = &npy_dir {
                npy::write_npy_dir(&sc.result, &suffixed(d, sc.subcase_id, multi))?;
            }
        }
        if let Some(p) = &op2_path {
            let pairs: Vec<(u32, &nastran_sol103::Sol103Result)> =
                subcases.iter().map(|s| (s.subcase_id, &s.result)).collect();
            op2::write_op2(&pairs, op2::today_utc(), File::create(p)?)?;
        }
        Ok(())
    };
    if let Err(e) = run() {
        eprintln!("output error: {e}");
        std::process::exit(1);
    }
}
