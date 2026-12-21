//! Standalone NASTRAN SOL 103 CLI composing `nastran-bdf` and `nastran-sol103`.

use std::path::PathBuf;

use nastran_core::{CancellationToken, SolveConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: nastran-cli <deck.bdf> [--plugin <path>] [--dense-threshold <n>]");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let mut cfg = SolveConfig::default();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--plugin" if i + 1 < args.len() => {
                cfg.indefinite_plugin_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--dense-threshold" if i + 1 < args.len() => {
                cfg.dense_threshold = args[i + 1].parse().unwrap_or(500);
                i += 2;
            }
            _ => i += 1,
        }
    }

    match nastran_bdf::parse_bdf_file(&path)
        .and_then(|deck| nastran_sol103::run_sol103_deck(&deck, &cfg, &CancellationToken::new()))
    {
        Ok(subcases) => {
            for sc in &subcases {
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
        }
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
