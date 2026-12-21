//! Standalone NASTRAN SOL 103 CLI composing `nastran-bdf` and `nastran-sol103`.

use std::path::PathBuf;

use nastran_core::{CancellationToken, SolveConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: nastran-cli <deck.bdf>");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    match nastran_bdf::parse_bdf_file(&path)
        .and_then(|model| nastran_sol103::run_sol103(&model, &SolveConfig::default(), &CancellationToken::new()))
    {
        Ok(res) => {
            println!(
                "Solved {} modes (sturm={})",
                res.n_modes,
                res.sturm_status.as_str()
            );
        }
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
