//! Copies `web/vendor` to `OUT_DIR`, from where maturin places it inside the `nastran_viewer`
//! package (see `include` in `pyproject.toml`). The repository keeps a single copy this way.

use std::path::Path;
use std::{env, fs};

fn main() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../web/vendor");
    println!("cargo::rerun-if-changed={}", src.display());
    let dst = Path::new(&env::var("OUT_DIR").expect("set by cargo")).join("vendor");
    fs::create_dir_all(&dst).expect("create vendor directory");
    for entry in fs::read_dir(&src).unwrap_or_else(|e| panic!("{}: {e}", src.display())) {
        let path = entry.expect("read vendor directory").path();
        fs::copy(&path, dst.join(path.file_name().expect("file name"))).expect("copy vendor file");
    }
}
