fn main() {
    println!("cargo:rerun-if-env-changed=MUMPS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=MUMPS_FORTRAN_RUNTIME");

    #[cfg(feature = "system-mumps")]
    {
        if let Ok(dir) = std::env::var("MUMPS_LIB_DIR") {
            println!("cargo:rustc-link-search=native={dir}");
        }
        // Sequential MUMPS (`libseq`, zero OpenMP). Dense front BLAS calls resolve
        // against `src/blas_shim.rs` (faer SIMD kernels sharing rayon).
        println!("cargo:rustc-link-lib=dmumps");
        println!("cargo:rustc-link-lib=mumps_common");
        println!("cargo:rustc-link-lib=pord");
        println!("cargo:rustc-link-lib=mpiseq");

        if let Ok(rt) = std::env::var("MUMPS_FORTRAN_RUNTIME") {
            for lib in rt.split(',').filter(|s| !s.trim().is_empty()) {
                println!("cargo:rustc-link-lib={}", lib.trim());
            }
        } else if cfg!(target_os = "windows") {
            // MinGW-w64 DLL or Intel ifx runtime on Windows MSVC host
            println!("cargo:rustc-link-lib=gfortran");
        } else {
            println!("cargo:rustc-link-lib=gfortran");
        }
    }
}
