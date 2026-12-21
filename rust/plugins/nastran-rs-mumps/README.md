# Optional `nastran-rs-mumps` Dynamic `IndefiniteFactor` Plugin

This crate lives outside the core `rust/Cargo.toml` workspace so the main `nastran-solver2`
wheel remains 100% pure Rust + vendored Apache-2.0 C99 METIS with zero Fortran, zero CeCILL-C,
and zero LGPL linkage.

## Architecture
- Exports the versioned C-ABI v1 entrypoint `nastran_indef_plugin_v1` loaded on demand by
  `nastran_linalg::DynamicIndefinitePlugin::load` via `libloading`.
- When compiled with `--features system-mumps`:
  - Links sequential MUMPS (`libdmumps`, `libmumps_common`, `libpord`, `libmpiseq`) with zero OpenMP.
  - Exports `faer`-backed Fortran 77 BLAS symbols (`dgemm_`, `dsyrk_`, `dtrsm_`, `dgemv_`, ...)
    so MUMPS dense frontal kernels share `rayon` threads cleanly.
  - Supports MUMPS sequential Out-of-Core via `NASTRAN_MUMPS_OOC=1` (`ICNTL(22)=1`).
  - Sets `ICNTL(24)=1` and maps `INFOG(28) > 0` (any null/perturbed pivot) to `certified = 0`
    so Sturm certification downgrades to `UNCERTIFIED`.
- Wheel-content audit for MUMPS plugin wheels:
  ```bash
  python3 scripts/audit_wheel_licenses.py --allow-mumps-plugin dist/nastran_rs_mumps-*.whl
  ```
