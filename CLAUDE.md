# coleus

A NASTRAN-compatible normal modes (SOL 103) solver in Rust, with a Python package (`coleus`, on PyPI) and a browser viewer.
The package and GitHub repository are `coleus`.

User documentation, the result API and the supported cards are in `README.md`. Read the section you need, not the whole file.

## Layout

| Path | What it is |
|---|---|
| `rust/crates/nastran-core` | Model, DOF sets (USET), coordinate systems, rigid element expansion, errors |
| `rust/crates/nastran-bdf` | `.bdf` parser |
| `rust/crates/nastran-elements` | Element stiffness, mass and stress kernels |
| `rust/crates/nastran-linalg` | Sparse matrices, factorizations, dense and Lanczos eigensolvers |
| `rust/crates/nastran-sol103` | The 12-step pipeline (`lib.rs`), output writers, card editing, sweeps, data for the viewer |
| `rust/crates/nastran-py`, `nastran-cli` | Python extension `coleus._core`, and the command-line program |
| `rust/tools/phase5-bench` | Benchmark on generated large models |
| `python/coleus` | Python package; `viewer/` has a standard-library HTTP server and plain JavaScript in `static/` |
| `sol103_beam.py` | NumPy/SciPy reference solver, the oracle of the parity tests. Its only elements are `CBAR` and `CONM2` |
| `server.py`, `web/` | Older educational web app. Not the viewer, and not in the wheel |
| `tests/` | Python tests. Rust integration tests are in `rust/crates/*/tests` |
| `local_models/` | Untracked sample decks. `reference/` has third-party decks with MSC results: never commit them |

## Commands

Run from the repository root with `.venv` active.

```bash
# After any change to Rust code, before running Python
maturin develop --release

# Rust tests
cargo test --manifest-path rust/Cargo.toml --workspace --exclude nastran-py --all-features

# Python tests
python -m pytest -q --backend=both

# Show a model in the viewer
python -m coleus.viewer model.bdf
```

- Without `--backend=both`, the parity tests only run the Python reference, not the Rust solver.
- `tests/test_viewer_page.py` needs Playwright and Google Chrome, and is skipped without them.

## Rules

- `nastran-sol103` must not depend on `nastran-bdf`, and `nalgebra` must not be a dependency. CI checks both.
- Dependency licenses must pass `rust/deny.toml` (no GPL or LGPL). After changing a Rust dependency, run `python scripts/third_party_licenses.py`.
- Results must not depend on the number of threads. In the sparse solver, use the products in `par_mat.rs` instead of `faer`'s own threads, which can be very slow on x86 (the file says why).
- After changing the API in `nastran-py/src/lib.rs`, update `python/coleus/_core.pyi` by hand. A test compares them.
- The viewer must work offline and needs no Python package besides NumPy. Three.js is only in `web/vendor`; the build copies it into the package.
- Do not run `cargo fmt`: the code is not formatted with it, so it would rewrite most files.
- The version is only in `rust/Cargo.toml`. A `v*` tag publishes to GitHub and PyPI.

## Pitfalls

- Models with up to 500 DOFs in the a-set use the dense eigensolver, so small tests never reach the sparse one. Pass `dense_threshold=0` to test it.
- Element results are compared with MSC Nastran, not with the Python reference. See `docs/msc_sol103_comparison.md` before changing an element formulation.

## More detail

- `docs/steps/rust/stepNN_*.md`: each pipeline step, with its checks and edge cases. Update them when the behavior changes.
- `docs/NASTRAN_SOL103_REVIEW.md`: the theory. `docs/reduced_basis_sweep.md`: material sweeps.
- `docs/RUST_SOL103_IMPLEMENTATION_PLAN.md`: the original design. The code has moved on in places.
- `reviews/`: past audits. Commit messages and viewer tests refer to their finding IDs, such as `V24` or `U45`.

## Git

Work happens on `dev`; `main` is the release branch. Commit titles name the area first: `Viewer: ...`, `Mode search: ...`.
