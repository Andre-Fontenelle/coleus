# Phase 5 Benchmark & Profiling Report (1M-DOF targets)

Machine: Apple M1, 8 GB RAM, 8 cores (4P + 4E), macOS 15 (Darwin 24.3). About 6 GB of swap
was already in use by other applications for the whole session. A full 1M-DOF run does not
fit on this machine, so **every number below is marked either _measured_ or _extrapolated_**.

Tool: `rust/tools/phase5-bench` (`cargo build --release -p phase5-bench`). It generates the
mesh and runs the **full** 12-step `run_sol103` pipeline (EMG/EMA → OFP). Memory is measured
with a counting global allocator: the peak of live heap bytes, overall and per DMAP step. OS
RSS is shown only for reference, because it is distorted by malloc arenas and macOS memory
compression.

```bash
phase5-bench shell --target-dof 62500 --modes 100             # CQUAD4 cylinder
phase5-bench solid --kind hexa8|tetra10 --target-dof 30000 --modes 100
phase5-bench shell --target-dof 1000000 --modes 100 --budget-mib 1   # exact factor estimate only
```

`--budget-mib 1` makes `MemoryBudgetGuard` reject the first Step 7/8 factorization. Before it
rejects, it reports the exact symbolic `factor + workspace` estimate. Phase 2 found this
estimate within +0.5% of the measured counting-allocator peak. This mode runs Steps 1–7 for
real, so it is how the 1M-DOF factor sizes below were obtained without numerically factoring.

## Models

| Family | Geometry | Elements | DOF / node | BC |
| :--- | :--- | :--- | :--- | :--- |
| Thin-walled shell | Cylinder R = 1 m, L = 2πR, t = 2 mm, steel, ≈ square elements | `CQUAD4` (MITC4 + K6ROT) | 6 | ring z = 0 clamped |
| Solid block | 1 × 1 × 4 m, steel | `CHEXA8` (QM6) or `CTETRA10` (6 Kuhn tets per cell) | 3 (`PS=456`) | face z = 0 clamped |

All runs use lumped mass (`COUPMASS = -1`), `EIGRL ND = 100` (or 300), `MAXSET = 7`, 8 threads.
The aspect ratio is fixed across sizes. The tetra10 meshes use the same node lattice as the
hexa8 meshes at each size.

## Full runs (measured, 100 modes unless noted)

| Model | n_a | Modes | Status | Total time | Step 8 time | Step 8 peak | Post-Step-8 peak (SDR2) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| Shell | 62,424 | 100 | `VERIFIED` (2 shifts) | 29.8 s | 28.7 s | 800.8 MiB | 251 MiB |
| Shell | 124,416 | 100 | `VERIFIED` (2 shifts) | 73.7 s | 71.3 s | 1,594.2 MiB | 476 MiB |
| Shell | 62,424 | 300 | `UNCERTIFIED` (short: 267/300 found, no gaps) | 85.9 s | 83.5 s | 1,007.7 MiB | 492 MiB |
| CHEXA8 | 37,800 | 100 | `VERIFIED` (8 shifts, 4 Sturm restarts) | 108.6 s | 107.1 s | 735.1 MiB | 301 MiB |
| CTETRA10 | 37,800 | 100 | `VERIFIED` (3 shifts) | 59.2 s | 57.6 s | 734.1 MiB | 304 MiB |

Steps 1–7 and 9–12 together take less than 2.5 s in every run. Step 8 (Lanczos plus
factorizations) is more than 96% of the time.

**Not completed on this machine:** a 250k-DOF shell run (100 modes). Its expected
counting-allocator peak is about 3.2 GiB, and it was paged out (RSS dropped from 2.3 GB to
0.7 GB) because of existing swap pressure. It was stopped after several minutes; its timing
would have measured swap, not the solver.

## Step 7/8 factor size, exact symbolic estimate (measured with `--budget-mib 1`)

| Model | n_a | factor + workspace | Steps 1–7 peak (before Step 8) |
| :--- | ---: | ---: | ---: |
| Shell | 62,424 | 143.5 MiB | 138 MiB |
| Shell | 124,416 | 311.2 MiB | 275 MiB |
| Shell | 249,696 | 662.0 MiB | 551 MiB |
| Shell | 501,126 | 1,444.2 MiB | 1,104 MiB |
| **Shell** | **998,784** | **3,132.6 MiB** (L 2,697.8 + ws 434.8) | **2,201 MiB** (GPSP/SCE1 transient) |
| CHEXA8 | 37,800 | 197.7 MiB | 127 MiB |
| CHEXA8 | 66,096 | 433.3 MiB | 234 MiB |
| CHEXA8 | 139,656 | 1,210.1 MiB | 488 MiB |
| CHEXA8 | 282,576 | 3,217.7 MiB | 989 MiB |
| CHEXA8 | 544,320 | 7,877.5 MiB | 1,940 MiB |
| **CHEXA8** | **1,069,200** | **20,217.6 MiB** (L 18,402 + ws 1,815) | **3,924 MiB** |
| CTETRA10 | 37,800 | 194.5 MiB | 135 MiB |
| CTETRA10 | 139,656 | 1,270.8 MiB | 521 MiB |
| CTETRA10 | 282,576 | 3,263.3 MiB | 1,057 MiB |
| CTETRA10 | 499,800 | 7,310.4 MiB | 1,944 MiB |
| **CTETRA10** | **1,069,200** | **20,544.6 MiB** (L 18,664 + ws 1,881) | **4,120 MiB** |

The shell factor grows roughly as n^1.1 (2D nested dissection). The solid factor grows as
n^1.3–1.4 (3D, chunky 1:1:4 block). The 1M shell factor (3.1 GiB) is inside the plan's
2–5 GB band. The 1M solid factor (≈ 20 GiB) is inside the plan's 10–24 GB band, near the top.

## 1M-DOF projections (extrapolated)

Step 8 peak = factor + workspace (measured estimate above) + a part linear in n (Lanczos
active basis Q/MQ/AQ plus projection copies, locked pool, Rayleigh–Ritz, live K/M). The linear
part was measured at 10.3–10.5 KiB/DOF on the shell (lumped m-set, 100 modes) and 14.2 KiB/DOF
on the solids (100 modes).

| Case | Step 8 peak (extrapolated) | Target | Verdict |
| :--- | ---: | :--- | :--- |
| 1M shell, 100 modes | ≈ 3.1 + 10.1 ≈ **13.2 GiB** | 16 GB | Fits, with little headroom for Python/FastAPI + OS. Above the plan's 7.5–11.5 GB estimate because of Lanczos workspace. |
| 1M shell, 300 modes | ≈ **19–20 GiB** (linear scaling of the 62k/300-mode run) | 16 GB (with streamed locked vectors) | **Does not fit 16 GB.** `ScratchStore` streaming of locked vectors is not implemented. Fits 32 GB. |
| 1M solid, 100 modes | ≈ 20.2 + 14.5 ≈ **34–35 GiB** | 32 GB | **Does not fit 32 GB** with the current Lanczos storage. It needs the basis-memory reduction below (≈ 27 GiB). |
| 1M solid on 16 GB | factor alone 19.7–20.1 GiB | out of scope | `MemoryBudgetGuard` rejects cleanly before allocating, with the estimate in the error (verified at 1M with an explicit budget). |

Post-Step-8 memory (MODERS/SDR1/SDR2) scales linearly with n·modes: about 3.8 GiB at 1M shell
with 100 modes after this phase's reductions, which is less than Step 8.

Time (extrapolated, 8 M1 cores): shell Step 8 grew ×2.5 for ×2 DOF (62k→125k), so 1M shell at
100 modes is roughly 15–20 min. Solid Step 8 time follows nnz(L) (≈ ×100 from 38k to 1M) and
the shift count, so it is roughly 2–3 h. These are rough figures.

## Profiling (macOS `sample`, symbols via `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`)

Profile of the 20k-DOF shell with 100 modes, before the fixes: Step 8 took 24.3 s and SDR2 6.8 s.

| Kernel | Finding | Fix | Effect |
| :--- | :--- | :--- | :--- |
| **SpMV** (`SymCsc::spmv_dense`, mostly `apply_mass`) | 40% of the Step 8 main thread. `M_aa` shares the full `K_aa` pattern, so a diagonal lumped mass multiplied ~27 stored zeros per column, using bounds-checked, column-strided faer indexing, on one thread. | One pass per RHS column over contiguous slices, skipping stored exact zeros, with columns in parallel. The addition order per output entry is unchanged. | Step 8 24.3 s → 15.0 s (20k shell); 10–45% on other models |
| **SDR2** (`recover_element` → `quad_local` / `solid_local`) | The full element K and M (shell MITC4 integration, solid QM6 condensation) were rebuilt **for every mode**. | `recover_element_modes`: element setup once, then a per-mode loop with identical arithmetic. | SDR2 7–15× faster (e.g. 5.56 s → 0.52 s, 11.0 s → 0.73 s) |
| **FBS** (`solve_in_place`) | About 25% of Step 8. Reasonable; no clear hotspot. | none | — |
| **Batched EMA** | 0.2–0.5 s at 38k–125k DOF; 3.7 s at 1M shell. No hotspot. | none | — |
| DGKS / M-orthonormalization | About 15% of Step 8: many small per-block GEMMs and bounds-checked copy loops. | Not changed. Merging locked blocks into one GEMM would change results at round-off. | follow-up |
| Memory: MODERS/SDR1/SDR2 | About 10 copies of an `n × modes` matrix alive at once (the clone of `phi_a`, `w_m`, `M·Φ`, `K·Φ`, `Φ_f`, `Φ_n`, `Φ_g` plus a second export copy, ...). | Move instead of clone, drop each intermediate after its last use, build `Φ_g` directly in the export buffer. | Post-Step-8 peak −30…40% (e.g. 229.8 → 144.4 MiB) |

**Results unchanged:** an FNV digest of eigenvalue bits, `Φ_g`, element stresses/forces,
participation / effective mass / generalized mass and stiffness, and SPC forces is
**bitwise identical** between `HEAD` and the optimized build. Checked on CHEXA8 (4 threads),
CTETRA10, an XY-plane CQUAD4 plate (1 and 4 threads) and a consistent-mass plate.

Remaining hotspots recorded as follow-ups:
- Lanczos memory: the active basis was stored three times (Q, MQ, AQ), and each projection
  `hstack`ed all three into new matrices, giving 6 × n_store × m_max (m_max ≤ 160) doubles.
  This was the largest lever for the 1M solid/32 GB and 1M shell/300-mode targets. *(Done after
  this report: Q and AQ now have one allocation each, and MQ is not stored. The numbers and
  projections above are from before that change.)*
- GPSP/SCE1 transient: 2.2 GiB peak against 0.87 GiB live on the 1M shell (partition copies).

## Correctness bugs found by the benchmark meshes (fixed)

1. **Lumped shell mass leaked into rotations** (`nastran-elements/src/shell.rs`, Phase 3). For
   any flat `CQUAD4`/`CTRIA3` outside the Basic XY plane, the warping height `h` is round-off
   (~1e-17), and lumped mass went through the warping rigid-offset link. That produced ~1e-37
   "mass" on R1–R3, which defeats exact massless-DOF detection. The dense path returned 0 Hz
   modes (Sturm MISMATCH). The sparse path returned 0 modes as `VERIFIED`, hung (144-DOF
   cylinder), or failed in Step 8. Fix: lumped mass is transformed without the offset link, as
   the plan specified at the time ("translational only and ignores the offset"; since audit 2,
   finding C-10, lumped mass does follow `ZOFFS`/`Z0`, with round-off filtered). Regression tests:
   `lumped_mass_rotational_rows_exactly_zero_out_of_xy_plane` and
   `nastran-cli/tests/phase5_regressions.rs` (frequencies invariant under rotation, dense + sparse).
2. **Short ND results certified `VERIFIED`** (`nastran-linalg/src/multi_shift.rs`, Phase 2/4).
   A 62k-DOF cylinder returned 74 of ND = 100 modes as `VERIFIED`. Causes: (a) the upward-march
   step used `min K_ii/M_ii` as its span floor, which is ~3e4× above a thin shell's spectrum,
   so the march shift landed past ~8,500 eigenvalues and its probe failed; (b) the march
   skipped the Lanczos run when ν(σ_m) already covered ND, assuming the missing modes were gaps.
   Fixes: span relative to the found spectrum, steps sized by local mode density (≤ ~60 new
   modes, up to 12 marches), always run the march Lanczos, and a final safety net: fewer than
   min(ND, mass rank) modes is `UNCERTIFIED (short: …)`, never `VERIFIED`.

## Open issues found (not fixed here)

- `MultifrontalLdlt` sometimes ends with `pos + neg = n − 1` (or `n − 2`): root-level columns
  that fail both the relaxed 1×1 (u = 1e-8) and 2×2 tests stay uneliminated. The factor then
  correctly refuses to certify inertia, but the probe is wasted. On dense spectra this blocks
  march probes; it is the likely reason the 300-mode shell stops at 267 modes.
- The sparse path once returned 0 modes as `VERIFIED` on an indefinite-mass input
  (`nu(σ_lo) = nu(σ_hi) = 10`, expected = found = 0). The trigger is fixed (bug 1); the
  certification logic was not hardened against it beyond the new "short" check.
- `SolveConfig::memory_budget_bytes = None` was documented as "auto-detect" (corrected since), but no
  OS/cgroup limit is detected: `None` means no guard.
