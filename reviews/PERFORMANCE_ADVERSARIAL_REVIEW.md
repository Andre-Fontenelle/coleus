# Adversarial performance review

Reviewed: commit `8d48394`, 25 December 2026. This is the review as agreed before the fixes were made; its measurements are of prototypes. The fixes, the final measurements and the Windows results are in [PERFORMANCE_FIXES_REPORT.md](PERFORMANCE_FIXES_REPORT.md). Prototype diffs, binaries and logs named here were temporary and are not in the repository.

## Summary

- The mode search (Step 8) takes 71–92% of the time in the benchmark models, and it sets their peak memory.
- **Time, small stiff parts:** with modes in the range of 5 kHz to several MHz, `faer`'s eigensolver loses accuracy and the search stagnates. A small fix makes such solves about 3 times faster, and also saves 8–18% on two ordinary solid models (P1).
- **Memory:** the Lanczos basis is stored three times and copied again at each projection. Storing `Q` and `AQ` once saves 18–29% of the peak in generated models and more in one real deck (P2).
- **Bug on every platform:** with about 500 modes or more, results depend on the number of threads (P7).
- The final mode count factors one supernode after another. Independent branches can run in parallel, with identical results (P3).
- All fixes together take **16–47% less time** with 4 threads and up to 100 modes, 40–50% less with 300 to 600 modes, and **15–42% less peak memory**.
- Every run is `VERIFIED`, and results are identical with 1, 4 and 8 threads. P1, P2, P4 and P6 change bits compared with today.
- P5 is withdrawn and P9 excluded. **Nothing here was measured on Windows**; section 5 has one workflow for it.

## 1. Baseline

Apple M1 (4 performance and 4 efficiency cores), 8 GB of RAM, macOS 15.3.2, rustc 1.95.0, release build with line tables. The user's applications already held 3–4 GB of swap. Except where stated, no run in these tables wrote to swap.

```bash
phase5-bench shell --target-dof 62500 --modes 100 --threads 4 [--coupmass 1]
phase5-bench solid --kind hexa8   --target-dof 30000 --modes 100 --threads 4
phase5-bench solid --kind tetra10 --target-dof 30000 --modes 100 --threads 4
phase5-bench solid --kind hexa8   --target-dof 60000 --modes 10  --threads 4
```

Each value is the median of 3 runs, with the range in brackets. Variants alternated, and their order was reversed in every second round. "Peak" is the Rust heap that the benchmark counts. Values marked * are the process footprint from `/usr/bin/time -l`, for decks run with the command-line program.

| Model | DOFs (a-set) | Modes | Threads | Total (s) | Step 8 (s) | Peak (MiB) |
|---|---|---|---|---|---|---|
| Shell, lumped mass | 62,424 | 100 | 4 | 5.87 [5.39–5.89] | 4.47 | 608 |
| Shell, lumped mass | 62,424 | 100 | 1 | 10.60 [10.58–10.61] | 8.64 | 598 |
| Shell, lumped mass | 62,424 | 100 | 8 | 5.91 [5.86–5.95] | 4.18 | 628 |
| Shell, lumped mass | 62,424 | 300 | 4 | 40.30 [38.67–40.74] | 37.10 | 1,333 |
| Shell, coupled mass | 62,424 | 100 | 4 | 8.91 [8.80–9.68] | 7.47 | 924 |
| CHEXA | 37,800 | 100 | 4 | 11.76 [11.09–12.53] | 10.07 | 739 |
| CHEXA | 37,800 | 100 | 1 | 21.35 [21.22–21.37] | 18.82 | 702 |
| CHEXA | 37,800 | 100 | 8 | 11.39 [11.30–11.53] | 9.15 | 789 |
| CHEXA, few modes | 66,096 | 10 | 4 | 5.54 [5.43–5.80] | 4.04 | 864 |
| CTETRA10 | 37,800 | 100 | 4 | 10.49 [10.10–11.17] | 8.59 | 736 |
| `wing_box_fine` | 71,112 | 20 | 4 | 4.12 [4.07–4.38] | – | 746* |
| `aircraft_30k` | 182,610 | 20 | 4 | 9.02 [8.79–9.74] | – | 1,526* |
| `aircraft_60k` (1 run, swapped heavily) | 358,482 | 100 | 4 | 97 | – | 5,662* |

## 2. Where time and memory go

**Time**, from `sample` profiles of the baseline with 1 thread. Percentages are approximate shares of the samples after Step 4.

| Part | Shell | CHEXA |
|---|---|---|
| Solves with the factor | 21% | 23% |
| Orthogonalization | 19% | 26% |
| Products with the basis: Ritz vectors, residuals, restarts | 13% | 14% |
| Locking converged modes | 12% | 6% |
| `K Φ` for all modes, computed 5 times | 12–15% | not separated |
| Final LDLT for the mode count | 5% | 4% |
| Cholesky factorization | not separated | 2% |
| Stress recovery (SDR2) | 7% | not separated |

- With few modes, factorizations dominate. In a CHEXA model with 78k DOFs and 10 modes, the final LDLT took 2.2 s of 6.8 s (measured with the P2, P4 and P5 prototypes applied).
- About 10% of the CPU time is system time, mostly page faults from large temporary matrices.

**Memory.** The peak is in the mode search. In the baseline these are live together:

- the Cholesky factor
- `Q`, `MQ` and `AQ` of the active basis, up to about 160 vectors each
- a second copy of all three, made by `hstack` for each projection
- residual blocks for all candidates
- `q`, `mq` and the full vectors of the locked modes

For `aircraft_60k`, sizes computed from the dimensions are about 1.3 GB for the basis, 1.3 GB for its copy, 1 GB for the residuals and 0.8 GB for the locked modes. This split is an estimate; the 5.7 GB total is measured.

## 3. Findings

The fixes are seven diffs in `prototypes/final/`. They apply in order on `8d48394`, one commit each. The crate's tests pass after every step, and all Rust and Python tests pass at the end.

| Step | Finding | Diff | Binary | Bits change |
|---|---|---|---|---|
| 1 | P1 | `1_P1_eigen_scaling.diff` | `Z1` | yes |
| 2 | P2 | `2_P2_basis_storage.diff` | `Z2` | yes |
| 3 | P4 | `3_P4_narrow_products.diff` | `Z3` | yes |
| 4 | P3 | `4_P3_parallel_ldlt.diff` | `Z4` | no |
| 5 | P6 | `5_P6_projection_interval.diff` | `Z5` | yes |
| 6 | P7 | `6_P7_no_faer_threads.diff` | – | only above dimension 512 |
| 7 | P8 | `7_P8_comments.diff` | `Z7`, the final version | no |

P5 is withdrawn from the series. It is kept as `prototypes/optional/P5_residual_groups.diff`, which applies on top.

Median total seconds, 4 threads, 3 alternating runs each. Steps are cumulative:

| Model | base | P1 | +P2 | +P4 | +P3 | +P6 | final | final vs base |
|---|---|---|---|---|---|---|---|---|
| Shell, lumped | 5.85 | 5.91 | 4.70 | 4.50 | 4.32 | 4.13 | 4.16 | −29% |
| Shell, coupled | 8.87 | 8.90 | 7.27 | 6.99 | 6.82 | 6.35 | 6.38 | −28% |
| CHEXA, 100 modes | 11.91 | 9.80 | 7.48 | 6.82 | 6.57 | 6.26 | 6.26 | −47% |
| CHEXA, 10 modes | 5.54 | 5.51 | 5.37 | 5.24 | 4.64 | 4.54 | 4.54 | −18% |
| CTETRA10 | 10.33 | 9.46 | 7.58 | 7.23 | 7.07 | 6.31 | 6.31 | −39% |
| `wing_box_fine` | 4.10 | 4.11 | 3.82 | 3.68 | 3.45 | 3.31 | 3.30 | −20% |
| `aircraft_30k` | 9.10 | 9.20 | 8.33 | 8.01 | 7.55 | 7.57 | 7.62 | −16% |

A difference of one step below about 5% is not proven by one model alone.

Median peak in MiB (* process footprint):

| Model | base | P1 | +P2 | +P4 | +P3 | +P6 | final | final vs base |
|---|---|---|---|---|---|---|---|---|
| Shell, lumped | 608 | 608 | 463 | 463 | 463 | 463 | 463 | −24% |
| Shell, coupled | 924 | 924 | 682 | 682 | 682 | 682 | 682 | −26% |
| CHEXA, 100 modes | 739 | 741 | 528 | 528 | 528 | 536 | 536 | −27% |
| CHEXA, 10 modes | 864 | 864 | 712 | 712 | 712 | 725 | 725 | −16% |
| CTETRA10 | 736 | 736 | 528 | 528 | 528 | 536 | 536 | −27% |
| `wing_box_fine`* | 775 | 741 | 431 | 456 | 442 | 445 | 448 | −42% |
| `aircraft_30k`* | 1,590 | 1,689 | 1,290 | 1,269 | 1,272 | 1,369 | 1,357 | −15% |

The footprint is noisy between sessions. For `aircraft_30k`, five comparisons of a complete prototype with the baseline gave between −6% and −33%.

Other cases, median and range, base → final:

| Case | Time (s) | Change | Peak (MiB) | Change |
|---|---|---|---|---|
| Shell, 1 thread | 10.72 [10.58–10.91] → 7.16 [7.14–7.20] | −33% | 598 → 434 | −27% |
| Shell, 8 threads | 5.98 [5.98–6.04] → 4.47 [4.45–4.55] | −25% | 628 → 510 | −19% |
| Shell, 300 modes | 40.86 [40.78–41.36] → 20.45 [20.15–20.62] | −50% | 1,333 → 1,067 | −20% |
| Shell, 20 modes | 2.25 [2.25–2.25] → 1.72 [1.70–1.77] | −24% | 442 → 371 | −16% |
| CHEXA, 1 thread | 21.68 [21.57–21.82] → 11.15 [11.09–11.25] | −49% | 702 → 498 | −29% |
| CHEXA, 8 threads | 11.63 [11.62–11.96] → 6.61 [6.53–6.64] | −43% | 789 → 586 | −26% |
| Shell, 20k DOFs, 600 modes | 39.35 [39.07–39.61] → 23.55 [23.47–23.75] | −40% | 808 → 661 | −18% |
| Blocks 10 mm and 1 mm wide, 1 run each | 9.34 → 1.85, 10.32 → 1.83 | −80%, −82% | 187 → 143*, 185 → 137* | −24%, −26% |
| `aircraft_60k`, 100 modes, 1 run each | 97 → 46 | see below | 5,662 → 3,938* | −30% |

`aircraft_60k` does not fit in the memory of this machine. The baseline wrote about 700,000 pages to swap, so its time shows what happens then, not the speed of the solver.

**Accuracy of the final version against the baseline**

- Nine decks compared, `VERIFIED` in both versions with the same number of modes. In eight, eigenvalues agree to a relative 1.3e-11 or better, leaving out rigid-body modes.
- In the ninth, a 20-mode deck with 86 DOFs, one low mode differs by 1.0e-7. That is round-off of the deck itself: with 40 different start vectors, this mode varies by 2.0e-7 in the baseline and by 1.6e-7 in the final version, around the same median.
- Largest residual in the benchmark models: 1.6e-12, against 1.5e-12. Largest error of the mass orthogonality: 3.4e-15, against 3.8e-15.
- One more deck uses an unsupported card and fails in both versions.

### P1. `faer`'s eigensolver is inaccurate for matrices with tiny entries (High for affected decks)

- **Location:** `nastran-linalg/src/par_mat.rs:132` (`sym_eigen`), called from `multi_shift.rs:765`.
- **Mechanism:** from dimension 128, `faer` 0.24.4 uses divide and conquer. Its deflation tolerance is in effect absolute, about 2e-15 (`tridiag_evd.rs:406`), and it does not scale the matrix first, as LAPACK does. The projected matrix holds `1/λ`, about 1e-9 or less. Relative errors of the decomposition were 1e-8 to 9e-8 instead of about 5e-15. Residuals then stay near the 1e-8 tolerance, and the search repeats steps or adds shifts.
- **Evidence** (steel block of 10×10×40 CHEXA, 100 modes, up to 0.3 MHz for the 10 mm block and 3 MHz for the 1 mm block, 4 threads, 3 runs):

| Block width | base (s) | with P1 (s) | Iterations | Factorizations |
|---|---|---|---|---|
| 10 mm | 8.92 [8.64–9.18] | 3.11 [3.00–3.13] | 234 → 58 | 3 → 2 |
| 1 mm | 10.06 [9.77–10.12] | 3.14 [3.05–3.14] | 248 → 58 | 7 → 2 |

- **Who is affected:** the entries are `1/λ`, so frequencies decide, not the length unit of the deck. A block 100 mm or 1 m wide showed no loss.
- **Other models:** CHEXA −18%, CTETRA10 −8%, others unchanged within the spread. Memory is unchanged.
- **Affects:** Mac and x86. Windows: **reasoned from code**. The tolerance does not depend on the platform.
- **Fix (S):** multiply the matrix by a power of two so that its largest entry is near 1, and scale the eigenvalues back. The factor is built from the exponent bits, so it is exact on every platform. **Bits change.** The risk is low, because it only makes the decomposition more accurate.
- **Unit test:** eigenvalues near 1e-9, dimensions 100, 160 and 300. Without the scaling it fails at dimension 160 with a relative residual of 7.5e-8; the limit is 1e-13.
- **Other direct calls to `faer`:** `gpwg.rs:99` and `gpsp_sce.rs:77` solve matrices of at most a few rows and never reach dimension 128. `sweep.rs:539` works on scaled vectors with entries up to 1. `sweep.rs:765` has tiny entries, and a sweep of 40 modes reaches dimension 187. There the scaling changes eigenvalues by at most 2e-10, against a sweep tolerance of 1e-3, and neither the time nor the error estimate. The diff includes it as a precaution; it can be left out.
- **Attempt to disprove:** I first suspected my own change to the basis. Printing the residual of the decomposition itself showed the error in the unmodified call.

### P2. The Lanczos basis is stored and copied several times (High)

- **Location:** `multi_shift.rs:761–764` (`hstack` of `Q`, `MQ`, `AQ`), `300–311` (locked modes), `1022–1026` (restart); `sym_csc.rs:218` (`spmv_dense`).
- **Fix (L), one commit:** keep `Q` and `AQ` in one allocation each, build the projected matrix block by block, rotate in place, and compute `M v` when needed instead of storing `MQ`. Products with `M` and `K` handle 8 columns at a time; without that part, coupled mass gets slower (10.47 s against 9.32 s in one run), so it belongs to the same commit.
- **Gain, +P2 against P1:** 18–24% less time with 100 modes, 7–9% on the two real decks, 3% on the 10-mode CHEXA. 18–29% less counted peak, and 24% and 42% less footprint on the real decks.
- **Capacity:** the basis holds `m_max + 2b` vectors. A step starts with at most `max(m_max − 2 + b, m_max/2 + b)` and adds at most `b`, for any `m_max`, also when `remaining_rank` limits it. An `assert!` checks this.
- **One orthogonalization pass for residuals, where the old code did two:** these vectors only serve the convergence test (tolerance 1e-8 of `theta`) and the choice of restart directions, which are orthogonalized twice again. A second pass costs 2% on the shell, 5% with coupled mass, 3% on CTETRA10 and 2% on `aircraft_30k`, and saves 1% on CHEXA.
- **Test changed:** `a_nearly_finished_search_passes_its_step_limit` no longer reached the limit, because the search needs fewer steps. It now runs three harder cases. All must be verified and complete, and at least one must pass the limit of 220 steps in its first shift. The guard is not weakened, and it holds after every step of the series.
- **Affects:** Mac and x86. Windows: memory **reasoned from code**; time **needs a Windows run**.
- **Risk:** medium, as it changes the core of the search. **Bits change**, because `M v` is recomputed instead of updated. That also stops errors in it from accumulating.
- **Attempt to disprove:** the first version stalled on solids, which led to P1. The gain holds for lumped and coupled mass, few and many modes, and 1, 4 and 8 threads.

### P3. The LDLT that verifies the mode count is almost serial (Medium)

- **Location:** `multifrontal_ldlt.rs:371` (loop over supernodes) and `:519` (`tri_matmul` with `faer`'s threads); final check at `multi_shift.rs:1727`.
- **Mechanism:** only the update inside each front uses several threads. Independent branches wait for each other. The factor is also stored, although the final check only needs the number of negative pivots.
- **Fix (M):** eliminate branches as separate `rayon` tasks, split updates into slices of fixed size, and do not store the factor in the final check. If modes are missing, the search factors other shifts as it does today. In rare cases that takes one more factorization.
- **Gain, on the unmodified solver:** CHEXA with 78k DOFs and 10 modes, 6.64 [6.59–6.81] → 5.91 [5.82–6.12] s, −11%. No gain with 1 thread. On top of P1, P2 and P4: 2–6%, and 11% for the 10-mode CHEXA.
- **Stack:** the first prototype recursed once per tree level. Now a chain of supernodes is a loop, and the recursion only follows joins of two large branches, at most about 256 levels. A test with a chain of 3,000 blocks passes with a 512 KiB stack; with plain recursion it overflows.
- **Memory of the factorization alone**, with a counting allocator, in MiB:

| Matrix | Estimate | Factor kept: 1 / 4 / 8 threads | Final check: 1 / 4 / 8 threads |
|---|---|---|---|
| Slender solid, 78k DOFs | 603 | 608 / 657 / 817 | 202 / 381 / 448 |
| Compact solid, 77k DOFs | 714 | 719 / 806 / 855 | 258 / 437 / 532 |
| Plate, 135k DOFs | 314 | 320 / 362 / 365 | 83 / 144 / 163 |

- With the factor kept, several threads need up to 35% more than `memory_estimate` promised, so the estimate now grows with the thread count. The final check stays below the old estimate. The peak of the whole solve does not change, because it is elsewhere.
- **Bits do not change:** all digests before and after this step are identical.
- **Affects:** Mac and x86. Windows: **needs a Windows run**. It also removes `faer`'s own threads from this factorization, so I expect a larger gain there, but have not shown it.
- **Can be applied alone:** `S1.diff` is the first version of this fix on the unmodified code, without the stack and estimate changes.

### P4. `gemm` packs the large factor of narrow products (Low to Medium)

- **Location:** `par_mat.rs` (`tmul`) and `tree_solve.rs` (`Solve::backward`).
- **Mechanism:** in `AᵀB` with a tall `A` and 7 columns in `B`, all of `A` is copied to a packed buffer and used once. Computing `(BᵀA)ᵀ` packs the small `B` instead.
- **Gain, +P4 against +P2:** 2–9% in total time, in the same direction in all seven models.
- **Fix (S).** **Bits change.**
- **Windows: needs a Windows run.** Packing thresholds and kernels differ on x86, so this could gain nothing or even lose.

### P5. Residuals of many candidates are held and computed at once (withdrawn, optional)

- **Location:** `multi_shift.rs:783–803`.
- **History:** the first version stopped at the first block of candidates that had not converged. That starved the restart: right after P2, CHEXA needed 110 iterations instead of 50. The version kept here works in groups of 16 and stops after 8 blocks.
- **Final version with and without it, 3 alternating runs:**

| Case | Without (s) | With (s) | Peak without → with (MiB) |
|---|---|---|---|
| Shell, lumped | 3.99 [3.99–4.07] | 4.01 [3.93–4.02] | 463 → 450 |
| Shell, coupled | 6.14 [6.00–6.24] | 6.35 [6.18–6.35] | 682 → 616 |
| CHEXA | 6.19 [6.03–6.24] | 6.13 [6.08–6.18] | 536 → 464 |
| CTETRA10 | 6.16 [6.12–6.27] | 6.44 [6.35–6.45] | 536 → 475 |
| `aircraft_30k` | 7.39 [7.35–7.42] | 7.43 [7.30–7.44] | 1,004 → 956* |
| Shell, 300 modes | 20.12 [19.94–20.25] | 21.14 [20.86–21.20] | 1,067 → 1,054 |
| Shell, 20k DOFs, 600 modes | 23.69 [23.48–23.88] | 17.45 [17.38–17.77] | 661 → 659 |

- It is slower beyond the spread in two cases, so it fails the agreed rule. It saves 10–13% of the peak in three models, and 26% of the time with 600 modes. The 600-mode gain is worth a separate follow-up.

### P6. The search projects too often (Medium)

- **Location:** `multi_shift.rs:754`: a projection every 2 steps once the basis is large enough.
- **Fix (S, one line):** every 4 steps.
- **Gain, +P6 against +P3:** 11% on CTETRA10, 7% on the coupled shell, 5% on CHEXA, 2–4% on the others, none on `aircraft_30k`.
- **Trade-off:** up to 2% more memory. **Bits change.**
- **Stalling cases:** the search gives up a shift after a number of projections without progress, so I compared every 2 and every 4 steps on synthetic matrices, 1 run each:

| Case | Every 2 steps: steps, ms | Every 4 steps: steps, ms |
|---|---|---|
| 20 / 60 / 120 loose parts | 47 / 51 / 135, 208 / 199 / 702 | 51 / 55 / 139, 182 / 164 / 573 |
| Modes repeated 12 times | 153, 516 | 159, 415 |
| Modes repeated 20 times | 276, 1,127 | 237, 681 |
| Modes repeated 50 times | 229, 1,189 | 246, 1,017 |
| Modes repeated 100 times, 210 wanted | 733, 11,860 | 777, 10,194 |

- The count and status are the same in each pair. The last case ends `UNCERTIFIED` in both, and in the baseline too. These runs included P5.
- **Windows:** **needs a Windows run**, but it reduces the amount of work on any platform.

### P7. Results depend on the number of threads above dimension 512 (High: breaks a project rule)

- **Location:** `par_mat.rs:27` (`par_for_dim`). Above dimension 512 it hands dense work to `faer`'s own threads.
- **Evidence:** `shell --target-dof 20000 --modes 600` gives different digests with 1 and 4 threads, in the baseline too. With 500 modes, a trace of all intermediate values is identical up to the final Rayleigh–Ritz, whose eigensolve has dimension 513. That is the first difference.
- **Who reaches it:** solves with about 500 modes or more, and `dense_threshold` above 512. On x86 these threads also bring back the spin-waiting that `par_mat.rs` avoids: **reasoned from code**.
- **Fix (S):** always `Par::Seq`, and set `faer`'s global parallelism to `Seq` where the thread pools are created. The global setting also covers the `*` operator and the LU and Cholesky calls in `sweep.rs`, `smp.rs`, `mce.rs` and `lib.rs:958`; tall products there now use `mul` and `tmul`.
- **After the fix:** the same digests with 1, 4 and 8 threads for 600 modes, a tetrahedral model, a dense solve, `aircraft_30k`, `wing_box_fine` (with rigid elements), a Guyan reduction to 538 grids, and two sweeps.
- **The other paths:** the baseline already gave the same bits with 1, 4 and 8 threads for the Guyan, rigid element and sweep cases. So the bug is proven only for `par_for_dim`.
- **Cost with 4 threads:** dense solves take longer, from 0.12 to 0.15 s at 600 DOFs, 0.32 to 0.44 s at 864 and 0.73 to 1.07 s at 1,176. The default limit of 500 DOFs does not reach this. With 600 modes the cost is not measurable next to the other changes.

### P8. No memory guard by default (robustness)

- **Location:** `nastran-core/src/lib.rs:262–266`, `factor.rs:27`. `None` is documented as "auto-detect", but means no limit, and the Python functions always pass `None`.
- **Effect:** a model that does not fit swaps without a warning, as `aircraft_60k` does today.
- **Fix now (S):** correct this comment and the one on `num_threads`. No behavior changes.
- **Follow-up:** include the Lanczos basis in the estimate, and warn when it exceeds the physical memory.

### P9. The dense solver is used where the sparse one is faster (excluded)

For a flat plate with 10 modes, the dense path takes 0.07 s at 486 DOFs and the sparse one 0.01 s. That gains at most 60 ms per solve, was tested on one plate only, and the dense path may be safer for small singular models. Not proposed.

### Rest of the pipeline

Measured on the wing box (71k DOFs, 20 modes) with 4 threads, unless stated:

| Case | Base | With the fixes |
|---|---|---|
| Sweep of `E` and `RHO`, 5×5 points, 3 runs | 40.5 s [39.0–40.6] | 31.6 s [30.9–31.6] |
| One subcase | 3.88 s, 657 MiB* | 3.16 s, 416 MiB* |
| Two subcases | 6.83 s, 705 MiB* | 5.65 s, 533 MiB* |

The subcase runs included P5, which makes no measurable difference in time for the 20-mode deck `aircraft_30k`.

- **Follow-up, sweeps:** every point assembles the whole model again. With 1 thread that is about 0.46 s for each of 25 points, or about 20% of the sweep (estimate from two profiles). Only elements of the varied material change, so most of it could be reused. Effort M.
- **Follow-up, several subcases:** a second subcase adds about 120 MiB, 28% of the peak with the fixes. The deck keeps the unreduced `K` and `M` for the next subcase, and the first results. I did not measure the share of each.
- **Not worth fixing:** parsing takes 0.23 s for `aircraft_30k` and 0.43 s for `aircraft_60k`. Writers take 0.02–0.47 s, the longest being a 68 MiB `.f06` file.
- **Viewer:** the display data of `aircraft_60k` is ready 0.43 s after the file is opened, of which 3 ms is the 8.8 MiB mesh payload.

## 4. Claims that no longer hold

- `docs/phase5_benchmark_report.md`: its times (29.8 s for the 62k shell, 108.6 s and 8 shifts for CHEXA, 59.2 s for CTETRA10, all with 8 threads) are several times too high. All three now take 1 shift.
- Same report: "keeping the basis contiguous would remove half of that **without changing results**". The memory claim is still right. My version also drops `MQ`, which changes bits.
- `SolveConfig::num_threads`: "`None` => physical cores". It uses `available_parallelism`, which counts logical processors.
- `SolveConfig::memory_budget_bytes`: "`None` => auto-detect". See P8.

The review's leads:

| Lead | Result |
|---|---|
| `factor_par` limits to 4 threads | No loss seen on the M1: 7.67 s with 4 threads, 7.44 s with 8, ranges overlap (CHEXA, 78k DOFs). Larger solids do not fit this machine. |
| `par_for_dim` above 512 | Confirmed, and it makes results depend on the thread count, see P7 |
| Default of all logical processors | On the M1, 8 threads are about as fast as 4 but use more CPU time. No loss, so no change proposed. |
| `Q`, `MQ`, `AQ` and locked vectors | Confirmed, see P2 |
| `remove_locked` block by block | Confirmed. The rework in P2 handles all blocks together; not measured alone. |
| `hstack` finding is obsolete | Refuted: `multi_shift.rs:761–763` calls it, see P2 |
| No memory guard | Confirmed, see P8 |

## 5. Windows runs needed

One workflow run is enough for the first answer; keep the second for a correction. It extends the workflow removed in `e88504b`. Build `8d48394`, the versions after P2, P4 and P3, and the final one. Keep the 4 minute limit per solve and separate target directories, as in the old workflow. Run 3 repetitions in alternating order:

```bash
phase5-bench shell --target-dof 62500 --modes 100 --threads {4,16}
phase5-bench shell --target-dof 62500 --modes 100 --threads 4 --coupmass 1
phase5-bench solid --kind hexa8 --target-dof 30000 --modes 100 --threads {4,16}
phase5-bench solid --kind hexa8 --target-dof 60000 --modes 10  --threads {4,16}
```

Baseline and final, 1 repetition, for P7:

```bash
phase5-bench shell --target-dof 20000 --modes 600 --threads {4,16}
```

| Finding | Confirmed if | Refuted if |
|---|---|---|
| P2 | faster than the version before it, with a lower `peak_mib` | slower with coupled mass |
| P3 | 10-mode CHEXA at least 5% faster with 4 threads, and not slower with 16 | slower with 16 threads |
| P4 | at least 2% faster | slower: then use the new product only on `aarch64` |
| P7 | in the baseline, digests differ between 4 and 16 threads or 600 modes take more than twice as long with 16; in the final version neither | the final version still shows either |
| All | `DIGEST` lines equal for 4 and 16 threads | any difference |

Digests can differ between Mac and Windows, so compare them only on the same machine. GitHub runners have few cores: 16 threads tests more threads than processors, not scaling.

## 6. Refuted and not investigated

**Refuted, with measurements**

- **Residuals only up to the first block that has not converged** (first P5): CHEXA needed 110 iterations instead of 50.
- **Random mixtures of residuals for the restart** (`F6`): fewer products per step, but CTETRA10 needed 130 iterations instead of 66.
- **Keeping more vectors at a restart** (`G1`): fewer iterations on solids, but the coupled shell was 10% slower (1 run).
- **Locking modes as a block** (`F3`): no gain beyond the spread (1 run).
- **More than 4 threads for factorizations:** see section 4.
- **Python getters copy `phi_g` at each access:** true, but only 3 ms for 74,418 DOFs and 20 modes.
- **Start-up cost of small models:** below 10 ms with 1, 4 and 8 threads.

**Not worth fixing now**

- Assembly and stress recovery take about 0.6 s each in the 78k CHEXA model with 10 modes. No simple fix found.
- `partition_sym_csc` makes large temporary copies in Step 5, but its peak (260 MiB) is far below that of Step 8 (859 MiB).
- `K Φ` for all modes is computed 5 times. After P2 each product is cheaper; reusing them is a possible follow-up.

**Not investigated, for lack of time**

- The browser side of the viewer: drawing time and memory in the page.
- Sweeps with more than 40 modes, and decks with more than two subcases.
- Quality of the fill-reducing ordering.
- Models larger than the RAM of this machine.
