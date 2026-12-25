# Performance fixes: what changed and what it gained

Branch `perf/adversarial-review`, 25 December 2026. Baseline: `8d48394`. The findings, their evidence and what was rejected are in [PERFORMANCE_ADVERSARIAL_REVIEW.md](PERFORMANCE_ADVERSARIAL_REVIEW.md).

## Summary

- **Mac (Apple M1), 4 threads, up to 100 modes:** 18–47% less time and 11–43% less peak memory in the seven main models.
- **Mac, 300 and 600 modes:** 51% and 41% less time, 20% and 18% less peak memory.
- **Small, stiff parts:** about 80% less time, because the search no longer stagnates.
- **Windows x86-64, 4 threads:** 24–36% less time in all six cases. Peak memory is 6–28% lower in five of them. The sixth is hidden by an existing problem in a dependency, see [Follow-ups](#follow-ups).
- **Results no longer depend on the number of threads** with about 500 modes or more. This was a bug on every platform.
- **Cost:** dense solves above 512 DOFs take up to 43% longer (0.75 → 1.07 s with 1,176 DOFs). The default limit for the dense solver is 500 DOFs, so this needs a raised `dense_threshold`.
- **Every run of the final version is `VERIFIED`.** An existing weakness of the mode search, found during the benchmarks, is fixed as well, see [Gaps](#fixed-gaps-after-a-search-that-stops-short).

## The fixes

| Finding | Commit | What changed | Main effect | Bits change |
|---|---|---|---|---|
| P1 | `a3663d5` | The projected matrix is scaled by a power of two before `faer`'s eigensolver, which is inaccurate for very small entries | Small stiff parts 3 times faster, CHEXA −17%, CTETRA10 −9% | yes |
| P2 | `b4f125d` | `Q` and `A Q` are stored once and `M Q` not at all; products with `M` and `K` take 8 columns at a time | −4 to −24% time, −18 to −43% peak memory | yes |
| P4 | `a556174` | Products `AᵀB` with few columns in `B` no longer copy all of `A` | −2 to −9% time | yes |
| P3 | `2dd0346` | The LDLT that checks the mode count eliminates independent branches in parallel and does not store the factor | −2 to −12% time | no |
| P6 | `d37f456` | The search tests for finished modes every 4 steps, not every 2 | 0 to −10% time, up to 5% more memory | yes |
| P7 | `a3300bf` | Dense factorizations never use `faer`'s own threads | Fixes results that depend on the thread count; slower dense solves above 512 DOFs | only above dimension 512 |
| P8 | `0cd03b6` | Corrected the documented defaults of `num_threads` and `memory_budget_bytes` | None | no |

The effects are ranges over the seven main models on the Mac, each step against the one before it. A step below about 5% in a single model is within the variation between sessions. For P4 and P3, the evidence is that all seven models moved in the same direction.

## Method

- **Mac:** Apple M1, 8 GB, macOS 15.3.2. Median of 3 runs unless stated. The versions alternated, with the order reversed in the second round. Only one program ran at a time.
- **Windows:** GitHub Actions `windows-latest`, 4 logical processors, one workflow run. The versions alternated on the same machine within each case. The CPU differed between cases (five on AMD processors of three models, one on an Intel server processor), so compare rows only within a case.
- **Time** is that of the whole program. **Peak** is the Rust heap that `phase5-bench` counts. An asterisk (*) marks the process footprint from `/usr/bin/time -l`, used for decks.
- `wing_box_fine`, `aircraft_30k` and `aircraft_60k` are local decks with 71,112, 182,610 and 358,482 DOFs in the a-set. They are not in the repository. All other models are generated.

## Mac: each fix

Steps are cumulative, 4 threads. The last column compares the final version with the baseline.

**Time (s)**

| Model | Baseline | P1 | +P2 | +P4 | +P3 | +P6 | +P7, P8 | All |
|---|---|---|---|---|---|---|---|---|
| Shell, 62k DOFs, 100 modes | 5.66 | 5.70 | 4.55 | 4.30 | 4.14 | 3.96 | 3.96 | **−30%** |
| Shell, coupled mass, 62k, 100 modes | 8.72 | 8.78 | 7.11 | 6.80 | 6.67 | 6.19 | 6.14 | **−30%** |
| CHEXA, 38k, 100 modes | 11.58 | 9.59 | 7.25 | 6.62 | 6.41 | 6.07 | 6.13 | **−47%** |
| CHEXA, 66k, 10 modes | 5.41 | 5.39 | 5.19 | 5.05 | 4.45 | 4.43 | 4.40 | **−19%** |
| CTETRA10, 38k, 100 modes | 10.10 | 9.23 | 7.41 | 7.00 | 6.76 | 6.09 | 6.12 | **−39%** |
| `wing_box_fine`, 20 modes | 4.05 | 4.05 | 3.73 | 3.60 | 3.43 | 3.22 | 3.19 | **−21%** |
| `aircraft_30k`, 20 modes | 9.13 | 9.16 | 8.22 | 8.07 | 7.54 | 7.37 | 7.50 | **−18%** |

**Change of each step in time**

| Model | P1 | P2 | P4 | P3 | P6 | P7, P8 |
|---|---|---|---|---|---|---|
| Shell | +1% | −20% | −5% | −4% | −4% | 0% |
| Shell, coupled mass | +1% | −19% | −4% | −2% | −7% | −1% |
| CHEXA, 100 modes | −17% | −24% | −9% | −3% | −5% | +1% |
| CHEXA, 10 modes | 0% | −4% | −3% | −12% | 0% | −1% |
| CTETRA10 | −9% | −20% | −6% | −3% | −10% | 0% |
| `wing_box_fine` | 0% | −8% | −3% | −5% | −6% | −1% |
| `aircraft_30k` | 0% | −10% | −2% | −7% | −2% | +2% |

**Peak memory (MiB)**

| Model | Baseline | P1 | +P2 | +P4 | +P3 | +P6 | +P7, P8 | All |
|---|---|---|---|---|---|---|---|---|
| Shell | 608 | 608 | 463 | 463 | 463 | 463 | 463 | **−24%** |
| Shell, coupled mass | 924 | 924 | 682 | 682 | 682 | 682 | 682 | **−26%** |
| CHEXA, 100 modes | 739 | 741 | 528 | 528 | 528 | 536 | 536 | **−27%** |
| CHEXA, 10 modes | 864 | 864 | 712 | 712 | 712 | 726 | 726 | **−16%** |
| CTETRA10 | 736 | 736 | 528 | 528 | 528 | 536 | 536 | **−27%** |
| `wing_box_fine`* | 778 | 775 | 443 | 445 | 449 | 436 | 443 | **−43%** |
| `aircraft_30k`* | 1,638 | 1,641 | 1,267 | 1,329 | 1,383 | 1,447 | 1,453 | **−11%** |

The footprint of `aircraft_30k` varies: comparisons on other occasions gave −6% to −33%. Two of its runs, with the baseline and with P1, wrote a few thousand pages to swap.

**Many modes and small stiff parts, 1 run per step, time (s)**

| Model | Baseline | P1 | +P2 | +P4 | +P3 | +P6 | +P7, P8 |
|---|---|---|---|---|---|---|---|
| Shell, 62k DOFs, 300 modes | 41.04 | 36.49 | 24.62 | 40.55 † | 34.70 † | 19.98 | 20.08 |
| Shell, 20k DOFs, 600 modes | 39.58 | 36.68 | 27.09 | 27.30 | 24.34 | 23.59 | 23.52 |
| Steel block, 10 mm wide, 100 modes | 9.12 | 3.13 | 2.36 | 2.11 | 2.05 | 1.83 | 1.81 |

† Ended `UNCERTIFIED`: these two intermediate versions did not find all modes. See [Gaps](#fixed-gaps-after-a-search-that-stops-short).

## Mac: all fixes combined, other cases

| Case | Time (s) | Change | Peak (MiB) | Change | Runs |
|---|---|---|---|---|---|
| Shell, 1 thread | 10.76 → 7.19 | −33% | 598 → 434 | −27% | 3 |
| Shell, 8 threads | 5.95 → 4.46 | −25% | 628 → 510 | −19% | 3 |
| Shell, 20 modes | 2.18 → 1.66 | −24% | 441 → 371 | −16% | 3 |
| Shell, 300 modes | 40.31 → 19.93 | −51% | 1,333 → 1,067 | −20% | 3 |
| Shell, 20k DOFs, 600 modes | 39.45 → 23.43 | −41% | 808 → 661 | −18% | 3 |
| The same with 1 thread | 63.15 → 35.83 | −43% | 799 → 652 | −18% | 1 |
| CHEXA, 1 thread | 21.35 → 10.92 | −49% | 702 → 498 | −29% | 3 |
| CHEXA, 8 threads | 11.51 → 6.49 | −44% | 789 → 586 | −26% | 3 |
| Steel block, 10 mm wide | 9.15 → 1.72 | −81% | 184 → 140* | −24% | 3 |
| Steel block, 1 mm wide | 10.06 → 1.71 | −83% | 185 → 142* | −23% | 3 |
| `aircraft_60k`, 100 modes | 82.48 → 52.66 | see below | 5,594 → 4,050* | −28% | 1 |
| Dense solver, 600 DOFs | 0.12 → 0.16 | +33% | not compared | – | 3 |
| Dense solver, 1,176 DOFs | 0.75 → 1.07 | +43% | not compared | – | 3 |

- `aircraft_60k` does not fit in the memory of this Mac. Both versions swapped, the baseline 7 times as much, so its times show that and not the speed of the solver.
- The two dense cases need a raised `dense_threshold`. Their extra time comes from P7 alone.
- A material sweep of 5×5 points and a deck with two subcases were measured during the review, on the prototypes: 40.5 → 31.6 s and 6.83 → 5.65 s.

## Windows x86-64

Median of 3 runs, 1 run with 600 modes. The column "+P2" includes P1.

| Case | Threads | Baseline (s) | +P2 | +P4 | +P3 | All fixes | Time | Peak (MiB) | Memory |
|---|---|---|---|---|---|---|---|---|---|
| Shell, 100 modes | 4 | 9.56 | 7.43 | 7.31 | 6.66 | 6.34 | **−34%** | 612 → 465 | −24% |
| Shell, 100 modes | 16 | 9.27 | 7.56 | 7.45 | 6.92 | 6.69 | **−28%** | 661 → 536 | −19% |
| Shell, coupled mass | 4 | 13.87 | 11.92 | 11.77 | 11.11 | 10.09 | **−27%** | 943 → 692 | −27% |
| CHEXA, 100 modes | 4 | 14.68 | 11.57 | 11.17 | 10.55 | 9.40 | **−36%** | 708 → 508 | −28% |
| CHEXA, 100 modes | 16 | 14.76 | 11.87 | 11.45 | 10.78 | 9.60 | **−35%** | 756 → 558 | −26% |
| CHEXA, 10 modes | 4 | 8.33 | 8.23 | 8.10 | 6.32 | 6.29 | **−24%** | 853 → 735 | −14% |
| CHEXA, 10 modes | 16 | 8.27 | 8.83 | 8.50 | 6.79 | 6.93 | **−16%** | 949 → 839 | −12% |
| CTETRA10, 100 modes | 4 | 18.47 | 15.22 | 14.10 | 13.19 | 12.01 | **−35%** | hidden, see [Follow-ups](#follow-ups) | – |
| Shell, 600 modes | 4 | 31.85 | – | – | – | 21.64 | **−32%** | 726 → 681 | −6% |
| Shell, 600 modes | 16 | 31.89 | – | – | – | 22.03 | **−31%** | 822 → 777 | −5% |

16 threads run on 4 processors here, so those rows test overload and not scaling.

- **P2:** faster, except for the 10-mode CHEXA with 16 threads, where it is 7% slower alone. With all fixes that case is 16% faster.
- **P3:** gains more than on the Mac, 22% in the 10-mode CHEXA with 4 threads.
- **P4:** between 1% and 7% faster in every case, so it stays on x86. In some cases that is within the spread.
- **P7:** with 600 modes, the baseline gives different results with 4 and 16 threads, and the final version gives the same ones.
- No fix was needed for x86 only. The one x86-specific problem found is in a dependency and listed below.

## Correctness

- **Tests of the performance fixes:** all 183 Rust tests pass on the Mac and on Windows. All 358 Python tests pass on the Mac with `--backend=both`; they were not run on Windows.
- **Thread count:** frequencies and mode shapes are bit for bit the same with 1, 4 and 8 threads for the 62k shell and the 38k CHEXA, and with 1 and 4 threads for 600 modes.
- **Accuracy:** in the review's comparison of nine decks, eight agree with the baseline to a relative 1.3e-11 or better. In the ninth, one mode differs by 1.0e-7, which is less than what a different start vector does to it in the baseline.
- **Prototypes:** the digests of the commits equal those of the reviewed prototypes, for a shell and a CHEXA model after every fix.

## Fixed: gaps after a search that stops short

With 300 modes on the 62k shell, the versions after P4 and P3 ended `UNCERTIFIED`: the first found 321 of the 341 modes below its upper check, the second 331 of 343. The status said so correctly, but the returned list had gaps. Commit `6fa08de` fixes this.

- **Mechanism:** when the first shift stopped short of the wanted number of modes, the next shift was placed at a guess that could be far too high. The search there ended as soon as the total was reached, with modes between the two shifts still missing. The mode count noticed, and further factorizations filled the gaps, up to a limit of 24.
- **Not new:** the baseline took the same path for the same model and recovered only after 3 repeated searches. Round-off decided whether the first shift stopped short.
- **Fix:** the factorization at a shift already tells how many modes lie below it. The search now ends only when none of them is missing. A shift that is far too high is first moved down. As a safety net, the repair looks for up to 60 missing modes on both sides of a midpoint in one search.

| Check | Before | With the fix |
|---|---|---|
| 62k shell, 300 modes, version after P3, which failed | 331 of 343 modes, 24 factorizations, `UNCERTIFIED` | all modes, 4 factorizations, `VERIFIED` |
| 99 synthetic spectra, 100 to 300 modes | 2 `UNCERTIFIED`, 8 more with repeated searches | all `VERIFIED` and correct, no repeated searches |
| Repair change alone, same spectra | 2 `UNCERTIFIED` | 1 `UNCERTIFIED` |
| 20 shell cases, 20k to 62k DOFs, 200 to 400 modes | all `VERIFIED` | all `VERIFIED`, same last frequency |

- **Cost:** none where no gap forms. Frequencies and mode shapes are bit for bit those of the version before in all eight generated benchmark models compared, and the times are the same: 20.20 and 20.07 s with 300 modes, 23.46 and 23.30 s with 600 modes (median of 3). In the ten synthetic spectra that had gaps, the number of steps changed by −29% to +12%.
- **Tests:** all 184 Rust and 358 Python tests pass on the Mac. The new test `a_shift_that_is_too_high_leaves_no_gaps` uses two of the spectra that had gaps. No test targets the changed repair alone.
- **Not run on Windows.** The Windows results in this report are from before this fix.
- **To see the old behavior:** build `a556174` and run `phase5-bench shell --target-dof 62500 --modes 300 --threads 4`. This was seen on an Apple M1; other CPUs round differently.

The check of the 20 shell cases against the baseline was made before this fix: the version with all performance fixes took 21–52% less time, 37% in the median.

## Not implemented

- **P5, residuals in small groups:** withdrawn. It slowed down two cases by about 5%. It also saved 10–13% of the peak in three models and 26% of the time with 600 modes, so it is worth another look for many modes.
- **P9, a lower limit for the dense solver:** excluded. It gains at most 60 ms per solve and was tested on one plate only.

## Follow-ups

1. **Large buffers on some x86 processors:** `private-gemm-x86` 0.1.22, which `faer` uses, reserves a buffer of twice the L3 cache for each thread. On the Intel runner that was about 520 MiB per thread, or 2 GiB in the CTETRA10 case, before and after the fixes. The cause is read from the library's code and fits the measured steps; no fix was tested. It is probably reserved rather than used memory, but Windows counts it against its commit limit.
2. **Many modes:** try P5 again for searches with several hundred modes.
3. **Sweeps:** every point assembles the whole model again, an estimated 20% of the time of a sweep.
4. **Several subcases:** the second one adds about 28% to the peak.
5. **Memory warning:** include the search basis in the memory estimate, and warn when a model will not fit.
