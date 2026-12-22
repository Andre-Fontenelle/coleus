# Adversarial review: Rust NASTRAN SOL 103 solver

- **Date:** 2026-12-22
- **Reviewed:** `rust/` at commit `5c4c226` on `main`
- **Reviewer:** Claude (Opus 5.6), using scratch decks and tests kept outside the repo
- **Result:** 9 critical, 5 high, 11 medium or low

No solver code was changed during the review.

## How to read this

- **Confirmed by running** means a deck or test reproduced the problem. This applies to every finding except 9 and 16.
- **Finding 9** is a confirmed struct layout mismatch. Its runtime effect is suspected, because no MUMPS library was available.
- **Finding 16** was established by reading the code.
- Statements about what NASTRAN does with a field are from the reviewer's memory of the manual, not looked up.
- Decks below use free field. `beam` means a 1 m cantilever along X with 10 equal `CBAR` or `CBEAM` elements, grids 1 to 11, grid 1 clamped, orientation `0.,1.,0.`:

```
MAT1,1,2.+11,,.3,7850.
PBAR,1,1,1.-4,1.-8,2.-9,1.-9
SPC1,1,123456,1
```

`PBEAM,1,1,1.-4,1.-8,2.-9,,1.-9` is the `CBEAM` equivalent. The baseline `CBAR` beam gives 12.574, 28.117, 77.924, 174.243, 216.004 and 418.872 Hz.

`plate` means a rectangular `CQUAD4` mesh with the X = 0 edge clamped, the same `MAT1`, and `PSHELL,1,1,.01,1,,1`.

**Existing tests:** all pass. That covers `cargo test --workspace --release --exclude nastran-py`, `cargo check -p nastran-py`, and three Python files (`test_phase1_exit_gate.py`, `test_phase2_exit_gate.py`, `test_phase4_outputs.py`; 19 tests). None of them covers the cases below.

## Summary

| # | Severity | Finding |
|---|---|---|
| 1 | Critical | VERIFIED mode lists can have modes missing |
| 2 | Critical | CBAR pin flags and offsets are ignored |
| 3 | Critical | A subcase can reuse a stiffness matrix built with a different K6ROT |
| 4 | Critical | CBEAM with nonzero I12 uses the wrong axes for shear, pins and forces |
| 5 | Critical | SPC on a scalar point is dropped if the component is blank or 0 |
| 6 | Critical | CONM2 with CID = -1 treats an absolute position as an offset |
| 7 | Critical | Free-field large format loses fields |
| 8 | Critical | Several other fields that affect results are ignored silently |
| 9 | Critical | The MUMPS plugin's struct doesn't match MUMPS 5.7.3 |
| 10 | High | Skipped cards are never reported by the CLI or f06 |
| 11 | High | Moderately large mode requests fail on small models |
| 12 | High | A solve that finds 0 modes exits as a success |
| 13 | High | Large groups of identical modes stop the search early |
| 14 | High | One mechanism removes every rigid-body flag |
| 15 | Medium | Results aren't bit-identical with RBE/MPC |
| 16 | Medium | The memory guard is never active |
| 17 | Medium | Duplicate cards: the last one wins silently |
| 18 | Medium | Long free-field lines are cut off |
| 19 | Medium | Invalid UTF-8 in a card crashes the parser |
| 20 | Medium | An incomplete indefinite factor still solves "successfully" |
| 21 | Medium | `NORM=POINT` divides by round-off |
| 22 | Low | CELAS2 component 258 is accepted as 2 |
| 23 | Low | A reversed THRU range does nothing |
| 24 | Low | MAT1 with only E assumes NU = 0.3 |
| 25 | Low | MPC on a scalar point with component 0 is rejected |

## Critical

### 1. VERIFIED mode lists can have modes missing

- **Location:** `rust/crates/nastran-linalg/src/multi_shift.rs:923`; the only truncation is at line 1720
- **Confidence:** confirmed by running

**What's wrong:** With ND and V2 both blank, the sparse solver certifies about 100 modes. It converges a few extra modes above the certified range and returns them too, still under VERIFIED. The extra modes can have gaps between them.

**Evidence:** 12 x 12 `plate`, 1.3 m x 1 m, `EIGRL,1`, default settings (984 a-set DOFs, so the sparse path is used).

- Returned: 109 modes, VERIFIED, with detail `nu(1.650e8)=100, expected=100, found=100`.
- Missing: 2071.32, 2088.14 and 2100.72 Hz. The solver did return 2066.64 Hz below them and 2104.89 Hz and more above them.
- Reference: the dense solver on the same deck with ND=109.
- `EIGRL,1,0.` and a deck with no EIGRL card behave the same. A 16 x 16 square plate shows the same fault.

**Suggested fix:** truncate returned modes to the certified interval whenever ND is blank.

### 2. CBAR pin flags and offsets are ignored

- **Location:** `rust/crates/nastran-bdf/src/lib.rs:437`
- **Confidence:** confirmed by running

**What's wrong:** PA, PB, WA, WB and OFFT are never read from CBAR, and there is no warning. The `CBar` struct has no fields for them.

**Evidence:**

- `CBAR,5,1,5,6,0.,1.,0.,` continued by `,,56` left all six frequencies unchanged. It should create a hinge. `CBEAM` with PB=5 at the same place gives a 0 Hz mode.
- Offsets of 0.1 m in Z at both ends of every element also changed nothing.

### 3. A subcase can reuse a stiffness matrix built with a different K6ROT

- **Location:** `rust/crates/nastran-sol103/src/lib.rs:338`
- **Confidence:** confirmed by running

**What's wrong:** The key that decides when subcases share matrices is `(mpc_sid, coupmass > 0, wtmass)`. K6ROT changes the shell stiffness but isn't in the key.

**Evidence:** 4 x 4 `plate` with `CONM2,900,25,,.001` and I33 = 1000 on a corner. Subcase 1 has `PARAM,K6ROT,100.`, subcase 2 has `PARAM,K6ROT,1.+4`.

| Run | Mode 1 |
|---|---|
| Subcase 1 | 0.3185 Hz |
| Subcase 2 in the same deck | 0.3185 Hz (`ema_reused=true`, VERIFIED) |
| Subcase 2 run alone | 3.1526 Hz (correct) |

### 4. CBEAM with nonzero I12 uses the wrong axes

- **Location:** `rust/crates/nastran-elements/src/line.rs:310`, 342, 447 and 515
- **Confidence:** confirmed by running

**What's wrong:** The section is rotated to its principal axes, but three things aren't converted to match:

- K1 and K2 keep their original planes.
- Pin flags are applied in the principal axes instead of the element axes.
- `cbeam_forces` returns forces in the principal axes.

**Evidence:** `CBEAM` beam with A = 1e-2, I1 = 1e-6, I2 = 4e-6. Changing I12 from 0 to 1e-14 should change nothing.

| Check | I12 = 0 | I12 = 1e-14 |
|---|---|---|
| PB=5 on element 5, first two elastic modes | 28.12, 154.84 Hz | 56.23, 77.42 Hz |
| K1=1, K2=0.1, mode 4 | 301.7 Hz | 342.8 Hz |
| Element 3 shear, mode 1 | in y | in z |

With no pins and no shear flexibility, the frequencies agree, so the rotation itself is right.

### 5. SPC on a scalar point is dropped if the component is blank or 0

- **Location:** `rust/crates/nastran-bdf/src/lib.rs:496` (SPC1). The SPC card at line 476 has the same pattern (read only).
- **Confidence:** confirmed by running for SPC1

**What's wrong:** Blank or 0 is a normal way to name a scalar point's only DOF. The parser turns it into an empty component list, so no constraint is applied.

**Evidence:** `beam` with SPOINTs 101 and 102 connected by `CELAS2` springs to ground and to grid 11.

| Card | Mode 2 |
|---|---|
| No SPC on 102 | 28.34 Hz |
| `SPC1,1,0,102` | 28.34 Hz |
| `SPC1,1,,102` | 28.34 Hz |
| `SPC1,1,1,102` | 77.92 Hz (correct) |

### 6. CONM2 with CID = -1 treats an absolute position as an offset

- **Location:** `rust/crates/nastran-bdf/src/lib.rs:450`
- **Confidence:** confirmed by running

**What's wrong:** With CID = -1, X1 to X3 give the centre of gravity's position in the basic system. The parser changes -1 to 0 and treats the position as an offset from the grid.

**Evidence:** `beam` with a 1 kg mass on grid 11 at (1, 0, 0) and its centre of gravity at (1, 0, 0.1).

- `CONM2,900,11,-1,1.,1.,0.,.1` gives 2.057 Hz.
- The equivalent `CONM2,900,11,0,1.,0.,0.,.1` gives 5.012 Hz (correct).

### 7. Free-field large format loses fields

- **Location:** `split_bulk_line`, `rust/crates/nastran-bdf/src/lexer.rs:273`
- **Confidence:** confirmed by running

**What's wrong:** Large format has 4 data fields per line, but every comma-separated line is padded to 8. Fields on the continuation land in the wrong place.

**Evidence:**

```
GRID*,50,0,1.,2.
*,3.,0
```

This gives (1, 2, **0**). The same card in fixed columns correctly gives (1, 2, 3).

### 8. Several other fields that affect results are ignored silently

- **Location:** `rust/crates/nastran-bdf/src/lib.rs`, lines in the table
- **Confidence:** confirmed by running

| Field | Line | Result | Expected |
|---|---|---|---|
| PBAR NSM and I12 | 412 | Frequencies unchanged | NSM equal to the beam mass should lower them by a factor of sqrt(2) |
| CQUAD4 T1 to T4 | 862 | 8.31 Hz with all four at 0.02 | 16.62 Hz, from `PSHELL` T = 0.02 |
| MAT1 G, when E, G and NU are all given | 397 | Torsion at 1.974 Hz | 0.712 Hz by hand, for G = 1e10 |
| PBEAM taper, when the stress line is omitted | 1005 | 12.57 Hz | 23.18 Hz, the solver's own answer with the line present |
| PBEAM intermediate stations | 1006 | Frequencies unchanged | Some change, or a warning |
| CBUSH OCID and S1 to S3 | 755 | Frequencies unchanged | Offset changes the rotation coupling |
| PBUSH `M` | 741 | Frequencies unchanged | Added mass lowers them |

**Suggested fix for 2 and 5 to 8:** reject any nonblank field the parser doesn't use.

### 9. The MUMPS plugin's struct doesn't match MUMPS 5.7.3

- **Location:** `rust/plugins/nastran-rs-mumps/src/mumps_ffi.rs:15`; results are read at lines 132 and 185 to 189
- **Confidence:** layout mismatch confirmed by computing offsets; runtime effect suspected

**What's wrong:** The struct was compared with Debian's 5.7.3-3 `dmumps_c.h`. `build_mumps_seq.sh` builds 5.7.3 by default.

| Item | Rust offset | 5.7.3 offset |
|---|---|---|
| Total size | 10888 | 10928 |
| `rhs` | 5656 | 5640 |
| `nrhs` | 5728 | 5736 |
| `lrhs` | 5732 | 5740 |
| `info` | 5792 | 5800 |
| `infog` | 6112 | 6120 |
| `instance_number` | 10880 | 10924 |

**Consequences:**

- The code's `rhs` pointer lands on `rhs_sparse`.
- `infog[0]`, the error code, is read from inside `info`.
- `infog[11]`, the negative-pivot count, reads INFOG(10) instead of INFOG(12).
- Suspected: MUMPS writes past the end of the 10888-byte allocation, errors are missed, and inertia counts are garbage.

**Suggested fix:** generate the binding from the header that is actually built, or go through a small C shim. Add a size check.

## High

### 10. Skipped cards are never reported by the CLI or f06

- **Location:** `rust/crates/nastran-bdf/src/lib.rs:965`, `rust/crates/nastran-cli/src/main.rs`, `rust/crates/nastran-sol103/src/ofp.rs`
- **Confidence:** confirmed by running

**What's wrong:** Unsupported cards, including elements, are skipped with a warning. The warning is in the API result, but the CLI and the f06 file don't print it. AUTOSPC warnings are missing from the CLI too.

**Evidence:**

- An RBAR holding a 10 kg mass was skipped. The frequencies matched the bare beam.
- Changing some `CQUAD4` cards to `CQUADR` moved mode 1 from 8.31 to 15.60 Hz.
- Both runs printed VERIFIED.

### 11. Moderately large mode requests fail on small models

- **Location:** `rust/crates/nastran-linalg/src/multi_shift.rs:1809`
- **Confidence:** confirmed by running

**What's wrong:** Low modes lose accuracy as more shifts are added, then fail the mode-relative residual check. The whole solve stops.

**Evidence:** default settings, 12 x 12 square `plate`.

| Supports | Works | Fatal error |
|---|---|---|
| Clamped edge | ND = 120 | ND = 200, 300 |
| Mixed supports with one free rotation | ND = 100 | ND = 150, 200, 250, 300, 350 |

Example: `elastic mode 2 (lam=5.8127e3, global_res=4.66e-10) failed mode-relative residual gate (4.98e-2 > 1e-6)`. The dense solver returned all 300 modes for the mixed-support plate.

### 12. A solve that finds 0 modes exits as a success

- **Location:** `rust/crates/nastran-linalg/src/multi_shift.rs:1671`
- **Confidence:** confirmed by running

**Evidence:** An unsupported 1 m beam with 5,000 elements, `COUPMASS=1`, ND=12 and the sparse path returned 0 modes with exit code 0. The status was UNCERTIFIED, but the warnings list was empty. The beam has six rigid-body modes and a first bending mode at 80.4 Hz.

### 13. Large groups of identical modes stop the search early

- **Location:** `rust/crates/nastran-linalg/src/multi_shift.rs:1231`
- **Confidence:** confirmed by running; the exact cause was not isolated

**Evidence:** 50 identical 1-DOF oscillators plus 8 stiffer ones, ND=53. The sparse path returned 50 modes, marked UNCERTIFIED. The dense path returned 53, VERIFIED. Groups of 7, 8, 20 and 150 worked.

### 14. One mechanism removes every rigid-body flag

- **Location:** `rust/crates/nastran-linalg/src/multi_shift.rs:1787`; same rule in `dense_solvers.rs:899`
- **Confidence:** confirmed by running

**What's wrong:** Modes at the same frequency can mix. With a mechanism present, the zero-frequency modes mix with it, and each one then fails the rigid-body motion check.

**Evidence:** A free mixed-element model with a solid block hinged on two grids had seven zero-frequency modes and 0 rigid-body flags. Tying a third grid removed the hinge, and all six rigid-body modes were flagged.

**Suggested fix:** classify the whole zero-frequency group together instead of mode by mode.

## Medium and low

**15. Results aren't bit-identical with RBE/MPC (medium).** `rust/crates/nastran-linalg/src/mce.rs:344`. Sums run in hash-map order, which changes on every run. Twelve runs gave twelve different result hashes, even on one thread with the dense solver. Elastic eigenvalues differed by up to 7e-11 relative. A model without RBE/MPC was identical every time.

**16. The memory guard is never active (medium, from reading).** `rust/crates/nastran-core/src/lib.rs:224`. The default is `None`, which means no limit. The CLI and Python bindings have no way to set it.

**17. Duplicate cards: the last one wins silently (medium).** Confirmed for MAT1 and EIGRL. Properties use the same insert pattern (read only). Duplicate GRIDs are correctly rejected.

**18. Long free-field lines are cut off (medium).** `rust/crates/nastran-bdf/src/lexer.rs:273`. Anything past field 10 is discarded. An SPC1 listing 10 grids on one line constrained only some of them, giving a 67.8 Hz mode that the THRU version doesn't have.

**19. Invalid UTF-8 in a card crashes the parser (medium).** `rust/crates/nastran-bdf/src/lexer.rs:262`. A Latin-1 byte near a field boundary causes a panic with exit code 101.

**20. An incomplete indefinite factor still solves "successfully" (medium).** `rust/crates/nastran-linalg/src/multifrontal_ldlt.rs:805`. If earlier root columns are delayed and the last one is accepted, the delayed ones are never retried. In 6 of 1,200 random matrices (the three moderately scaled groups with small or zero diagonals), `solve_in_place` returned OK with errors up to 5e-2. Inertia was correctly withheld, and the callers checked do look at it. This is probably the "Open" item in the plan.

**21. `NORM=POINT` divides by round-off (medium).** `rust/crates/nastran-sol103/src/lib.rs:741`. The threshold is 1e-300, so a point that barely moves gives mode shapes up to 5e18. A constrained point silently switches to MAX.

**22. CELAS2 component 258 is accepted as 2 (low).** `rust/crates/nastran-bdf/src/lib.rs:728`. The value is cut to 8 bits before it is checked.

**23. A reversed THRU range does nothing (low).** `rust/crates/nastran-bdf/src/lib.rs:1089`. `11,THRU,2` expands to an empty list with no message.

**24. MAT1 with only E assumes NU = 0.3 (low).** `rust/crates/nastran-bdf/src/lib.rs:402`. There is no warning.

**25. MPC on a scalar point with component 0 is rejected (low).** `rust/crates/nastran-bdf/src/lib.rs:531`. This is valid input, but it stops with "missing DOF component".

## Suspected from reading only

- **BLAS shim memory safety:** `rust/plugins/nastran-rs-mumps/src/blas_shim.rs:54` builds slices of `ld * n` values. Fortran only guarantees the used rows of the last column, and the slices may overlap inside one front. Either would be undefined behaviour.
- **PSOLID fields after MID**, such as CORDM, are ignored.
- **Memory estimates** leave out growth from delayed pivots.
- **Plugin results** aren't checked for `pos + neg + zero == n`.

## Claims that are false or unproven

**False:**

- "Bitwise reproducible for (same binary, same thread_count, seed = 103)": not with RBE/MPC (finding 15).
- `memory_budget_bytes`: "`None` => auto-detect". It means no limit (finding 16).
- `PBEAM` "warns on taper": it misses both layouts in finding 8.
- `DmumpsStrucC` as a "Subset of `DMUMPS_STRUC_C` (MUMPS 5.6/5.7 ABI)": wrong for 5.7.3. A 5.6 header could not be obtained.

**Weak tests:**

- `zoffs_free_plate_invariance_and_isotropic_pcomp_equivalence` uses a free, uniform plate, so it can't detect a wrong ZOFFS sign.
- The pinned-CBEAM test checks only rigid-body energy, not which axis is released.
- `batched_ema_is_bitwise_identical_across_thread_counts` uses made-up element matrices and no constraints.

**Unproven, as the plan itself says:** 1M-DOF runs, 300 modes on large shells, and the MUMPS plugin against real MUMPS.

## What held up

- **Frame invariance:** elastic frequencies of a mixed model matched to about 5e-9 under rotation and mixed CORD2R/C/S output frames. The model had shells, solids, CBEAM offsets, CBAR, CBUSH, CROD, RBE2, RBE3 and CONM2.
- **Rigid elements:** chained RBE2s matched a direct RBE2, in either card order. Grids made dependent twice, cycles, and SPCs on dependent DOFs are all rejected.
- **Hand calculations:** SPC reactions, plate bending stress, simply supported plate frequencies (within 0.4% on 16 x 16) and total effective mass agreed.
- **ZOFFS sign:** a stiffened strip suggests it is right (43.25 vs 43.28 Hz for equivalent layouts, 65.92 Hz for the opposite sign).
- **Eigenvalue ranges:** 14 other V1/V2/ND combinations on one plate matched the dense solver. Negative eigenvalues, low-rank mass and extreme unit scaling also matched.
- **Inertia:** certified counts were never wrong in 2,000 random matrices.
- **Output files:** the flat binary matched NPY exactly, and op2 eigenvectors matched through pyNastran in single precision.
- **Progress callbacks:** Python callbacks run on the calling thread, with no Rust lock held (read only).

## Not reviewed

- Any run against real MUMPS; Linux and Windows builds
- Models above about 30,000 DOF, and measured memory use against the estimates
- Cancellation in the middle of a solve, beyond reading the code
- Independent patch tests on distorted solids, and PENTA and quadratic solids beyond reading
- CBEAM warping and SUPORT checks beyond the existing tests
- What NASTRAN does for grids on a cylindrical or spherical axis (the solver falls back to the basic frame)
- The web viewer, most of `server.py`, and direct comparison with `sol103_beam.py` beyond the existing Python tests

## Suggested order of work

1. Finding 1, because VERIFIED is the label users rely on.
2. Findings 2 and 5 to 8, by rejecting nonblank fields the parser doesn't use, then adding support.
3. Finding 10, by printing warnings in the CLI and f06.
4. Findings 3 and 4.
5. Finding 9, before anyone builds the plugin with `system-mumps`.
6. Findings 11 to 14, then the rest.
