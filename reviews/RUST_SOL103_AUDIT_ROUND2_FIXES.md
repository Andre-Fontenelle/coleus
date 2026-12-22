# SOL 103 audit round 2: fix report

> **Added after an independent check of the fixes.** The first C-18 fix used a `CQUAD4`
> shear stiffness that also changed ordinary plates: a simply supported 16x16 plate went from
> 0.2 % to 1.3 % below theory. A follow-up commit uses a penalty 10 times larger
> (`RIGID_SHEAR_Q4`) and adds a guard test. The same plate is now 0.33 % low, and round-off on
> five fine strips stays within 0.3 %, against up to 12 % before the audit. Where the text
> below gives `CQUAD4` plate results with blank `MID3`, it describes the first version.

Worktree `fix-wt`, branch `fix/sol103-audit-round2`, not pushed.
Rust tests are in `rust/crates/nastran-cli/tests/audit2_regressions.rs`, names `audit2_cNN_...`.
All tests were written first and failed on the unfixed code, except two that are named below.
Failing output: `classifier/baseline_fail.log`.
"After" means that the test passes at the stated expected value, and that check_all.sh was clean at the commit.

STATUS: every approved item is committed. See section 5 for the final check.

## 1. Findings

| ID | Commit | Test (audit2_...) | Before | After (expected value and source) | Files |
|---|---|---|---|---|---|
| C-1 | 5633ac8 | c01_ctria3_without_shear_material_does_not_lock | 79.970 Hz | 49.171 Hz, thin-plate theory (within the test tolerance) | shell.rs, plan |
| C-2 | 0455456 | c02_neutral_axis_offset_does_not_twist_the_beam | 19.206 Hz | 38.985 Hz, sqrt(3EI/mL^3), no twist | line.rs |
| C-3 | 4f35bbc | c03_case_control_commands_are_not_dropped | STATSUB = 1 accepted, no warning | fatal; METH accepted; other unknown commands warn | case_control.rs, bdf lib.rs |
| C-4 | 992b214, 767dc81 | c04_sparse_solver_returns_every_mode | mode 24 = 500.44 Hz | 489.53 Hz, dense path plus Sturm count | multi_shift.rs, lanczos.rs, sol103 lib.rs |
| C-5 | 8219a12, 8b4aab1 | c05_suport_accepts_fine_meshes...; Python test_audit2_c05 | fatal, rcond 4.00e-12 | accepted; singular models still fatal | rbmg.rs, sol103_beam.py, server.py, docs step07 and step12 |
| C-6 | 8219a12, 8b4aab1 | c06_suport_check_does_not_mistake_round_off...; Python test_audit2_c06 | FAIL, 1.165e-10 | PASS; real grounding still FAIL | same |
| C-7a | 2e8a650 | c07_spc1_thru_skips_missing_grids | fatal, undefined DOF of grid 3 | same result as the explicit list, plus a warning | bdf lib.rs |
| C-8 | b899695 | c08_cquad4_in_plane_bending_one_element_deep | 1.584 Hz | 0.484 Hz, beam theory (within the test tolerance) | shell.rs, plan |
| C-9 | 451f4fa | c09_duplicate_ids_are_fatal | accepted, 59.22 Hz | fatal, names the ID | bdf lib.rs |
| C-10 | c6812f7 | c10_lumped_shell_mass_includes_the_offset | CG z = 0 | 0.05 (the offset) | shell.rs, plan, phase5 report |
| C-11 | e056eec | c11_bending_stress_uses_mid2 | 1.836e8 | 3.672e8, from MID2 | shell.rs |
| C-12 | 801ea20 | c12_mat1_without_g_and_nu_is_refused | accepted, 19.74 Hz | fatal | bdf lib.rs |
| C-13 | b0838ff | c13_blank_eigrl_returns_the_lowest_mode | 3 modes | 1 mode | bdf lib.rs |
| C-14 | da1940d | c14_missing_method_is_reported | accepted, 3 modes | fatal with several EIGRL; warning with one | bdf lib.rs |
| C-15 | 8c9ecf2 | c15_bare_plus_continues_the_card_above | 1 mode (5.033 Hz) | 2 modes, spring formulas | lexer.rs |
| C-16 | bb43f52 | c16_negative_corner_jacobian_is_a_warning | fatal, CHEXA 3, -1.581e-3 | warning; patch test passes; inverted element fatal | solid.rs |
| C-17b | 58cc3f7 | c17_round_off_loss_is_reported | 36.16 Hz (exact 12.63), no round-off warning | warning in result, stderr and f06. The frequency is still wrong | sol103 lib.rs |
| C-18 | 5633ac8 | c18_rigid_shear_does_not_amplify_round_off | 0.8967 | 0.8355 | with C-1 |
| C-19 | 2dbc4fd | c19_f06_reports_missing_tables_spoints_and_small_masses | no SPOINT rows, no notices, mass 0.000046 | rows, NOTICE lines, 7 digits | ofp.rs, case_control.rs, plan |
| C-20 | f49699a | c20_mpc_component_with_several_digits_is_fatal | accepted | fatal | bdf lib.rs |

- `c10_offset_mass_leaves_no_round_off` passed before the fix as well. It guards against rounding-level mass from C-10.
- The Python C-5/C-6 tests were written after the Rust fix, but were run and failed on the old `sol103_beam.py`.
- C-5 and C-6 share a commit: the C-5 test needs the C-6 verdict at 1000 elements.
- C-4 has two commits: the second removes a rule that locked unconverged vectors at the step limit. It was found by the large-model check after the first, and has no test of its own.
- C-7b, C-14a (beyond its warning) and C-17a: no fix needed, none made.

## 2. Side effects and remaining limits

- **C-1/C-18**: simply supported CTRIA3 16x16 error 63.7% -> 0.45%. Coarse CQUAD4 plates with blank MID3 improve (clamped 8x8 mode 1: 4.23% -> -0.66%). Fine ones move slightly the other way (simply supported 32x32: +0.11% -> -0.35%; cantilever torsion 32x32: +0.02% -> -0.28%) and converge with the mesh.
- **C-2**: any PBEAM with nonzero N1/N2 changes. With the mass at an offset centroid, bending and torsion still couple.
- **C-3**: decks with an unsupported model-changing command now stop.
- **C-4**: see section 3. If modes are still missing there is a warning in the result, f06 and stderr.
- **C-5/C-6**: valid models are still refused beyond roughly 3000-3500 elements in one line. A very weak ground spring (1e-6 N/mm on fine meshes) is below round-off and passes.
- **C-7a**: the two ends of a range must exist. Skipped points are counted in a warning.
- **C-8**: moves every CQUAD4 in-plane result. MacNeal beam displacement ratio: rectangle 0.093 -> 0.991, parallelogram 0.034 -> 0.631, trapezoid only 0.027 -> 0.052. A 4:1 cantilever, 4x1 mesh: 59.15 -> 49.24 Hz (converged 48.78). CTRIA3 stays constant-strain and stiff in-plane.
- **C-9**: identical repeated cards are refused too.
- **C-13**: a blank EIGRL card gives one mode. The API keeps "all modes".
- **C-16**: the check also covers the mass integration points and the stress point, so no invalid value can be used.
- **C-17b**: only a warning, no better accuracy. It appears when the estimated eigenvalue error exceeds 5%. Uniform beams of 1000 and 3000 elements give none.
- **C-19**: the tables themselves are still not written. `sol103_beam.py` prints masses with six fixed decimals as before (not in the finding).

## 3. C-4 completeness, time and memory

17 plate and solid cases (60 to 371 modes): all VERIFIED and equal to the dense reference. Before: 7 were uncertified or short. Five larger cases, 453 to 961 modes, also match the dense path.

| Clamped or free plate | Before | After |
|---|---|---|
| 60x60 free, 100 modes | 13.9 s, 531 MB | 4.2 s, 562 MB |
| 60x60 free, up to 3000 Hz | 28.4 s, 696 MB | 5.2 s, 666 MB |
| 100x100 clamped, 50 modes | 22.0 s, 991 MB | 5.5 s, 976 MB |
| 160x160 clamped, 20 modes | 35.8 s, 1281 MB | 7.4 s, 1412 MB |
| 100x100 clamped, 300 modes | stopped after 10 min CPU, unfinished | 77 s, 1558 MB |

One run each, on a machine with other load (load average about 19), so times are approximate. All "after" runs are VERIFIED; these large cases have no dense reference.

## 4. Existing expected values and MSC decks

- One existing test changed: `audit_01_verified_list_has_no_missing_modes`. No expected number changed. Its blank EIGRL card used to mean all modes; the test now asks for all modes through the API. Source: Autodesk Nastran EIGRL, remark 6, and approved choice C-13.
- truss, beam, bar and three-element decks: 0 change, still exact.
- mixed: error against MSC +0.841/+0.24/+1.355% -> +0.298/+0.181/+0.817%, from C-8.
- bolted: +12.441/+2.84% -> +12.441/+2.778%, from C-8.
- flexrod and rigidrod: still fatal, as at baseline (not approved for fixing).

## 5. Final check

Last commit 5283e63. `check_all.sh full` (real release profile): cargo rc 0, 114 passed; pytest rc 0, 89 passed; MSC rc 0; no compiler warnings. Worktree clean.

Two existing cancellation tests are timing races and each failed once in a check on the loaded machine, then passed on rerun without a change:
- `test_p4_cancellation_via_token_callback_error_and_precancelled_token`: the solve takes about 1 ms and can end before the cancel arrives. Under artificial load, the same sequence missed the cancel in 274 of 3000 runs with this branch and 532 of 3000 with the older build in the owner's .venv; without load, 0 of 3000 for both. So the race is not caused by these fixes.
- `test_p4_job_cancelled_while_running_stops_at_a_phase_boundary`: 12 of 12 passed alone. Not compared with the old build.
