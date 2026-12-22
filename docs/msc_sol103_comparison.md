# SOL 103 Comparison Against MSC Nastran

**Date:** 2026-12-22
**Solver revision:** `aafed80`, release build of `nastran-cli`
**Scope:** eight public SOL 103 decks with published MSC Nastran `.f06` outputs

## Summary

- The four truss, bar and beam decks match MSC to every digit printed in the `.f06`.
- Both 7,000-grid rod models **stop with a fatal error**. Rounding-level mass sets a bad starting shift in the eigensolver. This is a bug and is not yet fixed.
- With the shift set by hand, the rod models match MSC on their global modes. Local ripple modes in a very thin skin do not match, mainly because `CQUAD4` lacks MSC's residual bending flexibility.
- A shell model with one `CQUAD4` per bending span is 12.4% high on its first mode. The gap closes as the mesh is refined, so it is a formulation difference. MacNeal's published correction reduces it to 0.4%.

## Reference decks

The files are in `local_models/reference/`, which git ignores. They keep the paths of their source repositories.

| Deck | Source | Reference solver | Main features |
|---|---|---|---|
| 72-bar truss | [NASTRAN_CoFE](https://github.com/vtpasquale/NASTRAN_CoFE/tree/version5/testing/system_verification/004_72_bar_truss/nastran_runs) | MSC, 2018 | `CROD`, repeated modes |
| Stepped beam | [NASTRAN_CoFE](https://github.com/vtpasquale/NASTRAN_CoFE/tree/version5/testing/system_verification/002_svanberg_beam/nastran_runs) | MSC, 2018 | `CBEAM` |
| Stepped bar | [NASTRAN_CoFE](https://github.com/vtpasquale/NASTRAN_CoFE/tree/version5/testing/system_verification/003_svanberg_bar/nastran_runs) | MSC, 2018 | `CBAR` |
| Three element types | [NASTRAN_CoFE](https://github.com/vtpasquale/NASTRAN_CoFE/tree/version5/testing/superelements/gitControlTestDir/three_element_types/no_super), `noReduction-000` | MSC, 2018 | `CROD`, `CBAR`, `CBEAM` |
| Mixed elements | [pyNastran](https://github.com/SteveDoyle2/pyNastran/blob/main/models/sol_101_elements/mode_solid_shell_bar.bdf) | MSC, 2005 | Solids, shells, `PCOMP`, 1D elements |
| Bolted shells | [MYSTRAN_Validation](https://github.com/MystranSolver/MYSTRAN_Validation/blob/main/decks/turbo_coarse_bolted_shells_modal.bdf) | MSC 2025.2 | `CQUAD4`, `RBE3`, `CBUSH`, `WTMASS` |
| Flexible rod | [Nastran-Examples](https://github.com/cristinariso/Nastran-Examples/tree/main/01_Modal/01_FlexibleRod) | MSC, 2021 | 6,991 grids, shells, beams, `RBE2`, `CONM2` |
| Rigid rod | [Nastran-Examples](https://github.com/cristinariso/Nastran-Examples/tree/main/01_Modal/02_RigidRod) | MSC, 2021 | Same model with a rigid rod |

GitHub shows no licence for Nastran-Examples, so those files should stay out of git.

The solver skipped `FORCE`, `LOAD`, `MDLPRM`, `MAT4` and some output parameters. These do not affect the modes.

## Results

MAC measures mode shape agreement, where 1 means identical shapes.

| Deck | Modes | Frequency error | MAC |
|---|---|---|---|
| 72-bar truss | 10 | 0.0000% | Not printed in `.f06` |
| Stepped beam | 10 | 0.0000% | 1.0000 |
| Stepped bar | 10 | 0.0000% | 1.0000 |
| Three element types | 10 | 0.0000% | Not printed in `.f06` |
| Mixed elements | 3 | +0.24% to +1.36% | 0.998 or better |
| Bolted shells | 2 | +12.44%, +2.84% | 0.998 or better |
| Flexible rod | 10 | Fatal error. With a manual shift: -0.84% to +0.22% | 0.984 or better |
| Rigid rod | 10 | Fatal error. With a manual shift, modes 1 to 7: -0.75% to +1.86% | 0.997 or better, modes 1 to 7 |

MAC uses all six components per grid, except for the rod models, which use translations only. In metre units the rotations dominate the six-component value and hide the agreement.

The manual-shift results came from a temporary copy of the solver with the starting shift forced to -10. The project source was not changed.

## Findings

### 1. Rounding-level mass breaks the starting shift (bug, open)

Both rod models stop with `USER FATAL MESSAGE 2101 (READ): No eigenvalues found`.

`sparse_step8_multi_shift_lanczos` in `rust/crates/nastran-linalg/src/multi_shift.rs` sets a floor on the starting shift of `1e-15 * lam_diag_max`. `lam_diag_max` is the largest diagonal ratio `K_ii / M_ii` over all DOFs with positive mass.

| Quantity (flexible rod) | Value |
|---|---|
| Smallest rotational mass, for example `G101152:R1` | 1.64e-27 |
| Its `K_ii / M_ii` | 2.34e29 |
| DOFs with a ratio above 1e20 | 37 |
| Median ratio | 5.3e14 |
| Resulting starting shift | -2.34e14 |
| First eigenvalue, for comparison | about 694 |

From a shift that far away, Lanczos cannot separate the lowest modes. With a shift of -10, both models solve and their Sturm count is `VERIFIED`.

**Proposed fix:** ignore rounding-level masses when computing `lam_diag_max`, and add a regression test with a tiny rotational mass.

### 2. Thin-skin modes are missing the bending correction (open)

Rigid rod modes 8 to 10 are local ripples in the 12-micron skin (`PSHELL` 10011). "Corrected" uses the residual bending flexibility in finding 3. Values are in Hz.

| Case | Mode 6 | Mode 8 | Mode 9 | Mode 10 |
|---|---|---|---|---|
| MSC | 152.6 | 215.7 | 275.4 | 278.0 |
| Solver, current | 155.4 | 277.5 | 285.9 | 296.6 |
| Solver, corrected | 151.0 | 207.7 | 275.6 | 278.0 |
| MAC, corrected | 0.999 | 0.947 | 0.989 | 0.988 |

Without the correction, modes 8 to 10 do not pair with MSC by shape.

Drilling stiffness was first suspected, because `K6ROT = 1` also lowers these modes (230.7, 277.4 and 280.9 Hz). That was compensating for the missing correction. With the correction in place, `K6ROT = 1` makes both rod models worse, so these results give no reason to change the default drilling stiffness.

### 3. Coarse `CQUAD4` bending is stiffer than MSC (formulation difference)

The bolted deck has one quad across each bending span. The mass matrix matches MSC, so the difference is in stiffness.

In this test each quad was subdivided while the mass stayed lumped at the original corners:

| Elements per quad side | Mode 1 (Hz) | Against MSC, 270.86 Hz |
|---|---|---|
| 1 | 304.56 | +12.4% |
| 2 | 281.94 | +4.1% |
| 4 | 274.60 | +1.4% |
| 8 | 272.58 | +0.6% |
| 16 | 271.95 | +0.4% |

The mass must be held fixed. Ordinary refinement also redistributes the lumped mass, which raises the frequency and hides the effect: mode 1 then stays near 307 Hz.

MITC4 rotations vary linearly, so one element cannot represent the linearly varying curvature of a tip-loaded cantilever. For a beam-like strip, one element is 4/3 too stiff, or up to about 15% high in frequency.

**MSC's correction.** R. H. MacNeal, "A Simple Quadrilateral Shell Element", *Computers & Structures* 8 (1978), pp. 175-183, describes the QUAD4 released in MSC/NASTRAN. Equations 22 to 27 add a residual bending flexibility to the transverse shear flexibility. A scratch implementation of the shear terms, not in the project source, gave:

| Case | Reference | Current | Corrected |
|---|---|---|---|
| One-element cantilever, zero Poisson's ratio | 0.03979 Hz (theory) | +15.5% | 0.0% |
| Bolted shells, mode 1 | 270.86 Hz (MSC) | +12.4% | +0.4% |
| Bolted shells, mode 2 | 1269.99 Hz (MSC) | +2.8% | +1.5% |
| Flexible rod, mode 3 | 40.74 Hz (MSC) | -0.8% | -1.3% |
| Flexible rod, mode 6 | 133.58 Hz (MSC) | +0.2% | -1.0% |

The paper also changes the twist (equation 17) and evaluates membrane shear at the element centre. Adding the twist change made the bolted and mixed decks slightly worse against MSC. Current MSC versions may differ from the 1978 element; the paper itself notes a later fix for skew angles above 20 degrees.

MSC values are for the original coarse mesh. No MSC results exist here for the refined meshes.

### 4. Mixed-element deck (not isolated)

The errors of 0.2% to 1.4% have not been traced to one cause. Two known contributors are possible: the tapered `PBEAM` is approximated by its average section, and the shells are coarse.

## Coverage gaps

- None of the MSC references include modal effective mass.
- None are free-free models.
- Five more MSC or Simcenter pairs were found but need cards the parser lacks: `GRDSET`, `ASET`, `PBARL`, `PBEAML`, `CMASS1` and `PMASS`. The parser skips `GRDSET` and `ASET` with only a warning, which would silently change the model.

## Next steps

1. Fix the starting shift and add a regression test.
2. Add MacNeal's residual bending flexibility to `CQUAD4`, validated on skewed quads, composites and plate benchmarks.
3. Find the cause of the rod models' mode 3 error, about -1%.
4. Add `GRDSET` and `ASET` support, which unlocks three more reference decks.
5. Turn the comparison into a repeatable script. The scripts used here were temporary.
