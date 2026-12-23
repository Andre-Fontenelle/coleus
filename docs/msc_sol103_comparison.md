# SOL 103 Comparison Against MSC Nastran

**Date:** 2026-12-22
**Solver revision:** `49f2bd4` (after audit round 2), release build of `nastran-cli`. First run on `b461b85`; "before audit" below means that revision.
**Scope:** eight public SOL 103 decks with published MSC Nastran `.f06` outputs
**Update, 2026-12-23:** two composite decks added (AGARD wing and ESP plate), run on `6502b4f` plus the uncommitted MAT2/MAT9 work. Findings 5 to 7 are new. The fixes for findings 5 and 6 are now in the source, see "After the two fixes".

**Update, 2026-12-23 (second set):** 37 more MSC runs and 6 Simcenter/NX runs, on `c81da9e`. See "Second reference set".

**Update, 2026-12-23 (`CQUAD4` bending):** findings 3 and 8 are fixed in the source. See "After the residual bending fix" for the current numbers; the tables before it are kept as history.

## Summary

- The four truss, bar and beam decks match MSC to every digit printed in the `.f06`.
- Both 7,000-grid rod models stopped with a fatal error at `49f2bd4`: rounding-level mass set a bad starting shift in the eigensolver. This is fixed, and both now solve.
- With the shift set by hand, flexible rod modes are within 1.5% of MSC. Local ripple modes in the rigid rod's thin skin do not match, mainly because `CQUAD4` lacks MSC's residual bending flexibility.
- A shell model with one `CQUAD4` per bending span is 12.4% high on its first mode. The audit fixes did not change this. MacNeal's published correction reduces it to 0.4%.
- With that correction, all ten flexible rod modes come within 0.15% of MSC.
- The AGARD wing is 0% to 4.5% high and the thick ESP composite plate up to 75% high. Three missing `CQUAD4`/`PCOMP` terms explain nearly all of it (findings 5 to 7).
- With all three in a scratch build, the ESP plate and the bolted deck match MSC within 0.03%, and the wing within 1.1%. **The first two are now in the source** (laminate shear, curvature modes). The third, residual bending flexibility, is now in too, in a better form: see "After the residual bending fix".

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
| AGARD 445.6 wing | [nasa/rbf](https://github.com/nasa/rbf/tree/master/Examples/445.6/fem) | MSC, 2017 | 100 skewed `CQUAD4`, single-ply `PCOMP` at 48.65 degrees, `MAT8` |
| ESP plate | [EngineeringSketchPad](https://github.com/flexcompute/EngineeringSketchPad), `EngSketchPad/CAPSexamples/analysisData/nastran` | MSC, 2021.3 | 8 `CQUAD4`, thick three-ply unsymmetric `PCOMP`, `MAT1` |

GitHub shows no licence for Nastran-Examples, so those files should stay out of git. The wing is under the NASA Open Source Agreement 1.3, which has its own redistribution terms.

The wing runs unmodified. The ESP deck has no separate input file: it was rebuilt from the sorted bulk data printed in its `.f06`.

The solver skipped `FORCE`, `LOAD`, `MDLPRM`, `MAT4` and some output parameters. These do not affect the modes.

## Results

MAC measures mode shape agreement, where 1 means identical shapes.

| Deck | Modes | Frequency error | MAC |
|---|---|---|---|
| 72-bar truss | 10 | 0.0000% | Not printed in `.f06` |
| Stepped beam | 10 | 0.0000% | 1.0000 |
| Stepped bar | 10 | 0.0000% | 1.0000 |
| Three element types | 10 | 0.0000% | Not printed in `.f06` |
| Mixed elements | 3 | +0.18% to +0.82% | 0.999 or better |
| Bolted shells | 2 | +12.44%, +2.78% | 0.997 or better |
| Flexible rod | 10 | Fatal error. With a manual shift: +0.01% to +1.49% | 0.988 or better |
| Rigid rod | 10 | Fatal error. With a manual shift, modes 1 to 7: 0.00% to +2.68% | 0.997 or better, modes 1 to 7 |
| AGARD wing | 8 | 0.00% to +4.49% | 0.981 or better |
| ESP plate | 4 | +7.04%, +74.72%, +2.96%, +4.41% | 0.659 at worst (mode 2) |

The two composite rows are from before the fixes for findings 5 and 6. On 2026-12-23 both rod models solved without a manual shift.

### After the two fixes

Laminate shear (finding 5) and curvature modes (finding 6) in the source, 2026-12-23. Every Sturm count is `VERIFIED`.

| Deck | Error by mode, % |
|---|---|
| ESP plate | 0.00, +0.01, 0.00, 0.00 |
| AGARD wing | +0.19, +0.26, +0.61, +0.58, +1.07, 0.00, +1.21, +1.02 |
| Bolted shells | +11.85, +0.83 |
| Mixed elements | +0.08, +0.15, +0.12 |
| Flexible rod | +0.05, +0.07, +0.55, +0.10, 0.00, +1.44, +0.86, +0.05, +0.19, +0.02 |
| Rigid rod | +0.05, +0.07, +0.55, +0.09, 0.00, +2.62, +0.11, +28.54, +3.86, +5.10 |

What is left on the bolted deck and the rods is mostly finding 3.

### What the audit fixes changed

| Quantity | Before audit | Now | Cause |
|---|---|---|---|
| Truss, beam, bar and three-element decks | 0.0000% | 0.0000% | No change |
| Mixed elements, modes 1 to 3 | +0.84, +0.24, +1.36% | +0.30, +0.18, +0.82% | Incompatible membrane modes (C-8), per the audit fix report |
| Bolted shells, mode 2 | +2.84% | +2.78% | C-8, per the audit fix report |
| Flexible rod, mode 3 | -0.84% | +0.61% | `PBEAM` neutral-axis offset (C-2) |
| Flexible rod, mode 5 | +0.19% | +0.01% | C-8 |
| Flexible rod, mode 6 | +0.22% | +1.49% | C-2 |
| Rigid rod, mode 6 | +1.86% | +2.68% | Not isolated |

The rod causes were confirmed by reverting one fix at a time in a temporary copy. Some errors grew because the old beam offset error had been hiding part of the shell stiffness error in finding 2.

MAC uses all six components per grid, except for the rod models, which use translations only. In metre units the rotations dominate the six-component value and hide the agreement.

The manual-shift results came from a temporary copy of the solver with the starting shift forced to -10. The project source was not changed.

## Findings

### 1. Rounding-level mass breaks the starting shift (bug, fixed)

Fixed since. The regression test is `msc_c1_rounding_level_mass_does_not_hide_the_modes`. The text below describes the solver at `49f2bd4`.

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

Audit round 2 did not address this. The same masses and the same shift are still present at `49f2bd4`.

**Proposed fix:** ignore rounding-level masses when computing `lam_diag_max`, and add a regression test with a tiny rotational mass. A temporary copy that ignored masses below `1e-20` of the largest one solved both models with no manual shift, with a `VERIFIED` count and the same frequencies. The largest remaining ratio was still 1.1e22, so the cutoff needs care: rotational and translational masses have different units.

### 2. Thin-skin modes are missing the bending correction (mostly fixed; mode 8 open)

Rigid rod modes 8 to 10 are local ripples in the 12-micron skin (`PSHELL` 10011). "Corrected" uses the residual bending flexibility in finding 3. Values are in Hz.

| Case | Mode 6 | Mode 8 | Mode 9 | Mode 10 |
|---|---|---|---|---|
| MSC | 152.6 | 215.7 | 275.4 | 278.0 |
| Solver, current | 156.7 | 277.3 | 286.2 | 292.2 |
| Solver, corrected | 151.4 | 204.3 | 274.1 | 277.7 |
| Corrected, error | -0.8% | -5.3% | -0.5% | -0.1% |
| MAC, corrected | 0.999 | 0.971 | 0.962 | 0.924 |

Without the correction, modes 8 to 10 do not pair with MSC by shape. Mode 8 is still 5.3% low with it, for a reason not yet found.

Drilling stiffness was first suspected, because `K6ROT = 1` also lowers these modes (226.4, 276.9 and 280.0 Hz). With the correction in place, `K6ROT = 1` makes both rod models worse: rigid rod mode 8 drops to 176.9 Hz and flexible rod mode 10 is lost. These results give no reason to change the default drilling stiffness.

### 3. Coarse `CQUAD4` bending is stiffer than MSC (fixed)

The bolted deck has one quad across each bending span. The mass matrix matches MSC, so the difference is in stiffness.

In this test each quad was subdivided while the mass stayed lumped at the original corners:

| Elements per quad side | Mode 1 (Hz) | Against MSC, 270.86 Hz |
|---|---|---|
| 1 | 304.56 | +12.4% |
| 2 | 281.95 | +4.1% |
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
| Bolted shells, mode 2 | 1269.99 Hz (MSC) | +2.8% | +1.4% |
| Flexible rod, mode 3 | 40.74 Hz (MSC) | +0.6% | +0.1% |
| Flexible rod, mode 6 | 133.58 Hz (MSC) | +1.5% | -0.15% |
| Flexible rod, mode 7 | 145.41 Hz (MSC) | +0.9% | -0.03% |
| Mixed elements, mode 3 | 125.79 Hz (MSC) | +0.8% | +0.8% |
| One-element torsion, square | 0.1802 Hz (theory) | 0.0% | -1.4% |

Before the audit fixes, the correction made flexible rod modes 3, 6 and 7 worse. With them, it improves all three.

`shell.rs` notes that a `RIGID_SHEAR_Q4` factor of 1 is MacNeal's residual bending flexibility and makes a supported 8x8 plate 3.5% low. That factor applies the flexibility to all of the shear, without equation 27, which limits it for twisting. The plate case has not been run with the full equations and should be part of the validation.

The paper also changes the twist (equation 17) and evaluates membrane shear at the element centre. Adding the twist change made the bolted and mixed decks slightly worse against MSC. The membrane change was not retested, because the C-8 incompatible modes now cover in-plane bending. Current MSC versions may differ from the 1978 element; the paper itself notes a later fix for skew angles above 20 degrees.

MSC values are for the original coarse mesh. No MSC results exist here for the refined meshes.

### 4. Mixed-element deck

Mostly explained by finding 6: the linear curvature modes reduce mode 3 from +0.82% to +0.12%, and all three missing terms together leave 0.05% to 0.08%. The remainder is not isolated. The tapered `PBEAM`, approximated by its average section, is a possible contributor.

### 5. `PCOMP` transverse shear is too stiff for unlike plies (fixed)

`pcomp_section` in `shell.rs` added the ply shear stiffnesses, `5/6 * sum(G t)`. That treats the plies as parallel, but transverse shear passes through them in series, so a soft ply governs.

The usual laminate formula takes the shear stress from equilibrium and equates the shear energy. For each direction, with `z` measured from the neutral plane:

```text
S(z) = integral of E z from the bottom face
K_s  = (EI)^2 / integral of S(z)^2 / G(z)
```

| ESP plate | Shear stiffness | Mode 2 (Hz) | Against MSC, 1.4399 Hz |
|---|---|---|---|
| Before, `5/6 * sum(G t)` | 816,667 | 2.5158 | +74.7% |
| Energy formula | 246,291 | 1.4401 | +0.02% |

For a single ply or a homogeneous plate the formula gives the same `5/6 G t`, so the wing does not change. The error matters for sandwich panels and for plies with very different stiffness, and grows with thickness. The ESP plate is an extreme case: 3.7 thick and 0.5 long.

The source version (`laminate_shear`) works in the laminate axes, so element numbering does not change the result. Each axis bends on its own, with the coupling of angled plies taken from their shear flexibility. That coupling was not tested against MSC.

### 6. `CQUAD4` lacks linear curvature modes (fixed)

The membrane part had four incompatible modes (QM6, fix C-8), but bending had none. In a bent element, nothing relieves the curvature across the bending direction caused by Poisson's ratio, or by off-axis plies. In an unsymmetric laminate the in-plane modes then also meet a bending part that cannot follow.

The test applied the same four modes to the curvatures, coupled through the full `A`, `B`, `D` matrix and condensed out in the element. It has no adjustable constant.

| ESP plate, error against MSC | Mode 1 | Mode 2 | Mode 3 | Mode 4 |
|---|---|---|---|---|
| Current | +7.04% | +74.72% | +2.96% | +4.41% |
| Laminate shear only | +4.13% | +0.02% | +2.33% | +0.40% |
| Curvature modes only | +3.37% | +74.43% | +0.71% | +4.16% |
| Both | 0.00% | +0.01% | 0.00% | 0.00% |

Agreement on all four modes with no fitted constant strongly suggests that MSC's element does something equivalent. This is inferred from results, not from MSC documentation.

### 7. AGARD wing: what the 4.5% is made of

Errors against MSC, in percent. "Shear correction" is finding 3's residual bending flexibility.

| Mode | MSC (Hz) | Current | + curvature modes | + shear correction | + 1% of it in twist |
|---|---|---|---|---|---|
| 1 | 9.584 | +0.46 | +0.19 | +0.12 | +0.04 |
| 2 | 38.160 | +0.37 | +0.26 | +0.26 | +0.10 |
| 3 | 49.520 | +1.23 | +0.61 | +0.48 | +0.22 |
| 4 | 91.719 | +0.81 | +0.58 | +0.43 | +0.22 |
| 5 | 120.101 | +2.28 | +1.07 | +0.97 | +0.52 |
| 6 | 138.931 | 0.00 | 0.00 | 0.00 | 0.00 |
| 7 | 153.762 | +2.42 | +1.21 | +0.83 | +0.58 |
| 8 | 178.918 | +4.49 | +1.02 | +1.57 | +1.11 |

With everything on, the lowest MAC rises from 0.981 to 0.999.

**Ruled out for the wing**

- **Mass:** total mass matches to all printed digits.
- **Membrane stiffness and material angle:** mode 6 is the only in-plane mode and matches to all printed digits. Reversing the ply angle moves mode 1 by 42%.
- **Drilling stiffness:** the deck sets `K6ROT` to 0.
- **Laminate shear (finding 5):** no effect with a single ply.

That leaves out-of-plane stiffness on a coarse mesh. Splitting each quad 2 x 2 with the mass held at the original grids cuts the largest error from 4.5% to 1.4%. Finer meshes then fall below MSC, by up to 3.3% at 8 x 8. MSC's own coarse mesh is therefore not converged either, so matching MSC and matching the exact answer are different targets here.

**The twist share.** Equation 27 in MacNeal's paper limits the correction in twisting. The value of 1% was chosen here to fit the bolted deck's second mode, not taken from MSC. At 4% the wing fits better (within 0.26% on every mode), but the bolted deck's second mode drops to -2.2%.

**Not explained.** No single value suits both decks. The remaining 0.0% to 1.1% on the wing probably comes from how MSC treats skewed quads or off-axis plies in the correction; the bolted deck has neither. Three variants for skewed elements were tried and none matched both decks. A one-element skewed MSC run would separate the two.

### All three terms on every shell deck

Largest error on any mode, against MSC:

| Deck | Current | Curvature modes + shear correction + laminate shear |
|---|---|---|
| Bolted shells | 12.44% | 0.03% |
| ESP plate | 74.72% | 0.01% |
| AGARD wing | 4.49% | 1.11% |
| Mixed elements | 0.82% | 0.08% |
| Flexible rod * | 1.49% | 0.19% |
| Rigid rod, modes 1 to 7 * | 2.68% | 0.82% |
| Rigid rod, modes 8 to 10 * | 28.55% | 5.30% |

\* Run without the 1% twist share or the laminate shear. The rods have no `PCOMP`, and a 4% twist share changed them by only 0.02%.

**Check against theory, not MSC.** A thin simply supported square plate still converges to the exact frequencies. This includes the supported 8x8 case that finding 3 left open:

| Mesh | Current, first four modes | With the terms |
|---|---|---|
| 8 x 8 | +1.7% to +7.1% | +0.6% to +4.4% |
| 16 x 16 | +0.4% to +1.6% | +0.1% to +0.7% |
| 32 x 32 | +0.1% to +0.3% | -0.1% to +0.1% |

A distorted mesh of the same plate also converges.

The results with all three terms came from a temporary copy of the solver.

## Second reference set

Added 2026-12-23, solver at `c81da9e`. The files and a repeatable harness are in `local_models/reference/` (ignored by git). `_harness/cases.json` lists every deck and any edit made to it.

```bash
.venv/bin/python local_models/reference/_harness/run.py istar pcrm9
```

With no names it runs all 49 cases, including the shell decks of the first set. Set `CLI` to compare another build.

Errors are absolute frequency errors against the `.f06`. Modes are paired by shape where the `.f06` prints shapes, otherwise by order. Rigid body modes are left out. "Corrected" is the test described in finding 8.

| Case | Source | MSC version | Features | Modes | Median | Max | Corrected, max |
|---|---|---|---|---|---|---|---|
| `istar` | [Zenodo 7017137](https://zenodo.org/records/7017137), CC-BY | 2018.2.1 | DLR composite wing, 1,574 `PCOMP`, `RBE3` | 15 | 2.81% | 9.41% | 1.01% |
| `pcrm9` | [Zenodo 6390714](https://zenodo.org/records/6390714), CC-BY | 2020 | Transport wing, `CQUAD4`, `CBEAM`, `RBE2`, `RBE3` | 30 | 0.14% | 12.22% | 13.55% |
| `bscw` | [NASA AePW-2](https://nescacademy.nasa.gov/workshops/AePW2/public/BSCW/analystsInfo) | 2012.1 | 8 `CQUAD4`, `CELAS1`, `CONM2` | 20 | 5.34% | 26.87% | 30.87% |
| `esp_wing` | EngineeringSketchPad | 2021.3 | 1,112 `CTRIA3`, `PCOMP` | 10 | 0.09% | 0.33% | 0.33% |
| `pazy_delft_flex`, `_rigid` | [AePW3-LDWG](https://github.com/UM-A2SRL/AePW3-LDWG) | 2021.1 | Pazy wing, Delft version | 10 each | 0.05%, 0.07% | 0.61%, 5.83% | 0.51%, 5.87% |
| `pazy_noskin_flex`, `_rigid` | AePW3-LDWG | 2017.1 | Pazy wing without skin | 10 each | 0.05%, 0.06% | 0.53%, 5.35% | 0.41%, 5.44% |
| `mirror_v3`, `_v4` | [VehiclesAero](https://github.com/Joeli20/VehiclesAero) | 2019 FP1 | 52,938 and 44,329 grids | 5 each | 0.19%, 0.52% | 0.39%, 0.56% | Not run |
| `placa2_vib`, `placa2`, `placa3_a`, `_b`, `_int` | [EUE](https://github.com/Yhnhex/EUE) | 2022.1 | Satellite trays, `CBUSH`, `RBE2` | 10 each | 2.59% to 7.10% | 7.32% to 9.48% | 2.13% to 9.93% |
| `bandeja_inf` *, `bandeja_sup` * | EUE | 2022.1 | Trays with stiffeners | 10 each | 4.85%, 3.71% | 6.48%, 5.38% | 3.56%, 0.88% |
| `microsat` * | EUE | 2022.1 | Full satellite, 3,951 grids | 10 | 2.85% | 7.37% | 1.86% |
| `microsat100` * | EUE | 2022.1 | Same, first 100 modes, effective mass | 100 | 4.40% | 17.96% | 6.77% |
| `viga2d` | EUE | 2022.1 | Shell tube | 10 | 0.02% | 0.81% | 0.10% |
| `viga1d` *, `ejemplo22` * | EUE | 2022.1 | `CBAR`; `ejemplo22` is free-free | 10, 4 | 0.02%, 0.71% | 0.04%, 2.20% | - |
| `viga2beam` | EUE | 2022.1 | `CBAR`, `RBE2`, `CONM2` | 10 | 0.00% | 0.00% | - |
| `stiff_plate_I`, `_II` | [SPAD](https://github.com/zhaowei0566/SPAD), MIT | 2012.2 | `CTRIA3` plate with stiffener | 10 each | 0.23%, 0.24% | 0.35%, 0.39% | 0.35% (I) |
| `kit_plate` | [KIT workbook 1](https://www.scc.kit.edu/scc/sw/msc/Nas102/prob01.pdf) | Not stated | 40 `CQUAD4` cantilever, `COUPMASS` | 5 | 1.27% | 2.02% | 2.03% |
| `boom`, `boom455` | [RoboticArm](https://github.com/LorenzoSekules/RoboticArm) | 2022.2 | `CBEAM`, `COUPMASS`, effective mass | 10 each | 0.03% | 0.11%, 0.12% | - |
| `blade000`, `025`, `050`, `100` | [DoubletLatticeMethod](https://github.com/kuhoon/DoubletLatticeMethod) | 2018.1 | `CBEAM`, `CONM1`, effective mass | 12 each | 0.00% | 0.00% | - |
| `flutter103wing` | DoubletLatticeMethod | 2018.1 | `CBEAM`, `CONM2`, `RBE2` | 10 | 0.00% | 0.00% | - |
| `tbeamode` | [NastranIOConvert](https://github.com/raiots/NastranIOConvert) | 2018.0 | `CBAR` | 10 | 0.00% | 0.00% | - |
| `sixbar` | VehiclesAero | 2019 FP1 | `CROD` | 8 | 0.00% | 0.00% | - |
| `ha144ds` | pyNastran | Not printed | MSC's HA144D aircraft, rigid body modes | 18 | 0.00% | 0.00% | - |
| `cofe_noreduction` | NASTRAN_CoFE | 2018.2 | `CBAR`, `GRDSET` | 10 | 0.00% | 0.00% | - |

\* Contains sections translated with approximate `J` and shear factors (`TUBE`, `BOX`, `I`, `I1`), so part of the error may come from the translation.

The Simcenter/NX runs are a separate check, not MSC: `nx_pyyeti1`, `nx_pyyeti2`, `nx_bertin_anti` and `nx_bertin_sym` match to 0.00%, `nx_mae` within 0.09% and `nx_rover` within 0.63%.

**Deck translations.** The harness rewrites cards the parser lacks, in a copy: `PBARL`, `PBEAML`, `CONM1` (only when it is an exact rigid mass), `EIGR` and `GRDSET`. For the boom, frequencies extrapolate to a shear factor near 6/7 instead of the 0.9 used, which accounts for its residual.

**Licences.** Except where the table says otherwise, GitHub reports no standard licence for these repositories. Keep the files out of git.

### 8. The coarse `CQUAD4` bending error is common (finding 3 confirmed, fixed)

The first set had few decks that exposed this. Here it is the main error on ISTAR and on all the satellite decks, always on the high side.

The text below describes the first test, before the fix. In a scratch copy, MacNeal's residual bending flexibility was put in series with the transverse shear of every `CQUAD4`, without the twist limit of equation 27. The mean error went from +4.1% to -0.5% on ISTAR, +3.2% to -0.9% on the satellite and +7.4% to -1.9% on `placa2`. The results are now mostly low, which is expected without the twist limit. It is not a finished fix: `bscw` and `placa3_a` get worse at their maximum.

### 9. Drilling stiffness is weaker than MSC's (new, open)

Mode 3 of `bscw` is in-plane rotation held only by drilling stiffness: it scales with the square root of `K6ROT`, and the neighbouring modes do not move. At `K6ROT = 100` the solver gives 107.8 Hz and MSC 126.9 Hz, so MSC's drilling stiffness is about 1.39 times ours on this mesh. One deck is not enough to fix the formula. Raising `K6ROT` to 139 on `mirror_v4` changes its modes by under 0.1%, so this does not explain that deck's -0.5%.

### 10. Effective mass fractions use a different denominator

These are the first MSC effective mass references. MSC divides by the mass left after constrained DOFs are removed (`A-SET RIGID BODY MASS MATRIX`). Dividing the solver's effective mass by total mass gives lower fractions: for `blade000` the ratio is 0.9241, which equals 0.879091 / 0.951292. After that scaling the four-digit fractions agree on `blade000` and `blade050`, and within 0.004 on `boom`. On the satellite the totals over 100 modes agree within 0.001, but single modes differ because close modes change order.

### 11. Input that MSC accepts and the parser did not (fixed)

| Input | Decks | Effect before |
|---|---|---|
| `CONM2` or rigid element sharing an ID with another element | `bscw`, `ha144ds`, `pazy_delft_rigid` | Fatal 2101, duplicate element ID |
| `AUTOSPC(NOPRINT)` with no `=` | `bscw` | Fatal 2101 |
| Large-field `GRID` with the `*` in column 8 | `esp_wing` | Card skipped with a warning |

All three are now read, and these four decks run without the edits they needed, with the same frequencies.

- A `CONM2` or a rigid element may share its ID with an element of another kind. The solver gives a warning that names the shared IDs, as they are often a mistake from merging files. Two masses, two rigid elements or two structural elements with the same ID are still fatal, since no deck here shows MSC accepting that.
- `AUTOSPC` alone means `YES`. `PRINT`, `NOPRINT`, `PUNCH` and `NOPUNCH` are accepted and have no effect: the solver still reports what it constrains. Options that change the solution, such as `EPS` or `MPC`, are still fatal.

### Not explained

- `pazy_*_rigid` mode 8 is 5.4% to 5.8% low, with or without the correction. It is the same symptom as rigid rod mode 8 in finding 2, now on two more models.
- `pcrm9` is within 0.3% up to mode 21, except mode 18 at -0.7%, then up to 12% off. Its `.f06` has no shapes, so some of those modes may be paired wrongly.
- Both mirrors are 0.1% to 0.6% low.

### Found but not used

- Yhnhex/EUE `ejemplo2_m0`: massless bar with an undefined rotation. The solver stops with fatal 9137, which looks right.
- DoubletLatticeMethod "coupled" blades: `CONM1` matrices that `CONM2` cannot represent. Needs real `CONM1` support.
- SPAD 2019 plates: preloaded modes, which need differential stiffness.
- Matran semispan wing: the main deck with the constraints is not published.
- AePW3-LDWG Technion "Skin1" models: same first frequencies as the flexible and rigid rods above.
- [HIRENASD](https://c3.ndc.nasa.gov/dashlink/resources/489): listed with a deck and `.f06`, but the site did not respond.

## After the residual bending fix

`CQUAD4` now has the residual bending flexibility in series with its transverse shear (`q4_shear_stiffness` in `shell.rs`). Median and maximum absolute error, in percent, old solver against new:

| Case | Before, median / max | After, median / max |
|---|---|---|
| `istar` | 2.81 / 9.41 | 0.43 / 0.79 |
| `placa2_vib` | 5.90 / 7.32 | 0.00 / 0.04 |
| `placa2` | 7.10 / 9.48 | 0.16 / 0.22 |
| `placa3_a` | 2.59 / 7.90 | 0.00 / 0.03 |
| `placa3_b` | 6.29 / 8.26 | 0.00 / 0.29 |
| `placa3_int` | 5.14 / 8.78 | 0.03 / 0.05 |
| `bandeja_inf` | 4.85 / 6.48 | 0.20 / 0.48 |
| `bandeja_sup` | 3.71 / 5.38 | 0.22 / 0.49 |
| `microsat` | 2.85 / 7.37 | 0.04 / 0.08 |
| `microsat100` | 4.40 / 17.96 | 0.02 / 0.45 |
| `kit_plate` | 1.27 / 2.02 | 0.16 / 0.29 |
| `bolted` | 6.34 / 11.85 | 0.05 / 0.11 |
| `agard` | 0.60 / 1.21 | 0.07 / 0.25 |
| `mixed` | 0.12 / 0.15 | 0.08 / 0.08 |
| `esp_plate` | 0.00 / 0.01 | 0.00 / 0.00 |
| `viga2d` | 0.02 / 0.81 | 0.03 / 0.08 |
| `rod_flex` | 0.08 / 1.44 | 0.01 / 0.19 |
| `rod_rigid` | 0.33 / 28.54 | 0.02 / 5.31 (mode 8) |
| `pazy_delft_flex`, `pazy_noskin_flex` | 0.05 / 0.61, 0.05 / 0.53 | 0.02 / 0.17, 0.01 / 0.24 |
| `pazy_delft_rigid`, `pazy_noskin_rigid` | 0.07 / 5.83, 0.06 / 5.35 | 0.02 / 5.85, 0.02 / 5.41 (mode 8) |
| `bscw` | 5.34 / 26.87 | 0.00 / 15.04 (mode 3, finding 9; the others 0.30) |
| `pcrm9` | 0.14 / 12.22 | 0.03 / 1.40 |
| `nx_rover` (Simcenter/NX) | 0.17 / 0.63 | 0.00 / 0.00 |
| `mirror_v3`, `mirror_v4` | 0.19 / 0.39, 0.52 / 0.56 | 0.22 / 0.43, 0.56 / 0.61 |

Models without `CQUAD4` did not change.

**The form used.** The MITC4 shear along each direction is split into its average and the difference between opposite edges.

- The average gets the full residual flexibility, `L^2 / 12 D` on a rectangle, with `D` taken in the element's natural axes. Using the tangent direction instead was worse on the skewed AGARD wing (1.3% against 0.6% at the same twist share).
- The difference, which carries twist, gets 0.025 of it, with the side *across* the direction in place of `L`. Using `L` itself, the bolted deck (aspect ratio 6 to 10) and the square-element decks wanted different shares, the conflict noted in finding 7. With the opposite side, one value suits all of them.

**The value 0.025 is fitted, not taken from MSC documents.** It was chosen from 0.02 and 0.025 for this form, after a wider scan (0 to 0.04) of simpler ones. That `bscw` and the trays agree to about 0.01% on most modes suggests MSC does something equivalent.

**Against theory.** The element still converges on regular, distorted, stretched and 45-degree skewed meshes. A one-element cantilever is now exact at zero Poisson's ratio. A coarse mesh with lumped mass can move away from theory, because the stiffness error used to offset part of the mass error:

| Thin supported square plate, modes 1 and 2 | Before | After |
|---|---|---|
| 8 x 8, lumped mass | -1.28%, -0.72% | -1.83%, -2.50% |
| 16 x 16, lumped mass | -0.37%, -0.23% | -0.60%, -0.79% |
| 32 x 32, lumped mass | -0.11%, -0.07% | -0.20%, -0.25% |
| 8 x 8, consistent mass | +1.28%, +5.85% | +0.72%, +3.95% |
| 16 x 16, consistent mass | +0.27%, +1.36% | +0.04%, +0.80% |

The guard `audit2_c18_rigid_shear_keeps_plate_accuracy` allowed 0.5% on the 16 x 16 lumped plate. It now allows 1%, and also checks consistent mass.

**Found on the way.** A material sweep of a free model that asks for fewer modes than there are rigid body modes could fail to flag one as rigid. Fixed in `sweep.rs`.

## Coverage gaps

- Effective mass and free-free models are now covered by the second set.
- No solid-element (`CHEXA`, `CTETRA`) MSC deck beyond the mixed-element one.
- Five more MSC or Simcenter pairs were found but need cards the parser lacks: `GRDSET`, `ASET`, `PBARL`, `PBEAML`, `CMASS1` and `PMASS`. The parser skips `GRDSET` and `ASET` with only a warning, which would silently change the model.

## Next steps

1. Find why mode 8 stays about 5% low on the rigid rod and both rigid-tip Pazy wings.
2. Compare drilling stiffness on a second mesh before changing it (finding 9).
3. Find why the two mirrors are 0.1% to 0.6% low.
4. Add `GRDSET`, `ASET`, `PBARL`, `PBEAML` and `CONM1` support.
