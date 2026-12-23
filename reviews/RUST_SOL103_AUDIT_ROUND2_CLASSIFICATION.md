# Classification of the consolidated SOL 103 review (C-1 to C-20)

- Commit `b461b85`. Own release build; nothing in the repository was changed.
- Paths are relative to `rust/crates/`. "Plan" is `docs/RUST_SOL103_IMPLEMENTATION_PLAN.md`.
- The scripts and decks used were working files and are not kept in this repository.
- **Source labels.** *Autodesk page* and *Altair page* mean I fetched the page. *Search summary* means I saw only a summary of it. *Memory* means not looked up. No MSC manual text and no NASTRAN run was available.
- Buckets: 1 true bug, 2 valid but out of scope, 3 false positive, 4 unverified.

## 1. Table

| ID | Bucket | Severity | Reason |
|---|---|---|---|
| C-1 | 1 | Critical | Unstabilized shear penalty locks CTRIA3: 79.97 Hz against 49.17 Hz |
| C-2 | 1 | Critical | Shear is wrongly moved to the neutral axis: 19.21 Hz against 38.98 Hz |
| C-3 | 1 | Critical | STATSUB, K2GG, `METH=` and others are dropped with no message |
| C-4 | 1 | High | Mode lists have gaps; exit code 0 and empty stderr |
| C-5 | 1 | High | Fixed rcond limit rejects a correctly supported model |
| C-6 | 1 | High | Fixed, unit-dependent limit gives a false FAIL |
| C-7a | 1 | High | SPC1 THRU with gaps is valid input but is fatal |
| C-7b | 4 | - | OMIT1 THRU: no documented rule found |
| C-8 | 1 | High | Element formulation, not a coding slip; misses the plan's "free of locking" goal |
| C-9 | 1 | High | Duplicate IDs silently change the answer (3x in frequency here) |
| C-10 | 1 | Medium | Offset stiffness with un-offset mass; CG wrong by the full offset |
| C-11 | 1 | Medium | Bending stress uses the wrong material; none returned if MID1 is blank |
| C-12 | 1 | Low | Invents NU = 0.3 where the documented rule gives 0.0 |
| C-13a | 1 | Medium | Blank EIGRL returns 100 or 330 modes, not the lowest root |
| C-13b | 1 | Medium | The same card is fatal with coupled mass above 500 DOF |
| C-14a | 2 | Low | One EIGRL and no METHOD: the only possible card is used |
| C-14b | 1 | Low | Several EIGRLs and no METHOD: all are ignored silently |
| C-15 | 1 | Medium | A continuation joins a card other than the one above it |
| C-16 | 1 | Medium | Refuses a published benchmark mesh that is integrable |
| C-17a | 2 | - | Round-off in a double-precision K; my independent FE code shows it too |
| C-17b | 1 | Medium | The f06 quality figure looks perfect when a mode has no correct digits |
| C-18 | 1 | Medium | The shear penalty adds avoidable round-off: -1.7 % at 1 mm elements |
| C-19a | 1 | Low | Requested tables are absent from the f06 without notice |
| C-19b | 1 | Low | SPOINT rows are missing, contrary to the function's own doc comment |
| C-19c | 1 | Low | Fixed decimals lose the mass, which the npy output does not hold either |
| C-20 | 1 | Low | MPC component `23` is read as `2`; it should be rejected |

No point is a false positive. I tried to rebut each one; the closest calls are C-8, C-10, C-14a, C-16 and C-17.

## 2. Points

### C-1: bucket 1, Critical
A blank MID3 means no transverse shear *flexibility*, so the result should approach Kirchhoff theory. (Search summaries: an MSC slide deck says "no transverse shear flexibility", and Altair describes a high penalty. Autodesk's wording differs.) The code comment at the top of `shell.rs` states the same intent. The `None` branch of `shear_matrix` ignores `stenberg_h2`, which the `Some` branch uses.

Simply supported 1 m x 10 mm plate, exact 49.17 Hz:

| Mesh | CTRIA3, blank | CTRIA3, MID3=1 | CQUAD4, blank |
|---|---|---|---|
| 8x8 | 98.38 | 49.12 | 48.76 |
| 16x16 | 79.97 | 49.03 | 49.07 |
| 32x32 | 62.38 | 49.03 | 49.15 |

PCOMP without G1Z/G2Z gives the same 79.97 Hz. All runs are VERIFIED with no warning. Confidence: high.

### C-2: bucket 1, Critical
In beam theory the bending energy is EI(v_s'')^2, with v_s the deflection of the shear-centre line. The neutral-axis offset only enters the axial strain: u_na = u + N2*theta_y - N1*theta_z. The code applies the full rigid link, which also adds theta_x to v and w. That N1/N2 are measured from the shear centre, and that shear acts there, comes from a search summary and memory; Altair's page gives only "(y,z) coordinates of neutral axis".

- Tip mass, N2 = 0.02: 19.2065 Hz. Theory: 38.9848 Hz. N2 = 0 gives 38.9848 Hz.
- Adding a false compliance N2^2*L/(GJ) to the theory gives 19.2065 Hz, which identifies the cause exactly.
- 1 and 8 elements agree, so it is not mesh error.
- The recovered torque is about 1e-13 while the tip twists 11.97 rad per 0.316 m of deflection: internally inconsistent.
- With distributed mass at the centroid, N2 = 0 and N2 = 0.02 give identical frequencies (14.33, 42.98, 71.55 Hz). The physical bending-torsion coupling is therefore lost as well.

Confidence: high.

### C-3: bucket 1, Critical
`case_control.rs:210` is `_ => {}`; lines with no `=` never reach the match at all. The plan lists the supported commands, so not supporting STATSUB is in scope. Saying nothing is not.

- Preload deck: both subcases give 23.453 Hz; theory with 20 kN tension is 61.11 Hz. Only the FORCE card is mentioned.
- `METH=2` gives 0.503, 5.033, 15.099 Hz; `METHOD=2` gives 5.033, 15.099 Hz.
- STATSUB, K2GG, M2GG, NSM and an invented `BOGUS=3` all give an empty stderr.

The four-letter abbreviation rule is from a search summary of Autodesk's Case Control page. Confidence: high on the silence; medium-high on abbreviations.

### C-4: bucket 1, High
Sparse against dense on the same matrices; the solver's own Sturm count agrees with dense.

| Request | Result |
|---|---|
| Free 20x20, V2=5000 | 118 of 188, first loss at position 24 |
| Free 20x20, ND=100 | wrong from position 90 (2284.20 against 2248.63 Hz) |
| Clamped 12x12, ND=150 | wrong from position 149 |
| 12x12, x=0 clamped and opposite edge supported, ND=120 | wrong from position 112 |
| Free 20x20, ND=40; clamped 12x12, ND=100, 120, 200; clamped 24x24, ND=20, 50, 100 | correct, VERIFIED |

UNCERTIFIED is honest but appears only on stdout and in one f06 line. At ND=120 a 12x12 plate is correct when clamped on x=0, but reviewer B's deck, clamped on another edge, is wrong from position 109. Which requests fail is therefore hard to predict. The regression test for prior finding 11 checks only ND values that happen to work. I did not test the stated cause (small search space); it rests on the reviewers' experiments. Confidence: high on behavior, medium on cause.

### C-5: bucket 1, High
The rcond of a beam's K_ll falls roughly as n^-4, so a fixed 1e-11 limit measures mesh fineness.

| Free 10 m beam | rcond | Result |
|---|---|---|
| 300 elements | - | PASS, epsilon 1.1e-12 |
| 400 | 4.0e-12 | fatal |
| 800 | 2.5e-13 | fatal |
| 400, SUPORT 123 only (truly singular) | 2.6e-18 | fatal, correct |
| 100, SUPORT 12345 only (truly singular) | 8.5e-19 | fatal, correct |

Valid and singular models are five orders apart, so a better limit exists. Without SUPORT, 400 elements give 1.80309 and 2.54996 Hz, matching theory. Confidence: high.

### C-6: bucket 1, High
`max|X| / max diag(K_rr)` mixes forces and moments. In mm the moment terms carry a lever arm of L^2 = 1e6, so noise is inflated.

| Free 1 m beam | mm units | SI units |
|---|---|---|
| 40 elements | 1.0e-11 | 2.8e-15 |
| 100 | 1.165e-10, FAIL | 5.6e-15 |
| 300 | 6.6e-9, FAIL | 5.6e-14 |

A real 1e-3 N/mm ground spring gives 4e-7 at 100 elements. A 1e-6 N/mm spring gives 1.8e-9 at 20 elements, *below* the noise at 300. Raising the constant alone therefore hides real grounding. The verdict is wrong but the frequencies are right; High fits "a check is misleading". Confidence: high.

### C-7a: bucket 1, High. C-7b: bucket 4
Autodesk ("will be skipped") and Altair (end points must exist, those between need not) agree, both from search summaries. `SPC1,1,3,2,THRU,5` without grids 3 and 4 is fatal; the list form `2,5` runs (19.741 Hz). An explicitly listed missing grid is also fatal, and that should stay. The clear message limits harm, but valid preprocessor decks do not run.

C-7b: OMIT1 uses the same expansion, but I found no statement of its rule. **What would decide it:** the OMIT1 remarks in the MSC Quick Reference Guide, or one run with a gap. Confidence: high (a).

### C-8: bucket 1, High
This is the textbook bilinear membrane, coded correctly. For one element of aspect ratio a, theory gives a stiffness ratio (1 + a^2(1-nu)/2)/(1-nu^2). That predicts displacement ratios of 0.0933 (a=5) and 0.674 (a=1); I measured 0.0934 and 0.677.

I still put it in bucket 1. The plan's Phase 3 goal is elements "free of locking", and it lists CTETRA4 and CPENTA6 as locking exceptions but not CQUAD4. CHEXA8 was given incompatible modes for exactly this reason. An engineer meshing a web one element deep gets a frequency 3.3 times too high, with no warning. The published comparison (Altair 0.992) is the reviewers' reading; I did not reopen it. Convergence: 0.286 (12x1), 0.891 (60x2), 0.970 (120x4). Confidence: high on numbers, medium on bucket.

### C-9: bucket 1. Severity settled at **High**
Evidence: a duplicate PBAR changes 19.74 to 59.22 Hz; a duplicate MAT1 gives 19.85 Hz; a duplicate EIGRL returns one mode instead of two. All are silent. A duplicate GRID is fatal.

Why High and not Medium: "the deck is invalid" explains why no answer is right, not why one should be reported as VERIFIED. ID clashes from merged or INCLUDE files are ordinary, and INCLUDE is a supported feature. The solver already stops for grids and elements, so users will assume the check exists. Not Critical, because the input is wrong. Altair's page calls a repeated unique ID an error, but allows duplicate removal for base MAT/property cards. Confidence: high.

### C-10: bucket 1, Medium
Moving the reference plane of a free plate cannot change its elastic frequencies, and the CG must move with the mass.

| Free 1 m plate, first three elastic modes | Lumped | COUPMASS 1 |
|---|---|---|
| t=10 mm, no offset | 32.13, 45.64, 57.32 | 33.07, 48.66, 60.89 |
| t=10 mm, offset t | 32.10, 45.53, 57.19 | unchanged |
| t=10 mm, offset 10t | 29.11, 37.47, 47.45 | unchanged |
| t=50 mm, offset t/2 | 158.04, 224.15, 281.21 | unchanged |
| t=50 mm, no offset | 159.10, 227.50, 285.16 | 163.37, 241.24, 301.41 |

"Unchanged" means within 0.04 %. CG z stays 0 for every lumped case. PCOMP with Z0 = 50 mm has the same fault (31.12 against 32.13 Hz). "Documented" does not excuse it: lumped CBAR in this solver does include offsets (CG 0.2 m, frequencies unchanged). Medium because the frequency error is at most about 1.7 % at half-thickness offsets here, although the CG is always wrong. Altair's page says offset applies to all element matrices (search summary); MSC's lumped behavior is unknown. Confidence: high on physics.

### C-11: bucket 1, Medium
Surface bending stress must equilibrate the moment, which MID2 carries. With MID2 fixed, all three runs give 9.44660 Hz. Stress x is 6.600e8 Pa with MID1=2, 3.300e8 with MID1=1, and empty with MID1 blank; stderr is empty. Confidence: high.

### C-12: bucket 1, Low
Autodesk and Altair (search summaries) both say G and NU blank are both set to 0.0. The solver matches the explicit NU=0.3 answer (13.959 Hz) instead of NU=0 (15.915 Hz), silently. Low because the input omits a required constant, but the invented value should not be silent. Confidence: high on behavior, medium on MSC.

### C-13: both parts bucket 1, Medium
Autodesk's EIGRL page (Remark 6) says "Lowest root" when V1, V2 and ND are blank.
- **a.** 10x10 plate, lumped: 100 modes sparse and 330 dense, both VERIFIED.
- **b.** Coupled mass: fatal in the default (sparse) path, 550 modes dense.

The extra modes are correct; the harm is that behavior changes at 500 DOF and that a valid card is fatal. Confidence: high.

### C-14a: bucket 2. C-14b: bucket 1, Low
Autodesk's EIGRL Remark 1 says the set must be selected with METHOD, so both decks are incomplete.
- **a.** With one EIGRL there is no other choice the user could have meant. The deck returns exactly what that card asks for, so nobody gets a wrong answer. A warning would be courteous.
- **b.** With two, neither is used and three modes come back instead of the one or two requested, without a message. This is also how `METH=2` (C-3) fails.

Confidence: high.

### C-15: bucket 1, Medium
Altair's page says fields 10 and 1 are ignored and a continuation belongs to the *previous* entry. For a bare `+`, this solver instead searches a map of open tags. With a stray `+` on GRID 2, a later CONM2 loses its inertia: only 5.033 Hz is returned. Without it, 2.251 and 5.033 Hz, matching theory. A stray *named* tag (`+A1`) does no harm. Medium because a stray `+` is uncommon, but the loss is silent. Confidence: high on behavior, medium-high on the MSC rule.

### C-16: bucket 1, Medium
My own Jacobian code gives, for element 3, a corner value of -1.5813e-3 and a Gauss minimum of +6.335e-3. All seven elements have positive Gauss values, and the volumes sum to 1. The stiffness uses only Gauss points, so the element is computable. This is a published benchmark: Altair's page reports first-order CHEXA agreeing with the reference on it. The plan also describes Jacobian-sign checks as *warnings* (for CTETRA10). I did not rerun the reviewer's modified build that passes the patch test.

What remains unknown is MSC's own rule. If MSC also refuses this mesh, this becomes bucket 2; one run of the deck would settle it. Confidence: medium.

### C-17: split
**a. The precision limit: bucket 2.** I wrote a separate double-precision beam code. For my 1 m cantilever (theory 8.1538 Hz) it is accurate at 1,000 elements (8.15387) and wrong at 8,000 to 8,005 (8.30, 8.29, 7.90 Hz). Any solver that stores K in double precision shares this. It needs elements around 0.1 mm long in a 1 m beam, or extreme stiffness jumps, so it is outside what this codebase can reasonably fix.

**b. The hidden warning sign: bucket 1, Medium.** The plan (section 3.1, item 4) requires a mode-relative residual of at most 1e-6 for elastic modes. The code adds a floor and a waiver, then prints only the global figure.

| Reviewer B's deck | Exact FE (my 50-digit solve) | Solver, default path | Residual (mode 1) |
|---|---|---|---|
| 1 mm bar, EI x 1e6 | 12.634 | 12.349 VERIFIED | 5e-19 |
| 0.01 mm bar, EI x 1e3 | 12.632 | **0.000** VERIFIED | 5e-18 |
| four 10 mm bars, EI x 1e9 | 12.706 | false fatal 9137; sparse gives 15.979 VERIFIED | 2e-18 |

For my 8,005-element beam, mode 2 is 14.65 Hz against 16.31, with a printed residual of 6e-19. The estimate `eps*sum(K_ii phi_i^2)/lambda` is 4e-4 at 1,000 elements and about 1.7 at 8,000 to 8,005, so a warning is feasible.

**Caution for test writers:** with COUPMASS 1, a very stiff short bar also has a very large polar inertia (rho*(I1+I2)). It creates a real low torsion mode (3.52 Hz in one of my decks) that looks like this bug. Compare bending modes only. Confidence: high.

### C-18: bucket 1, Medium
Strip 1 m x 50 mm x 1 mm, nu = 0, theory 0.83552 Hz (E = 2.1e11):

| Element size | Blank MID3 | MID3 = 1 |
|---|---|---|
| 10 mm | 0.83550 | 0.83549 |
| 2.5 mm | 0.83674 | 0.83551 |
| 1 mm | 0.82127 (-1.7 %) | 0.83550 |

The size of the error varies between decks (the review saw -5.2 % in one and -3.8 % in another), as round-off does. Unlike C-17a it is avoidable, because the penalty `1e3*12*D/area` creates it. Confidence: high.

### C-19: all bucket 1, Low
- **a.** SPCFORCES, ELFORCE, STRESS and MEFFMASS requests produce no tables and no notice. The plan's Step 12 lists OQG1, OEF1 and MEFFMASS as f06 sections.
- **b.** npy holds 0.75 and 0.5 for SPOINTs 10 and 11; the f06 has no such rows. The `write_f06` doc comment promises "every mode and grid/SPOINT".
- **c.** A mass of 4.565e-5 t prints as 0.000046. **Correction to the review:** "the npy output is correct" does not cover this. The exported arrays contain no total mass, CG or inertia, so CLI users have no better source among the npy files.

No computed value is wrong. Confidence: high.

### C-20: bucket 1, Low
Altair and Autodesk (search summaries) limit the field to one digit, 0 to 6. Components `2` and `23` give identical results (1.592, 1.838, 2.251 Hz), and `32` does as well in my symmetric deck. Silent, but it needs an input error. Confidence: high.

### Seen in passing, not in the review
`FORCE=ALL` on a CQUAD4 model returns an empty `oef_values` with no notice (C-11 deck). I did not investigate it.

## 3. Test values and ordering

| ID | Expected value | Independent source | Tolerance |
|---|---|---|---|
| C-1 | 49.17 Hz, 16x16 CTRIA3, blank MID3; same for PCOMP without G1Z/G2Z | pi*sqrt(D/(rho t)), E=2.1e11, nu=.3, rho=7850 | 2 % |
| C-2 | 38.9848 Hz and zero tip twist | sqrt(3EI1/(mL^3))/2pi | 1e-6 relative; twist below 1e-9 |
| C-3 | An error or warning naming the command; `METH=2` gives 5.0329, 15.0988 Hz | sqrt(k/m)/2pi | 1e-6 |
| C-4 | 188 modes (free 20x20, V2=5000); mode 90 = 2248.63 Hz (ND=100) | Dense path plus Sturm count | exact count; 1e-5 |
| C-5 | 1.80309, 2.54996 Hz and PASS at 400 elements; SUPORT 123 still fatal | (4.7300)^2/2pi*sqrt(EI/(rho A L^4)) | 1e-4 |
| C-6 | PASS at 100 and 300 elements, in mm and SI; FAIL with a 1e-3 N/mm ground spring | A free beam has six stress-free motions | verdict |
| C-7a | Same frequencies as `SPC1,1,3,2,5`; an explicitly listed missing grid still fatal | Autodesk/Altair rule | 1e-12 |
| C-8 | 0.4843 Hz, 6x1 mesh of the 6 x 0.2 x 0.1 beam | L^3/3EI + L/(kGA) with a 1 kg tip mass | 5 % (owner to confirm) |
| C-9 | Fatal, naming the card and ID | Autodesk/Altair | - |
| C-10 | Lumped frequencies with offset equal those without; CG z = ZOFFS | Reference-plane invariance | 1e-4; CG 1e-9 |
| C-11 | Stress x is 6.600e8 Pa for MID1 = 2, 1 and blank, MID2 = 2 | sigma = 6M/t^2; only MID2 carries M | 1e-6 |
| C-12 | Depends on the decision in section 4 | Autodesk/Altair | - |
| C-13 | Exactly 1 mode, 8.446 Hz lumped and 8.479 Hz coupled, dense and sparse | Autodesk Remark 6; ND=1 run | exact count; 1e-6 |
| C-14b | A message; no silent "all modes" | Autodesk Remark 1 | - |
| C-15 | 2.2508 and 5.0329 Hz | sqrt(1000/5)/2pi, sqrt(1000/1)/2pi | 1e-6 |
| C-16 | Mesh accepted; linear displacement field reproduced | Constant-strain patch test | 1e-10 |
| C-17b | Warning on the 0.01 mm bar deck; none at 1,000 uniform elements | Exact FE 12.632 Hz | presence |
| C-18 | 0.8355 Hz, 1000x50 strip, blank MID3 | 1.8751^2/2pi*sqrt(E t^2/(12 rho)) | 0.2 % |
| C-19 | Tables or a notice; SPOINT rows 0.75, 0.5; mass 4.565e-5 | npy output; hand sum | printed digits |
| C-20 | Fatal for `23` and `32` | One digit, 0 to 6 | - |

For C-11, also test with ZOFFS, because recovery must combine the MID1 membrane strain at mid-surface with the MID2 curvature term.

**Shared code and order**
1. **C-3 first**, then C-14b and C-13: `METH=` falls through to the C-14 default, which is the C-13 "all modes" request.
2. **C-1 and C-18 together**: the same line of `shear_matrix`. Lowering the penalty for C-18 alone may leave C-1 unfixed, and raising it worsens C-18. Keep both tests, and recheck CQUAD4 with blank MID3.
3. **C-8 after C-1/C-18, and C-11 with or after C-8**: if C-8 adds incompatible modes, stress recovery must include them.
4. **C-10 separately, after the shell stiffness work**: apply the offset only when it is nonzero, or the 1e-37 mass leak recorded in the plan (Phase 5) returns. An offset lumped mass is no longer diagonal, so the massless-DOF detection needs testing too.
5. **C-5 and C-6 together**: both are in `rbmg.rs`. C-5 must come first for 400-element models, which never reach the C-6 check.
6. **C-4 before C-17b**: both change `multi_shift.rs` status and residual code, and C-4 affects which modes are checked.
7. **C-9, C-12, C-15, C-20, C-7a**: independent parser fixes. C-7a shares the THRU helper with SPOINT, OMIT1, RBE2 and prior finding 23, and must keep the "explicit ID missing" error.
8. **C-2, C-16, C-19**: independent. For C-2, change the stiffness offset only; the mass offset is correct.

## 4. Decisions for the owner

- **C-10:** changes a documented policy (plan Phase 3 and the `shell.rs` comments). Recommended: include the offset. MSC's lumped behavior is unknown.
- **C-8:** changes the documented MITC4 membrane, and moves every CQUAD4 in-plane result, including the FV32 gate. Alternative: document the limit and warn. I recommend changing the element.
- **C-3:** fatal or warning? Recommended: fatal for commands that change the model (STATSUB, K2GG, M2GG, NSM), a warning for the rest. A blanket fatal would reject harmless lines such as ECHO and SET.
- **C-4:** if modes are still missing after a better search, is the result an error or a loud warning?
- **C-5, C-6:** the 1e-11 and 1e-10 limits are documented in `docs/step07_suport_rbmg.md` and shared with `sol103_beam.py`. Should the Python reference change too?
- **C-9:** should *identical* duplicates be accepted? Altair allows some; a plain fatal is simplest.
- **C-12:** apply the documented zeros (which leaves no torsional stiffness), stop, or keep 0.3 with a warning? I recommend stopping with a clear message.
- **C-13:** the core and Python API treat blank as "all modes". Recommended: apply "lowest root" only to parsed EIGRL cards.
- **C-14:** is a missing METHOD fatal, or a warning when there is only one EIGRL?
- **C-16:** turn the corner check into a warning, without knowing MSC's rule?
- **C-17b:** warning only, or should VERIFIED change? I recommend a warning; VERIFIED certifies the mode count.
- **C-19a:** write the tables, or print a notice that they are only in npy, OP2 or binary output?
- **C-7b:** needs the OMIT1 rule before any change.
