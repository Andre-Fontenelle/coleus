# Consolidated adversarial review: Rust SOL 103 solver

- Commit: b461b8531ef0f97d889579482d69f834ec739017
- Method: two independent reviews, then two critique rounds. No code was changed.
- Paths are relative to `rust/crates/`. Full decks, numbers and disproof attempts
  are in the source files listed at the end, under the original IDs.
- "Rerun" means the coordinator also ran the behavior separately from the
  reviewers. It confirms what the solver does, not that the behavior is wrong.
- No real NASTRAN run was available. Claims about NASTRAN rest on other vendors'
  documentation or memory, as noted.

| ID | Severity | Source | Rerun | Title |
|---|---|---|---|---|
| C-1 | Critical | A-2, B-1 | yes | CTRIA3 with blank MID3 (or PCOMP plies without G1Z/G2Z) locks |
| C-2 | Critical | A-1 | yes | CBEAM neutral-axis offset adds false twist |
| C-3 | Critical | A-4, B-3 | yes | Unrecognised Case Control commands are dropped silently |
| C-4 | High | B-2, A-10 | yes | Sparse eigensolver returns lists with modes missing |
| C-5 | High | A-5 | yes | SUPORT rcond limit is fatal for valid fine meshes |
| C-6 | High | B-5 | yes | SUPORT epsilon check gives a false FAIL |
| C-7 | High | A-6 | yes | SPC1 THRU is fatal when the range has gaps |
| C-8 | High | A-7 | yes | CQUAD4 is far too stiff in in-plane bending, one element deep |
| C-9 | Disputed: Medium (A) / High (B) | A-8, B-4 | yes | Duplicate property, material and EIGRL IDs: last card wins silently |
| C-10 | Medium | A-3 | yes | Shell ZOFFS is ignored in the default lumped mass |
| C-11 | Medium | A-9 | yes | PSHELL bending stress uses MID1 instead of MID2 |
| C-12 | Medium | A-11, B-6 | yes | MAT1 with only E silently uses NU = 0.3 |
| C-13 | Medium | A-12, B-9 | yes | Blank EIGRL: mode count depends on model size and mass type |
| C-14 | Medium | A-12 | yes | Missing METHOD is filled in silently |
| C-15 | Medium | B-7 | yes | A stray `+` in field 10 attaches a later continuation to the wrong card |
| C-16 | Medium | B-8 | yes | CHEXA rejected for a negative corner Jacobian although Gauss points are positive |
| C-17 | Medium | B-11 | yes | Large round-off errors in low frequencies are hidden by the reported residual |
| C-18 | Medium | B-12 | yes | CQUAD4 with blank MID3 amplifies that round-off |
| C-19 | Low | A-13, B-10 | yes | f06 omits requested results and SPOINT rows, and prints small masses with few digits |
| C-20 | Low | A-14 | yes | MPC uses only the first digit of a multi-digit component |

## Findings

**C-1.** `nastran-elements/src/shell.rs:518-523`. With no transverse shear
material, shear stiffness becomes a penalty `1e3*12*D/area` without the
stabilization used in the other branch. 16x16 simply supported 10 mm steel
plate: 79.97 Hz against 49.17 Hz exact; 49.03 Hz with MID3=1. CQUAD4 is accurate.
Converges slowly. VERIFIED, no warning.

**C-2.** `nastran-elements/src/line.rs:363-364`. The rigid offset to the neutral
axis is applied to shear as well as axial and bending terms, so a transverse load
through the shear centre twists the beam. Tip-mass cantilever: 19.21 Hz against
38.98 Hz. With the beam's own mass at the centroid the error can go the other way
(channel section, mode 2: 27.17 against 19.36 Hz). Recovered torque is zero, so
element forces do not reveal it. Only nonzero N1/N2 are affected.

**C-3.** `nastran-bdf/src/case_control.rs:210`. STATSUB, K2GG, M2GG, NSM, SUBCOM
and abbreviations such as `METH=2` are discarded without a message. `METH=2`
returns 0.503, 5.033 and 15.099 Hz where `METHOD=2` returns 5.033 and 15.099 Hz.
A preload deck with STATSUB gives 23.45 Hz where theory gives 61.11 Hz; stderr
mentions only the skipped FORCE card. The abbreviation rule is from Autodesk
documentation, seen as a search summary.

**C-4.** `nastran-linalg/src/multi_shift.rs:976, 1250, 1569-1745, 1809-1816`;
`nastran-core/src/lib.rs:247`. Above 500 a-set DOF, modes can be missing from
inside the returned range. Free 20x20 plate: V2=5000 returns 118 of 188 modes, the
first loss at position 24; ND=100 is wrong from position 90. Status is
UNCERTIFIED, but exit code is 0 and stderr is empty.
Agreed cause: searches around each shift stall in a small space (at most 160
vectors, much less for repair steps), and repair is limited to 24 Sturm probes and
8 restarts. The 200-mode cap for V2-only requests contributes in some cases but is
not the root cause. No single setting tried fixed every deck.
The earlier fix for prior finding 11 is incomplete for this reason: a 12x12 plate
at ND=120 misses 12 modes below the last one returned, and the regression test's
own plate at ND=150 misses 2.

**C-5.** `nastran-sol103/src/rbmg.rs:248, 279` (dense: 209). K_ll is declared
singular when rcond <= 1e-11. A free 400-element beam with one grid in SUPORT is
fatal (4.0e-12). Without SUPORT the same model solves correctly. Does not depend
on units. SUPORT at mid-span passes at 400 and 600 elements.

**C-6.** `nastran-sol103/src/rbmg.rs:329-337`. The check compares a residual with a
fixed 1e-10. A valid free 100-element beam in mm gives 1.165e-10 and is reported
as "over-constrained or grounded". Depends on units and mesh. Frequencies are
unaffected and the message appears only in the f06. Separate check from C-5.

**C-7.** `nastran-core/src/uset.rs:61-75, 269`; `nastran-bdf/src/lib.rs` near 1207.
`SPC1,1,3,2,THRU,5` with grids 3 and 4 absent stops with "Undefined DOF
reference". Autodesk's SPC1 page says missing points are skipped; MSC is from
memory. OMIT1 behaves the same way, but its rule was not looked up.

**C-8.** `nastran-elements/src/shell.rs:629` onward. 6x1 rectangular mesh on the
slender beam: 0.093 of the beam-theory displacement. Altair publishes 0.992 for
its element (the page does not state the element count). Square elements one deep
give 0.68. Converges with refinement. Both reviewers call it an element
limitation, not a coding error; the project plan's stated goal is elements "free
of locking".

**C-9.** `nastran-bdf/src/lib.rs:477, 491, 715, 728, 744, 787, 834, 890, 940, 990`.
Known as prior finding 17. Duplicate GRID and element IDs are fatal, but these are
not. Autodesk lists duplicates as fatal errors. The dispute: A says the deck is
already invalid, so it is an unusual case; B says ID clashes in merged decks are
an ordinary risk.

**C-10.** `nastran-elements/src/shell.rs:425-438`. Stiffness includes the offset
but lumped mass does not. A uniform offset on a free plate should not change its
frequencies. 10 mm plate: at most 0.5 % at one thickness, up to 28 % at ten; on a
50 mm plate 9.4 % at one thickness. CG is wrong by the full offset. COUPMASS 1 is
correct. This is a documented project choice (code comment and implementation
plan). MSC behavior is unknown.

**C-11.** `nastran-elements/src/shell.rs:216-219`. With MID2 fixed, frequency and
mode shape are the same but stress follows MID1: 6.60e8 Pa against 3.30e8 Pa.
With MID1 blank, no stress is returned and there is no warning.

**C-12.** `nastran-bdf/src/lib.rs:469`. Known as prior finding 24. Autodesk
documents that G and NU are both set to 0.0 when both are blank. MSC is from
memory.

**C-13.** `nastran-linalg/src/multi_shift.rs:976-986`. With V1, V2 and ND blank, a
10x10 plate returns 330 modes dense and 100 sparse (lumped); with coupled mass, 550
dense and a fatal error sparse. The documented result is the lowest root
(Autodesk and Altair).

**C-14.** `nastran-bdf/src/lib.rs:348-359`. With no METHOD and one EIGRL, that card
is used silently. With two, neither is used and an "all modes" default applies,
without a warning. That NASTRAN requires METHOD is from memory.

**C-15.** `nastran-bdf/src/lexer.rs:319-372`. A generic `+` left on a card with no
continuation stays pending and captures the next `+` line in the deck. A stray `+`
on MAT1 removed a CBAR hinge: 70.40 Hz against 35.20 Hz, no message. The attachment
rule is from memory.

**C-16.** `nastran-elements/src/solid.rs:313-326`. The MacNeal-Harder solid patch
mesh is refused (corner determinant -1.581e-3, minimum Gauss-point value
+6.34e-3). With only the corner check removed, the patch test passes to 1e-15.
NASTRAN's own rule was not found.

**C-17.** `nastran-linalg/src/multi_shift.rs:480-487`; `nastran-sol103/src/ofp.rs:47`.
1 m cantilever, exact 12.632 Hz: 8,001 elements give 9.684 Hz and 8,005 give
14.486 Hz, both VERIFIED, with a printed residual near 1e-18. The main source is
the double-precision stiffness matrix, a limit other double-precision solvers
would share. The finding is that a floor and a waiver hide the mode-relative
residual that would reveal it. Very short, stiff bars trigger it in small models.
1,000 elements are accurate.

**C-18.** `nastran-elements/src/shell.rs:520`. Same line as C-1, different effect:
C-1 improves with refinement and this gets worse. Strip 1 m x 50 mm x 1 mm with
1 mm elements: 0.787 Hz with blank MID3, 0.818 Hz with MID3=1. Correct at 10 mm
and nearly so at 2.5 mm.

**C-19.** `nastran-sol103/src/ofp.rs:87-97, 142` onward;
`nastran-sol103/src/output/mod.rs:209-212`. ELFORCE, SPCFORCES, STRESS and
per-mode MEFFMASS requests produce nothing in the f06 and no notice. SPOINT rows
are missing on small models. Masses use six fixed decimals. The npy output is
correct.

**C-20.** `nastran-bdf/src/lib.rs:619`. An MPC component of `23` is read as `2`
without a message.

## Examined and not reported as a defect
- CBAR and CBEAM frequencies differ with non-uniform offsets under lumped mass.
  The cause is the CBEAM polar inertia term, which lumped CBAR lacks by design.

## Known open items from the earlier audit, not re-examined
Prior findings 16 (memory guard), 21 (NORM=POINT), 22 (CELAS2 component) and 23
(reversed THRU). They are not part of this classification.

## Source files
The reviewers' full reports, critiques and decks were working files and are not
kept in this repository. IDs such as A-1 and B-2 refer to them. The classification
of these findings is in `RUST_SOL103_AUDIT_ROUND2_CLASSIFICATION.md`.

## Correction
C-19: the npy output does not contain total mass, CG or inertia, so it does not
make up for the digits lost in the f06.
