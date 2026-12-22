# Reduced-basis sweep over E and G of a MAT1 (prototype)

`material-sweep` finds the lowest modes for a grid of `E` and `G` values of one `MAT1`, using a few
full solves instead of one per value.

```bash
cd rust
cargo run --release -p material-sweep -- ../local_models/wing_box_fine.bdf --mid 1 --grid 9 --check 8 --csv sweep.csv
```

Code: `rust/crates/nastran-sol103/src/sweep.rs` (method), `rust/tools/material-sweep` (command line),
`rust/crates/nastran-cli/tests/material_sweep.rs` (tests).

## Method

1. Solve the deck fully as it is and at the four corners of the range. Each solve finds a few
   more modes than requested (`--extra`). These are the anchors.
2. Combine their mode shapes into a basis `V`, orthonormal in `K - sigma M` of the unscaled deck.
   `M` alone would not see DOFs that have no mass.
3. At every other point, assemble the real `K(E, G)`, solve the small problem
   `(V^T K V) q = lambda (V^T M V) q`, and expand `phi = V q`.
4. Estimate the error of each mode from its residual `r = K phi - lambda M phi`:
   `r^T C^-1 r / (min(1, e, g) (lambda - sigma))`, where `C` is the matrix factored in step 2.
5. If the estimate is above `--tol`, add `C^-1 r` to the basis and repeat. This needs no new
   factorization. After 8 steps without success, the point is solved fully.

## What E and G mean here

`NU` keeps its value from the deck. As in NASTRAN when `E`, `G` and `NU` are all given:

- `E` and `NU` set the membrane and bending stiffness of shells (including in-plane shear), the
  axial and bending stiffness of beams, and solids.
- `G` sets torsion of beams and transverse shear of shells and beams.

An isotropic material cannot have `E` and `G` this independent: `NU = E / 2G - 1` would leave the
valid range (-1 to 0.5) over most of the grid.

## Results: `wing_box_fine.bdf`, MAT1 1

71,112 DOFs, 20 modes, `E` and `G` each from x0.1 to x10, 9 x 9 log-spaced grid, frequency
tolerance 1e-3. Measured on an 8-core, 8 GB Mac that was also running other work, so the times
are approximate.

| | |
| :--- | :--- |
| Full solves | 5 (46 s) |
| Reduced solves | 77 of 81 points, 1.3 s each on average (the other 4 are corner anchors) |
| Basis | 305 shapes; it had to grow at 16 points |
| Sweep | 146 s |
| 81 full solves (from the average of 8) | about 583 s |
| **Speed-up** | **4.0x** |

A full solve here means Steps 1 to 8. Neither side recovers stresses or forces.

Eight points between the grid values, solved both ways, without growing the basis:

| E x | G x | Largest frequency error | Estimate |
| ---: | ---: | ---: | ---: |
| 1.0000 | 0.4642 | 1.1e-5 | 1.7e-5 |
| 0.3162 | 2.1544 | 2.5e-5 | 6.1e-5 |
| 3.1623 | 0.1668 | 5.7e-5 | 2.2e-4 |
| 0.1778 | 0.7743 | 5.4e-5 | 9.9e-5 |
| 1.7783 | 3.5938 | 4.3e-5 | 7.9e-5 |
| 0.5623 | 0.2783 | 2.8e-5 | 5.8e-5 |
| 5.6234 | 1.2915 | 8.9e-5 | 2.1e-4 |
| 0.1334 | 5.9948 | 2.3e-5 | 1.6e-4 |

The estimate was above the real error every time. All full solves were Sturm-certified, and no
mode was missing. Shapes agree to a cosine of 0.99997 or better, except for mode 20 at
(0.5623, 0.2783). There modes 20 and 21 have the same frequency (96.58502 Hz), and a list of 20
cuts the pair in two. With 22 modes requested, both agree to more than 0.99999999.

## Limits

- Only the anchors have a Sturm count. At a reduced point, a small error estimate does not prove
  that no mode is missing.
- The error estimate is not a strict bound: it ignores the distance to the modes above the list.
- The DOFs that AUTOSPC constrains must be the same at every point; otherwise the tool stops.
- `OMIT` and `EIGRL` with `V1`/`V2` are refused. Only the first subcase is used.
- The output is frequencies (CSV) and a-set shapes (library). Forces and stresses are not
  recovered.

## Where the time goes

Assembly (Steps 1 to 6) is about two thirds of a reduced solve on this model. Only beams with
shear flexibility are not linear in `E` and `G`, so the rest of `K` could be assembled once and
combined for each point.
