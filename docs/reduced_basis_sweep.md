# Reduced-basis sweeps over material properties

`RustModel.sweep` finds the modes for a grid of values of one or two material properties, using a
few full solves instead of one per point.

```python
import _nastran_rs, nastran_viewer

model = _nastran_rs.read_bdf_file("wing.bdf")
sweep = model.sweep({"MAT1 1": {"E": (7e9, 7e11), "G": (2.6e9, 2.6e11)}}, points=9)

sweep.frequencies_hz                  # (9, 9, number of modes)
result = sweep.result(4, 7)           # the normal RustSol103Result of a point
nastran_viewer.show(sweep)            # charts of all points, with the mode shapes in 3D
```

- **Properties**: any one or two numbers on `MAT1` or `MAT8` cards, of the same material or not:
  `{"MAT1 1": {"E": (7e9, 7e11)}, "MAT8 4": {"E1": (1e11, 2e11)}}`.
- **Ranges** are in the units of the deck. With `relative=True` they are factors of its values:
  `{"E": (0.1, 10)}`.
- **`points`** and **`spacing`** (`"log"`, the default, or `"linear"`) apply to both properties, or
  give one for each, as in `points=(9, 5)`. A range that reaches 0 or below needs `"linear"`.
- **`tolerance`** (1e-3) is the largest estimated relative error of a frequency in the tables.
- **`settings`** are those of `solve`, such as `{"modes": 30}`. **`subcase`** picks one if the deck
  has several.

`nastran_viewer.save_sweep(sweep, folder)` keeps what the page shows, without strain energies and
other results. `nastran_viewer.show(folder)` or `python -m nastran_viewer folder` opens it again.

Code: `rust/crates/nastran-sol103/src/sweep.rs`; tests: `rust/crates/nastran-cli/tests/material_sweep.rs`
and `tests/test_viewer.py`.

## Results at a point

`sweep.result(i, j)` runs all steps of a normal solve with the values of the point, except that
Step 8 starts from the modes that the sweep found. It refines them with one factorization, until
they pass the residual limit of a normal solve. This matters because the error of a stress is about
the square root of that of the frequency: 1e-3 in the tables may mean 3 % in a stress. The
frequencies of the result can therefore differ from the tables, within the tolerance.

Results are large, so they are worked out when asked for and not kept. `model.solve(sweep.settings(i, j))`
solves a point fully, with a Sturm count.

## Method

1. Solve fully at the grid point nearest to the deck's values and at the ends or corners of the
   range. Each solve finds a few more modes than requested. These are the anchors.
2. Combine their mode shapes into a basis `V`, orthonormal in `K - sigma M` of the first anchor.
   `M` alone would not see DOFs that have no mass.
3. At every other point, assemble the real `K` (and `M`, if a density varies), solve the small problem
   `(V^T K V) q = lambda (V^T M V) q`, and expand `phi = V q`.
4. Estimate the error of each mode from its residual `r = K phi - lambda M phi`:
   `r^T C^-1 r / (w lambda)`, where `C` is the matrix factored in step 2 and `w` is the lowest
   ratio between the stiffness at the point and at the first anchor, over all changed materials.
5. If the estimate is above the tolerance, add `C^-1 r` to the basis and repeat. This needs no new
   factorization. After 8 steps without success, the point is solved fully.

## What the values mean

Everything else on the cards keeps its value. If `G` is blank, it follows `E` and `NU`. If it is on
the card or varied, it is independent, as in NASTRAN when `E`, `G` and `NU` are all given. A blank
`E` or `NU` keeps the value that it has in the deck, unless it is varied:

- `E` and `NU` set the membrane and bending stiffness of shells (including in-plane shear), the
  axial and bending stiffness of beams, and solids.
- `G` sets torsion of beams and transverse shear of shells and beams.

An isotropic material cannot have `E` and `G` this independent: `NU = E / 2G - 1` would leave the
valid range (-1 to 0.5) over most of the grid.

## Results: `wing_box_fine.bdf`, MAT1 1

71,112 DOFs, 20 modes, `E` and `G` each from x0.1 to x10, 9 x 9 log-spaced grid, tolerance 1e-3,
on an 8-core, 8 GB Mac:

| | |
| :--- | :--- |
| Full solves | 5 of 81 points |
| Sweep | 116 s |
| 81 normal solves (from two, 5.7 s each) | about 460 s |
| **Speed-up** | **4x** |
| `result()` at a point | 2.5 s |

Two points against normal solves:

| E x | G x | Frequencies in the table | Frequencies of the result | Stresses, median mode |
| ---: | ---: | ---: | ---: | ---: |
| 0.178 | 3.16 | 1.9e-4 | 1.7e-10 | 5.2e-7 |
| 3.16 | 0.316 | 5.7e-5 | 1.0e-10 | 2.6e-7 |

At the first point, modes 18 and 19 have the same frequency (54.32651105 Hz). Their shapes are then
arbitrary combinations of each other, and single stresses of the two differ by up to 2 %. Two normal
solves that ask for 20 and 22 modes do not agree on them either.

## Following a mode through the sweep

The n-th frequency belongs to different mode shapes at different points. `track_modes` compares
the shapes of neighboring grid points (MAC with the mass matrix, taken from the basis
coefficients) and joins them into tracks, most alike first. A track has at most one mode per
point, and pairs with a MAC below 0.3 are not joined. Modes with equal frequencies have arbitrary
axes, so they are compared after the best rotation.

On the wing box, the median MAC between neighbors is 0.95 along `E` and above 0.99 along `G`.
Tracks 1 to 16 reach all 81 points; the others leave the list of 20 modes somewhere. About 2 % of
the steps along `E` have a MAC below 0.5. There two modes exchange their shapes, and which line
is which is a matter of definition. The page draws steps below 0.7 dashed; more `points` make
them clearer.

Track 3, the engine pod swinging on its mount, stays between 6.46 and 7.04 Hz over the whole
range. It is mode 5 at `E` x0.1 and mode 2 at `E` x10.

The page shows the frequencies along either property, a map of one track over both, the
sensitivity of every track (`2 d ln f / d ln p`; 100 % means that the frequency grows as the square
root of the property), the estimated error, and the 3D shape of the selected point and mode. Strain
energies are worked out when the page asks for them. A saved sweep of the wing box takes 51 MB.

## Limits

- Only the full solves have a Sturm count (`sweep.is_verified`). At other points, a small error
  estimate does not prove that no mode is missing.
- The error estimate is not a strict bound: it ignores the distance to the modes above the list.
- The DOFs that AUTOSPC constrains must be the same at every point; otherwise the sweep stops.
- `OMIT` and `EIGRL` with `V1`/`V2` are refused. A sweep is for one subcase.
- Shell thickness, beam sections and other values that are not on material cards cannot be varied.

## Where the time goes

Assembly (Steps 1 to 6) is about two thirds of a reduced solve on this model. Most
of `K` is linear in the moduli and could be assembled once and combined for each point.
