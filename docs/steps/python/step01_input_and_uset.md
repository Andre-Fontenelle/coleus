# Step 1: Input Processing, Geometry & DOF Set Classification

**NASTRAN DMAP Modules:** `IFP` (Input File Processor), `GP1`–`GP4` (Geometry Processors), `TA1` (Table Assembler)  
**DOF Sets Created:** `g`-set (all physical grid DOFs), partitioned into mutually exclusive leaf flags `m` (MPC dependent), `s` (SPC), `o` (OMIT), `r` (SUPORT), plus `n = g \ m`  
**Implementation:** [`step1_process_input_and_uset`](../../../sol103_beam.py) (`sol103_beam.py`) & Pydantic validators in [`server.py`](../../../server.py)

---

## 1. What Happens in This Step

Before a single stiffness or mass number is computed, NASTRAN parses the Bulk Data deck (`GRID`, `CBAR`, `PBAR`, `MAT1`, `CONM2`, `SPC`, `MPC`, `OMIT`, `SUPORT`, `EIGRL`, `PARAM`), converts grid coordinates into the Basic Coordinate System, assigns a contiguous global DOF index `0 .. ng - 1` to every degree of freedom (`T1, T2, T3, R1, R2, R3` at each `GRID`), and builds the **USET table** (the bitmask that tells every downstream DMAP module which mathematical set each DOF belongs to).

NASTRAN's DOF reduction hierarchy is strictly nested:

```text
g-set (all structural DOFs: 6 per GRID)
 ├── m-set (MPC dependent DOFs — eliminated in Step 4)
 └── n-set (independent after MPCs)
      ├── s-set (SPC + AUTOSPC constrained DOFs — eliminated in Step 5)
      └── f-set (free structural DOFs)
           ├── o-set (OMIT / Guyan condensed DOFs — eliminated in Step 6)
           └── a-set (analysis DOFs — solved in Step 8)
                ├── r-set (SUPORT rigid-body reference DOFs — Step 7)
                └── l-set (leftover supported elastic DOFs)
```

Because every DOF enters the pipeline once and is eliminated at most once, the four user-assignable leaf sets **`m`, `s`, `o`, and `r` must be strictly mutually exclusive** (pairwise disjoint).

---

## 2. Checks Performed & Why Each One Matters

### Check 1.1 — Core Solver Parameter Sanity (`IFP`)
- **`PARAM,WTMASS > 0`:** `WTMASS` scales the entire global mass matrix $M_{gg}$. Zero or negative `WTMASS` destroys positive-definiteness of mass or causes division by zero when `GPWG` divides `WTMASS` back out.
- **`0 < PARAM,EPZERO < 1`:** `EPZERO` is the dimensionless stiffness eigenvalue ratio threshold used by `GPSP` in Step 5 (default `1e-8`). Values $\le 0$ disable singularity detection; values $\ge 1$ would flag every DOF as singular.
- **`EIGRL ND >= 1` and `V1 < V2`:** In Python, `ND = -3` would silently slice `lambdas[:-3]` (dropping the top 3 modes!), while `ND = 0` or `V1 >= V2` would silently return zero modes with no diagnostic.

```python
if model.wtmass <= 0.0:
    raise ValueError(f"PARAM,WTMASS must be > 0 (got {model.wtmass}).")
if not (0.0 < model.epzero < 1.0):
    raise ValueError(f"PARAM,EPZERO must lie in (0, 1) (got {model.epzero}).")
if model.eigrl.nd is not None and model.eigrl.nd < 1:
    raise ValueError(f"EIGRL ND must be >= 1 (got {model.eigrl.nd}).")
if (
    model.eigrl.v1 is not None
    and model.eigrl.v2 is not None
    and model.eigrl.v1 >= model.eigrl.v2
):
    raise ValueError(
        f"EIGRL frequency range invalid: V1 ({model.eigrl.v1}) must be strictly less than V2 ({model.eigrl.v2})."
    )
```

### Check 1.2 — MPC Equation Well-Posedness (`IFP` / `GP4`)
In NASTRAN, an `MPC` card defines a homogeneous linear constraint $\sum_{k} c_k u_k = 0$, and **by convention the very first term listed is the dependent DOF placed in the `m`-set**. Four subtle bugs happen if you skip validation here:
1. **Empty MPC (`len(terms) == 0`):** Would throw an opaque `IndexError` when reading `eq.terms[0]`.
2. **Zero coefficient on the dependent term (`c_0 == 0`):** You cannot solve for $u_m$ if its coefficient is zero! Silently dropping the zero term (as naive input parsers do) would quietly promote the *second* term into the `m`-set and silently change the physics.
3. **Duplicate `(gid, comp)` inside one equation:** E.g. `1*u(G2:T1) - 1*u(G2:T1) + 1*u(G1:T1) = 0` sums to zero on the dependent DOF, making $R_{mm}$ singular downstream.
4. **Same DOF declared dependent (`m`-set) in two different MPCs:** Leaves $R_{mm}$ non-square or linearly dependent (more equations than dependent DOFs).

```python
m_flags: set[int] = set()
for eq_idx, eq in enumerate(model.mpcs):
    if not eq.terms:
        raise ValueError(f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} has no terms.")
    dep_gid, dep_comp, dep_coeff = eq.terms[0]
    if abs(dep_coeff) == 0.0:
        raise ValueError(
            f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} dependent term "
            f"G{dep_gid}:{DOF_LABELS[dep_comp - 1]} has zero coefficient."
        )
    seen_in_eq: set[Tuple[int, int]] = set()
    for gid, comp, _ in eq.terms:
        if (gid, comp) in seen_in_eq:
            raise ValueError(
                f"USER FATAL MESSAGE (IFP): MPC #{eq_idx + 1} references DOF "
                f"G{gid}:{DOF_LABELS[comp - 1]} more than once."
            )
        seen_in_eq.add((gid, comp))
    dep_idx = dof_index[(dep_gid, dep_comp)]
    if dep_idx in m_flags:
        raise ValueError(
            f"USER FATAL MESSAGE 2101 (GP4): DOF G{dep_gid}:{DOF_LABELS[dep_comp - 1]} "
            f"is listed as dependent (m-set) in multiple MPC equations (MPC #{eq_idx + 1})."
        )
    m_flags.add(dep_idx)
```

### Check 1.3 — Mutual Exclusivity of `(m, s, o, r)` (`GP4` — `USER FATAL MESSAGE 2101`)
Suppose a user applies an MPC whose dependent DOF is `G2:T1` (so `G2:T1` enters the `m`-set and is eliminated in Step 4), **and** also puts an `SPC` on `G2:T1` (expecting `G2:T1 = 0`).
- If Step 5 simply skipped `SPC`s not in the `n`-set, the user's `SPC` on `G2:T1` would **silently disappear**, solving the wrong boundary conditions!
- In NASTRAN, `GP4` enforces all $\binom{4}{2} = 6$ pairwise disjointness checks and immediately aborts with `USER FATAL MESSAGE 2101` naming the exact conflicting DOF(s):

```python
set_pairs = [
    (m_flags, "m-set (MPC dependent)", s_flags, "s-set (SPC)"),
    (m_flags, "m-set (MPC dependent)", o_flags, "o-set (OMIT)"),
    (m_flags, "m-set (MPC dependent)", r_flags, "r-set (SUPORT)"),
    (s_flags, "s-set (SPC)", o_flags, "o-set (OMIT)"),
    (s_flags, "s-set (SPC)", r_flags, "r-set (SUPORT)"),
    (o_flags, "o-set (OMIT)", r_flags, "r-set (SUPORT)"),
]
for set_a, name_a, set_b, name_b in set_pairs:
    overlap = set_a & set_b
    if overlap:
        raise ValueError(
            f"USER FATAL MESSAGE 2101 (GP4): DOF(s) {_fmt_dofs(overlap)} appear in both "
            f"{name_a} and {name_b}. In NASTRAN, mutually exclusive sets (m, s, o, r) "
            f"cannot overlap — remove the conflicting constraint or MPC equation."
        )
```

### Check 1.4 — API-Level Input & Physical Validity (`server.py`)
When invoked through the web API (`POST /api/solve`), Pydantic's `SolveRequest` additionally enforces NASTRAN's `IFP` physical and topological checks *without ever silently rewriting or dropping user inputs*:
- `E > 0`, `-1 < nu < 0.5` (isotropic shear modulus $G = E / (2(1+\nu)) > 0$ and bulk modulus finite), `rho >= 0`, `m >= 0`.
- Every `CONM2` $3\times 3$ inertia tensor $I_{\text{CG}}$ must be **positive semi-definite** ($\lambda_{\min}(I_{\text{CG}}) \ge -10^{-12}\lambda_{\max}$); otherwise kinetic energy $\frac{1}{2}\omega^T I \omega$ could be negative.
- Every `gid` referenced by `SPC`, `OMIT`, `SUPORT`, `MPC`, or `GRDPNT` must exist in `1 .. (num_elements + 1)` (or `-1` for end grid / `GRDPNT` off), and every component must lie in `1..6`.
- `allow_inf_nan=False` rejects `NaN` / `Infinity` floats with HTTP `422`.

---

## 3. Edge Cases Covered

| Edge Case | What Could Go Wrong | How Step 1 Handles It |
|---|---|---|
| **Single-term MPC (`1 * u = 0`)** | Naive parsers require `>= 2` terms and silently drop it | Accepted as a valid homogeneous constraint (`m = 1`), placing the DOF in `m`-set with $u_m = 0$. |
| **Permanent `GRID.ps` + Bulk `SPC` overlap** | Duplicated indices in `s`-set | Combined into a Python `set` (`s_flags`) before sorting into `s_user_set`. |
| **Dependent MPC DOF reused as *independent* in another MPC** | Looks like a conflict to naive checks, but is actually legal chained MPC! | Allowed! Only declaring the same DOF **dependent** twice (or in both `m` and `s/o/r`) is forbidden. Chained MPCs are solved simultaneously in Step 4 via $R_{mm} G_m = -R_{mn}$. |
| **Case 3 + SPC on `G2:T1`** | `G2:T1` is `m`-set in Case 3's `u_x2 + u_x1 = 0` | Immediately raises `USER FATAL MESSAGE 2101 (GP4)` instead of silently ignoring the SPC. |

---

**Navigation:** [Overview (`NASTRAN_SOL103_REVIEW.md`)](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 2 — Element Matrix Generation →](./step02_element_matrices.md)
