# Step 1: Input Processing, Geometry, Rigid Expansion & USET Classification (Rust)

**NASTRAN DMAP Modules:** `IFP` (Input File Processor), `GP1`–`GP4` (Geometry Processors), `TA1` (Table Assembler)  
**DOF Sets Created:** `g`-set (6 DOFs per `GRID` + 1 DOF per `SPOINT`), partitioned into mutually exclusive leaf flags `m` (MPC / `RBE2` / `RBE3` dependent), `sb` (user SPC + `GRID.PS`), `o` (`OMIT`), `r` (`SUPORT`), and `l` (leftover), plus `n = g \ m`  
**Rust Implementation:**  
- BDF parser (`IFP`): [`parse_bdf_file`](../../../rust/crates/nastran-bdf/src/lib.rs) / [`parse_bdf_str`](../../../rust/crates/nastran-bdf/src/lib.rs) (`nastran-bdf`)  
- Coordinate resolution (`GP1`): [`CoordTable::build`](../../../rust/crates/nastran-core/src/coord.rs) (`nastran-core/src/coord.rs`)  
- Rigid-element expansion (`RBE2`/`RBAR`/`RBE3`): [`expand_rigid_elements`](../../../rust/crates/nastran-core/src/rigid.rs) (`nastran-core/src/rigid.rs`)  
- USET table & validation (`GP4`): [`build_geometry_and_uset`](../../../rust/crates/nastran-core/src/uset.rs) (`nastran-core/src/uset.rs`)  
**Python Reference Version:** [Step 1 (Python)](../python/step01_input_and_uset.md)

---

## 1. What Happens in This Step (and Why)

Before any element stiffness or mass matrix is evaluated, the Rust core turns a raw NASTRAN model (either parsed from a `.bdf` deck via `nastran-bdf` or passed programmatically as a `nastran_core::Model`) into two immutable, strongly typed tables:

1. **`ResolvedGeometry` (`BGPDT` / `CSTM`)**:
   - Resolves arbitrary chains of nested `CORD2R`, `CORD2C`, and `CORD2S` coordinate systems (`RID` references) into Basic-frame orthonormal bases with cycle detection.
   - Transforms every `GRID` input position from its `CP` coordinate system into Basic `(X, Y, Z)`.
   - Computes every `GRID`'s $3\times 3$ orthonormal displacement-frame transformation $T_{cd}$ (`u_basic = T_cd * u_cd`), flagging `grid_has_rotated_cd[i]` so identity grids skip redundant rotations downstream.
2. **`USetTable` (`GP4`)**:
   - Assigns contiguous, typed global indices (`GIdx(u32)` — preventing accidental mixing of `g`-, `n`-, `f`-, and `a`-set indices at compile time) to every structural DOF: 6 DOFs (`T1..R3`) per `GRID` followed by 1 scalar DOF per `SPOINT`.
   - Expands `RBE2`, `RBAR` and `RBE3` rigid/interpolation elements into exact Basic-then-`CD`-frame linear `MPC` equations *before* `USET` construction so their dependent DOFs enter the `m`-set cleanly alongside explicit `MPC` cards.
   - Records per-DOF `USetMask` bitflags (`M`, `SB`, `SG`, `O`, `R`, `L`, `SPOINT`) and verifies strict pairwise disjointness of the four user-assignable leaf sets `(m, s, o, r)`.

NASTRAN's strictly nested DOF hierarchy:

```text
g-set (6 per GRID + 1 per SPOINT)
 ├── m-set (MPC + RBE2/RBAR/RBE3 dependent DOFs — eliminated in Step 4)
 └── n-set (independent after MPCs)
      ├── s-set = sb (user SPC + GRID.PS) ∪ sg (AUTOSPC) — eliminated in Step 5
      └── f-set (free structural DOFs)
           ├── o-set (OMIT / Guyan condensed DOFs — eliminated in Step 6)
           └── a-set (analysis DOFs — solved in Step 8)
                ├── r-set (SUPORT rigid-body reference DOFs — Step 7)
                └── l-set (leftover supported elastic DOFs)
```

> **Architectural boundary:** By design, `nastran-sol103` never depends on `nastran-bdf`. All BDF parsing (`memmap2` file reading, cycle-checked `INCLUDE`, small/large/free-field lexing, Case Control `PARAM` precedence) produces a pure `nastran_core::DeckRequest`, which `run_sol103_deck` materializes per subcase before calling `build_geometry_and_uset`.

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Nested Coordinate System Resolution (`CORD2R` / `CORD2C` / `CORD2S`)

Each `CORD2x` card defines origin `A`, `+Z`-axis point `B`, and `X–Z` half-plane point `C` in a parent coordinate system `RID` (`0` = Basic). `CoordTable::build` resolves all cards via memoized DFS with an active `visiting` set to detect cyclic `RID` chains immediately:

```rust
// rust/crates/nastran-core/src/coord.rs
fn resolve_one(
    cid: u32,
    raw: &HashMap<u32, CoordCard>,
    resolved: &mut HashMap<u32, ResolvedCoord>,
    visiting: &mut HashSet<u32>,
) -> Result<ResolvedCoord, NastranError> {
    if let Some(&done) = resolved.get(&cid) {
        return Ok(done);
    }
    if !visiting.insert(cid) {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("Cyclic coordinate system RID reference detected involving CID {cid}."),
        ));
    }
    let card = *raw.get(&cid).ok_or_else(|| {
        NastranError::fatal_2101("GP1", format!("Undefined reference coordinate system RID={cid}."))
    })?;

    let (a_b, b_b, c_b) = if card.rid == 0 {
        (card.a, card.b, card.c)
    } else {
        let parent = resolve_one(card.rid, raw, resolved, visiting)?;
        (
            parent.point_to_basic(card.a),
            parent.point_to_basic(card.b),
            parent.point_to_basic(card.c),
        )
    };

    let z_raw = sub3(b_b, a_b);
    let z_norm = norm3(z_raw);
    if z_norm <= 1e-15 {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("{} {cid}: points A and B are coincident.", card.kind.card_name()),
        ));
    }
    let e3 = [z_raw[0] / z_norm, z_raw[1] / z_norm, z_raw[2] / z_norm];

    let ac = sub3(c_b, a_b);
    let y_raw = cross3(e3, ac);
    let y_norm = norm3(y_raw);
    if y_norm <= 1e-12 * norm3(ac).max(1.0) {
        return Err(NastranError::fatal_2101(
            "GP1",
            format!("{} {cid}: points A, B, C are collinear.", card.kind.card_name()),
        ));
    }
    let e2 = [y_raw[0] / y_norm, y_raw[1] / y_norm, y_raw[2] / y_norm];
    let e1 = cross3(e2, e3);
    // ... store orthonormal basis = [e1, e2, e3]
```

Once every `GRID` is mapped into Basic coordinates (`CP -> Basic`), its local displacement frame $T_{cd}$ (`CD -> Basic`) is computed at that exact 3D position:
- `CORD2R`: constant $T_{cd} = \text{basis}$.
- `CORD2C`: local cylindrical unit vectors $(e_r, e_\theta, e_z)$ rotated into Basic.
- `CORD2S`: local spherical unit vectors $(e_r, e_\theta, e_\phi)$ rotated into Basic.

### 2.2 Rigid & Interpolation Element Expansion (`RBE2` / `RBAR` / `RBE3`)

Before `USET` is built, `model_with_rigid_mpcs` (or `materialize_subcase` for multi-subcase decks) expands every `RBE2`, `RBAR` and `RBE3` into linear `MpcEquation`s whose **first term is the dependent (`m`-set) DOF**:

- **`RBE2`**: For each dependent grid $G_m$ and independent grid $G_n$ with Basic offset $\mathbf{r} = \mathbf{x}_m - \mathbf{x}_n$, rigid kinematics in Basic are $\mathbf{u}_m = \mathbf{u}_n - [\mathbf{r}]_\times \boldsymbol{\theta}_n$, $\boldsymbol{\theta}_m = \boldsymbol{\theta}_n$. Transforming into each grid's `CD` frame gives $A_{tt} = T_m^T T_n$ and $A_{tr} = -T_m^T [\mathbf{r}]_\times T_n$, which works identically for rotated rectangular, cylindrical, or spherical `CD` frames.
- **`RBAR`**: Writes each DOF of both grids as a row $\mathbf{s}^T$ times the rigid motion $\mathbf{q}$ of `GA`. The six independent DOFs (`CNA` + `CNB`) give $B\mathbf{q} = \mathbf{u}_n$, so each dependent DOF is $\mathbf{s}^T B^{-1} \mathbf{u}_n$. Rotations are scaled by the length of the bar. A singular $B$ (for example `CNA = CNB = 123`, which leaves the rotation about the bar free) is a fatal error.
- **`RBE3`**: Forms the $6\times 6$ weighted least-squares normal matrix $A = \sum_i w_i \mathbf{s}_i \mathbf{s}_i^T$ (scaling rotational weights by characteristic length $L_c^2$ for unit invariance), takes its pseudoinverse $A^+$ via Jacobi eigendecomposition, and projects each requested `REFC` vector $\mathbf{g}_k$ onto $\operatorname{null}(A)$ to detect under-constrained reference DOFs immediately:

```rust
// rust/crates/nastran-core/src/rigid.rs
for &nc in &null_cols {
    let mut proj = 0.0;
    for i in 0..6 {
        proj += vecs[i * 6 + nc] * gk[i];
    }
    if proj.abs() > 1e-8 {
        return Err(NastranError::fatal_2101(
            "MCE1",
            format!(
                "RBE3 {}: reference component {c} of GRID {} is undetermined by the independent DOFs (singular weighting matrix — e.g. collinear grids with translations only).",
                rb.eid, rb.refgrid
            ),
        ));
    }
}
```

### 2.3 Parameter Validation, `SPOINT` Handling & `GP4` Mutual Exclusivity

`build_geometry_and_uset` enforces all `IFP` parameter invariants (`WTMASS > 0`, `0 < EPZERO < 1`, `EIGRL ND >= 1`, `V1 < V2`), rejects duplicate `GRID`/`SPOINT` IDs or ID collisions between `GRID` and `SPOINT`, validates every `MPC` equation (non-empty, nonzero dependent coefficient, no duplicate `(gid, comp)` inside one equation, no DOF declared dependent twice), combines permanent `GRID.PS` masks with Bulk `SPC`/`SPC1` cards, and checks all $\binom{4}{2} = 6$ pairwise overlaps among `(m, s, o, r)`:

```rust
// rust/crates/nastran-core/src/uset.rs
let set_pairs: [(&HashSet<GIdx>, &str, &HashSet<GIdx>, &str); 6] = [
    (&m_flags, "m-set (MPC dependent)", &s_flags, "s-set (SPC)"),
    (&m_flags, "m-set (MPC dependent)", &o_flags, "o-set (OMIT)"),
    (&m_flags, "m-set (MPC dependent)", &r_flags, "r-set (SUPORT)"),
    (&s_flags, "s-set (SPC)", &o_flags, "o-set (OMIT)"),
    (&s_flags, "s-set (SPC)", &r_flags, "r-set (SUPORT)"),
    (&o_flags, "o-set (OMIT)", &r_flags, "r-set (SUPORT)"),
];
for (set_a, name_a, set_b, name_b) in set_pairs {
    let mut overlap: Vec<GIdx> = set_a.intersection(set_b).copied().collect();
    if !overlap.is_empty() {
        overlap.sort_unstable();
        let dofs: Vec<String> = overlap.iter().map(|&g| uset.dof_label(g)).collect();
        return Err(NastranError::fatal_2101(
            "GP4",
            format!(
                "DOF(s) {} appear in both {} and {}. In NASTRAN, mutually exclusive sets (m, s, o, r) cannot overlap.",
                dofs.join(", "), name_a, name_b
            ),
        ));
    }
}
```

Finally, `uset.masks`, `uset.m_set`, `uset.n_set`, and `uset.g_to_n` are populated in strictly ascending `GIdx` order.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 1 Handles It |
| :--- | :--- | :--- |
| **`GRID` on `CORD2C` $z$-axis ($r = 0$) or `CORD2S` pole ($\theta \in \{0, \pi\}$)** | Local radial/azimuthal unit vectors $(e_r, e_\theta)$ are undefined (`0/0` → `NaN`), or silent fallback to Basic axes subtly misinterprets boundary conditions on a rotated cylindrical/spherical system. | Matches Autodesk Nastran `CORD2C` Remark 8: falls back to Basic `EYE3` *and* emits a detailed `USER WARNING (GP1)` listing **every** referencing `GRID(PS)`, `SPC`, `MPC`, `OMIT`, `SUPORT`, and `OUTPUT` card (`build_coord_fallback_warnings`). Setting `strict_coord_singularity = true` turns the singularity into `USER FATAL MESSAGE 2101 (GP1)`. |
| **Cyclic `CORD2x` `RID` chains or collinear `A, B, C`** | Infinite recursion / stack overflow or degenerate non-orthogonal basis. | `visiting` set detects cycles and returns `FATAL 2101 (GP1)`; coincident `A, B` (`<= 1e-15`) and collinear `A, B, C` (`<= 1e-12 * max(\|AC\|, 1)`) are rejected before any grid transforms run. |
| **`SPOINT` with component `0` or blank in `SPC`/`MPC`/`CELAS`** | NASTRAN decks routinely write component `0` or blank for scalar points, whereas structural grids use `1..6`. | `USetTable::resolve_dof` accepts `comp == 0` or `comp == 1` for any `USetMask::SPOINT` DOF while rejecting `0` on regular `GRID`s (`nastran-bdf` drops blank `GRID` components with a warning and resolves blank `SPOINT` components to `1`). |
| **`RBE3` with collinear translation-only independent grids** | Rotation about the line of independent grids is completely unconstrained, making the $6\times 6$ weighting matrix $A$ singular. | Computes the Jacobi eigendecomposition of $A$; if the requested `REFC` direction has nonzero projection (`> 1e-8`) onto $\operatorname{null}(A)$, immediately aborts with `USER FATAL MESSAGE 2101 (MCE1)`. If `REFC` omits the undetermined rotation (e.g. `12356`), the solve proceeds cleanly via $A^+$. |
| **Massive `RBE2`/`RBE3` spiders ($\ge 500$ DOFs)** | Creates dense cliques in `K_nn` during Step 4 that can dramatically inflate sparse fill-in. | Emits `USER WARNING (MCE1)` when `gm.len() * cm.len() >= 500` (`RBE2`) or independent DOF count `>= 500` (`RBE3`) so the engineer is alerted early. |
| **Multi-subcase `SPC` / `MPC` / `PARAM` precedence** | A subcase `PARAM` or `SPC` might leak into another subcase or override Bulk Data inconsistently. | `nastran-bdf` enforces strict precedence (**subcase `PARAM` > global Case Control `PARAM` > Bulk `PARAM`**), and `run_sol103_deck` rebuilds `(geom_sc, uset_sc)` per subcase while sharing Steps 2–4 only across subcases with identical `(mpc_sid, coupmass > 0, wtmass, k6rot)`. |
| **Duplicate `GRID` ID, `SPOINT` colliding with `GRID`, or overlapping `(m, s, o, r)`** | Silent overwriting of coordinates or dropped constraints producing wrong physics. | All rejected immediately with `USER FATAL MESSAGE 2101 (GP1 / GP4)` naming the exact ID or DOF. |

---

**Navigation:** [Overview (`NASTRAN_SOL103_REVIEW.md`)](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 2 — Element Matrix Generation →](./step02_element_matrices.md) | [Python Reference](../python/step01_input_and_uset.md)
