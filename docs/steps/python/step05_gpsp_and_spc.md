# Step 5: Grid Point Singularity Check (`GPSP` / `AUTOSPC`) & SPC Elimination

**NASTRAN DMAP Modules:** `GPSP` (Grid Point Singularity Processor), `SCE1` (Single-Point Constraint Eliminator)  
**DOF Transformation:** `n`-set $\rightarrow$ `f`-set (`n = s ∪ f`, where `s = s_user ∪ s_autospc`)  
**Matrices Produced:** `GPST` (Grid Point Singularity Table), `KFF` ($K_{ff}$), `MFF` ($M_{ff}$), `KSF` ($K_{sf}$), `MSF` ($M_{sf}$)  
**Implementation:** [`step5_gpsp_and_eliminate_spcs`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Step 5 performs two closely linked tasks on the `n`-set matrices $(K_{nn}, M_{nn})$:

### 1.1 Grid Point Singularity Check (`GPSP` & `PARAM,AUTOSPC`)
In finite-element meshes, a grid point can easily end up with zero stiffness in one or more local directions (for example, the drilling rotation normal to a flat plate, or torsion on a bar with $J = 0$). Before factoring any stiffness matrix, NASTRAN inspects **each grid point's diagonal $3 \times 3$ translational block $K_{tt}$ and $3 \times 3$ rotational block $K_{rr}$** independently (never mixing translations $[\text{N/m}]$ with rotations $[\text{N}\cdot\text{m/rad}]$!):

1. Extract the active (not yet user-SPC'd) entries of `T1..T3` (and separately `R1..R3`) from $K_{nn}$ at grid $i$.
2. Compute the $3 \times 3$ symmetric eigendecomposition $K_{\text{blk}} e_k = \lambda_k e_k$ via `scipy.linalg.eigh`.
3. Compute the stiffness ratio $r_k = |\lambda_k| / \lambda_{\max}$ for each eigenvalue.
4. Any direction with $\lambda_{\max} = 0$ or $r_k < \text{PARAM,EPZERO}$ (default `1e-8`) is recorded in the **Grid Point Singularity Table (`GPST`)**.
5. If `PARAM,AUTOSPC,YES`, the corresponding dominant scalar component is automatically added to the `s`-set!

### 1.2 Single-Point Constraint Partitioning (`SCE1`)
Once user `SPC`s (plus permanent `GRID.ps` constraints) and `AUTOSPC` DOFs are combined into the **`s`-set** ($u_s = 0$), `SCE1` simply partitions $K_{nn}$ and $M_{nn}$ into free (`f`) and constrained (`s`) blocks:

$$K_{nn} = \begin{bmatrix} K_{ff} & K_{fs} \\ K_{sf} & K_{ss} \end{bmatrix}, \qquad M_{nn} = \begin{bmatrix} M_{ff} & M_{fs} \\ M_{sf} & M_{ss} \end{bmatrix}$$

Because $u_s = 0$ is homogeneous, $K_{ff}$ and $M_{ff}$ enter Step 6 directly, while **$K_{sf}$ and $M_{sf}$ are saved** for Step 11 (`SDR2`) to recover modal SPC reaction forces $Q_s = K_{sf}\Phi_f - M_{sf}\Phi_f\Lambda$!

```python
s_in_n = np.array([n_idx for n_idx, g_idx in enumerate(uset.n_set) if int(g_idx) in s_global_flags], dtype=int)
f_in_n = np.array([n_idx for n_idx, g_idx in enumerate(uset.n_set) if int(g_idx) not in s_global_flags], dtype=int)

K_ff = K_nn[np.ix_(f_in_n, f_in_n)]
M_ff = M_nn[np.ix_(f_in_n, f_in_n)]
K_sf = K_nn[np.ix_(s_in_n, f_in_n)]
M_sf = M_nn[np.ix_(s_in_n, f_in_n)]
```

---

## 2. Checks Performed & Why Each One Matters

### Check 5.1 — Never Silently Override `SUPORT` (`r`-set); Warn on `OMIT` (`o`-set) & `f`-set
- **Why (Round 1 H4 & Round 2 H2):** Because `GPSP` runs *after* Step 1's `GP4` mutual-exclusivity check, naively adding singular DOFs to `s_global_flags` would silently steal DOFs out of `SUPORT` (`r`-set) or `OMIT` (`o`-set) — or silently ground a slender beam's `f`-set DOFs without telling the user!
- **How we handle it:**
  - If a singular DOF belongs to **`SUPORT` (`r`-set)**, raise `USER FATAL MESSAGE (GPSP/AUTOSPC)` immediately.
  - If it belongs to **`OMIT` (`o`-set)** or **`f`-set**, log an explicit `USER WARNING (GPSP/AUTOSPC)` (printed in `.f06`, exposed in Step 5's `GPST` table, and highlighted by an amber `⚠ AUTOSPC(N)` status badge in the UI!).

### Check 5.2 — Multi-Dimensional Nullspace `argmax` Deduplication
- **Why (Round 4 H2):** Suppose a grid has a **2-D nullspace** (e.g. a 1D truss bar along $(1, 1, 1)$ with zero transverse stiffness in two orthogonal directions). Any orthogonal pair of basis vectors spanning that 2-D plane is valid, so calling `np.argmax(np.abs(eigvecs[:, idx_ev]))` independently for each singular eigenvector can easily pick the **same** global component twice! Adding the same DOF twice to a `set` only constrains 1 DOF instead of 2, leaving an unconstrained mechanism.
- **Fix:** Track `chosen_in_block` per $3 \times 3$ block and select the strongest *unchosen* component:

```python
chosen_in_block = set()
for idx_ev, ev in enumerate(eigvals):
    ratio = 0.0 if max_eig == 0.0 else float(abs(ev) / max_eig)
    if max_eig == 0.0 or ratio < model.epzero:
        ev_abs = np.abs(eigvecs[:, idx_ev])
        max_align = float(np.max(ev_abs))
        ranked = np.argsort(-ev_abs)
        # Pick the strongest unchosen component in this 3x3 block so a 2-D nullspace
        # never collides on the same global component twice and leaves a mechanism.
        dom = next((int(i) for i in ranked if int(i) not in chosen_in_block), int(ranked[0]))
        chosen_in_block.add(dom)
        comp, g_idx, _ = active_pairs[dom]
```

### Check 5.3 — Skewed-Singularity Alignment Warning (`max_align < 0.99`)
- **Why (Round 4 H2):** In MSC NASTRAN, `AUTOSPC` strictly places scalar components into the `s`-set in the grid's displacement coordinate system (`CD`) — it never creates `MPC` equations. If a singular direction is **skewed** relative to the global axes (e.g. torsion of a beam along $(1, 1, 0)$ with $J \approx 0$ has axis alignment `0.707 < 0.99`), pinning global `R1` partially restrains real bending and alters bending frequencies! Emitting a specific `[SKEWED SINGULARITY]` warning tells the engineer to either align the grid's coordinate system (`CD`) or set `PARAM,AUTOSPC,NO`:

```python
skew_note = (
    f" [SKEWED SINGULARITY: axis alignment {max_align:.3f} < 0.99 — "
    f"pinning global {DOF_LABELS[comp - 1]} may couple with and stiffen/alter non-aligned modes]"
    if max_eig > 0.0 and max_align < 0.99
    else ""
)
```

---

## 3. Edge Cases & Classic NASTRAN Pitfalls Covered

| Edge Case | Physical / Numerical Behavior | How to Handle in NASTRAN / Our Solver |
|---|---|---|
| **Ultra-slender beams / wires ($L_e / r_g \gtrsim 3.5 \times 10^4$)** | Inside $K_{tt}$, bending stiffness $12EI/L_e^3$ divided by axial stiffness $EA/L_e$ equals $12(r_g/L_e)^2 < 10^{-8} = \text{EPZERO}$! **Commercial MSC NASTRAN's `GPSP` flags these exact DOFs too.** | Never diagonally scale the $3\times 3$ block (which would turn $\operatorname{diag}(EA/L, 12EI/L^3, 12EI/L^3)$ into $I_3$ and blind `GPSP` to true singularities!). Instead, emit the full `GPST` table + `USER WARNING` + amber UI badge so the user inspects `GPST` and lowers `EPZERO` or turns off `AUTOSPC` when modeling cables/ribbons. |
| **Why `GPSP` does NOT catch global rigid-body modes** | Each grid's *individual* $3\times 3$ diagonal stiffness block is nonsingular for a connected free-free beam — rigid-body singularity only appears across the *coupled* multi-grid matrix $K_{ff}$. | Rigid-body modes are legally left in the `f`-set and handled in Steps 7 and 8! |
| **Why `GPSP` does NOT catch coupled massless mechanisms** | A free-free beam with lumped mass has nonzero torsional stiffness $GJ/L$ at both ends, so `GPSP` sees nonsingular $3\times 3$ blocks — even though rigid torsion lies in $\operatorname{null}(K) \cap \operatorname{null}(M)$. | Caught directly in Step 8 via exact $\operatorname{null}(K) \cap \operatorname{null}(M)$ projection (`USER FATAL MESSAGE 9137`). |

---

**Navigation:** [← Step 4: MPC Elimination](./step04_mpc_elimination.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 6 — Guyan Reduction →](./step06_guyan_reduction.md)
