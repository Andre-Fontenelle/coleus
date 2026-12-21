# Step 7: Rigid-Body / Support Processing (`SUPORT`)

**NASTRAN DMAP Modules:** `RBMG1`, `RBMG2`, `RBMG3`, `RBMG4` (Rigid-Body Mode Generators 1–4)  
**DOF Partition:** `a`-set $= l \cup r$ (`r` = `SUPORT` reference DOFs, `l` = leftover supported elastic DOFs)  
**Matrices Produced:** `KLL` ($K_{ll}$), `KLR` ($K_{lr}$), `KRR` ($K_{rr}$), `DM` ($D$), `MR` ($M_r$), `X_error` ($X$)  
**Implementation:** [`step7_rigid_body_support`](../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

When analyzing a free-free or partially unconstrained structure (an aircraft in flight, a satellite in orbit, or Case 1's free-free beam), a user may supply a `SUPORT` card specifying a **statically determinate** set of $n_r \le 6$ reference DOFs (the **`r`-set**) that would just barely prevent all rigid-body motion if held fixed — without introducing any redundant restraint.

Step 7 executes NASTRAN's four `RBMG` modules as a **model-grounding quality check**:

1. **`RBMG1` (Partition):** Partition $K_{aa}$ and $M_{aa}$ into `l`-set and `r`-set blocks:
   $$K_{aa} = \begin{bmatrix} K_{ll} & K_{lr} \\ K_{rl} & K_{rr} \end{bmatrix}, \qquad M_{aa} = \begin{bmatrix} M_{ll} & M_{lr} \\ M_{rl} & M_{rr} \end{bmatrix}$$
2. **`RBMG2` (Factor $K_{ll}$):** If the `r`-set removes all rigid-body motions, then clamping $u_r = 0$ makes the remaining stiffness $K_{ll}$ **nonsingular** (positive definite).
3. **`RBMG3` (Rigid-Body Modes & Strain-Energy Check):** Prescribe unit displacements $u_r = I_r$ on the support DOFs and solve for the resulting static motion of the `l`-set:
   $$K_{ll} D = -K_{lr} \implies u_l = D u_r$$
   Then compute the reaction force matrix $X$ at the support DOFs caused by moving the structure through those rigid-body modes:
   $$X = K_{rr} + K_{rl} D$$
   - On a **genuinely free-free, stress-free model** (no unintended springs to ground, no hidden `SPC`s), moving the whole body rigidly generates **zero internal elastic force**, so $X \approx 0$ ($\varepsilon = \max |X| / \max |\operatorname{diag}(K_{rr})| \sim 10^{-16} < 10^{-10}$)!
   - If the structure is **accidentally grounded** (e.g. a forgotten `SPC` or spring to ground, or redundant `SUPORT` DOFs), moving $u_r$ stretches the structure against ground, producing large $\varepsilon \gg 10^{-10}$!
4. **`RBMG4` (Reduced Rigid-Body Mass Matrix):** Condense the mass onto the $n_r$ rigid-body modes:
   $$M_r = M_{rr} + M_{rl} D + D^T M_{lr} + D^T M_{ll} D$$

```python
# RBMG3: Solve K_ll D = -K_lr and evaluate check X = K_rr + K_rl D
DM = la.solve(K_ll, -K_lr, assume_a="sym")
X_error = symmetrize(K_rr + K_rl @ DM)
k_scale = max(float(np.max(np.abs(np.diag(K_rr)))), 1e-30)
max_eps = float(np.max(np.abs(X_error)) / k_scale)
```

> **Note on Modern SOL 103 (`EIGRL` Lanczos):** Legacy solvers (`INV`, `GIV`) needed `SUPORT` to deflate rigid-body singularities before extracting elastic modes. With modern shift-and-invert Lanczos (`EIGRL`), Step 8 shifts by $\sigma < 0$ and extracts all rigid-body and elastic modes directly, so `SUPORT` acts strictly as a **diagnostic grounding & rigid-body check** rather than overwriting the Lanczos eigenvectors.

---

## 2. Checks Performed & Why Each One Matters

### Check 7.1 — Unit-Invariant Singularity Check on $K_{ll}$ (`RBMG2`)
- **Why (Round 1 H3 & Round 3 H1):** If the user puts an **under-determined** `SUPORT` on a free-free model (e.g., only `T1, T2, T3` on Grid 1, leaving 3 rigid-body rotations unrestrained, or collinear supports), $K_{ll}$ is singular! Checking `_equilibrated_eigh(K_ll)` (unit-invariant across mixed N/m and N·m/rad DOFs!) catches under-determined `SUPORT` immediately with an explicit `USER FATAL MESSAGE (RBMG2)` instead of crashing inside `la.solve`.

```python
# RBMG2: Unit-invariant equilibrated check of K_ll nonsingularity (catches under-determined SUPORT)
kll_eigs, _ = _equilibrated_eigh(K_ll)
kll_scale = max(float(np.max(np.abs(kll_eigs))), 1e-300)
if float(np.min(np.abs(kll_eigs))) <= 1e-11 * kll_scale:
    raise ValueError(
        "USER FATAL MESSAGE (RBMG2): Supported elastic stiffness K_ll is singular — "
        "SUPORT (r-set) is under-determined and does not restrain all rigid-body motions."
    )
```

### Check 7.2 — Real `PASS` / `FAIL` Verdict from $\varepsilon$ and `len(r_in_a) <= 6`
- **Why (Round 1 H3):** Printing a hardcoded `(PASS: < 1e-10)` string even when $\varepsilon = 0.5$ or when 7 redundant `SUPORT` DOFs are specified completely defeats the diagnostic! The verdict is computed strictly from both `len(r_in_a) <= 6` and `max_eps < 1e-10`:

```python
if len(r_in_a) > 6:
    passed = False
    status_msg = f"FAIL (redundant SUPORT: {len(r_in_a)} > 6 DOFs; ε = {max_eps:.3e})"
elif max_eps < 1e-10:
    passed = True
    status_msg = f"PASS (ε = {max_eps:.3e} < 1e-10 — stress-free rigid-body modes)"
else:
    passed = False
    status_msg = f"FAIL (ε = {max_eps:.3e} >= 1e-10 — over-constrained or grounded!)"
```

### Check 7.3 — Empty `l`-set Warning
- **Why (Round 1 H3):** If every remaining `a`-set DOF is placed in `SUPORT` (e.g. a 1-element cantilever with `SPC` at Grid 1 and `SUPORT` at Grid 2), then `l`-set is empty (`nl == 0`) so $K_{ll}$ does not exist. Instead of silently marking `active=False` with no explanation, Step 7 returns `passed=False` with `"WARNING: l-set is empty (all a-set DOFs are in SUPORT — RBMG skipped)"`.

---

## 3. Edge Cases Covered

| Edge Case | Physical Meaning | Step 7 Behavior |
|---|---|---|
| **No `SUPORT` (`r`-set empty)** | Grounded structure (e.g. Case 2 cantilever) or free-free solved purely via Lanczos shift | Cleanly inactive (`passed=True`, `a`-set = `l`-set). |
| **Free-free beam + 6 `SUPORT` on G1 (Cases 1 & 4)** | Valid statically determinate support | `PASS` with $\varepsilon \sim 10^{-20} < 10^{-10}$; `DM` reproduces exact rigid-body kinematics $D_g$. |
| **Grounded model (SPC + SUPORT)** | Over-constrained structure! | `FAIL` with $\varepsilon \sim 0.5 \ge 10^{-10}$, immediately warning the analyst of unintended grounding. |
| **Redundant 7+ `SUPORT` DOFs** | Statically indeterminate support (cannot be stress-free) | `FAIL (redundant SUPORT: 7 > 6 DOFs)`. |
| **Under-determined 3 `SUPORT` DOFs on free-free** | 3 rigid-body rotations remain unrestrained in $K_{ll}$ | Raises `USER FATAL MESSAGE (RBMG2): K_ll is singular`. |

---

**Navigation:** [← Step 6: Guyan Reduction](./step06_guyan_reduction.md) | [Overview](../NASTRAN_SOL103_REVIEW.md) | [Next: Step 8 — Real Eigenvalue Extraction →](./step08_eigensolver_lanczos_sturm.md)
