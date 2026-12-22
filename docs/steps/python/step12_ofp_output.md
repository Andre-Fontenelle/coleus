# Step 12: Output File Processing (`OFP` & `.f06` Reporting)

**NASTRAN DMAP Module:** `OFP` (Output File Processor)  
**Deliverables:** `.f06`-style engineering report (`GPST`, `GPWG`, `RBMG`, `LAMA`, `OUGV1`, `MEFFMASS`), JSON API payload & interactive WebGL 3D mode visualization  
**Implementation:** [`step12_format_f06_output`](../../../sol103_beam.py) (`sol103_beam.py`) & [`assemble_educational_payload`](../../../server.py) (`server.py`)

---

## 1. What Happens in This Step

In commercial NASTRAN, `OFP` formats the internal database tables into human-readable `.f06` ASCII output (and binary `.op2` / `.h5` files for post-processors like Patran, Femap, or HyperView). In our educational solver, Step 12 formats a complete `.f06`-style engineering summary containing every key SOL 103 deliverable in standard NASTRAN order:

1. **Header & DOF Reduction Pipeline Summary:** Shows exact set dimensions `g -> (m) n -> (s) f -> (o) a -> (r) l`, which Step 8 eigensolver ran (ARPACK Lanczos vs. LAPACK `eigh`, plus `(ARPACK fallback)` if fallback occurred), the lower/upper Sturm sequence counts & verdict, max $M$-orthogonality error, and max backward-error residual.
2. **`GRID POINT SINGULARITY TABLE (GPST)` (when `GPSP` detects singularities):** Lists every flagged `(GRID, COMP, STIFFNESS RATIO, ACTION)` row plus explicit `USER WARNING (GPSP/AUTOSPC)` lines (including `[SKEWED SINGULARITY]` alerts).
3. **`OUTPUT FROM GRID POINT WEIGHT GENERATOR (GPWG)` (unless `PARAM,GRDPNT,-1`):** Prints `GRDPNT` coordinates, input-unit total weight/mass (`WTMASS` divided out), Center of Gravity (CG), and Principal Inertias about CG.
4. **`RBMG1–RBMG4` `SUPORT` Grounding Verdict (when `r`-set is active):** Prints `PASS` or `FAIL` based strictly on $\varepsilon < 10^{-15}$ and $n_r \le 6$.
5. **`REAL EIGENVALUES` (`LAMA` table):** Prints `MODE NO.`, `EXTRACTION ORDER`, raw unclipped `EIGENVALUE` $(\text{rad/s})^2$, `RADIANS` $(\text{rad/s})$, `CYCLES` $(\text{Hz})$, `GENERALIZED MASS`, `GENERALIZED STIFFNESS`, plus explicit `[RB]` (rigid-body) or `[NEG EIG]` (genuinely negative eigenvalue) tags.
6. **`REAL EIGENVECTORS` (`OUGV1`):** Prints all 6 nodal displacement components (`T1..R3`) at every grid for every mode.
7. **`MEFFMASS` Summary:** Prints **both** total captured effective mass in `WTMASS`-scaled mass units **and** dimensionless captured fractions (`% of WTMASS*M0`).

---

## 2. Checks & Formatting Safeguards (and Why They Matter)

### Check 12.1 — Never Overwrite Raw Eigenvalues to `0.0` (Round 2 C1)
- **Why:** Earlier versions printed `0.0` in the `EIGENVALUE` column whenever `is_rigid_body` was `True`. If a subtle bug ever misclassified a real elastic mode as rigid-body, overwriting `EIGENVALUE` to `0.0` while printing non-zero `CYCLES` and `GENERALIZED STIFFNESS` created contradictory, untrustworthy output! Always printing the actual computed `float(lam)` alongside `[RB]` or `[NEG EIG]` keeps the `LAMA` table 100% transparent and auditable:

```python
for i, lam in enumerate(res.read.eigenvalues):
    is_neg = bool(res.read.is_negative_eig[i])
    is_rb = bool(res.read.is_rigid_body[i])
    tag = "  [NEG EIG]" if is_neg else ("  [RB]" if is_rb else "")
    lines.append(
        f"  {i + 1:4d}      {int(res.read.extraction_order[i]):4d}     "
        f"{float(lam):16.6E}    {res.modal.radians[i]:16.6E}    {res.modal.cycles_hz[i]:16.6E}    "
        f"{res.modal.gen_mass[i]:16.6E}    {res.modal.gen_stiff[i]:16.6E}{tag}"
    )
```

### Check 12.2 — Explicit `GPST` Table & Warnings Whenever `AUTOSPC` Fires (Round 2 H2)
- **Why:** Silent auto-constraints are one of the most dangerous traps in finite-element analysis (they can artificially stiffen a slender beam or remove rigid-body modes!). Printing every single auto-constrained DOF in the `GPST` banner guarantees the engineer sees immediately what `AUTOSPC` touched:

```python
if res.sce.autospc_dofs:
    lines.append("\n                       G R I D   P O I N T   S I N G U L A R I T Y   T A B L E   (GPST)")
    lines.append("    GRID ID.   TYPE   COMPONENT   STIFFNESS RATIO   ACTION")
    action_str = "AUTOSPC -> s-set" if res.model.autospc else "SINGULAR (AUTOSPC=NO)"
    for gid, comp, ratio in res.sce.autospc_dofs:
        lines.append(f"    {gid:8d}     G       {DOF_LABELS[comp - 1]:<6s}     {ratio:13.4E}   {action_str}")
```

### Check 12.3 — Safe Division for `MEFFMASS` Captured Fractions (Round 3 M4)
- **Why:** On a point-mass model with zero rotary inertia along `R1` (`m0_mass_diag[3] == 0`), dividing `meff_sum / m0_mass_diag` inside `np.where` still evaluates `0.0 / 0.0` and raises a NumPy `RuntimeWarning`. Using `np.divide(..., out=np.zeros(6), where=m0_mass_diag > 0.0)` keeps output warning-free and unit-invariant across arbitrary `PARAM,WTMASS`:

```python
meff_sum = np.sum(res.sdr2.effective_mass, axis=0)
m0_mass_diag = np.diag(res.gpwg.M0) * res.model.wtmass
meff_frac = np.divide(100.0 * meff_sum, m0_mass_diag, out=np.zeros(6), where=m0_mass_diag > 0.0)
lines.append("\n  [Step 11: MEFFMASS Total Captured (WTMASS-scaled mass units)]  "
             + "  ".join(f"{DOF_LABELS[d]}={meff_sum[d]:.4g}" for d in range(6)))
lines.append("  [Step 11: MEFFMASS Captured Fraction (% of WTMASS*M0)]      "
             + "  ".join(f"{DOF_LABELS[d]}={meff_frac[d]:.1f}%" for d in range(6)))
```

### Check 12.4 — Interactive Web UI Safeguards (`server.py`, `app.js`, `viewer3d.js`, `matrixInspector.js`)
For the web-based Step 12 interactive explorer:
- **Large-matrix memory & bandwidth protection:** Matrices are cached server-side (`RUN_CACHE`) and served on demand as peak-preserving downsampled heatmaps (`≤ 140×140`) or paginated numeric slices (`12×12` windows), with graceful HTTP 404 recovery if a run expires from the cache (Round 3 M7).
- **Async race protection:** `runSolve()` uses an `AbortController` + monotonic `solveSeq` counter so fast preset switching never lets a slower old response overwrite a newer result (Round 4 M1).
- **Accurate 3D rendering:** `viewer3d.js` orients beam cross-sections by the exact `CBAR` local frame `(e_x, e_y, e_z)` from `bar.v` and scales camera `near`/`far` frustum planes proportionally to beam length $L$ so beams from millimeters to hundreds of meters render unclipped (Round 3 M5).

---

**Navigation:** [← Step 11: SDR2 Forces & MEFFMASS](./step11_sdr2_forces_and_meffmass.md) | [Back to Overview (`NASTRAN_SOL103_REVIEW.md`)](../../NASTRAN_SOL103_REVIEW.md)
