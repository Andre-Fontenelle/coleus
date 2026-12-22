# Step 11: Secondary Data Recovery — SPC Forces, Element Nodal Forces & Effective Mass

**NASTRAN DMAP Modules:** `SDR2` (Stress Data Recovery 2), `GPF` (Grid Point Forces), `MEFFMASS`  
**Inputs:** Full `g`-set eigenvectors $\Phi_g$, eigenvalues $\Lambda$, $K_{sf}, M_{sf}$, element records, $M_{gg}$, $D_g$  
**Outputs:** `QG` (`OQG1` modal SPC reactions), Element Local Nodal Forces ($k_e u_e$), Participation Factors $\Gamma$, Modal Effective Mass `MEFFMASS`  
**Implementation:** [`step11_sdr2_forces_and_meffmass`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Once full `g`-set mode shapes $\Phi_g$ exist, `SDR2` recovers derived engineering quantities for every extracted mode:

### 11.1 Modal SPC Reaction Forces (`OQG1`)
From the constrained (`s`-set) rows of the `n`-set dynamic equilibrium equation $(K_{nn} - \lambda M_{nn}) \phi_n = q_n$ (with $\phi_s = 0$):

$$Q_s = K_{sf} \Phi_f - M_{sf} \Phi_f \Lambda$$

Placed into the `s`-set rows of `Q_g` (zeros elsewhere), $Q_s$ represents the exact reaction forces and moments the boundary supports must exert to hold the structure in each normalized mode shape.
- Notice the **inertia coupling term $-M_{sf} \Phi_f \Lambda$**: for lumped mass (`COUPMASS <= 0`), $M_{sf} = 0$; for consistent mass (`COUPMASS > 0`), $M_{sf} \ne 0$, and omitting $-M_{sf} \Phi_f \Lambda$ breaks global force equilibrium on a consistent-mass cantilever!

```python
Q_g = np.zeros((uset.ng, n_modes), dtype=float)
if len(sce.s_in_n) > 0 and n_modes > 0:
    Q_s = sce.K_sf @ sdr1.phi_f - (sce.M_sf @ sdr1.phi_f) * read_res.eigenvalues[np.newaxis, :]
    Q_g[sce.s_global, :] = Q_s
```

### 11.2 Element Local Modal Nodal Forces ($f_e^{\text{local}} = k_e^{\text{local}} T_e \Phi_{g,e}$)
For each `CBAR` element, extract its 12 global nodal displacements $\Phi_{g,e}$, rotate into the element local frame via $T_e$, and multiply by $k_e^{\text{local}}$:

$$f_e^{\text{local}} = k_e^{\text{local}} \bigl(T_e \Phi_{g,e}\bigr)$$

> **Sign-Convention Caveat (Round 2 M4):** $f_e^{\text{local}} = k_e^{\text{local}} u_e^{\text{local}}$ gives the **element nodal forces** (the 12 forces/moments applied *by the nodes onto the element*, where axial tension gives $-P$ at End A and $+P$ at End B). Commercial NASTRAN's `OEF1` converts these into internal engineering beam resultants by flipping End-A signs so tension is $+P$ at both ends. Our UI and docs explicitly label this matrix `Element Local Nodal Forces (CBAR 101: k_e u_e)` to avoid any sign confusion.

### 11.3 Modal Participation Factors ($\Gamma$) & Modal Effective Mass (`MEFFMASS`)
Using Step 3's $n_g \times 6$ rigid-body transformation matrix $D_g$, compute the modal coupling vector $L = \Phi_g^T M_{gg} D_g$ ($n_{\text{modes}} \times 6$), then normalize by each mode's generalized mass $m_i = M_{hh,ii}$:

$$\Gamma_{i,d} = \frac{\phi_{g,i}^T M_{gg} d_{g,d}}{m_i}, \qquad M_{\text{eff}, i, d} = \frac{\bigl(\phi_{g,i}^T M_{gg} d_{g,d}\bigr)^2}{m_i}$$

- $\Gamma_{i,d}$ tells you how strongly base acceleration in rigid-body direction $d \in \{T1, T2, T3, R1, R2, R3\}$ excites mode $i$.
- $M_{\text{eff}, i, d}$ tells you **how much physical mass (for `T1–T3`) or rotational inertia about `GRDPNT` (for `R1–R3`)** participates in mode $i$ (in `WTMASS`-scaled mass units, completely independent of `NORM = MASS` vs `NORM = MAX`!).

```python
L_mat = sdr1.phi_g.T @ M_gg @ gpwg.D_g
gm_col = modal.gen_mass[:, np.newaxis]
participation = np.where(gm_col > 0.0, L_mat / gm_col, 0.0)
effective_mass = np.where(gm_col > 0.0, (L_mat**2) / gm_col, 0.0)
```

---

## 2. Exact `MEFFMASS` Completeness Identity & Subtle Pitfalls

Many introductory FEA guides loosely state *"the sum of modal effective masses equals total model mass."* Through our adversarial audits (Round 2 M2, Round 3 M3/M4, Round 4 M2), we pinned down the **exact** theorem and all four caveats every NASTRAN analyst should know:

1. **The Exact Sum Rule (No `OMIT`, Nonsingular $M_{ff}$, All $n_f$ Modes):**
   Because $\phi_s = 0$, $L_i = \phi_f^T (M_{ff} D_f + M_{fs} D_s)$. Summing over a complete $M_{ff}$-orthonormal basis ($\Phi_f \Phi_f^T = M_{ff}^{-1}$) yields:
   $$\sum_{i=1}^{n_f} M_{\text{eff}, i, d} = \operatorname{diag}\!\Bigl((M_{ff} D_f + M_{fs} D_s)^T M_{ff}^{-1} (M_{ff} D_f + M_{fs} D_s)\Bigr)_d$$
   - For **lumped mass** ($M_{fs} = 0$) or **free-free models** (no `SPC`s), this simplifies to $\operatorname{diag}(D_f^T M_{ff} D_f)_d$.
   - For **consistent mass** (`COUPMASS = +1`) **with `SPC`s**, the off-diagonal support-coupling block $M_{fs} D_s$ is nonzero and adds ~5–6% effective mass above $D_f^T M_{ff} D_f$!
2. **With Guyan `OMIT` on Massive DOFs:** $\Phi_f$ spans only the $n_a$-dimensional Guyan subspace rather than $\mathbb{R}^{n_f}$, so the sum deviates slightly from the full-model identity.
3. **With `MPC`s That Block Rigid-Body Motion:** E.g. Case 3's `u_x2 + u_x1 = 0` prevents rigid `T1` translation, so `MEFFMASS` in `T1` sums to `0.0` (while `T2` still captures `100%`!).
4. **`WTMASS` Units & Effective Mass Fractions (Round 3 M4 & Round 4 M2):**
   - `MEFFMASS` is in `WTMASS`-scaled **mass** units (`0.0259` when `WTMASS = 1/386.09`), while `GPWG` divides `WTMASS` out (`10.0` input weight units).
   - Dividing `MEFFMASS` by `WTMASS * diag(M0)` produces dimensionless **Modal Effective Mass Fractions** (`%`) matching MSC NASTRAN!
   - Because total structural mass `WTMASS * diag(M0)` includes mass welded directly to `SPC`-fixed grids, **Case 2** (5 kg at fixed Grid 1 + 5 kg at free Grid 2) caps at **`50.0%`** even when 100% of dynamic modes are extracted — fixed-boundary mass can never move!

---

## 3. Edge Cases Covered

| Edge Case | Physical / Numerical Consequence | Verification / Behavior |
|---|---|---|
| **Global dynamic equilibrium on a skewed 3D cantilever with offset `CONM2` and consistent mass** | $\sum Q_s + \text{inertia resultant} = 0$ must close in all 6 components | Verified to $9.5 \times 10^{-16}$ across every mode! |
| **Guyan `OMIT` on massive DOFs** | Approximate `o`-set modes have nonzero $K_{gg}\phi_g - \lambda M_{gg}\phi_g$ on omitted DOFs | Inherent to Guyan reduction in real NASTRAN; SPC equilibrium does not close to zero when massive DOFs are omitted. |
| **Zero-inertia direction (e.g. `R1 = 0` on point-mass beam)** | `m0_mass_diag[3] == 0` causes `0/0` `RuntimeWarning` in naive `np.where` | Guarded via `np.divide(..., out=np.zeros(6), where=m0_mass_diag > 0.0)`. |

---

**Navigation:** [← Step 10: SDR1 Back-Expansion](./step10_sdr1_back_expansion.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 12 — Output File Processing (OFP) →](./step12_ofp_output.md)
