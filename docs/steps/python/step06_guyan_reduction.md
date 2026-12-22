# Step 6: Static Condensation / Guyan Reduction (`OMIT`)

**NASTRAN DMAP Modules:** `SMP1` (Structural Matrix Partitioner 1 — Stiffness), `SMP2` (Structural Matrix Partitioner 2 — Mass)  
**DOF Transformation:** `f`-set $\rightarrow$ `a`-set (`f = o ∪ a`)  
**Matrices Produced:** `KOO` ($K_{oo}$), `GO` ($G_o$), `KAA` ($K_{aa}$), `MAA` ($M_{aa}$)  
**Implementation:** [`step6_guyan_reduction`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

When the user places DOFs in the **`o`-set** via `OMIT` / `OMIT1` (or inversely defines the **`a`-set** via `ASET`), `SMP1` and `SMP2` statically condense the `o`-set out of $(K_{ff}, M_{ff})$ before eigenvalue extraction.

Partitioning the `f`-set eigenproblem $(K_{ff} - \omega^2 M_{ff}) u_f = 0$ into master (`a`) and omitted (`o`) blocks:

$$\begin{bmatrix} \bar{K}_{aa} & K_{ao} \\ K_{oa} & K_{oo} \end{bmatrix} \begin{bmatrix} u_a \\ u_o \end{bmatrix} - \omega^2 \begin{bmatrix} \bar{M}_{aa} & M_{ao} \\ M_{oa} & M_{oo} \end{bmatrix} \begin{bmatrix} u_a \\ u_o \end{bmatrix} = 0$$

### 1.1 Static Condensation Matrix (`SMP1`)
Neglecting the inertia forces on the omitted DOFs ($-\omega^2 (M_{oa} u_a + M_{oo} u_o) \approx 0$) yields the static equilibrium equation for $u_o$:

$$K_{oa} u_a + K_{oo} u_o = 0 \implies u_o = G_o u_a, \qquad G_o = -K_{oo}^{-1} K_{oa}$$

Substituting $u_f = \begin{bmatrix} I_a \\ G_o \end{bmatrix} u_a$ gives the exact Schur-complement reduced stiffness matrix:

$$K_{aa} = \bar{K}_{aa} + K_{ao} G_o = \bar{K}_{aa} - K_{ao} K_{oo}^{-1} K_{oa}$$

### 1.2 Consistent Guyan Mass Condensation (`SMP2`)
Rather than discarding omitted mass $M_{oo}$, `SMP2` projects the full kinetic energy onto the static condensation basis:

$$M_{aa} = \bar{M}_{aa} + M_{ao} G_o + G_o^T M_{oa} + G_o^T M_{oo} G_o$$

```python
# SMP1: Symmetric factorization & solve K_oo G_o = -K_oa
G_o = la.solve(K_oo, -K_oa, assume_a="sym")
K_aa = symmetrize(K_aa_bar + K_ao @ G_o)

# SMP2: Consistent Guyan mass condensation
M_aa = symmetrize(M_aa_bar + M_ao @ G_o + G_o.T @ M_oa + G_o.T @ M_oo @ G_o)
```

---

## 2. Checks Performed & Why Each One Matters

### Check 6.1 — Empty `a`-set Guard (`len(a_in_f) == 0`)
- **Why (Round 2 H3):** If the user omits every remaining free DOF (e.g. omitting all 12 DOFs of a free-free beam, or omitting all 6 free DOFs of a cantilever), `na == 0`! Without an explicit guard, Step 8 would previously return `HTTP 200` with `0 modes` and `"VERIFIED (0 DOFs)"`! Raising `USER FATAL MESSAGE (SMP1)` immediately catches this invalid model.

```python
if len(a_in_f) == 0:
    raise ValueError(
        "USER FATAL MESSAGE (SMP1): Analysis a-set is empty (0 DOFs remaining after SPC/OMIT) — "
        "at least one unconstrained, non-omitted DOF is required."
    )
```

### Check 6.2 — Unit-Invariant Singularity Check on $K_{oo}$ (`_equilibrated_eigh`)
- **Why (Round 2 H3 & Round 3 H1):**
  1. Inverting $K_{oo}$ fails if the `o`-set contains an unrestrained mechanism (for instance, omitting 11 of 12 DOFs on a free-free beam leaves 5 rigid-body modes inside $K_{oo}$!). Without a pre-check, `scipy.linalg.solve(..., assume_a="sym")` either emits only a `LinAlgWarning` (returning garbage!) or throws a cryptic LAPACK error (`"slice(s) [0] are singular"`).
  2. **Why diagonal equilibration (`_equilibrated_eigh`) is essential:** $K_{oo}$ mixes translational stiffness $[\text{N/m}]$ and rotational stiffness $[\text{N}\cdot\text{m/rad}]$ (which differ by $O(L^2)$). On a $200\,\mu\text{m}$ MEMS cantilever in SI meters, testing plain unscaled eigenvalues of $K_{oo}$ falsely flags valid rotational DOFs as singular! Diagonal congruence scaling $S K_{oo} S$ ($S = \operatorname{diag}(|K_{oo,ii}|^{-1/2})$) normalizes every diagonal entry to $1.0$, making the singularity check 100% independent of unit systems:

```python
# SMP1: Unit-invariant equilibrated check of K_oo nonsingularity (catches o-set mechanisms)
koo_eigs, koo_vecs = _equilibrated_eigh(K_oo)
koo_scale = max(float(np.max(np.abs(koo_eigs))), 1e-300)
sing_mask = np.abs(koo_eigs) <= 1e-11 * koo_scale
if np.any(sing_mask):
    dom_dofs = set()
    for col in np.where(sing_mask)[0]:
        v = np.abs(koo_vecs[:, col])
        vmax = float(np.max(v))
        for loc_i in np.where(v >= 0.25 * vmax)[0]:
            gid, comp = uset.index_dof[int(o_global[loc_i])]
            dom_dofs.add(f"G{gid}:{DOF_LABELS[comp - 1]}")
    dof_str = ", ".join(sorted(dom_dofs)[:8])
    raise ValueError(
        f"USER FATAL MESSAGE (SMP1): Omitted stiffness matrix K_oo is singular or severely "
        f"ill-conditioned (o-set mechanism on DOFs: {dof_str}) — Guyan reduction cannot invert K_oo."
    )
```

---

## 3. Edge Cases & Physical Accuracy Rules

| Case | Mathematical Consequence | Example in Our App |
|---|---|---|
| **No `OMIT` (`len(o_in_f) == 0`)** | Fast pass-through (`a`-set = `f`-set) | Cases 1, 3, and 4 default. |
| **Omitting massless DOFs ($M_{oo} = 0, M_{oa} = 0$)** | Neglected inertia $-\omega^2 M_{oo} u_o \equiv 0$, so Guyan reduction is **100% exact** to machine precision! | **Case 2** (`OMIT` on tip rotations `G2:R1–R3` with point mass): matches exact cantilever frequencies to $1.9 \times 10^{-16}$ and recovers exact $\theta_{z2}/u_{y2} = 1.500000$. |
| **Omitting DOFs carrying mass ($M_{oo} \ne 0$)** | **Approximate:** By Rayleigh–Ritz, frequencies shift **upward** by $O((\omega/\omega_{oo})^2)$ where $\omega_{oo}$ is the lowest clamped `o`-set frequency. Low modes stay very accurate; high modes stiffen significantly, and full-model `SDR2` SPC equilibrium has non-zero residual on the `o`-set. | **Case 4** with `"Omit all interior rotational DOFs"`: Modes 7–14 shift by `< 0.01%`, while Mode 20 shifts `+26.6%` and Mode 36 shifts `+59.3%`. |
| **Why NASTRAN does NOT auto-OMIT massless DOFs** | Global static condensation destroys matrix sparsity (massive fill-in on 1M-DOF models), whereas sparse Lanczos handles massless DOFs natively without forming dense $K_{aa}$. | Our `o`-set stays strictly user-controlled in Step 6 (just like MSC NASTRAN). |

---

**Navigation:** [← Step 5: GPSP & SPC Elimination](./step05_gpsp_and_spc.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 7 — Rigid-Body / SUPORT Processing →](./step07_suport_rbmg.md)
