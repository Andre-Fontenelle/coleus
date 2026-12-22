# Step 10: Primary Data Recovery — Eigenvector Back-Expansion (`SDR1`)

**NASTRAN DMAP Module:** `SDR1` (Stress Data Recovery 1 — Displacement Recovery)  
**DOF Transformation:** `a`-set $\rightarrow$ `f`-set $\rightarrow$ `n`-set $\rightarrow$ `g`-set  
**Matrices Produced:** `PHIO` ($\Phi_o$), `PHIF` ($\Phi_f$), `PHIN` ($\Phi_n$), `PHIM` ($\Phi_m$), `PHIG` ($\Phi_g$, also output as `OUGV1`)  
**Implementation:** [`step10_sdr1_back_expand`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Step 8 and Step 9 produced normalized mode shapes $\Phi_a$ **only on the reduced `a`-set** (which can be far smaller than the full model when `OMIT`, `SPC`, and `MPC` are active). To visualize the deformed 3D structure and compute element stresses/forces and reactions, `SDR1` walks **backward up the exact reduction hierarchy** from Steps 6, 5, and 4:

```text
a-set (Phi_a)
  ├──[Step 6 inverse: Phi_o = G_o Phi_a]──► merge (a, o) ──► f-set (Phi_f)
  ├──[Step 5 inverse: Phi_s = 0        ]──► merge (f, s) ──► n-set (Phi_n)
  └──[Step 4 inverse: Phi_m = G_m Phi_n]──► merge (n, m) ──► g-set (Phi_g / OUGV1)
```

### 10.1 Guyan Back-Expansion (`a` $\rightarrow$ `f`)
Recover the omitted `o`-set modal displacements using the static condensation matrix $G_o = -K_{oo}^{-1} K_{oa}$ saved in Step 6:

$$\Phi_o = G_o \Phi_a, \qquad \Phi_f = \operatorname{merge}(\Phi_a,\; \Phi_o)$$

### 10.2 SPC Re-Insertion (`f` $\rightarrow$ `n`)
Re-insert zeros at all single-point constrained (`s`-set: user `SPC` + `GRID.ps` + `AUTOSPC`) DOFs:

$$\Phi_s = 0, \qquad \Phi_n = \operatorname{merge}(\Phi_f,\; 0)$$

### 10.3 MPC Back-Expansion (`n` $\rightarrow$ `g`)
Recover all dependent `m`-set DOFs using the MPC transformation matrix $G_m = -R_{mm}^{-1} R_{mn}$ saved in Step 4:

$$\Phi_m = G_m \Phi_n, \qquad \Phi_g = \operatorname{merge}(\Phi_n,\; \Phi_m)$$

```python
# 10.1 Guyan back-expansion: a -> f
phi_o = smp.G_o @ modal.phi_a_norm if len(smp.o_in_f) > 0 else np.zeros((0, n_modes))
phi_f = np.zeros((len(sce.f_in_n), n_modes), dtype=float)
phi_f[smp.a_in_f, :] = modal.phi_a_norm
if len(smp.o_in_f) > 0:
    phi_f[smp.o_in_f, :] = phi_o

# 10.2 SPC re-insertion: f -> n (Phi_s = 0)
phi_n = np.zeros((len(uset.n_set), n_modes), dtype=float)
phi_n[sce.f_in_n, :] = phi_f

# 10.3 MPC back-expansion: n -> g
phi_m = mce.G_m @ phi_n if len(uset.m_set) > 0 else np.zeros((0, n_modes))
phi_g = np.zeros((uset.ng, n_modes), dtype=float)
phi_g[uset.n_set, :] = phi_n
if len(uset.m_set) > 0:
    phi_g[uset.m_set, :] = phi_m
```

---

## 2. Mathematical Invariants Verified by `SDR1`

When `MPC`, `SPC`, and `OMIT` are all active simultaneously, a properly implemented `SDR1` guarantees **four exact algebraic invariants** (all verified to $\sim 10^{-16}$ in our audit tests!):

1. **Exact MPC Satisfaction:** $R_{mg} \Phi_g = 0$ for every mode.
   - Example (Case 3 axial mode with $u_{x2} + u_{x1} = 0$): `u_x1 = +0.316228`, `u_x2 = -0.316228`, sum = `0.00e+00`.
2. **Exact SPC Satisfaction:** $\Phi_g[\text{s\_global}, :] = 0$ identically.
3. **Exact Guyan Kinematics:** $\Phi_g[\text{o\_global}, :] = G_o \Phi_a$.
   - Example (Case 2 cantilever tip bending): omitting tip rotations recovers the exact Euler–Bernoulli tip slope $\theta_{z2} / u_{y2} = 3 / (2L) = 1.500000$.
4. **Energy / Generalized Mass Preservation:** Because Steps 4 and 6 used exact congruence transformations ($T_{gn}^T M_{gg} T_{gn}$ and $T_{fa}^T M_{ff} T_{fa}$), the full `g`-set eigenvectors satisfy:
   $$\Phi_g^T M_{gg} \Phi_g = M_{hh}, \qquad \Phi_g^T K_{gg} \Phi_g = K_{hh}$$
   to machine precision ($\sim 5 \times 10^{-16}$)!

---

## 3. Edge Cases Covered

| Edge Case | What Could Go Wrong | How Step 10 Handles It |
|---|---|---|
| **Combined `MPC` + `SPC` + `OMIT`** | Scattering indices into wrong parent set (`g_global` vs `f_in_n` vs `a_in_f`) | Strictly indexes each merge using the local parent index arrays (`a_in_f`, `o_in_f` $\rightarrow$ `f_in_n` $\rightarrow$ `n_set`, `m_set`). |
| **`NORM = MAX` + `OMIT` / `MPC`** | Note that `NORM = MAX` normalizes max amplitude on the `a`-set in Step 9; a recovered `o`-set or `m`-set DOF (e.g. a tip rotation $\theta_{z2} = 1.5$ when $u_{y2} = 1.0$) can have $|\phi_g| > 1$! | Matches MSC NASTRAN `EIGRL NORM=MAX` behavior (and Case 2's analytical verification `theta_z2/u_y2 = 1.500000`). |
| **Empty `o`-set, `s`-set, or `m`-set** | Matmul on `(0, n)` shapes | Explicit length guards return clean `(0, n_modes)` arrays. |

---

**Navigation:** [← Step 9: Normalization & Modal Properties](./step09_normalization_modal_props.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 11 — Forces & Effective Mass (SDR2) →](./step11_sdr2_forces_and_meffmass.md)
