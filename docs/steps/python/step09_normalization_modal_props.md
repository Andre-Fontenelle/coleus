# Step 9: Eigenvector Normalization & Generalized Modal Properties

**NASTRAN DMAP Modules:** `READ`, `MODERS` (Modal Matrix Generator)  
**DOF Set:** `h`-set (Modal coordinates, $n_{\text{modes}} \times n_{\text{modes}}$)  
**Matrices Produced:** Normalized `PHIA` ($\Phi_a$), `MHH` ($M_{hh}$), `KHH` ($K_{hh}$), natural frequencies $\omega_i, f_i$  
**Implementation:** [`step9_normalize_and_generalized_props`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Eigenvectors $\phi_{a,i}$ from $(K_{aa} - \lambda_i M_{aa})\phi_{a,i} = 0$ are only unique up to an arbitrary nonzero scalar multiplier (if $\phi$ is a mode shape, so is $-5\phi$). Step 9 applies the user's chosen `EIGRL` normalization rule (`NORM`), projects $(K_{aa}, M_{aa})$ into **modal coordinates** ($h$-set), and computes natural frequencies:

### 1.1 Normalization Methods (`EIGRL NORM`)
- **`NORM = MASS` (MSC NASTRAN default — required for downstream modal dynamic response SOL 111 / SOL 112):**
  $$\phi_{a,i} \leftarrow \frac{\phi_{a,i}}{\sqrt{\phi_{a,i}^T M_{aa} \phi_{a,i}}} \implies M_{hh} = \Phi_a^T M_{aa} \Phi_a = I, \qquad K_{hh} = \Phi_a^T K_{aa} \Phi_a = \Lambda$$
  In modal coordinates $u_a = \Phi_a \xi$, the coupled $n_a$-DOF equations of motion decouple into $n_{\text{modes}}$ independent single-DOF oscillators $\ddot{\xi}_i + \omega_i^2 \xi_i = \phi_{a,i}^T f(t)$ with unit generalized mass $m_i = 1$ and generalized stiffness $k_i = \lambda_i = \omega_i^2$.
- **`NORM = MAX` (unity largest component — convenient for visual inspection of mode shapes):**
  $$\phi_{a,i} \leftarrow \frac{\phi_{a,i}}{\max_k |\phi_{a,i,k}|}$$
  Now each mode shape has peak amplitude $+1.0$, and its generalized mass $m_i = \phi_{a,i}^T M_{aa} \phi_{a,i} \ne 1$ and generalized stiffness $k_i = \lambda_i m_i$ scale proportionally.

### 1.2 Frequency Conversion
$$\omega_i = \sqrt{\max(0, \lambda_i)} \;\;[\text{rad/s}], \qquad f_i = \frac{\omega_i}{2\pi} \;\;[\text{Hz}]$$

```python
for j in range(n_modes):
    vec = phi_norm[:, j]
    # Deterministic sign convention: make largest-magnitude component positive
    if vec[int(np.argmax(np.abs(vec)))] < 0.0:
        vec = -vec
    if norm_method.upper() == "MASS":
        gm = float(vec @ M_aa @ vec)
        vec = vec / np.sqrt(gm) if gm > 0.0 else vec
    elif norm_method.upper() == "MAX":
        mx = float(np.max(np.abs(vec)))
        vec = vec / mx if mx > 0.0 else vec
    else:
        raise ValueError(f"Unsupported EIGRL NORM method: {norm_method}")
    phi_norm[:, j] = vec

M_hh = symmetrize(phi_norm.T @ M_aa @ phi_norm)
K_hh = symmetrize(phi_norm.T @ K_aa @ phi_norm)
```

---

## 2. Checks Performed & Why Each One Matters

### Check 9.1 — Deterministic Sign Convention
- **Why:** LAPACK and ARPACK can return either $+\phi_i$ or $-\phi_i$ depending on BLAS version or platform. Flipping the sign whenever the largest-magnitude component is negative guarantees reproducible mode-shape tables and consistent animation polarity.

### Check 9.2 — Scale-Normalized $M$-Orthogonality Quality Check
- **Why:** For any two distinct eigenmodes ($i \ne j$), symmetric $(K_{aa}, M_{aa})$ guarantees exact $M$-orthogonality: $\phi_i^T M_{aa} \phi_j = 0$. Measuring the normalized off-diagonal entries of $M_{hh}$ immediately reveals loss of orthogonality (e.g. from Lanczos ghost modes or shift-invert squashing in Round 5 M5!):

$$\varepsilon_{\text{ortho}} = \max_{i \ne j} \frac{|M_{hh,ij}|}{\sqrt{m_i \, m_j}}$$

Notice dividing by $\sqrt{m_i m_j}$ ensures the orthogonality check works identically for **both** `NORM = MASS` ($m_i = 1$) and `NORM = MAX` ($m_i$ arbitrary!).

```python
if n_modes > 1:
    scale_mat = np.sqrt(np.maximum(np.outer(gen_mass, gen_mass), 1e-30))
    off_diag = np.abs(M_hh - np.diag(gen_mass)) / scale_mat
    max_ortho_err = float(np.max(off_diag))
else:
    max_ortho_err = 0.0
```

### Check 9.3 — Safe Square Root for Tiny Negative Round-Off on Rigid-Body Modes
- **Why:** Rigid-body modes ($\lambda = 0$ mathematically) often compute to $\lambda \approx -1.5 \times 10^{-12}$ due to floating-point round-off. Using `np.sqrt(np.maximum(0.0, read_res.eigenvalues))` prevents `NaN` in `radians` and `cycles_hz`, while Step 8's `is_negative_eig` flag and Step 12's unclipped `EIGENVALUE` column ensure genuinely negative eigenvalues ($\lambda < 0$, non-RB) are still explicitly highlighted with `[NEG EIG]`!

---

## 3. Edge Cases Covered

| Edge Case | What Happens | How Step 9 Handles It |
|---|---|---|
| **Zero modes extracted (empty `[V1, V2]` band)** | `n_modes == 0` | Loop runs 0 times; `M_hh` and `K_hh` are clean `(0, 0)` arrays; `max_ortho_err = 0.0`. |
| **Single mode extracted (`n_modes == 1`)** | No off-diagonal pairs `(i != j)` exist | Guarded by `if n_modes > 1:` so `np.max` never sees an empty slice. |
| **`NORM = MAX` with huge/tiny mass units** | $m_i$ could be $10^{-15}$ (MEMS) or $10^6$ (large mass) | Normalized off-diagonal ratio `|M_hh[i,j]| / sqrt(m_i * m_j)` remains dimensionless ($\sim 10^{-16}$). |
| **Consistency with Step 11 `MEFFMASS`** | `MEFFMASS` must be **invariant** to `NORM = MASS` vs `NORM = MAX`! | Because Step 11 divides $(\phi_g^T M_{gg} D_g)^2$ by `gen_mass` ($m_i$), changing `NORM` leaves `MEFFMASS` unchanged to $10^{-16}$. |

---

**Navigation:** [← Step 8: Real Eigenvalue Extraction](./step08_eigensolver_lanczos_sturm.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 10 — Eigenvector Back-Expansion (SDR1) →](./step10_sdr1_back_expansion.md)
