# Step 8: Real Eigenvalue Extraction — Lanczos, Massless Condensation & Sturm Check

**NASTRAN DMAP Modules:** `READ` (Real Eigenvalue Analysis Driver), `REIGL` (Lanczos Eigensolver), `DCMP` (Symmetric Decomposition), `FBS` (Forward-Backward Substitution)  
**DOF Transformation:** `a`-set $\rightarrow$ `h`-set (Modal coordinates, $n_{\text{modes}}$)  
**Matrices Produced:** `K_sigma` ($K_\sigma$), `L` & `D` (Bunch–Kaufman factors), `LAMA` ($\lambda_i$), `PHIA` (raw $\Phi_a$)  
**Implementation:** [`step8_read_eigensolver`](../../../sol103_beam.py) & [`sturm_count_ldl`](../../../sol103_beam.py) (`sol103_beam.py`)

---

## 1. What Happens in This Step

Step 8 is the numerical heart of SOL 103. It solves the generalized symmetric eigenvalue problem on the `a`-set:

$$(K_{aa} - \lambda M_{aa}) \phi_a = 0, \qquad \lambda_i = \omega_i^2 = (2\pi f_i)^2$$

subject to the user's `EIGRL` extraction window (`V1`, `V2` in Hz and/or `ND` desired root count).

### 1.1 Shift-and-Invert Spectral Transformation
Because free-free structures have singular $K_{aa}$ (6 rigid-body modes at $\lambda = 0$), NASTRAN shifts the stiffness matrix by a negative shift $\sigma < 0$ so $K_\sigma = K_{aa} - \sigma M_{aa}$ is strictly positive definite, and transforms the eigenproblem into:

$$(K_{aa} - \sigma M_{aa})^{-1} M_{aa} \, \phi_a = \theta \, \phi_a, \qquad \theta_i = \frac{1}{\lambda_i - \sigma} \iff \lambda_i = \sigma + \frac{1}{\theta_i}$$

- Eigenvalues $\lambda_i$ closest to $\sigma$ (the lowest structural modes, including $\lambda = 0$ rigid-body modes!) map to the **largest** $|\theta_i|$, which Krylov/Lanczos methods (`scipy.sparse.linalg.eigsh` / ARPACK) converge to fastest.
- After extraction, **Rayleigh quotient refinement** $\lambda_i = (\phi_i^T K_{aa} \phi_i) / (\phi_i^T M_{aa} \phi_i)$ removes catastrophic cancellation in $\sigma + 1/\theta_i$ near $\lambda = 0$ and guarantees exact consistency with Step 9's generalized stiffness $K_{hh} = \Lambda M_{hh}$.

### 1.2 Exact Massless-DOF Static Condensation (Solving `C1` & `M5` at the Root!)
With lumped mass (`COUPMASS <= 0`), rotational DOFs carry zero mass ($M_{aa}$ is positive **semi-definite**, `m_rank < na`). Passing a semi-definite $M_{aa}$ directly into ARPACK or into `la.eigh(M_aa, K_sigma)` causes two notorious numerical failures we uncovered in Round 5:
1. **Null($M$) contamination in ARPACK (`C1`):** Unconverged Ritz vectors pick up tiny massless rotational noise, adding positive strain energy to $\phi^T K \phi$ without changing $\phi^T M \phi$ and inflating fundamental frequencies by **7–14%**!
2. **Shift-invert squashing (`M5`):** When $|\sigma| \ll \lambda_{\max}$ (e.g. $|\sigma| \sim 10^{-4}$ vs. $\lambda_{\max} \sim 4 \times 10^{11}$), high finite modes get mapped to $\theta_{\min}/\theta_{\max} \sim 10^{-15}$ inside `eigh(M_aa, K_sigma)`, losing orthogonality (`0.155` error!).

Because $M_{zz} = 0$ on the massless subspace, static condensation $u_z = -K_{zz}^{-1} K_{zm} u_m$ introduces **zero approximation**:

$$\tilde{K} = K_{mm} - K_{mz} K_{zz}^{-1} K_{zm}, \qquad \tilde{M} = M_{mm} \quad (\text{strictly positive definite!})$$

Solving $(\tilde{K}, \tilde{M})$ eliminates $\operatorname{null}(M)$ completely and recovers exact full `a`-set eigenvectors via $\phi_a = [I;\; G_z] \phi_m$:

```python
# Exact Schur-complement condensation of massless DOFs: u_z = -K_zz^{-1} K_zm u_m
zero_coord_mask = m_row_max == 0.0
if int(np.sum(zero_coord_mask)) == (na - m_rank):
    z_idx = np.where(zero_coord_mask)[0]
    m_idx = np.where(~zero_coord_mask)[0]
    K_zz = symmetrize(K_aa[np.ix_(z_idx, z_idx)])
    K_zm = K_aa[np.ix_(z_idx, m_idx)]
    K_mm = K_aa[np.ix_(m_idx, m_idx)]
    G_z = la.solve(K_zz, -K_zm, assume_a="sym")
    K_eff = symmetrize(K_mm + K_zm.T @ G_z)
    M_eff = symmetrize(M_aa[np.ix_(m_idx, m_idx)])
```
*(A general QR orthogonal-complement fallback handles non-coordinate massless subspaces from rotated/MPC-coupled `CONM2`s identically.)*

---

## 2. Checks Performed & Why Each One Matters

Step 8 has the heaviest verification logic in the entire pipeline. Every single check below exists because of a real numerical failure mode!

### Check 8.1 — Exact Massless-Mechanism Check: $\operatorname{null}(K_{aa}) \cap \operatorname{null}(M_{aa})$ (`USER FATAL MESSAGE 9137`)
- **Why (Round 1 H2, Round 3 H1, Round 4 C1):** If a vector $v \ne 0$ lies in **both** $\operatorname{null}(K)$ and $\operatorname{null}(M)$ (e.g., rigid torsion of a free-free lumped-mass beam with zero `CONM2` rotary inertia), then $K_\sigma = K - \sigma M$ is singular for *every* shift $\sigma$!
- **Why you must NOT test $K_\sigma$ directly:** Testing `_equilibrated_eigh(K_sigma)` fails falsely on fine meshes (40-el Case 4), slender consistent-mass rods, and the large-mass method ($m = 10^6$), because shrinking $|\sigma|$ makes valid rigid-body eigenvalues of $K_\sigma$ dip below `1e-11` even when $M_{aa}$ is positive definite!
- **Exact test:**
  1. Compute equilibrated rank of $M_{aa}$ **first**. If $M_{aa}$ has full rank (`m_is_pd = True`), $\operatorname{null}(M_{aa}) = \{0\}$ so a massless mechanism is mathematically impossible — **skip!**
  2. Otherwise, form orthonormal basis $N$ of $\operatorname{null}(M_{aa})$ and test the equilibrated rank of $K_{\text{null}} = N^T K_{aa} N$ (normalized against the un-cancelled diagonal stiffness along each null direction). Zero dependence on $\sigma$, mesh size, units, or large-mass ratios!

```python
if has_massless:
    N_raw = s_m[:, np.newaxis] * m_eq_vecs[:, m_null_mask]
    N_basis, _ = la.qr(N_raw, mode="economic")
    K_null = symmetrize(N_basis.T @ K_aa @ N_basis)
    k_diag_abs = np.abs(np.diag(K_aa))
    k_null_ref = np.sum((N_basis**2) * k_diag_abs[:, np.newaxis], axis=0)
    kn_scale_vec = np.maximum(np.abs(np.diag(K_null)), k_null_ref)
    ...
    kn_eigs, kn_vecs = la.eigh(K_null_eq)
    if np.any(np.abs(kn_eigs) <= 1e-11 * max(float(np.max(np.abs(kn_eigs))), 1.0)):
        raise ValueError("USER FATAL MESSAGE 9137 (READ): Massless mechanism detected...")
```

### Check 8.2 — Unit-Invariant Shift $\sigma$ Above the Rigid-Body Round-Off Floor
- **Why (Round 3 H2 & Round 5 H1):**
  - Using `tr(K)/tr(M)` overestimates $\lambda_1$ by $10^5\times$ on lumped-mass beams, ruining ARPACK spectral separation. Instead, per-DOF diagonal Rayleigh quotients $\tilde{K}_{ii} / \tilde{M}_{ii}$ have exact units of $(\text{rad/s})^2$ regardless of units or DOF type!
  - Conversely, on models with extreme inertias (`I = 1e-12` or `I = 6000`), $|\sigma|$ can drop *inside* the floating-point round-off noise band of zero rigid-body eigenvalues ($\pm O(\epsilon_{\text{mach}} \hat{\lambda}_{\max} n_e)$), making $K_\sigma$ indefinite (`sturm_low > 0`)!
  - The base shift therefore has a floor at the round-off level: `1e-15 * n_e * lam`. It must not use the largest $\tilde{K}_{ii} / \tilde{M}_{ii}$ as it is, because a mass left over from rounding (`1e-27`) makes that huge, and the shift then hides the lowest modes. With `mean = sum(K_ii) / sum(M_ii)` over the DOFs with mass, Rust uses `lam = mean` (the multi-shift solver also leaves out `n_e`). Python uses the largest ratio, capped at `1000 * mean`, because ARPACK needs the larger shift on fine free beams.
  - **Adaptive SPD verification:** After computing the base shift $\sigma$, check `sturm_low = sturm_count_ldl(K_eff, M_eff, sigma)`. If `sturm_low > 0`, grow $|\sigma|$ by `10×` until `sturm_low == 0` (leaving truly indefinite $E < 0$ models intact):

```python
sturm_low = sturm_count_ldl(K_eff, M_eff, sigma)
if sturm_low > 0:
    sigma_try = sigma
    for _ in range(12):
        sigma_try *= 10.0
        if abs(sigma_try) > max(1e-2 * lam_diag_max, 1e12):
            break
        c_try = sturm_count_ldl(K_eff, M_eff, sigma_try)
        if c_try == 0:
            sigma = sigma_try
            sturm_low = 0
            break
```

### Check 8.3 — Equilibrated Strict-Negative Sturm Sequence Check (Sylvester's Law of Inertia)
By **Sylvester's Law of Inertia**, factoring $K_\sigma = P^T L D L^T P$ via Bunch–Kaufman (`scipy.linalg.ldl`) gives the exact count of eigenvalues strictly below $\sigma$:

$$\nu(\sigma) = \#\{\lambda_i < \sigma\} = \text{neg}(D)$$

Three subtle numerical pitfalls are explicitly handled:
1. **Diagonal congruence equilibration $S K_\sigma S$** (preserves exact inertia by Sylvester's Law while preventing stiff axial pivots from drowning out soft bending pivots).
2. **Strict `d_eigs < 0.0` (no `-1e-12` deadband, Round 3 H3):** On tilted slender beams along $(1,1,1)$, a valid negative bending pivot can be $\sim -10^{-14}$ relative to axial pivots; a `-1e-12` tolerance undercounts it and triggers false `MISMATCH`!
3. **Midpoint upper shift & `k_below == below_in_band` degeneracy check (Round 2 C2, Round 3 H3, Round 4 H1):**
   - Whenever the next distinct eigenvalue $\lambda_{\text{next}}$ is known (dense path), place $\sigma_{\text{high}} = \frac{1}{2}(\lambda_{\text{last}} + \lambda_{\text{next}})$ dead center in the spectral gap.
   - When `ND` splits a degenerate cluster at $\lambda_{\text{last}}$ (e.g. a square-section beam where $I_y = I_z$), verify **both** `below_in_band == k_below` (exact mode count strictly below the cluster — catches a missed mode below a degenerate pair!) **and** `below_in_band < n_ext <= sturm_expected`.
   - When a narrow upper bound `V2` (e.g. `1e-6 Hz` on a free-free beam) sits inside the rigid-body noise band, clamp the Sturm check shift safely above `abs(sigma)` and below `0.5 * lam_next`.

```python
def sturm_count_ldl(K_aa: np.ndarray, M_aa: np.ndarray, sigma: float) -> int:
    K_sigma = symmetrize(K_aa - sigma * M_aa)
    diag_scale = np.abs(np.diag(K_aa)) + abs(sigma) * np.abs(np.diag(M_aa))
    safe_diag = np.where(diag_scale > 0.0, diag_scale, 1.0)
    s_vec = np.where(diag_scale > 0.0, 1.0 / np.sqrt(safe_diag), 1.0)
    K_eq = symmetrize((s_vec[:, np.newaxis] * K_sigma) * s_vec[np.newaxis, :])
    _, d_blk, _ = la.ldl(K_eq, lower=True)
    d_eigs = la.eigvalsh(symmetrize(d_blk))
    return int(np.sum(d_eigs < 0.0))
```

### Check 8.4 — Mode-Relative Residual, Rayleigh Consistency & Automatic ARPACK Fallback
- **Why (Round 3 H2 & Round 5 C1):**
  - Never publish an ARPACK result that failed Sturm completeness or accuracy!
  - Global Frobenius residual $\|K\phi - \lambda M\phi\|_2 / ((\|K\|_F + |\lambda|\|M\|_F)\|\phi\|_2)$ can mask a 30% error on a low bending mode when $\|K\|_F$ is dominated by huge axial stiffness.
  - Therefore, ARPACK is accepted **only** if all four conditions hold:
    1. `sturm_verified == True`
    2. Global backward residual `<= 1e-6`
    3. **Mode-relative residual** $\|K\phi - \lambda M\phi\|_2 / \max(|\lambda|\|M\phi\|_2,\, 10^{-12}\|K\|_F\|\phi\|_2) \le 10^{-6}$
    4. ARPACK raw $\lambda$ matches Rayleigh-refined $\lambda$ within `1e-5` relative!
  - On any failure (or `ArpackError` / `ArpackNoConvergence` / SuperLU `RuntimeError` / `LinAlgError`), the solver automatically falls back to exact dense LAPACK `la.eigh(K_eff, M_eff)` (for $n_e \le 500$) or raises a fatal error — **never silently publishing corrupted modes**.

### Check 8.5 — Dual Strain-Energy + Rigid-Body Kinematic Classifier
- **Why (Round 2 C1 & Round 5 M2):**
  - Spectrum-dependent tolerances (`1e-8 * max|lam|`) falsely tag real ~10 Hz elastic modes on 40-element beams as rigid-body!
  - Pure strain-energy cancellation $\eta_i = |\phi_i^T K_{aa} \phi_i| / \sum_k |K_{aa,kk}| \phi_{i,k}^2 \le 10^{-11}$ fixes 40-element beams and soft cantilevers, **except** on ultra-slender tilted wires ($L/h = 10^5$ along $(1,1,1)$) where diagonal axial $EA/L$ inflates the denominator!
  - **Combined exact test:** Require **both** $\eta_i \le 10^{-11}$ **and** kinematic projection residual onto Step 3's rigid-body subspace $D_a = D_g[\text{a\_global}, :]$ to satisfy $r_{\text{kin},i} = \|\phi_{a,i} - Q_D Q_D^T \phi_{a,i}\| / \|\phi_{a,i}\| \le 10^{-4}$. Curved elastic bending modes are orthogonal to $\operatorname{span}(D_a)$ ($r_{\text{kin}} \approx 1$), while true rigid-body modes satisfy $r_{\text{kin}} \sim 10^{-15}$!

```python
strain_num = np.abs(np.diag(phi_a.T @ K_aa @ phi_a)) if phi_a.shape[1] > 0 else np.zeros(0)
strain_den = diag_k @ (phi_a**2) if phi_a.shape[1] > 0 else np.zeros(0)
eta_all = np.divide(strain_num, strain_den, out=np.zeros_like(strain_num), where=strain_den > 0.0)
is_rb_all = eta_all <= 1e-11
if Q_D is not None and phi_a.shape[1] > 0:
    phi_norms_all = np.linalg.norm(phi_a, axis=0)
    proj_err = np.linalg.norm(phi_a - Q_D @ (Q_D.T @ phi_a), axis=0)
    r_kin = np.divide(proj_err, phi_norms_all, out=np.ones_like(proj_err), where=phi_norms_all > 0.0)
    is_rb_all &= r_kin <= 1e-4
```

---

**Navigation:** [← Step 7: SUPORT / RBMG](./step07_suport_rbmg.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 9 — Normalization & Modal Properties →](./step09_normalization_modal_props.md)
