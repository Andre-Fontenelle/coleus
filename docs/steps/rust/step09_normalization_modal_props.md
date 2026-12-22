# Step 9: Eigenvector Normalization & Generalized Modal Properties (`MODERS`) (Rust)

**NASTRAN DMAP Modules:** `READ` (Post-Extraction), `MODERS` (Modal Properties)  
**DOF Sets:** `a`-set eigenvectors $\Phi_a \rightarrow$ normalized $\Phi_a$ + modal (`h`-set) matrices $M_{hh}, K_{hh}$  
**Outputs Produced:** Normalized $\Phi_a$, `gen_mass`, `gen_stiff`, `radians`, `frequencies_hz`, and `max_m_ortho_err`  
**Rust Implementation:** [`solve_steps5_to_12` (Step 9)](../../../rust/crates/nastran-sol103/src/lib.rs#L682-L793) (`nastran-sol103/src/lib.rs`)  
**Python Reference Version:** [Step 9 (Python)](../python/step09_normalization_modal_props.md)

---

## 1. What Happens in This Step (and Why)

Because eigenvectors are defined only up to an arbitrary nonzero scalar factor, NASTRAN scales each raw eigenvector $\phi_{a,j}$ returned by Step 8 according to the `EIGRL` `NORM` option (`MASS`, `MAX`, or `POINT`), enforces a deterministic sign convention, and computes the generalized modal mass, stiffness, angular/cyclic frequencies, and $M$-orthogonality quality check:

- **`NORM = MASS` (default)**: Scales each mode so $\phi_{a,j}^T M_{aa} \phi_{a,j} = 1$.
- **`NORM = MAX`**: Scales each mode so $\max_r |\phi_{a,rj}| = 1$.
- **`NORM = POINT` (`gid`, `comp`)**: Scales each mode so the displacement at the specified reference DOF equals $+1.0$ (with safe fallback to `MAX` if the target DOF is constrained/omitted or has a node at that mode).

### Memory Discipline at Production Scale (1M DOFs × 100–300 Modes)

At 1M DOFs and 100 modes, a single dense $n_a \times n_{\text{modes}}$ `f64` matrix occupies **800 MB**. Step 9 is written to minimize simultaneous live copies:
1. Moves `read_out.phi_a` in place via `std::mem::replace` rather than cloning it.
2. Uses sparse-dense `smp.m_aa.spmv_dense` / `smp.k_aa.spmv_dense` and drops temporary `w_m`, `m_phi_a`, and `k_phi_a` immediately after each tiny $n_{\text{modes}} \times n_{\text{modes}}$ projection ($M_{hh}, K_{hh}$).

---

## 2. How Step 9 Works in Rust

### 2.1 Deterministic Sign Convention & `MASS` / `MAX` / `POINT` Scaling

For every mode $j$, Step 9 locates the largest-magnitude component `max_idx` and flips the sign if negative so mode signs are deterministic across platforms and runs. It then scales in place according to `NormMethod`:

```rust
// rust/crates/nastran-sol103/src/lib.rs
let n_modes = read_out.eigenvalues.len();
// Take ownership instead of cloning (one fewer na x n_modes copy alive).
let mut phi_a_norm = std::mem::replace(&mut read_out.phi_a, Mat::<f64>::zeros(0, 0));

let mut w_m = Mat::<f64>::zeros(na, n_modes);
if n_modes > 0 {
    smp.m_aa.spmv_dense(phi_a_norm.as_ref(), w_m.as_mut());
}

let point_a_idx: Option<usize> = match model.eigrl.norm {
    NormMethod::Point { gid, comp } => {
        let g_target = uset.resolve_dof(gid, comp, "MODERS")?;
        smp.a_global.iter().position(|&g| g == g_target)
    }
    _ => None,
};

for j in 0..n_modes {
    let mut max_idx = 0usize;
    let mut max_abs = 0.0f64;
    for r in 0..na {
        let a = phi_a_norm[(r, j)].abs();
        if a > max_abs {
            max_abs = a;
            max_idx = r;
        }
    }
    let sign = if phi_a_norm[(max_idx, j)] < 0.0 { -1.0 } else { 1.0 };

    let scale = match model.eigrl.norm {
        NormMethod::Mass => {
            let mut gm = 0.0f64;
            for r in 0..na {
                gm += phi_a_norm[(r, j)] * w_m[(r, j)];
            }
            if gm > 0.0 { sign / gm.sqrt() } else { sign }
        }
        NormMethod::Max => if max_abs > 0.0 { sign / max_abs } else { sign },
        NormMethod::Point { .. } => {
            if let Some(p_i) = point_a_idx {
                let pv = phi_a_norm[(p_i, j)];
                if pv.abs() > 1e-300 { 1.0 / pv }
                else if max_abs > 0.0 { sign / max_abs }
                else { sign }
            } else if max_abs > 0.0 {
                sign / max_abs
            } else {
                sign
            }
        }
    };

    for r in 0..na {
        phi_a_norm[(r, j)] *= scale;
    }
}
drop(w_m);
```

### 2.2 Generalized Modal Matrices ($M_{hh}, K_{hh}$), Frequencies & Scale-Invariant $M$-Orthogonality

After scaling, Step 9 forms the tiny symmetric modal matrices $M_{hh} = \Phi_a^T M_{aa} \Phi_a$ and $K_{hh} = \Phi_a^T K_{aa} \Phi_a$ via sparse SpMVs (immediately dropping `m_phi_a` and `k_phi_a`), computes $\omega_i = \sqrt{\max(\lambda_i, 0)}$ and $f_i = \omega_i / (2\pi)$, and measures the **normalized** off-diagonal $M$-orthogonality error:

$$\varepsilon_{M\text{-ortho}} = \max_{i < j} \frac{|M_{hh,ij}|}{\sqrt{\max(M_{hh,ii} M_{hh,jj},\; 10^{-30})}}$$

Dividing by $\sqrt{M_{hh,ii} M_{hh,jj}}$ ensures the orthogonality metric is **dimensionless and invariant under `NORM=MAX` or `NORM=POINT`** (where $M_{hh,ii} \neq 1$, unlike `NORM=MASS`)!

```rust
// rust/crates/nastran-sol103/src/lib.rs
let m_hh = symmetrize_dense((phi_a_norm.transpose() * &m_phi_a).as_ref());
let k_hh = symmetrize_dense((phi_a_norm.transpose() * &k_phi_a).as_ref());
drop(m_phi_a);
drop(k_phi_a);

let gen_mass: Vec<f64> = (0..n_modes).map(|i| m_hh[(i, i)]).collect();
let gen_stiff: Vec<f64> = (0..n_modes).map(|i| k_hh[(i, i)]).collect();
let radians: Vec<f64> = read_out.eigenvalues.iter().map(|&l| l.max(0.0).sqrt()).collect();
let frequencies_hz: Vec<f64> = radians.iter().map(|&w| w / TAU).collect();

let mut max_m_ortho_err = 0.0f64;
if n_modes > 1 {
    for i in 0..n_modes {
        for j in (i + 1)..n_modes {
            let denom = (gen_mass[i] * gen_mass[j]).max(1e-30).sqrt();
            let err = m_hh[(i, j)].abs() / denom;
            if err > max_m_ortho_err {
                max_m_ortho_err = err;
            }
        }
    }
}
```

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 9 Handles It |
| :--- | :--- | :--- |
| **Zero modes extracted (`n_modes == 0`, e.g., empty `V1..V2` band)** | Empty SpMVs, `0`-length loops, or index-out-of-bounds on `max_idx = 0`. | All SpMVs and normalization loops are guarded by `n_modes > 0`, returning empty vectors and `max_m_ortho_err = 0.0`. |
| **Negative round-off eigenvalues on rigid-body modes ($\lambda_i \approx -10^{-14}$)** | `lam.sqrt()` produces `NaN` in `radians` and `frequencies_hz`! | Clamps `l.max(0.0).sqrt()` for `radians` and `frequencies_hz` while preserving the raw unclipped `eigenvalues` and `gen_stiff` for full auditability in Step 12. |
| **`NORM = MAX` or `NORM = POINT` orthogonality reporting** | Measuring raw `max_{i != j} |M_hh[i, j]|` explodes to $10^6$ or shrinks to $10^{-6}$ depending on modal mass magnitude. | Normalizes every off-diagonal pair by `sqrt(max(gen_mass[i] * gen_mass[j], 1e-30))` so the error is always a dimensionless cosine in $[0, 1]$. |
| **`NORM = POINT` targeting a nodal zero (`pv == 0`), an SPC'd DOF, or an omitted DOF** | Division by `0.0` produces `Inf`/`NaN` mode shapes, or `resolve_dof` fails silently. | Validates the target `(gid, comp)` via `uset.resolve_dof(..., "MODERS")?`; if the DOF is outside `a_global` or has `|pv| <= 1e-300` for a particular mode (e.g., an antisymmetric mode with a node at the reference point), cleanly falls back to `MAX` normalization for that mode. |
| **High peak memory from duplicate `phi_a` buffers** | Holding both `read_out.phi_a` and `phi_a_norm` plus `w_m`, `m_phi_a`, `k_phi_a` simultaneously adds gigabytes on 1M-DOF models. | Takes ownership of `read_out.phi_a` via `std::mem::replace` and drops `w_m`, `m_phi_a`, and `k_phi_a` immediately after use. |

---

**Navigation:** [← Step 8: Real Eigenvalue Extraction](./step08_eigensolver_lanczos_sturm.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 10 — Eigenvector Back-Expansion (SDR1) →](./step10_sdr1_back_expansion.md) | [Python Reference](../python/step09_normalization_modal_props.md)
