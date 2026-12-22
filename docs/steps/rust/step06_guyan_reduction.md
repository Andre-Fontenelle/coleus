# Step 6: Static Condensation / Guyan Reduction (`SMP1`, `SMP2`) (Rust)

**NASTRAN DMAP Modules:** `SMP1` (Structural Matrix Partition — Stiffness), `SMP2` (Structural Matrix Partition — Mass)  
**DOF Transformation:** `f`-set $\rightarrow$ `a`-set (`f = o ∪ a`)  
**Matrices Produced:** `G_o` ($n_o \times n_a$), `K_aa` (`SymCsc<u32>`), `M_aa` (`SymCsc<u32>`); `K_ff` and `M_ff` are consumed and dropped immediately  
**Rust Implementation:** [`step6_guyan_reduction`](../../../rust/crates/nastran-sol103/src/smp.rs) (`nastran-sol103/src/smp.rs`)  
**Python Reference Version:** [Step 6 (Python)](../python/step06_guyan_reduction.md)

---

## 1. What Happens in This Step (and Why)

When the deck includes `OMIT` or `OMIT1` cards (and those DOFs were not already constrained in Step 5), Step 6 statically condenses the omitted `o`-set out of the free `f`-set into the analysis `a`-set:

$$\begin{bmatrix} K_{aa} & K_{ao} \\ K_{oa} & K_{oo} \end{bmatrix} \begin{bmatrix} u_a \\ u_o \end{bmatrix} = \begin{bmatrix} f_a \\ 0 \end{bmatrix} \implies u_o = G_o u_a, \qquad G_o = -K_{oo}^{-1} K_{oa}$$

Substituting $u_f = \begin{bmatrix} I_a \\ G_o \end{bmatrix} u_a$ into stiffness and mass gives the exact static stiffness Schur complement (`SMP1`) and consistent Guyan-condensed mass (`SMP2`):

$$K_{aa} = \bar{K}_{aa} + K_{ao} G_o$$
$$M_{aa} = \bar{M}_{aa} + M_{ao} G_o + G_o^T M_{oa} + G_o^T M_{oo} G_o$$

In commercial production runs (100k–1M DOFs), **most SOL 103 decks have no `OMIT` cards** because modern sparse multi-shift Lanczos solves the full `f`-set directly without incurring the **dense fill** of $G_o$ ($n_o \times n_a$) and $M_{aa}$ ($n_a \times n_a$). The Rust implementation therefore optimizes specifically for both worlds:

1. **Zero-copy pass-through when $n_o = 0$**: Uses `std::mem::replace` to move `k_ff` and `m_ff` straight out of `SparseSceResult` into `k_aa` and `m_aa` with **zero allocation and zero copying**.
2. **Production-mode dense fill guard**: Because Guyan condensation makes `G_o` and `K_aa`/`M_aa` dense, running `OMIT` on a large 3D model can exhaust RAM silently. In `SolveMode::Production`, Step 6 enforces a hard cutoff on `n_o * n_a <= config.smp_max_no_na` with an actionable error message instructing the user to remove `OMIT` cards and use direct sparse Lanczos.
3. **Unit-invariant $K_{oo}$ singularity check**: When `OMIT` is active, tests `equilibrated_eigh(K_oo)` before solving $K_{oo} G_o = -K_{oa}$ so internal `o`-set mechanisms fail immediately with the exact offending DOF names.

---

## 2. How Each Sub-Phase Works in Rust

### 2.1 Empty `a`-Set Validation, Ownership Transfer & Zero-Copy Fast Path

```rust
// rust/crates/nastran-sol103/src/smp.rs
if a_in_f.is_empty() {
    return Err(NastranError::fatal_module(
        "SMP1",
        "Analysis a-set is empty (0 DOFs remaining after SPC/OMIT) — at least one unconstrained, non-omitted DOF is required for SOL 103 normal modes.",
    ));
}

// Move K_ff and M_ff out of `sce` to preserve drop-as-you-go memory ownership!
let k_ff = std::mem::replace(&mut sce.k_ff, SymCsc { nrows: 0, col_ptr: vec![0], row_idx: Vec::new(), values: Vec::new() });
let m_ff = std::mem::replace(&mut sce.m_ff, SymCsc { nrows: 0, col_ptr: vec![0], row_idx: Vec::new(), values: Vec::new() });

if o_in_f.is_empty() {
    let na = a_global.len();
    return Ok(SparseSmpResult {
        a_in_f, o_in_f, a_global, o_global,
        g_o: Mat::zeros(0, na),
        k_aa: k_ff,
        m_aa: m_ff,
    });
}
```

### 2.2 Production Fill-Budget Cutoff & Equilibrated $K_{oo}$ Mechanism Check

```rust
// rust/crates/nastran-sol103/src/smp.rs
if matches!(config.mode, SolveMode::Production)
    && no.saturating_mul(na) > config.smp_max_no_na
{
    return Err(NastranError::fatal_module(
        "SMP1",
        format!(
            "Guyan reduction dense fill budget exceeded: n_o * n_a = {no} * {na} = {} > limit {}. Remove OMIT cards to run direct sparse Lanczos without static condensation.",
            no.saturating_mul(na), config.smp_max_no_na
        ),
    ));
}

let (k_aa_bar_sp, k_oa_sp, k_oo_sp) = partition_sym_csc(&k_ff, &a_in_f, &o_in_f);
drop(k_ff);
let (m_aa_bar_sp, m_oa_sp, m_oo_sp) = partition_sym_csc(&m_ff, &a_in_f, &o_in_f);
drop(m_ff);

// Unit-invariant equilibrated check of K_oo nonsingularity (catches o-set mechanisms)
let (koo_eigs, koo_vecs, _) = equilibrated_eigh(k_oo.as_ref())?;
let koo_scale = koo_eigs.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-300);
let sing_cols: Vec<usize> = (0..no)
    .filter(|&i| koo_eigs[i].abs() <= 1e-11 * koo_scale)
    .collect();
```

If `sing_cols` is non-empty, Step 6 inspects each singular eigenvector of equilibrated $K_{oo}$, collects every `o`-set DOF with amplitude $\ge 0.25 \, v_{\max}$ (capped to 8 sorted labels), and aborts with `USER FATAL MESSAGE (SMP1)` naming the exact mechanism DOFs.

### 2.3 Symmetric Condensation (`SMP1` & `SMP2`)

```rust
// rust/crates/nastran-sol103/src/smp.rs
// SMP1: K_oo G_o = -K_oa, K_aa = K_aa_bar + K_ao G_o
let neg_k_oa = -&k_oa;
let g_o = dense_sym_solve(k_oo.as_ref(), neg_k_oa.as_ref());
let k_aa_dense = symmetrize_dense((&k_aa_bar + k_oa.transpose() * &g_o).as_ref());

// SMP2: Consistent Guyan mass condensation
let m_ao_go = m_oa.transpose() * &g_o;
let go_moo_go = g_o.transpose() * &m_oo * &g_o;
let m_aa_dense = symmetrize_dense((&m_aa_bar + &m_ao_go + m_ao_go.transpose() + &go_moo_go).as_ref());
```

Both `k_aa_dense` and `m_aa_dense` are explicitly symmetrized (`0.5 * (A + A^T)`) and converted back into canonical `SymCsc<u32>` so Steps 7–8 consume a uniform sparse type regardless of whether Guyan reduction ran.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 6 Handles It |
| :--- | :--- | :--- |
| **All free DOFs constrained or omitted (`a_in_f.is_empty()`)** | Downstream Step 7/8 crashes on 0×0 matrices or silently returns 0 modes without explanation. | Immediately raises `USER FATAL MESSAGE (SMP1)` before any matrix partitioning. |
| **No `OMIT` cards (`o_in_f.is_empty()`)** | Unnecessary copying of huge sparse `K_ff`/`M_ff`. | Zero-copy move via `std::mem::replace`, returning `k_aa = k_ff`, `m_aa = m_ff`, and an empty `0 x na` `G_o`. |
| **Omitted `o`-set DOF auto-constrained in Step 5 (`AUTOSPC`)** | Trying to index a reclassified `s`-set DOF inside `f_global` panics or corrupts indices. | Filters `o_flags` strictly against `sce.f_global`; DOFs moved to `s`-set by `AUTOSPC` are automatically excluded from `o_in_f`. |
| **Rigid-body or internal mechanism inside `o`-set (singular $K_{oo}$)** | Inverting $K_{oo}$ produces `NaN`/`Inf` or garbage `1e16` modes in Step 8. | `equilibrated_eigh` tests scale-invariant eigenvalues of $S K_{oo} S$ (`<= 1e-11 * koo_scale`) — unaffected by translation vs. rotation unit mismatches — and reports the exact `o`-set DOFs involved in the mechanism. |
| **Accidental large-scale Guyan reduction in `Production` mode** | `G_o` and `K_aa` become dense (`n_o * n_a` entries), silently consuming tens of GBs of RAM. | Enforces `no.saturating_mul(na) <= config.smp_max_no_na` before allocating dense blocks and fails cleanly with guidance to drop `OMIT` cards. |
| **Consistent vs. lumped mass under Guyan reduction** | Omitting `G_o^T M_oo G_o` loses translational/rotational kinetic energy of omitted DOFs and violates Rayleigh's quotient upper-bound property. | Full symmetric `SMP2` congruence retains all four mass coupling terms and explicitly symmetrizes the result. |

---

**Navigation:** [← Step 5: GPSP & SPC Elimination](./step05_gpsp_and_spc.md) | [Overview](../../NASTRAN_SOL103_REVIEW.md) | [Next: Step 7 — Rigid-Body / SUPORT Processing →](./step07_suport_rbmg.md) | [Python Reference](../python/step06_guyan_reduction.md)
