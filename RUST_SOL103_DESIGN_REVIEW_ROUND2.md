# Round 2 Adversarial Design Review: `RUST_SOL103_IMPLEMENTATION_PLAN.md`

Reviewed against: the revised plan (commit `17d1447`), `RUST_SOL103_DESIGN_REVIEW.md` (Round 1), `sol103_beam.py` (notably `sturm_count_ldl` L81–104, `step7_rigid_body_support` L882–985, `step8_read_eigensolver` L1012–1500), `tests/test_round1..5_bucket1.py`, and `docs/step01–12`.

Round 1 issues that the revision fixed are not repeated. This round looks for problems the patches created and for promises the plan can't keep.

### What was verified, and against what

| Claim | Source | Result |
| :--- | :--- | :--- |
| How faer `LdltRegularization` treats pivots | faer 0.24.0 source, `src/linalg/cholesky/ldlt/factor.rs` | **Verified.** With `sign = +1`, any pivot `d <= eps` becomes `+delta`, and that includes `d = -100`. Only the `sign == 1` branch increments `dynamic_regularization_count`. With `sign = 0`, only pivots with \|d\| ≤ eps are touched. |
| faer symbolic size before numeric allocation | docs.rs `SymbolicSupernodalCholesky<I>` | **Verified:** `len_val() -> usize` and a free function `factorize_supernodal_numeric_llt_scratch` (returns `StackReq`). **Not verified:** whether the symbolic factor's `I` must equal the input matrix's `I`. |
| Fallback for a `CORD2C` grid on the z-axis | Autodesk Nastran QRG 2022, CORD2C Remark 8 | **Verified for Autodesk Nastran:** the displacement directions are undefined there, and "the basic rectangular system will be used." **Not verified for MSC Nastran.** |
| `CORD2S` grid at a pole | Altair OptiStruct CORD2S Comment 6 | The directions are undefined and **no fallback is stated**. The MSC and Autodesk CORD2S text was not checked. |
| MUMPS `INFOG(16)`/`INFOG(17)` | PETSc mailing-list printouts only | They are estimates in MB made at analysis time: `INFOG(16)` is the per-process maximum and `INFOG(17)` the sum. **The official user's guide was not checked.** |
| abi3 and free-threaded CPython | PEP 803; PyO3 0.29 guide | **Verified:** the stable ABI is not available on 3.13t/3.14t. `abi3t` is a 3.15+ feature. |
| threadpoolctl and Accelerate | threadpoolctl PR #166 discussion | No reliable vecLib detection had been merged. **Not verified:** whether current NumPy macOS-arm64 wheels link Accelerate. |
| MSC `EIGRL` `MAXSET` default = 7; LLVM Flang/MSVC as the MUMPS route on Windows; whether MUMPS needs LAPACK; libquadmath being LGPL | Memory only | **Not verified.** Check before relying on any of them. |

---

## 1. New Critical Blockers (must fix before Phase 0/1)

### N1. Phase 1 has no certified upper Sturm count for $n_a > 500$, and its exit gate never runs the sparse path

Every Sturm endpoint above the lowest eigenvalue needs an indefinite factorization: $\sigma_{\text{high}}$ (`sol103_beam.py` L1307/1323/1353), `sigma_tight`/`sigma_below` (L1359/1371), and $\sigma_{\text{band\_low}}$ for `V1 > 0` (L1191). Phase 1 ships only `SpdFactor`, plus a dense path for $n_a \le 500$. No SPD-only method can certify $\nu(\tau)$ for $\tau > \lambda_1$. Counting how many $\theta$ of $L^{-1}ML^{-T}$ exceed $1/(\tau-\sigma)$ is the same eigenproblem, not a certificate. The consequences:

- **Every Phase 1 sparse run reports `UNCERTIFIED`.** Under the plan's own §3.3 rule this is required, yet §2 Step 8 still promises "certified Sylvester Sturm trust intervals" in Phase 1.
- **The exit gate checks nothing at scale.** Every model in `tests/` and `server.py` has at most about 246 a-set DOFs. The largest is Case 4 at 40 elements × 6 DOFs. All of them take the dense $n_a \le 500$ path, so "100 % parity" passes without one sparse Lanczos, Cholesky or purification call. The gate cannot fail for the code Phase 1 actually builds.
- **Negative eigenvalues** (`test_r1_m2` at scale, negative `CELAS`, prestress): Python keeps an indefinite $K_\sigma$ and lets ARPACK/SuperLU factor it. Rust Phase 1 has no factor to fall back to (see N2).

**Fix:**
1. Add a third Sturm status, `LOWER_CERTIFIED` ($\nu(\sigma)=0$ proven by Cholesky; upper endpoint not certified), and add it to the `Sol103ResultView` contract.
2. Change §2/§3 to say Phase 1 certifies **lower endpoints only** when $n_a > 500$.
3. Add sparse-path cases to the Phase 1 gate: generated `CBAR`/`CONM2` chains and grids from 2k to 50k DOFs, with the dense oracle forced on (`dense_threshold = 0` versus `∞`). They cover lumped/massless rotations, `CONM2` offsets, MPC clusters, a 12-fold rigid-body cluster (two free bodies), and a planted mechanism.
4. Or move a minimal `IndefiniteFactor` into Phase 1 (see N8 for the cheapest option).

### N2. Stage 1 "Cholesky success certifies no mechanism" is false in floating point, and Cholesky failure has no exit

Three failure modes, all inside Phase 1:

- **False success.** With a mechanism, the matching eigenvalue of $K_\sigma$ is exactly 0 for every $\sigma$, so the last pivot of the mechanism block is $\pm O(n\epsilon\|K_\sigma\|)$. Cholesky succeeds whenever roundoff makes it positive, which happens about half the time. Shift-invert then returns $\theta \approx 1/(\text{roundoff})$, and that is reported as a spurious **negative eigenvalue** at $\lambda \approx \sigma$, not as 9137. Python avoids this by detecting $\operatorname{null}(M)$ with a dense `eigh` (L1066–1101), independently of any factorization.
- **False failure.** Cholesky is guaranteed to succeed only when $\lambda_{\min}(K_\sigma^{eq}) \gtrsim c\,n\,\epsilon$. `test_r4_c1` (κ ≈ 1e13) sits close to that limit, and 1M-DOF slender shells go past it. Breakdown then sends the run to Stage 2, which finds no mechanism, and there is nothing left to factor.
- **Indefinite K.** The statement "$K_\sigma$ is SPD iff no mechanism" assumes $K \succeq 0$. With a genuine $\lambda<0$, Cholesky fails, Stage 2 correctly finds no mechanism (the vector has mass), and Phase 1 dead-ends again.

**Fix:**
- **After a Cholesky success,** run a cheap mechanism screen. Flag a candidate when the equilibrated pivot ratio is $\min_j d_j/(K^{eq}_\sigma)_{jj} \le 10^3\,n\,\epsilon$, or when any converged $\theta > 10^{6}\cdot|1/\sigma|$. Send candidates to Stage 2.
- **After a Cholesky failure:**
  1. Run Stage 2.
  2. If it confirms no mechanism, run the Python ×10 $|\sigma|$ ladder (L1159–1171) using **Cholesky success as the test for $\nu=0$**, under the same probe cap.
  3. If the ladder exhausts, push $\sigma$ below a Gershgorin-type lower bound on the spectrum, so that negative modes become the largest $\theta$ and stay on the SPD path.
  4. Only when even that fails, report `FATAL (READ): indefinite K_aa requires IndefiniteFactor (Phase 2)`, never a raw backend error.

### N3. Stage 2 on faer `LdltRegularization` silently factors a different matrix, and $\rho_M$ is 0/0 on zero-diagonal DOFs

Verified behaviour: with all signs `+`, a pivot of −100 becomes `+delta`.

| Case | What happens |
| :--- | :--- |
| (a) multi-DOF PSD mechanism | Works, *if* δ is chosen carefully. PSD Schur complements have near-zero columns after a zero pivot, so the growth is roundoff/δ. If δ ≈ ε, $L$ entries reach O(1)–O(1e8) and the inverse-iteration vectors become noise. |
| (b) uncoupled zero row ($K_{jj}=M_{jj}=0$, e.g. an `SPOINT` with `AUTOSPC=NO`) | Inverse iteration returns $e_j$. Then $\rho_K = 0/0$ and $\rho_M = 0/0$, because the plan's denominators are $x^T\lvert\operatorname{diag}\rvert x$. **The result is NaN, and NaN ≤ tol is false, so the mechanism is missed.** Python avoids this with `max(|diag K_null|, Σ N²|diag K|)` and a fallback to 1 (L1074–1078). |
| (c) mechanism through MPC/`RBE2` or a rotated `CD` frame | Diagonals are nonzero and $\rho_K$ works. But $\rho_M$ uses $\lvert\operatorname{diag}M\rvert$: after an `RBE2` congruence, a non-null mass direction can have a tiny diagonal-weighted ratio, a false positive. Use $\lVert S M S\rVert$-scaled ratios, with $S$ from the same row-max fallback. |
| (d) genuine $\lambda<0$, no mechanism (`test_r1_m2` at scale) | The negative pivot is flipped to `+delta`. The factor belongs to a matrix that differs by $O(\lvert\lambda\rvert\,m)$. The vectors are garbage, $\rho_M$ is not small, and so there is no 9137 (correct) but also no diagnosis (N2). |

**Fix:**
- In Stage 2, use `LdltRegularization` with **`signs = None`, i.e. sign 0**. Only \|d\| ≤ eps is regularized, and a real negative pivot is left alone. A real negative pivot then makes faer return its zero-pivot error rather than a fake factor, and that error itself means "indefinite, not a mechanism candidate."
- Set δ = $\sqrt{\epsilon}$ on the equilibrated matrix.
- Use the regularized factor **only as a preconditioner** for 2–3 steps of LOBPCG on the smallest eigenpairs of $S K_\sigma S$, never as an exact inverse.
- Replace the Rayleigh denominators with Python's exact fallback chain (`|diag|` → `row_max` → 1).
- Add regression tests (b), (c) and (d) to the Rust fault-injection suite.

### N4. The §3.1 acceptance gate rejects every rigid-body mode

"Accept a mode only if $\|K\phi-\lambda M\phi\|/(|\lambda|\|M\phi\|) \le 10^{-6}$" divides by $\lambda_{RB} \approx \pm10^{-8}$ noise. Python applies the mode-relative residual **only to `elastic_mask`** (L1408) and uses the global backward error for the rest.

**Fix:** use the global backward-error residual for every mode, apply the mode-relative residual to elastic modes only, and do the rigid-body classification first. Copy the logic of L1393–1416 verbatim.

### N5. Round 1's coordinate-aligned condensation was dropped without a replacement

Round 1 Patch 3(1) asked for implicit z-set condensation as the default for lumped mass, which is exactly what Python's `zero_coord_mask` does. The revision keeps only purification. Purification fixes the *final* vectors but not the *Krylov process*: the $M$-Gram matrices of each block keep picking up null(M) roundoff, and convergence on lumped shells, where $\dim\operatorname{null}(M) \approx n/2$, wastes basis on it. This also breaks `solver_used` parity: Python's label is "Exact Massless Condensation" (L1463).

**Fix:** restore it. When $M$ is coordinate-aligned (see N6), apply $A_\sigma$ on the m-set only, with z rows eliminated inside the same $K_\sigma$ factor; this is the Python Schur complement computed by FBS. Keep purification for the rotated null(M) case.

### N6. `count(M_row != 0)` is wrong as soon as a `CONM2` has an offset

A `CONM2` with mass $m$, offset $\mathbf r\ne0$ and zero inertias has the 6×6 block $m\begin{bmatrix}I & -[\mathbf r]_\times\\ [\mathbf r]_\times & -[\mathbf r]_\times^2\end{bmatrix}$. It has **rank 3, but 6 nonzero rows**. The count overstates rank(M), and Python's alignment test (`sum(zero_coord_mask) == na - m_rank`, L1105) would have routed this case to the *rotated* branch. Consistent `CBAR` mass (`COUPMASS=+1`) and any MPC congruence also fill rows.

**Fix:** compute rank and alignment **per node block**. If $M_{aa}$ is block-diagonal by grid (lumped, `CONM2`, no MPC fill), then rank(M) = Σ equilibrated rank of the 6×6 blocks, which is exact and O(n). It is coordinate-aligned only if every block's null space is coordinate-aligned. Otherwise rank(M) is only an upper bound, and the request is refused when it asks for "full spectrum" with $n_a > 500$.

### N7. Row-owner EMA conflicts with matrix-free EMG

To partition by row (column) owner, each owner needs every $k_e$ that touches its rows. Without stored $k_e$, owners recompute them. A `CHEXA20` (60 DOFs, ~20 grids) touches up to about 20 owner blocks, so quadrature work goes up by up to ~20×, and up to ~60× at full DOF granularity. With stored $k_e$, the plan breaks its own "never materialize" rule.

The scatter map itself costs (u32 slots, upper triangle, shared by K and M on the union pattern):

| Mesh | Size |
| :--- | :--- |
| 333k `CTETRA10` | 465 × 333k ≈ 155M slots ≈ **0.62 GB** |
| ~83k `CHEXA20` (≈1M DOF) | 1830 × 83k ≈ 152M slots ≈ **0.61 GB** |
| 167k `CQUAD4` | 300 × 167k ≈ 50M slots ≈ 0.2 GB |

None of these appear in §4.

**Exact fix (deterministic, each $k_e$ computed once, bounded RAM): batched two-phase EMA.**
1. Sort elements by ID and cut them into batches of fixed size (e.g. 64 MB of $k_e+m_e$).
2. For each batch, in ascending order:
   - (a) compute all $k_e, m_e$ in parallel into the batch buffer;
   - (b) scatter in parallel by column owner. Each owner walks its precomputed (element, local-slot) list *for that batch* in element-ID order.

Each entry then receives its contributions in global element-ID order: batch order, then ID order within a batch. That is bitwise identical for any thread count, with one evaluation per element and peak memory of one batch plus the per-batch slot lists. Compute slot indices on the fly by binary search inside the column, so no persistent map is needed.

The alternative is greedy **element coloring** with a deterministic color order: no map, no buffer, deterministic per-entry order (color, then ID). The per-entry order is no longer pure element-ID order, so document it as "fixed by coloring."

### N8. `MGG` drop timing contradicts itself

- §1 and §4 say "`MGG` dropped after Step 3."
- Step 3 says "after Step 4 (or Step 3 if $m=\emptyset$)."
- `MCE2` needs `MGG` to form `MNN`.

Make it one rule: `MGG` is dropped after `MCE2`, or after `GPWG` when $m=\emptyset$. Fix the §1 table and the §4 header.

---

## 2. Remaining High-Severity Risks (before Phase 2/3)

### R1. MUMPS as a *required* Phase 2 dependency (packaging, ABI, license)

- **Windows MSVC.** Fortran objects cannot go straight into an MSVC `cdylib` with gfortran. The workable path, which SciPy used for years, is to build MUMPS as a **MinGW-w64 DLL** behind its C interface (`dmumps_c`) and ship `libgfortran-5`, `libgcc_s_seh-1`, `libwinpthread-1` and `libquadmath-0` DLLs next to it. The alternatives are `ifx`, which requires Intel's redistributable runtime (`libifcoremd`, `libmmd`), or LLVM Flang, which targets the MSVC ABI but is less mature for MUMPS (not verified). Every option adds a second toolchain to CI.
- **Runtime collisions.** On Linux, `auditwheel` renames the vendored `libgfortran`/BLAS, and Python loads extensions with `RTLD_LOCAL`, so symbol clashes with NumPy's prefixed `scipy_openblas` are manageable. The real risk is **thread oversubscription and mixed OpenMP runtimes** (libgomp + libomp + rayon + OpenBLAS pthreads in one process). Build MUMPS **sequential (`libseq`), without OpenMP, and with single-threaded BLAS.**
- **BLAS.** Shipping OpenBLAS means a third threaded runtime. A cleaner choice is a small **C-ABI BLAS shim over faer** (`dgemm_`, `dtrsm_`, `dsyrk_`, `dgemv_`, `dger_`, …), so MUMPS fronts run on rayon. Check MUMPS's LAPACK needs at the pinned version (not verified).
- **Licenses.**
  - CeCILL-C is file-level copyleft: unmodified MUMPS used as an "Integrated Contribution" is fine commercially. You must ship the licence and notices, give access to the MUMPS source, and publish any modified MUMPS files.
  - libquadmath is LGPL (not verified at the pinned GCC). Dynamic linking plus notices is acceptable but must be audited.
  - `cargo-deny` cannot see any of these C/Fortran artefacts. Add a wheel-content licence audit.

**Recommended architecture:** keep the **core wheel pure Rust + C (METIS)**. Ship MUMPS as a separate optional wheel (`nastran-rs-mumps`) loaded through a versioned C-ABI plugin trait (`libloading`). CI then fails on plugin builds without blocking the core. In parallel, scope an **in-house multifrontal LDLᵀ with threshold (Duff–Reid) pivoting and delayed pivots**. It would reuse faer's symbolic supernodal tree and dense kernels (LBLT on fronts, GEMM) and give exact inertia, at an estimated 3–6 engineer-months. That is the only route to a single-toolchain wheel with certified inertia on all three platforms. On macOS, also evaluate Accelerate's sparse `LDLTTPP` (whether inertia is exposed was not verified).

### R2. Purification, thick restart and locking

- **Purified clusters lose $M$-orthogonality.** $A_\sigma$ is $M$-self-adjoint, so $X = A_\sigma Y\Theta^{-1}$ spans the same space as an exact invariant subspace. With residual $r$, though, orthogonality degrades by $O(\|r\|/\text{gap})$, and inside a degenerate cluster gap → 0. **Mandatory:** a final small Rayleigh–Ritz on the purified block. Solve $(X^TKX)\,c = \lambda\,(X^TMX)\,c$ in dense $b\times b$ (cluster-sized), then $\Phi = Xc$.
- **Modes far from σ.** The relative FBS error after purification scales as $\epsilon\,(\lambda_i-\sigma)/(\lambda_{\min}-\sigma)$. High modes taken from a low shift lose digits, so gate on the residual, not on the purification itself.
- **Rigid-body modes** ($\theta = 1/|\sigma|$, the largest) purify fine.
- **Thick restart** destroys the block-tridiagonal structure. The projected matrix becomes **arrowhead + block-tridiagonal** (Wu–Simon/Stathopoulos), and the first new block must be fully orthogonalized against the kept Ritz block. Specify that, or the recurrence silently uses a wrong $T$.
- **Locking across shifts.**
  - Locked vectors must be stored in **f64** (state it, and forbid f32 `ScratchStore`).
  - Orthogonalize twice (DGKS) against the locked set, and cache $M\Phi_{\text{locked}}$. That is another $n_d \times 8$ MB (0.8 GB per 100 modes) that §4 omits; the alternative is one SpMV per locked vector per pass.
  - Converged-but-imperfect locked vectors let **ghost duplicates re-enter at a new σ**. Deduplicate new Ritz vectors against the locked set by principal angle (≥ 1e-6 rad), and cross-check the per-interval count against $\nu$.

### R3. $T^TKT$ with half-stored `KGG`, and multiple subcases

- A triple product on upper-only storage needs $U + U^T - D$ expanded, or a transpose-SpGEMM. With 1 % MPC DOFs, $T = [I; G_m]$ still pushes **all** of nnz(K) through SpGEMM.
- **Fix: partitioned update, in place.**
  1. $K_{nn} = K_{nn}^{(0)}$, obtained by compacting out the m rows/cols from `KGG` storage.
  2. Then $K_{nn} \mathrel{+}= C + C^T + G_m^T K_{mm} G_m$, where $C = K_{nm}G_m$ touches only columns next to m-DOFs.

  Cost is O(nnz near m), there is no 2× transient, and it works on upper storage. Keep the single triple product only for heavy-MPC models, chosen by an $n_m/n$ heuristic. (This refines Round 1 H5. Round 1's "one triple product" was aimed at the dense four-block version.)
- **Subcases.**
  - Different `MPC` sets need `KGG`/`MGG`, which Production mode dropped. **Re-run EMA** for each distinct MPC group instead of keeping them: it costs seconds against minutes of factorization.
  - Order subcases by (MPC set, SPC set, METHOD) so `KNN`/`KFF`/`KAA` are reused.
  - `GRDPNT` changes do **not** need `MGG`. Moving the reference point is a 6×6 rigid transform $\Psi$, $D_g' = D_g\Psi$, so $V_M' = V_M\Psi$ and $M_0' = \Psi^TM_0\Psi$.

### R4. §4 budget still hides peaks, and the 16 GB shell claim is not "comfortable"

Unlisted live items at Step 8:

| Item | Size |
| :--- | :--- |
| faer's internal permuted copy of $K_\sigma$ during numeric factorization | ~nnz(K) values+indices, 0.6–1 GB; verify |
| Index widening u32 → usize, if the symbolic `I` must match the input (N9) | +0.5 GB |
| $M\Phi_{\text{locked}}$ | 0.8 GB per 100 modes |
| METIS working memory on the node graph | 0.3–0.6 GB transient |
| Python + NumPy/SciPy + FastAPI RSS | 0.2–0.4 GB |
| glibc per-thread malloc arenas | 64 MB × threads, reserved |
| Post-Step-8 $W = M\Phi$ (Step 9), $\Phi_g$ (Step 10), NumPy export copy | 3 × $n_d \times 8$ MB |

The plan never says the Step 8 factor is dropped before Step 9. It must be.

The shell column is costed for **100** modes while the target claims **300**. At 300 modes: 0.25 + 1.2 + 5 + 1 + 2 + 2.4 (locked) + 2.4 ($M\Phi$) + 1 (copies) ≈ **15 GB**. That does not fit on a 16 GB macOS machine, where roughly 10–12 GB is usable. Either state 16 GB for ≤ 100 modes, or 300 modes with `ScratchStore` streaming of locked vectors.

- **Guard realizability.** faer: realizable (`len_val`, `factorize_supernodal_numeric_llt_scratch`, both verified). MUMPS: `INFOG(16/17)` are analysis-time estimates. Delayed pivots grow memory beyond them, hence `ICNTL(14)`, and per-thread fronts make it worse. The Phase 2 gate "RSS within 10 % of symbolic estimate" is unattainable with RSS: allocator fragmentation and macOS compressed memory distort it. **Measure with a counting global allocator** (and `INFOG(18/19)` after factorization), and apply the 10 % only to the factor-plus-workspace term.

### R5. Phase 3 element traps introduced by the revised wording

- **`CHEXA8`.**
  - Specify **QM6 = Taylor–Beresford–Wilson**, with incompatible-mode derivatives evaluated at the centroid Jacobian $J_0$. Raw Wilson Q6 fails the patch test on distorted hexes. EAS needs the Simo–Rifai $J_0$ transformation for the same reason.
  - "B-bar + QM6" is redundant or conflicting. Pick EAS (which handles volumetric locking with enough modes) or B-bar on the compatible part, not both by default.
  - "B-bar mass formulation" does not exist: B-bar does not touch $M$. Internal modes are massless and condensed at element level, and SDR2 must redo that condensation.
- **`CQUAD4` with `PCOMP` and `ZOFFS`.**
  - The offset transforms laminate stiffness as $A, B' = B - z_0A, D' = D - 2z_0B + z_0^2A$. The order of the warping offset and `ZOFFS` must be specified.
  - Whether offset mass coupling is included (MSC behaviour not verified) must be decided.
  - **`K6ROT` must penalize $\theta_z - \tfrac12(\partial_x v - \partial_y u)$** (Hughes–Brezzi). A raw $\theta_z$ spring gives rigid rotation strain energy and fails the §6 rigid-body gate.
- **`CTRIA3`.** Linear Mindlin triangles shear-lock. Name the formulation, e.g. MITC3 or DSG3 with Lyly–Stenberg stabilization, and include a thin-plate NAFEMS case.
- **`CBEAM` warping `SPOINT`.**
  - `GPSP` works on 3×3 grid blocks, so it must check scalar points individually.
  - $C_w = 0$ makes the warping `SPOINT` stiffness-free and massless, which triggers 9137 unless AUTOSPC covers it.
  - $D_g$ needs zero rows for `SPOINT`s.
  - Any `6*grid_index` arithmetic (Rust or `server.py`) breaks once $n_g \neq 6 n_{\text{grid}}$. Typed `GIdx` maps must be built from USET, never from grid counts.
  - `MEFFMASS`/`GPWG` stay correct once $D_g$ rows are zero.

### R6. `PyO3` and `server.py` contracts

- **Free-threading.** `abi3-py310` cannot cover 3.13t/3.14t (verified). Ship separate `cp313t`/`cp314t` wheels or declare them unsupported.
- **rust-numpy under abi3.** Compatibility at the pinned versions is not verified. Make it a Phase 0 CI check.
- **PyO3 renames.** PyO3 renamed `allow_threads` → `detach` in recent releases (not verified which). Pin the version and write the plan against that version's API names.
- **threadpoolctl.**
  - It cannot see a BLAS statically linked into our extension.
  - Reliable vecLib detection had not been merged.
  - Its limits are **process-global**, so concurrent FastAPI threadpool requests interfere.
  - **Fix:** the Rust side owns its threading (a rayon pool built per call with `num_threads`, single-threaded BLAS inside MUMPS), and `server.py` serializes Rust solves through one worker lock.
- **Diagnostic/Production drift.** The ≤ 500 dense path and the sparse path give different `solver_used` values and different rigid-body noise. Put both behind the same trait, and add a CI test that solves 300–700-DOF models in both modes and checks the shared invariants.

---

## 3. Verdict on the three Round 1 rebuttals

### M5 (`CORD2C`/`CORD2S` fallback): **stands for `CORD2C` with an Autodesk-Nastran citation; needs refinement for `CORD2S` and for constraint semantics**

- Autodesk Nastran CORD2C Remark 8 does document the fallback to the basic rectangular system (verified). The plan's claim of "standard **MSC** Nastran" behaviour is not verified. Cite the source you actually checked.
- For `CORD2S` poles, OptiStruct says the directions are undefined and gives **no fallback**. Do not claim one; treat it as an assumption with a warning.
- **The fallback quietly changes what the user's input means.** `SPC` component 2 ($u_\theta$) at $r=0$ becomes basic $u_Y$. MPC coefficients, `SUPORT` components and output components on that grid also refer to basic axes. When the CORD2C is rotated relative to basic, the constraint lands on a different physical direction from the one the user intended.
- **Required:** emit a warning that lists every `SPC`/`SPC1`/`MPC`/`SUPORT`/`OMIT`/`ASET` and output request referencing a fallback grid. Add a strict mode that makes it fatal, matching the docs' "may not have their displacement directions defined." Add tests with a CORD2C rotated relative to basic.

### M12 ($b = 7$): **stands with refinement**

- Krylov theory supports $b \ge$ the multiplicity of the target cluster in exact arithmetic. Six rigid-body modes need $b\ge6$, and MSC's `EIGRL MAXSET` default is 7 (not re-verified).
- **The claim "7 maximizes Level-3 BLAS and I/O" is unsupported.** 7 is not a multiple of the SIMD width (NEON 2, AVX2 4, AVX-512 8 f64), and supernode panel widths are decided by the factor, not by the RHS count. Drop the claim, or benchmark 7 against 8 in the Phase 0 spike (FBS with 7 vs. 8 RHS).
- **Edge cases the spec misses:**
  1. Rigid-body multiplicity above 6 (disconnected bodies: 12; mechanisms with mass). Block Lanczos with $b=7$ cannot find more than 7 copies before restart, so the §3.3 deflated restart must cover this as the **normal path**, triggered by a mismatch between $\nu$ and the converged count. Today the text only names cyclic-symmetric rotors.
  2. Python's `RBMG` rule "$n_r > 6 \Rightarrow$ redundant SUPORT FAIL" is wrong for multi-body models, which legitimately need 12 SUPORT DOFs. Use per-component rigid-body counts.
  3. Expose `MAXSET` as user input.

### H3 (exact `RBMG2`–`RBMG4`): **fails as written for indefinite or ill-conditioned $K_{ll}$; stands for SPD $K_{ll}$ with two fixes**

- **Indefinite $K_{aa}$.** With prestress, negative springs or buckling, $K_{ll}$ is indefinite but nonsingular. Python's `la.solve(..., assume_a="sym")` (LDLᵀ) solves it, and its equilibrated test only checks for $|\text{eig}|\approx0$ (L938–944). `SpdFactor` fails instead, and the plan maps that failure to "`RBMG2` singular K_ll fatal", which is a **wrong diagnosis and a parity break**. In Phase 1, report `RBMG: indefinite K_ll (requires IndefiniteFactor)` instead.
- **RBMG2 singularity test.** Cholesky success is not a singularity test (see N2). Use a Hager–Higham 1-norm condition estimate on equilibrated $K_{ll}$ (a few FBS) with Python's threshold of $10^{-11}$.
- **Symbolic reuse without a second `analyze()`.** Factor $\tilde K = \begin{bmatrix}K_{ll} & 0\\0 & I_{rr}\end{bmatrix}$ written into the **existing $K_\sigma$ union pattern**: zero the r off-diagonals and set the r diagonals to 1. The pattern is a subset of the analysed one, so the Step 8 symbolic factor is reused exactly, and the solve uses zero RHS in r rows. This also guarantees the $K_{ll}$ factor and the Step 8 factor have the same memory footprint, so the "never concurrent" claim holds.

---

## 4. Minimal concrete plan diffs

1. **Locked Decision 2 / §3.3:** "Phase 1 certifies lower Sturm endpoints only for $n_a > 500$ (`LOWER_CERTIFIED`). `VERIFIED` requires both endpoints from `SpdFactor` or a certified `IndefiniteFactor`. `V1 > 0` bands and upper verification are dense-only (≤ 500) until `IndefiniteFactor` lands." (N1)
2. **Phase 1 exit gate:** add "generated sparse-path suite (2k–50k DOF) with dense-oracle cross-check, lumped/rotated null(M), offset `CONM2`, 12-fold rigid-body cluster, planted mechanism, negative-λ model; status vocabulary covered." (N1)
3. **§3.2 Stage 1:** replace "Cholesky success certifies zero mechanisms" with "Cholesky success **plus** an equilibrated pivot-ratio and θ-outlier screen. Breakdown leads to Stage 2, then the ×10 σ ladder (Cholesky success = $\nu{=}0$, probe-capped), then a Gershgorin floor, then a clean `IndefiniteFactor required` fatal." (N2)
4. **§3.2 Stage 2:** "`LdltRegularization` with `signs = None`, δ = √ε on the equilibrated matrix, used as a preconditioner for 2–3 LOBPCG steps. A zero-pivot error means indefinite, not a candidate. Rayleigh denominators use the `|diag|` → `row_max` → 1 fallback." (N3)
5. **§3.1 item 3:** "Mode-relative residual applies to elastic modes only. All modes satisfy the global backward-error bound." (N4)
6. **§3.1 new item 0:** "Coordinate-aligned null(M), detected per node block, is condensed implicitly inside $A_\sigma$ (default). Purification plus a final small Rayleigh–Ritz handles the rotated case." (N5, N6, R2)
7. **§3.1 item 4:** replace `count(M_row != 0)` with "rank(M) = Σ equilibrated 6×6 block ranks when $M$ is node-block-diagonal; otherwise an upper bound only." (N6)
8. **§2 Step 3 and §4 threading:** replace "row-owner scatter-map EMA" with "batched two-phase EMA (parallel EMG per element-ID batch, then column-owner scatter in ID order; slots found by binary search, no persistent map)" or "deterministic coloring." (N7)
9. **§1 table, §2 Steps 3–4, §4:** "`MGG` is dropped after `MCE2` (after `GPWG` if $m=\emptyset$)." (N8)
10. **§2 Step 4:** "Partitioned in-place MCE2: compact `KGG`, add $C + C^T + G^TK_{mm}G$ over m-adjacent columns. The full triple product only when $n_m/n$ is large." **Multi-subcase:** "Re-run EMA per distinct MPC group. `GRDPNT` changes transform $V_M$ by Ψ." (R3)
11. **§2 Step 7:** "$K_{ll}$ is factored inside the Step 8 union pattern with r rows replaced by identity (no second analyze). Singularity is judged by a condition estimate ≤ 1e-11. Indefinite $K_{ll}$ is reported, not misdiagnosed as RBMG2. Redundancy is judged per rigid-body component, not $n_r > 6$." (H3, M12)
12. **§3.1 block size:** "$b$ = `MAXSET` (default 7, MSC default). Multiplicity > b is recovered through Sturm-triggered deflated restart (normal path). Remove the BLAS-3 claim, or benchmark 7 vs. 8 in Phase 0." (M12)
13. **§1 `nastran-core` CORD2x:** "`CORD2C` axis: basic-rectangular fallback per Autodesk Nastran QRG. `CORD2S` poles: the same fallback by assumption. Warn with every referencing `SPC`/`MPC`/`SUPORT`/set/output card. A strict mode makes it fatal." (M5)
14. **§4 table:** add the permuted-copy, $M\Phi_{\text{locked}}$, METIS, Python RSS and post-Step-8 rows. Drop the Step 8 factor before Step 9. Correct the shell target to "≤ 100 modes in-core on 16 GB; 300 modes needs streamed locked vectors." Measure the gate by allocator counts, not RSS. (R4)
15. **Index contract:** "Verify whether faer's symbolic `I` must equal the input `I`. If it must, use u32 end to end with a checked `len_val() < u32::MAX`, which suffices for the ≤ 32 GB target, instead of paying a usize pattern copy." (N9, R4)
16. **Phase 2 backend:** "MUMPS is an **optional plugin wheel** (sequential `libseq`, no OpenMP, faer-BLAS shim or single-threaded BLAS, MinGW-DLL or `ifx` on Windows) behind a versioned C-ABI trait. Scope an in-house delayed-pivot multifrontal LDLᵀ on faer's symbolic tree as the single-toolchain path. Licence audit covers wheel contents, not only `cargo-deny`." (R1)
17. **Phase 3 elements:** QM6 = Taylor $J_0$ variant or EAS with Simo–Rifai $J_0$ (not both with B-bar), no "B-bar mass," Hughes–Brezzi `K6ROT`, named `CTRIA3` shear treatment, `ZOFFS`/warping offset order, `SPOINT` handling in GPSP and $D_g$. (R5)
18. **Phase 4/5 packaging:** separate `cp313t`/`cp314t` wheels or declare them unsupported. rust-numpy-under-abi3 as a Phase 0 CI check. Rust owns its threading. `server.py` serializes Rust solves. A dual-mode 300–700-DOF CI check. (R6)

*(N9 is the index-type question in diff 15. It is listed as a diff, not a blocker, until the faer signature is checked.)*

**Verdict:** not ready for Phase 0 as written. Diffs 1–9 are required before Phase 0 starts. Diffs 10–18 can be settled during Phase 0, alongside the backend spike, whose matrix list should add the 7-vs-8 RHS FBS and the faer `I`-type check.

### Sources
- [faer 0.24.0 `ldlt/factor.rs`](https://docs.rs/crate/faer/0.24.0/source/src/linalg/cholesky/ldlt/factor.rs)
- [faer 0.24.0 `SymbolicSupernodalCholesky`](https://docs.rs/faer/0.24.0/faer/sparse/linalg/cholesky/supernodal/struct.SymbolicSupernodalCholesky.html)
- [Autodesk Nastran CORD2C](https://help.autodesk.com/cloudhelp/2022/ENU/NSTRN-Reference/files/GUID-9A5C5626-20AE-4104-A985-0485299A5CE1.htm)
- [Altair OptiStruct CORD2S](https://help.altair.com/hwsolvers/os/topics/solvers/os/cord2s_bulk_r.htm)
- [PEP 803 (abi3t)](https://peps.python.org/pep-0803/)
- [threadpoolctl PR #166 (mirror)](https://gh.r-mj.com/joblib/threadpoolctl/pull/166)
- [PETSc users: MUMPS INFOG(16/17)](https://lists.mcs.anl.gov/pipermail/petsc-users/2021-December/045084.html)
