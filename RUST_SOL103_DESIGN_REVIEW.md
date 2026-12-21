# Adversarial Design Review: `RUST_SOL103_IMPLEMENTATION_PLAN.md`

Reviewed against: `NASTRAN_SOL103_REVIEW.md`, `docs/step01–12`, `sol103_beam.py` (notably `step8_read_eigensolver`, `sturm_count_ldl`, `step4_eliminate_mpcs`, `step5_gpsp_and_eliminate_spcs`), `server.py`, and the 42 tests in `tests/test_round1..5_bucket1.py`.

Library facts were checked on docs.rs for **faer 0.24.4** (`faer::sparse::linalg::cholesky`). Everything else marked "verify" was not checked against primary sources during this review.

---

## 0. Verified faer facts that drive this review

| Plan claim (§1.4, Locked Decision 2) | What faer 0.24 actually ships |
| :--- | :--- |
| "symmetric indefinite Bunch–Kaufman $LDL^T$ with $1\times1$ and $2\times2$ pivoting" | `factorize_supernodal_numeric_intranode_lblt` → `IntranodeLbltRef`. The pivoting is **intranodal**: as far as the docs say, a column cannot be delayed to the parent supernode, as it can in MA57, MA97, MUMPS or SSIDS. `factorize_*_ldlt` does **no pivoting**; it has optional *dynamic regularization* (`LdltRegularization { dynamic_regularization_signs, _delta, _epsilon }`), which silently replaces bad pivots. |
| "`inertia() -> Inertia {pos,neg,zero}`" | **No inertia API.** `LdltRef` does not expose D. The LBLT factorization writes 2×2 off-diagonals into a caller-supplied `subdiag: &mut [T]`, but where D sits inside the L value storage is undocumented. You would have to reverse-engineer it and re-check it on every faer release. |
| "AMD / Nested Dissection / optional METIS" | `SymmetricOrdering::{Amd, Identity, Custom(PermRef)}`. **No nested dissection and no METIS.** ND is possible only by computing your own permutation and passing it as `Custom`. |
| `SymCsc<f64, i32>` with `i64` offsets past 2e9 | faer's `Index` trait is implemented for **`u32`, `u64`, `usize`**, not `i32`/`i64`. It uses **one index type for both column pointers and row indices**, so the plan's mixed "i32 rows + i64 offsets" layout does not exist in faer. |

---

## 1. Critical Blockers (Must Fix Before Phase 0/1)

### C1. The `SparseLdltSolver` contract cannot be met by the Phase 1–2 backend
The plan puts Sturm certification, interior shifts, 9137 detection and the 1M-DOF claim on a faer capability that does not exist in the stated form.

- **Interior shifts ($\sigma > \lambda_1$) break first.** $K-\sigma M$ is indefinite there. Without delayed pivots, a supernode with no acceptable pivot inside it has two options: accept a tiny pivot (element growth, so near-zero eigenvalues get the wrong sign in D and $\nu(\sigma)$ is off by one or more), or fail.
- **This is worst for the Phase 1 target.** In `CBAR`/`CONM2` chains the supernodes are tiny: about 6 columns per grid, often only 6–12 per supernode. "Intranode" pivoting then means choosing among about 6 candidates, which is close to no pivoting. The test suite's hard cases sit in exactly this regime: degenerate square-section pairs (`test_r2_c2`), ND splitting a cluster (`test_r4_h1`), and V2 bands near zero (`test_h1_narrow_band_v2_near_zero_on_free_free`).
- **Dynamic regularization is not an option for Sturm counts.** Each regularized pivot changes the matrix, so the inertia you count belongs to a different matrix. Any pivot regularization or perturbation must be treated as **Sturm-invalid**.
- **Massless rows (lumped rotational DOFs) and Lagrange rows have zero diagonals.** If the zero diagonal and its coupling partner land in different supernodes, intranode BK cannot form the needed 2×2 pivot. This blocks `RIGID=LAGRAN` outright (see H5).
- **AMD-only ordering does not scale to 3D.** On 1M-DOF `CTETRA10` meshes, AMD typically gives 2–4× more fill and 3–10× more flops than ND/METIS. The budget table's 10–24 GB factor already assumes ND. With AMD the factor goes past 32 GB.
- **Ordering the expanded matrix is wasteful.** Ordering a 1M-row matrix instead of the compressed 167k-node (shell) or 333k-node (solid) graph costs time and breaks the 6-DOF/3-DOF node blocks that supernodes should keep together.

**Fix:**
1. **Use the right factorization for each shift region.**
   - Region A: $\sigma$ below the spectrum. $K_\sigma$ is SPD, so use **Cholesky (`factorize_supernodal_numeric_llt`)**: stable with no pivoting, inertia trivially $(n,0,0)$, and failure means *not SPD*. The base shift, rigid-body handling, 9137 screening and the whole single-shift Phase 1 path need nothing more.
   - Region B: interior shifts. Use a backend with **threshold partial pivoting, delayed pivots and an exposed inertia**. Today that means **MUMPS** (`INFOG(12)` negative pivots, `ICNTL(24)` null-pivot detection, `INFOG(28)` null pivots, `ICNTL(25)` null-space vectors, METIS/SCOTCH/PORD orderings, built-in OOC) or **SPRAL SSIDS**. Make it **required for Phase 2 multi-shift**, not an optional extra.
   - Alternatively, budget roughly 3–6 engineer-months to add delayed pivoting and inertia output to faer upstream, or to write your own multifrontal $LDL^T$.
2. **Pass your own ordering through `SymmetricOrdering::Custom`.** Compute it on the **compressed node graph**, expand it to DOFs, and keep node blocks together. Options: (a) **METIS 5.x** (Apache-2.0, plain C99, builds cleanly with the `cc` crate on MSVC, clang and gcc; one small C dependency is acceptable even in "pure-Rust" Phase 1), or (b) pure-Rust **geometric nested dissection** on the grid coordinates you already have (recursive coordinate bisection with vertex separators). (b) is roughly 1–2k LOC and gives about 80–90% of METIS quality on FE meshes.
3. **Any inertia you report must come from a pivoted factorization with zero perturbed or regularized pivots.** Otherwise the Sturm verdict is `UNCERTIFIED`, never `VERIFIED`.

### C2. Dropping exact massless condensation for start-only "range purification" reintroduces Round 5 C1
Plan §3.1 claims that $Q_1 \leftarrow A_\sigma R$ plus "two-pass $M$-reorthogonalization keeps the basis strictly in the massive dynamic subspace". **This is mathematically false.** Vectors in $\text{null}(M)$ have zero $M$-norm, so any $M$-inner-product orthogonalization is *blind* to them by construction. Roundoff from each FBS steadily re-injects $\text{null}(M)$ components.

This exact failure is `test_c1_lanczos_flywheel_unconverged_certified_as_verified`. ARPACK's Ritz vectors were contaminated by $\text{null}(M)$ rotations, and the Rayleigh quotient then picked up the K-energy of the massless component: 51.42 Hz instead of 48.042 Hz. `sol103_beam.py` fixed it with **exact Schur condensation** of $\text{null}(M)$ (`zero_coord_mask` branch). The plan deletes that fix without an equivalent replacement.

At scale this is the common case, not an edge case. A lumped-mass `CQUAD4` model has every rotational DOF massless: $\dim\text{null}(M) \approx n/2$.

Further traps:
- **Block size vs. rank of M.** If $\text{rank}(M_{aa}) < b = 7$ (`server.py` Case 1 lumped variants and `test_r1_h1` are exactly this), then $A_\sigma R$ has rank ≤ rank(M). The $M$-Gram matrix in Cholesky-QR is singular and the first block breaks down. `test_r1_h1` exists because ARPACK's `ncv > rank(M)` crashed.
- **Unknown count of finite eigenvalues.** Python gets $\text{rank}(M)$ from a dense `eigh`. The plan gives no sparse method for counting finite eigenvalues, which full-spectrum requests, ND > rank(M) requests and the Krylov-dimension cap all need.

**Fix:**
1. **Purify the Ritz vectors** (Ericsson–Ruhe / Nour-Omid–Parlett–Ericsson–Jensen): $x_i \leftarrow A_\sigma Q_m s_i / \theta_i$, i.e. one extra FBS per converged block. Recompute the Rayleigh quotients *after* purification.
2. **Gate acceptance on the mode-relative residual** $\|K\phi-\lambda M\phi\| / (|\lambda|\,\|M\phi\|)$, as the Python code already does, never on the Frobenius-normalized residual. Add a $K$-energy contamination check: the $\text{null}(M)$ component's energy relative to the total.
3. **Use rank-revealing $M$-orthonormalization** (pivoted Cholesky-QR or SVQB with deflation) and a **variable block size** $b_k \le \text{rank}$. Cap the Krylov dimension by an *estimate* of the finite spectrum. For coordinate-aligned null spaces (lumped mass), the exact count is `count(M_row ≠ 0)`. For general M after `MCE2`/`SMP2` congruence, report "finite-spectrum size unknown" and refuse full-spectrum requests above the dense threshold.
4. **Keep the coordinate-aligned condensation as an option.** When null(M) is coordinate-aligned, implicit massless condensation (treat the z-set as an `OMIT` *inside the shift-invert operator*, without forming $G_z$) is exact and cheap. Keep it as the default for lumped models.

### C3. Detecting 9137 from "near-zero pivots invariant across two shifts" is unsound
- **LDLᵀ pivots are not rank-revealing.** The smallest $|d_{kk}|$ can be many orders of magnitude larger than $\sigma_{\min}(K_\sigma)$; Kahan-type matrices show this. Under fill-reducing permutation plus pivoting, a mechanism can also show up as a small eigenvalue of a 2×2 block, or be spread across several moderate pivots.
- **No threshold that survives the slender-model tests.** "$|d_{kk}| < \epsilon_{\text{mech}}$" has no scale-invariant definition. `test_r4_c1` (L/h = 3000, $\kappa(K)\sim10^{13}$) has legitimate pivot ratios of $10^{-12}$–$10^{-14}$. That is exactly the false-positive regime the test history fought through, and a pivot threshold would reopen it.
- **"Two distinct negative shifts" costs two full factorizations** (minutes each at 1M DOFs).
- **An exactly singular $K_\sigma$ may make faer return an error or produce `inf`/`NaN`.** `test_r1_h2` exists because that path crashed instead of reporting 9137.

**Fix (two-stage, scale-invariant):**
1. **Base-shift Cholesky.** For $\sigma<0$ and PSD $K, M$, $K_\sigma$ is PSD and singular *iff* a massless mechanism exists, so Cholesky either succeeds (no mechanism) or breaks down. Map breakdown to a *candidate*, never a raw error.
2. **Confirm before reporting.** Confirm candidates by inverse iteration on a regularized factor. With faer `LdltRegularization` (all signs +, tiny delta), solve $K_\sigma x = r$ for a few random $r$, deflate, and take the dominant directions. Report 9137 only if *both* equilibrated Rayleigh ratios hold: $x^TKx / x^T|\text{diag}K|x \le 10^{-11}$ **and** $x^TMx / x^T|\text{diag}M|x \le 10^{-12}$. These match the Python tolerances, so `test_r1_h2` and `test_r4_c1` keep their meaning. Report DOF labels with the same "≥ 0.25 max" rule.
3. With MUMPS, use `ICNTL(24)`/`ICNTL(25)` (null pivots plus null-space basis) as the candidate generator.

### C4. The Phase 1 exit gate ("100% of existing tests pass against the Rust core") is ill-defined, and the parity tolerances are unachievable
- **Many tests are coupled to Python internals.** `test_r2_c2`, `test_r3_h2` and `test_r4_h1` **monkeypatch `scipy.sparse.linalg.eigsh`** and assert `"ARPACK fallback" in solver_used`. `test_c1_lanczos_flywheel…` reads the dense `res.smp.K_aa`. Others read `res.sce.autospc_warnings`, `res.sce.f_global`, `web/js/app.js` (`AbortController`, `solveSeq`), `web/js/viewer3d.js`, `matrixInspector.js` and Markdown files. None of these can run "against the Rust core".
- **The tolerances are wrong for this suite.** "$10^{-10}$ relative on frequencies, MAC > 0.999999":
  - Rigid-body eigenvalues are roundoff noise (±1e-8), so relative parity on them is meaningless.
  - Degenerate pairs (`b == h` square sections in `test_r2_c2`) have no unique eigenvectors, so MAC fails by design.
  - Ill-conditioned models (MEMS scale in `test_r3_h1`, tilted L/h = 1e5 wire in `test_m2`, `test_r3_h3`) only get eigenvalue accuracy of about $\kappa\epsilon$ on low modes.
- **"Exact USET/GPST/Sturm verdicts"**: GPSP ratios near `EPZERO` can flip with a different summation order (see H7).

**Fix:**
1. **Split the suite into three.** (a) *Invariant tests*, parametrized over `backend ∈ {python, rust}` through a shared result protocol (`Sol103ResultView`). (b) *Python-only implementation tests* (monkeypatch, frontend, docs), which stay pinned to `sol103_beam.py`. (c) *Rust fault-injection tests*: a `fault-injection` Cargo feature that drops or perturbs Ritz pairs, replacing the `eigsh` saboteurs.
2. **Replace the parity criteria.**
   - Elastic modes: $|\lambda_R-\lambda_P| \le c\,\epsilon\,(\|K\|+|\lambda|\|M\|)$ with $\phi^TM\phi = 1$.
   - Rigid-body modes: count and classification only.
   - Degenerate clusters: principal angles between subspaces.
   - Low modes of ill-conditioned models: a backward-error bound, not a relative bound.
3. **Freeze `solver_used` and error strings** as part of the shared contract (`USER FATAL MESSAGE 9137/2101`, `(GPSP/AUTOSPC)`, `(READ)`), raised as `ValueError` through a PyO3 exception mapping.

### C5. The roadmap locks the backend before it is ever tested at scale
The factorization and ordering choice is made in Phase 1. 3D elements arrive in Phase 3, and the first 1M-DOF solid run is in Phase 5. The Phase 2 exit gate ("250k-DOF 3D **beam/frame**") is nearly tridiagonal and does not test the fill-in that dominates everything. You would find out the backend is wrong after roughly 12 months of work.

**Fix:** add a **Phase 0 backend spike** on public SuiteSparse SPD stiffness matrices. Candidates (sizes approximate, verify): `audikw_1` (~943k-DOF automotive solid), `ldoor` (~952k, shell-like), `inline_1`, `Emilia_923`, `Fault_639`. Use a diagonal mass, plus shifted indefinite variants $K - \sigma I$ placed between computed eigenvalues. Measure nnz(L), factor time, peak RSS, FBS time with 7 RHS, and inertia correctness against a reference (MUMPS) for: faer AMD, faer + METIS `Custom`, faer + geometric ND, and MUMPS. **The backend decision gates on these numbers, not on build convenience.**

---

## 2. High-Severity Risks (Must Address Before Phase 2/3)

### H1. The §4 RAM budget is missing about half of what is live at peak
The table counts K/M, Q and L only. Items missing during Step 8 at 1M DOFs:

| Missing item | Size (1M DOFs) | Note |
| :--- | :--- | :--- |
| $K_\sigma = K - \sigma M$ (separate values array on the union pattern) | 0.4–0.6 GB | K and M must both survive for Rayleigh quotients and residuals |
| Factorization workspace (front/update matrices) | 1–4 GB (3D) | top separator ~10–20k DOFs → $f^2 \cdot 8$ B *per concurrently processed subtree* |
| $MQ$ cache (avoids recomputing $M q$ for $M$-inner products) | = size of $Q$ (2 GB) | or pay one SpMV per vector per reorth pass |
| Locked/converged eigenvectors across shifts | $n_d \times 8$ MB | 100 modes: 0.8 GB; **NVH 1000 modes: 8 GB** |
| Step 7 $K_{ll}$ factor, if still alive | ≈ one more factor | see H3 |
| $\Phi_g$ expansion + NumPy/JSON copy | $n_d \times n_g \times 8$ B, ×2–10 | `server.py` does `.tolist()`, which is about 10× in Python objects |
| `MCE2` transient: `KGG` + `KNN` + SpGEMM temporaries alive together | 2–3× nnz(K) | before `KGG` can be dropped |
| Parallel EMA thread-local COO (if chosen) | 333k `CTETRA10` × 465 upper entries × 16 B ≈ **2.5 GB each for K and M** | the spike happens before the CSR exists |

**Wrong retentions:**
- **`MGG` does not need to survive Step 3.** MEFFMASS needs only $V_M = M_{gg}D_g$ ($n_g\times6$, 48 MB), and GPWG already computes exactly that product. Compute it once in Step 3 and drop `MGG` there. The "keep MGG if MEFFMASS requested / spill" row is unnecessary.
- **`KSF`/`MSF` should not be spilled.** They have nnz proportional to the neighbours of SPC'd DOFs (tiny). Keep them in RAM.

**Revised 1M-DOF 3D peak:** factor 10–24 + workspace 1–4 + Q and MQ 4 + K, M, K_σ 1.5 + locked vectors 0.8–8 + mesh 0.25 ≈ **18–42 GB**. That is not "13–27 GB, fits 32 GB". The shell case lands at about 8–12 GB with 100 modes and 15–20 GB with 1000 modes.

**`MemoryBudgetGuard` should use exact numbers.** The symbolic phase gives the exact nnz(L) and supernode sizes. Use them (plus a delayed-pivot headroom factor, MUMPS `ICNTL(14)`-style) instead of an "estimate vs. 70% of available RAM". Available RAM fluctuates and is reported differently on each OS: `vm_statistics64` plus compression on macOS, `MEMORYSTATUSEX` on Windows, `MemAvailable` plus **cgroup limits** on Linux.

### H2. `memmap2` "out-of-core" is not out-of-core
- **Factorization.** A supernodal or multifrontal update phase re-reads descendant panels in non-sequential order, so a factor larger than RAM thrashes through page faults. On macOS the kernel first compresses memory and then swaps, so RSS no longer reflects pressure. On Windows a mapped file cannot be deleted or truncated while mapped, and growing it requires unmapping and remapping.
- **The FBS cost kills it even if the factorization survives.** Each Lanczos block step does one forward and one backward solve, streaming the **entire factor twice**. A 20 GB factor × 2 × ~40 block steps per shift ≈ **1.6 TB of reads per shift**. At about 3 GB/s NVMe that is about 9 minutes per shift on I/O alone, multiplied by 3–10 shifts plus every Sturm-only factorization.
- **The plan contradicts itself on the basis.** "Page older Q blocks to ScratchStore" conflicts with "two-pass full reorthogonalization", which reads *all* of Q every step.
- **What real OOC looks like.** It writes factor panels sequentially once and reads them in a known order (MUMPS `ICNTL(22)`, PARDISO `iparm(60)`). faer has neither.

**Fix:**
1. Remove "OOC on 16 GB" for 1M-DOF 3D solids from the Phase 1–3 scope.
2. For that regime, either use MUMPS OOC (Phase 2+ backend) or put **AMLS/ACMS** (component mode synthesis, MSC's `DOMAINSOLVER ACMS`) on the roadmap. It is the commercial answer for 1M+ DOF with hundreds to thousands of modes and avoids repeated full FBS.
3. Restrict `ScratchStore` to *sequentially streamed* objects: locked eigenvectors, `GM`/`GO` panels and output.

### H3. Step 7 is not "trivially fast even at 1M DOFs"
`RBMG` needs a **full sparse factorization of $K_{ll}$** ($n_l \approx n_a$), the same cost as a Lanczos shift. The RHS count ($n_r \le 6$) is irrelevant. That factor must also be dropped before Step 8, or two factors coexist in memory. The same applies to `SMP1` whenever $o \ne \emptyset$.

**Fix:** state the cost in the plan and drop the $K_{ll}$ factor before `DCMP`. When the only purpose is the `EPSILON` check, compute the strain-energy ratio directly ($D^TKD$ with $D$ from geometry), which needs no factorization. Keep the factorization only where `DM` is actually needed downstream.

### H4. Gaps in the multi-shift Sturm logic
- **Bisection localizes missing roots but does not find them.** To recover a missed cluster, restart Lanczos at a shift inside the interval with a fresh random block, $M$-orthogonalized against locked vectors.
- **Multiplicity greater than $b$** (12 identical blades, cyclic-symmetric rotors) is reachable only through roundoff, so the restart above must be the planned path, not an exception.
- **Shifts near eigenvalues.** A shift at or near an eigenvalue gives an ambiguous-sign pivot. Shifts must keep a relative gap from all current Ritz estimates. The Python code already uses midpoints and $\pm10^{-5}/10^{-4}$ relative offsets; port those rules exactly.
- **Each Sturm probe is a full factorization.** Budget the probes and report `UNCERTIFIED` if the budget runs out, rather than looping silently.
- **Negative eigenvalues and rigid-body noise.** The Python loop that grows $|\sigma|$ by 10× up to 12 times (`test_h1_tiny_end_inertia_shift_in_rb_noise_band`) becomes up to 12 factorizations at scale. The plan's "diagonal Rayleigh bounds" does not specify this.
- **`V1 > 0` windows and RB noise.** $\nu(0^-)$ may count rigid-body modes at −1e-8, so the band-low count must use the same RB-aware placement as `_freq_to_eig_bound` and the `safe_cap` logic.
- **Trust intervals mix factorizations.** Both endpoints must come from unperturbed pivoted factorizations (C1). **oneMKL PARDISO perturbs pivots by default** (`iparm(10)`) and also pivots only within supernodes (`mtype=-2`). Its inertia (`iparm(22/23)`) is the inertia of the *perturbed* matrix whenever `iparm(14) > 0`. Swapping to PARDISO therefore does not fix C1: you must set `iparm(10)` small or zero, enable `iparm(21)=1`, and mark the run uncertified whenever `iparm(14) > 0`.
- **The plan contradicts itself again.** "Selective two-pass M-reorthogonalization" mixes selective orthogonalization (Parlett–Scott) and full DGKS two-pass. Pick one. Recommended: **thick-restart block Lanczos with full two-pass reorthogonalization inside a bounded basis** ($m_{\max}$ set from the memory guard), plus external orthogonalization against locked vectors streamed sequentially.

### H5. MCE fill-in and Lagrange formulations
- **RBE3 with mass on the reference grid** (a `CONM2` on an RBE3 is the standard lumped-mass attachment) makes $G_m^T M_{mm} G_m$ a **dense clique over every independent DOF**: 1000 attachment grids give 3000 DOFs and about 4.5M nnz, and the clique wrecks ND separators. The same holds for stiffness on the reference grid.
- **Large RBE2 spiders** put every neighbour of every leg into the 6 centre-DOF rows, which creates dense rows. AMD needs explicit dense-row handling (SuiteSparse uses a $10\sqrt{n}$ threshold); verify faer's AMD has it.
- **`RIGID=LAGRAN`** gives KKT blocks with zero diagonals and massless multipliers. That is indefinite at *every* shift, needs true 2×2 pivoting across supernodes (C1), and every multiplier is in null(M), the C2 problem at scale.
- **One triple product instead of four blocks.** Build $T = \begin{bmatrix} I \\ G_m \end{bmatrix}$ scattered into g-ordering and compute $T^T K T$ in one symmetric triple product, rather than four partitioned SpGEMMs plus transposes.
- **"Solve [independent clusters] in parallel in $O(1)$"** is wrong: each cluster costs $O(c^3)$ dense or $O(\text{nnz})$ sparse. The Python `np.linalg.cond(R_mm)` (dense SVD) must become a per-cluster equilibrated condition estimate.

**Fix:** use elimination by default with clique-size diagnostics (warn above k DOFs, and print the RBE ID). Defer Lagrange until an indefinite backend exists. Build RBE2/RBE3 $G_m$ in the basic frame and then transform to each grid's `CD` frame, with unit tests on cylindrical and spherical `CD`.

### H6. Guyan (`SMP1`/`SMP2`) at scale
$G_o = -K_{oo}^{-1}K_{oa}$ is **dense** ($n_o\times n_a$), and so is $M_{aa}$ after the congruence. A user who OMITs 50% of a 100k model creates a 50k × 50k dense matrix. "Guard against dense fill-in" is not a specification.

**Fix:** in Production mode, refuse OMIT with $n_o\cdot n_a > $ a budget threshold (fatal with a message), or treat a large o-set as a superelement/CMS reduction. Never form $G_o$ explicitly when $n_a$ is large. Keep the AUTOSPC-reclassifies-OMIT warning.

### H7. Determinism, thread pools, and cross-platform floating point
- **Parallel EMA with atomics or unordered merges makes K depend on thread count.** GPSP ratios within an ulp of `EPZERO` then flip, which changes the s-set, the eigenvalues and possibly the 9137 verdict.
  **Fix:** precompute a **scatter map** from element slots to nnz slots (about 0.6 GB for 333k `CTETRA10`; or recompute it per colour) and **partition by row owner**, summing contributions per entry in element-ID order. K is then **bitwise identical for any thread count**, with no COO spike.
- **Thread pools.** faer's parallelism already runs on rayon, so faer vs. rayon is not the real contention. The real contention is MKL/OpenMP (Phase 2): Intel OpenMP spin-waits (`KMP_BLOCKTIME` ≈ 200 ms) and steals cores from rayon phases. NumPy's OpenBLAS/MKL threads also live in the same `server.py` process.
  **Fix:** set `OMP_WAIT_POLICY=PASSIVE` and limit BLAS threads with `threadpoolctl` around Rust calls.
- **Floating point differs across platforms.** FMA is used on Apple M-series and AVX2 dispatch paths but not on the SSE2 baseline. Bitwise reproducibility across OSes is therefore impossible.
  **Fix:** define the contract. (a) Bitwise reproducible for the same binary, same thread count and fixed seed (the Python seed is 103). (b) Tolerance-reproducible across thread counts and OSes, with degenerate subspaces compared by principal angles. The plan's "deterministic eigenvalues across 1 vs 8 vs 16 threads" must say which of these it means.

### H8. Phase 3 element traps
- **CQUAD4:**
  - MSC's QUAD4 is not MITC4, so expect more than 1% disagreement with MSC on coarse or warped meshes. The parity target must be NAFEMS reference values, not "MSC/Mystran/CalculiX within 0.5–1%".
  - Warped quads need a warping (rigid-offset) correction, or rigid-body energy ≠ 0 and the §6 "6 zero-energy modes < 1e-12" gate fails.
  - **Drilling DOF policy must be decided** (`K6ROT`). With a fictitious drilling stiffness, frequencies shift and spurious soft modes appear. Without it, GPSP must AUTOSPC the drilling DOFs. On curved shells with non-normal-aligned `CD` frames, the "dominant component" heuristic then pins a bending rotation: the skewed-singularity warning, multiplied by thousands of grids.
  - With lumped mass and no `K6ROT`, the drilling DOFs are massless *and* stiffness-free, a 9137 mechanism unless AUTOSPC handles them. This is C2 and C3 at scale.
- **CTRIA3:** a constant-strain membrane is badly stiff in in-plane bending. DKT has no transverse shear, so it must not be mixed with Mindlin quads without care.
- **PCOMP:**
  - The B matrix (membrane–bending coupling) for unsymmetric layups.
  - `Z0`/`ZOFFS` offsets.
  - Transverse-shear stiffness from layer `G1Z`/`G2Z` with equilibrium-based shear correction. A blank `G1Z`/`G2Z` means *rigid in shear* in MSC; treating it as 0 makes the element singular.
  - NSM and layer density in the mass.
- **CHEXA8:**
  - Full integration shear-locks in bending, so use incompatible modes (QM6) or EAS.
  - Volumetric locking near ν → 0.5 needs B-bar.
  - Reduced integration produces **hourglass zero-energy modes**, which the rigid-body classifier and 9137 logic will misreport.
- **CTETRA4** is unusable for frequency work on coarse meshes. Exclude it from the NAFEMS gate.
- **CTETRA10 lumped mass by row-sum gives negative corner masses.** M becomes indefinite and every $M$-inner product breaks. Use **HRZ diagonal scaling**. Check mid-node Jacobians.
- **CBEAM:**
  - Offsets (`WA`/`WB`) become a rigid-link transform applied to both K and M.
  - Pin flags (`PA`/`PB`) mean element-level condensation. Releasing everything at a grid creates zero rows, so GPSP must catch them.
  - The shear centre is not the neutral axis, and neither is the mass CG (`M1`/`M2`, `NSM` offsets). That gives torsion–bending coupling in both K and M.
  - Warping needs a 7th DOF via `SPOINT`s. USET supports it, but the element interface (`dof_connectivity`) must allow scalar points.

### H9. Licensing and cross-platform packaging

| Dependency | License (verify at the pinned version) | Commercial and packaging risk |
| :--- | :--- | :--- |
| faer | MIT | Fine. **Risks:** repeated breaking API changes (0.19→0.24) and an essentially single maintainer. Pin the version and wrap it behind your trait, dense included. |
| nalgebra | Apache-2.0 | Fine. Redundant next to faer and const-generic arrays; drop it. |
| PyO3 / rust-numpy / maturin | MIT-or-Apache / BSD-2 / MIT-or-Apache | Fine. Confirm `abi3-py310` works with rust-numpy at your versions. |
| METIS 5.x + GKlib | Apache-2.0 | Fine. Builds on MSVC from C sources. Uses a random seed, so pin it for determinism. |
| MUMPS | CeCILL-C (file-level copyleft, LGPL-like) | Commercial use is OK if modifications to MUMPS files are published. **Packaging pain:** Fortran. On Windows MSVC you need Intel `ifx` or a gfortran/MinGW ABI bridge. libgfortran is GPL with the runtime exception (OK), but must be shipped. |
| SPRAL | BSD-3 | Fortran, hwloc and METIS. Poor Windows story. |
| oneMKL PARDISO | Intel Simplified Software License (redistributable) | **No Apple Silicon build exists, and macOS support was dropped in recent oneMKL (verify).** The feature cannot be developed or tested on the stated macOS-ARM dev machines. Also: inertia caveats (H4), and conda NumPy may already load MKL, so two MKL copies plus `libiomp5`/`libgomp`/`llvm-openmp` in one process produce the classic `OMP: Error #15` abort. |
| Panua PARDISO | **Commercial, paid, license key** | Cannot be bundled in public wheels without a redistribution agreement. Treat it as bring-your-own-license. |
| HDF5 (C) | BSD-style | The C library is painful to link statically on Windows and manylinux. **Write HDF5 from the Python side with `h5py`** and keep Rust output to `.f06`, flat binary and Arrow/NPY. |
| `.op2` | No public spec | Reverse-engineered format. Validate it against pyNastran readers. Avoid copying MSC documentation text verbatim. |

- `cargo-zigbuild` cannot produce `*-pc-windows-msvc` artifacts, only `-gnu`. The "pure-Rust cross-compilation" smoke test does not cover Windows MSVC.
- `libloading` for MKL needs interface-layer selection (LP64 vs ILP64 via `mkl_rt`/`MKL_INTERFACE_LAYER`) and threading-layer selection, or results are silently wrong when nnz > 2³¹.
- "NASTRAN" naming and message-ID mimicry: get a trademark and branding check before commercial release.

---

## 3. Medium/Low Gaps & Over-Engineering Critiques

1. **Crate count (9) is premature.**
   - Drop `nastran-ffi` until a customer needs a C ABI.
   - Drop `nalgebra`.
   - `nastran-sol103` should **not** depend on `nastran-bdf`. The orchestrator consumes a `Model`, which can come from Python (`server.build_nastran_model`) or from the parser. Invert the dependency.
   - Keep `nastran-linalg` isolated: faer monomorphization dominates build time, so isolating it protects incremental builds.
   - Target 6 crates: `core` (model, USET, CSTM), `bdf`, `elements`, `linalg`, `sol103` (including `io`), and thin `py`/`cli`.
2. **Missing abstractions, which matter more than crate boundaries:**
   - Typed index newtypes per set (`GIdx`, `NIdx`, `FIdx`, `AIdx`, plus permutation objects). Mixing index spaces is the dominant bug class in a 12-step partition pipeline.
   - A `ShiftInvertOperator`/`LinearOperator` trait so Lanczos is independent of the backend.
   - A `CancellationToken` plus `Progress` trait threaded through every phase.
   - A `Determinism` config.
3. **Index types.**
   - Assembled K/M: `u32` row indices and `u32` column pointers (nnz ≪ 4.29e9 for 1M DOFs).
   - Factor: `usize`/`u64` throughout (faer has no mixed index layout).
   - Use checked conversions at the boundary.
   - Delete the `i32`/`i64` wording.
4. **BDF parser.** Correctness matters more than parallelism. Serial parsing at several hundred MB/s is negligible next to factorization minutes, so defer `rayon` chunking. The spec must cover:
   - Implicit exponents (`1.0-5`, `1.-5`, `.5+3`, `-1.-3`) and Fortran `D` exponents.
   - Strict integer vs. real fields (MSC rejects `1` in a real field).
   - Tabs.
   - Small, large (`*` with paired continuation) and free (comma) field, mixed within one deck.
   - Explicit `+`/`*` continuation markers and blank-field-1 auto-continuation.
   - `$` comments.
   - `INCLUDE`: quoted multi-line paths, resolved relative to the *including* file, Windows separators and case, and cycle detection.
   - `ENDDATA`.
   - `SPCADD`/`MPCADD`.
   - `PARAM` precedence (Case Control overrides Bulk for its subcase).
   - Multiple `SUBCASE`s with different `SPC`/`METHOD`, which forces Steps 5–12 to rerun per subcase. The pipeline must support that rather than assume a single pass.
5. **Coordinate systems.** Grids on the axis of a `CORD2C`, or at the poles of a `CORD2S`, have an undefined displacement frame. Add a guard and fatal error. Test MPC coefficients in `CD` frames.
6. **Equilibration.** $s_i = 1/\sqrt{|K_{ii}| + |\sigma||M_{ii}|}$ is undefined for zero-diagonal (Lagrange or massless with zero K) rows. Port the Python `row_max` fallback, and remember to unscale in FBS.
7. **Symbolic reuse.** Specify that K and M share a precomputed *union* pattern, that $K_\sigma$ only updates values, and that the symbolic analysis is done once per run. With delayed pivots (MUMPS), allow growth beyond the symbolic estimate.
8. **Cancellation.** A faer numeric factorization cannot be interrupted mid-call, so a 10-minute factorization is uncancellable unless you own the supernode loop. Document the granularity. Release the GIL with `py.allow_threads`, check `py.check_signals()` between phases, and remember FastAPI already runs the sync `solve_model` handler in a threadpool.
9. **Diagnostic mode semantics.**
   - `server.py` serves `L_factor`/`D_factor` from `scipy.linalg.ldl`: dense BK with the permutation folded into a non-triangular L. A sparse factor is $P^TLDL^TP$ with a fill-reducing P, which are different matrices. Either keep SciPy for the educational inspector (dense, ≤ 20k DOFs) or expose `(P, L, D)` and update `matrixInspector.js`.
   - The Python dense/ARPACK decision tree (Lanczos only when `nd < ne`, M PD, no V1/V2, `sturm_low == 0`; dense fallback only when `ne ≤ 500`) must be ported exactly, or `solver_used` and mode sets differ on the 12–78-DOF presets.
10. **Zero-copy NumPy.** faer `Mat` may carry a padded column stride, so `into_pyarray` is not zero-copy unless the matrix is contiguous. Allocate outputs as contiguous `Vec<f64>` in column-major order. The `server.py` `.tolist()` JSON path is a separate 10× blow-up that the plan's "zero-copy" wording does not cover.
11. **Acceptance-criterion wording.**
    - "6 zero-energy rigid-body modes ($< 10^{-12}$)" must be *relative* to $\|k_e\|$.
    - "NAFEMS within <1%" must use NAFEMS's own reference meshes and targets. Some FV cases with prescribed coarse meshes deviate more than 1% in commercial codes too.
    - The Phase 2 exit gate "solve in seconds" needs a number and a matrix class (see C5).
12. **The Block size 7 rationale is wrong.** Under shift-invert, rigid-body modes are simply the largest θ. $b=7$ is justified by cluster multiplicity and BLAS-3 efficiency, not by "6 RB + 1 elastic". Make $b$ adaptive (C2).

---

## 4. Revised Decisions & Concrete Plan Patches

### Patch 1: replace "Locked Architectural Decisions" item 2
> **2. Sparse direct solver backends.** The `SparseLdltSolver` trait is split into `SpdFactor` (Cholesky; inertia implied) and `IndefiniteFactor` (threshold-pivoted $LDL^T$ with delayed pivots and *certified* inertia: `inertia() -> Option<Inertia>`, which returns `None` whenever any pivot was perturbed or regularized).
> - **Phase 1 (single shift, σ below the spectrum):** faer supernodal LLT, using a fill-reducing permutation from a node-compressed METIS (Apache-2.0, vendored C) or a Rust geometric ND, passed as `SymmetricOrdering::Custom`.
> - **Phase 2 (interior shifts, multi-shift Sturm):** MUMPS (CeCILL-C) is the **required** `IndefiniteFactor`, with `ICNTL(24)` null-pivot detection and `INFOG(12)` inertia. faer intranode LBLT may be used only where its inertia can be verified.
> - oneMKL PARDISO is optional, x86-64 Windows/Linux only, with pivot perturbation disabled and `iparm(14) > 0 ⇒ UNCERTIFIED`. Panua is bring-your-own-license.

### Patch 2: new Phase 0 tasks (insert before the CI task)
> - [ ] **Backend spike (go/no-go gate):** factor SuiteSparse `audikw_1`, `ldoor`, `inline_1`, `Emilia_923` (diagonal mass), and shifted indefinite variants. Measure nnz(L), factor and FBS(7 RHS) time, and peak RSS for faer-AMD, faer+METIS, faer+geometric ND and MUMPS. Validate inertia against MUMPS. Record the results in the plan. The Phase 1 backend decision depends on them.
> - [ ] **Re-spec the parity harness:** shared `Sol103ResultView` protocol. Split tests into backend-parametrized invariants, Python-only implementation tests, and Rust `fault-injection`-feature tests. Use backward-error tolerances, RB count/classification parity, and principal-angle subspace parity.

### Patch 3: replace §3.1–3.2 (Step 8 semidefinite mass and 9137)
> 1. **Massless subspace.** When null(M) is coordinate-aligned (lumped mass), condense it implicitly inside the shift-invert operator (exact; equivalent to the Python `zero_coord_mask` branch, without forming $G_z$). Otherwise use the full a-set operator with **(a)** range-purified start blocks, **(b)** **Ritz-vector purification** $x_i \leftarrow A_\sigma Q s_i/\theta_i$ before the Rayleigh quotients, **(c)** rank-revealing $M$-orthonormalization with variable block size $b_k \le \min(7, \text{rank})$, and **(d)** acceptance on the mode-relative residual ($\le 10^{-6}$) plus a null(M) energy-contamination check. Regression anchor: `test_c1_lanczos_flywheel…`.
> 2. **9137.** Factor the base shift ($\sigma<0$) with Cholesky. On breakdown, or (in the indefinite backend) on null pivots, generate candidate vectors by regularized inverse iteration. Raise 9137 only if both equilibrated Rayleigh ratios satisfy $\rho_K \le 10^{-11}$ and $\rho_M \le 10^{-12}$. Never decide from pivot magnitude alone. A raw backend error must never surface as an unhandled error. Regression anchors: `test_r1_h2`, `test_r4_c1`.

### Patch 4: replace §3.3 (multi-shift)
> Thick-restart block Lanczos with a bounded basis ($m_{\max}$ from the memory guard), full DGKS two-pass reorthogonalization inside the basis, and external $M$-orthogonalization against locked vectors (streamed sequentially, so they can live in `ScratchStore`).
> - Sturm probes count against a factorization budget, and each must have certified inertia.
> - A missing-root interval triggers a **restart at an interior shift with a fresh block deflated against locked vectors**. Bisection only localizes.
> - Shift placement keeps a relative gap ≥ 1e-5 from all Ritz estimates. Port the Python midpoint and RB-noise `safe_cap` rules verbatim, including the 10×-growth loop with a probe cap.
> - Clusters of multiplicity > b are handled by repeated restart.
> - If the budget is exhausted, report `UNCERTIFIED`, never `VERIFIED`.

### Patch 5: replace the §4 memory table
Add rows for $K_\sigma$, factor workspace, $MQ$, locked eigenvectors (parametrized by $n_d$), Step 7/`SMP1` factors (sequential, never concurrent), the `MCE2` transient, and output copies (see H1).
- Move `MGG` to "dropped after Step 3; $V_M = M_{gg}D_g$ retained (48 MB)".
- Move `KSF`/`MSF` to "in RAM".
- Restate the targets:
  - 1M-DOF shell with ≤ 300 modes: 16 GB.
  - 1M-DOF 3D solid with ≤ 100 modes: 32 GB in-core.
  - 1M-DOF 3D on 16 GB, or > 300 modes: **out of scope until MUMPS OOC or AMLS/ACMS**.
- `MemoryBudgetGuard` uses the exact symbolic nnz(L) plus a pivot-growth headroom factor.

### Patch 6: §4 threading
> EMA uses a precomputed scatter map with a row-owner partition and per-entry summation in element-ID order, so K/M are bitwise identical for any thread count. No thread-local COO.
> Inside `server.py`, BLAS threads are limited with `threadpoolctl` during Rust calls. MKL builds set `OMP_WAIT_POLICY=PASSIVE`.
> Reproducibility contract: bitwise for (binary, thread count, seed); tolerance-level across thread counts and OSes; degenerate subspaces compared by principal angles.

### Patch 7: Step table corrections (§2)
- **Step 4:** replace "$O(1)$" with "$O(c^3)$ per cluster". Use one $T^TKT$ triple product. Warn on RBE3/RBE2 cliques above a threshold. Lagrange is deferred.
- **Step 6:** Production mode refuses OMIT with $n_o \cdot n_a$ over budget. $G_o$ is never formed explicitly for large $n_a$.
- **Step 7:** "one full $K_{ll}$ factorization (same cost as one shift); dropped before Step 8. The EPSILON check alone uses $D^TKD$ without factorization."
- **Step 3:** compute $V_M = M_{gg}D_g$ once and drop `MGG`.
- **Step 1:** add the CORD2C/S axis and pole singularity guard.

### Patch 8: Phase 2/3 exit gates
- **Phase 2:** "Certified multi-shift Sturm on a ≥ 250k-DOF **3D solid** stiffness (SuiteSparse or a synthetic HEX8 mesh), with interior shifts placed between known eigenvalues, a forced cluster of multiplicity 12, and peak RSS within 10% of the symbolic estimate."
- **Phase 3:** NAFEMS targets on the reference meshes. `K6ROT` and drilling policy documented. HRZ lumping for quadratic solids. Hourglass-free CHEXA8.

### Patch 9: workspace and packaging
- 6 crates (drop `nastran-ffi` and `nalgebra`; `sol103` does not depend on `bdf`).
- Index types: assembled matrices `u32`, factors `usize`.
- Pin `faer` with an exact version.
- HDF5 is written via `h5py` on the Python side.
- MKL feature limited to Windows/Linux x86-64.
- Windows MSVC CI is built natively (no zigbuild).
- Add a license-audit CI step (`cargo-deny` with an allowlist: MIT, Apache-2.0, BSD-2/3, CeCILL-C flagged for review).
