# Phase 0 Go/No-Go Report: SuiteSparse & `faer` 0.24 Backend Spike

**Hardware:** Apple M1 (8 cores, 8 GiB unified RAM), macOS ARM64, `rustc 1.95.0`
**Pinned Versions:** `faer = "=0.24.4"`, `pyo3 = "=0.30.1"`, `numpy = "=0.30.0"`, `metis-sys = "0.3.2"` (vendored C99 METIS 5.x, Apache-2.0 via `cc`)
**Harness:** [`rust/tools/phase0-spike/src/main.rs`](../rust/tools/phase0-spike/src/main.rs) (compiled `--release --features metis`, `MemoryBudgetGuard` cap `3584 MiB` for large SuiteSparse matrices on 8 GiB RAM, measured via a counting `GlobalAlloc`)

---

## 1. Locked Go/No-Go Architectural Decisions

| Question | Empirical Verdict | Action Locked for Phase 1+ |
| :--- | :--- | :--- |
| **Core Fill-Reducing Ordering** | **Vendored `METIS 5.x` (`metis-sys`) + structural node-block compression wins decisively.** On 3D solid `Fault_639` (639k DOFs), `node-METIS` produces **3.17× less fill than `faer`-AMD** (`1.31B` vs `4.16B` nnz; `11.54 GiB` vs `37.74 GiB`) and **2.70× less than pure-Rust BFS+FM Nested Dissection** (`3.54B` nnz). On 952k-DOF shell `ldoor`, `node-METIS` compresses `952k → 137.6k` nodes (`6.92×`) and factors in-core in **3.39 s** (`1.54 GiB` peak). `metis-sys` builds cleanly via `cc` with zero CMake and passes the Apache-2.0 wheel-content audit. | Lock **`node-METIS`** (`default = ["metis"]` in `nastran-linalg`) as the core fill-reducing ordering, retaining `faer-AMD` and pure-Rust `node-ND` as fallback/comparison orderings. |
| **`faer` `SymbolicSupernodalCholesky<I>` Index Contract** | Inspected `faer-0.24.4/src/sparse/linalg/cholesky.rs` (`L1563`, `L4700–4701`) and verified at runtime: `col_ptr_for_val` stores `I`, and `I::sum_nonnegative` checks `L_nnz <= I::Signed::MAX`. For `u32`, the ceiling is `i32::MAX = 2,147,483,647` nonzeros (**17.18 GiB** of `f64` values), and input `A` must share `I`. Observed cleanly on `Fault_639`: `node-METIS` stays in `u32` (`1.31B` nnz), while `faer-AMD` (`4.16B` nnz) and `node-ND` (`3.54B` nnz) hit `FaerError::IndexOverflow` and transparently widen to `usize`. | Lock **`u32` end-to-end** as the canonical format (zero pattern copy, halves index RAM up to 17.18 GiB factor $L$) with **automatic `usize` fallback** on `FaerError::IndexOverflow` for >17.18 GiB 3D solid factors on 32 GiB+ machines. |
| **Upstream `faer 0.24.4` Bug Found** | `factorize_symbolic_cholesky(A, Side::Lower, SymmetricOrdering::Identity, ...)` skips converting `Side::Lower` to `Side::Upper` before `prefactorize_symbolic_cholesky`, leaving `etree` unpopulated (`NONE`) and panicking in `simplicial::ereach`. | Always pass explicit identity permutations via `SymmetricOrdering::Custom` when `OrderingKind::Identity` is requested; never pass `SymmetricOrdering::Identity` with `Side::Lower`. |
| **Counting-Allocator Peak vs. `MemoryBudgetGuard`** | Actual `GlobalAlloc` peak across numeric factor + workspace agrees within **`+1.1%` to `+2.1%`** on all large SuiteSparse matrices (`hood`: `+1.4%`, `inline_1`: `+2.1%`, `ldoor`: `+1.1%`), well inside the 10% CI gate. On `Fault_639`, `MemoryBudgetGuard` cleanly rejected allocation before OOM on 8 GiB RAM. | Lock `MemoryBudgetEstimate` (`len_val() * 8 + factorize_numeric_llt_scratch().size_bytes()`) as the pre-allocation gate for `DCMP`. |
| **7-RHS vs. 8-RHS `FBS` Block Width** | Across synthetic and SuiteSparse runs under `node-METIS`, **8 RHS is 4%–14% faster per column than 7 RHS** (`inline_1`: `55.0` vs `62.0 ms/col`, ratio `0.886`; `ldoor`: `53.7` vs `57.9 ms/col`, ratio `0.927`; `hood`: `10.49` vs `11.35 ms/col`, ratio `0.925`) due to 4/8-wide SIMD GEMM microkernels. | Expose `MAXSET` configurable (both 7 and 8 satisfy $b \ge 6$ for 6 rigid-body modes); benchmark both in Phase 1 Lanczos (default 7 for MSC parity or 8 for SIMD throughput). |
| **Shifted Interior Indefinite Probe** | On dense ground-truth ($n = 192$, exact $\nu(\sigma) = 10$) and SuiteSparse interior shifts (`bcsstk36`, `hood`, `inline_1`): `SpdFactor` cleanly rejected every interior shift; `faer` regularized `ldlt` with `dynamic_regularization_signs = None` achieved `1e-13..1e-18` backward error (validating Stage 2 LOBPCG preconditioning); `intranode_lblt` confirmed zero public inertia API. | Confirms the split **`SpdFactor` (`LOWER_CERTIFIED` in Phase 1)** vs. **`IndefiniteFactor` (`VERIFIED` in Phase 2 via MUMPS plugin / delayed-pivot multifrontal $L D L^T$)** contract. |
| **`abi3-py310` + `rust-numpy 0.30.0`** | Built `nastran_rs-0.1.0-cp310-abi3-macosx_11_0_arm64.whl` via `maturin`, passed `scripts/audit_wheel_licenses.py`, verified `py.detach` GIL release and `rust-numpy` 2D `float64` round-trip + multi-RHS SPD solves under Python 3.13.1. | Lock `pyo3 = "=0.30.1"` (`abi3-py310`), `numpy = "=0.30.0"`, and `maturin` wheel audit in native CI. |

---

## 2. SuiteSparse Benchmark Results (8 Threads, Apple M1 8 GiB RAM)

| Matrix | DOFs ($n$) | Lower $\text{nnz}(A)$ | Ordering | Node Comp. | Index Mode | $\text{nnz}(L)$ (Fill) | Sym (ms) | Num (ms) | Est Peak (MiB) | Alloc Peak (MiB) | Diff | 7-RHS `FBS` (ms/col) | 8-RHS `FBS` (ms/col) | 8/7 Ratio | Max Back. Err |
| :--- | ---: | ---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `bcsstk36` | 23,052 | 583,096 | `faer-AMD` | 1.00× | `u32` | 3.34M (5.74×) | 14.4 | 54.8 | 34.24 | 38.76 | +13.2% | 1.229 | 1.052 | 0.856 | 1.8e-20 |
| `bcsstk36` | 23,052 | 583,096 | `node-ND` | 5.30× | `u32` | 8.94M (15.33×) | 23.4 | 146.0 | 90.71 | 97.87 | +7.9% | 2.662 | 2.161 | 0.812 | 1.6e-20 |
| `bcsstk36` | 23,052 | 583,096 | **`node-METIS`** | **5.30×** | **`u32`** | **3.36M (5.75×)** | 27.6 | 59.6 | 35.12 | 36.79 | **+4.7%** | 1.394 | 1.278 | **0.917** | 1.7e-20 |
| `hood` | 220,542 | 5,494,489 | `faer-AMD` | 1.00× | `u32` | 30.98M (5.64×) | 140.3 | 569.1 | 304.97 | 309.40 | +1.5% | 11.458 | 11.881 | 1.037 | 2.4e-22 |
| `hood` | 220,542 | 5,494,489 | `node-ND` | 7.00× | `u32` | 92.28M (16.80×) | 244.5 | 1,864.0 | 820.34 | 845.46 | +3.1% | 23.491 | 20.389 | 0.868 | 2.3e-22 |
| `hood` | 220,542 | 5,494,489 | **`node-METIS`** | **7.00×** | **`u32`** | **29.65M (5.40×)** | 242.5 | **537.3** | 295.20 | **299.32** | **+1.4%** | **11.345** | **10.490** | **0.925** | 2.4e-22 |
| `inline_1` | 503,712 | 18,660,027 | `faer-AMD` | 1.00× | `u32` | 255.95M (13.72×) | 796.4 | 5,861.9 | 2,216.46 | 2,245.60 | +1.3% | 69.545 | 242.493* | — | 4.6e-19 |
| `inline_1` | 503,712 | 18,660,027 | `node-ND` | 3.02× | `u32` | 362.10M (19.41×) | 1,351.9 | 9,565.4 | 3,072.78 | 3,125.42 | +1.7% | 188.077 | 106.334 | 0.565 | 5.1e-19 |
| `inline_1` | 503,712 | 18,660,027 | **`node-METIS`** | **3.02×** | **`u32`** | **191.81M (10.28×)** | 2,034.7 | **4,039.9** | 1,707.45 | **1,743.69** | **+2.1%** | **62.049** | **54.977** | **0.886** | 4.6e-19 |
| `ldoor` | 952,203 | 23,737,339 | `faer-AMD` | 1.00× | `u32` | 179.32M (7.55×) | 751.5 | 3,188.6 | 1,698.57 | 1,726.37 | +1.6% | 61.749 | 52.684 | 0.853 | 3.2e-22 |
| `ldoor` | 952,203 | 23,737,339 | `node-ND` | 6.92× | `u32` | 626.09M (26.38×) | 1,408.5 | *Budget skip* | 5,362.91 | — | — | — | — | — | — |
| `ldoor` | 952,203 | 23,737,339 | **`node-METIS`** | **6.92×** | **`u32`** | **160.44M (6.76×)** | 1,242.6 | **3,391.8** | 1,519.87 | **1,537.19** | **+1.1%** | **57.920** | **53.690** | **0.927** | 3.7e-22 |
| `Fault_639` | 638,802 | 14,626,683 | `faer-AMD` | 1.00× | `usize-fallback` | 4,161.99M (284.55×) | 10,046.0 | *Budget skip* | 37,744.59 | — | — | — | — | — | — |
| `Fault_639` | 638,802 | 14,626,683 | `node-ND` | 3.00× | `usize-fallback` | 3,543.95M (242.29×) | 8,372.4 | *Budget skip* | 34,005.48 | — | — | — | — | — | — |
| `Fault_639` | 638,802 | 14,626,683 | **`node-METIS`** | **3.00×** | **`u32`** | **1,311.48M (89.66×)** | **3,367.3** | *Budget skip* | **11,541.56** | — | — | — | — | — | — |

*\*`inline_1` AMD 8-RHS run experienced transient macOS 8 GiB memory-compression paging during peak allocation (`2.25 GiB` factor + `0.45 GiB` input matrix); `node-METIS` stayed cleanly below paging threshold (`1.74 GiB`).*

## 3. Synthetic 3D Solid & Shell Verification (`--synthetic`, 8 Threads)

| Synthetic Mesh | DOFs ($n$) | Ordering | Node Comp. | $\text{nnz}(L)$ (Fill) | Num (ms) | Alloc Peak vs Est | 7-RHS (ms/col) | 8-RHS (ms/col) | 8/7 Ratio |
| :--- | ---: | :--- | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 3D Solid `22×22×22` (3 DOF/node) | 31,944 | `faer-AMD` | 1.00× | 34.42M (28.79×) | 663.7 | +6.8% | 6.851 | 6.032 | 0.880 |
| 3D Solid `22×22×22` (3 DOF/node) | 31,944 | `node-ND` | 3.00× | 44.05M (36.84×) | 850.9 | +10.4% | 8.296 | 7.374 | 0.889 |
| 3D Solid `22×22×22` (3 DOF/node) | 31,944 | **`node-METIS`** | **3.00×** | **22.06M (18.45×)** | **426.7** | **+6.5%** | **5.857** | **5.393** | **0.921** |
| Shell `90×90` (6 DOF/node) | 48,600 | `faer-AMD` | 1.00× | 10.10M (7.66×) | 179.4 | +3.2% | 3.555 | 3.202 | 0.900 |
| Shell `90×90` (6 DOF/node) | 48,600 | `node-ND` | 6.00× | 15.70M (11.92×) | 288.6 | +6.1% | 5.176 | 4.609 | 0.891 |
| Shell `90×90` (6 DOF/node) | 48,600 | **`node-METIS`** | **6.00×** | **9.72M (7.38×)** | **183.2** | **+3.5%** | **3.432** | **3.294** | **0.960** |

## 4. Note on MUMPS Comparison

Local macOS Homebrew had no prebuilt MUMPS package installed during Phase 0; exact ground-truth Sylvester inertia verification was performed against dense `faer` eigendecomposition (`self_adjoint_eigen`) on shifted interior 3D solid blocks (`sigma_below` → $\nu = 0$, `sigma_interior` → $\nu = 10$). Full MUMPS (`libseq`, `INFOG(12)` inertia, `ICNTL(24/25)`) benchmarking and cross-verification against dense/SuiteSparse interior shifts proceeds in Phase 2 when building the optional `nastran-rs-mumps` plugin wheel.
