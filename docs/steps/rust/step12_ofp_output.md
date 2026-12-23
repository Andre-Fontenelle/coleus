# Step 12: Output File Processing (`OFP`), Multi-Format Exporters & 3D Binary Streams (Rust)

**NASTRAN DMAP Module:** `OFP` (Output File Processor)  
**Deliverables:** `.f06` text report (`GPST`, `GPWG`, `RBMG`, `LAMA`, `OUGV1`, `MEFFMASS`), MSC-style 32-bit `.op2` (`LAMA`, `OUGV1`, `OQG1`), memory-mappable `.npy` directory, flat self-describing binary container (`NRS103FB`), Python-side HDF5 (`coleus/io.py`), and packed little-endian 3D visualization streams (`NRVM` mesh + `f32` mode displacements)  
**Rust Implementation:**  
- `.f06` summary & full streaming writer: [`ofp.rs`](../../../rust/crates/nastran-sol103/src/ofp.rs), [`output::write_f06`](../../../rust/crates/nastran-sol103/src/output/mod.rs)  
- `.op2`, `.npy`, and `NRS103FB` writers: [`output/op2.rs`](../../../rust/crates/nastran-sol103/src/output/op2.rs), [`output/npy.rs`](../../../rust/crates/nastran-sol103/src/output/npy.rs), [`output/flatbin.rs`](../../../rust/crates/nastran-sol103/src/output/flatbin.rs)  
- 3D binary visualization packer: [`viz.rs`](../../../rust/crates/nastran-sol103/src/viz.rs)  
- Python HDF5 / readers & PyO3 bindings: [`coleus/io.py`](../../../python/coleus/io.py), [`nastran-py/src/lib.rs`](../../../rust/crates/nastran-py/src/lib.rs)  
**Python Reference Version:** [Step 12 (Python)](../python/step12_ofp_output.md)

---

## 1. What Happens in This Step (and Why)

Commercial FEA post-processing demands far more than an in-memory text summary: large 1M-DOF results cannot pass through JSON `.tolist()` serialization, downstream NASTRAN tools expect standard `.op2`/`.f06` files, scientific Python workflows want zero-copy memory-mapped double-precision arrays, and interactive 3D viewers need compact `float32` GPU-ready buffers.

Step 12 assembles the self-contained `Sol103Result` (including `OutputGeometry` built via `viz::build_output_geometry`, so writers never need the input `Model` again!) and provides a suite of streaming, zero-copy Rust writers:

1. **In-Memory `.f06` Summary & Full `.f06` Streaming Writer (`ofp.rs` & `output::write_f06`)**:
   - Formats the complete engineering header (DOF set pipeline `g -> n -> f -> a -> l`, Step 8 solver & Sturm certification, max $M$-orthogonality error & residual, `GPST`, `GPWG` unless `GRDPNT=-1`, `RBMG`, unclipped `LAMA` eigenvalue table with `[RB]`/`[NEG EIG]` tags, and `MEFFMASS` totals).
   - Automatically suppresses the verbose in-memory eigenvector table for large models (`n_modes <= 20 && model.grids.len() <= 50`) so `result.f06_text` stays lightweight (printing both `GRID` (`G`) and `SPOINT` (`S`) rows when enabled), formats small GPWG masses accurately without losing significant digits, emits `NOTICE` lines for requested Case Control tables (`SPCFORCES`, `ELFORCE`, `STRESS`) pointing to the binary/`.op2` outputs, and lets `output::write_f06` stream the complete `R E A L   E I G E N V E C T O R S` table directly to disk through a 64 KiB `BufWriter`.
2. **MSC-Style 32-bit `.op2` Writer (`output/op2.rs`)**:
   - Writes Fortran-unformatted little-endian binary records (`[nbytes: i32][payload][nbytes: i32]`) readable directly by `pyNastran` and NASTRAN post-processors: `LAMA` (one per subcase), `OUGV1` (`TCODE = 7`, `GRID` + `SPOINT` in `CD` frames), and `OQG1` (`TCODE = 3`, modal SPC reactions), supporting multiple subcases in one file (`write_op2_subcases`).
3. **Zero-Copy `.npy` Directory & Flat Binary Container (`NRS103FB`) (`output/mod.rs`, `npy.rs`, `flatbin.rs`)**:
   - Both writers share a single canonical array list (`result_arrays(res)` — 22 named arrays) that **borrows** `phi_g_col_major` and `q_g_col_major` directly (`ArrayData::F64(&[f64])`) and writes them in native **Fortran column-major order** without ever transposing or duplicating those multi-hundred-MB buffers!
   - Element forces (`OEF1`) and stresses (`OES1`) are flattened deterministically (sorted by ascending `eid`) into CSR-like triples `(eids, offsets, values)`.
4. **Python-Side HDF5 (`coleus.io.write_hdf5`)**:
   - Deliberately kept in Python (`h5py`) so the core Rust `abi3` wheel never links `libhdf5` and remains pure-Rust + vendored METIS.
5. **Packed 3D Visualization Buffers (`viz.rs`)**:
   - `build_output_geometry` extracts 1D element/RBE lines, shell triangles, and **only exterior solid faces** (faces shared by two adjacent solids cancel out, avoiding millions of hidden interior triangles!).
   - `pack_mesh` (`NRVM` header + `f32` Basic positions + `u32` line/triangle indices) and `pack_mode_f32` (applying $T_{cd}$ per grid to map `CD`-frame translations into Basic `f32[3 * n_grids]`) feed Three.js directly as typed arrays with zero JSON overhead.

---

## 2. How Each Exporter Works in Rust

### 2.1 Transparent `.f06` `LAMA` Formatting & Streaming Full Eigenvectors

Raw eigenvalues are never overwritten to `0.0` for rigid-body modes — they are printed alongside explicit `[RB]` or `[NEG EIG]` tags so every mode remains auditable:

```rust
// rust/crates/nastran-sol103/src/ofp.rs
for i in 0..res.n_modes {
    let tag = if res.is_negative_eig[i] {
        "  [NEG EIG]"
    } else if res.is_rigid_body[i] {
        "  [RB]"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "  {:4}      {:4}     {:16.6E}    {:16.6E}    {:16.6E}    {:16.6E}    {:16.6E}{tag}",
        i + 1, res.extraction_order[i], res.eigenvalues[i],
        res.radians[i], res.frequencies_hz[i], res.gen_mass[i], res.gen_stiff[i],
    );
}
```

When writing to disk (`output::write_f06`), warnings are emitted first, followed by `f06_text`, and if the summary omitted eigenvectors (because the model exceeded 20 modes or 50 grids), every mode's `GRID` (`G`) and `SPOINT` (`S`) rows are streamed directly from `phi_g_col_major` in `CD` coordinates.

### 2.2 Borrowing `phi_g`/`q_g` Without Duplication (`result_arrays` for `.npy` & `NRS103FB`)

```rust
// rust/crates/nastran-sol103/src/output/mod.rs
pub enum ArrayData<'a> {
    F64(&'a [f64]),
    F64Owned(Vec<f64>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    Bool(&'a [bool]),
}
// ...
arr("phi_g", vec![ng, nm], true, ArrayData::F64(&res.phi_g_col_major)),
arr("q_g",   vec![ng, nm], true, ArrayData::F64(&res.q_g_col_major)),
```

- **`npy.rs`** constructs 64-byte-aligned `.npy` v1.0 headers (`'fortran_order': True` for `phi_g`/`q_g`) and streams raw little-endian payloads in 64 KiB chunks.
- **`flatbin.rs`** writes a compact single file (`magic = b"NRS103FB"`, `version = 1`, `n_arrays`, `n_arrays x 64-byte` directory entries with absolute 8-byte-aligned byte offsets, followed by zero-padded payloads) so `coleus.io.read_flat_binary` maps every array directly via `np.memmap`.

### 2.3 Multi-Subcase `.op2` Tables (`LAMA`, `OUGV1`, `OQG1`)

```rust
// rust/crates/nastran-sol103/src/output/op2.rs
pub fn write_op2<W: Write>(results: &[(u32, &Sol103Result)], date: Op2Date, w: W) -> io::Result<()> {
    let mut op2 = Op2 { w: io::BufWriter::with_capacity(1 << 16, w), date };
    op2.file_header()?;
    for &(sc, res) in results {
        write_lama(&mut op2, sc, res)?;
    }
    if results.iter().any(|(_, r)| r.n_modes > 0) {
        write_vector_table(&mut op2, "OUGV1", 7, results, |r| &r.phi_g_col_major)?;
        write_vector_table(&mut op2, "OQG1", 3, results, |r| &r.q_g_col_major)?;
    }
    op2.mark(0)?;
    op2.w.flush()
}
```

Inside `write_vector_table`, `GRID` entries write `device_code = id * 10 + 2`, `grid_type = 1`, and 6 `f32` components (`T1..R3`), while `SPOINT` entries write `grid_type = 2`, 1 `f32` value, and 20 zero padding bytes (`NUMWDE = 8` words per entry).

### 2.4 Exterior-Skin Solid Extraction & `CD -> Basic` Mode Packing (`viz.rs`)

```rust
// rust/crates/nastran-sol103/src/viz.rs
// Count each solid face by its sorted corner set; faces seen once are exterior!
for e in &model.csolids {
    let Some(nodes) = map_all(&e.nodes) else { continue };
    for f in solid_faces(e.kind) {
        let poly: Vec<u32> = f.iter().map(|&k| nodes[k]).collect();
        let mut key = poly.clone();
        key.sort_unstable();
        let entry = faces.entry(key.clone()).or_insert_with(|| { order.push(key); (0, poly) });
        entry.0 += 1;
    }
}
for key in &order {
    let (count, poly) = &faces[key];
    if *count == 1 { push_polygon(&mut tris, poly); }
}
```

When serving a mode to the 3D viewer, `mode_translations_basic` transforms each grid's `CD`-frame `[T1, T2, T3]` into Basic via `T_cd * u_cd` and packs `f32[3 * n_nodes]` directly into bytes (`res.mode_bytes(mode)`), keeping all GIL-released PyO3 export calls fast and memory-safe.

---

## 3. Edge Cases & How the Rust Solver Handles Them

| Edge Case | What Could Go Wrong | How Rust Step 12 Handles It |
| :--- | :--- | :--- |
| **Non-ASCII characters in BDF `TITLE` or `LABEL`** | Corrupts fixed-width 128-byte ASCII headers in `.op2` Table-3 records. | `fixed_ascii::<N>` sanitizes any non-ASCII or control byte to `?` and right-pads with ASCII spaces. |
| **Subcase with 0 modes in a multi-subcase `.op2`** | Writing empty `OUGV1`/`OQG1` table headers with zero records confuses some `.op2` readers. | Always writes `LAMA` per subcase, and writes `OUGV1`/`OQG1` only when `results.iter().any(\|(_, r)\| r.n_modes > 0)`. |
| **Large model `.f06` text in memory (1M DOFs × 100 modes)** | Building a multi-gigabyte in-memory `f06_text: String` blows up RAM even if the caller only wants NumPy or `.op2`! | `format_f06_output` embeds eigenvectors in `f06_text` only for small models (`n_modes <= 20 && grids <= 50`); full eigenvectors are streamed lazily to disk when `write_f06` is called. |
| **Duplicating `phi_g`/`q_g` during `.npy` / flat binary export** | Transposing column-major `phi_g` to C-order allocates a second 800 MB buffer during export. | Writes native Fortran column-major order (`'fortran_order': True` in `.npy`, `fortran = 1` in `NRS103FB`) by borrowing `&res.phi_g_col_major` directly. |
| **Rotated `CD` grids in 3D visualization** | Plotting `CD`-frame `[T1, T2, T3]` directly onto Basic coordinates twists the animated mode shape on cylindrical/spherical models! | `mode_translations_basic` multiplies every grid's `[T1, T2, T3]` by `grid_t_cd[i]` before packing `mode_bytes`. |
| **Quadratic solids (`CHEXA20`/`CPENTA15`/`CTETRA10`) in 3D mesh display** | Interior faces create millions of wasted triangles and obscure rendering. | `build_output_geometry` extracts only corner-node faces seen **once** (`count == 1`), yielding a clean exterior skin. |
| **Single-precision `.op2` vs. double-precision needs** | Users expecting `float64` or element stresses (`OES1`) in `.op2` would be surprised. | Follows NASTRAN's default 32-bit `PARAM,POST,-1` (`LAMA`, `OUGV1`, `OQG1`) and documents `.npy`, `NRS103FB`, and HDF5 (`coleus.io.write_hdf5`) for full `float64` and `OEF1`/`OES1` recovery. |

---

**Navigation:** [← Step 11: Secondary Data Recovery (SDR2)](./step11_sdr2_forces_and_meffmass.md) | [Back to Overview (`NASTRAN_SOL103_REVIEW.md`)](../../NASTRAN_SOL103_REVIEW.md) | [Python Reference](../python/step12_ofp_output.md)
