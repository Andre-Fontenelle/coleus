//! Result writers: `.f06` (OFP text), NPY (one `.npy` per array), a flat self-describing
//! binary container, and MSC-style 32-bit `.op2` (`LAMA` + `OUGV1` + `OQG1`).
//!
//! HDF5 is deliberately not written here: it is produced on the Python side via `h5py`
//! (see `python/coleus/io.py`) so the core wheel never links libhdf5.

pub mod flatbin;
pub mod npy;
pub mod op2;

use std::io::{self, Write};

use crate::Sol103Result;

/// Element dtype of a named result array.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum DType {
    F64,
    U32,
    I64,
    Bool,
}

impl DType {
    pub const fn itemsize(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::U32 => 4,
            Self::Bool => 1,
        }
    }

    /// NumPy `descr` string.
    pub const fn npy_descr(self) -> &'static str {
        match self {
            Self::F64 => "<f8",
            Self::U32 => "<u4",
            Self::I64 => "<i8",
            Self::Bool => "|b1",
        }
    }

    /// Numeric code used by the flat binary container.
    pub const fn code(self) -> u32 {
        match self {
            Self::F64 => 1,
            Self::U32 => 2,
            Self::I64 => 3,
            Self::Bool => 4,
        }
    }
}

/// Borrowed or owned array payload (borrowed for the large `phi_g` / `q_g` buffers so
/// writing never duplicates them).
#[derive(Debug)]
pub enum ArrayData<'a> {
    F64(&'a [f64]),
    F64Owned(Vec<f64>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    Bool(&'a [bool]),
}

impl ArrayData<'_> {
    pub fn dtype(&self) -> DType {
        match self {
            Self::F64(_) | Self::F64Owned(_) => DType::F64,
            Self::U32(_) => DType::U32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F64Owned(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype().itemsize()
    }

    /// Stream the raw little-endian payload into `w` (buffered in 64 KiB chunks).
    pub fn write_le<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
        macro_rules! chunked {
            ($it:expr) => {{
                for bytes in $it {
                    buf.extend_from_slice(&bytes);
                    if buf.len() >= 64 * 1024 - 8 {
                        w.write_all(&buf)?;
                        buf.clear();
                    }
                }
            }};
        }
        match self {
            Self::F64(v) => chunked!(v.iter().map(|x| x.to_le_bytes())),
            Self::F64Owned(v) => chunked!(v.iter().map(|x| x.to_le_bytes())),
            Self::U32(v) => chunked!(v.iter().map(|x| x.to_le_bytes())),
            Self::I64(v) => chunked!(v.iter().map(|x| x.to_le_bytes())),
            Self::Bool(v) => chunked!(v.iter().map(|&x| [x as u8])),
        }
        w.write_all(&buf)
    }
}

/// One named result array with its logical shape.
#[derive(Debug)]
pub struct NamedArray<'a> {
    pub name: &'static str,
    pub shape: Vec<usize>,
    /// True when `data` is stored column-major (Fortran order).
    pub fortran_order: bool,
    pub data: ArrayData<'a>,
}

fn arr<'a>(name: &'static str, shape: Vec<usize>, fortran_order: bool, data: ArrayData<'a>) -> NamedArray<'a> {
    debug_assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
    NamedArray { name, shape, fortran_order, data }
}

/// Flatten an `eid -> col-major (rows, n_modes)` table into `(eids, offsets, values)` with
/// element IDs ascending; element `k` owns `values[offsets[k]..offsets[k + 1]]`.
fn flatten_element_table(
    table: &std::collections::HashMap<u32, Vec<f64>>,
) -> (Vec<u32>, Vec<i64>, Vec<f64>) {
    let mut eids: Vec<u32> = table.keys().copied().collect();
    eids.sort_unstable();
    let mut offsets = Vec::with_capacity(eids.len() + 1);
    let mut values = Vec::with_capacity(table.values().map(Vec::len).sum());
    offsets.push(0i64);
    for eid in &eids {
        values.extend_from_slice(&table[eid]);
        offsets.push(values.len() as i64);
    }
    (eids, offsets, values)
}

/// The canonical set of arrays exported by the NPY and flat-binary writers.
///
/// Mode-shape matrices (`phi_g`, `q_g`) are `(n_g_dofs, n_modes)` in Fortran order (the
/// solver's native column-major buffer, written without a transpose copy).
pub fn result_arrays(res: &Sol103Result) -> Vec<NamedArray<'_>> {
    let nm = res.n_modes;
    let ng = res.n_g_dofs;
    let geo = &res.geometry;
    let mut g_map = Vec::with_capacity(res.g_dof_map.len() * 3);
    for &(id, comp, sp) in &res.g_dof_map {
        g_map.extend_from_slice(&[id as i64, comp as i64, sp as i64]);
    }
    let mut xyz = Vec::with_capacity(geo.grid_xyz_basic.len() * 3);
    for p in &geo.grid_xyz_basic {
        xyz.extend_from_slice(p);
    }
    let (oef_eids, oef_off, oef_val) = flatten_element_table(&res.element_forces);
    let (oes_eids, oes_off, oes_val) = flatten_element_table(&res.element_stresses);
    vec![
        arr("eigenvalues", vec![nm], false, ArrayData::F64(&res.eigenvalues)),
        arr("radians", vec![nm], false, ArrayData::F64(&res.radians)),
        arr("frequencies_hz", vec![nm], false, ArrayData::F64(&res.frequencies_hz)),
        arr(
            "extraction_order",
            vec![nm],
            false,
            ArrayData::I64(res.extraction_order.iter().map(|&v| v as i64).collect()),
        ),
        arr("gen_mass", vec![nm], false, ArrayData::F64(&res.gen_mass)),
        arr("gen_stiff", vec![nm], false, ArrayData::F64(&res.gen_stiff)),
        arr("residuals", vec![nm], false, ArrayData::F64(&res.residuals)),
        arr("is_rigid_body", vec![nm], false, ArrayData::Bool(&res.is_rigid_body)),
        arr("is_negative_eig", vec![nm], false, ArrayData::Bool(&res.is_negative_eig)),
        arr("phi_g", vec![ng, nm], true, ArrayData::F64(&res.phi_g_col_major)),
        arr("q_g", vec![ng, nm], true, ArrayData::F64(&res.q_g_col_major)),
        arr("g_dof_map", vec![res.g_dof_map.len(), 3], false, ArrayData::I64(g_map)),
        arr("participation", vec![nm, 6], false, ArrayData::F64(&res.participation_row_major)),
        arr("effective_mass", vec![nm, 6], false, ArrayData::F64(&res.effective_mass_row_major)),
        arr("grid_ids", vec![geo.grid_ids.len()], false, ArrayData::U32(geo.grid_ids.clone())),
        arr("grid_xyz_basic", vec![geo.grid_xyz_basic.len(), 3], false, ArrayData::F64Owned(xyz)),
        arr("oef_eids", vec![oef_eids.len()], false, ArrayData::U32(oef_eids)),
        arr("oef_offsets", vec![oef_off.len()], false, ArrayData::I64(oef_off)),
        arr("oef_values", vec![oef_val.len()], false, ArrayData::F64Owned(oef_val)),
        arr("oes_eids", vec![oes_eids.len()], false, ArrayData::U32(oes_eids)),
        arr("oes_offsets", vec![oes_off.len()], false, ArrayData::I64(oes_off)),
        arr("oes_values", vec![oes_val.len()], false, ArrayData::F64Owned(oes_val)),
    ]
}

/// Write the `.f06` report: the Step 12 OFP summary followed by the complete
/// `R E A L   E I G E N V E C T O R` table for every mode and grid/SPOINT (unless the
/// summary already printed it, which OFP does for small models). Components are
/// in each grid's output (`CD`) frame, as NASTRAN prints them.
pub fn write_f06<W: Write>(res: &Sol103Result, w: &mut W) -> io::Result<()> {
    let mut w = io::BufWriter::with_capacity(1 << 16, w);
    for msg in &res.warnings {
        writeln!(w, " *** USER WARNING MESSAGE: {msg}")?;
    }
    w.write_all(res.f06_text.as_bytes())?;
    // Small models already carry the eigenvector table in the OFP summary.
    if res.n_modes == 0 || res.f06_text.contains("R E A L   E I G E N V E C T O R S") {
        return w.flush();
    }
    writeln!(w, "\n{}", "=".repeat(98))?;
    writeln!(w, "                                  R E A L   E I G E N V E C T O R S   (OUGV1, all points)")?;
    let ng = res.n_g_dofs;
    for m in 0..res.n_modes {
        writeln!(
            w,
            "\n      EIGENVALUE = {:13.6E}\n          CYCLES = {:13.6E}         R E A L   E I G E N V E C T O R   N O . {:>10}",
            res.eigenvalues[m],
            res.frequencies_hz[m],
            m + 1
        )?;
        writeln!(
            w,
            "\n      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3"
        )?;
        let col = &res.phi_g_col_major[m * ng..(m + 1) * ng];
        let mut r = 0usize;
        while r < ng {
            let (id, _, is_sp) = res.g_dof_map[r];
            if is_sp {
                writeln!(w, "  {id:>12}      S   {:15.6E}", col[r])?;
                r += 1;
            } else {
                write!(w, "  {id:>12}      G   ")?;
                for c in 0..6 {
                    write!(w, "{:15.6E}", col[r + c])?;
                }
                writeln!(w)?;
                r += 6;
            }
        }
    }
    w.flush()
}
