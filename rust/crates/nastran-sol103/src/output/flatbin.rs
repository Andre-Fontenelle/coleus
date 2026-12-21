//! Flat, self-describing little-endian binary container for a solved result.
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! offset 0   magic      [u8; 8]  = b"NRS103FB"
//!        8   version    u32      = 1
//!       12   n_arrays   u32
//!       16   directory  n_arrays x 64-byte entries:
//!              name       [u8; 32]  ASCII, NUL-padded
//!              dtype      u32       1=f64 2=u32 3=i64 4=bool(u8)
//!              ndim       u32       1 or 2
//!              fortran    u32       1 = column-major (phi_g, q_g)
//!              _reserved  u32
//!              dim0, dim1 u32, u32  (dim1 = 1 for 1-D)
//!              offset     u64       absolute byte offset of the payload (8-byte aligned)
//!   payloads, each padded with zeros to an 8-byte boundary
//! ```
//!
//! The same arrays as the NPY writer ([`super::result_arrays`]); a NumPy reader is
//! `nastran_io.read_flat_binary`.

use std::io::{self, Write};

use super::result_arrays;
use crate::Sol103Result;

pub const MAGIC: &[u8; 8] = b"NRS103FB";
pub const VERSION: u32 = 1;
const ENTRY_BYTES: usize = 64;

fn align8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

/// Write the flat binary container for `res` to `w`.
pub fn write_flat_binary<W: Write>(res: &Sol103Result, w: &mut W) -> io::Result<()> {
    let arrays = result_arrays(res);
    let mut header = Vec::with_capacity(16 + arrays.len() * ENTRY_BYTES);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(arrays.len() as u32).to_le_bytes());
    let mut offset = align8(16 + arrays.len() * ENTRY_BYTES);
    for a in &arrays {
        let mut name = [0u8; 32];
        let nb = a.name.as_bytes();
        name[..nb.len().min(31)].copy_from_slice(&nb[..nb.len().min(31)]);
        header.extend_from_slice(&name);
        let dims = (a.shape[0] as u32, a.shape.get(1).copied().unwrap_or(1) as u32);
        for word in [
            a.data.dtype().code(),
            a.shape.len() as u32,
            a.fortran_order as u32,
            0,
            dims.0,
            dims.1,
        ] {
            header.extend_from_slice(&word.to_le_bytes());
        }
        header.extend_from_slice(&(offset as u64).to_le_bytes());
        offset = align8(offset + a.data.nbytes());
    }
    header.resize(align8(header.len()), 0);
    w.write_all(&header)?;
    for a in &arrays {
        a.data.write_le(w)?;
        let pad = align8(a.data.nbytes()) - a.data.nbytes();
        w.write_all(&[0u8; 8][..pad])?;
    }
    w.flush()
}
