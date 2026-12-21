//! NumPy `.npy` (format version 1.0) writer.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use super::{NamedArray, result_arrays};
use crate::Sol103Result;

/// Build the `.npy` v1.0 preamble (magic, version, header length, padded dict) for `a`.
pub fn npy_header(a: &NamedArray<'_>) -> Vec<u8> {
    let shape = match a.shape.len() {
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
        ),
    };
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': {}, 'shape': {}, }}",
        a.data.dtype().npy_descr(),
        if a.fortran_order { "True" } else { "False" },
        shape
    );
    // Total preamble (10 bytes + dict + '\n') must be a multiple of 64.
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - unpadded % 64) % 64;
    dict.push_str(&" ".repeat(pad));
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

/// Write one array as a complete `.npy` stream.
pub fn write_npy<W: Write>(a: &NamedArray<'_>, w: &mut W) -> io::Result<()> {
    w.write_all(&npy_header(a))?;
    a.data.write_le(w)
}

/// Write every array of [`result_arrays`] as `<dir>/<name>.npy`; returns the paths written.
pub fn write_npy_dir(res: &Sol103Result, dir: &Path) -> io::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut paths = Vec::new();
    for a in result_arrays(res) {
        let path = dir.join(format!("{}.npy", a.name));
        let mut w = BufWriter::with_capacity(1 << 16, File::create(&path)?);
        write_npy(&a, &mut w)?;
        w.flush()?;
        paths.push(path);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::super::{ArrayData, NamedArray};
    use super::*;

    #[test]
    fn header_is_64_byte_aligned_and_parsable() {
        let v = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let a = NamedArray {
            name: "x",
            shape: vec![3, 2],
            fortran_order: true,
            data: ArrayData::F64(&v),
        };
        let mut buf = Vec::new();
        write_npy(&a, &mut buf).unwrap();
        let hlen = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        let header = std::str::from_utf8(&buf[10..10 + hlen]).unwrap();
        assert!(header.contains("'descr': '<f8'"));
        assert!(header.contains("'fortran_order': True"));
        assert!(header.contains("'shape': (3, 2)"));
        assert!(header.ends_with('\n'));
        assert_eq!(buf.len(), 10 + hlen + 48);
        assert_eq!(f64::from_le_bytes(buf[10 + hlen..18 + hlen].try_into().unwrap()), 1.0);
    }
}
