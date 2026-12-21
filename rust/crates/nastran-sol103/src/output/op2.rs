//! MSC-style 32-bit little-endian `.op2` writer for SOL 103 results.
//!
//! Tables written (one file may hold several subcases):
//! - `LAMA`  — real eigenvalue summary (one table per subcase; `ii5f` per mode:
//!   mode, extraction order, eigenvalue, radians, cycles, generalized mass/stiffness).
//! - `OUGV1` — real eigenvectors (`TCODE = 7`, `ACODE = 22`), every GRID (`T1..R3`) and
//!   SPOINT, in each grid's output (`CD`) frame, `SORT1`, `NUMWDE = 8`.
//! - `OQG1`  — modal SPC forces (`TCODE = 3`), same layout as `OUGV1`.
//!
//! Like Nastran's default `PARAM,POST,-1` output, values are single precision (`f32`).
//! Element tables (`OEF1`/`OES1`) and geometry tables (`GEOM1`, ...) are not written; use
//! the NPY / flat-binary / HDF5 outputs for element results.
//!
//! Every record is Fortran-unformatted: `[nbytes: i32][payload][nbytes: i32]`. The table
//! framing (`-1`/`-2` header subrecords, `itable` markers counting down from `-3`, and the
//! `[itable, 1, 0]` + `[0]` table terminator) follows the layout pyNastran's reader expects;
//! `tests/test_phase4_outputs.py` validates the result against pyNastran.

use std::io::{self, Write};

use crate::Sol103Result;

/// `(month, day, year)` stamped into the file and table headers.
pub type Op2Date = (i32, i32, i32);

/// Today's UTC date as `(month, day, year)`.
pub fn today_utc() -> Op2Date {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Howard Hinnant's days-from-civil inverse.
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    (m as i32, d as i32, y as i32)
}

struct Op2<W: Write> {
    w: W,
    date: Op2Date,
}

impl<W: Write> Op2<W> {
    fn rec(&mut self, payload: &[u8]) -> io::Result<()> {
        let n = (payload.len() as i32).to_le_bytes();
        self.w.write_all(&n)?;
        self.w.write_all(payload)?;
        self.w.write_all(&n)
    }

    fn mark(&mut self, v: i32) -> io::Result<()> {
        self.rec(&v.to_le_bytes())
    }

    fn ints(words: &[i32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn file_header(&mut self) -> io::Result<()> {
        let (m, d, y) = self.date;
        self.mark(3)?;
        self.rec(&Self::ints(&[m, d, y - 2000]))?;
        self.mark(7)?;
        self.rec(b"NASTRAN FORT TAPE ID CODE - ")?;
        self.mark(2)?;
        self.rec(b"XXXXXXXX")?;
        self.mark(-1)?;
        self.mark(0)
    }

    fn table_header(&mut self, name: &[u8; 8], subtable: &[u8; 8]) -> io::Result<()> {
        let (m, d, y) = self.date;
        self.mark(2)?;
        self.rec(name)?;
        self.mark(-1)?;
        self.mark(7)?;
        self.rec(&Self::ints(&[102, 0, 0, 0, 512, 0, 0]))?;
        self.mark(-2)?;
        self.mark(1)?;
        self.mark(0)?;
        self.mark(7)?;
        let mut sub = subtable.to_vec();
        sub.extend_from_slice(&Self::ints(&[m, d, y - 2000, 0, 1]));
        self.rec(&sub)
    }

    /// Table-3 (146-word identification) record preceded by its `[itable, 1, 0, 146]` markers.
    fn table3(&mut self, itable: i32, words: &[u32; 50], title: &str, subtitle: &str, label: &str) -> io::Result<()> {
        self.mark(itable)?;
        self.mark(1)?;
        self.mark(0)?;
        self.mark(146)?;
        let mut buf = Vec::with_capacity(584);
        for w in words {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for s in [title, subtitle, label] {
            buf.extend_from_slice(&fixed_ascii::<128>(s));
        }
        self.rec(&buf)
    }

    /// Table-4 (data) record preceded by its `[itable, 1, 0, nwords]` markers.
    fn table4(&mut self, itable: i32, data: &[u8]) -> io::Result<()> {
        self.mark(itable)?;
        self.mark(1)?;
        self.mark(0)?;
        self.mark((data.len() / 4) as i32)?;
        self.rec(data)
    }

    fn table_close(&mut self, itable: i32) -> io::Result<()> {
        self.mark(itable)?;
        self.mark(1)?;
        self.mark(0)?;
        self.mark(0)
    }
}

/// Space-padded, ASCII-only fixed-width field (non-ASCII bytes become `?`).
fn fixed_ascii<const N: usize>(s: &str) -> [u8; N] {
    let mut out = [b' '; N];
    for (o, c) in out.iter_mut().zip(s.chars()) {
        *o = if c.is_ascii() && !c.is_ascii_control() { c as u8 } else { b'?' };
    }
    out
}

fn name8(s: &str) -> [u8; 8] {
    fixed_ascii::<8>(s)
}

/// Write a vector table (`OUGV1` or `OQG1`) holding every mode of every subcase.
fn write_vector_table<W: Write>(
    op2: &mut Op2<W>,
    name: &str,
    table_code: u32,
    results: &[(u32, &Sol103Result)],
    pick: impl Fn(&Sol103Result) -> &[f64],
) -> io::Result<()> {
    op2.table_header(&name8(name), &name8(if table_code == 3 { "OQG1" } else { "OUG1" }))?;
    let mut itable = -3i32;
    const DEVICE: i32 = 2;
    for &(subcase, res) in results {
        let ng = res.n_g_dofs;
        let vals = pick(res);
        for m in 0..res.n_modes {
            let mut words = [0u32; 50];
            words[0] = 22; // approach code: analysis 2 (real eigenvalues) * 10 + device 2
            words[1] = table_code;
            words[3] = subcase;
            words[4] = (m + 1) as u32;
            words[5] = (res.eigenvalues[m] as f32).to_bits();
            words[6] = (res.frequencies_hz[m] as f32).to_bits();
            words[8] = 1; // format code: real
            words[9] = 8; // NUMWDE
            op2.table3(itable, &words, &res.title, "", &format!("SUBCASE {subcase}"))?;
            itable -= 1;

            let col = &vals[m * ng..(m + 1) * ng];
            let mut data: Vec<u8> = Vec::with_capacity(ng / 6 * 32 + 32);
            let mut r = 0usize;
            while r < ng {
                let (id, _, is_sp) = res.g_dof_map[r];
                let ekey = (id as i32) * 10 + DEVICE;
                data.extend_from_slice(&ekey.to_le_bytes());
                if is_sp {
                    data.extend_from_slice(&2i32.to_le_bytes());
                    data.extend_from_slice(&(col[r] as f32).to_le_bytes());
                    data.extend_from_slice(&[0u8; 20]);
                    r += 1;
                } else {
                    data.extend_from_slice(&1i32.to_le_bytes());
                    for c in 0..6 {
                        data.extend_from_slice(&(col[r + c] as f32).to_le_bytes());
                    }
                    r += 6;
                }
            }
            op2.table4(itable, &data)?;
            itable -= 1;
        }
    }
    op2.table_close(itable)
}

fn write_lama<W: Write>(op2: &mut Op2<W>, subcase: u32, res: &Sol103Result) -> io::Result<()> {
    op2.table_header(&name8("LAMA"), &name8("LAMA"))?;
    let mut words = [0u32; 50];
    words[0] = 21; // analysis 2 * 10 + device 1
    words[1] = 7;
    words[3] = subcase;
    words[9] = 7; // SEVEN: words per eigenvalue entry
    op2.table3(-3, &words, &res.title, "", &format!("SUBCASE {subcase}"))?;
    let mut data = Vec::with_capacity(res.n_modes * 28);
    for m in 0..res.n_modes {
        data.extend_from_slice(&((m + 1) as i32).to_le_bytes());
        data.extend_from_slice(&(res.extraction_order[m] as i32).to_le_bytes());
        for v in [
            res.eigenvalues[m],
            res.radians[m],
            res.frequencies_hz[m],
            res.gen_mass[m],
            res.gen_stiff[m],
        ] {
            data.extend_from_slice(&(v as f32).to_le_bytes());
        }
    }
    op2.table4(-4, &data)?;
    op2.table_close(-5)
}

/// Write `results` (`(subcase_id, result)` pairs) as one `.op2` stream.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_date_is_sane() {
        let (m, d, y) = today_utc();
        assert!((1..=12).contains(&m) && (1..=31).contains(&d) && y >= 2024);
    }

    #[test]
    fn records_are_fortran_framed() {
        let mut buf = Vec::new();
        {
            let mut op2 = Op2 { w: &mut buf, date: (12, 21, 2026) };
            op2.file_header().unwrap();
        }
        // Walk every record and check the leading/trailing length words agree.
        let mut i = 0usize;
        let mut n_rec = 0;
        while i < buf.len() {
            let n = i32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
            let m = i32::from_le_bytes(buf[i + 4 + n..i + 8 + n].try_into().unwrap()) as usize;
            assert_eq!(n, m);
            i += 8 + n;
            n_rec += 1;
        }
        assert_eq!(n_rec, 8);
    }
}
