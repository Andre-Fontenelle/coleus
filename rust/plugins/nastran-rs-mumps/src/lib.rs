//! Optional `nastran-rs-mumps` dynamic `IndefiniteFactor` plugin (C-ABI v1).
//!
//! - With `--features system-mumps`: links sequential MUMPS (`libseq`, zero OpenMP)
//!   and exports the `faer` SIMD Fortran BLAS shim (`src/blas_shim.rs`) so MUMPS
//!   shares `rayon` threads.
//! - Without `--features system-mumps`: wraps `nastran_linalg::MultifrontalLdlt`
//!   behind the exact same versioned C-ABI v1 vtable so dynamic plugin loading
//!   via `libloading` is 100% testable without requiring system MUMPS libraries.

pub mod blas_shim;
pub mod mumps_struct;
#[cfg(feature = "system-mumps")]
pub mod mumps_ffi;

use std::ffi::{c_char, c_int, c_void};

use nastran_linalg::plugin_abi::{
    CPluginInertia, NASTRAN_INDEF_ABI_VERSION, NastranIndefPluginV1,
};

#[cfg(not(feature = "system-mumps"))]
mod backend {
    use super::*;
    use faer::{MatMut, Par};
    use nastran_linalg::{
        IndefiniteFactor, MultifrontalLdlt, MultifrontalSymbolic, OrderingKind, SymCsc,
    };

    pub const PLUGIN_NAME: &[u8] = b"nastran-rs-mumps-fallback-multifrontal\0";

    pub struct Handle {
        fac: MultifrontalLdlt,
    }

    pub extern "C" fn create_and_factorize(
        nrows: u64,
        col_ptr: *const u32,
        row_idx: *const u32,
        values: *const f64,
        nnz: u64,
        out_handle: *mut *mut c_void,
    ) -> c_int {
        if col_ptr.is_null() || out_handle.is_null() {
            return -1;
        }
        let n = nrows as usize;
        let nnz = nnz as usize;
        let cp = unsafe { std::slice::from_raw_parts(col_ptr, n + 1) }.to_vec();
        let ri = if nnz > 0 {
            unsafe { std::slice::from_raw_parts(row_idx, nnz) }.to_vec()
        } else {
            Vec::new()
        };
        let va = if nnz > 0 {
            unsafe { std::slice::from_raw_parts(values, nnz) }.to_vec()
        } else {
            Vec::new()
        };
        let mat = SymCsc {
            nrows: n,
            col_ptr: cp,
            row_idx: ri,
            values: va,
        };
        let ord = OrderingKind::NodeCompressedMetis;
        let Ok(sym) = MultifrontalSymbolic::analyze(&mat, ord) else {
            return -2;
        };
        let Ok(fac) = MultifrontalLdlt::factorize(&sym, &mat, Par::rayon(0), None) else {
            return -3;
        };
        let boxed = Box::new(Handle { fac });
        unsafe { *out_handle = Box::into_raw(boxed) as *mut c_void };
        0
    }

    pub extern "C" fn solve_in_place(
        handle: *mut c_void,
        nrows: u64,
        nrhs: u64,
        rhs_col_major: *mut f64,
    ) -> c_int {
        if handle.is_null() || rhs_col_major.is_null() {
            return -1;
        }
        let h = unsafe { &*(handle as *const Handle) };
        let n = nrows as usize;
        let k = nrhs as usize;
        let slice = unsafe { std::slice::from_raw_parts_mut(rhs_col_major, n * k) };
        let mat = MatMut::from_column_major_slice_mut(slice, n, k);
        match h.fac.solve_in_place(mat) {
            Ok(()) => 0,
            Err(_) => -4,
        }
    }

    pub extern "C" fn get_inertia(handle: *mut c_void, out: *mut CPluginInertia) -> c_int {
        if handle.is_null() || out.is_null() {
            return -1;
        }
        let h = unsafe { &*(handle as *const Handle) };
        let c_in = match h.fac.inertia() {
            Some(inrt) => CPluginInertia {
                certified: 1,
                pos: inrt.pos as u64,
                neg: inrt.neg as u64,
                zero: inrt.zero as u64,
            },
            None => CPluginInertia {
                certified: 0,
                pos: 0,
                neg: 0,
                zero: 0,
            },
        };
        unsafe { *out = c_in };
        0
    }

    pub extern "C" fn get_nnz_factor(handle: *mut c_void) -> u64 {
        if handle.is_null() {
            return 0;
        }
        let h = unsafe { &*(handle as *const Handle) };
        h.fac.nnz_factor() as u64
    }

    pub extern "C" fn destroy(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle as *mut Handle));
            }
        }
    }
}

#[cfg(feature = "system-mumps")]
mod backend {
    use super::*;
    use crate::mumps_ffi::MumpsHandle;
    use std::sync::Mutex;

    pub const PLUGIN_NAME: &[u8] = b"nastran-rs-mumps-seq\0";

    pub struct Handle {
        inner: Mutex<MumpsHandle>,
    }

    pub extern "C" fn create_and_factorize(
        nrows: u64,
        col_ptr: *const u32,
        row_idx: *const u32,
        values: *const f64,
        nnz: u64,
        out_handle: *mut *mut c_void,
    ) -> c_int {
        if col_ptr.is_null() || out_handle.is_null() {
            return -1;
        }
        let n = nrows as usize;
        let nnz = nnz as usize;
        let cp = unsafe { std::slice::from_raw_parts(col_ptr, n + 1) };
        let ri = unsafe { std::slice::from_raw_parts(row_idx, nnz) };
        let va = unsafe { std::slice::from_raw_parts(values, nnz) };
        match MumpsHandle::create_and_factorize(n, cp, ri, va) {
            Ok(h) => {
                let boxed = Box::new(Handle {
                    inner: Mutex::new(h),
                });
                unsafe { *out_handle = Box::into_raw(boxed) as *mut c_void };
                0
            }
            Err(rc) => rc,
        }
    }

    pub extern "C" fn solve_in_place(
        handle: *mut c_void,
        _nrows: u64,
        nrhs: u64,
        rhs_col_major: *mut f64,
    ) -> c_int {
        if handle.is_null() || rhs_col_major.is_null() {
            return -1;
        }
        let h = unsafe { &*(handle as *const Handle) };
        let mut guard = h.inner.lock().expect("mumps handle mutex");
        guard.solve_in_place(nrhs as usize, rhs_col_major)
    }

    pub extern "C" fn get_inertia(handle: *mut c_void, out: *mut CPluginInertia) -> c_int {
        if handle.is_null() || out.is_null() {
            return -1;
        }
        let h = unsafe { &*(handle as *const Handle) };
        let guard = h.inner.lock().expect("mumps handle mutex");
        unsafe {
            *out = CPluginInertia {
                certified: u8::from(guard.certified),
                pos: guard.n_pos as u64,
                neg: guard.n_neg as u64,
                zero: guard.n_zero as u64,
            };
        }
        0
    }

    pub extern "C" fn get_nnz_factor(handle: *mut c_void) -> u64 {
        if handle.is_null() {
            return 0;
        }
        let h = unsafe { &*(handle as *const Handle) };
        let guard = h.inner.lock().expect("mumps handle mutex");
        guard.nnz_factor as u64
    }

    pub extern "C" fn destroy(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle as *mut Handle));
            }
        }
    }
}

static VTABLE: NastranIndefPluginV1 = NastranIndefPluginV1 {
    abi_version: NASTRAN_INDEF_ABI_VERSION,
    name: backend::PLUGIN_NAME.as_ptr() as *const c_char,
    create_and_factorize: backend::create_and_factorize,
    solve_in_place: backend::solve_in_place,
    get_inertia: backend::get_inertia,
    get_nnz_factor: backend::get_nnz_factor,
    destroy: backend::destroy,
};

/// Dynamic C-ABI v1 entrypoint discovered by `nastran_linalg::DynamicIndefinitePlugin::load`.
#[unsafe(no_mangle)]
pub extern "C" fn nastran_indef_plugin_v1() -> *const NastranIndefPluginV1 {
    &VTABLE
}

#[cfg(test)]
mod tests {
    use super::blas_shim::{dgemm_impl, dsyrk_impl, dtrsm_impl};

    #[test]
    fn faer_blas_shim_dgemm_dsyrk_dtrsm_are_exact() {
        // Test dgemm: C = 2 * A * B + 0.5 * C (2x2)
        let a = [1.0, 3.0, 2.0, 4.0]; // [[1,2],[3,4]] col-major
        let b = [5.0, 7.0, 6.0, 8.0]; // [[5,6],[7,8]]
        let mut c = [1.0, 1.0, 1.0, 1.0];
        unsafe {
            dgemm_impl(
                b'N' as i8,
                b'N' as i8,
                2,
                2,
                2,
                2.0,
                a.as_ptr(),
                2,
                b.as_ptr(),
                2,
                0.5,
                c.as_mut_ptr(),
                2,
            );
        }
        // A*B = [[19, 22], [43, 50]] => 2*A*B + 0.5 = [[38.5, 44.5], [86.5, 100.5]]
        assert!((c[0] - 38.5).abs() < 1e-12);
        assert!((c[1] - 86.5).abs() < 1e-12);
        assert!((c[2] - 44.5).abs() < 1e-12);
        assert!((c[3] - 100.5).abs() < 1e-12);

        // Test dsyrk: C_lower = A * A^T
        let mut s = [0.0f64; 4];
        unsafe {
            dsyrk_impl(b'L' as i8, b'N' as i8, 2, 2, 1.0, a.as_ptr(), 2, 0.0, s.as_mut_ptr(), 2);
        }
        assert!((s[0] - 5.0).abs() < 1e-12);
        assert!((s[1] - 11.0).abs() < 1e-12);
        assert!((s[3] - 25.0).abs() < 1e-12);

        // Test dtrsm: L * X = B where L = [[2,0],[1,3]]
        let l = [2.0, 1.0, 0.0, 3.0];
        let mut x = [4.0, 8.0, 6.0, 12.0];
        unsafe {
            dtrsm_impl(
                b'L' as i8,
                b'L' as i8,
                b'N' as i8,
                b'N' as i8,
                2,
                2,
                1.0,
                l.as_ptr(),
                2,
                x.as_mut_ptr(),
                2,
            );
        }
        // Col 0: 2*x0=4 => 2, 2 + 3*x1=8 => 2
        // Col 1: 2*x0=6 => 3, 3 + 3*x1=12 => 3
        assert!((x[0] - 2.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
        assert!((x[2] - 3.0).abs() < 1e-12);
        assert!((x[3] - 3.0).abs() < 1e-12);
    }
}
