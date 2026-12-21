//! Versioned C-ABI v1 dynamic plugin loader (`libloading`) for external
//! `IndefiniteFactor` backends (optional `nastran-rs-mumps` plugin wheel and
//! optional x86-64 oneMKL PARDISO / Panua BYOL plugins).
//!
//! Keeps the core wheel 100% pure Rust + Apache-2.0 METIS with zero Fortran,
//! zero CeCILL-C, and zero LGPL linkage.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

use faer::MatMut;
use libloading::{Library, Symbol};
use nastran_core::{Inertia, NastranError};

use crate::factor::IndefiniteFactor;
use crate::sym_csc::SymCsc;

/// Versioned C-ABI contract checked upon loading any dynamic plugin library.
pub const NASTRAN_INDEF_ABI_VERSION: u32 = 1;

/// Symbol exported by every compliant `IndefiniteFactor` plugin shared library.
pub const NASTRAN_INDEF_ENTRYPOINT: &[u8] = b"nastran_indef_plugin_v1\0";

/// Exact C-ABI inertia result returned by a plugin.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CPluginInertia {
    /// Non-zero iff inertia is certified (0 if any pivot was perturbed/regularized!).
    pub certified: u8,
    pub pos: u64,
    pub neg: u64,
    pub zero: u64,
}

/// Versioned C-ABI v1 function-pointer vtable exported by external plugins
/// (`nastran-rs-mumps`, `nastran-rs-mkl`, etc.).
#[repr(C)]
pub struct NastranIndefPluginV1 {
    pub abi_version: u32,
    pub name: *const c_char,
    pub create_and_factorize: extern "C" fn(
        nrows: u64,
        col_ptr: *const u32,
        row_idx: *const u32,
        values: *const f64,
        nnz: u64,
        out_handle: *mut *mut c_void,
    ) -> c_int,
    pub solve_in_place: extern "C" fn(
        handle: *mut c_void,
        nrows: u64,
        nrhs: u64,
        rhs_col_major: *mut f64,
    ) -> c_int,
    pub get_inertia: extern "C" fn(handle: *mut c_void, out: *mut CPluginInertia) -> c_int,
    pub get_nnz_factor: extern "C" fn(handle: *mut c_void) -> u64,
    pub destroy: extern "C" fn(handle: *mut c_void),
}

// SAFETY: Vtable stores only function pointers and a static NUL-terminated string pointer.
unsafe impl Sync for NastranIndefPluginV1 {}

// SAFETY: Plugin handles are synchronized through `&self` contracts or exclusive calls.
unsafe impl Send for DynamicIndefiniteFactor {}
unsafe impl Sync for DynamicIndefiniteFactor {}

/// Loaded external `IndefiniteFactor` plugin library (e.g. `nastran-rs-mumps`).
pub struct DynamicIndefinitePlugin {
    _lib: Arc<Library>,
    vtable: &'static NastranIndefPluginV1,
    plugin_name: String,
}

impl DynamicIndefinitePlugin {
    /// Dynamically load and validate a plugin shared library (`.dylib` / `.so` / `.dll`).
    pub fn load(path: &Path) -> Result<Self, NastranError> {
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            NastranError::fatal_2101(
                "PLUGIN",
                format!("Failed to load IndefiniteFactor plugin '{}': {e}", path.display()),
            )
        })?;
        let lib = Arc::new(lib);
        let vtable_ptr: *const NastranIndefPluginV1 = unsafe {
            let sym: Symbol<'_, extern "C" fn() -> *const NastranIndefPluginV1> =
                lib.get(NASTRAN_INDEF_ENTRYPOINT).map_err(|e| {
                    NastranError::fatal_2101(
                        "PLUGIN",
                        format!("Plugin '{}' missing symbol nastran_indef_plugin_v1: {e}", path.display()),
                    )
                })?;
            sym()
        };
        if vtable_ptr.is_null() {
            return Err(NastranError::fatal_2101(
                "PLUGIN",
                "Plugin entrypoint returned null vtable.",
            ));
        }
        // SAFETY: Vtable lives in static storage of `_lib`, which is kept alive by `Arc<Library>`.
        let vtable: &'static NastranIndefPluginV1 = unsafe { &*vtable_ptr };
        if vtable.abi_version != NASTRAN_INDEF_ABI_VERSION {
            return Err(NastranError::fatal_2101(
                "PLUGIN",
                format!(
                    "Plugin ABI mismatch: expected v{NASTRAN_INDEF_ABI_VERSION}, got v{}.",
                    vtable.abi_version
                ),
            ));
        }
        let plugin_name = if vtable.name.is_null() {
            "unknown".to_string()
        } else {
            unsafe { CStr::from_ptr(vtable.name) }
                .to_string_lossy()
                .into_owned()
        };
        Ok(Self {
            _lib: lib,
            vtable,
            plugin_name,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.plugin_name
    }

    /// Factor a lower-triangular `SymCsc<u32>` through the loaded plugin.
    pub fn factorize(&self, a: &SymCsc<u32>) -> Result<DynamicIndefiniteFactor, NastranError> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = (self.vtable.create_and_factorize)(
            a.nrows as u64,
            a.col_ptr.as_ptr(),
            a.row_idx.as_ptr(),
            a.values.as_ptr(),
            a.values.len() as u64,
            &mut handle,
        );
        if rc != 0 || handle.is_null() {
            return Err(NastranError::fatal_2101(
                "PLUGIN",
                format!("Plugin '{}' factorization failed (rc={rc}).", self.plugin_name),
            ));
        }
        let nnz_factor = (self.vtable.get_nnz_factor)(handle) as usize;
        let mut c_in = CPluginInertia {
            certified: 0,
            pos: 0,
            neg: 0,
            zero: 0,
        };
        let irc = (self.vtable.get_inertia)(handle, &mut c_in);
        let inertia = if irc == 0 && c_in.certified != 0 {
            Some(Inertia {
                pos: c_in.pos as usize,
                neg: c_in.neg as usize,
                zero: c_in.zero as usize,
            })
        } else {
            None
        };
        Ok(DynamicIndefiniteFactor {
            _lib: Arc::clone(&self._lib),
            vtable: self.vtable,
            handle,
            nrows: a.nrows,
            nnz_factor,
            inertia,
        })
    }
}

/// Active numeric factor owned by a dynamically loaded `IndefiniteFactor` plugin.
pub struct DynamicIndefiniteFactor {
    _lib: Arc<Library>,
    vtable: &'static NastranIndefPluginV1,
    handle: *mut c_void,
    nrows: usize,
    nnz_factor: usize,
    inertia: Option<Inertia>,
}

impl Drop for DynamicIndefiniteFactor {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            (self.vtable.destroy)(self.handle);
            self.handle = std::ptr::null_mut();
        }
    }
}

impl IndefiniteFactor for DynamicIndefiniteFactor {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn nnz_factor(&self) -> usize {
        self.nnz_factor
    }

    fn inertia(&self) -> Option<Inertia> {
        self.inertia
    }

    fn solve_in_place(&self, mut rhs: MatMut<'_, f64>) -> Result<(), NastranError> {
        let nrhs = rhs.ncols();
        assert_eq!(rhs.nrows(), self.nrows);
        let mut col_major = vec![0.0f64; self.nrows * nrhs];
        for c in 0..nrhs {
            for r in 0..self.nrows {
                col_major[c * self.nrows + r] = rhs[(r, c)];
            }
        }
        let rc = (self.vtable.solve_in_place)(
            self.handle,
            self.nrows as u64,
            nrhs as u64,
            col_major.as_mut_ptr(),
        );
        if rc != 0 {
            return Err(NastranError::fatal_2101(
                "PLUGIN",
                format!("Plugin solve_in_place failed (rc={rc})."),
            ));
        }
        for c in 0..nrhs {
            for r in 0..self.nrows {
                rhs[(r, c)] = col_major[c * self.nrows + r];
            }
        }
        Ok(())
    }
}
