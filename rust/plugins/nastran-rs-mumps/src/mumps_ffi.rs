//! Sequential MUMPS (`dmumps_c`, `libseq`, zero OpenMP) FFI binding.
//!
//! Only compiled when `--features system-mumps` is enabled.

#![cfg(feature = "system-mumps")]

use std::ffi::c_int;

use crate::mumps_struct::DmumpsStrucC;

/// Sequential MUMPS Fortran communicator sentinel (`USE_COMM_WORLD`).
const USE_COMM_WORLD: c_int = -987654;

unsafe extern "C" {
    pub fn dmumps_c(id: *mut DmumpsStrucC);
}

pub struct MumpsHandle {
    id: Box<DmumpsStrucC>,
    _irn: Vec<c_int>,
    _jcn: Vec<c_int>,
    _a: Vec<f64>,
    pub nrows: usize,
    pub nnz_factor: usize,
    pub certified: bool,
    pub n_pos: usize,
    pub n_neg: usize,
    pub n_zero: usize,
}

impl MumpsHandle {
    pub fn create_and_factorize(
        nrows: usize,
        col_ptr: &[u32],
        row_idx: &[u32],
        values: &[f64],
    ) -> Result<Self, c_int> {
        let mut id: Box<DmumpsStrucC> = Box::new(unsafe { std::mem::zeroed() });
        id.sym = 2; // General symmetric (indefinite LDL^T with 1x1 & 2x2 Duff-Reid pivoting)
        id.par = 1;
        id.comm_fortran = USE_COMM_WORLD;
        id.job = -1; // Initialize MUMPS instance
        unsafe { dmumps_c(id.as_mut()) };
        if id.infog[0] < 0 {
            return Err(id.infog[0]);
        }

        // Silence stdout diagnostics
        id.icntl[0] = -1;
        id.icntl[1] = -1;
        id.icntl[2] = -1;
        id.icntl[3] = 0;
        // Ordering: METIS (5)
        id.icntl[6] = 5;
        // Workspace relaxation headroom: 20%
        id.icntl[13] = 20;
        // Optional Out-of-Core via env var (`ICNTL(22)=1`)
        if std::env::var("NASTRAN_MUMPS_OOC").ok().as_deref() == Some("1") {
            id.icntl[21] = 1;
        }
        // Enable null pivot detection (`ICNTL(24)=1`) so perturbed/zero pivots are caught!
        id.icntl[23] = 1;
        // Pivot threshold CNTL(1) = 0.01 (Duff-Reid standard)
        id.cntl[0] = 0.01;

        // Convert lower-triangular CSC (0-based) to 1-based COO for MUMPS
        let nnz = values.len();
        let mut irn = Vec::with_capacity(nnz);
        let mut jcn = Vec::with_capacity(nnz);
        let mut a = Vec::with_capacity(nnz);
        for j in 0..nrows {
            for idx in col_ptr[j] as usize..col_ptr[j + 1] as usize {
                irn.push((row_idx[idx] + 1) as c_int);
                jcn.push((j + 1) as c_int);
                a.push(values[idx]);
            }
        }

        id.n = nrows as c_int;
        id.nnz = nnz as i64;
        id.irn = irn.as_mut_ptr();
        id.jcn = jcn.as_mut_ptr();
        id.a = a.as_mut_ptr();

        // Analysis + Factorization (JOB = 4)
        id.job = 4;
        unsafe { dmumps_c(id.as_mut()) };
        if id.infog[0] < 0 {
            let rc = id.infog[0];
            id.job = -2;
            unsafe { dmumps_c(id.as_mut()) };
            return Err(rc);
        }

        // INFOG(12) -> index 11: number of negative eigenvalues (Sylvester inertia!)
        // INFOG(28) -> index 27: number of null/perturbed pivots detected!
        let n_neg = id.infog[11].max(0) as usize;
        let n_zero = id.infog[27].max(0) as usize;
        let certified = n_zero == 0 && id.infog[0] == 0 && n_neg <= nrows;
        let n_pos = nrows.saturating_sub(n_neg + n_zero);
        let nnz_factor = id.infog[28].max(0) as usize;

        Ok(Self {
            id,
            _irn: irn,
            _jcn: jcn,
            _a: a,
            nrows,
            nnz_factor,
            certified,
            n_pos,
            n_neg,
            n_zero,
        })
    }

    pub fn solve_in_place(&mut self, nrhs: usize, rhs_col_major: *mut f64) -> c_int {
        self.id.nrhs = nrhs as c_int;
        self.id.lrhs = self.nrows as c_int;
        self.id.rhs = rhs_col_major;
        self.id.job = 3; // Solve phase
        unsafe { dmumps_c(self.id.as_mut()) };
        self.id.infog[0]
    }
}

impl Drop for MumpsHandle {
    fn drop(&mut self) {
        self.id.job = -2; // Terminate instance
        unsafe { dmumps_c(self.id.as_mut()) };
    }
}
