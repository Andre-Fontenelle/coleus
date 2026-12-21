//! Sequential MUMPS (`dmumps_c`, `libseq`, zero OpenMP) FFI binding.
//!
//! Only compiled when `--features system-mumps` is enabled.

#![cfg(feature = "system-mumps")]

use std::ffi::{c_char, c_int};

/// Sequential MUMPS Fortran communicator sentinel (`USE_COMM_WORLD`).
const USE_COMM_WORLD: c_int = -987654;

/// Subset of `DMUMPS_STRUC_C` (MUMPS 5.6/5.7 ABI). Kept isolated inside this
/// optional CeCILL-C plugin crate so the core solver wheel never links MUMPS.
#[repr(C)]
pub struct DmumpsStrucC {
    pub sym: c_int,
    pub par: c_int,
    pub job: c_int,
    pub comm_fortran: c_int,
    pub icntl: [c_int; 60],
    pub keep: [c_int; 500],
    pub cntl: [f64; 15],
    pub dkeep: [f64; 230],
    pub keep8: [i64; 150],
    pub n: c_int,
    pub nblk: c_int,
    pub nz_alloc: c_int,
    pub nz: c_int,
    pub nnz: i64,
    pub irn: *mut c_int,
    pub jcn: *mut c_int,
    pub a: *mut f64,
    pub nz_loc: c_int,
    pub nnz_loc: i64,
    pub irn_loc: *mut c_int,
    pub jcn_loc: *mut c_int,
    pub a_loc: *mut f64,
    pub nelt: c_int,
    pub eltptr: *mut c_int,
    pub eltvar: *mut c_int,
    pub a_elt: *mut f64,
    pub blkptr: *mut c_int,
    pub blkvar: *mut c_int,
    pub perm_in: *mut c_int,
    pub sym_perm: *mut c_int,
    pub uns_perm: *mut c_int,
    pub colsca: *mut f64,
    pub rowsca: *mut f64,
    pub colsca_from_mumps: c_int,
    pub rowsca_from_mumps: c_int,
    pub colsca_loc: *mut f64,
    pub rowsca_loc: *mut f64,
    pub rowind: *mut c_int,
    pub colind: *mut c_int,
    pub pivnul_list: *mut c_int,
    pub mapping: *mut c_int,
    pub singular_values: *mut f64,
    pub rhs: *mut f64,
    pub redrhs: *mut f64,
    pub rhs_sparse: *mut f64,
    pub sol_loc: *mut f64,
    pub rhs_loc: *mut f64,
    pub irhs_sparse: *mut c_int,
    pub irhs_ptr: *mut c_int,
    pub isol_loc: *mut c_int,
    pub irhs_loc: *mut c_int,
    pub nrhs: c_int,
    pub lrhs: c_int,
    pub lredrhs: c_int,
    pub nz_rhs: c_int,
    pub lsol_loc: c_int,
    pub nloc_rhs: c_int,
    pub lrhs_loc: c_int,
    pub nsol_loc: c_int,
    pub schur_mloc: c_int,
    pub schur_nloc: c_int,
    pub schur_lld: c_int,
    pub mblock: c_int,
    pub nblock: c_int,
    pub nprow: c_int,
    pub npcol: c_int,
    pub lwk_user: c_int,
    pub info: [c_int; 80],
    pub infog: [c_int; 80],
    pub rinfo: [f64; 40],
    pub rinfog: [f64; 40],
    pub deficiency: c_int,
    pub size_schur: c_int,
    pub listvar_schur: *mut c_int,
    pub schur: *mut f64,
    pub wk_user: *mut f64,
    pub version_number: [c_char; 32],
    pub ooc_tmpdir: [c_char; 1024],
    pub ooc_prefix: [c_char; 256],
    pub write_problem: [c_char; 1024],
    pub save_dir: [c_char; 1024],
    pub save_prefix: [c_char; 256],
    pub metis_options: [c_int; 40],
    pub instance_number: c_int,
}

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
