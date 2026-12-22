//! `#[repr(C)]` mirror of `DMUMPS_STRUC_C`.
//!
//! Kept separate from `mumps_ffi` (which needs a real MUMPS to link) so the memory layout
//! is compiled and tested by a plain `cargo test`, without `--features system-mumps`.

use std::ffi::{c_char, c_int};

/// Full `DMUMPS_STRUC_C` of MUMPS 5.7.3 (the version `scripts/build_mumps_seq.sh` builds).
/// Members differ between MUMPS versions: other versions must not be linked.
/// Kept isolated inside this optional CeCILL-C plugin crate so the core solver wheel never links MUMPS.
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
    pub pivots: *mut f64,
    pub rhs: *mut f64,
    pub redrhs: *mut f64,
    pub rhs_sparse: *mut f64,
    pub sol_loc: *mut f64,
    pub rhs_loc: *mut f64,
    pub rhsintr: *mut f64,
    pub irhs_sparse: *mut c_int,
    pub irhs_ptr: *mut c_int,
    pub isol_loc: *mut c_int,
    pub irhs_loc: *mut c_int,
    pub glob2loc_rhs: *mut c_int,
    pub glob2loc_sol: *mut c_int,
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
    pub ld_rhsintr: c_int,
    pub info: [c_int; 80],
    pub infog: [c_int; 80],
    pub rinfo: [f64; 40],
    pub rinfog: [f64; 40],
    pub deficiency: c_int,
    pub pivnul_list: *mut c_int,
    pub mapping: *mut c_int,
    pub singular_values: *mut f64,
    pub size_schur: c_int,
    pub listvar_schur: *mut c_int,
    pub schur: *mut f64,
    pub wk_user: *mut f64,
    pub version_number: [c_char; 32],
    pub ooc_tmpdir: [c_char; 1024],
    pub ooc_prefix: [c_char; 256],
    pub write_problem: [c_char; 1024],
    pub lwk_user: c_int,
    pub save_dir: [c_char; 1024],
    pub save_prefix: [c_char; 256],
    pub metis_options: [c_int; 40],
    pub instance_number: c_int,
}

#[cfg(test)]
mod tests {
    use super::DmumpsStrucC;
    use std::mem::{offset_of, size_of};

    /// AUDIT FINDING 9 (Critical): the MUMPS plugin's struct did not match MUMPS 5.7.3.
    ///
    /// - Source: `RUST_SOL103_ADVERSARIAL_REVIEW.md`, finding 9. Triage: true bug.
    /// - Location: `DmumpsStrucC` (then in `mumps_ffi.rs:15`).
    /// - Defect: the hand-written struct missed `pivots`, `rhsintr`, `glob2loc_rhs`,
    ///   `glob2loc_sol` and `ld_rhsintr`, and had `pivnul_list`, `mapping`,
    ///   `singular_values` and `lwk_user` in the wrong place.
    /// - Consequence: 10888 bytes were allocated where MUMPS uses 10928 (out-of-bounds
    ///   writes); `rhs` landed on `rhs_sparse`; the error code was read from inside `info`;
    ///   the Sturm count read INFOG(10) instead of INFOG(12), so inertia was garbage.
    /// - Reference: member order of `include/dmumps_c.h` in Debian `mumps 5.7.3-3`, LP64
    ///   with 32-bit `MUMPS_INT`. 5.7.3 is what `scripts/build_mumps_seq.sh` builds.
    /// - Limit: this checks the layout only. The plugin was never run against real MUMPS.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn audit_09_struct_layout_matches_mumps_5_7_3() {
        let got = [
            ("size", size_of::<DmumpsStrucC>()),
            ("nnz", offset_of!(DmumpsStrucC, nnz)),
            ("irn", offset_of!(DmumpsStrucC, irn)),
            ("a", offset_of!(DmumpsStrucC, a)),
            ("rhs", offset_of!(DmumpsStrucC, rhs)),
            ("nrhs", offset_of!(DmumpsStrucC, nrhs)),
            ("lrhs", offset_of!(DmumpsStrucC, lrhs)),
            ("info", offset_of!(DmumpsStrucC, info)),
            ("infog", offset_of!(DmumpsStrucC, infog)),
            ("instance_number", offset_of!(DmumpsStrucC, instance_number)),
        ];
        let expected = [
            ("size", 10928),
            ("nnz", 5432),
            ("irn", 5440),
            ("a", 5456),
            ("rhs", 5640),
            ("nrhs", 5736),
            ("lrhs", 5740),
            ("info", 5800),
            ("infog", 6120),
            ("instance_number", 10924),
        ];
        assert_eq!(got, expected);
    }
}
