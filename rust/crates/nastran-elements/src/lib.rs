//! Stack-allocated finite element stiffness, mass, and force kernels (`EMG` / `SDR2`).

pub mod cbar;
pub mod conm2;
pub mod dispatch;
pub mod line;
pub mod shell;
pub mod solid;
pub mod util;

use nastran_core::GIdx;

pub use cbar::{
    CBarKernel, Mat12, cbar_frame, cbar_local_mass, cbar_local_stiffness, eval_cbar_global,
    eval_cbar_local_forces,
};
pub use conm2::{Conm2Kernel, Mat6, conm2_local_mass, eval_conm2_global};
pub use dispatch::{
    ElemRef, OutputKind, collect_elements, element_dofs, element_id, element_quality_warnings,
    eval_element, eval_element_with, output_kind, recover_element, recover_element_modes,
};
pub use line::ElemMatrices;
pub use util::DMat;

/// Contract shared by all finite element kernels (supporting both 6-DOF `GRID`s and 1-DOF `SPOINT`s).
pub trait ElementKernel {
    /// Number of element DOFs (e.g., 12 for `CBAR`, 6 for `CONM2`, 14 for warping `CBEAM`).
    fn n_dofs(&self) -> usize;

    /// Populate global `GIdx` connectivity slice (length = `n_dofs()`).
    fn dof_connectivity(&self, out: &mut [GIdx]);
}

/// Skew-symmetric cross-product matrix `[r]_x` such that `[r]_x * w == r x w`.
#[inline]
pub fn skew3(r: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [0.0, -r[2], r[1]],
        [r[2], 0.0, -r[0]],
        [-r[1], r[0], 0.0],
    ]
}

/// Roark's rectangular Saint-Venant torsion constant $J$ (matching `sol103_beam.py`).
#[inline]
pub fn rectangular_torsion_j(b: f64, h: f64) -> f64 {
    let long_s = b.max(h);
    let short_s = b.min(h);
    let r = short_s / long_s;
    long_s * short_s.powi(3) * (1.0 / 3.0 - 0.21 * r * (1.0 - r.powi(4) / 12.0))
}
