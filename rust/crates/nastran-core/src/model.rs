//! Compact Struct-of-Arrays (SoA) structural model representation (`nastran_core::Model`).

use std::collections::HashMap;

use crate::NastranError;
use crate::coord::CoordCard;

/// Standard NASTRAN 6-DOF component labels (`1..=6`).
pub const DOF_LABELS: [&str; 6] = ["T1", "T2", "T3", "R1", "R2", "R3"];

/// SoA grid point table (~36 bytes/grid in memory).
#[derive(Clone, Debug, Default)]
pub struct GridTable {
    pub ids: Vec<u32>,
    pub cp: Vec<u32>,
    pub cd: Vec<u32>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    /// Permanent SPC bitmask on components 1..=6 (`bit (comp - 1)`).
    pub ps_mask: Vec<u8>,
}

impl GridTable {
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn push(&mut self, gid: u32, xyz: [f64; 3], cp: u32, cd: u32, ps_comps: &[u8]) {
        let mut mask = 0u8;
        for &c in ps_comps {
            if (1..=6).contains(&c) {
                mask |= 1u8 << (c - 1);
            }
        }
        self.ids.push(gid);
        self.cp.push(cp);
        self.cd.push(cd);
        self.x.push(xyz[0]);
        self.y.push(xyz[1]);
        self.z.push(xyz[2]);
        self.ps_mask.push(mask);
    }
}

/// Isotropic linear elastic material (`MAT1`).
#[derive(Copy, Clone, Debug)]
pub struct Mat1 {
    pub mid: u32,
    pub e: f64,
    pub nu: f64,
    pub rho: f64,
}

impl Mat1 {
    /// Shear modulus $G = E / (2 (1 + \nu))$ with NASTRAN $\nu > -1$ guard.
    pub fn shear_modulus(&self) -> Result<f64, NastranError> {
        if !self.nu.is_finite() || self.nu <= -1.0 {
            return Err(NastranError::fatal_2101(
                "IFP",
                format!(
                    "Invalid MAT1 {} Poisson's ratio nu={}: must be > -1.0.",
                    self.mid, self.nu
                ),
            ));
        }
        Ok(self.e / (2.0 * (1.0 + self.nu)))
    }
}

/// Beam section property (`PBAR`) supporting Euler–Bernoulli and optional Timoshenko shear.
#[derive(Copy, Clone, Debug)]
pub struct PBar {
    pub pid: u32,
    pub mid: u32,
    pub area: f64,
    /// `I1` in NASTRAN (bending in element xy-plane).
    pub iz: f64,
    /// `I2` in NASTRAN (bending in element xz-plane).
    pub iy: f64,
    /// Saint-Venant torsion constant `J`.
    pub j: f64,
    /// Optional Timoshenko shear factor in plane 1 (xy); `None` or `<= 0` => rigid shear (Euler–Bernoulli).
    pub k1: Option<f64>,
    /// Optional Timoshenko shear factor in plane 2 (xz); `None` or `<= 0` => rigid shear (Euler–Bernoulli).
    pub k2: Option<f64>,
}

/// 2-node 3D beam element (`CBAR`).
#[derive(Copy, Clone, Debug)]
pub struct CBar {
    pub eid: u32,
    pub pid: u32,
    pub ga: u32,
    pub gb: u32,
    pub v: [f64; 3],
}

/// Concentrated mass with CG offset & rotational inertia tensor (`CONM2`).
#[derive(Copy, Clone, Debug)]
pub struct Conm2 {
    pub eid: u32,
    pub gid: u32,
    /// Coordinate system ID for offset/inertia (`0` = Basic).
    pub cid: u32,
    pub m: f64,
    pub offset: [f64; 3],
    pub ixx: f64,
    pub iyy: f64,
    pub izz: f64,
    pub iyx: f64,
    pub izx: f64,
    pub izy: f64,
}

/// Single term in a linear homogeneous MPC equation.
#[derive(Copy, Clone, Debug)]
pub struct MpcTerm {
    pub gid: u32,
    /// Component `1..=6` for GRID, or `1` (or `0`) for SPOINT.
    pub comp: u8,
    pub coeff: f64,
}

/// Homogeneous linear constraint $\sum_k c_k u_k = 0$ (first term is dependent $m$-set).
#[derive(Clone, Debug)]
pub struct MpcEquation {
    pub terms: Vec<MpcTerm>,
}

/// Eigenvector normalization mode on `EIGRL`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum NormMethod {
    #[default]
    Mass,
    Max,
    Point {
        gid: u32,
        comp: u8,
    },
}

/// `EIGRL` eigenvalue extraction card.
#[derive(Copy, Clone, Debug)]
pub struct EigrlCard {
    pub v1: Option<f64>,
    pub v2: Option<f64>,
    pub nd: Option<usize>,
    pub norm: NormMethod,
    /// Block Lanczos block width `MAXSET` (default 7; Phase 0 showed 7 or 8 both optimal).
    pub maxset: usize,
}

impl Default for EigrlCard {
    fn default() -> Self {
        Self {
            v1: None,
            v2: None,
            nd: None,
            norm: NormMethod::Mass,
            maxset: 7,
        }
    }
}

/// Global NASTRAN `PARAM` settings.
#[derive(Copy, Clone, Debug)]
pub struct ModelParams {
    /// `PARAM,COUPMASS`: `<= 0` lumped (default `-1`), `> 0` consistent (`+1`).
    pub coupmass: i32,
    /// `PARAM,WTMASS` (must be `> 0`).
    pub wtmass: f64,
    /// `PARAM,AUTOSPC`.
    pub autospc: bool,
    /// `PARAM,EPZERO` (`0 < epzero < 1`, default `1e-8`).
    pub epzero: f64,
    /// `PARAM,GRDPNT` (`0` = Basic origin, `-1` = skip GPWG, `> 0` = grid ID).
    pub grdpnt: i32,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            coupmass: -1,
            wtmass: 1.0,
            autospc: true,
            epzero: 1e-8,
            grdpnt: 0,
        }
    }
}

/// Complete NASTRAN SOL 103 structural model consumed by `nastran-sol103`.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub title: String,
    pub grids: GridTable,
    /// External scalar point (`SPOINT`) IDs (each contributes 1 DOF).
    pub spoint_ids: Vec<u32>,
    pub coords: Vec<CoordCard>,
    pub materials: HashMap<u32, Mat1>,
    pub pbars: HashMap<u32, PBar>,
    pub cbars: Vec<CBar>,
    pub conm2s: Vec<Conm2>,
    /// `(gid_or_spid, comps)` single-point constraints (`SPC`/`SPC1`).
    pub spcs: Vec<(u32, Vec<u8>)>,
    pub mpcs: Vec<MpcEquation>,
    /// `(gid_or_spid, comps)` omitted DOFs (`OMIT`/`OMIT1`).
    pub omits: Vec<(u32, Vec<u8>)>,
    /// `(gid_or_spid, comps)` rigid-body reference DOFs (`SUPORT`).
    pub suports: Vec<(u32, Vec<u8>)>,
    pub eigrl: EigrlCard,
    pub params: ModelParams,
    /// Output requests active on this run (used for `CORD2C`/`CORD2S` fallback warnings).
    pub output_requests: Vec<String>,
}

impl Model {
    #[inline]
    pub fn n_grids(&self) -> usize {
        self.grids.len()
    }

    #[inline]
    pub fn n_spoints(&self) -> usize {
        self.spoint_ids.len()
    }

    #[inline]
    pub fn n_g_dofs(&self) -> usize {
        self.grids.len() * 6 + self.spoint_ids.len()
    }
}

/// One resolved SOL 103 `SUBCASE` (produced by `nastran-bdf` or programmatic callers).
#[derive(Clone, Debug)]
pub struct SubcaseSpec {
    pub id: u32,
    pub label: String,
    /// Active MPC set ID (`None` if no MPC).
    pub mpc_sid: Option<u32>,
    /// Active SPC set ID (`None` if no SPC).
    pub spc_sid: Option<u32>,
    /// Active EIGRL method ID (`None` if default).
    pub method_sid: Option<u32>,
    /// Active SUPORT1 set ID (`None` if only global `SUPORT` applies).
    pub suport1_sid: Option<u32>,
    /// Resolved SPC constraints for this subcase (after `SPCADD` expansion).
    pub spcs: Vec<(u32, Vec<u8>)>,
    /// Resolved MPC equations for this subcase (after `MPCADD` expansion).
    pub mpcs: Vec<MpcEquation>,
    /// Resolved SUPORT DOFs for this subcase.
    pub suports: Vec<(u32, Vec<u8>)>,
    /// Resolved EIGRL card for this subcase.
    pub eigrl: EigrlCard,
    /// Resolved `PARAM` values for this subcase (Case Control subcase > Case Control global > Bulk Data).
    pub params: ModelParams,
    /// Active output requests (`DISP`, `SPCFORCES`, `ELFORCE`, `MEFFMASS`).
    pub output_requests: Vec<String>,
}

/// Complete multi-`SUBCASE` SOL 103 deck request decoupled from `nastran-bdf`.
#[derive(Clone, Debug)]
pub struct DeckRequest {
    pub title: String,
    pub sol: u32,
    /// Base structural mesh (grids, SPOINTs, coords, materials, properties, elements, OMITs).
    pub base_model: Model,
    /// Ordered list of subcases (at least 1; a deck with no explicit `SUBCASE` produces a single default subcase `id = 1`).
    pub subcases: Vec<SubcaseSpec>,
    /// Non-fatal parser warnings to forward into results.
    pub parse_warnings: Vec<String>,
}
