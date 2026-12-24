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
#[derive(Copy, Clone, Debug, Default)]
pub struct Mat1 {
    pub mid: u32,
    pub e: f64,
    /// Shear modulus, only when `E`, `G` and `NU` were all given (`None` => `E / (2 (1 + nu))`).
    /// Used for torsion and transverse shear, not for solids or in-plane shell behavior.
    pub g: Option<f64>,
    pub nu: f64,
    pub rho: f64,
    /// Set if `E` or `NU` was blank on the card. Only for editing the card: the other fields say all a solve needs.
    pub derived: Option<Derived>,
}

/// The constant of a `MAT1` that was blank and worked out from the others, with the `G` that is on the card.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Derived {
    E { g: f64 },
    Nu { g: f64 },
}

impl Mat1 {
    /// Shear modulus: explicit `G` if given, else $G = E / (2 (1 + \nu))$ with NASTRAN $\nu > -1$ guard.
    pub fn shear_modulus(&self) -> Result<f64, NastranError> {
        if let Some(g) = self.g {
            return Ok(g);
        }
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
#[derive(Copy, Clone, Debug, Default)]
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
    /// Non-structural mass per unit length.
    pub nsm: f64,
    /// Product of inertia `I12` (couples the two bending planes).
    pub i12: f64,
}

/// 2-node 3D beam element (`CBAR`).
#[derive(Copy, Clone, Debug, Default)]
pub struct CBar {
    pub eid: u32,
    pub pid: u32,
    pub ga: u32,
    pub gb: u32,
    pub v: [f64; 3],
    /// Pin flags at end A / B as bitmasks over element components `1..=6` (`bit c-1`).
    pub pa: u8,
    pub pb: u8,
    /// Rigid offset vectors from GA / GB to the bar ends, in each grid's displacement frame.
    pub wa: [f64; 3],
    pub wb: [f64; 3],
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

// ============================================================================
// Phase 3: Commercial element library & rigid constraint cards
// ============================================================================

/// Orthotropic plane-stress shell material (`MAT8`).
#[derive(Copy, Clone, Debug)]
pub struct Mat8 {
    pub mid: u32,
    pub e1: f64,
    pub e2: f64,
    pub nu12: f64,
    pub g12: f64,
    /// Transverse shear modulus in the 1-Z plane (`None` = blank = rigid in shear).
    pub g1z: Option<f64>,
    /// Transverse shear modulus in the 2-Z plane (`None` = blank = rigid in shear).
    pub g2z: Option<f64>,
    pub rho: f64,
}

/// Anisotropic shell material (`MAT2`): the stiffness matrix itself, in material axes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat2 {
    pub mid: u32,
    /// `G11, G12, G13, G22, G23, G33` of `[s1, s2, t12] = G [e1, e2, g12]` (engineering shear). As the `MID3` of a
    /// `PSHELL`, `[t_zx, t_yz] = [[G11, G12], [G12, G22]] [g_zx, g_yz]`, and the rest must be zero.
    pub g: [f64; 6],
    pub rho: f64,
}

impl Mat2 {
    pub const NAMES: [&'static str; 6] = ["G11", "G12", "G13", "G22", "G23", "G33"];

    pub fn matrix(&self) -> [[f64; 3]; 3] {
        symmetric(&self.g)
    }
}

/// Anisotropic solid material (`MAT9`): the stiffness matrix itself, in material axes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat9 {
    pub mid: u32,
    /// Upper triangle by rows, `G11, G12, ..., G16, G22, ..., G66`, for `[xx, yy, zz, xy, yz, zx]` (engineering shear).
    pub g: [f64; 21],
    pub rho: f64,
}

impl Mat9 {
    pub const NAMES: [&'static str; 21] = [
        "G11", "G12", "G13", "G14", "G15", "G16", "G22", "G23", "G24", "G25", "G26", "G33", "G34", "G35", "G36", "G44",
        "G45", "G46", "G55", "G56", "G66",
    ];

    pub fn matrix(&self) -> [[f64; 6]; 6] {
        symmetric(&self.g)
    }
}

/// Full matrix from its upper triangle by rows.
fn symmetric<const N: usize>(upper: &[f64]) -> [[f64; N]; N] {
    let mut out = [[0.0; N]; N];
    let mut values = upper.iter();
    for i in 0..N {
        for j in i..N {
            let v = *values.next().expect("N (N + 1) / 2 values");
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

/// Rod property (`PROD`).
#[derive(Copy, Clone, Debug)]
pub struct PRod {
    pub pid: u32,
    pub mid: u32,
    pub area: f64,
    pub j: f64,
    pub nsm: f64,
}

/// Tension/compression/torsion rod (`CROD` references a `PROD`; `CONROD` carries
/// its own section, stored with `pid = None`).
#[derive(Copy, Clone, Debug)]
pub struct CRod {
    pub eid: u32,
    pub ga: u32,
    pub gb: u32,
    /// `Some(pid)` for `CROD`, `None` for `CONROD` (uses `inline`).
    pub pid: Option<u32>,
    /// Inline `CONROD` section (`pid` field unused).
    pub inline: Option<PRod>,
}

/// Scalar spring property (`PELAS`).
#[derive(Copy, Clone, Debug)]
pub struct PElas {
    pub pid: u32,
    pub k: f64,
    pub ge: f64,
}

/// Scalar spring (`CELAS1` via `PELAS`, `CELAS2` with inline stiffness).
/// Components act in each grid's displacement (`CD`) frame; `c = 0` for `SPOINT`s.
#[derive(Copy, Clone, Debug)]
pub struct CElas {
    pub eid: u32,
    /// `Some(pid)` for `CELAS1`, `None` for `CELAS2`.
    pub pid: Option<u32>,
    /// Inline stiffness for `CELAS2`.
    pub k: f64,
    pub g1: u32,
    pub c1: u8,
    /// `None` => grounded second end.
    pub g2: Option<u32>,
    pub c2: u8,
}

/// Generalized spring/bushing property (`PBUSH`, stiffness `K1..K6` and mass `M`).
#[derive(Copy, Clone, Debug, Default)]
pub struct PBush {
    pub pid: u32,
    pub k: [f64; 6],
    /// Total bushing mass, lumped half to each grid (all to `GA` when grounded).
    pub m: f64,
}

/// Orientation of a 1D element: explicit vector (in `GA`'s displacement frame) or grid `G0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Orient {
    /// Orientation vector `v` (already resolved to Basic by the parser or caller).
    Vector([f64; 3]),
    /// Not specified (allowed for `CBUSH` with `CID` or coincident grids).
    None,
}

/// Generalized spring-damper (`CBUSH`).
#[derive(Copy, Clone, Debug)]
pub struct CBush {
    pub eid: u32,
    pub pid: u32,
    pub ga: u32,
    /// `None` => grounded.
    pub gb: Option<u32>,
    /// Orientation vector in Basic (used when `cid` is `None`).
    pub orient: Orient,
    /// Element coordinate system (`Some(0)` = Basic).
    pub cid: Option<u32>,
    /// Spring location as fraction of `GA -> GB` (default `0.5`), used when `offset` is `None`.
    pub s: f64,
    /// Spring location `S1..S3` relative to `GA` in coordinate system `OCID >= 0`.
    pub offset: Option<(u32, [f64; 3])>,
}

impl Default for CBush {
    fn default() -> Self {
        Self { eid: 0, pid: 0, ga: 0, gb: None, orient: Orient::None, cid: None, s: 0.5, offset: None }
    }
}

/// Beam section property (`PBEAM`), constant along the element (length-weighted mean of all stations).
#[derive(Copy, Clone, Debug)]
pub struct PBeam {
    pub pid: u32,
    pub mid: u32,
    pub area: f64,
    /// `I1`: bending in plane 1 (about element z).
    pub i1: f64,
    /// `I2`: bending in plane 2 (about element y).
    pub i2: f64,
    pub i12: f64,
    pub j: f64,
    pub nsm: f64,
    /// Shear stiffness factors (PBEAM default `1.0`; `0.0` => rigid in shear).
    pub k1: f64,
    pub k2: f64,
    /// Non-structural mass moment of inertia per unit length about the NSM CG.
    pub nsi: f64,
    /// Warping coefficient `CW` (used only when warping `SPOINT`s `SA`/`SB` are given).
    pub cw: f64,
    /// Non-structural mass CG offset from the shear center (element y, z).
    pub m1: f64,
    pub m2: f64,
    /// Neutral-axis offset from the shear center (element y, z).
    pub n1: f64,
    pub n2: f64,
    /// The card is of a tapered beam, and these values are averages over its length.
    pub averaged: bool,
}

impl PBeam {
    /// Convenience constructor for a doubly-symmetric section (no offsets, no NSM).
    pub fn simple(pid: u32, mid: u32, area: f64, i1: f64, i2: f64, j: f64) -> Self {
        Self {
            pid,
            mid,
            area,
            i1,
            i2,
            i12: 0.0,
            j,
            nsm: 0.0,
            k1: 0.0,
            k2: 0.0,
            nsi: 0.0,
            cw: 0.0,
            m1: 0.0,
            m2: 0.0,
            n1: 0.0,
            n2: 0.0,
            averaged: false,
        }
    }
}

/// 2-node beam with offsets, pin flags and optional warping `SPOINT`s (`CBEAM`).
#[derive(Copy, Clone, Debug)]
pub struct CBeam {
    pub eid: u32,
    pub pid: u32,
    pub ga: u32,
    pub gb: u32,
    /// Orientation vector in Basic.
    pub v: [f64; 3],
    /// Pin flags at end A / B as bitmasks over element components `1..=6` (`bit c-1`).
    pub pa: u8,
    pub pb: u8,
    /// Rigid offset vectors from GA / GB to the beam ends, in each grid's displacement frame.
    pub wa: [f64; 3],
    pub wb: [f64; 3],
    /// Warping scalar points at end A / B (7th DOF `dtheta_x/dx`).
    pub sa: Option<u32>,
    pub sb: Option<u32>,
}

/// One ply of a `PCOMP` layup (bottom to top).
#[derive(Copy, Clone, Debug)]
pub struct Ply {
    pub mid: u32,
    pub t: f64,
    /// Fiber angle in degrees relative to the element material axis.
    pub theta_deg: f64,
}

/// Homogeneous shell property (`PSHELL`).
#[derive(Copy, Clone, Debug)]
pub struct PShell {
    pub pid: u32,
    pub mid1: Option<u32>,
    pub t: f64,
    pub mid2: Option<u32>,
    /// `12 I / T^3` bending stiffness ratio (default `1.0`).
    pub bend_ratio: f64,
    pub mid3: Option<u32>,
    /// `TS / T` transverse shear thickness ratio (default `0.833333`).
    pub ts_t: f64,
    pub nsm: f64,
    /// Fiber distances for stress recovery (default `-T/2`, `+T/2`).
    pub z1: Option<f64>,
    pub z2: Option<f64>,
    pub mid4: Option<u32>,
}

impl PShell {
    /// Isotropic plate with membrane, bending and transverse shear all on one `MAT1`.
    pub fn isotropic(pid: u32, mid: u32, t: f64) -> Self {
        Self {
            pid,
            mid1: Some(mid),
            t,
            mid2: Some(mid),
            bend_ratio: 1.0,
            mid3: Some(mid),
            ts_t: 0.833_333,
            nsm: 0.0,
            z1: None,
            z2: None,
            mid4: None,
        }
    }
}

/// Composite laminate shell property (`PCOMP`).
#[derive(Clone, Debug)]
pub struct PComp {
    pub pid: u32,
    /// Distance from the reference plane to the bottom surface (default `-T/2`).
    pub z0: Option<f64>,
    pub nsm: f64,
    /// Fully expanded plies (bottom to top; `LAM=SYM` already mirrored).
    pub plies: Vec<Ply>,
}

/// In-plane material orientation of a shell element.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ShellOrient {
    /// `THETA` in degrees, measured from the `G1 -> G2` edge.
    Theta(f64),
    /// Material coordinate system `MCID` (its x-axis projected onto the element).
    Mcid(u32),
}

impl Default for ShellOrient {
    fn default() -> Self {
        Self::Theta(0.0)
    }
}

/// Corner thicknesses `T1..T4` of a shell element (all blank = use the `PSHELL` thickness).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CornerThickness {
    /// `TFLAG = 1`: the values are fractions of the `PSHELL` thickness.
    pub relative: bool,
    pub t: [Option<f64>; 4],
}

impl CornerThickness {
    pub fn is_blank(&self) -> bool {
        self.t.iter().all(Option::is_none)
    }

    /// Thickness at each corner for a property of thickness `t_prop` (blank corner => `t_prop`).
    pub fn resolve(&self, t_prop: f64) -> [f64; 4] {
        self.t.map(|t| match t {
            Some(f) if self.relative => f * t_prop,
            Some(t) => t,
            None => t_prop,
        })
    }
}

/// 4-node shell (`CQUAD4`, MITC4 + drilling).
#[derive(Copy, Clone, Debug, Default)]
pub struct CQuad4 {
    pub eid: u32,
    pub pid: u32,
    pub g: [u32; 4],
    pub orient: ShellOrient,
    pub zoffs: f64,
    pub corner_t: CornerThickness,
}

/// 3-node shell (`CTRIA3`, MITC3 + drilling).
#[derive(Copy, Clone, Debug, Default)]
pub struct CTria3 {
    pub eid: u32,
    pub pid: u32,
    pub g: [u32; 3],
    pub orient: ShellOrient,
    pub zoffs: f64,
    /// `T1..T3` (4th entry unused).
    pub corner_t: CornerThickness,
}

/// Solid property (`PSOLID`, with a `MAT1` or `MAT9`).
#[derive(Copy, Clone, Debug)]
pub struct PSolid {
    pub pid: u32,
    pub mid: u32,
    /// Coordinate system of the axes of a `MAT9`: `0` = Basic, `-1` = element. A blank is taken as Basic.
    pub cordm: Option<i32>,
}

/// Solid element topology.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SolidKind {
    Hexa8,
    Hexa20,
    Penta6,
    Penta15,
    Tetra4,
    Tetra10,
}

impl SolidKind {
    pub const fn n_nodes(self) -> usize {
        match self {
            Self::Hexa8 => 8,
            Self::Hexa20 => 20,
            Self::Penta6 => 6,
            Self::Penta15 => 15,
            Self::Tetra4 => 4,
            Self::Tetra10 => 10,
        }
    }

    pub const fn card_name(self) -> &'static str {
        match self {
            Self::Hexa8 | Self::Hexa20 => "CHEXA",
            Self::Penta6 | Self::Penta15 => "CPENTA",
            Self::Tetra4 | Self::Tetra10 => "CTETRA",
        }
    }
}

/// Solid element (`CHEXA`, `CPENTA`, `CTETRA`) with NASTRAN node ordering.
#[derive(Clone, Debug)]
pub struct CSolid {
    pub eid: u32,
    pub pid: u32,
    pub kind: SolidKind,
    pub nodes: Vec<u32>,
}

/// Rigid element (`RBE2`): dependent grids `gm` follow independent grid `gn` rigidly
/// on components `cm`.
#[derive(Clone, Debug)]
pub struct Rbe2 {
    pub eid: u32,
    pub gn: u32,
    pub cm: Vec<u8>,
    pub gm: Vec<u32>,
}

/// Rigid bar (`RBAR`) between two grids, whose six independent DOFs can be split between
/// both ends. Components are masks, with bit `c - 1` for component `c`.
#[derive(Copy, Clone, Debug)]
pub struct Rbar {
    pub eid: u32,
    pub ga: u32,
    pub gb: u32,
    /// Independent components at `ga` and `gb`, six in total.
    pub cna: u8,
    pub cnb: u8,
    /// Dependent components at `ga` and `gb`. If both are 0, all that are not independent.
    pub cma: u8,
    pub cmb: u8,
}

/// One weighted group of independent grids on an `RBE3`.
#[derive(Clone, Debug)]
pub struct Rbe3Group {
    pub weight: f64,
    pub comps: Vec<u8>,
    pub grids: Vec<u32>,
}

/// Interpolation element (`RBE3`): reference grid motion is the weighted
/// least-squares average of the independent grids.
#[derive(Clone, Debug)]
pub struct Rbe3 {
    pub eid: u32,
    pub refgrid: u32,
    pub refc: Vec<u8>,
    pub groups: Vec<Rbe3Group>,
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
    /// `PARAM,K6ROT`: shell drilling stiffness scale (default `100.0`).
    pub k6rot: f64,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            coupmass: -1,
            wtmass: 1.0,
            autospc: true,
            epzero: 1e-8,
            grdpnt: 0,
            k6rot: 100.0,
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
    pub mat8s: HashMap<u32, Mat8>,
    pub mat2s: HashMap<u32, Mat2>,
    pub mat9s: HashMap<u32, Mat9>,
    pub prods: HashMap<u32, PRod>,
    pub crods: Vec<CRod>,
    pub pelas: HashMap<u32, PElas>,
    pub celas: Vec<CElas>,
    pub pbushes: HashMap<u32, PBush>,
    pub cbushes: Vec<CBush>,
    pub pbeams: HashMap<u32, PBeam>,
    pub cbeams: Vec<CBeam>,
    pub pshells: HashMap<u32, PShell>,
    pub pcomps: HashMap<u32, PComp>,
    pub cquad4s: Vec<CQuad4>,
    pub ctria3s: Vec<CTria3>,
    pub psolids: HashMap<u32, PSolid>,
    pub csolids: Vec<CSolid>,
    pub rbe2s: Vec<Rbe2>,
    pub rbars: Vec<Rbar>,
    pub rbe3s: Vec<Rbe3>,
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
    /// `TITLE` of the deck, or empty.
    pub title: String,
    pub sol: u32,
    /// Base structural mesh (grids, SPOINTs, coords, materials, properties, elements, OMITs).
    /// Shared, so that a deck can be cloned to solve it with other settings.
    pub base_model: std::sync::Arc<Model>,
    /// Ordered list of subcases (at least 1; a deck with no explicit `SUBCASE` produces a single default subcase `id = 1`).
    pub subcases: Vec<SubcaseSpec>,
    /// Non-fatal parser warnings to forward into results.
    pub parse_warnings: Vec<String>,
}

/// What results are headed with if the deck has no `TITLE`.
pub const DEFAULT_TITLE: &str = "NASTRAN SOL 103";

impl DeckRequest {
    /// Title of the results of a subcase: that of the deck, or a default one, and the label.
    pub fn title_of(&self, sc: &SubcaseSpec) -> String {
        let title = if self.title.is_empty() { DEFAULT_TITLE } else { &self.title };
        if sc.label.is_empty() { title.to_string() } else { format!("{title} - {}", sc.label) }
    }
}
