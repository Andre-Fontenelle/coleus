//! On-demand data for the interactive result viewer.
//!
//! A solve only stores a [`ViewerHandle`]: a reference to the parsed model as it was before
//! rigid elements are expanded, plus the subcase's `PARAM`s. Everything else here (element
//! table, display topology, strain energies) is built on first request and then cached.

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use nastran_core::{
    CoordKind, DeckRequest, Mat2, Mat8, Mat9, Model, ModelParams, NastranError, Orient, ResolvedGeometry,
    ShellOrient, SolveConfig, SubcaseSpec, USetTable, build_geometry_and_uset,
};
use nastran_elements::{ElemRef, collect_elements, element_dofs, element_quality_warnings, eval_element_with};
use nastran_linalg::{ElemEval, assemble_batched_ema};
use rayon::prelude::*;

use crate::Sol103Result;
use crate::edit::{Changes, edited};
use crate::gpwg::{GpwgResult, compute_gpwg};
use crate::viz::solid_faces;

/// "No such index" in the packed `u32` arrays.
pub const NONE: u32 = u32::MAX;

/// Magic (`"NRVW"`, little-endian) and version of [`ViewerData::pack`].
pub const VIEWER_MAGIC: u32 = u32::from_le_bytes(*b"NRVW");
pub const VIEWER_VERSION: u32 = 1;

/// Element type names; [`ViewerData::elem_type`] indexes this table.
pub const TYPE_NAMES: [&str; 16] = [
    "CBAR", "CBEAM", "CROD", "CONROD", "CELAS1", "CELAS2", "CBUSH", "CQUAD4", "CTRIA3", "CTETRA",
    "CPENTA", "CHEXA", "CONM2", "RBE2", "RBE3", "RBAR",
];

/// Marker kinds: concentrated mass, spring with a free or grounded end, element of zero length.
pub const MARKER_MASS: u32 = 0;
pub const MARKER_GROUNDED: u32 = 1;
pub const MARKER_ZERO_LENGTH: u32 = 2;

/// The parsed input, kept without copying it.
#[derive(Clone, Debug)]
pub enum RetainedModel {
    Deck(Arc<DeckRequest>),
    Model(Arc<Model>),
}

impl Deref for RetainedModel {
    type Target = Model;
    fn deref(&self) -> &Model {
        match self {
            Self::Deck(d) => &d.base_model,
            Self::Model(m) => m,
        }
    }
}

/// Parsed model shared by all subcases of a run, with the display data built from it.
#[derive(Debug)]
pub struct ViewerSource {
    model: RetainedModel,
    config: SolveConfig,
    data: OnceLock<Arc<ViewerData>>,
    build: Mutex<()>,
}

impl ViewerSource {
    pub fn new(model: RetainedModel, config: &SolveConfig) -> Arc<Self> {
        Arc::new(Self {
            model,
            config: config.clone(),
            data: OnceLock::new(),
            build: Mutex::new(()),
        })
    }

    /// Parsed model, with rigid elements still present. Its `params` are the bulk data ones:
    /// use [`ViewerHandle::params`] for the values of a subcase.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The same source with other values on the cards of its model, sharing the display data.
    pub fn with_values(&self, changes: &Changes) -> Result<Arc<Self>, String> {
        let data = self.data().map_err(|e| e.to_string())?;
        let changed = Arc::new(edited(&self.model, changes)?);
        Ok(Arc::new(Self {
            model: match &self.model {
                // The subcases stay, so that results can be solved again.
                RetainedModel::Deck(d) => RetainedModel::Deck(Arc::new(DeckRequest { base_model: changed, ..DeckRequest::clone(d) })),
                RetainedModel::Model(_) => RetainedModel::Model(changed),
            },
            config: self.config.clone(),
            data: OnceLock::from(data),
            build: Mutex::new(()),
        }))
    }

    /// The same source for `deck`, which has the same elements and grids, sharing the display data.
    pub fn with_deck(&self, deck: Arc<DeckRequest>) -> Result<Arc<Self>, NastranError> {
        Ok(Arc::new(Self {
            model: RetainedModel::Deck(deck),
            config: self.config.clone(),
            data: OnceLock::from(self.data()?),
            build: Mutex::new(()),
        }))
    }

    /// Options of the solve.
    pub fn config(&self) -> &SolveConfig {
        &self.config
    }

    fn data(&self) -> Result<Arc<ViewerData>, NastranError> {
        once(&self.data, &self.build, || ViewerData::build(&self.model))
    }

    fn pool(&self) -> Result<rayon::ThreadPool, NastranError> {
        // 0 lets rayon pick one thread per core, like the solver does.
        rayon::ThreadPoolBuilder::new()
            .num_threads(self.config.num_threads.unwrap_or(0))
            .build()
            .map_err(|e| NastranError::fatal_module("VIEWER", format!("rayon pool init failed: {e}")))
    }
}

/// Per-subcase access to the viewer data. Cheap to clone; clones share the caches.
#[derive(Clone, Debug)]
pub struct ViewerHandle {
    source: Arc<ViewerSource>,
    /// Position of the subcase in the deck.
    subcase: usize,
    params: ModelParams,
    energy: Arc<(OnceLock<Arc<StrainEnergy>>, Mutex<()>)>,
}

/// Fill `slot` once. Concurrent callers wait for the first one instead of repeating its work.
fn once<T>(
    slot: &OnceLock<Arc<T>>,
    lock: &Mutex<()>,
    f: impl FnOnce() -> Result<T, NastranError>,
) -> Result<Arc<T>, NastranError> {
    if let Some(v) = slot.get() {
        return Ok(v.clone());
    }
    let _guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(v) = slot.get() {
        return Ok(v.clone());
    }
    let v = Arc::new(f()?);
    Ok(slot.get_or_init(|| v).clone())
}

impl ViewerHandle {
    pub fn new(source: Arc<ViewerSource>, params: ModelParams) -> Self {
        Self { source, subcase: 0, params, energy: Arc::default() }
    }

    pub fn with_subcase(self, subcase: usize) -> Self {
        Self { subcase, ..self }
    }

    /// The deck that `handles` were solved from, with only their subcases. `None` if they are from
    /// different runs.
    pub fn deck_of(handles: &[&Self]) -> Option<DeckRequest> {
        let source = &handles.first()?.source;
        if handles.iter().any(|h| !Arc::ptr_eq(&h.source, source)) {
            return None;
        }
        Some(match &source.model {
            RetainedModel::Deck(d) => DeckRequest {
                title: d.title.clone(),
                sol: d.sol,
                base_model: d.base_model.clone(),
                subcases: handles.iter().map(|h| d.subcases.get(h.subcase).cloned()).collect::<Option<_>>()?,
                parse_warnings: d.parse_warnings.clone(),
            },
            RetainedModel::Model(m) => DeckRequest {
                title: m.title.clone(),
                sol: 103,
                base_model: m.clone(),
                subcases: vec![SubcaseSpec {
                    id: 1,
                    label: String::new(),
                    mpc_sid: None,
                    spc_sid: None,
                    method_sid: None,
                    suport1_sid: None,
                    // These are added to those of the model, and the other fields replace them.
                    spcs: Vec::new(),
                    suports: Vec::new(),
                    mpcs: m.mpcs.clone(),
                    eigrl: m.eigrl,
                    params: m.params,
                    output_requests: m.output_requests.clone(),
                }],
                parse_warnings: Vec::new(),
            },
        })
    }

    pub fn source(&self) -> &Arc<ViewerSource> {
        &self.source
    }

    pub fn params(&self) -> &ModelParams {
        &self.params
    }

    pub fn data(&self) -> Result<Arc<ViewerData>, NastranError> {
        self.source.data()
    }
}

/// Strain energy `0.5 u_e^T K_e u_e` of every element in every mode.
#[derive(Clone, Debug)]
pub struct StrainEnergy {
    pub n_modes: usize,
    /// Row-major `(n_elements, n_modes)`, elements ordered as in [`ViewerData::elem_ids`].
    /// `NaN` for elements without a stiffness matrix (`CONM2`, `RBE2`, `RBAR`, `RBE3`).
    pub values: Vec<f64>,
    /// Sum over the elements, per mode.
    pub totals: Vec<f64>,
}

impl StrainEnergy {
    /// `f64` total of `mode`, then one little-endian `f32` percentage of it per element.
    pub fn pack_mode(&self, mode: usize) -> Vec<u8> {
        let total = self.totals[mode];
        let scale = if total > 0.0 { 100.0 / total } else { 0.0 };
        let mut out = Vec::with_capacity(8 + 4 * self.values.len() / self.n_modes);
        out.extend_from_slice(&total.to_le_bytes());
        for row in self.values.chunks_exact(self.n_modes) {
            out.extend_from_slice(&((row[mode] * scale) as f32).to_le_bytes());
        }
        out
    }
}

impl Sol103Result {
    pub(crate) fn viewer_handle(&self) -> Result<&ViewerHandle, NastranError> {
        self.viewer.as_ref().ok_or_else(|| {
            NastranError::fatal_module(
                "VIEWER",
                "this result does not hold its model; solve with run_sol103_shared or run_sol103_deck_shared.",
            )
        })
    }

    /// Element table and display topology of the parsed model.
    pub fn viewer_data(&self) -> Result<Arc<ViewerData>, NastranError> {
        self.viewer_handle()?.data()
    }

    /// Strain energies if [`Self::strain_energy`] has already completed. Never computes or waits.
    pub fn strain_energy_if_ready(&self) -> Option<Arc<StrainEnergy>> {
        self.viewer.as_ref()?.energy.0.get().cloned()
    }

    /// Strain energies of all elements in all modes, computed on the first call.
    pub fn strain_energy(&self) -> Result<Arc<StrainEnergy>, NastranError> {
        let h = self.viewer_handle()?;
        once(&h.energy.0, &h.energy.1, || {
            let data = h.data()?;
            h.source.pool()?.install(|| self.compute_strain_energy(h, &data))
        })
    }

    fn compute_strain_energy(&self, h: &ViewerHandle, data: &ViewerData) -> Result<StrainEnergy, NastranError> {
        let model = h.source.model();
        let (geom, uset) = unconstrained_geometry(model)?;
        let (ng, nm) = (self.n_g_dofs, self.n_modes);
        if uset.ng != ng {
            return Err(NastranError::fatal_module("VIEWER", "model and mode shapes have different sizes."));
        }
        let mut values = vec![f64::NAN; data.refs.len() * nm];
        if nm > 0 {
            values.par_chunks_mut(nm).zip(&data.refs).try_for_each(|(row, r)| -> Result<(), NastranError> {
                let ViewerElem::Elem(er) = *r else { return Ok(()) };
                let em = eval_element_with(model, &h.params, &geom, &uset, er)?;
                let Some(k) = em.k else { return Ok(()) };
                let mut u = vec![0.0f64; em.dofs.len()];
                for (m, out) in row.iter_mut().enumerate() {
                    let col = &self.phi_g_col_major[m * ng..(m + 1) * ng];
                    for (x, g) in u.iter_mut().zip(&em.dofs) {
                        *x = col[g.as_usize()];
                    }
                    let ku = k.matvec(&u);
                    *out = 0.5 * u.iter().zip(&ku).map(|(a, b)| a * b).sum::<f64>();
                }
                Ok(())
            })?;
        }
        let mut totals = vec![0.0f64; nm];
        if nm > 0 {
            for row in values.chunks_exact(nm).filter(|r| !r[0].is_nan()) {
                totals.iter_mut().zip(row).for_each(|(t, v)| *t += v);
            }
        }
        Ok(StrainEnergy { n_modes: nm, values, totals })
    }
}

/// Grid positions, displacement frames and g-set numbering. They do not depend on constraints,
/// so none are passed: the retained model lacks the subcase's own.
fn unconstrained_geometry(model: &Model) -> Result<(ResolvedGeometry, USetTable), NastranError> {
    let points = Model {
        grids: model.grids.clone(),
        spoint_ids: model.spoint_ids.clone(),
        coords: model.coords.clone(),
        ..Default::default()
    };
    // A strict solve has already rejected singular displacement frames.
    build_geometry_and_uset(&points, false)
}

/// Element of the viewer's table, which unlike [`ElemRef`] includes the rigid ones.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ViewerElem {
    Elem(ElemRef),
    Rbe2(usize),
    Rbar(usize),
    Rbe3(usize),
}

/// Property card an element refers to.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct PropRef {
    pub card: &'static str,
    pub pid: u32,
}

/// Static arrays for display. Grid indices follow the `GRID` order of the model, element
/// indices follow [`Self::elem_ids`] (ascending).
#[derive(Clone, Debug, Default)]
pub struct ViewerData {
    pub grid_ids: Vec<u32>,
    pub grid_cp: Vec<u32>,
    /// CP type: 0 rectangular, 1 cylindrical, 2 spherical.
    pub grid_cp_kind: Vec<u32>,
    /// Coordinates as given on the `GRID` card, in CP (angles in degrees).
    pub grid_xyz_cp: Vec<f64>,
    pub grid_xyz_basic: Vec<f64>,
    pub elem_ids: Vec<u32>,
    /// Index into [`TYPE_NAMES`].
    pub elem_type: Vec<u32>,
    /// Index into [`Self::props`], or [`NONE`].
    pub elem_prop: Vec<u32>,
    /// `conn_ids[conn_offset[e]..conn_offset[e + 1]]` are the grid (or `SPOINT`) IDs of `e`.
    pub conn_offset: Vec<u32>,
    pub conn_ids: Vec<u32>,
    /// Grid index pairs, and the element that owns each line.
    pub lines: Vec<u32>,
    pub line_elem: Vec<u32>,
    /// Grid index triples, and the element that owns each triangle.
    pub tris: Vec<u32>,
    pub tri_elem: Vec<u32>,
    /// Element on the other side of a solid face, or [`NONE`] on the skin. Such a face is only
    /// exposed while that element is hidden.
    pub tri_neighbor: Vec<u32>,
    /// Bit `k` set: the edge from corner `k` to corner `k + 1` is an element edge.
    pub tri_edges: Vec<u32>,
    pub marker_grid: Vec<u32>,
    pub marker_elem: Vec<u32>,
    pub marker_kind: Vec<u32>,
    /// Referenced properties, sorted by ID.
    pub props: Vec<PropRef>,
    refs: Vec<ViewerElem>,
}

/// Type index, property and grids of an element.
fn describe(model: &Model, r: ViewerElem) -> (&'static str, Option<PropRef>, Vec<u32>) {
    let p = |card, pid| Some(PropRef { card, pid });
    let shell = |pid: u32| p(if model.pcomps.contains_key(&pid) { "PCOMP" } else { "PSHELL" }, pid);
    match r {
        ViewerElem::Rbe2(i) => {
            let e = &model.rbe2s[i];
            ("RBE2", None, std::iter::once(e.gn).chain(e.gm.iter().copied()).collect())
        }
        ViewerElem::Rbar(i) => {
            let e = &model.rbars[i];
            ("RBAR", None, vec![e.ga, e.gb])
        }
        ViewerElem::Rbe3(i) => {
            let e = &model.rbe3s[i];
            let ind = e.groups.iter().flat_map(|g| g.grids.iter().copied());
            ("RBE3", None, std::iter::once(e.refgrid).chain(ind).collect())
        }
        ViewerElem::Elem(er) => match er {
            ElemRef::CBar(i) => {
                let e = &model.cbars[i];
                ("CBAR", p("PBAR", e.pid), vec![e.ga, e.gb])
            }
            ElemRef::CBeam(i) => {
                let e = &model.cbeams[i];
                ("CBEAM", p("PBEAM", e.pid), vec![e.ga, e.gb])
            }
            ElemRef::CRod(i) => {
                let e = &model.crods[i];
                match e.pid {
                    Some(pid) => ("CROD", p("PROD", pid), vec![e.ga, e.gb]),
                    None => ("CONROD", None, vec![e.ga, e.gb]),
                }
            }
            ElemRef::CElas(i) => {
                let e = &model.celas[i];
                let grids = std::iter::once(e.g1).chain(e.g2).collect();
                match e.pid {
                    Some(pid) => ("CELAS1", p("PELAS", pid), grids),
                    None => ("CELAS2", None, grids),
                }
            }
            ElemRef::CBush(i) => {
                let e = &model.cbushes[i];
                ("CBUSH", p("PBUSH", e.pid), std::iter::once(e.ga).chain(e.gb).collect())
            }
            ElemRef::CQuad4(i) => {
                let e = &model.cquad4s[i];
                ("CQUAD4", shell(e.pid), e.g.to_vec())
            }
            ElemRef::CTria3(i) => {
                let e = &model.ctria3s[i];
                ("CTRIA3", shell(e.pid), e.g.to_vec())
            }
            ElemRef::CSolid(i) => {
                let e = &model.csolids[i];
                (e.kind.card_name(), p("PSOLID", e.pid), e.nodes.clone())
            }
            ElemRef::Conm2(i) => ("CONM2", None, vec![model.conm2s[i].gid]),
        },
    }
}

impl ViewerData {
    pub fn build(model: &Model) -> Result<Self, NastranError> {
        let (geom, _) = unconstrained_geometry(model)?;
        let g = &model.grids;
        let mut d = Self {
            grid_ids: g.ids.clone(),
            grid_cp: g.cp.clone(),
            grid_cp_kind: g
                .cp
                .iter()
                .map(|&cp| match geom.coord_table.get(cp).map(|c| c.kind) {
                    None | Some(CoordKind::Rectangular) => 0,
                    Some(CoordKind::Cylindrical) => 1,
                    Some(CoordKind::Spherical) => 2,
                })
                .collect(),
            grid_xyz_cp: (0..g.len()).flat_map(|i| [g.x[i], g.y[i], g.z[i]]).collect(),
            grid_xyz_basic: geom.grid_basic_xyz.iter().flatten().copied().collect(),
            conn_offset: vec![0],
            ..Default::default()
        };

        let mut refs: Vec<(u32, ViewerElem)> =
            collect_elements(model)?.into_iter().map(|(id, r)| (id, ViewerElem::Elem(r))).collect();
        refs.extend(model.rbe2s.iter().enumerate().map(|(i, r)| (r.eid, ViewerElem::Rbe2(i))));
        refs.extend(model.rbars.iter().enumerate().map(|(i, r)| (r.eid, ViewerElem::Rbar(i))));
        refs.extend(model.rbe3s.iter().enumerate().map(|(i, r)| (r.eid, ViewerElem::Rbe3(i))));
        refs.sort_by_key(|(id, _)| *id);

        let mut elem_props: Vec<Option<PropRef>> = Vec::with_capacity(refs.len());
        for &(id, r) in &refs {
            let (name, prop, grids) = describe(model, r);
            d.elem_ids.push(id);
            d.elem_type.push(TYPE_NAMES.iter().position(|t| *t == name).expect("listed type") as u32);
            elem_props.push(prop);
            d.conn_ids.extend(grids);
            d.conn_offset.push(d.conn_ids.len() as u32);
            d.refs.push(r);
        }
        d.props = elem_props.iter().flatten().copied().collect();
        d.props.sort_by_key(|p| (p.pid, p.card));
        d.props.dedup();
        let prop_index: HashMap<PropRef, u32> = d.props.iter().enumerate().map(|(i, p)| (*p, i as u32)).collect();
        d.elem_prop = elem_props.iter().map(|p| p.map_or(NONE, |p| prop_index[&p])).collect();

        d.add_topology(model, &geom);
        Ok(d)
    }

    fn add_topology(&mut self, model: &Model, geom: &ResolvedGeometry) {
        let gi = |id: u32| geom.gid_to_idx.get(&id).map(|&i| i as u32);
        let xyz = &geom.grid_basic_xyz;
        let dist = |a: u32, b: u32| {
            let (p, q) = (xyz[a as usize], xyz[b as usize]);
            (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt()
        };
        let mut span = 0.0f64;
        for k in 0..3 {
            let (lo, hi) = xyz.iter().fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p[k]), h.max(p[k])));
            span = span.max(hi - lo);
        }
        // Shorter lines could not be seen or clicked: they get a marker instead.
        let zero_length = 1e-6 * span;

        let spoints: HashSet<u32> = model.spoint_ids.iter().copied().collect();

        // Solid faces by sorted corner set: `(element, corner grids)` of each solid using it.
        let mut faces: HashMap<[u32; 4], Vec<(u32, [u32; 4])>> = HashMap::new();
        for e in 0..self.refs.len() {
            let ids = &self.conn_ids[self.conn_offset[e] as usize..self.conn_offset[e + 1] as usize];
            let grids: Vec<u32> = ids.iter().filter_map(|&id| gi(id)).collect();
            let eu = e as u32;
            if ids.iter().any(|&id| gi(id).is_none() && !spoints.contains(&id)) {
                continue; // a solve rejects this; the model checks list it
            }
            let first_line = self.line_elem.len();
            match self.refs[e] {
                ViewerElem::Elem(ElemRef::CSolid(i)) => {
                    for f in solid_faces(model.csolids[i].kind) {
                        let mut poly = [NONE; 4];
                        f.iter().enumerate().for_each(|(k, &n)| poly[k] = grids[n]);
                        let mut key = poly;
                        key.sort_unstable();
                        faces.entry(key).or_default().push((eu, poly));
                    }
                    continue;
                }
                ViewerElem::Elem(ElemRef::CQuad4(_) | ElemRef::CTria3(_)) => {
                    self.push_face(&grids, eu, NONE);
                    continue;
                }
                ViewerElem::Elem(ElemRef::Conm2(_)) => {
                    self.push_marker(grids[0], eu, MARKER_MASS);
                    continue;
                }
                // Spokes from the first grid (`GN` or `REFGRID`), or a line between two grids.
                _ => {
                    for &g in grids.iter().skip(1) {
                        if dist(grids[0], g) > zero_length {
                            self.lines.extend([grids[0], g]);
                            self.line_elem.push(eu);
                        }
                    }
                }
            }
            if self.line_elem.len() == first_line {
                // Springs between scalar points only have no position and are not drawn.
                match grids.len() {
                    0 => {}
                    1 => self.push_marker(grids[0], eu, MARKER_GROUNDED),
                    _ => self.push_marker(grids[0], eu, MARKER_ZERO_LENGTH),
                }
            }
        }

        // Keep the skin, and both sides of each face between different types or properties.
        let mut shown: Vec<(u32, [u32; 4], u32)> = Vec::new();
        for users in faces.values() {
            if let [(e, poly)] = users[..] {
                shown.push((e, poly, NONE));
                continue;
            }
            let group = |e: u32| (self.elem_type[e as usize], self.elem_prop[e as usize]);
            for &(e, poly) in users {
                if let Some(&(other, _)) = users.iter().find(|(o, _)| group(*o) != group(e)) {
                    shown.push((e, poly, other));
                }
            }
        }
        shown.sort_unstable();
        for (e, poly, other) in shown {
            let n = if poly[3] == NONE { 3 } else { 4 };
            self.push_face(&poly[..n], e, other);
        }
    }

    fn push_marker(&mut self, grid: u32, elem: u32, kind: u32) {
        self.marker_grid.push(grid);
        self.marker_elem.push(elem);
        self.marker_kind.push(kind);
    }

    /// Fan a triangle or quad, flagging the element edges so the diagonal is not outlined.
    fn push_face(&mut self, poly: &[u32], elem: u32, neighbor: u32) {
        let n = poly.len();
        for k in 1..n - 1 {
            self.tris.extend([poly[0], poly[k], poly[k + 1]]);
            self.tri_elem.push(elem);
            self.tri_neighbor.push(neighbor);
            self.tri_edges.push(u32::from(k == 1) | 2 | (u32::from(k == n - 2) << 2));
        }
    }

    /// Index of the element `eid`. A `CONM2` or a rigid element can have the ID of another
    /// element: `card`, such as "CONM2", tells which one is meant. Without it, it is the first.
    pub fn elem_index(&self, eid: u32, card: Option<&str>) -> Option<usize> {
        let first = self.elem_ids.partition_point(|&id| id < eid);
        (first..self.elem_ids.len())
            .take_while(|&e| self.elem_ids[e] == eid)
            .find(|&e| card.is_none_or(|c| TYPE_NAMES[self.elem_type[e] as usize] == c))
    }

    /// All arrays in one little-endian buffer: `u32` header `[magic, version, n_sections, 0]`,
    /// then `n_sections` entries `[id, type, count, byte offset]` (type 0 is `u32`, 1 is `f64`),
    /// then the arrays, 8-byte aligned. Section IDs are the positions in the lists below.
    pub fn pack(&self) -> Vec<u8> {
        let ints: [&[u32]; 17] = [
            &self.grid_ids, &self.grid_cp, &self.grid_cp_kind, &self.elem_ids, &self.elem_type,
            &self.elem_prop, &self.conn_offset, &self.conn_ids, &self.lines, &self.line_elem,
            &self.tris, &self.tri_elem, &self.tri_neighbor, &self.tri_edges, &self.marker_grid,
            &self.marker_elem, &self.marker_kind,
        ];
        let reals: [&[f64]; 2] = [&self.grid_xyz_cp, &self.grid_xyz_basic];
        let n_sections = ints.len() + reals.len();
        let mut head: Vec<u32> = vec![VIEWER_MAGIC, VIEWER_VERSION, n_sections as u32, 0];
        let mut offset = 16 + 16 * n_sections;
        let sizes = ints.iter().map(|a| (0, a.len(), 4)).chain(reals.iter().map(|a| (1, a.len(), 8)));
        for (id, (ty, len, width)) in sizes.enumerate() {
            head.extend([id as u32, ty, len as u32, offset as u32]);
            offset += (len * width).next_multiple_of(8);
        }
        let mut out = Vec::with_capacity(offset);
        head.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
        for a in ints {
            a.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
            out.resize(out.len().next_multiple_of(8), 0);
        }
        for a in reals {
            a.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
        }
        out
    }
}

/// Names of the sections of [`ViewerData::pack`], by section ID.
pub const SECTION_NAMES: [&str; 19] = [
    "grid_ids", "grid_cp", "grid_cp_kind", "elem_ids", "elem_type", "elem_prop", "conn_offset",
    "conn_ids", "lines", "line_elem", "tris", "tri_elem", "tri_neighbor", "tri_edges",
    "marker_grid", "marker_elem", "marker_kind", "grid_xyz_cp", "grid_xyz_basic",
];

// ---------------------------------------------------------------------------
// Values of one element, its property and its materials
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(u32),
    Real(f64),
    Text(String),
}

/// Titled list of card values, e.g. `PSHELL 11`.
#[derive(Clone, Debug)]
pub struct Card {
    pub title: String,
    pub rows: Vec<(String, Value)>,
}

#[derive(Clone, Debug)]
pub struct ElementDetails {
    pub eid: u32,
    pub type_name: &'static str,
    pub pid: Option<u32>,
    pub grids: Vec<u32>,
    /// Values on the element card itself (offsets, `CONM2` mass, inline sections...).
    pub element: Vec<(String, Value)>,
    pub property: Option<Card>,
    pub materials: Vec<Card>,
}

#[derive(Default)]
struct Rows(Vec<(String, Value)>);

impl Rows {
    fn put(&mut self, name: &str, v: Value) -> &mut Self {
        self.0.push((name.to_string(), v));
        self
    }
    fn real(&mut self, name: &str, v: f64) -> &mut Self {
        self.put(name, Value::Real(v))
    }
    fn opt(&mut self, name: &str, v: Option<f64>) -> &mut Self {
        self.put(name, v.map_or_else(|| Value::Text("blank".into()), Value::Real))
    }
    fn int(&mut self, name: &str, v: u32) -> &mut Self {
        self.put(name, Value::Int(v))
    }
    fn text(&mut self, name: &str, v: impl Into<String>) -> &mut Self {
        self.put(name, Value::Text(v.into()))
    }
    fn vec3(&mut self, name: &str, v: [f64; 3]) -> &mut Self {
        self.text(name, format!("({}, {}, {})", v[0], v[1], v[2]))
    }
    /// Only written when it differs from the default zero.
    fn nonzero3(&mut self, name: &str, v: [f64; 3]) -> &mut Self {
        if v != [0.0; 3] { self.vec3(name, v) } else { self }
    }
    fn pins(&mut self, name: &str, mask: u8) -> &mut Self {
        if mask != 0 { self.text(name, comps((1..=6).filter(|c| mask >> (c - 1) & 1 == 1))) } else { self }
    }
}

/// What can be said about a model without solving it.
#[derive(Clone, Debug, Default)]
pub struct ModelChecks {
    pub warnings: Vec<String>,
    /// Mass properties; `None` if they cannot be computed, for which there is a warning.
    pub mass: Option<GpwgResult>,
    /// Grids that no element uses, apart from `CONM2`.
    pub unconnected: Vec<u32>,
}

impl ViewerHandle {
    /// Mass properties, undefined references and unconnected grids of the parsed model.
    pub fn model_checks(&self) -> Result<ModelChecks, NastranError> {
        let data = self.data()?;
        self.source.pool()?.install(|| self.check_model(&data))
    }

    fn check_model(&self, data: &ViewerData) -> Result<ModelChecks, NastranError> {
        let model = self.source.model();
        let mut out = ModelChecks::default();
        let known: HashSet<u32> = model.grids.ids.iter().chain(&model.spoint_ids).copied().collect();
        let mut used: HashSet<u32> = HashSet::new();
        let mut complete: Vec<(u32, ElemRef)> = Vec::new();
        let mut undefined = Vec::new();
        for (e, r) in data.refs.iter().enumerate() {
            let ids = &data.conn_ids[data.conn_offset[e] as usize..data.conn_offset[e + 1] as usize];
            if !matches!(r, ViewerElem::Elem(ElemRef::Conm2(_))) {
                used.extend(ids);
            }
            let name = TYPE_NAMES[data.elem_type[e] as usize];
            if let Some(id) = ids.iter().find(|id| !known.contains(id)) {
                undefined.push(format!("{name} {} references undefined GRID {id}.", data.elem_ids[e]));
            } else if let ViewerElem::Elem(er) = *r {
                complete.push((data.elem_ids[e], er));
            }
        }
        out.unconnected = model.grids.ids.iter().copied().filter(|id| !used.contains(id)).collect();

        let (geom, uset) = unconstrained_geometry(model)?;
        if undefined.is_empty() {
            out.warnings.extend(element_quality_warnings(model, &geom));
        }
        summarize(&mut out.warnings, undefined);

        // The mass the solver would use, from the elements that can be evaluated.
        let mut dofs = Vec::with_capacity(complete.len());
        for &(_, er) in &complete {
            dofs.push(element_dofs(model, &uset, er)?.iter().map(|g| g.as_u32()).collect::<Vec<_>>());
        }
        let failed: Mutex<Vec<(u32, String)>> = Mutex::default();
        let (_, m_gg) = assemble_batched_ema(uset.ng, &dofs, self.params.wtmass, 64 * 1024 * 1024, |i| {
            let (id, er) = complete[i];
            let m = match eval_element_with(model, &self.params, &geom, &uset, er) {
                Ok(em) => em.m.map(|m| m.data).unwrap_or_default(),
                Err(e) => {
                    failed.lock().unwrap_or_else(PoisonError::into_inner).push((id, e.to_string()));
                    Vec::new()
                }
            };
            Ok::<_, NastranError>(ElemEval { dofs: dofs[i].clone(), k_local_flat: Vec::new(), m_local_flat: m })
        })?;
        let mut failed = failed.into_inner().unwrap_or_else(PoisonError::into_inner);
        failed.sort_unstable();
        summarize(&mut out.warnings, failed.into_iter().map(|(_, text)| text).collect());
        match compute_gpwg(model, &self.params, &geom, &uset, &m_gg) {
            Ok(g) => out.mass = Some(g),
            Err(e) => out.warnings.push(e.to_string()),
        }
        Ok(out)
    }
}

/// Add the first few of `items`, and how many more there are.
fn summarize(warnings: &mut Vec<String>, mut items: Vec<String>) {
    const MAX: usize = 10;
    items.dedup();
    let more = items.len().saturating_sub(MAX);
    items.truncate(MAX);
    warnings.append(&mut items);
    if more > 0 {
        warnings.push(format!("{more} more elements have problems like these."));
    }
}

fn comps(c: impl IntoIterator<Item = u8>) -> String {
    c.into_iter().map(|c| c.to_string()).collect()
}

impl ViewerHandle {
    /// Card values of the element at `index` of [`ViewerData::elem_ids`].
    pub fn element_details(&self, index: usize) -> Result<ElementDetails, NastranError> {
        let data = self.data()?;
        let r = *data.refs.get(index).ok_or_else(|| {
            NastranError::fatal_module("VIEWER", format!("element index {index} out of range."))
        })?;
        let model = self.source.model();
        let (type_name, prop, grids) = describe(model, r);
        let mut mids: Vec<u32> = Vec::new();
        let element = element_rows(model, r, &mut mids);
        let property = prop.map(|p| property_card(model, p, &mut mids));
        mids.sort_unstable();
        mids.dedup();
        Ok(ElementDetails {
            eid: data.elem_ids[index],
            type_name,
            pid: prop.map(|p| p.pid),
            grids,
            element,
            property,
            materials: mids.into_iter().filter_map(|mid| material_card(model, mid)).collect(),
        })
    }
}

fn element_rows(model: &Model, r: ViewerElem, mids: &mut Vec<u32>) -> Vec<(String, Value)> {
    let mut o = Rows::default();
    let shell = |o: &mut Rows, orient: ShellOrient, zoffs: f64, t: &[Option<f64>], relative: bool| {
        match orient {
            ShellOrient::Theta(a) => o.real("THETA (deg)", a),
            ShellOrient::Mcid(c) => o.int("MCID", c),
        };
        if zoffs != 0.0 {
            o.real("ZOFFS", zoffs);
        }
        for (k, t) in t.iter().enumerate().filter_map(|(k, t)| t.map(|t| (k, t))) {
            o.real(&format!("T{}{}", k + 1, if relative { " (relative)" } else { "" }), t);
        }
    };
    match r {
        ViewerElem::Rbe2(i) => {
            o.text("CM", comps(model.rbe2s[i].cm.iter().copied()));
        }
        ViewerElem::Rbar(i) => {
            let e = &model.rbars[i];
            o.pins("CNA", e.cna).pins("CNB", e.cnb).pins("CMA", e.cma).pins("CMB", e.cmb);
        }
        ViewerElem::Rbe3(i) => {
            let e = &model.rbe3s[i];
            o.int("REFGRID", e.refgrid).text("REFC", comps(e.refc.iter().copied()));
            for (k, g) in e.groups.iter().enumerate() {
                o.real(&format!("WT{}", k + 1), g.weight);
                o.text(&format!("C{}", k + 1), comps(g.comps.iter().copied()));
            }
        }
        ViewerElem::Elem(er) => match er {
            ElemRef::CBar(i) => {
                let e = &model.cbars[i];
                o.vec3("Orientation", e.v).pins("PA", e.pa).pins("PB", e.pb).nonzero3("WA", e.wa).nonzero3("WB", e.wb);
            }
            ElemRef::CBeam(i) => {
                let e = &model.cbeams[i];
                o.vec3("Orientation", e.v).pins("PA", e.pa).pins("PB", e.pb).nonzero3("WA", e.wa).nonzero3("WB", e.wb);
                for (n, s) in [("SA", e.sa), ("SB", e.sb)] {
                    if let Some(s) = s {
                        o.int(n, s);
                    }
                }
            }
            ElemRef::CRod(i) => {
                if let Some(s) = model.crods[i].inline {
                    mids.push(s.mid);
                    o.int("MID", s.mid).real("A", s.area).real("J", s.j).real("NSM", s.nsm);
                }
            }
            ElemRef::CElas(i) => {
                let e = &model.celas[i];
                if e.pid.is_none() {
                    o.real("K", e.k);
                }
                o.int("C1", e.c1.into());
                if e.g2.is_some() {
                    o.int("C2", e.c2.into());
                } else {
                    o.text("End 2", "grounded");
                }
            }
            ElemRef::CBush(i) => {
                let e = &model.cbushes[i];
                if e.gb.is_none() {
                    o.text("End B", "grounded");
                }
                if let Orient::Vector(v) = e.orient {
                    o.vec3("Orientation", v);
                }
                if let Some(c) = e.cid {
                    o.int("CID", c);
                }
                match e.offset {
                    Some((ocid, s)) => o.int("OCID", ocid).vec3("S1, S2, S3", s),
                    None => o.real("S", e.s),
                };
            }
            ElemRef::CQuad4(i) => {
                let e = &model.cquad4s[i];
                shell(&mut o, e.orient, e.zoffs, &e.corner_t.t, e.corner_t.relative);
            }
            ElemRef::CTria3(i) => {
                let e = &model.ctria3s[i];
                shell(&mut o, e.orient, e.zoffs, &e.corner_t.t[..3], e.corner_t.relative);
            }
            ElemRef::CSolid(_) => {}
            ElemRef::Conm2(i) => {
                let e = &model.conm2s[i];
                o.real("M", e.m).int("CID", e.cid).vec3("CG offset", e.offset);
                o.real("I11", e.ixx).real("I21", e.iyx).real("I22", e.iyy);
                o.real("I31", e.izx).real("I32", e.izy).real("I33", e.izz);
            }
        },
    }
    o.0
}

fn property_card(model: &Model, prop: PropRef, mids: &mut Vec<u32>) -> Card {
    let mut o = Rows::default();
    let pid = &prop.pid;
    // A solve rejects undefined properties, so the lookups below succeed.
    match prop.card {
        "PBAR" => {
            if let Some(p) = model.pbars.get(pid) {
                mids.push(p.mid);
                o.int("MID", p.mid).real("A", p.area).real("I1", p.iz).real("I2", p.iy).real("I12", p.i12);
                o.real("J", p.j).opt("K1", p.k1).opt("K2", p.k2).real("NSM", p.nsm);
            }
        }
        "PBEAM" => {
            if let Some(p) = model.pbeams.get(pid) {
                mids.push(p.mid);
                o.int("MID", p.mid).real("A", p.area).real("I1", p.i1).real("I2", p.i2).real("I12", p.i12);
                o.real("J", p.j).real("K1", p.k1).real("K2", p.k2).real("NSM", p.nsm).real("NSI", p.nsi);
                o.real("CW", p.cw).real("M1", p.m1).real("M2", p.m2).real("N1", p.n1).real("N2", p.n2);
                if p.averaged {
                    o.text("Tapered", "averages over the length");
                }
            }
        }
        "PROD" => {
            if let Some(p) = model.prods.get(pid) {
                mids.push(p.mid);
                o.int("MID", p.mid).real("A", p.area).real("J", p.j).real("NSM", p.nsm);
            }
        }
        "PELAS" => {
            if let Some(p) = model.pelas.get(pid) {
                o.real("K", p.k).real("GE", p.ge);
            }
        }
        "PBUSH" => {
            if let Some(p) = model.pbushes.get(pid) {
                for (i, k) in p.k.iter().enumerate() {
                    o.real(&format!("K{}", i + 1), *k);
                }
                o.real("M", p.m);
            }
        }
        "PSHELL" => {
            if let Some(p) = model.pshells.get(pid) {
                for (n, mid) in [("MID1", p.mid1), ("MID2", p.mid2), ("MID3", p.mid3), ("MID4", p.mid4)] {
                    if let Some(mid) = mid {
                        mids.push(mid);
                        o.int(n, mid);
                    }
                }
                o.real("T", p.t).real("12I/T^3", p.bend_ratio).real("TS/T", p.ts_t).real("NSM", p.nsm);
                o.opt("Z1", p.z1).opt("Z2", p.z2);
            }
        }
        "PCOMP" => {
            if let Some(p) = model.pcomps.get(pid) {
                o.opt("Z0", p.z0).real("NSM", p.nsm).real("Total T", p.plies.iter().map(|p| p.t).sum());
                for (i, ply) in p.plies.iter().enumerate() {
                    mids.push(ply.mid);
                    o.text(&format!("Ply {}", i + 1), format!("MID {}, T {}, {}°", ply.mid, ply.t, ply.theta_deg));
                }
            }
        }
        _ => {
            if let Some(p) = model.psolids.get(pid) {
                mids.push(p.mid);
                o.int("MID", p.mid);
                match p.cordm {
                    Some(-1) => drop(o.text("CORDM", "element")),
                    Some(cid) => drop(o.text("CORDM", cid.to_string())),
                    None => {}
                }
            }
        }
    }
    Card { title: format!("{} {}", prop.card, prop.pid), rows: o.0 }
}

fn material_card(model: &Model, mid: u32) -> Option<Card> {
    let mut o = Rows::default();
    let card = if let Some(m) = model.materials.get(&mid) {
        o.real("E", m.e).opt("G", m.shear_modulus().ok()).real("NU", m.nu).real("RHO", m.rho);
        "MAT1"
    } else if let Some(m) = model.mat2s.get(&mid) {
        for (name, v) in Mat2::NAMES.iter().zip(m.g) {
            o.real(name, v);
        }
        o.real("RHO", m.rho);
        "MAT2"
    } else if let Some(m) = model.mat9s.get(&mid) {
        for (name, v) in Mat9::NAMES.iter().zip(m.g) {
            o.real(name, v);
        }
        o.real("RHO", m.rho);
        "MAT9"
    } else {
        let Mat8 { e1, e2, nu12, g12, g1z, g2z, rho, .. } = *model.mat8s.get(&mid)?;
        o.real("E1", e1).real("E2", e2).real("NU12", nu12).real("G12", g12);
        o.opt("G1Z", g1z).opt("G2Z", g2z).real("RHO", rho);
        "MAT8"
    };
    Some(Card { title: format!("{card} {mid}"), rows: o.0 })
}
