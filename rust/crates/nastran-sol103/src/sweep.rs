//! SOL 103 modes over many values of one or two material properties, from a few full solves.
//!
//! The mode shapes of a few full solves (the anchors) span a small subspace `V`. At any other
//! point the real `K_aa` and `M_aa` are assembled and projected, and the small problem
//! `(V^T K V) q = lambda (V^T M V) q` is solved in place of Step 8. Nothing is interpolated, so
//! elements that are not linear in the material values (beams with shear flexibility) need no
//! special care.
//!
//! [`run_sweep`] does this for a grid of values. [`SweepResult::result`] then gives the normal
//! result of any point, by running the other steps with its modes. See `docs/reduced_basis_sweep.md`.

use std::sync::Arc;

use faer::{Mat, MatRef, Par, Side};
use nastran_core::{
    CancellationToken, DeckRequest, GIdx, Mat1, Mat8, Model, NastranError, NoProgress, ProgressEvent, ProgressSink,
    ResolvedGeometry, SolveConfig, SturmStatus, USetTable,
};
use nastran_linalg::par_mat::{SymEigen, mul, sym_eigen, thread_pool, tmul};
use nastran_linalg::{
    Csc, FaerSpdCholesky, FaerSymbolic, ReadOutput, SpdFactor, SymCsc, UnionSymPattern, default_core_ordering,
    symmetrize_dense,
};

use crate::edit::{CardEdit, Changes, card_values, edited};
use crate::viewer::{ViewerHandle, ViewerSource};
use crate::viz::{build_output_geometry, translations_basic};
use crate::{
    GpwgResult, OutputGeometry, Prog, Sol103Result, SparseSmpResult, assemble_steps1_to_4, gpsp_sce,
    materialize_subcase, read_modes, smp, solve_steps5_to_12,
};

/// Directions with less than this share of a unit-energy mode shape (squared) are dropped.
const DROP_TOL: f64 = 1e-10;
/// Modes that every full solve finds beyond those wanted, as they can move into the range elsewhere.
const EXTRA_MODES: usize = 5;
/// Basis growth steps at one point before a full solve is used.
const MAX_STEPS: usize = 8;
/// Shapes less alike than this are never taken for the same mode.
const MIN_MAC: f64 = 0.3;
/// The shift `sigma`, relative to the highest eigenvalue at the reference. It is negative.
const SHIFT: f64 = -1e-3;

/// Eigenvalues below this are zero: 1e-8 of the highest at the reference.
fn zero_below(sigma: f64) -> f64 {
    1e-8 * sigma / SHIFT
}

fn fatal(msg: impl Into<String>) -> NastranError {
    NastranError::fatal_2101("SWEEP", msg.into())
}

/// A value on a material card, such as `E` of `MAT1 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Property {
    /// `MAT1` or `MAT8`.
    pub card: String,
    pub id: u32,
    pub name: String,
}

impl Property {
    /// The value in `model`: for a blank field, what the solver uses instead.
    pub fn value(&self, model: &Model) -> Result<f64, NastranError> {
        if self.card != "MAT1" && self.card != "MAT8" {
            return Err(fatal(format!("{self}: only values of MAT1 and MAT8 cards can be varied.")));
        }
        let values = card_values(model, &self.card, self.id).ok_or_else(|| fatal(format!("there is no {} {}.", self.card, self.id)))?;
        let v = values.iter().find(|v| v.name == self.name).ok_or_else(|| {
            let names: Vec<&str> = values.iter().map(|v| v.name.as_str()).collect();
            fatal(format!("{} has no value {}, only {}.", self.card, self.name, names.join(", ")))
        })?;
        v.value.or(v.implied).ok_or_else(|| fatal(format!("{self} is blank, which makes it rigid; give it a value in the deck first.")))
    }
}

impl std::fmt::Display for Property {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} of {} {}", self.name, self.card, self.id)
    }
}

/// The changes to the cards of `model` that set `properties` to `at`, and nothing else: on a `MAT1` with a blank `E` or
/// `NU`, that one would follow the others, so these state all three constants.
pub fn edits(model: &Model, properties: &[Property], at: &[f64]) -> Changes {
    let mut cards: Vec<CardEdit> = Vec::new();
    for (p, v) in properties.iter().zip(at) {
        let i = cards.iter().position(|c| c.card == p.card && c.id == p.id).unwrap_or_else(|| {
            let derived = p.card == "MAT1" && model.materials.get(&p.id).is_some_and(|m| m.derived.is_some());
            let all = if derived { card_values(model, &p.card, p.id) } else { None }.into_iter().flatten();
            let constants = all.filter(|v| v.name != "RHO").map(|v| (v.name, v.value.or(v.implied)));
            cards.push(CardEdit { card: p.card.clone(), id: p.id, values: constants.collect() });
            cards.len() - 1
        });
        let values = &mut cards[i].values;
        values.retain(|(name, _)| *name != p.name);
        values.push((p.name.clone(), Some(*v)));
    }
    Changes { cards, ..Changes::default() }
}

/// Modes at one point, on the a-set, `phi^T M phi = 1`.
#[derive(Clone, Debug)]
pub struct SweepModes {
    /// All that Step 8 reports, with the shapes in `phi_a`.
    pub read: ReadOutput,
    /// The same shapes in terms of the basis, which may have gained columns since: missing rows
    /// are zero. Empty for [`MaterialSweep::full`], whose shapes are not in the basis.
    pub q: Mat<f64>,
    /// Estimated relative error of each eigenvalue. The frequency has half of it. Zero for a
    /// full solve.
    pub error: Vec<f64>,
}

impl SweepModes {
    pub fn frequencies_hz(&self) -> Vec<f64> {
        self.read.eigenvalues.iter().map(|l| l.max(0.0).sqrt() / std::f64::consts::TAU).collect()
    }

    pub fn max_error(&self) -> f64 {
        self.error.iter().fold(0.0, |a, &b| a.max(b))
    }

    /// A full solve whose Sturm count proves that no mode is missing.
    pub fn certified(&self) -> bool {
        self.read.sturm_status == SturmStatus::Verified
    }

    /// Keep the lowest `n` modes. They stay certified: none is missing below the last one.
    fn truncate(&mut self, n: usize) {
        let r = &mut self.read;
        if n >= r.eigenvalues.len() {
            return;
        }
        r.eigenvalues.truncate(n);
        r.is_rigid_body.truncate(n);
        r.is_negative_eig.truncate(n);
        r.residuals.truncate(n);
        r.extraction_order.truncate(n);
        // Ranks among the modes that are left.
        let old = r.extraction_order.clone();
        r.extraction_order = old.iter().map(|a| 1 + old.iter().filter(|b| *b < a).count()).collect();
        r.phi_a = r.phi_a.subcols(0, n).to_owned();
        self.error.truncate(n);
        if self.q.ncols() > n {
            self.q = self.q.subcols(0, n).to_owned();
        }
    }
}

struct Assembled {
    model: Model,
    geom: ResolvedGeometry,
    uset: USetTable,
    g_m: Csc,
    gpwg: GpwgResult,
    smp: SparseSmpResult,
}

/// Reduced basis of one model, grown by [`Self::add_anchor`] and
/// [`Self::reduced_to_tol`]. A point `at` has one value per property.
pub struct MaterialSweep {
    model: Model,
    properties: Vec<Property>,
    /// Where the basis started, and the material that `c_aa` was assembled with.
    reference: Vec<f64>,
    /// Whether one of the properties is a density, which changes the mass matrix.
    mass_varies: bool,
    config: SolveConfig,
    token: CancellationToken,
    par: Par,
    n_modes: usize,
    n_extra: usize,
    a_global: Vec<GIdx>,
    uset: USetTable,
    /// Dependent DOFs of MPCs and rigid elements; independent of the materials, like `geometry`.
    g_m: Csc,
    geometry: OutputGeometry,
    /// Mass matrix at the reference.
    m_aa: SymCsc<u32>,
    sigma: f64,
    /// `K_aa - sigma M_aa` at the reference. Its norm sees DOFs without mass, which `M` does
    /// not, so it is the inner product of the basis.
    c_aa: SymCsc<u32>,
    c_fac: FaerSpdCholesky,
    v: Mat<f64>,
    /// `V^T M V` at the reference.
    m_r: Mat<f64>,
    /// Rigid-body modes in terms of the basis. They are the same at every point.
    rigid: Mat<f64>,
    n_anchors: usize,
}

/// `K` and `M` at a point, times the basis and projected on it. No mass if it is that of the reference.
struct Projected {
    at: Vec<f64>,
    k_aa: SymCsc<u32>,
    m_aa: Option<SymCsc<u32>>,
    kv: Mat<f64>,
    k_r: Mat<f64>,
    m_r: Option<Mat<f64>>,
}

impl MaterialSweep {
    /// Prepare a sweep for the lowest `n_modes` modes. Every anchor solves `n_extra` more, for
    /// modes that move into the wanted range elsewhere. `reference` is the first anchor.
    ///
    /// `model` must have its rigid elements expanded, as [`crate::materialize_subcase`] or
    /// [`nastran_core::model_with_rigid_mpcs`] do. Call this and the other methods inside the
    /// `rayon` pool that `par` refers to.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: Model,
        properties: &[Property],
        reference: &[f64],
        n_modes: usize,
        n_extra: usize,
        config: &SolveConfig,
        token: &CancellationToken,
        par: Par,
    ) -> Result<(Self, SweepModes), NastranError> {
        for p in properties {
            p.value(&model)?;
        }
        if n_modes == 0 {
            return Err(fatal("the number of modes must be at least 1."));
        }
        if model.eigrl.v1.is_some() || model.eigrl.v2.is_some() {
            return Err(fatal("a sweep finds a number of lowest modes, not those in a frequency range (EIGRL V1, V2)."));
        }

        let base = assemble(&model, properties, reference, config, token)?;
        if !base.smp.o_global.is_empty() {
            return Err(fatal("OMIT is not supported: Guyan reduction makes the mass depend on the stiffness."));
        }
        let mut modes = solve_full(&base, n_modes + n_extra, config, token, par)?;

        // Below every eigenvalue of a stable structure, and far enough from 0 for a free one.
        let top = modes.read.eigenvalues.last().copied().unwrap_or(0.0);
        if top <= 0.0 {
            return Err(fatal("the model has no elastic mode among those requested."));
        }
        let sigma = SHIFT * top;
        let union = UnionSymPattern::build(&base.smp.k_aa, &base.smp.m_aa);
        let c_aa = union.build_shifted(&base.smp.k_aa, &base.smp.m_aa, sigma, None);
        let symbolic = FaerSymbolic::analyze(&c_aa, default_core_ordering())?;
        let c_fac = FaerSpdCholesky::factorize(symbolic, &c_aa, par, config.memory_budget_bytes)?;

        let na = c_aa.nrows;
        let geometry = build_output_geometry(&base.model, &base.geom, &base.uset)?;
        let mut sweep = Self {
            model,
            properties: properties.to_vec(),
            reference: reference.to_vec(),
            mass_varies: properties.iter().any(|p| p.name == "RHO"),
            config: config.clone(),
            token: token.clone(),
            par,
            n_modes,
            n_extra,
            a_global: base.smp.a_global,
            uset: base.uset,
            g_m: base.g_m,
            geometry,
            m_aa: base.smp.m_aa,
            sigma,
            c_aa,
            c_fac,
            v: Mat::zeros(na, 0),
            m_r: Mat::zeros(0, 0),
            rigid: Mat::zeros(0, 0),
            n_anchors: 0,
        };
        sweep.enrich(modes.read.phi_a.as_ref())?;
        sweep.n_anchors += 1;
        modes.q = sweep.in_basis(&modes.read.phi_a);
        // Before the cut to `n_modes`, which may leave out some of the rigid-body modes: elsewhere,
        // the lowest ones may be any mix of them all.
        let rigid: Vec<usize> = (0..modes.q.ncols()).filter(|&j| modes.read.is_rigid_body[j]).collect();
        sweep.rigid = Mat::from_fn(modes.q.nrows(), rigid.len(), |i, j| modes.q[(i, rigid[j])]);
        modes.truncate(n_modes);
        Ok((sweep, modes))
    }

    pub fn n_dofs(&self) -> usize {
        self.v.nrows()
    }

    pub fn basis_size(&self) -> usize {
        self.v.ncols()
    }

    pub fn n_anchors(&self) -> usize {
        self.n_anchors
    }

    /// Full solve at `at`. Does not change the basis.
    pub fn full(&self, at: &[f64]) -> Result<SweepModes, NastranError> {
        self.full_with(at, self.n_modes)
    }

    fn full_with(&self, at: &[f64], nd: usize) -> Result<SweepModes, NastranError> {
        solve_full(&self.assemble_same_dofs(at)?, nd, &self.config, &self.token, self.par)
    }

    /// Full solve at `at`, whose mode shapes are added to the basis.
    pub fn add_anchor(&mut self, at: &[f64]) -> Result<SweepModes, NastranError> {
        let mut modes = self.full_with(at, self.n_modes + self.n_extra)?;
        self.enrich(modes.read.phi_a.as_ref())?;
        self.n_anchors += 1;
        modes.truncate(self.n_modes);
        modes.q = self.in_basis(&modes.read.phi_a);
        Ok(modes)
    }

    /// Reduced solve at `at` with the basis as it is, with an error estimate per mode.
    pub fn reduced(&self, at: &[f64]) -> Result<SweepModes, NastranError> {
        Ok(self.project(&self.projected(at)?)?.0)
    }

    /// Reduced solve at `at` that grows the basis until every estimated relative eigenvalue error
    /// is at most `tol`. Returns the number of growth steps; the caller must check the error, as
    /// it can still be above `tol` after `max_steps`.
    ///
    /// Each step adds `C^-1 r` for the modes with a large residual `r`, which costs one solve
    /// with the stored factor (a block Davidson step). It cannot find a mode the basis knows
    /// nothing about; only the Sturm counts of the anchors speak for completeness.
    pub fn reduced_to_tol(&mut self, at: &[f64], tol: f64, max_steps: usize) -> Result<(SweepModes, usize), NastranError> {
        let mut p = self.projected(at)?;
        for step in 0.. {
            let (modes, z) = self.project(&p)?;
            // Modes slightly below the limit are added too, or they would need the next step.
            let bad: Vec<usize> = (0..modes.error.len()).filter(|&j| modes.error[j] > 0.1 * tol).collect();
            if step == max_steps || modes.max_error() <= tol {
                return Ok((modes, step));
            }
            let r0 = self.v.ncols();
            self.enrich(Mat::from_fn(z.nrows(), bad.len(), |i, j| z[(i, bad[j])]).as_ref())?;
            let new = self.v.subcols(r0, self.v.ncols() - r0);
            let k_new = times(&p.k_aa, new);
            append_cols(&mut p.kv, &k_new);
            p.k_r = bordered(&p.k_r, &tmul(self.v.as_ref(), k_new.as_ref()));
            if let (Some(m_aa), Some(m_r)) = (&p.m_aa, &mut p.m_r) {
                *m_r = bordered(m_r, &tmul(self.v.as_ref(), times(m_aa, new).as_ref()));
            }
        }
        unreachable!()
    }

    fn projected(&self, at: &[f64]) -> Result<Projected, NastranError> {
        let smp = self.assemble_same_dofs(at)?.smp;
        let onto_basis = |av: &Mat<f64>| symmetrize_dense(tmul(self.v.as_ref(), av.as_ref()).as_ref());
        let kv = times(&smp.k_aa, self.v.as_ref());
        let m_aa = self.mass_varies.then_some(smp.m_aa);
        Ok(Projected {
            at: at.to_vec(),
            k_r: onto_basis(&kv),
            m_r: m_aa.as_ref().map(|m| onto_basis(&times(m, self.v.as_ref()))),
            k_aa: smp.k_aa,
            m_aa,
            kv,
        })
    }

    /// Solve the reduced problem. Also returns `C^-1 r` per mode.
    fn project(&self, p: &Projected) -> Result<(SweepModes, Mat<f64>), NastranError> {
        let na = self.v.nrows();
        let m_aa = p.m_aa.as_ref().unwrap_or(&self.m_aa);
        let (eigenvalues, q) = small_eigh(&p.k_r, p.m_r.as_ref().unwrap_or(&self.m_r), self.sigma, self.n_modes)?;
        let n = eigenvalues.len();
        let phi_a = mul(self.v.as_ref(), q.as_ref());

        // With r = K phi - lambda M phi, the eigenvalue is too high by about r^T K^-1 r, and K is
        // at least `weakest` times that of the reference, whose factor is at hand.
        let mut res = mul(p.kv.as_ref(), q.as_ref());
        let m_phi = times(m_aa, phi_a.as_ref());
        for j in 0..n {
            for i in 0..na {
                res[(i, j)] -= eigenvalues[j] * m_phi[(i, j)];
            }
        }
        let mut z = res.clone();
        self.c_fac.solve_in_place(z.as_mut())?;
        let weakest = self.weakest(&p.at)?;
        let (k_norm, m_norm) = (frobenius(&p.k_aa), frobenius(m_aa));
        let column = |a: &Mat<f64>, b: &Mat<f64>, j: usize| (0..na).map(|i| a[(i, j)] * b[(i, j)]).sum::<f64>();
        let zero = zero_below(self.sigma);
        // A relative error means nothing for a rigid-body mode; the shift gives it a scale.
        let size = |l: f64| if l.abs() <= zero { l - self.sigma } else { l.abs() };
        let error: Vec<f64> =
            (0..n).map(|j| column(&res, &z, j).max(0.0) / (weakest * size(eigenvalues[j]))).collect();
        // The same measure as that of a full solve.
        let residuals = (0..n).map(|j| {
            let scale = (k_norm + eigenvalues[j].abs() * m_norm) * column(&phi_a, &phi_a, j).sqrt();
            column(&res, &res, j).sqrt() / scale.max(1e-300)
        });

        let (rigid_shapes, m_rigid) = (self.rigid.ncols(), self.m_r.submatrix(0, 0, q.nrows(), self.rigid.nrows()) * &self.rigid);
        let on_rigid = q.transpose() * &m_rigid;
        let is_rigid = |j: usize| {
            let share: f64 = (0..rigid_shapes).map(|i| on_rigid[(j, i)].powi(2)).sum();
            eigenvalues[j].abs() <= zero && share > 0.5 * self.reference_mass(&q, j)
        };
        let worst = 0.5 * error.iter().fold(0.0f64, |a, &b| a.max(b));
        let read = ReadOutput {
            extraction_order: (1..=n).collect(),
            solver_used: format!("Reduced basis of {} shapes from {} full solves", self.basis_size(), self.n_anchors),
            shift_used: self.sigma,
            sturm_low_count: 0,
            sturm_high_count: None,
            sturm_high_shift: None,
            sturm_status: SturmStatus::Uncertified,
            sturm_detail: format!("Point of a material sweep, solved with a reduced basis; estimated relative error of the frequencies up to {worst:.1e}."),
            is_rigid_body: (0..n).map(is_rigid).collect(),
            is_negative_eig: eigenvalues.iter().map(|l| *l < -zero).collect(),
            residuals: residuals.collect(),
            eigenvalues,
            phi_a,
        };
        Ok((SweepModes { read, q, error }, z))
    }

    /// `q_j^T M q_j` with the mass matrix of the reference.
    fn reference_mass(&self, q: &Mat<f64>, j: usize) -> f64 {
        let mq = self.m_r.submatrix(0, 0, q.nrows(), q.nrows()) * q.col(j);
        (0..q.nrows()).map(|i| q[(i, j)] * mq[i]).sum()
    }

    /// Lower bound of the stiffness of any element at `at`, relative to the reference.
    fn weakest(&self, at: &[f64]) -> Result<f64, NastranError> {
        let materials = |at: &[f64]| edited(&materials_only(&self.model), &edits(&self.model, &self.properties, at)).map_err(fatal);
        let (here, there) = (materials(at)?, materials(&self.reference)?);
        // Elements of other materials do not change.
        let mut out = 1.0f64;
        for p in &self.properties {
            out = out.min(match p.card.as_str() {
                "MAT1" => mat1_ratio(&here.materials[&p.id], &there.materials[&p.id])?,
                _ => mat8_ratio(&here.mat8s[&p.id], &there.mat8s[&p.id]),
            });
        }
        Ok(out)
    }

    /// Smallest cosine between each mode of `exact` and the nearby modes of `reduced`, in the
    /// inner product of the reference's mass matrix, which must be that of the point too. Modes closer than `rel_gap` in eigenvalue may mix freely, so each one
    /// is compared with the whole group.
    pub fn shape_agreement(&self, exact: &SweepModes, reduced: &SweepModes, rel_gap: f64) -> Vec<f64> {
        let m_phi = times(&self.m_aa, reduced.read.phi_a.as_ref());
        let mac = tmul(exact.read.phi_a.as_ref(), m_phi.as_ref());
        (0..mac.nrows())
            .map(|i| {
                let li = exact.read.eigenvalues[i];
                (0..mac.ncols())
                    .filter(|&j| (reduced.read.eigenvalues[j] - li).abs() <= rel_gap * li.abs().max(self.sigma.abs()))
                    .map(|j| mac[(i, j)] * mac[(i, j)])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }

    /// Coefficients of shapes that lie in the basis, which is orthonormal in `C`.
    fn in_basis(&self, phi_a: &Mat<f64>) -> Mat<f64> {
        tmul(self.v.as_ref(), times(&self.c_aa, phi_a.as_ref()).as_ref())
    }

    /// Cosines between the modes of two points (rows: `a`), in the inner product of the
    /// reference's mass matrix: the square root of the MAC, up to its sign.
    pub fn overlap(&self, a: &SweepModes, b: &SweepModes) -> Mat<f64> {
        let raw = a.q.transpose() * (self.m_r.submatrix(0, 0, a.q.nrows(), b.q.nrows()) * &b.q);
        let norms = |x: &SweepModes| (0..x.q.ncols()).map(|j| self.reference_mass(&x.q, j).max(1e-300).sqrt()).collect::<Vec<_>>();
        let (na, nb) = (norms(a), norms(b));
        Mat::from_fn(raw.nrows(), raw.ncols(), |i, j| raw[(i, j)] / (na[i] * nb[j]))
    }

    /// Translations of every grid in the basic frame, `3 n_grids` per basis shape. The shape of a
    /// mode is their sum weighted by its column of [`SweepModes::q`].
    pub fn basis_translations(&self) -> Vec<f32> {
        let uset = &self.uset;
        let mut n_loc = vec![usize::MAX; uset.ng];
        uset.n_set.iter().enumerate().for_each(|(i, g)| n_loc[g.as_usize()] = i);
        let mut out = Vec::with_capacity(3 * self.geometry.grid_ids.len() * self.v.ncols());
        for j in 0..self.v.ncols() {
            let mut u_n = Mat::<f64>::zeros(uset.n_set.len(), 1);
            let mut u_g = vec![0.0; uset.ng];
            for (i, g) in self.a_global.iter().enumerate() {
                u_n[(n_loc[g.as_usize()], 0)] = self.v[(i, j)];
                u_g[g.as_usize()] = self.v[(i, j)];
            }
            let mut u_m = Mat::<f64>::zeros(uset.m_set.len(), 1);
            if !uset.m_set.is_empty() {
                self.g_m.spmv_dense(u_n.as_ref(), u_m.as_mut());
            }
            uset.m_set.iter().enumerate().for_each(|(i, g)| u_g[g.as_usize()] = u_m[(i, 0)]);
            out.extend(translations_basic(&self.geometry, &u_g).iter().flatten().map(|&x| x as f32));
        }
        out
    }

    fn assemble_same_dofs(&self, at: &[f64]) -> Result<Assembled, NastranError> {
        let a = assemble(&self.model, &self.properties, at, &self.config, &self.token)?;
        if a.smp.a_global != self.a_global {
            return Err(fatal(format!(
                "AUTOSPC constrains other DOFs with {} than with {}, so their modes cannot share a basis. Constrain those DOFs with SPC.",
                describe(&self.properties, at),
                describe(&self.properties, &self.reference),
            )));
        }
        Ok(a)
    }

    /// Append the part of `shapes` that `V` does not have yet, `C`-orthonormal.
    fn enrich(&mut self, shapes: MatRef<'_, f64>) -> Result<(), NastranError> {
        let w = orthonormal_part(&self.c_aa, &self.v, shapes)?;
        append_cols(&mut self.v, &w);
        self.m_r = bordered(&self.m_r, &tmul(self.v.as_ref(), times(&self.m_aa, w.as_ref()).as_ref()));
        Ok(())
    }
}

/// The part of `shapes` that is not in the span of `v`, orthonormal in `c`, as `v` is.
fn orthonormal_part(c: &SymCsc<u32>, v: &Mat<f64>, shapes: MatRef<'_, f64>) -> Result<Mat<f64>, NastranError> {
    let mut w = shapes.to_owned();
    let cw = times(c, shapes);
    for j in 0..w.ncols() {
        let n2: f64 = (0..w.nrows()).map(|i| w[(i, j)] * cw[(i, j)]).sum();
        let f = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
        for i in 0..w.nrows() {
            w[(i, j)] *= f;
        }
    }
    for _ in 0..2 {
        let coef = tmul(v.as_ref(), times(c, w.as_ref()).as_ref());
        w -= mul(v.as_ref(), coef.as_ref());
    }
    // The first pass drops directions, the second removes the round-off it amplified.
    for tol in [DROP_TOL, 0.0] {
        let gram = symmetrize_dense(tmul(w.as_ref(), times(c, w.as_ref()).as_ref()).as_ref());
        let eig = gram.self_adjoint_eigen(Side::Lower).map_err(|_| eig_failed())?;
        let s = eig.S().column_vector();
        let keep: Vec<usize> = (0..w.ncols()).filter(|&i| s[i] > tol).collect();
        let u = Mat::<f64>::from_fn(w.ncols(), keep.len(), |i, j| eig.U()[(i, keep[j])] / s[keep[j]].sqrt());
        w = mul(w.as_ref(), u.as_ref());
    }
    Ok(w)
}

/// Improve the modes of a sweep until they pass the residual limit of a normal solve, with the
/// factor of the point's own `K - sigma M`. `None` if they do not get there.
///
/// The error of a shape is about the square root of that of its frequency, and stresses and
/// reactions have more of it still. So modes that are good enough for a table of frequencies are
/// not yet good enough for data recovery.
///
/// `sigma` is the shift of the sweep. Puts `symbolic` back for the normal Step 8.
pub(crate) fn refined(
    (read, sigma): (ReadOutput, f64),
    smp: &SparseSmpResult,
    union: &UnionSymPattern,
    symbolic: &mut Option<FaerSymbolic>,
    config: &SolveConfig,
    par: Par,
) -> Result<Option<ReadOutput>, NastranError> {
    let Some(s) = symbolic.take() else { return Ok(None) };
    let c = union.build_shifted(&smp.k_aa, &smp.m_aa, sigma, None);
    let factor = FaerSpdCholesky::factorize(s, &c, par, config.memory_budget_bytes)?;
    let out = refine_with(read, smp, sigma, &c, &factor);
    *symbolic = Some(factor.into_symbolic());
    out
}

fn refine_with(
    mut read: ReadOutput,
    smp: &SparseSmpResult,
    sigma: f64,
    c: &SymCsc<u32>,
    factor: &FaerSpdCholesky,
) -> Result<Option<ReadOutput>, NastranError> {
    /// Residual relative to the inertia force of the mode, as in Step 8.
    const LIMIT: f64 = 1e-6;
    /// Residual relative to the norms of the matrices that is only round-off.
    const ROUND_OFF: f64 = 1e-13;
    let (k, m) = (&smp.k_aa, &smp.m_aa);
    let (na, n) = (k.nrows, read.eigenvalues.len());
    let zero = zero_below(sigma);
    let (k_norm, m_norm) = (frobenius(k), frobenius(m));
    let norm = |a: &Mat<f64>, j: usize| a.col(j).norm_l2();

    let mut v = orthonormal_part(c, &Mat::zeros(na, 0), read.phi_a.as_ref())?;
    let (mut kv, mut mv) = (times(k, v.as_ref()), times(m, v.as_ref()));
    for _ in 0..=MAX_STEPS {
        let project = |av: &Mat<f64>| symmetrize_dense(tmul(v.as_ref(), av.as_ref()).as_ref());
        let (eigenvalues, q) = small_eigh(&project(&kv), &project(&mv), sigma, n)?;
        if eigenvalues.len() < n {
            return Ok(None);
        }
        let turned = |a: &Mat<f64>| mul(a.as_ref(), q.as_ref());
        let (phi, mut res, m_phi) = (turned(&v), turned(&kv), turned(&mv));
        for j in 0..n {
            for i in 0..na {
                res[(i, j)] -= eigenvalues[j] * m_phi[(i, j)];
            }
        }
        let mut bad = Vec::new();
        for j in 0..n {
            let l = eigenvalues[j].abs();
            read.residuals[j] = norm(&res, j) / ((k_norm + l * m_norm) * norm(&phi, j)).max(1e-300);
            let relative = norm(&res, j) / (l * norm(&m_phi, j)).max(1e-300);
            if read.residuals[j] > ROUND_OFF && (relative > LIMIT || l <= zero) {
                bad.push(j);
            }
        }
        if bad.is_empty() {
            (read.eigenvalues, read.phi_a) = (eigenvalues, phi);
            return Ok(Some(read));
        }
        let mut z = Mat::from_fn(na, bad.len(), |i, j| res[(i, bad[j])]);
        factor.solve_in_place(z.as_mut())?;
        let w = orthonormal_part(c, &v, z.as_ref())?;
        if w.ncols() == 0 {
            return Ok(None);
        }
        append_cols(&mut v, &w);
        append_cols(&mut kv, &times(k, w.as_ref()));
        append_cols(&mut mv, &times(m, w.as_ref()));
    }
    Ok(None)
}

fn times(a: &SymCsc<u32>, x: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(x.nrows(), x.ncols());
    a.spmv_dense(x, out.as_mut());
    out
}

fn append_cols(a: &mut Mat<f64>, b: &Mat<f64>) {
    let r0 = a.ncols();
    a.resize_with(a.nrows(), r0 + b.ncols(), |_, _| 0.0);
    a.subcols_mut(r0, b.ncols()).copy_from(b);
}

/// Grow the symmetric `V^T A V` when `V` gains columns `W`, given `cols = [V W]^T A W`.
fn bordered(old: &Mat<f64>, cols: &Mat<f64>) -> Mat<f64> {
    let (r0, r) = (old.nrows(), cols.nrows());
    Mat::from_fn(r, r, |i, j| match (i < r0, j < r0) {
        (true, true) => old[(i, j)],
        (_, false) if i < r0 => cols[(i, j - r0)],
        (false, true) => cols[(j, i - r0)],
        _ => 0.5 * (cols[(i, j - r0)] + cols[(j, i - r0)]),
    })
}

fn eig_failed() -> NastranError {
    fatal("Dense symmetric eigensolve failed.")
}

fn frobenius(a: &SymCsc<u32>) -> f64 {
    let mut sum = 0.0;
    for j in 0..a.nrows {
        for k in a.col_ptr[j] as usize..a.col_ptr[j + 1] as usize {
            // Only one triangle is stored.
            sum += if a.row_idx[k] as usize == j { 1.0 } else { 2.0 } * a.values[k] * a.values[k];
        }
    }
    sum.sqrt()
}

fn describe(properties: &[Property], at: &[f64]) -> String {
    properties.iter().zip(at).map(|(p, v)| format!("{p} = {v:.4e}")).collect::<Vec<_>>().join(", ")
}

fn materials_only(model: &Model) -> Model {
    Model { materials: model.materials.clone(), mat8s: model.mat8s.clone(), ..Default::default() }
}

/// Lower bound of `K(a) / K(b)` for an element of a `MAT1`: the smallest ratio of the moduli that
/// its stiffness is made of (axial, plane stress, solid, shear).
fn mat1_ratio(a: &Mat1, b: &Mat1) -> Result<f64, NastranError> {
    let moduli = |m: &Mat1| -> Result<[f64; 5], NastranError> {
        Ok([m.e, m.e / (1.0 - m.nu), m.e / (1.0 + m.nu), m.e / (1.0 - 2.0 * m.nu), m.shear_modulus()?])
    };
    // An incompressible material has no finite bulk modulus, and no solids can use it.
    let ratios = moduli(a)?.into_iter().zip(moduli(b)?).filter(|(x, y)| x.is_finite() && y.is_finite());
    Ok(ratios.map(|(x, y)| x / y).fold(1.0, f64::min))
}

/// The same for a `MAT8`.
fn mat8_ratio(a: &Mat8, b: &Mat8) -> f64 {
    // In-plane stiffness [q11, q12, q22], and the smallest t with det(Qa - t Qb) = 0.
    let q = |m: &Mat8| {
        let d = 1.0 - m.nu12 * m.nu12 * m.e2 / m.e1;
        [m.e1 / d, m.nu12 * m.e2 / d, m.e2 / d]
    };
    let (qa, qb) = (q(a), q(b));
    let det = |x: [f64; 3]| x[0] * x[2] - x[1] * x[1];
    let half = 0.5 * (qa[0] * qb[2] + qa[2] * qb[0] - 2.0 * qa[1] * qb[1]);
    let in_plane = det(qa) / (half + (half * half - det(qa) * det(qb)).max(0.0).sqrt());
    let shear = [(Some(a.g12), Some(b.g12)), (a.g1z, b.g1z), (a.g2z, b.g2z)];
    let shear = shear.into_iter().filter_map(|(x, y)| Some(x? / y.filter(|y| *y > 0.0)?));
    shear.fold(in_plane.min(1.0), f64::min)
}

/// Steps 1 to 6 with the properties set to `at`.
fn assemble(
    model: &Model,
    properties: &[Property],
    at: &[f64],
    config: &SolveConfig,
    token: &CancellationToken,
) -> Result<Assembled, NastranError> {
    let model = edited(model, &edits(model, properties, at)).map_err(fatal)?;
    let prog = Prog { sink: &NoProgress, base: 0.0, span: 1.0 };
    let st = assemble_steps1_to_4(&model, config, token, &prog)?;
    let mut sce = gpsp_sce::step5_gpsp_and_sce1(&model, &st.uset, st.k_nn, st.m_nn)?;
    let smp = smp::step6_guyan_reduction(&st.uset, &mut sce, config)?;
    Ok(Assembled { model, geom: st.geom, uset: st.uset, g_m: st.g_m, gpwg: st.gpwg, smp })
}

/// Step 8 of the normal pipeline.
fn solve_full(
    a: &Assembled,
    nd: usize,
    config: &SolveConfig,
    token: &CancellationToken,
    par: Par,
) -> Result<SweepModes, NastranError> {
    let na = a.smp.a_global.len();
    let mut model = a.model.clone();
    model.eigrl.nd = Some(nd.min(na));
    let (union, symbolic) = if na > config.dense_threshold {
        let union = UnionSymPattern::build(&a.smp.k_aa, &a.smp.m_aa);
        let k = union.build_shifted(&a.smp.k_aa, &a.smp.m_aa, 0.0, None);
        let symbolic = FaerSymbolic::analyze(&k, default_core_ordering())?;
        (Some(union), Some(symbolic))
    } else {
        (None, None)
    };
    let mut read = read_modes(&model, &a.uset, &a.smp, &a.gpwg, union.as_ref(), symbolic, config, token, par, &|_| {})?;
    let n = read.eigenvalues.len();
    let m_phi = times(&a.smp.m_aa, read.phi_a.as_ref());
    for j in 0..n {
        let gm: f64 = (0..na).map(|i| read.phi_a[(i, j)] * m_phi[(i, j)]).sum();
        let f = if gm > 0.0 { 1.0 / gm.sqrt() } else { 1.0 };
        for i in 0..na {
            read.phi_a[(i, j)] *= f;
        }
    }
    Ok(SweepModes { error: vec![0.0; n], read, q: Mat::zeros(0, 0) })
}

/// Lowest `n` eigenpairs of `K q = lambda M q`, `q^T M q = 1`. `M` may be singular; `K - sigma M`
/// must be positive definite.
fn small_eigh(k: &Mat<f64>, m: &Mat<f64>, sigma: f64, n: usize) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
    use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
    let r = k.nrows();
    let shifted = Mat::<f64>::from_fn(r, r, |i, j| k[(i, j)] - sigma * m[(i, j)]);
    let llt = shifted.llt(Side::Lower).map_err(|_| {
        fatal("The reduced stiffness is not positive definite: the structure is unstable.")
    })?;
    // L^-1 M L^-T u = theta u, theta = 1 / (lambda - sigma): the lowest modes are the largest theta.
    let mut c = m.clone();
    solve_lower_triangular_in_place(llt.L(), c.as_mut(), Par::Seq);
    let mut c = c.transpose().to_owned();
    solve_lower_triangular_in_place(llt.L(), c.as_mut(), Par::Seq);
    let SymEigen { s, u } = sym_eigen(symmetrize_dense(c.as_ref()).as_ref()).ok_or_else(eig_failed)?;
    let cut = 1e-14 * s[r - 1];
    let pick: Vec<usize> = (0..r).rev().filter(|&i| s[i] > cut).take(n).collect();
    let mut q = Mat::<f64>::from_fn(r, pick.len(), |i, j| u[(i, pick[j])] / s[pick[j]].sqrt());
    solve_upper_triangular_in_place(llt.L().transpose(), q.as_mut(), Par::Seq);
    Ok((pick.iter().map(|&i| sigma + 1.0 / s[i]).collect(), q))
}

/// Two eigenvalues this close (relative) belong to one shape space, in which the solver may pick
/// any axes. The second value is relative to the highest mode, for rigid-body modes.
const SAME_EIGENVALUE: [f64; 2] = [1e-6, 1e-9];

/// Which modes of different points are the same physical mode.
///
/// `eigenvalues[p]` are the modes of point `p`; `neighbors` are pairs of points close enough for
/// a shape to be recognized, with the mass inner products of their modes. Returns a track number
/// per mode of each point. Matches are made in order of likeness, at least `min_mac`, and a track
/// never has two modes of one point. A mode that is found nowhere else has a track of its own.
pub fn track_modes(eigenvalues: &[Vec<f64>], neighbors: &[(usize, usize, Mat<f64>)], min_mac: f64) -> Vec<Vec<usize>> {
    let start: Vec<usize> = eigenvalues
        .iter()
        .scan(0, |n, e| {
            *n += e.len();
            Some(*n - e.len())
        })
        .collect();
    let owner: Vec<usize> = eigenvalues.iter().enumerate().flat_map(|(p, e)| vec![p; e.len()]).collect();

    let mut links: Vec<(f64, usize, usize)> = Vec::new();
    for (a, b, overlap) in neighbors {
        let mac = grouped_mac(&eigenvalues[*a], &eigenvalues[*b], overlap);
        for i in 0..mac.nrows() {
            for j in 0..mac.ncols() {
                if mac[(i, j)] >= min_mac {
                    links.push((mac[(i, j)], start[*a] + i, start[*b] + j));
                }
            }
        }
    }
    links.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));

    let mut track: Vec<usize> = (0..owner.len()).collect();
    let mut members: Vec<Vec<usize>> = track.iter().map(|&i| vec![i]).collect();
    for (_, i, j) in links {
        let (a, b) = (track[i], track[j]);
        if a == b || members[a].iter().any(|&x| members[b].iter().any(|&y| owner[x] == owner[y])) {
            continue;
        }
        let moved = std::mem::take(&mut members[b]);
        moved.iter().for_each(|&x| track[x] = a);
        members[a].extend(moved);
    }
    eigenvalues.iter().zip(&start).map(|(e, &s)| track[s..s + e.len()].to_vec()).collect()
}

/// Squared inner products. Between groups of equal eigenvalues, whose axes are arbitrary, the
/// k-th mode of one is compared with the k-th of the other after the best rotation.
pub fn grouped_mac(la: &[f64], lb: &[f64], overlap: &Mat<f64>) -> Mat<f64> {
    let groups = |l: &[f64]| {
        let floor = SAME_EIGENVALUE[1] * l.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let mut out: Vec<std::ops::Range<usize>> = Vec::new();
        for i in 0..l.len() {
            match out.last_mut() {
                Some(g) if l[i] - l[i - 1] <= SAME_EIGENVALUE[0] * l[i].abs() + floor => g.end = i + 1,
                _ => out.push(i..i + 1),
            }
        }
        out
    };
    let mut mac = Mat::from_fn(overlap.nrows(), overlap.ncols(), |i, j| overlap[(i, j)] * overlap[(i, j)]);
    let gb = groups(lb);
    for a in groups(la) {
        for b in gb.iter().filter(|b| a.len() > 1 && b.len() > 1) {
            let block = overlap.submatrix(a.start, b.start, a.len(), b.len());
            let Ok(s) = block.singular_values() else { continue };
            for i in 0..a.len() {
                for j in 0..b.len() {
                    mac[(a.start + i, b.start + j)] = if i == j { s[i] * s[i] } else { 0.0 };
                }
            }
        }
    }
    mac
}

/// A property and the values it takes, in ascending order.
#[derive(Clone, Debug)]
pub struct Axis {
    pub property: Property,
    pub values: Vec<f64>,
}

/// One point of a [`SweepResult`].
#[derive(Clone, Debug)]
pub struct SweepPoint {
    /// Without `phi_a`: `q` says the same in far less memory.
    pub modes: SweepModes,
    /// Solved fully, not with the reduced basis.
    pub full: bool,
    /// Number of the track that each mode belongs to. A track follows one shape through the sweep.
    pub track: Vec<usize>,
    /// Per axis, the MAC between each mode and the same track at the next value, if it is there.
    pub mac: Vec<Vec<Option<f64>>>,
}

/// Modes on a grid of values of one or two properties.
pub struct SweepResult {
    /// With one subcase, and the values as they were read.
    deck: DeckRequest,
    source: Arc<ViewerSource>,
    config: SolveConfig,
    pub axes: Vec<Axis>,
    /// The last axis varies fastest.
    pub points: Vec<SweepPoint>,
    /// On the a-set, which `a_global` numbers.
    basis: Mat<f64>,
    /// [`MaterialSweep::basis_translations`].
    pub basis_translations: Vec<f32>,
    pub n_full_solves: usize,
    sigma: f64,
}

/// Find the modes of the only subcase of `deck` at all combinations of the values on `axes`.
/// The estimated relative error of the frequencies is at most `tol`.
///
/// `source` is the viewer data of the same deck.
pub fn run_sweep(
    deck: DeckRequest,
    source: Arc<ViewerSource>,
    axes: Vec<Axis>,
    tol: f64,
    config: &SolveConfig,
    token: &CancellationToken,
    progress: &dyn ProgressSink,
) -> Result<SweepResult, NastranError> {
    if axes.is_empty() || axes.len() > 2 {
        return Err(fatal("give one or two properties to vary."));
    }
    if axes.len() == 2 && axes[0].property == axes[1].property {
        return Err(fatal(format!("{} is given twice.", axes[0].property)));
    }
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(fatal("the tolerance must be above 0."));
    }
    let [subcase] = deck.subcases.as_slice() else {
        return Err(fatal("a sweep is for one subcase."));
    };
    let (pool, par) = pool(config)?;
    let (model, _) = materialize_subcase(&deck, subcase, config.strict_coord_singularity)?;
    let n_modes = model.eigrl.nd.ok_or_else(|| fatal("a sweep needs the number of modes (EIGRL ND)."))?;
    let properties: Vec<Property> = axes.iter().map(|a| a.property.clone()).collect();
    for a in &axes {
        let ascending = a.values.windows(2).all(|w| w[0] < w[1]);
        if a.values.len() < 2 || !ascending {
            return Err(fatal(format!("{} needs at least two values in ascending order.", a.property)));
        }
        // Both ends are valid only if all values between them are.
        for v in [a.values[0], a.values[a.values.len() - 1]] {
            edited(&materials_only(&model), &edits(&model, std::slice::from_ref(&a.property), &[v]))
                .map_err(|e| fatal(format!("{} = {v}: {e}", a.property)))?;
        }
    }

    let shape: Vec<usize> = axes.iter().map(|a| a.values.len()).collect();
    let n_points: usize = shape.iter().product();
    let index_of = |p: usize| if shape.len() == 1 { vec![p] } else { vec![p / shape[1], p % shape[1]] };
    let at = |p: usize| -> Vec<f64> { index_of(p).iter().zip(&axes).map(|(&i, a)| a.values[i]).collect() };

    // Start at the values of the deck, or as near to them as the ranges allow.
    let mut reference = 0;
    for a in &axes {
        let v = a.property.value(&model)?;
        // Moduli are compared by their ratio.
        let away = |x: f64| if x > 0.0 && v > 0.0 { (x / v).ln().abs() } else { (x - v).abs() };
        let nearest = (0..a.values.len()).min_by(|&i, &j| away(a.values[i]).total_cmp(&away(a.values[j])));
        reference = reference * a.values.len() + nearest.expect("not empty");
    }
    // Then the corners, so that every later point lies inside the range the basis has seen.
    let is_corner = |p: usize| index_of(p).iter().zip(&shape).all(|(&i, &n)| i == 0 || i + 1 == n);
    let mut order: Vec<usize> = (0..n_points).filter(|&p| p != reference).collect();
    order.sort_by_key(|&p| !is_corner(p));

    let mut found: Vec<Option<(SweepModes, bool)>> = (0..n_points).map(|_| None).collect();
    let report = |done: usize, p: usize| {
        progress.report(ProgressEvent {
            step: 8,
            phase: "SWEEP",
            detail: format!("point {} of {n_points}: {}", done + 1, describe(&properties, &at(p))),
            fraction: done as f64 / n_points as f64,
        });
    };
    report(0, reference);
    let sweep = pool.install(|| -> Result<MaterialSweep, NastranError> {
        let (mut sweep, first) =
            MaterialSweep::new(model, &properties, &at(reference), n_modes, EXTRA_MODES, config, token, par)?;
        // Fewer than wanted if the model does not have more.
        let expected = first.read.eigenvalues.len();
        let mut keep = |p: usize, mut m: SweepModes, full: bool| {
            m.read.phi_a = Mat::zeros(0, 0);
            found[p] = Some((m, full));
        };
        keep(reference, first, true);
        for (done, &p) in order.iter().enumerate() {
            if token.is_cancelled() {
                return Err(NastranError::Cancelled);
            }
            report(done + 1, p);
            if !is_corner(p) {
                // The frequency has half the relative error of the eigenvalue.
                let (m, _) = sweep.reduced_to_tol(&at(p), 2.0 * tol, MAX_STEPS)?;
                if m.max_error() <= 2.0 * tol && m.read.eigenvalues.len() == expected {
                    keep(p, m, false);
                    continue;
                }
            }
            let m = sweep.add_anchor(&at(p))?;
            keep(p, m, true);
        }
        Ok(sweep)
    })?;

    let found: Vec<(SweepModes, bool)> = found.into_iter().map(|m| m.expect("every point was solved")).collect();
    let mut pairs = Vec::new(); // (axis, point, the next point along it, overlap)
    for p in 0..n_points {
        for (k, &i) in index_of(p).iter().enumerate() {
            if i + 1 < shape[k] {
                let next = p + shape[k + 1..].iter().product::<usize>();
                pairs.push((k, p, next, sweep.overlap(&found[p].0, &found[next].0)));
            }
        }
    }
    let eigenvalues: Vec<Vec<f64>> = found.iter().map(|(m, _)| m.read.eigenvalues.clone()).collect();
    let neighbors: Vec<_> = pairs.iter().map(|(_, a, b, o)| (*a, *b, o.clone())).collect();
    let tracks = track_modes(&eigenvalues, &neighbors, MIN_MAC);
    let mut points: Vec<SweepPoint> = found
        .into_iter()
        .zip(&tracks)
        .map(|((modes, full), t)| SweepPoint { modes, full, track: t.clone(), mac: vec![vec![None; t.len()]; shape.len()] })
        .collect();
    for (k, p, next, overlap) in &pairs {
        let likeness = grouped_mac(&eigenvalues[*p], &eigenvalues[*next], overlap);
        for (i, t) in tracks[*p].iter().enumerate() {
            points[*p].mac[*k][i] = tracks[*next].iter().position(|u| u == t).map(|j| likeness[(i, j)]);
        }
    }
    let basis_translations = pool.install(|| sweep.basis_translations());
    progress.report(ProgressEvent { step: 12, phase: "DONE", detail: format!("{n_points} points"), fraction: 1.0 });
    Ok(SweepResult {
        deck,
        source,
        config: config.clone(),
        axes,
        points,
        basis_translations,
        n_full_solves: sweep.n_anchors(),
        sigma: sweep.sigma,
        basis: sweep.v,
    })
}

fn pool(config: &SolveConfig) -> Result<(rayon::ThreadPool, Par), NastranError> {
    let n = config.num_threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    let pool = thread_pool(n)
        .map_err(|e| NastranError::fatal_2101("EXEC", format!("rayon pool init failed: {e}")))?;
    Ok((pool, if n == 1 { Par::Seq } else { Par::rayon(n) }))
}

impl SweepResult {
    /// Number of points along each axis.
    pub fn shape(&self) -> Vec<usize> {
        self.axes.iter().map(|a| a.values.len()).collect()
    }

    pub fn basis_size(&self) -> usize {
        self.basis.ncols()
    }

    pub fn source(&self) -> &Arc<ViewerSource> {
        &self.source
    }

    /// Values of the properties at a point.
    pub fn values(&self, point: usize) -> Vec<f64> {
        let mut rest = point;
        let mut out: Vec<f64> = self
            .axes
            .iter()
            .rev()
            .map(|a| {
                let v = a.values[rest % a.values.len()];
                rest /= a.values.len();
                v
            })
            .collect();
        out.reverse();
        out
    }

    /// The changes to the deck at a point.
    pub fn edits(&self, point: usize) -> Changes {
        let properties: Vec<Property> = self.axes.iter().map(|a| a.property.clone()).collect();
        edits(self.source.model(), &properties, &self.values(point))
    }

    /// The normal result of a point: all steps are run with its values, except that Step 8 only
    /// has to refine the modes that the sweep has found. If that fails, or on the dense path of
    /// small models, Step 8 is the normal one.
    pub fn result(
        &self,
        point: usize,
        token: &CancellationToken,
        progress: &dyn ProgressSink,
    ) -> Result<Sol103Result, NastranError> {
        let modes = &self.points[point].modes;
        let mut read = modes.read.clone();
        read.phi_a = mul(self.basis.subcols(0, modes.q.nrows()), modes.q.as_ref());

        let source = self.source.with_values(&self.edits(point)).map_err(fatal)?;
        let mut deck = self.deck.clone();
        deck.base_model = Arc::new(source.model().clone());
        let (pool, par) = pool(&self.config)?;
        let mut out = pool.install(|| -> Result<Sol103Result, NastranError> {
            let config = &self.config;
            let (model, rigid_warnings) = materialize_subcase(&deck, &deck.subcases[0], config.strict_coord_singularity)?;
            let prog = Prog { sink: progress, base: 0.0, span: 1.0 };
            let st = assemble_steps1_to_4(&model, config, token, &prog)?;
            let mut warnings = deck.parse_warnings.clone();
            warnings.extend(st.geom.warnings.iter().cloned());
            warnings.extend(rigid_warnings);
            warnings.extend(st.mce_warnings);
            solve_steps5_to_12(
                &model, &st.geom, &st.uset, st.gpwg, st.k_nn, st.m_nn, &st.g_m, warnings, Some((read, self.sigma)), config, token, par, &prog,
            )
        })?;
        progress.report(ProgressEvent { step: 12, phase: "DONE", detail: format!("{} modes", out.n_modes), fraction: 1.0 });
        out.viewer = Some(ViewerHandle::new(source, deck.subcases[0].params));
        Ok(out)
    }
}
