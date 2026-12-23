//! Prototype: SOL 103 modes over many values of `E` and `G` of one `MAT1`, from a few full solves.
//!
//! The mode shapes of a few full solves (the anchors) span a small subspace `V`. At any other
//! value the real `K_aa(E, G)` is assembled and projected, and the small problem
//! `(V^T K V) q = lambda (V^T M V) q` is solved in place of Step 8. Nothing is interpolated, so
//! elements that are not linear in `E` and `G` (beams with shear flexibility) need no special care.
//!
//! `NU` keeps its value from the deck. `E` and `NU` then give the membrane, bending and solid
//! stiffness, and `G` gives torsion and transverse shear, as NASTRAN does for a `MAT1` that has
//! all three. See `docs/reduced_basis_sweep.md`.

use faer::{Mat, MatRef, Par, Side};
use nastran_core::{
    CancellationToken, GIdx, Model, NastranError, NoProgress, ResolvedGeometry, SolveConfig,
    SturmStatus, USetTable, model_with_rigid_mpcs,
};
use nastran_linalg::{
    Csc, FaerSpdCholesky, FaerSymbolic, SpdFactor, SymCsc, UnionSymPattern, default_core_ordering,
    symmetrize_dense,
};

use crate::viz::{build_output_geometry, translations_basic};
use crate::{
    GpwgResult, OutputGeometry, Prog, SparseSmpResult, assemble_steps1_to_4, gpsp_sce, read_modes, smp,
};

/// Directions with less than this share of a unit-energy mode shape (squared) are dropped.
const DROP_TOL: f64 = 1e-10;

/// Factors applied to `E` and `G` of the swept material.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Scale {
    pub e: f64,
    pub g: f64,
}

/// Modes at one point, on the a-set, `phi^T M phi = 1`.
#[derive(Clone, Debug)]
pub struct SweepModes {
    pub eigenvalues: Vec<f64>,
    pub phi_a: Mat<f64>,
    /// The same shapes in terms of the basis, which may have gained columns since: missing rows
    /// are zero. Empty for [`MaterialSweep::full`], whose shapes are not in the basis.
    pub q: Mat<f64>,
    /// Estimated relative error of each eigenvalue. The frequency has half of it. Zero for a
    /// full solve.
    pub error: Vec<f64>,
    /// A full solve whose Sturm count proves that no mode is missing.
    pub certified: bool,
}

impl SweepModes {
    pub fn frequencies_hz(&self) -> Vec<f64> {
        self.eigenvalues.iter().map(|l| l.max(0.0).sqrt() / std::f64::consts::TAU).collect()
    }

    pub fn max_error(&self) -> f64 {
        self.error.iter().fold(0.0, |a, &b| a.max(b))
    }

    fn truncate(&mut self, n: usize) {
        let n = n.min(self.eigenvalues.len());
        self.eigenvalues.truncate(n);
        self.error.truncate(n);
        self.phi_a = self.phi_a.subcols(0, n).to_owned();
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
/// [`Self::reduced_to_tol`].
pub struct MaterialSweep {
    model: Model,
    mid: u32,
    config: SolveConfig,
    par: Par,
    n_modes: usize,
    n_extra: usize,
    a_global: Vec<GIdx>,
    uset: USetTable,
    /// Dependent DOFs of MPCs and rigid elements; independent of `E` and `G`, like `geometry`.
    g_m: Csc,
    geometry: OutputGeometry,
    /// Independent of `E` and `G`.
    m_aa: SymCsc<u32>,
    sigma: f64,
    /// `K_aa - sigma M_aa` of the unscaled deck. Its norm sees DOFs without mass, which `M` does
    /// not, so it is the inner product of the basis.
    c_aa: SymCsc<u32>,
    c_fac: FaerSpdCholesky,
    v: Mat<f64>,
    m_r: Mat<f64>,
    n_anchors: usize,
}

impl MaterialSweep {
    /// Prepare a sweep for the lowest `n_modes` modes. Every anchor solves `n_extra` more, for
    /// modes that move into the wanted range elsewhere. The unscaled deck is the first anchor.
    ///
    /// Call this and the other methods inside the `rayon` pool that `par` refers to.
    pub fn new(
        model: &Model,
        mid: u32,
        n_modes: usize,
        n_extra: usize,
        config: &SolveConfig,
        par: Par,
    ) -> Result<(Self, SweepModes), NastranError> {
        let fail = |msg: String| Err(NastranError::fatal_2101("SWEEP", msg));
        if !model.materials.contains_key(&mid) {
            return fail(format!("MAT1 {mid} does not exist."));
        }
        if n_modes == 0 {
            return fail("the number of modes must be at least 1.".into());
        }
        if model.eigrl.v1.is_some() || model.eigrl.v2.is_some() {
            return fail("EIGRL V1/V2 are not supported: the sweep finds the lowest ND modes.".into());
        }
        let (model, _) = model_with_rigid_mpcs(model, config.strict_coord_singularity)?;
        let model = model.into_owned();

        let one = Scale { e: 1.0, g: 1.0 };
        let base = assemble(&model, mid, one, config)?;
        if !base.smp.o_global.is_empty() {
            return fail("OMIT is not supported: Guyan reduction makes the mass depend on E and G.".into());
        }
        let mut modes = solve_full(&base, n_modes + n_extra, config, par)?;

        // Below every eigenvalue of a stable structure, and far enough from 0 for a free one.
        let top = modes.eigenvalues.last().copied().unwrap_or(0.0);
        if top <= 0.0 {
            return fail("the deck has no elastic mode among those requested.".into());
        }
        let sigma = -1e-3 * top;
        let union = UnionSymPattern::build(&base.smp.k_aa, &base.smp.m_aa);
        let c_aa = union.build_shifted(&base.smp.k_aa, &base.smp.m_aa, sigma, None);
        let symbolic = FaerSymbolic::analyze(&c_aa, default_core_ordering())?;
        let c_fac = FaerSpdCholesky::factorize(symbolic, &c_aa, par, config.memory_budget_bytes)?;

        let na = c_aa.nrows;
        let geometry = build_output_geometry(&base.model, &base.geom, &base.uset)?;
        let mut sweep = Self {
            model,
            mid,
            config: config.clone(),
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
            n_anchors: 0,
        };
        sweep.enrich(modes.phi_a.as_ref())?;
        sweep.n_anchors += 1;
        modes.truncate(n_modes);
        modes.q = sweep.in_basis(&modes.phi_a);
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
    pub fn full(&self, at: Scale) -> Result<SweepModes, NastranError> {
        self.full_with(at, self.n_modes)
    }

    fn full_with(&self, at: Scale, nd: usize) -> Result<SweepModes, NastranError> {
        solve_full(&self.assemble_same_dofs(at)?, nd, &self.config, self.par)
    }

    /// Full solve at `at`, whose mode shapes are added to the basis.
    pub fn add_anchor(&mut self, at: Scale) -> Result<SweepModes, NastranError> {
        let mut modes = self.full_with(at, self.n_modes + self.n_extra)?;
        self.enrich(modes.phi_a.as_ref())?;
        self.n_anchors += 1;
        modes.truncate(self.n_modes);
        modes.q = self.in_basis(&modes.phi_a);
        Ok(modes)
    }

    /// Reduced solve at `at` with the basis as it is, with an error estimate per mode.
    pub fn reduced(&self, at: Scale) -> Result<SweepModes, NastranError> {
        let k_aa = self.assemble_same_dofs(at)?.smp.k_aa;
        let kv = times(&k_aa, self.v.as_ref());
        let k_r = symmetrize_dense((self.v.transpose() * &kv).as_ref());
        Ok(self.project(at, &kv, &k_r)?.0)
    }

    /// Reduced solve at `at` that grows the basis until every estimated relative eigenvalue error
    /// is at most `tol`. Returns the number of growth steps; the caller must check the error, as
    /// it can still be above `tol` after `max_steps`.
    ///
    /// Each step adds `C^-1 r` for the modes with a large residual `r`, which costs one solve
    /// with the stored factor (a block Davidson step). It cannot find a mode the basis knows
    /// nothing about; only the Sturm counts of the anchors speak for completeness.
    pub fn reduced_to_tol(&mut self, at: Scale, tol: f64, max_steps: usize) -> Result<(SweepModes, usize), NastranError> {
        let k_aa = self.assemble_same_dofs(at)?.smp.k_aa;
        let mut kv = times(&k_aa, self.v.as_ref());
        let mut k_r = symmetrize_dense((self.v.transpose() * &kv).as_ref());
        for step in 0.. {
            let (modes, z) = self.project(at, &kv, &k_r)?;
            // Modes slightly below the limit are added too, or they would need the next step.
            let bad: Vec<usize> = (0..modes.error.len()).filter(|&j| modes.error[j] > 0.1 * tol).collect();
            if step == max_steps || modes.max_error() <= tol {
                return Ok((modes, step));
            }
            let r0 = self.v.ncols();
            self.enrich(Mat::from_fn(z.nrows(), bad.len(), |i, j| z[(i, bad[j])]).as_ref())?;
            let k_new = times(&k_aa, self.v.subcols(r0, self.v.ncols() - r0));
            append_cols(&mut kv, &k_new);
            k_r = bordered(&k_r, &(self.v.transpose() * &k_new));
        }
        unreachable!()
    }

    /// Solve the reduced problem given `kv = K(at) V` and `k_r = V^T kv`. Also returns `C^-1 r` per mode.
    fn project(&self, at: Scale, kv: &Mat<f64>, k_r: &Mat<f64>) -> Result<(SweepModes, Mat<f64>), NastranError> {
        let na = self.v.nrows();
        let (eigenvalues, q) = small_eigh(k_r, &self.m_r, self.sigma, self.n_modes)?;
        let n = eigenvalues.len();
        let phi_a = &self.v * &q;

        // With r = K phi - lambda M phi, the eigenvalue is too high by about r^T K^-1 r.
        // K(E, G) >= min(1, e, g) K(1, 1), so the factor of the unscaled deck bounds K^-1.
        let mut res = kv * &q;
        let m_phi = times(&self.m_aa, phi_a.as_ref());
        for j in 0..n {
            for i in 0..na {
                res[(i, j)] -= eigenvalues[j] * m_phi[(i, j)];
            }
        }
        let mut z = res.clone();
        self.c_fac.solve_in_place(z.as_mut())?;
        let weakest = at.e.min(at.g).min(1.0);
        let error = (0..n)
            .map(|j| {
                let rz: f64 = (0..na).map(|i| res[(i, j)] * z[(i, j)]).sum();
                rz.max(0.0) / (weakest * (eigenvalues[j] - self.sigma).abs())
            })
            .collect();
        Ok((SweepModes { eigenvalues, phi_a, q, error, certified: false }, z))
    }

    /// Smallest cosine between each mode of `exact` and the nearby modes of `reduced`, in the
    /// mass inner product. Modes closer than `rel_gap` in eigenvalue may mix freely, so each one
    /// is compared with the whole group.
    pub fn shape_agreement(&self, exact: &SweepModes, reduced: &SweepModes, rel_gap: f64) -> Vec<f64> {
        let m_phi = times(&self.m_aa, reduced.phi_a.as_ref());
        let mac = exact.phi_a.transpose() * &m_phi;
        (0..mac.nrows())
            .map(|i| {
                let li = exact.eigenvalues[i];
                (0..mac.ncols())
                    .filter(|&j| (reduced.eigenvalues[j] - li).abs() <= rel_gap * li.abs().max(self.sigma.abs()))
                    .map(|j| mac[(i, j)] * mac[(i, j)])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }

    /// Coefficients of shapes that lie in the basis, which is orthonormal in `C`.
    fn in_basis(&self, phi_a: &Mat<f64>) -> Mat<f64> {
        self.v.transpose() * times(&self.c_aa, phi_a.as_ref())
    }

    /// Mass inner products between the modes of two points (rows: `a`). The mass matrix is the
    /// same at every point, so this is the square root of the MAC up to its sign.
    pub fn overlap(&self, a: &SweepModes, b: &SweepModes) -> Mat<f64> {
        a.q.transpose() * (self.m_r.submatrix(0, 0, a.q.nrows(), b.q.nrows()) * &b.q)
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

    fn assemble_same_dofs(&self, at: Scale) -> Result<Assembled, NastranError> {
        let a = assemble(&self.model, self.mid, at, &self.config)?;
        if a.smp.a_global != self.a_global {
            return Err(NastranError::fatal_2101(
                "SWEEP",
                format!(
                    "AUTOSPC constrains other DOFs at E x{} G x{} than in the unscaled deck, so their modes cannot share a basis. Constrain those DOFs with SPC.",
                    at.e, at.g
                ),
            ));
        }
        Ok(a)
    }

    /// Append the part of `shapes` that `V` does not have yet, `C`-orthonormal.
    fn enrich(&mut self, shapes: MatRef<'_, f64>) -> Result<(), NastranError> {
        let mut w = self.scaled_to_unit(shapes.to_owned());
        for _ in 0..2 {
            let cw = times(&self.c_aa, w.as_ref());
            let coef = self.v.transpose() * &cw;
            w -= &self.v * &coef;
        }
        // The first pass drops directions, the second removes the round-off it amplified.
        for tol in [DROP_TOL, 0.0] {
            let gram = symmetrize_dense((w.transpose() * times(&self.c_aa, w.as_ref())).as_ref());
            let eig = gram.self_adjoint_eigen(Side::Lower).map_err(|_| eig_failed())?;
            let s = eig.S().column_vector();
            let keep: Vec<usize> = (0..w.ncols()).filter(|&i| s[i] > tol).collect();
            let u = Mat::<f64>::from_fn(w.ncols(), keep.len(), |i, j| eig.U()[(i, keep[j])] / s[keep[j]].sqrt());
            w = &w * &u;
        }
        append_cols(&mut self.v, &w);
        self.m_r = bordered(&self.m_r, &(self.v.transpose() * times(&self.m_aa, w.as_ref())));
        Ok(())
    }

    fn scaled_to_unit(&self, mut x: Mat<f64>) -> Mat<f64> {
        let cx = times(&self.c_aa, x.as_ref());
        for j in 0..x.ncols() {
            let n2: f64 = (0..x.nrows()).map(|i| x[(i, j)] * cx[(i, j)]).sum();
            let f = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 0.0 };
            for i in 0..x.nrows() {
                x[(i, j)] *= f;
            }
        }
        x
    }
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
    NastranError::fatal_2101("SWEEP", "Dense symmetric eigensolve failed.")
}

/// Steps 1 to 6 with the material scaled.
fn assemble(model: &Model, mid: u32, at: Scale, config: &SolveConfig) -> Result<Assembled, NastranError> {
    if !(at.e > 0.0 && at.g > 0.0 && at.e.is_finite() && at.g.is_finite()) {
        return Err(NastranError::fatal_2101("SWEEP", format!("E x{} G x{}: factors must be positive.", at.e, at.g)));
    }
    let mut model = model.clone();
    let mat = model.materials.get_mut(&mid).expect("checked in new()");
    mat.g = Some(at.g * mat.shear_modulus()?);
    mat.e *= at.e;

    let prog = Prog { sink: &NoProgress, base: 0.0, span: 1.0 };
    let st = assemble_steps1_to_4(&model, config, &CancellationToken::new(), &prog)?;
    let mut sce = gpsp_sce::step5_gpsp_and_sce1(&model, &st.uset, st.k_nn, st.m_nn)?;
    let smp = smp::step6_guyan_reduction(&st.uset, &mut sce, config)?;
    Ok(Assembled { model, geom: st.geom, uset: st.uset, g_m: st.g_m, gpwg: st.gpwg, smp })
}

/// Step 8 of the normal pipeline.
fn solve_full(a: &Assembled, nd: usize, config: &SolveConfig, par: Par) -> Result<SweepModes, NastranError> {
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
    let out = read_modes(
        &model, &a.uset, &a.smp, &a.gpwg, union.as_ref(), symbolic, config, &CancellationToken::new(), par,
    )?;
    let n = out.eigenvalues.len();
    let mut phi_a = out.phi_a;
    let m_phi = times(&a.smp.m_aa, phi_a.as_ref());
    for j in 0..n {
        let gm: f64 = (0..na).map(|i| phi_a[(i, j)] * m_phi[(i, j)]).sum();
        let f = if gm > 0.0 { 1.0 / gm.sqrt() } else { 1.0 };
        for i in 0..na {
            phi_a[(i, j)] *= f;
        }
    }
    Ok(SweepModes {
        error: vec![0.0; n],
        eigenvalues: out.eigenvalues,
        phi_a,
        q: Mat::zeros(0, 0),
        certified: out.sturm_status == SturmStatus::Verified,
    })
}

/// Lowest `n` eigenpairs of `K q = lambda M q`, `q^T M q = 1`. `M` may be singular; `K - sigma M`
/// must be positive definite.
fn small_eigh(k: &Mat<f64>, m: &Mat<f64>, sigma: f64, n: usize) -> Result<(Vec<f64>, Mat<f64>), NastranError> {
    use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
    let r = k.nrows();
    let shifted = Mat::<f64>::from_fn(r, r, |i, j| k[(i, j)] - sigma * m[(i, j)]);
    let llt = shifted.llt(Side::Lower).map_err(|_| {
        NastranError::fatal_2101("SWEEP", "The reduced stiffness is not positive definite: the structure is unstable.")
    })?;
    // L^-1 M L^-T u = theta u, theta = 1 / (lambda - sigma): the lowest modes are the largest theta.
    let mut c = m.clone();
    solve_lower_triangular_in_place(llt.L(), c.as_mut(), Par::Seq);
    let mut c = c.transpose().to_owned();
    solve_lower_triangular_in_place(llt.L(), c.as_mut(), Par::Seq);
    let eig = symmetrize_dense(c.as_ref()).self_adjoint_eigen(Side::Lower).map_err(|_| eig_failed())?;
    let s = eig.S().column_vector();
    let cut = 1e-14 * s[r - 1];
    let pick: Vec<usize> = (0..r).rev().filter(|&i| s[i] > cut).take(n).collect();
    let mut q = Mat::<f64>::from_fn(r, pick.len(), |i, j| eig.U()[(i, pick[j])] / s[pick[j]].sqrt());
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
