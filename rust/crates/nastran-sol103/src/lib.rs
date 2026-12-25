//! 12-Step NASTRAN SOL 103 DMAP orchestrator and output writers.
//!
//! By architectural contract, `nastran-sol103` consumes [`nastran_core::Model`] directly
//! and MUST NOT depend on `nastran-bdf`.

pub mod edit;
pub mod gpsp_sce;
pub mod gpwg;
pub mod ofp;
pub mod rbmg;
pub mod output;
pub mod smp;
pub mod sweep;
pub mod viewer;
pub mod viz;

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;
use std::sync::Arc;

use faer::{Mat, Par};
use nastran_core::{
    CancellationToken, DeckRequest, DiagnosticRecorder, Model, NastranError, NoProgress,
    NormMethod, ProgressEvent, ProgressSink, ReadActivity, ReadProgress, ResolvedGeometry, SolveConfig, SturmStatus, SubcaseSpec, USetTable, build_geometry_and_uset,
    expand_rigid_elements, model_with_rigid_mpcs,
};
use nastran_elements::{
    OutputKind, collect_elements, element_dofs, element_quality_warnings, eval_element, output_kind,
    recover_element_modes,
};
use nastran_linalg::par_mat::{mul, thread_pool, tmul};
use nastran_linalg::{
    Csc, ElemEval, FaerSpdCholesky, FaerSymbolic,
    OrderingKind, ReadOutput, SpdFactor, SymCsc, UnionSymPattern, assemble_batched_ema, default_core_ordering,
    dense_step8_solve, sparse_mce_eliminate, sparse_step8_multi_shift_lanczos, symmetrize_dense,
};
use rayon::prelude::*;

pub use gpsp_sce::SparseSceResult;
pub use gpwg::GpwgResult;
pub use ofp::format_f06_output;
pub use rbmg::RbmgResult;
pub use smp::SparseSmpResult;
use viewer::{RetainedModel, ViewerHandle, ViewerSource};

/// Result of one solved `SUBCASE` inside [`run_sol103_deck`].
#[derive(Clone, Debug)]
pub struct SubcaseResult {
    pub subcase_id: u32,
    pub label: String,
    pub result: Sol103Result,
    /// True if this subcase reused `K_nn`/`M_nn` from its `(MPC, COUPMASS, WTMASS)` group.
    pub ema_reused: bool,
    /// True if `GRDPNT` was shifted via the exact $\Psi$ transform without retaining `M_gg`.
    pub psi_transformed_grdpnt: bool,
}

/// Shared result contract mirrored by Python's `Sol103ResultView` protocol.
#[derive(Clone, Debug)]
pub struct Sol103Result {
    /// Eigenvalues $\lambda_i = \omega_i^2$ (rad²/s²), sorted ascending.
    pub eigenvalues: Vec<f64>,
    /// Angular frequencies $\omega_i$ (rad/s).
    pub radians: Vec<f64>,
    /// Natural frequencies $f_i$ (Hz).
    pub frequencies_hz: Vec<f64>,
    /// 1-based extraction order.
    pub extraction_order: Vec<usize>,
    /// Generalized modal masses $\phi_i^T M_{aa} \phi_i$.
    pub gen_mass: Vec<f64>,
    /// Generalized modal stiffnesses $\phi_i^T K_{aa} \phi_i$.
    pub gen_stiff: Vec<f64>,
    /// Max off-diagonal $M$-orthogonality error.
    pub max_m_ortho_err: f64,
    /// Number of modes extracted.
    pub n_modes: usize,
    /// DOF set dimensions.
    pub n_g_dofs: usize,
    pub n_m_dofs: usize,
    pub n_n_dofs: usize,
    pub n_s_dofs: usize,
    pub n_f_dofs: usize,
    pub n_o_dofs: usize,
    pub n_a_dofs: usize,
    /// Column-major mode shapes $\Phi_g$ of shape `(n_g_dofs, n_modes)`.
    pub phi_g_col_major: Vec<f64>,
    /// Column-major modal SPC reaction forces $Q_g$ of shape `(n_g_dofs, n_modes)`.
    pub q_g_col_major: Vec<f64>,
    /// Element modal forces (`OEF1`): `eid -> col-major (n_per_mode, n_modes)`
    /// (`CBAR`/`CBEAM`: 12 local end forces (14 with warping), `CROD`: `[axial, torque]`,
    /// `CBUSH`: 6 element-frame forces, `CELAS`: 1).
    pub element_forces: HashMap<u32, Vec<f64>>,
    /// Element modal stresses (`OES1`): `eid -> col-major (n_per_mode, n_modes)`
    /// (`PSHELL`: `[sx, sy, txy]` at `Z1`, `Z2`; `PCOMP`: `[s1, s2, t12]` per ply;
    /// solids: 6 centroid stresses in Basic).
    pub element_stresses: HashMap<u32, Vec<f64>>,
    /// Row-major `(n_modes, 6)` modal participation factors.
    pub participation_row_major: Vec<f64>,
    /// Row-major `(n_modes, 6)` modal effective masses (WTMASS-scaled).
    pub effective_mass_row_major: Vec<f64>,
    /// Rigid-body mode classification mask (length = `n_modes`).
    pub is_rigid_body: Vec<bool>,
    /// Genuinely negative non-RB eigenvalue mask (length = `n_modes`).
    pub is_negative_eig: Vec<bool>,
    /// Backward-error eigenpair residuals (length = `n_modes`).
    pub residuals: Vec<f64>,
    /// Step 8 solver label & shift/Sturm details.
    pub solver_used: String,
    pub shift_used: f64,
    pub sturm_low_count: usize,
    pub sturm_high_count: Option<usize>,
    pub sturm_high_shift: Option<f64>,
    pub sturm_status: SturmStatus,
    pub sturm_detail: String,
    /// Step 3 GPWG summaries (input units, WTMASS divided out).
    pub total_mass_input_units: f64,
    pub gpwg_ref_point: [f64; 3],
    pub gpwg_cg: [f64; 3],
    pub gpwg_m0: [[f64; 6]; 6],
    pub gpwg_principal_inertias: [f64; 3],
    /// Step 5 GPST entries `(id, comp, stiffness_ratio)`.
    pub autospc_dofs: Vec<(u32, u8, f64)>,
    /// Step 7 RBMG check output.
    pub rbmg: RbmgResult,
    /// Diagnostic warnings emitted across Steps 1–12.
    pub warnings: Vec<String>,
    /// Optional Step 12 `.f06` formatted summary.
    pub f06_text: String,
    /// Model title (used by the `.f06` / `.op2` writers).
    pub title: String,
    /// `GIdx -> (external_id, comp, is_spoint)` row map of `phi_g` / `q_g`.
    pub g_dof_map: Vec<(u32, u8, bool)>,
    /// Output geometry used by writers and the binary visualizer stream.
    pub geometry: OutputGeometry,
    /// Access to the parsed model for the viewer. Only set by [`run_sol103_shared`] and
    /// [`run_sol103_deck_shared`], which can keep the model without copying it.
    pub viewer: Option<ViewerHandle>,
}

/// Compact per-grid geometry and display topology carried with every result so writers
/// (`.op2`, binary stream) never need the input [`Model`].
#[derive(Clone, Debug, Default)]
pub struct OutputGeometry {
    /// External grid IDs in internal grid order.
    pub grid_ids: Vec<u32>,
    /// Basic coordinates per grid.
    pub grid_xyz_basic: Vec<[f64; 3]>,
    /// `u_basic = T_cd * u_cd` per grid.
    pub grid_t_cd: Vec<[[f64; 3]; 3]>,
    /// `GIdx` of each grid's `T1` row in `phi_g` (`T2..R3` follow contiguously).
    pub grid_dof_offset: Vec<u32>,
    /// Display line segments as pairs of internal grid indices.
    pub lines: Vec<u32>,
    /// Display triangles (shell faces + exterior solid faces) as triples of grid indices.
    pub tris: Vec<u32>,
}

/// Phase 0 SPD solve smoke helper exposed to `nastran-py` without leaking `nastran-linalg`
/// directly into the Python frontend's Cargo dependencies.
pub fn spd_solve_smoke(
    nrows: usize,
    col_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    rhs_row_major: &[f64],
    rhs_ncols: usize,
    ordering: &str,
) -> Result<Vec<f64>, NastranError> {
    let ord = match ordering {
        "amd" => OrderingKind::Amd,
        "nd" => OrderingKind::NodeCompressedNestedDissection,
        #[cfg(feature = "metis")]
        "metis" => OrderingKind::NodeCompressedMetis,
        "identity" => OrderingKind::Identity,
        other => {
            return Err(NastranError::fatal_2101(
                "DCMP",
                format!("unsupported ordering '{other}'"),
            ));
        }
    };

    let sym_csc = SymCsc {
        nrows,
        col_ptr,
        row_idx,
        values,
    };
    sym_csc.debug_check_invariants();

    let mut mat_rhs = Mat::<f64>::zeros(nrows, rhs_ncols);
    for r in 0..nrows {
        for c in 0..rhs_ncols {
            mat_rhs[(r, c)] = rhs_row_major[r * rhs_ncols + c];
        }
    }

    let sym = FaerSymbolic::analyze(&sym_csc, ord)?;
    let fac = FaerSpdCholesky::factorize(sym, &sym_csc, Par::Seq, None)?;
    fac.solve_in_place(mat_rhs.as_mut())?;

    let mut out = Vec::with_capacity(nrows * rhs_ncols);
    for r in 0..nrows {
        for c in 0..rhs_ncols {
            out.push(mat_rhs[(r, c)]);
        }
    }
    Ok(out)
}

/// Execute the complete 12-step NASTRAN SOL 103 pipeline inside a scoped `rayon` thread pool.
pub fn run_sol103(
    model: &Model,
    config: &SolveConfig,
    token: &CancellationToken,
) -> Result<Sol103Result, NastranError> {
    run_sol103_with_progress(model, config, token, &NoProgress)
}

/// [`run_sol103`] with phase-boundary [`ProgressEvent`]s delivered to `progress`.
///
/// Cancellation is cooperative: `token` is polled at the same phase boundaries the
/// events are emitted at, so an individual numeric kernel (one factorization, one
/// Lanczos block step) always runs to completion before `NastranError::Cancelled`.
pub fn run_sol103_with_progress(
    model: &Model,
    config: &SolveConfig,
    token: &CancellationToken,
    progress: &dyn ProgressSink,
) -> Result<Sol103Result, NastranError> {
    if token.is_cancelled() {
        return Err(NastranError::Cancelled);
    }

    let n_threads = config.num_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let pool = thread_pool(n_threads.max(1))
        .map_err(|e| NastranError::fatal_2101("EXEC", format!("rayon pool init failed: {e}")))?;

    let par = if n_threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(n_threads)
    };

    let prog = Prog { sink: progress, base: 0.0, span: 1.0 };
    let res = pool.install(|| run_sol103_inner(model, config, token, par, &prog))?;
    prog.emit(12, "DONE", format!("{} modes", res.n_modes), 1.0);
    Ok(res)
}

/// Execute a multi-`SUBCASE` SOL 103 [`DeckRequest`], grouping subcases by distinct
/// `(MPC, COUPMASS, WTMASS)` to rerun batched `EMA` only once per MPC group, dropping
/// `K_gg`/`M_gg` immediately after `MCE2`, and applying the exact $\Psi$-transformation
/// whenever `PARAM,GRDPNT` changes across subcases without retaining `M_gg`.
pub fn run_sol103_deck(
    deck: &DeckRequest,
    config: &SolveConfig,
    token: &CancellationToken,
) -> Result<Vec<SubcaseResult>, NastranError> {
    run_sol103_deck_with_progress(deck, config, token, &NoProgress)
}

/// [`run_sol103_deck`] with phase-boundary [`ProgressEvent`]s (fractions span all subcases).
pub fn run_sol103_deck_with_progress(
    deck: &DeckRequest,
    config: &SolveConfig,
    token: &CancellationToken,
    progress: &dyn ProgressSink,
) -> Result<Vec<SubcaseResult>, NastranError> {
    if token.is_cancelled() {
        return Err(NastranError::Cancelled);
    }
    if deck.subcases.is_empty() {
        return Err(NastranError::fatal_2101(
            "EXEC",
            "Deck contains 0 subcases to solve.",
        ));
    }

    let n_threads = config.num_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let pool = thread_pool(n_threads.max(1))
        .map_err(|e| NastranError::fatal_2101("EXEC", format!("rayon pool init failed: {e}")))?;

    let par = if n_threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(n_threads)
    };

    let out = pool.install(|| run_sol103_deck_inner(deck, config, token, par, progress))?;
    progress.report(ProgressEvent {
        step: 12,
        phase: "DONE",
        detail: format!("{} subcase(s)", out.len()),
        fraction: 1.0,
    });
    Ok(out)
}

/// [`run_sol103_with_progress`] whose result also keeps `model` for the viewer.
pub fn run_sol103_shared(
    model: Arc<Model>,
    config: &SolveConfig,
    token: &CancellationToken,
    progress: &dyn ProgressSink,
) -> Result<Sol103Result, NastranError> {
    let mut res = run_sol103_with_progress(&model, config, token, progress)?;
    let params = model.params;
    let source = ViewerSource::new(RetainedModel::Model(model), config);
    res.viewer = Some(ViewerHandle::new(source, params));
    Ok(res)
}

/// [`run_sol103_deck_with_progress`] whose results also keep `deck` for the viewer. All
/// subcases share it; each one holds only its own `PARAM`s.
pub fn run_sol103_deck_shared(
    deck: Arc<DeckRequest>,
    config: &SolveConfig,
    token: &CancellationToken,
    progress: &dyn ProgressSink,
) -> Result<Vec<SubcaseResult>, NastranError> {
    let mut out = run_sol103_deck_with_progress(&deck, config, token, progress)?;
    let source = ViewerSource::new(RetainedModel::Deck(deck.clone()), config);
    // Results come back in deck order.
    for (i, (sc, spec)) in out.iter_mut().zip(&deck.subcases).enumerate() {
        sc.result.viewer = Some(ViewerHandle::new(source.clone(), spec.params).with_subcase(i));
    }
    Ok(out)
}

fn materialize_subcase(
    deck: &DeckRequest,
    sc: &SubcaseSpec,
    strict: bool,
) -> Result<(Model, Vec<String>), NastranError> {
    let mut m = Model::clone(&deck.base_model);
    m.title = deck.title_of(sc);
    m.spcs.extend(sc.spcs.iter().cloned());
    m.mpcs = sc.mpcs.clone();
    m.suports.extend(sc.suports.iter().cloned());
    m.eigrl = sc.eigrl;
    m.params = sc.params;
    m.output_requests = sc.output_requests.clone();
    let (eqs, warnings) = expand_rigid_elements(&m, strict)?;
    m.mpcs.extend(eqs);
    m.rbe2s.clear();
    m.rbars.clear();
    m.rbe3s.clear();
    Ok((m, warnings))
}

fn run_sol103_deck_inner(
    deck: &DeckRequest,
    config: &SolveConfig,
    token: &CancellationToken,
    par: Par,
    progress: &dyn ProgressSink,
) -> Result<Vec<SubcaseResult>, NastranError> {
    let n_sc = deck.subcases.len() as f64;
    let mut n_done = 0usize;
    // Subcases share K and M only if everything that enters their assembly is equal: the MPC
    // set and the element-level PARAMs. Extend this key when a new PARAM reaches `EMG`/`EMA`.
    let mut groups: BTreeMap<(Option<u32>, bool, u64, u64), Vec<usize>> = BTreeMap::new();
    for (idx, sc) in deck.subcases.iter().enumerate() {
        let p = &sc.params;
        let key = (sc.mpc_sid, p.coupmass > 0, p.wtmass.to_bits(), p.k6rot.to_bits());
        groups.entry(key).or_default().push(idx);
    }

    let mut out_slots: Vec<Option<SubcaseResult>> = vec![None; deck.subcases.len()];

    for (_group_key, mut sc_indices) in groups {
        if token.is_cancelled() {
            return Err(NastranError::Cancelled);
        }
        sc_indices.sort_by_key(|&i| {
            let sc = &deck.subcases[i];
            (sc.spc_sid, sc.method_sid, sc.id)
        });

        let first_idx = sc_indices[0];
        let (first_model, rigid_warnings) =
            materialize_subcase(deck, &deck.subcases[first_idx], config.strict_coord_singularity)?;
        let group_prog = Prog { sink: progress, base: n_done as f64 / n_sc, span: 1.0 / n_sc };
        let group_state = assemble_steps1_to_4(&first_model, config, token, &group_prog)?;
        let base_grdpnt = first_model.params.grdpnt;

        let n_in_group = sc_indices.len();
        let mut k_nn_opt = Some(group_state.k_nn);
        let mut m_nn_opt = Some(group_state.m_nn);

        for (pos, &sc_idx) in sc_indices.iter().enumerate() {
            let sc = &deck.subcases[sc_idx];
            let (sc_model, _) = materialize_subcase(deck, sc, config.strict_coord_singularity)?;
            let is_last = pos + 1 == n_in_group;
            let k_nn = if is_last {
                k_nn_opt.take().unwrap()
            } else {
                k_nn_opt.as_ref().unwrap().clone()
            };
            let m_nn = if is_last {
                m_nn_opt.take().unwrap()
            } else {
                m_nn_opt.as_ref().unwrap().clone()
            };

            let (geom_sc, uset_sc) =
                build_geometry_and_uset(&sc_model, config.strict_coord_singularity)?;

            let (gpwg_sc, psi_used) = if sc.params.grdpnt != base_grdpnt {
                (
                    group_state
                        .gpwg
                        .shift_reference_point(sc.params.grdpnt, &geom_sc)?,
                    true,
                )
            } else {
                (group_state.gpwg.clone(), false)
            };

            let mut base_warnings = deck.parse_warnings.clone();
            base_warnings.extend(geom_sc.warnings.iter().cloned());
            base_warnings.extend(rigid_warnings.iter().cloned());
            base_warnings.extend(group_state.mce_warnings.iter().cloned());

            let sc_prog = Prog { sink: progress, base: n_done as f64 / n_sc, span: 1.0 / n_sc };
            let mut which = format!("SUBCASE {} ({})", sc.id, sc.label);
            if deck.subcases.len() > 1 {
                which += &format!(", {} of {}", n_done + 1, deck.subcases.len());
            }
            sc_prog.emit(0, "SUBCASE", which, at::SUBCASE);
            let res = solve_steps5_to_12(
                &sc_model,
                &geom_sc,
                &uset_sc,
                gpwg_sc,
                k_nn,
                m_nn,
                &group_state.g_m,
                base_warnings,
                None,
                config,
                token,
                par,
                &sc_prog,
            )?;
            n_done += 1;

            out_slots[sc_idx] = Some(SubcaseResult {
                subcase_id: sc.id,
                label: sc.label.clone(),
                result: res,
                ema_reused: pos > 0,
                psi_transformed_grdpnt: psi_used,
            });
        }
    }

    Ok(out_slots.into_iter().map(|o| o.unwrap()).collect())
}

/// Progress emitter scaling a phase-local fraction into the run-level `[base, base + span]`.
/// Completed fraction of a subcase at the start of each step. For a large model nearly all of the
/// time goes to Step 8 (over 96 % in `docs/phase5_benchmark_report.md`); small ones are done at once.
mod at {
    pub const GP: f64 = 0.0;
    pub const EMG: f64 = 0.005;
    pub const GPWG: f64 = 0.015;
    pub const MCE: f64 = 0.02;
    pub const SUBCASE: f64 = 0.025;
    pub const GPSP: f64 = 0.025;
    pub const SMP: f64 = 0.03;
    pub const RBMG: f64 = 0.035;
    pub const READ: f64 = 0.05;
    pub const MODERS: f64 = 0.96;
    pub const SDR1: f64 = 0.965;
    pub const SDR2: f64 = 0.97;
    pub const OFP: f64 = 0.99;
}

/// Completed part of Step 8, by the number of modes found. How many shifts and restarts it takes is
/// not known before, so this is no measure of the time. It can go back when the check finds a gap.
fn read_fraction(p: ReadProgress) -> f64 {
    const CHECK: f64 = 0.85;
    match (p.activity, p.wanted) {
        (ReadActivity::Checking | ReadActivity::Factorizing { check: true, .. }, _) => CHECK,
        (_, Some(wanted)) if wanted > 0 => CHECK * p.found as f64 / wanted as f64,
        _ => 0.0,
    }
}

struct Prog<'a> {
    sink: &'a dyn ProgressSink,
    base: f64,
    span: f64,
}

impl Prog<'_> {
    fn emit(&self, step: u8, phase: &'static str, detail: String, local: f64) {
        self.sink.report(ProgressEvent {
            step,
            phase,
            detail,
            fraction: (self.base + self.span * local.clamp(0.0, 1.0)).clamp(0.0, 1.0),
        });
    }

    /// Emit a phase-boundary event, then poll the cancellation token.
    fn checkpoint(
        &self,
        token: &CancellationToken,
        step: u8,
        phase: &'static str,
        detail: String,
        local: f64,
    ) -> Result<(), NastranError> {
        if token.is_cancelled() {
            return Err(NastranError::Cancelled);
        }
        self.emit(step, phase, detail, local);
        Ok(())
    }
}

struct MpcGroupState {
    geom: ResolvedGeometry,
    uset: USetTable,
    gpwg: GpwgResult,
    k_nn: SymCsc<u32>,
    m_nn: SymCsc<u32>,
    g_m: Csc,
    mce_warnings: Vec<String>,
}

fn assemble_steps1_to_4(
    model: &Model,
    config: &SolveConfig,
    token: &CancellationToken,
    prog: &Prog<'_>,
) -> Result<MpcGroupState, NastranError> {
    prog.checkpoint(token, 1, "GP1/GP4", String::new(), at::GP)?;
    let mut recorder = DiagnosticRecorder::for_mode(config.mode);

    // =========================================================================
    // STEP 1: Input Processing, Geometry (GP1) & DOF Set Classification (GP4)
    // =========================================================================
    let (geom, uset) = build_geometry_and_uset(model, config.strict_coord_singularity)?;
    recorder.record_note(1, format!("USET built: ng={}, m={}", uset.ng, uset.m_set.len()));
    prog.checkpoint(token, 2, "EMG/EMA", format!("ng={}", uset.ng), at::EMG)?;

    // =========================================================================
    // STEPS 2 & 3: Batched Matrix-Free EMG + Deterministic Parallel EMA + GPWG
    // =========================================================================
    // Unified element index sorted by element ID for deterministic EMA (all Phase 3 elements).
    let elem_list = collect_elements(model)?;
    let mut elem_dofs: Vec<Vec<u32>> = Vec::with_capacity(elem_list.len());
    for &(_, er) in &elem_list {
        elem_dofs.push(element_dofs(model, &uset, er)?.iter().map(|g| g.as_u32()).collect());
    }

    let (k_gg, m_gg) = assemble_batched_ema(
        uset.ng,
        &elem_dofs,
        model.params.wtmass,
        64 * 1024 * 1024,
        |pos| -> Result<ElemEval, NastranError> {
            let em = eval_element(model, &geom, &uset, elem_list[pos].1)?;
            Ok(ElemEval {
                dofs: em.dofs.iter().map(|g| g.as_u32()).collect(),
                k_local_flat: em.k.map(|k| k.data).unwrap_or_default(),
                m_local_flat: em.m.map(|m| m.data).unwrap_or_default(),
            })
        },
    )?;

    prog.checkpoint(token, 3, "GPWG", String::new(), at::GPWG)?;
    // Step 3 GPWG: compute V_M = M_gg * D_g (48 MB at 1M DOFs) & M_0 so M_gg can be dropped!
    let gpwg = gpwg::compute_gpwg(model, &model.params, &geom, &uset, &m_gg)?;
    recorder.record_note(3, format!("GPWG total_mass={:.6}", gpwg.total_mass));
    prog.checkpoint(token, 4, "MCE1/MCE2", format!("m={}", uset.m_set.len()), at::MCE)?;

    // =========================================================================
    // STEP 4: Multi-Point Constraint Elimination (MCE1, MCE2) — drops K_gg, M_gg
    // =========================================================================
    let mce = sparse_mce_eliminate(&model.mpcs, &uset, k_gg, m_gg)?;

    let mut mce_warnings = element_quality_warnings(model, &geom);
    mce_warnings.extend(mce.warnings);
    Ok(MpcGroupState {
        geom,
        uset,
        gpwg,
        k_nn: mce.k_nn,
        m_nn: mce.m_nn,
        g_m: mce.g_m,
        mce_warnings,
    })
}

fn run_sol103_inner(
    model: &Model,
    config: &SolveConfig,
    token: &CancellationToken,
    par: Par,
    prog: &Prog<'_>,
) -> Result<Sol103Result, NastranError> {
    let (model_rb, rigid_warnings) = model_with_rigid_mpcs(model, config.strict_coord_singularity)?;
    let model: &Model = &model_rb;
    let st = assemble_steps1_to_4(model, config, token, prog)?;
    let mut warnings = st.geom.warnings.clone();
    warnings.extend(rigid_warnings);
    warnings.extend(st.mce_warnings);
    solve_steps5_to_12(
        model,
        &st.geom,
        &st.uset,
        st.gpwg,
        st.k_nn,
        st.m_nn,
        &st.g_m,
        warnings,
        None,
        config,
        token,
        par,
        prog,
    )
}

/// Warn about elastic modes whose strain energy is lost in the round-off of `K`.
///
/// Each stiffness entry carries a relative error of about `eps`, so `phi^T K phi` is uncertain by
/// about `eps * sum(K_ii phi_i^2)`. When very stiff and very flexible parts meet, that sum is many
/// decades above the strain energy itself. The residual norm does not show it, because the solver
/// has solved the rounded matrix correctly.
fn round_off_warning(k_diag: &[f64], phi: &Mat<f64>, k_hh: &Mat<f64>, is_rigid_body: &[bool]) -> Option<String> {
    /// Relative uncertainty of the eigenvalue; the frequency has half of it. A uniform beam of
    /// 1000 elements reaches 4e-4, one of 3000 elements 3e-2.
    const LIMIT: f64 = 0.05;
    let bad: Vec<String> = (0..phi.ncols())
        .filter(|&m| !is_rigid_body[m])
        .filter_map(|m| {
            let sum: f64 = k_diag.iter().enumerate().map(|(i, k)| k.abs() * phi[(i, m)] * phi[(i, m)]).sum();
            let err = f64::EPSILON * sum / k_hh[(m, m)].abs().max(1e-300);
            (err > LIMIT).then(|| (m + 1).to_string())
        })
        .collect();
    if bad.is_empty() {
        return None;
    }
    Some(format!(
        "USER WARNING (READ): round-off in the stiffness matrix is comparable to the strain energy of mode(s) {}. Unless these are zero-energy mechanisms, their frequencies may have no correct digits, whatever the Sturm status and residuals say. Look for very short or very stiff elements next to flexible ones, and replace them with rigid elements.",
        bad.join(", ")
    ))
}

/// Step 8 (`READ`): the sparse path when a pattern and its symbolic factor are given, else dense.
#[allow(clippy::too_many_arguments)]
fn read_modes(
    model: &Model,
    uset: &USetTable,
    smp: &SparseSmpResult,
    gpwg: &GpwgResult,
    union: Option<&UnionSymPattern>,
    symbolic: Option<FaerSymbolic>,
    config: &SolveConfig,
    token: &CancellationToken,
    par: Par,
    progress: &dyn Fn(ReadProgress),
) -> Result<ReadOutput, NastranError> {
    let na = smp.a_global.len();
    let a_dof_labels: Vec<String> = smp.a_global.iter().map(|&g| uset.dof_label(g)).collect();
    let mut d_a = Mat::<f64>::zeros(na, 6);
    for (ai, &g) in smp.a_global.iter().enumerate() {
        for c in 0..6 {
            d_a[(ai, c)] = gpwg.d_g[(g.as_usize(), c)];
        }
    }

    if let (Some(union), Some(symbolic)) = (union, symbolic) {
        // Build structural node-block ID per a-set DOF for exact per-node mass rank detection
        let node_block_id: Vec<u32> = smp
            .a_global
            .iter()
            .map(|&g| {
                let (id, _, is_sp) = uset.index_dof[g.as_usize()];
                if is_sp { id | 0x8000_0000 } else { id }
            })
            .collect();
        sparse_step8_multi_shift_lanczos(
            &smp.k_aa,
            &smp.m_aa,
            union,
            symbolic,
            &model.eigrl,
            &node_block_id,
            &a_dof_labels,
            Some(d_a.as_ref()),
            config.max_sturm_probes,
            par,
            config.seed,
            config.memory_budget_bytes,
            token,
            progress,
        )
    } else {
        dense_step8_solve(
            &smp.k_aa,
            &smp.m_aa,
            &model.eigrl,
            &a_dof_labels,
            Some(d_a.as_ref()),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_steps5_to_12(
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    gpwg: GpwgResult,
    k_nn: SymCsc<u32>,
    m_nn: SymCsc<u32>,
    g_m: &Csc,
    mut warnings: Vec<String>,
    // Modes of a sweep and its shift. Step 8 then only has to refine them.
    known: Option<(ReadOutput, f64)>,
    config: &SolveConfig,
    token: &CancellationToken,
    par: Par,
    prog: &Prog<'_>,
) -> Result<Sol103Result, NastranError> {
    prog.checkpoint(token, 5, "GPSP/SCE1", format!("n={}", uset.n_set.len()), at::GPSP)?;
    // =========================================================================
    // STEP 5: GPSP / AUTOSPC & SCE1 — drops K_nn, M_nn; keeps tiny K_sf, M_sf
    // =========================================================================
    let mut sce = gpsp_sce::step5_gpsp_and_sce1(model, uset, k_nn, m_nn)?;
    warnings.extend(sce.warnings.iter().cloned());
    prog.checkpoint(token, 6, "SMP1/SMP2", format!("f={}", sce.f_in_n.len()), at::SMP)?;

    // =========================================================================
    // STEP 6: Guyan Static Condensation (SMP1, SMP2) — drops K_ff, M_ff
    // =========================================================================
    let smp = smp::step6_guyan_reduction(uset, &mut sce, config)?;
    let na = smp.a_global.len();
    prog.checkpoint(token, 7, "RBMG1-4", format!("a={na}"), at::RBMG)?;

    // Precompute shared Step 7 / Step 8 UnionSymPattern + FaerSymbolic once if on sparse path!
    let use_sparse_path = na > config.dense_threshold;
    let union_opt = if use_sparse_path {
        Some(UnionSymPattern::build(&smp.k_aa, &smp.m_aa))
    } else {
        None
    };
    let mut symbolic_opt = if let Some(ref union) = union_opt {
        let dummy = union.build_shifted(&smp.k_aa, &smp.m_aa, 0.0, None);
        Some(FaerSymbolic::analyze(&dummy, default_core_ordering())?)
    } else {
        None
    };

    // =========================================================================
    // STEP 7: Rigid-Body Support Check (RBMG1–RBMG4) — drops K_tilde before Step 8
    // =========================================================================
    let rbmg = rbmg::step7_rigid_body_support(
        uset,
        &smp,
        config.dense_threshold,
        union_opt.as_ref(),
        &mut symbolic_opt,
        par,
        config.memory_budget_bytes,
    )?;
    prog.checkpoint(
        token,
        8,
        "READ",
        format!("a={na} path={}", if use_sparse_path { "sparse" } else { "dense" }),
        at::READ,
    )?;

    // =========================================================================
    // STEP 8: Real Eigenvalue Extraction (READ / REIGL) — drops factor before Step 9
    // =========================================================================
    let refined = match (known, &union_opt) {
        (Some(modes), Some(union)) => sweep::refined(modes, &smp, union, &mut symbolic_opt, config, par)?,
        _ => None,
    };
    let furthest = std::cell::Cell::new(0.0f64);
    let mut read_out = match refined {
        Some(modes) => modes,
        None => read_modes(
            model,
            uset,
            &smp,
            &gpwg,
            union_opt.as_ref(),
            symbolic_opt.take(),
            config,
            token,
            par,
            &|p| {
                furthest.set(read_fraction(p).max(furthest.get()));
                prog.emit(8, "READ", p.to_string(), at::READ + (at::MODERS - at::READ) * furthest.get());
            },
        )?,
    };

    if read_out.sturm_status != SturmStatus::Verified {
        warnings.push(format!(
            "USER WARNING (READ): the list of modes is not certified complete: modes may be missing. Compare with a run that uses a narrower V1-V2 range. {}",
            read_out.sturm_detail
        ));
    }

    prog.checkpoint(token, 9, "MODERS", format!("{} modes", read_out.eigenvalues.len()), at::MODERS)?;

    // =========================================================================
    // STEP 9: Eigenvector Normalization & Generalized Properties (MODERS)
    // =========================================================================
    let n_modes = read_out.eigenvalues.len();
    // Phase 5: take ownership instead of cloning (one fewer na x n_modes copy alive).
    let mut phi_a_norm = std::mem::replace(&mut read_out.phi_a, Mat::<f64>::zeros(0, 0));

    // Precompute M_aa * Phi_a for MASS normalization
    let mut w_m = Mat::<f64>::zeros(na, n_modes);
    if n_modes > 0 {
        smp.m_aa.spmv_dense(phi_a_norm.as_ref(), w_m.as_mut());
    }

    let point_a_idx: Option<usize> = match model.eigrl.norm {
        NormMethod::Point { gid, comp } => {
            let g_target = uset.resolve_dof(gid, comp, "MODERS")?;
            smp.a_global.iter().position(|&g| g == g_target)
        }
        _ => None,
    };

    for j in 0..n_modes {
        // Deterministic sign convention: largest-magnitude component positive
        let mut max_idx = 0usize;
        let mut max_abs = 0.0f64;
        for r in 0..na {
            let a = phi_a_norm[(r, j)].abs();
            if a > max_abs {
                max_abs = a;
                max_idx = r;
            }
        }
        let sign = if phi_a_norm[(max_idx, j)] < 0.0 {
            -1.0
        } else {
            1.0
        };

        let scale = match model.eigrl.norm {
            NormMethod::Mass => {
                let mut gm = 0.0f64;
                for r in 0..na {
                    gm += phi_a_norm[(r, j)] * w_m[(r, j)];
                }
                if gm > 0.0 { sign / gm.sqrt() } else { sign }
            }
            NormMethod::Max => {
                if max_abs > 0.0 {
                    sign / max_abs
                } else {
                    sign
                }
            }
            NormMethod::Point { .. } => {
                if let Some(p_i) = point_a_idx {
                    let pv = phi_a_norm[(p_i, j)];
                    if pv.abs() > 1e-300 {
                        1.0 / pv
                    } else if max_abs > 0.0 {
                        sign / max_abs
                    } else {
                        sign
                    }
                } else if max_abs > 0.0 {
                    sign / max_abs
                } else {
                    sign
                }
            }
        };

        for r in 0..na {
            phi_a_norm[(r, j)] *= scale;
        }
    }

    drop(w_m);

    // Recompute sparse-dense M_aa * Phi_a_norm and K_aa * Phi_a_norm (tiny n_modes x n_modes GEMM)
    let mut m_phi_a = Mat::<f64>::zeros(na, n_modes);
    let mut k_phi_a = Mat::<f64>::zeros(na, n_modes);
    if n_modes > 0 {
        smp.m_aa.spmv_dense(phi_a_norm.as_ref(), m_phi_a.as_mut());
        smp.k_aa.spmv_dense(phi_a_norm.as_ref(), k_phi_a.as_mut());
    }
    let m_hh = symmetrize_dense(tmul(phi_a_norm.as_ref(), m_phi_a.as_ref()).as_ref());
    let k_hh = symmetrize_dense(tmul(phi_a_norm.as_ref(), k_phi_a.as_ref()).as_ref());
    warnings.extend(round_off_warning(&smp.k_aa.diagonal(), &phi_a_norm, &k_hh, &read_out.is_rigid_body));
    drop(m_phi_a);
    drop(k_phi_a);

    let gen_mass: Vec<f64> = (0..n_modes).map(|i| m_hh[(i, i)]).collect();
    let gen_stiff: Vec<f64> = (0..n_modes).map(|i| k_hh[(i, i)]).collect();
    let radians: Vec<f64> = read_out
        .eigenvalues
        .iter()
        .map(|&l| l.max(0.0).sqrt())
        .collect();
    let frequencies_hz: Vec<f64> = radians.iter().map(|&w| w / TAU).collect();

    let mut max_m_ortho_err = 0.0f64;
    if n_modes > 1 {
        for i in 0..n_modes {
            for j in (i + 1)..n_modes {
                let denom = (gen_mass[i] * gen_mass[j]).max(1e-30).sqrt();
                let err = m_hh[(i, j)].abs() / denom;
                if err > max_m_ortho_err {
                    max_m_ortho_err = err;
                }
            }
        }
    }

    prog.checkpoint(token, 10, "SDR1", String::new(), at::SDR1)?;

    // =========================================================================
    // STEP 10: Data Recovery — Eigenvector Back-Expansion (SDR1)
    // =========================================================================
    // a -> f: Phi_o = G_o * Phi_a
    let nf = sce.f_in_n.len();
    let mut phi_f = Mat::<f64>::zeros(nf, n_modes);
    for (a_loc, &f_loc) in smp.a_in_f.iter().enumerate() {
        for m in 0..n_modes {
            phi_f[(f_loc, m)] = phi_a_norm[(a_loc, m)];
        }
    }
    if !smp.o_in_f.is_empty() && n_modes > 0 {
        let phi_o = mul(smp.g_o.as_ref(), phi_a_norm.as_ref());
        for (o_loc, &f_loc) in smp.o_in_f.iter().enumerate() {
            for m in 0..n_modes {
                phi_f[(f_loc, m)] = phi_o[(o_loc, m)];
            }
        }
    }

    drop(phi_a_norm);

    // f -> n: Phi_s = 0
    let nn = uset.n_set.len();
    let mut phi_n = Mat::<f64>::zeros(nn, n_modes);
    for (f_loc, &n_loc) in sce.f_in_n.iter().enumerate() {
        for m in 0..n_modes {
            phi_n[(n_loc, m)] = phi_f[(f_loc, m)];
        }
    }

    // n -> g: Phi_m = G_m * Phi_n
    // Phase 5: Phi_g is assembled directly in the contiguous column-major export buffer and
    // used through a view, instead of a faer Mat plus a second full copy at export time.
    let ng = uset.ng;
    let mut phi_g_col_major = vec![0.0f64; ng * n_modes];
    for (n_loc, &g) in uset.n_set.iter().enumerate() {
        for m in 0..n_modes {
            phi_g_col_major[m * ng + g.as_usize()] = phi_n[(n_loc, m)];
        }
    }
    if !uset.m_set.is_empty() && n_modes > 0 {
        let mut phi_m = Mat::<f64>::zeros(uset.m_set.len(), n_modes);
        g_m.spmv_dense(phi_n.as_ref(), phi_m.as_mut());
        for (m_loc, &g) in uset.m_set.iter().enumerate() {
            for m in 0..n_modes {
                phi_g_col_major[m * ng + g.as_usize()] = phi_m[(m_loc, m)];
            }
        }
    }
    drop(phi_n);
    let phi_g = faer::MatRef::from_column_major_slice(&phi_g_col_major, ng, n_modes);

    prog.checkpoint(token, 11, "SDR2/OQG1", String::new(), at::SDR2)?;

    // =========================================================================
    // STEP 11: Secondary Data Recovery — OQG1, OEF1 (on-the-fly), MEFFMASS (from V_M)
    // =========================================================================
    // 11.1 Modal SPC reaction forces: Q_s = K_sf * Phi_f - M_sf * Phi_f * Lambda
    let mut q_g_col_major = vec![0.0f64; ng * n_modes];
    let ns = sce.s_in_n.len();
    if ns > 0 && n_modes > 0 {
        let mut ksf_phi = Mat::<f64>::zeros(ns, n_modes);
        let mut msf_phi = Mat::<f64>::zeros(ns, n_modes);
        sce.k_sf.spmv_dense(phi_f.as_ref(), ksf_phi.as_mut());
        sce.m_sf.spmv_dense(phi_f.as_ref(), msf_phi.as_mut());
        drop(phi_f);
        for m in 0..n_modes {
            let lam = read_out.eigenvalues[m];
            let col_off = m * ng;
            for (s_loc, &g) in sce.s_global.iter().enumerate() {
                q_g_col_major[col_off + g.as_usize()] =
                    ksf_phi[(s_loc, m)] - msf_phi[(s_loc, m)] * lam;
            }
        }
    }

    // 11.2 Element forces (OEF1) & stresses (OES1) recomputed in parallel on the fly.
    let elem_list = collect_elements(model)?;
    let recovered: Vec<(u32, OutputKind, Vec<f64>)> = elem_list
        .par_iter()
        .filter(|(_, er)| output_kind(*er) != OutputKind::None)
        .map(|&(eid, er)| -> Result<(u32, OutputKind, Vec<f64>), NastranError> {
            let dofs = element_dofs(model, uset, er)?;
            let nd = dofs.len();
            let mut u_modes = vec![0.0f64; nd * n_modes];
            for m in 0..n_modes {
                for (k, g) in dofs.iter().enumerate() {
                    u_modes[m * nd + k] = phi_g[(g.as_usize(), m)];
                }
            }
            let out = recover_element_modes(model, geom, uset, er, &u_modes, n_modes)?;
            Ok((eid, output_kind(er), out))
        })
        .collect::<Result<Vec<_>, NastranError>>()?;
    let mut element_forces: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut element_stresses: HashMap<u32, Vec<f64>> = HashMap::new();
    for (eid, kind, vals) in recovered {
        match kind {
            OutputKind::Force => {
                element_forces.insert(eid, vals);
            }
            OutputKind::Stress => {
                element_stresses.insert(eid, vals);
            }
            OutputKind::None => {}
        }
    }

    // 11.3 Modal participation factors & MEFFMASS directly from saved V_M = M_gg * D_g!
    let mut participation_row_major = vec![0.0f64; n_modes * 6];
    let mut effective_mass_row_major = vec![0.0f64; n_modes * 6];
    if n_modes > 0 {
        let l_mat = tmul(phi_g.as_ref(), gpwg.v_m.as_ref()); // n_modes x 6
        for m in 0..n_modes {
            let gm = gen_mass[m];
            if gm > 0.0 {
                for d in 0..6 {
                    let l_md = l_mat[(m, d)];
                    participation_row_major[m * 6 + d] = l_md / gm;
                    effective_mass_row_major[m * 6 + d] = (l_md * l_md) / gm;
                }
            }
        }
    }


    let mut result = Sol103Result {
        eigenvalues: read_out.eigenvalues,
        radians,
        frequencies_hz,
        extraction_order: read_out.extraction_order,
        gen_mass,
        gen_stiff,
        max_m_ortho_err,
        n_modes,
        n_g_dofs: ng,
        n_m_dofs: uset.m_set.len(),
        n_n_dofs: nn,
        n_s_dofs: ns,
        n_f_dofs: nf,
        n_o_dofs: smp.o_in_f.len(),
        n_a_dofs: na,
        phi_g_col_major,
        q_g_col_major,
        element_forces,
        element_stresses,
        participation_row_major,
        effective_mass_row_major,
        is_rigid_body: read_out.is_rigid_body,
        is_negative_eig: read_out.is_negative_eig,
        residuals: read_out.residuals,
        solver_used: read_out.solver_used,
        shift_used: read_out.shift_used,
        sturm_low_count: read_out.sturm_low_count,
        sturm_high_count: read_out.sturm_high_count,
        sturm_high_shift: read_out.sturm_high_shift,
        sturm_status: read_out.sturm_status,
        sturm_detail: read_out.sturm_detail,
        total_mass_input_units: gpwg.total_mass,
        gpwg_ref_point: gpwg.ref_point,
        gpwg_cg: gpwg.cg,
        gpwg_m0: gpwg.m0,
        gpwg_principal_inertias: gpwg.principal_inertias,
        autospc_dofs: sce.autospc_dofs,
        rbmg,
        warnings,
        f06_text: String::new(),
        title: model.title.clone(),
        g_dof_map: uset.index_dof.clone(),
        geometry: viz::build_output_geometry(model, geom, uset)?,
        viewer: None,
    };

    // =========================================================================
    // STEP 12: Output File Processing (OFP .f06 report)
    // =========================================================================
    prog.checkpoint(token, 12, "OFP", String::new(), at::OFP)?;
    result.f06_text = ofp::format_f06_output(model, &result, n_modes <= 20 && model.grids.len() <= 50);

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nastran_core::{CBar, Conm2, EigrlCard, Mat1, MpcEquation, MpcTerm, PBar};
    use nastran_elements::rectangular_torsion_j;

    fn make_beam_model(n_elem: usize, l_total: f64, coupmass: i32) -> Model {
        let mut model = Model {
            title: "Rust SOL 103 Unit Test Beam".to_string(),
            ..Default::default()
        };
        let b = 0.04;
        let h = 0.02;
        for i in 0..=n_elem {
            model.grids.push(
                (i + 1) as u32,
                [l_total * (i as f64) / (n_elem as f64), 0.0, 0.0],
                0,
                0,
                &[],
            );
        }
        model.materials.insert(
            1,
            Mat1 {
                mid: 1,
                e: 2.1e11,
                nu: 0.30,
                rho: 7850.0,
                ..Default::default()
            },
        );
        model.pbars.insert(
            1,
            PBar {
                pid: 1,
                mid: 1,
                area: b * h,
                iz: h * b.powi(3) / 12.0,
                iy: b * h.powi(3) / 12.0,
                j: rectangular_torsion_j(b, h),
                k1: None,
                k2: None,
                ..Default::default()
            },
        );
        for i in 0..n_elem {
            model.cbars.push(CBar {
                eid: (101 + i) as u32,
                pid: 1,
                ga: (i + 1) as u32,
                gb: (i + 2) as u32,
                v: [0.0, 1.0, 0.0],
                ..Default::default()
            });
        }
        model.params.coupmass = coupmass;
        model
    }

    #[test]
    fn cancellation_checked_before_solve() {
        let model = Model::default();
        let cfg = SolveConfig::default();
        let tok = CancellationToken::new();
        tok.cancel();
        let err = run_sol103(&model, &cfg, &tok).unwrap_err();
        assert!(matches!(err, NastranError::Cancelled));
    }

    #[test]
    fn analytical_case1_free_free_and_case2_cantilever_guyan_and_case3_mpc() {
        // Case 1: Free-free 1-element CBAR + 2 CONM2 + SUPORT
        let mut m1 = make_beam_model(1, 1.0, 1);
        m1.materials.get_mut(&1).unwrap().rho = 0.0;
        for (eid, gid) in [(201, 1), (202, 2)] {
            m1.conm2s.push(Conm2 {
                eid,
                gid,
                cid: 0,
                m: 5.0,
                offset: [0.0; 3],
                ixx: 0.05,
                iyy: 0.04,
                izz: 0.03,
                iyx: 0.0,
                izx: 0.0,
                izy: 0.0,
            });
        }
        m1.suports.push((1, vec![1, 2, 3, 4, 5, 6]));
        m1.eigrl = EigrlCard {
            nd: Some(12),
            ..Default::default()
        };
        let r1 = run_sol103(&m1, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        assert_eq!(r1.n_modes, 12);
        assert_eq!(r1.is_rigid_body.iter().filter(|&&b| b).count(), 6);
        assert!(r1.rbmg.passed && r1.rbmg.max_epsilon < 1e-12);
        assert_eq!(r1.sturm_status, SturmStatus::Verified);
        assert!(r1.max_m_ortho_err < 1e-12);

        // Case 2: Cantilever + Guyan OMIT + NORM=MAX
        let mut m2 = make_beam_model(1, 1.0, 1);
        m2.materials.get_mut(&1).unwrap().rho = 0.0;
        for (eid, gid) in [(201, 1), (202, 2)] {
            m2.conm2s.push(Conm2 {
                eid,
                gid,
                cid: 0,
                m: 5.0,
                offset: [0.0; 3],
                ixx: 0.0,
                iyy: 0.0,
                izz: 0.0,
                iyx: 0.0,
                izx: 0.0,
                izy: 0.0,
            });
        }
        m2.spcs.push((1, vec![1, 2, 3, 4, 5, 6]));
        m2.omits.push((2, vec![4, 5, 6]));
        m2.eigrl = EigrlCard {
            nd: Some(3),
            norm: NormMethod::Max,
            ..Default::default()
        };
        let r2 = run_sol103(&m2, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        assert_eq!(r2.n_modes, 3);
        let mat = m2.materials[&1];
        let pbar = m2.pbars[&1];
        let f_xz = (3.0 * mat.e * pbar.iy / 5.0).sqrt() / TAU;
        assert!((r2.frequencies_hz[0] - f_xz).abs() / f_xz < 1e-11);

        // Case 3: Planar beam + MPC
        let mut m3 = m1.clone();
        m3.suports.clear();
        m3.mpcs.push(MpcEquation {
            terms: vec![
                MpcTerm { gid: 2, comp: 1, coeff: 1.0 },
                MpcTerm { gid: 1, comp: 1, coeff: 1.0 },
            ],
        });
        m3.spcs.push((1, vec![3, 4, 5]));
        m3.spcs.push((2, vec![3, 4, 5]));
        m3.eigrl = EigrlCard {
            nd: Some(5),
            ..Default::default()
        };
        let r3 = run_sol103(&m3, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        assert_eq!(r3.n_modes, 5);
        assert_eq!(r3.is_rigid_body.iter().filter(|&&b| b).count(), 2);
        let ux1 = r3.phi_g_col_major[4 * 12 + 0];
        let ux2 = r3.phi_g_col_major[4 * 12 + 6];
        assert!((ux1 + ux2).abs() < 1e-12);
    }

    #[test]
    fn large_dense_solves_do_not_depend_on_the_number_of_threads() {
        let mut m = make_beam_model(100, 2.0, 1);
        m.spcs.push((1, vec![1, 2, 3, 4, 5, 6]));
        m.eigrl = EigrlCard { nd: Some(20), ..Default::default() };
        let run = |threads: usize| {
            let config = SolveConfig { dense_threshold: 1000, num_threads: Some(threads), ..Default::default() };
            run_sol103(&m, &config, &CancellationToken::new()).unwrap()
        };
        let (one, four) = (run(1), run(4));
        assert!(one.eigenvalues == four.eigenvalues);
        assert!(one.phi_g_col_major == four.phi_g_col_major);
    }

    #[test]
    fn forced_sparse_path_matches_dense_oracle_including_12_rb_and_offset_conm2() {
        // 1. Cantilever 20-element beam: forced sparse_path (dense_threshold=0) vs dense oracle
        let mut m = make_beam_model(20, 2.0, -1); // lumped mass -> exercises m-set optimization!
        m.spcs.push((1, vec![1, 2, 3, 4, 5, 6]));
        m.eigrl = EigrlCard {
            nd: Some(8),
            ..Default::default()
        };

        let r_dense = run_sol103(&m, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        let cfg_sparse = SolveConfig {
            dense_threshold: 0,
            ..Default::default()
        };
        let r_sparse = run_sol103(&m, &cfg_sparse, &CancellationToken::new()).unwrap();
        assert_eq!(r_sparse.sturm_status, SturmStatus::Verified);
        assert!(r_sparse.solver_used.contains("m-set"));
        for i in 0..8 {
            let rel = (r_sparse.frequencies_hz[i] - r_dense.frequencies_hz[i]).abs()
                / r_dense.frequencies_hz[i];
            assert!(rel < 1e-9, "mode {i} sparse vs dense freq mismatch: {rel:e}");
        }

        // 2. Two disconnected free-free beams (12-fold RB cluster > MAXSET=7!) on forced sparse path
        let mut m_two = make_beam_model(6, 1.0, 1);
        let base_gid = 100u32;
        for i in 0..=6 {
            m_two
                .grids
                .push(base_gid + (i as u32), [(i as f64) / 6.0, 2.0, 0.0], 0, 0, &[]);
        }
        for i in 0..6 {
            m_two.cbars.push(CBar {
                eid: 201 + (i as u32),
                pid: 1,
                ga: base_gid + (i as u32),
                gb: base_gid + (i as u32) + 1,
                v: [0.0, 1.0, 0.0],
                ..Default::default()
            });
        }
        m_two.eigrl = EigrlCard {
            nd: Some(16),
            maxset: 7,
            ..Default::default()
        };
        let r_two_dense =
            run_sol103(&m_two, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        let r_two_sparse = run_sol103(&m_two, &cfg_sparse, &CancellationToken::new()).unwrap();
        assert_eq!(r_two_sparse.is_rigid_body.iter().filter(|&&b| b).count(), 12);
        for i in 12..16 {
            let rel = (r_two_sparse.frequencies_hz[i] - r_two_dense.frequencies_hz[i]).abs()
                / r_two_dense.frequencies_hz[i];
            assert!(rel < 1e-9, "12-RB model elastic mode {i} mismatch: {rel:e}");
        }

        // 3. Offset CONM2 with I=0 (6 nonzero rows, rank 3 -> rotated null(M)!) on forced sparse path
        let mut m_off = make_beam_model(8, 1.0, -1);
        m_off.materials.get_mut(&1).unwrap().rho = 0.0;
        m_off.spcs.push((1, vec![1, 2, 3, 4, 5, 6]));
        for gid in 2..=9u32 {
            m_off.conm2s.push(Conm2 {
                eid: 300 + gid,
                gid,
                cid: 0,
                m: 1.5,
                offset: [0.05, 0.03, 0.02],
                ixx: 0.0,
                iyy: 0.0,
                izz: 0.0,
                iyx: 0.0,
                izx: 0.0,
                izy: 0.0,
            });
        }
        m_off.eigrl = EigrlCard {
            nd: Some(6),
            ..Default::default()
        };
        let r_off_dense =
            run_sol103(&m_off, &SolveConfig::default(), &CancellationToken::new()).unwrap();
        let r_off_sparse = run_sol103(&m_off, &cfg_sparse, &CancellationToken::new()).unwrap();
        for i in 0..6 {
            let rel = (r_off_sparse.frequencies_hz[i] - r_off_dense.frequencies_hz[i]).abs()
                / r_off_dense.frequencies_hz[i];
            assert!(rel < 1e-9, "offset CONM2 mode {i} mismatch: {rel:e}");
        }
    }

    #[test]
    fn forced_sparse_path_catches_9137_mechanism_and_uncoupled_spoint() {
        let cfg_sparse = SolveConfig {
            dense_threshold: 0,
            ..Default::default()
        };

        // 1. Free-free lumped beam -> rigid torsion in null(K) ∩ null(M) => FATAL 9137
        let mut m_mech = make_beam_model(6, 1.0, -1);
        m_mech.eigrl = EigrlCard {
            nd: Some(6),
            ..Default::default()
        };
        let err = run_sol103(&m_mech, &cfg_sparse, &CancellationToken::new()).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("USER FATAL MESSAGE 9137"),
            "expected 9137, got: {msg}"
        );

        // 2. Uncoupled unstiffened SPOINT with AUTOSPC=NO => FATAL 9137 (no 0/0 NaN!)
        let mut m_sp = make_beam_model(6, 1.0, 1);
        m_sp.spcs.push((1, vec![1, 2, 3, 4, 5, 6]));
        m_sp.spoint_ids.push(999);
        m_sp.params.autospc = false;
        m_sp.eigrl = EigrlCard {
            nd: Some(4),
            ..Default::default()
        };
        let err_sp = run_sol103(&m_sp, &cfg_sparse, &CancellationToken::new()).unwrap_err();
        let msg_sp = err_sp.to_string();
        assert!(
            msg_sp.contains("USER FATAL MESSAGE 9137") && msg_sp.contains("S999"),
            "expected 9137 naming S999, got: {msg_sp}"
        );

        // 3. Same uncoupled SPOINT with AUTOSPC=YES => GPSP catches 1x1 zero diagonal and constrains it!
        m_sp.params.autospc = true;
        let r_sp_ok = run_sol103(&m_sp, &cfg_sparse, &CancellationToken::new()).unwrap();
        assert!(r_sp_ok.autospc_dofs.iter().any(|&(id, _, _)| id == 999));
        assert_eq!(r_sp_ok.n_modes, 4);
    }

    #[cfg(feature = "fault-injection")]
    #[test]
    fn sturm_status_strings_match_protocol() {
        assert_eq!(SturmStatus::Verified.as_str(), "VERIFIED");
        assert_eq!(SturmStatus::LowerCertified.as_str(), "LOWER_CERTIFIED");
        assert_eq!(SturmStatus::Uncertified.as_str(), "UNCERTIFIED");
    }
}
