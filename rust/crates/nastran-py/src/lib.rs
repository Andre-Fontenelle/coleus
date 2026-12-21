//! PyO3 + rust-numpy thin Python extension frontend (`_nastran_rs`).
//!
//! Built with `abi3-py310` for standard CPython 3.10+.
//! Free-threaded builds (`3.13t` / `3.14t`) are explicitly unsupported until `abi3t`
//! or dedicated free-threaded wheel builds land.

use std::collections::HashMap;

use nastran_core::{
    CBar, CancellationToken, Conm2, CoordCard, CoordKind, EigrlCard, Mat1, Model, ModelParams,
    MpcEquation, MpcTerm, NastranError, NormMethod, PBar, SolveConfig, SolveMode,
};
use nastran_sol103::Sol103Result;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

fn map_nastran_err(err: NastranError) -> PyErr {
    match err {
        NastranError::Fatal { .. } | NastranError::MemoryBudgetExceeded { .. } => {
            PyValueError::new_err(err.to_string())
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Convert an `eid -> col-major (rows, n_modes)` table into a dict of row-major NumPy arrays.
fn element_table_to_dict(
    py: Python<'_>,
    table: &HashMap<u32, Vec<f64>>,
    nm: usize,
    what: &str,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (&eid, col_maj) in table {
        let rows = if nm > 0 { col_maj.len() / nm } else { 0 };
        let mut row_major = vec![0.0f64; rows * nm];
        for m in 0..nm {
            for r in 0..rows {
                row_major[r * nm + m] = col_maj[m * rows + r];
            }
        }
        let arr = numpy::ndarray::Array2::from_shape_vec((rows, nm), row_major)
            .map_err(|e| PyRuntimeError::new_err(format!("{what} shape error: {e}")))?;
        dict.set_item(eid, arr.into_pyarray(py))?;
    }
    Ok(dict.unbind())
}

/// Python-visible SOL 103 result object satisfying the `Sol103ResultView` protocol.
#[pyclass(name = "RustSol103Result")]
pub struct PySol103Result {
    inner: Sol103Result,
}

#[pymethods]
impl PySol103Result {
    #[getter]
    fn backend_name(&self) -> &'static str {
        "rust"
    }

    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.eigenvalues.clone().into_pyarray(py)
    }

    #[getter]
    fn radians<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.radians.clone().into_pyarray(py)
    }

    #[getter]
    fn frequencies_hz<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.frequencies_hz.clone().into_pyarray(py)
    }

    #[getter]
    fn extraction_order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.inner.extraction_order.clone().into_pyarray(py)
    }

    #[getter]
    fn phi_g<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ng = self.inner.n_g_dofs;
        let nm = self.inner.n_modes;
        let mut row_major = vec![0.0f64; ng * nm];
        for m in 0..nm {
            for r in 0..ng {
                row_major[r * nm + m] = self.inner.phi_g_col_major[m * ng + r];
            }
        }
        let arr = numpy::ndarray::Array2::from_shape_vec((ng, nm), row_major)
            .map_err(|e| PyRuntimeError::new_err(format!("phi_g shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn q_g<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ng = self.inner.n_g_dofs;
        let nm = self.inner.n_modes;
        let mut row_major = vec![0.0f64; ng * nm];
        for m in 0..nm {
            for r in 0..ng {
                row_major[r * nm + m] = self.inner.q_g_col_major[m * ng + r];
            }
        }
        let arr = numpy::ndarray::Array2::from_shape_vec((ng, nm), row_major)
            .map_err(|e| PyRuntimeError::new_err(format!("q_g shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn element_forces<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        element_table_to_dict(py, &self.inner.element_forces, self.inner.n_modes, "element_forces")
    }

    /// Element modal stresses (`OES1`): `eid -> (n_per_mode, n_modes)` array.
    #[getter]
    fn element_stresses<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        element_table_to_dict(py, &self.inner.element_stresses, self.inner.n_modes, "element_stresses")
    }

    #[getter]
    fn is_rigid_body<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.inner.is_rigid_body.clone().into_pyarray(py)
    }

    #[getter]
    fn is_negative_eig<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.inner.is_negative_eig.clone().into_pyarray(py)
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.residuals.clone().into_pyarray(py)
    }

    #[getter]
    fn gen_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.gen_mass.clone().into_pyarray(py)
    }

    #[getter]
    fn gen_stiff<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.gen_stiff.clone().into_pyarray(py)
    }

    #[getter]
    fn max_m_ortho_err(&self) -> f64 {
        self.inner.max_m_ortho_err
    }

    #[getter]
    fn sturm_status(&self) -> &'static str {
        self.inner.sturm_status.as_str()
    }

    #[getter]
    fn sturm_detail(&self) -> &str {
        &self.inner.sturm_detail
    }

    #[getter]
    fn sturm_low_count(&self) -> usize {
        self.inner.sturm_low_count
    }

    #[getter]
    fn sturm_high_count(&self) -> Option<usize> {
        self.inner.sturm_high_count
    }

    #[getter]
    fn shift_used(&self) -> f64 {
        self.inner.shift_used
    }

    #[getter]
    fn solver_used(&self) -> &str {
        &self.inner.solver_used
    }

    #[getter]
    fn total_mass_input_units(&self) -> f64 {
        self.inner.total_mass_input_units
    }

    #[getter]
    fn gpwg_cg<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.gpwg_cg.to_vec().into_pyarray(py)
    }

    #[getter]
    fn gpwg_m0<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut flat = Vec::with_capacity(36);
        for row in &self.inner.gpwg_m0 {
            flat.extend_from_slice(row);
        }
        let arr = numpy::ndarray::Array2::from_shape_vec((6, 6), flat)
            .map_err(|e| PyRuntimeError::new_err(format!("gpwg_m0 shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn gpwg_principal_inertias<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.gpwg_principal_inertias.to_vec().into_pyarray(py)
    }

    #[getter]
    fn effective_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let nm = self.inner.n_modes;
        let arr = numpy::ndarray::Array2::from_shape_vec(
            (nm, 6),
            self.inner.effective_mass_row_major.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("effective_mass shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn participation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let nm = self.inner.n_modes;
        let arr = numpy::ndarray::Array2::from_shape_vec(
            (nm, 6),
            self.inner.participation_row_major.clone(),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("participation shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn autospc_dofs(&self) -> Vec<(u32, u8, f64)> {
        self.inner.autospc_dofs.clone()
    }

    #[getter]
    fn rbmg_active(&self) -> bool {
        self.inner.rbmg.active
    }

    #[getter]
    fn rbmg_passed(&self) -> bool {
        self.inner.rbmg.passed
    }

    #[getter]
    fn rbmg_max_epsilon(&self) -> f64 {
        self.inner.rbmg.max_epsilon
    }

    #[getter]
    fn rbmg_status_msg(&self) -> &str {
        &self.inner.rbmg.status_msg
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    #[getter]
    fn f06_text(&self) -> &str {
        &self.inner.f06_text
    }
}

fn extract_model_from_py(py_model: &Bound<'_, PyAny>) -> PyResult<Model> {
    let mut model = Model {
        title: py_model.getattr("title")?.extract::<String>()?,
        ..Default::default()
    };

    // Grids
    for g in py_model.getattr("grids")?.try_iter()? {
        let g = g?;
        let gid: u32 = g.getattr("gid")?.extract()?;
        let xyz: (f64, f64, f64) = g.getattr("xyz")?.extract()?;
        let cp: u32 = g
            .getattr("cp")
            .and_then(|v| v.extract())
            .unwrap_or(0);
        let cd: u32 = g
            .getattr("cd")
            .and_then(|v| v.extract())
            .unwrap_or(0);
        let ps: Vec<u8> = g
            .getattr("ps")
            .and_then(|v| v.extract())
            .unwrap_or_default();
        model.grids.push(gid, [xyz.0, xyz.1, xyz.2], cp, cd, &ps);
    }

    // Optional SPOINTs
    if let Ok(sp_attr) = py_model.getattr("spoint_ids") {
        model.spoint_ids = sp_attr.extract::<Vec<u32>>()?;
    }

    // Optional CORD2x coordinate systems
    if let Ok(coords_attr) = py_model.getattr("coords") {
        for c in coords_attr.try_iter()? {
            let c = c?;
            let cid: u32 = c.getattr("cid")?.extract()?;
            let kind_str: String = c.getattr("kind")?.extract()?;
            let kind = match kind_str.to_ascii_uppercase().as_str() {
                "CORD2R" | "R" | "RECTANGULAR" => CoordKind::Rectangular,
                "CORD2C" | "C" | "CYLINDRICAL" => CoordKind::Cylindrical,
                "CORD2S" | "S" | "SPHERICAL" => CoordKind::Spherical,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unsupported coordinate kind: {other}"
                    )));
                }
            };
            let rid: u32 = c.getattr("rid").and_then(|v| v.extract()).unwrap_or(0);
            let a: (f64, f64, f64) = c.getattr("a")?.extract()?;
            let b: (f64, f64, f64) = c.getattr("b")?.extract()?;
            let cpt: (f64, f64, f64) = c.getattr("c")?.extract()?;
            model.coords.push(CoordCard {
                cid,
                kind,
                rid,
                a: [a.0, a.1, a.2],
                b: [b.0, b.1, b.2],
                c: [cpt.0, cpt.1, cpt.2],
            });
        }
    }

    // Materials (dict mid -> Mat1)
    let mats_dict: HashMap<u32, Bound<'_, PyAny>> = py_model.getattr("materials")?.extract()?;
    for (mid, m_obj) in mats_dict {
        let mat = Mat1 {
            mid,
            e: m_obj.getattr("E")?.extract()?,
            nu: m_obj.getattr("nu")?.extract()?,
            rho: m_obj.getattr("rho")?.extract()?,
        };
        model.materials.insert(mid, mat);
    }

    // PBars (dict pid -> PBar)
    let pbars_dict: HashMap<u32, Bound<'_, PyAny>> = py_model.getattr("pbars")?.extract()?;
    for (pid, p_obj) in pbars_dict {
        let pbar = PBar {
            pid,
            mid: p_obj.getattr("mid")?.extract()?,
            area: p_obj.getattr("A")?.extract()?,
            iz: p_obj.getattr("Iz")?.extract()?,
            iy: p_obj.getattr("Iy")?.extract()?,
            j: p_obj.getattr("J")?.extract()?,
            k1: p_obj.getattr("k1").and_then(|v| v.extract()).unwrap_or(None),
            k2: p_obj.getattr("k2").and_then(|v| v.extract()).unwrap_or(None),
        };
        model.pbars.insert(pid, pbar);
    }

    // CBars
    for b_obj in py_model.getattr("cbars")?.try_iter()? {
        let b_obj = b_obj?;
        let v: (f64, f64, f64) = b_obj.getattr("v")?.extract()?;
        model.cbars.push(CBar {
            eid: b_obj.getattr("eid")?.extract()?,
            pid: b_obj.getattr("pid")?.extract()?,
            ga: b_obj.getattr("ga")?.extract()?,
            gb: b_obj.getattr("gb")?.extract()?,
            v: [v.0, v.1, v.2],
        });
    }

    // CONM2s
    for c_obj in py_model.getattr("conm2s")?.try_iter()? {
        let c_obj = c_obj?;
        let off: (f64, f64, f64) = c_obj.getattr("offset")?.extract()?;
        let cid: u32 = c_obj.getattr("cid").and_then(|v| v.extract()).unwrap_or(0);
        model.conm2s.push(Conm2 {
            eid: c_obj.getattr("eid")?.extract()?,
            gid: c_obj.getattr("gid")?.extract()?,
            cid,
            m: c_obj.getattr("m")?.extract()?,
            offset: [off.0, off.1, off.2],
            ixx: c_obj.getattr("Ixx")?.extract()?,
            iyy: c_obj.getattr("Iyy")?.extract()?,
            izz: c_obj.getattr("Izz")?.extract()?,
            iyx: c_obj.getattr("Iyx")?.extract()?,
            izx: c_obj.getattr("Izx")?.extract()?,
            izy: c_obj.getattr("Izy")?.extract()?,
        });
    }

    // SPCs, OMITs, SUPORTs
    for item in py_model.getattr("spcs")?.try_iter()? {
        let (id, comps): (u32, Vec<u8>) = item?.extract()?;
        model.spcs.push((id, comps));
    }
    for item in py_model.getattr("omits")?.try_iter()? {
        let (id, comps): (u32, Vec<u8>) = item?.extract()?;
        model.omits.push((id, comps));
    }
    for item in py_model.getattr("suports")?.try_iter()? {
        let (id, comps): (u32, Vec<u8>) = item?.extract()?;
        model.suports.push((id, comps));
    }

    // MPCs
    for m_obj in py_model.getattr("mpcs")?.try_iter()? {
        let m_obj = m_obj?;
        let raw_terms: Vec<(u32, u8, f64)> = m_obj.getattr("terms")?.extract()?;
        let terms = raw_terms
            .into_iter()
            .map(|(gid, comp, coeff)| MpcTerm { gid, comp, coeff })
            .collect();
        model.mpcs.push(MpcEquation { terms });
    }

    // EIGRL
    let eigrl_obj = py_model.getattr("eigrl")?;
    let nd_opt: Option<isize> = eigrl_obj.getattr("nd")?.extract()?;
    if let Some(nd_i) = nd_opt
        && nd_i < 1
    {
        return Err(PyValueError::new_err(format!(
            "EIGRL ND must be >= 1 (got {nd_i})."
        )));
    }
    let norm_str: String = eigrl_obj.getattr("norm")?.extract()?;
    let norm = match norm_str.to_ascii_uppercase().as_str() {
        "MASS" => NormMethod::Mass,
        "MAX" => NormMethod::Max,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported EIGRL NORM method: {other}"
            )));
        }
    };
    let maxset: usize = eigrl_obj
        .getattr("maxset")
        .and_then(|v| v.extract())
        .unwrap_or(7);

    model.eigrl = EigrlCard {
        v1: eigrl_obj.getattr("v1")?.extract()?,
        v2: eigrl_obj.getattr("v2")?.extract()?,
        nd: nd_opt.map(|v| v as usize),
        norm,
        maxset,
    };

    // Global PARAMs
    model.params = ModelParams {
        coupmass: py_model.getattr("coupmass")?.extract()?,
        wtmass: py_model.getattr("wtmass")?.extract()?,
        autospc: py_model.getattr("autospc")?.extract()?,
        epzero: py_model.getattr("epzero")?.extract()?,
        grdpnt: py_model.getattr("grdpnt")?.extract()?,
        ..ModelParams::default()
    };

    Ok(model)
}

/// Solved subcase wrapper returned by `_nastran_rs.run_bdf_file` / `run_bdf_str`.
#[pyclass(name = "RustSubcaseResult")]
pub struct PySubcaseResult {
    subcase_id: u32,
    label: String,
    ema_reused: bool,
    psi_transformed_grdpnt: bool,
    result: Py<PySol103Result>,
}

#[pymethods]
impl PySubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.subcase_id
    }

    #[getter]
    fn label(&self) -> &str {
        &self.label
    }

    #[getter]
    fn ema_reused(&self) -> bool {
        self.ema_reused
    }

    #[getter]
    fn psi_transformed_grdpnt(&self) -> bool {
        self.psi_transformed_grdpnt
    }

    #[getter]
    fn result(&self, py: Python<'_>) -> Py<PySol103Result> {
        self.result.clone_ref(py)
    }
}

/// Run the full 12-step Rust SOL 103 pipeline on a Python `NastranModel` with GIL released.
#[pyfunction]
#[pyo3(signature = (py_model, *, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, diagnostic = false, indefinite_plugin_path = None, max_sturm_probes = 24))]
fn run_sol103(
    py: Python<'_>,
    py_model: &Bound<'_, PyAny>,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    diagnostic: bool,
    indefinite_plugin_path: Option<String>,
    max_sturm_probes: usize,
) -> PyResult<PySol103Result> {
    let model = extract_model_from_py(py_model)?;
    let config = SolveConfig {
        mode: if diagnostic {
            SolveMode::Diagnostic
        } else {
            SolveMode::Production
        },
        num_threads,
        seed,
        memory_budget_bytes: None,
        strict_coord_singularity,
        dense_threshold,
        indefinite_plugin_path,
        max_sturm_probes,
        ..SolveConfig::default()
    };

    let result = py
        .detach(move || nastran_sol103::run_sol103(&model, &config, &CancellationToken::new()))
        .map_err(map_nastran_err)?;

    Ok(PySol103Result { inner: result })
}

/// Parse and solve a NASTRAN `.bdf` file (multi-SUBCASE, INCLUDE, small/large/free-field) with GIL released.
#[pyfunction]
#[pyo3(signature = (path, *, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, indefinite_plugin_path = None, max_sturm_probes = 24))]
fn run_bdf_file(
    py: Python<'_>,
    path: String,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    indefinite_plugin_path: Option<String>,
    max_sturm_probes: usize,
) -> PyResult<Vec<PySubcaseResult>> {
    let config = SolveConfig {
        mode: SolveMode::Production,
        num_threads,
        seed,
        memory_budget_bytes: None,
        strict_coord_singularity,
        dense_threshold,
        indefinite_plugin_path,
        max_sturm_probes,
        ..SolveConfig::default()
    };
    let solved = py
        .detach(move || {
            let deck = nastran_bdf::parse_bdf_file(std::path::Path::new(&path))?;
            nastran_sol103::run_sol103_deck(&deck, &config, &CancellationToken::new())
        })
        .map_err(map_nastran_err)?;

    let mut out = Vec::with_capacity(solved.len());
    for sc in solved {
        let py_res = Py::new(py, PySol103Result { inner: sc.result })?;
        out.push(PySubcaseResult {
            subcase_id: sc.subcase_id,
            label: sc.label,
            ema_reused: sc.ema_reused,
            psi_transformed_grdpnt: sc.psi_transformed_grdpnt,
            result: py_res,
        });
    }
    Ok(out)
}

/// Parse and solve an in-memory NASTRAN `.bdf` string (optional `base_dir` for relative `INCLUDE`) with GIL released.
#[pyfunction]
#[pyo3(signature = (content, *, base_dir = None, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, indefinite_plugin_path = None, max_sturm_probes = 24))]
fn run_bdf_str(
    py: Python<'_>,
    content: String,
    base_dir: Option<String>,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    indefinite_plugin_path: Option<String>,
    max_sturm_probes: usize,
) -> PyResult<Vec<PySubcaseResult>> {
    let config = SolveConfig {
        mode: SolveMode::Production,
        num_threads,
        seed,
        memory_budget_bytes: None,
        strict_coord_singularity,
        dense_threshold,
        indefinite_plugin_path,
        max_sturm_probes,
        ..SolveConfig::default()
    };
    let solved = py
        .detach(move || {
            let bd = base_dir.as_deref().map(std::path::Path::new);
            let deck = nastran_bdf::parse_bdf_str(&content, bd)?;
            nastran_sol103::run_sol103_deck(&deck, &config, &CancellationToken::new())
        })
        .map_err(map_nastran_err)?;

    let mut out = Vec::with_capacity(solved.len());
    for sc in solved {
        let py_res = Py::new(py, PySol103Result { inner: sc.result })?;
        out.push(PySubcaseResult {
            subcase_id: sc.subcase_id,
            label: sc.label,
            ema_reused: sc.ema_reused,
            psi_transformed_grdpnt: sc.psi_transformed_grdpnt,
            result: py_res,
        });
    }
    Ok(out)
}

/// Return build and capability metadata for `_nastran_rs`.
#[pyfunction]
fn backend_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("name", "_nastran_rs")?;
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("faer_version", "0.24.4")?;
    info.set_item("abi", "abi3-py310")?;
    info.set_item("free_threaded_supported", false)?;
    info.set_item("metis_enabled", cfg!(feature = "metis"))?;
    info.set_item("fault_injection_enabled", cfg!(feature = "fault-injection"))?;
    info.set_item(
        "available_parallelism",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    )?;
    Ok(info.unbind())
}

/// Phase 0 ABI verification helper: reads a 2D `float64` NumPy array, scales it by
/// `scale` with the GIL released (`py.detach`), and returns a newly allocated NumPy array.
#[pyfunction]
fn verify_numpy_abi3<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray2<'py, f64>,
    scale: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let view = arr.as_array();
    let (nrows, ncols) = view.dim();
    let input: Vec<f64> = view.iter().copied().collect();

    let out_vec: Vec<f64> = py.detach(move || input.into_iter().map(|v| v * scale).collect());

    let out_arr = numpy::ndarray::Array2::from_shape_vec((nrows, ncols), out_vec)
        .map_err(|e| PyRuntimeError::new_err(format!("shape error: {e}")))?;
    Ok(out_arr.into_pyarray(py))
}

/// Phase 0 SPD sparse solve smoke test exercising `FaerSpdCholesky` + `py.detach`
/// + `rust-numpy` under `abi3-py310`.
#[pyfunction]
#[pyo3(signature = (nrows, col_ptr, row_idx, values, rhs, ordering = "amd"))]
fn solve_spd_smoke<'py>(
    py: Python<'py>,
    nrows: usize,
    col_ptr: PyReadonlyArray1<'py, u32>,
    row_idx: PyReadonlyArray1<'py, u32>,
    values: PyReadonlyArray1<'py, f64>,
    rhs: PyReadonlyArray2<'py, f64>,
    ordering: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let col_ptr_v = col_ptr.as_slice()?.to_vec();
    let row_idx_v = row_idx.as_slice()?.to_vec();
    let values_v = values.as_slice()?.to_vec();
    let rhs_view = rhs.as_array();
    let (rhs_rows, rhs_cols) = rhs_view.dim();
    if rhs_rows != nrows {
        return Err(PyRuntimeError::new_err(format!(
            "rhs nrows ({rhs_rows}) != matrix nrows ({nrows})"
        )));
    }
    let rhs_vec: Vec<f64> = rhs_view.iter().copied().collect();
    let ordering_owned = ordering.to_string();

    let solved_row_major: Vec<f64> = py
        .detach(move || {
            nastran_sol103::spd_solve_smoke(
                nrows,
                col_ptr_v,
                row_idx_v,
                values_v,
                &rhs_vec,
                rhs_cols,
                &ordering_owned,
            )
            .map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)?;

    let out_arr = numpy::ndarray::Array2::from_shape_vec((rhs_rows, rhs_cols), solved_row_major)
        .map_err(|e| PyRuntimeError::new_err(format!("shape error: {e}")))?;
    Ok(out_arr.into_pyarray(py))
}

#[pymodule]
fn _nastran_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySol103Result>()?;
    m.add_class::<PySubcaseResult>()?;
    m.add_function(wrap_pyfunction!(run_sol103, m)?)?;
    m.add_function(wrap_pyfunction!(run_bdf_file, m)?)?;
    m.add_function(wrap_pyfunction!(run_bdf_str, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(verify_numpy_abi3, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spd_smoke, m)?)?;
    Ok(())
}
