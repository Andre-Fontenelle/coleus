//! PyO3 + rust-numpy thin Python extension frontend (`coleus._core`).
//!
//! Built with `abi3-py310` for standard CPython 3.10+.
//! Free-threaded builds (`3.13t` / `3.14t`) are explicitly unsupported until `abi3t`
//! or dedicated free-threaded wheel builds land.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use nastran_core::{
    CBar, CancellationToken, Conm2, CoordCard, CoordKind, DeckRequest, EigrlCard, Mat1, Model, ModelParams,
    MpcEquation, MpcTerm, NastranError, NormMethod, PBar, ProgressEvent, ProgressSink,
    SolveConfig, SolveMode,
};
use nastran_sol103::output::{flatbin, npy, op2};
use nastran_sol103::edit::{CardEdit, Changes, FieldValue, NewCard, all_cards, card_values, edited, incomplete, materials_of, users_of, values_of_cards};
use nastran_sol103::sweep::{Axis, Property, SweepPoint, SweepResult, run_sweep};
use nastran_sol103::viewer::{Card, RetainedModel, SECTION_NAMES, TYPE_NAMES, Value, ViewerData, ViewerHandle, ViewerSource};
use nastran_sol103::{Sol103Result, SubcaseResult, viz};
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyIOError, PyIndexError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple};

create_exception!(
    coleus,
    SolveCancelled,
    PyException,
    "Raised when a solve stops at a phase boundary because its CancellationToken was cancelled."
);

fn map_nastran_err(err: NastranError) -> PyErr {
    match err {
        NastranError::Cancelled => SolveCancelled::new_err(err.to_string()),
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

fn rows_to_py<'py>(py: Python<'py>, rows: &[(String, Value)]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for (name, v) in rows {
        match v {
            Value::Int(i) => out.append((name, i))?,
            Value::Real(r) => out.append((name, r))?,
            Value::Text(t) => out.append((name, t))?,
        }
    }
    Ok(out)
}

fn card_to_py<'py>(py: Python<'py>, card: &Card) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("title", &card.title)?;
    d.set_item("values", rows_to_py(py, &card.rows)?)?;
    Ok(d)
}

/// Python-visible SOL 103 result object satisfying the `Sol103ResultView` protocol.
#[pyclass(name = "Sol103Result", module = "coleus")]
pub struct PySol103Result {
    /// What it was solved from, if that was a model with other values.
    origin: Option<Arc<Origin>>,
    /// File of the model, in full.
    path: Option<std::path::PathBuf>,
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

    /// `PARAM,WTMASS` of this subcase.
    #[getter]
    fn wtmass(&self) -> PyResult<f64> {
        let handle = self.inner.viewer.as_ref();
        handle.map(|h| h.params().wtmass).ok_or_else(|| PyRuntimeError::new_err("the result does not keep its model"))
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

    #[getter]
    fn title(&self) -> &str {
        &self.inner.title
    }

    /// File the model was read from, if any.
    #[getter]
    fn path(&self) -> Option<std::path::PathBuf> {
        self.path.clone()
    }

    #[getter]
    fn n_modes(&self) -> usize {
        self.inner.n_modes
    }

    #[getter]
    fn n_g_dofs(&self) -> usize {
        self.inner.n_g_dofs
    }

    /// Memory of the shapes, constraint forces, element forces and stresses, in bytes.
    #[getter]
    fn n_bytes(&self) -> usize {
        let r = &self.inner;
        let tables: usize = r.element_forces.values().chain(r.element_stresses.values()).map(Vec::len).sum();
        size_of::<f64>() * (r.phi_g_col_major.len() + r.q_g_col_major.len() + tables)
    }

    /// `(n_g_dofs, 3)` int64 rows `(external_id, comp, is_spoint)` of `phi_g` / `q_g`.
    #[getter]
    fn g_dof_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let flat: Vec<i64> = self
            .inner
            .g_dof_map
            .iter()
            .flat_map(|&(id, c, sp)| [id as i64, c as i64, sp as i64])
            .collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((self.inner.g_dof_map.len(), 3), flat)
            .map_err(|e| PyRuntimeError::new_err(format!("g_dof_map shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    #[getter]
    fn grid_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.inner.geometry.grid_ids.clone().into_pyarray(py)
    }

    /// `(n_grids, 3)` Basic coordinates.
    #[getter]
    fn grid_xyz_basic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let g = &self.inner.geometry.grid_xyz_basic;
        let flat: Vec<f64> = g.iter().flatten().copied().collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((g.len(), 3), flat)
            .map_err(|e| PyRuntimeError::new_err(format!("grid_xyz_basic shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    /// Packed little-endian display mesh (`viz::pack_mesh` layout) for Three.js.
    fn mesh_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let buf = py.detach(|| viz::pack_mesh(&self.inner.geometry));
        PyBytes::new(py, &buf)
    }

    /// Little-endian `float32[3 * n_grids]` Basic translations of 0-based mode `mode`.
    fn mode_bytes<'py>(&self, py: Python<'py>, mode: usize) -> PyResult<Bound<'py, PyBytes>> {
        if mode >= self.inner.n_modes {
            return Err(PyIndexError::new_err(format!(
                "mode {mode} out of range (n_modes = {})",
                self.inner.n_modes
            )));
        }
        let buf = py.detach(|| viz::pack_mode_f32(&self.inner, mode)).map_err(map_nastran_err)?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Viewer tables that are small for any mesh: element type names, referenced properties,
    /// names of the `viewer_mesh_bytes` sections, and `model_key`, equal for results that share
    /// one model. Built on first use.
    fn viewer_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        viewer_info_to_py(py, py.detach(|| self.inner.viewer_data()).map_err(map_nastran_err)?)
    }

    /// Packed element table, grids and display topology (`ViewerData::pack` layout).
    fn viewer_mesh_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let buf = py.detach(|| self.inner.viewer_data().map(|d| d.pack())).map_err(map_nastran_err)?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Element, property and material values of element `eid`. `card`, such as "CONM2", tells
    /// apart elements with the same ID.
    #[pyo3(signature = (eid, *, card = None))]
    fn element_info<'py>(&self, py: Python<'py>, eid: u32, card: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
        let handle = self.inner.viewer.as_ref();
        element_info_to_py(py, handle.ok_or_else(|| PyRuntimeError::new_err("the result does not keep its model"))?, eid, card)
    }

    /// IDs of all elements (ascending, rigid elements included): the rows of
    /// `element_strain_energy`.
    #[getter]
    fn element_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let data = py.detach(|| self.inner.viewer_data()).map_err(map_nastran_err)?;
        Ok(data.elem_ids.clone().into_pyarray(py))
    }

    /// `(n_elements, n_modes)` strain energies `0.5 u_e^T K_e u_e`, with `NaN` rows for elements
    /// without stiffness (`CONM2`, `RBE2`, `RBAR`, `RBE3`). Computed for all modes on the first call,
    /// with the GIL released, then cached.
    fn element_strain_energy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (n_modes, values) = py
            .detach(|| self.inner.strain_energy().map(|e| (e.n_modes, e.values.clone())))
            .map_err(map_nastran_err)?;
        let n_elem = values.len().checked_div(n_modes).unwrap_or(0);
        let arr = numpy::ndarray::Array2::from_shape_vec((n_elem, n_modes), values)
            .map_err(|e| PyRuntimeError::new_err(format!("strain energy shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    /// Whether `element_strain_energy` has already been computed.
    #[getter]
    fn strain_energy_ready(&self) -> bool {
        self.inner.strain_energy_if_ready().is_some()
    }

    /// Strain energies of 0-based `mode` as `float64` total, then `float32[n_elements]`
    /// percentages of it (`NaN` without stiffness). Computes them if needed.
    fn strain_energy_bytes<'py>(&self, py: Python<'py>, mode: usize) -> PyResult<Bound<'py, PyBytes>> {
        if mode >= self.inner.n_modes {
            return Err(PyIndexError::new_err(format!(
                "mode {mode} out of range (n_modes = {})",
                self.inner.n_modes
            )));
        }
        let buf = py
            .detach(|| self.inner.strain_energy().map(|e| e.pack_mode(mode)))
            .map_err(map_nastran_err)?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Write the full `.f06` report (summary + all eigenvectors) to `path`.
    fn write_f06(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| -> std::io::Result<()> {
            nastran_sol103::output::write_f06(&self.inner, &mut std::fs::File::create(&path)?)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Write one `.npy` per result array into directory `path`; returns the file paths.
    fn write_npy(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<Vec<std::path::PathBuf>> {
        py.detach(|| npy::write_npy_dir(&self.inner, &path))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Write the flat self-describing binary container (`NRS103FB`) to `path`.
    fn write_binary(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| -> std::io::Result<()> {
            let mut w = std::io::BufWriter::new(std::fs::File::create(&path)?);
            flatbin::write_flat_binary(&self.inner, &mut w)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Write a single-subcase `.op2` (`LAMA`, `OUGV1`, `OQG1`; 32-bit) to `path`.
    #[pyo3(signature = (path, subcase_id = 1))]
    fn write_op2(&self, py: Python<'_>, path: std::path::PathBuf, subcase_id: u32) -> PyResult<()> {
        py.detach(|| -> std::io::Result<()> {
            op2::write_op2(&[(subcase_id, &self.inner)], op2::today_utc(), std::fs::File::create(&path)?)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

fn viewer_info_to_py(py: Python<'_>, data: Arc<ViewerData>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("types", TYPE_NAMES)?;
    d.set_item("sections", SECTION_NAMES)?;
    d.set_item("properties", data.props.iter().map(|p| (p.card, p.pid)).collect::<Vec<_>>())?;
    d.set_item("model_key", Arc::as_ptr(&data) as usize)?;
    Ok(d)
}

fn element_info_to_py<'py>(py: Python<'py>, handle: &ViewerHandle, eid: u32, card: Option<&str>) -> PyResult<Bound<'py, PyDict>> {
    let e = py
        .detach(|| handle.data()?.elem_index(eid, card).map(|index| handle.element_details(index)).transpose())
        .map_err(map_nastran_err)?
        .ok_or_else(|| PyKeyError::new_err(format!("no {} with ID {eid}", card.unwrap_or("element"))))?;
    let d = PyDict::new(py);
    d.set_item("id", e.eid)?;
    d.set_item("type", e.type_name)?;
    d.set_item("pid", e.pid)?;
    d.set_item("grids", e.grids)?;
    d.set_item("values", rows_to_py(py, &e.element)?)?;
    d.set_item("property", e.property.as_ref().map(|c| card_to_py(py, c)).transpose()?)?;
    d.set_item("materials", e.materials.iter().map(|c| card_to_py(py, c)).collect::<PyResult<Vec<_>>>()?)?;
    Ok(d)
}

/// Model that can be solved, from a `.bdf` file or from results, for `coleus.viewer.show`.
#[pyclass(name = "Model", module = "coleus", frozen)]
pub struct PyModel {
    title: String,
    warnings: Vec<String>,
    skipped: Vec<(String, usize)>,
    handle: ViewerHandle,
    /// What to solve, or why that is not possible.
    deck: Result<DeckRequest, String>,
    /// The deck has no `EIGRL`, and the number of modes is `DEFAULT_MODES`.
    default_modes: bool,
    path: Option<std::path::PathBuf>,
}

/// Modes to solve for if the deck has no `EIGRL`; all of them could take very long.
const DEFAULT_MODES: usize = 10;

impl PyModel {
    fn new(read: nastran_bdf::ModelOnly, path: Option<std::path::PathBuf>) -> Result<Self, NastranError> {
        if read.model.grids.is_empty() {
            return Err(NastranError::fatal_2101("IFP", "The file has no GRID cards."));
        }
        let source = ViewerSource::new(RetainedModel::Model(read.model), &SolveConfig::default());
        let handle = ViewerHandle::new(source, read.params);
        handle.data()?; // so that a model that cannot be shown is rejected here
        let mut deck = read.deck.map_err(|e| e.to_string());
        let mut default_modes = false;
        for e in deck.iter_mut().flat_map(|d| &mut d.subcases).map(|sc| &mut sc.eigrl) {
            // Only the default card, used for a deck without any, has no limit at all.
            if e.v1.is_none() && e.v2.is_none() && e.nd.is_none() {
                e.nd = Some(DEFAULT_MODES);
                default_modes = true;
            }
        }
        Ok(Self { title: read.title, warnings: read.warnings, skipped: read.skipped, handle, deck, default_modes, path })
    }

    fn deck(&self) -> PyResult<&DeckRequest> {
        self.deck.as_ref().map_err(|e| PyValueError::new_err(e.clone()))
    }

    /// This model, for a result that is solved with `settings`.
    fn origin(&self, settings: Settings) -> PyResult<Origin> {
        Ok(Origin {
            title: self.title.clone(),
            warnings: self.warnings.clone(),
            skipped: self.skipped.clone(),
            handle: self.handle.clone(),
            deck: self.deck()?.clone(),
            default_modes: self.default_modes,
            settings,
        })
    }

    /// Like `deck_with`, but an error if a new card lacks a value that solving needs.
    fn complete_deck_with(&self, settings: &Settings) -> PyResult<DeckRequest> {
        let deck = self.deck_with(settings)?;
        if let Some((title, missing)) = incomplete(&deck.base_model, &settings.changes.added).first() {
            return Err(PyValueError::new_err(format!("{title} has no {} yet.", missing.join(", "))));
        }
        Ok(deck)
    }

    /// The deck with `settings` in all of its subcases.
    fn deck_with(&self, settings: &Settings) -> PyResult<DeckRequest> {
        let mut deck = self.deck()?.clone();
        if let Some(t) = &settings.title {
            deck.title = t.clone();
        }
        if !settings.changes.is_empty() {
            deck.base_model = Arc::new(edited(&deck.base_model, &settings.changes).map_err(PyValueError::new_err)?);
        }
        for sc in &mut deck.subcases {
            settings.apply_params(&mut sc.params);
            let e = &mut sc.eigrl;
            e.nd = settings.modes.unwrap_or(e.nd);
            e.v1 = settings.v1.unwrap_or(e.v1);
            e.v2 = settings.v2.unwrap_or(e.v2);
            if settings.changes_eigrl() {
                if e.nd.is_none() && e.v2.is_none() {
                    return Err(PyValueError::new_err("Give a number of modes or a highest frequency; all modes could take very long."));
                }
                if let (Some(a), Some(b)) = (e.v1, e.v2)
                    && a >= b
                {
                    return Err(PyValueError::new_err(format!("The lowest frequency ({a}) must be below the highest ({b}).")));
                }
            }
        }
        if self.default_modes && !settings.changes_eigrl() {
            deck.parse_warnings.push(format!("No EIGRL card: solved for the {DEFAULT_MODES} lowest modes."));
        }
        Ok(deck)
    }

    /// The viewer data with `settings`.
    fn handle_with(&self, settings: Option<&Bound<'_, PyDict>>) -> PyResult<ViewerHandle> {
        let settings = self.settings_from(settings)?;
        let mut params = *self.handle.params();
        settings.apply_params(&mut params);
        let mut source = self.handle.source().clone();
        if !settings.changes.is_empty() {
            source = source.with_values(&settings.changes).map_err(PyValueError::new_err)?;
        }
        Ok(ViewerHandle::new(source, params))
    }

    /// Edited models share the display data of the deck. Here it is that of the elements as they are with `settings`.
    fn display_data(&self, py: Python<'_>, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Arc<ViewerData>> {
        let handle = self.handle_with(settings)?;
        let new = settings.is_some();
        py.detach(|| if new { ViewerData::build(handle.source().model()).map(Arc::new) } else { handle.data() }).map_err(map_nastran_err)
    }

    fn settings_from(&self, given: Option<&Bound<'_, PyDict>>) -> PyResult<Settings> {
        let mut s = Settings::default();
        let Some(given) = given else { return Ok(s) };
        let mut copied: BTreeMap<String, String> = BTreeMap::new();
        for (key, v) in given {
            let key: String = key.extract()?;
            let bad = |what: &str| PyValueError::new_err(format!("{key} must be {what}."));
            let real = |ok: fn(f64) -> bool, what: &str| {
                v.extract::<f64>().ok().filter(|x| x.is_finite() && ok(*x)).ok_or_else(|| bad(what))
            };
            let none = v.is_none();
            match key.as_str() {
                "title" => s.title = Some(v.extract().map_err(|_| bad("text"))?),
                "modes" if none => s.modes = Some(None),
                "modes" => {
                    let n = v.extract::<usize>().ok().filter(|n| *n > 0);
                    s.modes = Some(Some(n.ok_or_else(|| bad("a whole number above 0"))?));
                }
                "v1" => s.v1 = Some(if none { None } else { Some(real(|_| true, "a number")?) }),
                "v2" => s.v2 = Some(if none { None } else { Some(real(|_| true, "a number")?) }),
                "wtmass" => s.wtmass = Some(real(|x| x > 0.0, "a number above 0")?),
                "k6rot" => s.k6rot = Some(real(|x| x >= 0.0, "a number, 0 or above")?),
                "coupmass" => s.coupmass = Some(v.extract().map_err(|_| bad("true or false"))?),
                "autospc" => s.autospc = Some(v.extract().map_err(|_| bad("true or false"))?),
                "grdpnt" => {
                    let known = |g: &i32| matches!(g, -1 | 0) || u32::try_from(*g).is_ok_and(|g| self.handle.source().model().grids.ids.contains(&g));
                    s.grdpnt = Some(v.extract::<i32>().ok().filter(known).ok_or_else(|| bad("the ID of a grid, 0 or -1"))?);
                }
                "cards" => {
                    let cards: BTreeMap<String, BTreeMap<String, Option<f64>>> = v.extract().map_err(|_| bad("values by card and name"))?;
                    for (title, values) in cards {
                        let (card, id) = split_title(&title)?;
                        s.changes.cards.push(CardEdit { card: card.into(), id, values: values.into_iter().collect() });
                    }
                }
                "added" => {
                    let added: BTreeMap<String, usize> = v.extract().map_err(|_| bad("numbers of plies by card"))?;
                    for (title, plies) in added {
                        let (card, id) = split_title(&title)?;
                        s.changes.added.push(NewCard { card: card.into(), id, plies, copy_of: None });
                    }
                }
                "copied" => copied = v.extract().map_err(|_| bad("the title of a card of the file by new card"))?,
                _ => return Err(PyValueError::new_err(format!("unknown setting: {key}"))),
            }
        }
        for (title, source) in copied {
            let ((card, id), (kind, from)) = (split_title(&title)?, split_title(&source)?);
            let new = s.changes.added.iter_mut().find(|n| n.card == card && n.id == id);
            let new = new.ok_or_else(|| PyValueError::new_err(format!("{title} is in \"copied\" but not in \"added\".")))?;
            if kind != card {
                return Err(PyValueError::new_err(format!("{title} cannot be a copy of {source}.")));
            }
            new.copy_of = Some(from);
        }
        Ok(s)
    }
}

/// Card name and ID of a title such as "PSHELL 11".
fn split_title(title: &str) -> PyResult<(&str, u32)> {
    let parts = title.split_once(' ').and_then(|(card, id)| Some((card, id.parse().ok()?)));
    parts.ok_or_else(|| PyValueError::new_err(format!("not a card and its ID: {title}")))
}

fn titles(cards: Vec<(&str, u32)>) -> Vec<String> {
    cards.into_iter().map(|(card, id)| format!("{card} {id}")).collect()
}

/// A model as it was read, and the settings that a result was solved with.
#[derive(Clone)]
struct Origin {
    title: String,
    warnings: Vec<String>,
    skipped: Vec<(String, usize)>,
    handle: ViewerHandle,
    deck: DeckRequest,
    default_modes: bool,
    settings: Settings,
}

/// Values that replace those of the deck, in all subcases. `Some(None)` clears a field.
#[derive(Clone, Default)]
struct Settings {
    title: Option<String>,
    modes: Option<Option<usize>>,
    v1: Option<Option<f64>>,
    v2: Option<Option<f64>>,
    wtmass: Option<f64>,
    coupmass: Option<bool>,
    autospc: Option<bool>,
    k6rot: Option<f64>,
    grdpnt: Option<i32>,
    changes: Changes,
}

impl Settings {
    fn changes_eigrl(&self) -> bool {
        self.modes.is_some() || self.v1.is_some() || self.v2.is_some()
    }

    /// Adds these values, in place of other ones for the same fields.
    fn replace(&mut self, values: Changes) {
        for new in values.cards {
            match self.changes.cards.iter_mut().find(|c| c.card == new.card && c.id == new.id) {
                Some(card) => {
                    card.values.retain(|(name, _)| new.values.iter().all(|(n, _)| n != name));
                    card.values.extend(new.values);
                }
                None => self.changes.cards.push(new),
            }
        }
    }

    /// As given to `Model.solve`.
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        macro_rules! set {
            ($($name:ident),*) => { $(if let Some(v) = &self.$name { d.set_item(stringify!($name), v)?; })* };
        }
        set!(title, modes, v1, v2, wtmass, coupmass, autospc, k6rot, grdpnt);
        let (cards, added, copied) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
        for c in &self.changes.cards {
            let values = PyDict::new(py);
            c.values.iter().try_for_each(|(name, v)| values.set_item(name, v))?;
            cards.set_item(format!("{} {}", c.card, c.id), values)?;
        }
        for n in &self.changes.added {
            let title = format!("{} {}", n.card, n.id);
            added.set_item(&title, n.plies)?;
            if let Some(source) = n.copy_of {
                copied.set_item(&title, format!("{} {source}", n.card))?;
            }
        }
        for (key, part) in [("cards", cards), ("added", added), ("copied", copied)] {
            if !part.is_empty() {
                d.set_item(key, part)?;
            }
        }
        Ok(d)
    }

    fn apply_params(&self, p: &mut ModelParams) {
        p.wtmass = self.wtmass.unwrap_or(p.wtmass);
        p.coupmass = self.coupmass.map_or(p.coupmass, |c| if c { 1 } else { -1 });
        p.autospc = self.autospc.unwrap_or(p.autospc);
        p.k6rot = self.k6rot.unwrap_or(p.k6rot);
        p.grdpnt = self.grdpnt.unwrap_or(p.grdpnt);
    }
}

#[pymethods]
impl PyModel {
    /// `TITLE` of the deck, or empty.
    #[getter]
    fn title(&self) -> &str {
        &self.title
    }

    #[getter]
    fn grid_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.handle.source().model().grids.ids.clone().into_pyarray(py)
    }

    /// `PARAM,WTMASS`.
    #[getter]
    fn wtmass(&self) -> f64 {
        self.handle.params().wtmass
    }

    /// Bulk Data cards that are not supported, as `(name, number of cards)`.
    #[getter]
    fn skipped_cards(&self) -> Vec<(String, usize)> {
        self.skipped.clone()
    }

    /// See `Sol103Result.viewer_info`. With `settings` as for `solve`, it is worked out anew.
    #[pyo3(signature = (settings = None))]
    fn viewer_info<'py>(&self, py: Python<'py>, settings: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
        viewer_info_to_py(py, self.display_data(py, settings)?)
    }

    /// See `Sol103Result.viewer_mesh_bytes`. With `settings` as for `solve`, it is worked out anew.
    #[pyo3(signature = (settings = None))]
    fn viewer_mesh_bytes<'py>(&self, py: Python<'py>, settings: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyBytes>> {
        let data = self.display_data(py, settings)?;
        Ok(PyBytes::new(py, &py.detach(|| data.pack())))
    }

    /// Element, property and material values of element `eid`, with `settings` as for `solve`.
    #[pyo3(signature = (eid, settings = None, *, card = None))]
    fn element_info<'py>(
        &self,
        py: Python<'py>,
        eid: u32,
        settings: Option<&Bound<'py, PyDict>>,
        card: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        element_info_to_py(py, &self.handle_with(settings)?, eid, card)
    }

    /// Titles of all materials, such as "MAT1 3", with `settings` as for `solve`.
    #[pyo3(signature = (settings = None))]
    fn materials(&self, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
        Ok(titles(all_cards(self.handle_with(settings)?.source().model(), true)))
    }

    /// Titles of all properties, such as "PSHELL 11", with `settings` as for `solve`.
    #[pyo3(signature = (settings = None))]
    fn properties(&self, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
        Ok(titles(all_cards(self.handle_with(settings)?.source().model(), false)))
    }

    /// The cards added by `settings` that are not complete, and the fields that each lacks.
    fn incomplete(&self, settings: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, Vec<String>>> {
        let changes = self.settings_from(Some(settings))?.changes;
        let model = edited(self.handle.source().model(), &changes).map_err(PyValueError::new_err)?;
        Ok(incomplete(&model, &changes.added).into_iter().collect())
    }

    /// Titles of the card `title`, such as "PSHELL 11", and of the materials it refers to.
    #[pyo3(signature = (title, settings = None))]
    fn cards_of(&self, title: &str, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
        let (card, id) = split_title(title)?;
        let materials = materials_of(self.handle_with(settings)?.source().model(), card, id);
        let materials = materials.ok_or_else(|| PyKeyError::new_err(format!("there is no {title}")))?;
        Ok(std::iter::once(title.to_string()).chain(titles(materials)).collect())
    }

    /// Titles of the properties and `CONROD`s that refer to a material.
    #[pyo3(signature = (mid, settings = None))]
    fn users_of(&self, mid: u32, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
        Ok(titles(users_of(self.handle_with(settings)?.source().model(), mid)))
    }

    /// The values on a card, with `settings` as for `solve`: `(name, value, implied, can be blank, kind)`.
    /// The value is `None` if it is blank, and `implied` is what the solver then uses.
    #[pyo3(signature = (title, settings = None))]
    #[allow(clippy::type_complexity)]
    fn card_values(
        &self,
        title: &str,
        settings: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<(String, Option<f64>, Option<f64>, bool, &'static str)>> {
        let (card, id) = split_title(title)?;
        let values = card_values(self.handle_with(settings)?.source().model(), card, id);
        let values = values.ok_or_else(|| PyKeyError::new_err(format!("there is no {title}")))?;
        Ok(values.into_iter().map(|v| (v.name, v.value, v.implied, v.can_be_blank, v.kind)).collect())
    }

    /// The values on many cards as `{title: {name: value}}`, with `settings` as for `solve`.
    #[pyo3(signature = (titles, settings = None))]
    fn values_of(
        &self,
        titles: Vec<String>,
        settings: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<HashMap<String, HashMap<String, Option<f64>>>> {
        let cards = titles.iter().map(|t| split_title(t)).collect::<PyResult<Vec<_>>>()?;
        let all = values_of_cards(self.handle_with(settings)?.source().model(), &cards);
        let named = |v: Vec<FieldValue>| v.into_iter().map(|v| (v.name, v.value)).collect();
        let missing = |t: &str| PyKeyError::new_err(format!("there is no {t}"));
        titles.iter().zip(all).map(|(t, v)| Ok((t.clone(), named(v.ok_or_else(|| missing(t))?)))).collect()
    }

    /// File the model was read from, if any.
    #[getter]
    fn path(&self) -> Option<std::path::PathBuf> {
        self.path.clone()
    }

    /// Why the deck cannot be solved, or `None`. More can turn out during the solve.
    #[getter]
    fn setup_error(&self) -> Option<&str> {
        self.deck.as_ref().err().map(String::as_str)
    }

    /// Values in the deck of all that `solve` can change: one per subcase, by name.
    #[getter]
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let sc = &self.deck()?.subcases;
        let d = PyDict::new(py);
        d.set_item("title", vec![&self.title; sc.len()])?;
        d.set_item("modes", sc.iter().map(|s| s.eigrl.nd).collect::<Vec<_>>())?;
        d.set_item("v1", sc.iter().map(|s| s.eigrl.v1).collect::<Vec<_>>())?;
        d.set_item("v2", sc.iter().map(|s| s.eigrl.v2).collect::<Vec<_>>())?;
        d.set_item("wtmass", sc.iter().map(|s| s.params.wtmass).collect::<Vec<_>>())?;
        d.set_item("coupmass", sc.iter().map(|s| s.params.coupmass > 0).collect::<Vec<_>>())?;
        d.set_item("autospc", sc.iter().map(|s| s.params.autospc).collect::<Vec<_>>())?;
        d.set_item("k6rot", sc.iter().map(|s| s.params.k6rot).collect::<Vec<_>>())?;
        d.set_item("grdpnt", sc.iter().map(|s| s.params.grdpnt).collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Raise `ValueError` if `solve` would not accept `settings`.
    fn validate(&self, settings: &Bound<'_, PyDict>) -> PyResult<()> {
        self.deck_with(&self.settings_from(Some(settings))?).map(|_| ())
    }

    /// Solve the deck as it was read for its modes, with the default options or, for a model from
    /// `model_of_results`, those of that solve. `settings` replaces
    /// values of the deck in all subcases. Without an `EIGRL` card this finds the 10 lowest modes.
    #[pyo3(signature = (settings = None, *, progress = None, cancel_token = None, verbose = false))]
    fn solve(
        &self,
        py: Python<'_>,
        settings: Option<&Bound<'_, PyDict>>,
        progress: Option<Py<PyAny>>,
        cancel_token: Option<PyRef<'_, PyCancellationToken>>,
        verbose: bool,
    ) -> PyResult<Vec<PySubcaseResult>> {
        let changed = settings.is_some_and(|s| !s.is_empty());
        let settings = self.settings_from(settings)?;
        let deck = Arc::new(self.complete_deck_with(&settings)?);
        let origin = if changed { Some(Arc::new(self.origin(settings)?)) } else { None };
        let config = self.handle.source().config().clone();
        let solved = run_cancellable(py, verbose, progress, token_of(cancel_token), move |tok, sink| {
            nastran_sol103::run_sol103_deck_shared(deck, &config, tok, sink)
        })?;
        wrap_subcases(py, solved, origin, self.path.as_deref().map(full_path))
    }

    /// Find the modes for a grid of values of one or two material properties, from a few full
    /// solves. `vary` has the range of each, as in `{"MAT1 1": {"E": (7e9, 7e11)}}`.
    #[pyo3(signature = (vary, *, points = None, spacing = None, relative = false, tolerance = 1e-3, settings = None, subcase = None, progress = None, cancel_token = None))]
    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        py: Python<'_>,
        vary: &Bound<'_, PyDict>,
        points: Option<&Bound<'_, PyAny>>,
        spacing: Option<&Bound<'_, PyAny>>,
        relative: bool,
        tolerance: f64,
        settings: Option<&Bound<'_, PyDict>>,
        subcase: Option<u32>,
        progress: Option<Py<PyAny>>,
        cancel_token: Option<PyRef<'_, PyCancellationToken>>,
    ) -> PyResult<PySweepResult> {
        let origin = self.origin(self.settings_from(settings)?)?;
        let mut deck = self.complete_deck_with(&origin.settings)?;
        let ids: Vec<u32> = deck.subcases.iter().map(|s| s.id).collect();
        match subcase {
            Some(id) => deck.subcases.retain(|s| s.id == id),
            None if ids.len() > 1 => {
                return Err(PyValueError::new_err(format!("The deck has the subcases {ids:?}; choose one, as in subcase={}.", ids[0])));
            }
            None => {}
        }
        let Some(sc) = deck.subcases.first() else {
            return Err(PyValueError::new_err(format!("There is no such subcase, only {ids:?}.")));
        };
        if sc.eigrl.nd.is_none() || sc.eigrl.v1.is_some() || sc.eigrl.v2.is_some() {
            return Err(PyValueError::new_err(
                "A sweep finds a number of lowest modes, but the EIGRL card asks for a frequency range. Use settings={\"modes\": 20, \"v1\": None, \"v2\": None}.",
            ));
        }
        let axes = axes_from(&deck.base_model, vary, points, spacing, relative)?;
        let deck_values = axes.iter().map(|a| a.property.value(&deck.base_model)).collect::<Result<_, _>>().map_err(map_nastran_err)?;
        let settings = match settings {
            Some(s) => s.copy()?,
            None => PyDict::new(py),
        };

        let base = self.handle.source().clone();
        let config = base.config().clone();
        let inner = run_cancellable(py, false, progress, token_of(cancel_token), move |tok, sink| {
            let source = base.with_deck(Arc::new(deck.clone()))?;
            run_sweep(deck, source, axes, tolerance, &config, tok, sink)
        })?;
        let file = self.path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
        Ok(PySweepResult { inner, origin, settings: settings.unbind(), deck_values, relative, title: self.title.clone(), file: file.unwrap_or_default(), path: self.path.as_deref().map(full_path) })
    }

    /// Warnings, mass properties (in input units, `None` if unknown) and unconnected grids, with
    /// `settings` as for `solve`.
    #[pyo3(signature = (settings = None))]
    fn checks<'py>(&self, py: Python<'py>, settings: Option<&Bound<'py, PyDict>>) -> PyResult<Bound<'py, PyDict>> {
        let handle = self.handle_with(settings)?;
        let c = py.detach(|| handle.model_checks()).map_err(map_nastran_err)?;
        let d = PyDict::new(py);
        d.set_item("warnings", self.warnings.iter().chain(&c.warnings).collect::<Vec<_>>())?;
        d.set_item("mass", c.mass.as_ref().map(|g| g.total_mass))?;
        d.set_item("wtmass", handle.params().wtmass)?;
        d.set_item("cg", c.mass.as_ref().map(|g| g.cg))?;
        d.set_item("inertia", c.mass.as_ref().map(|g| g.i_cg))?;
        d.set_item("unconnected", c.unconnected)?;
        Ok(d)
    }
}

/// One item per property: the same for all, or a sequence.
fn per_property<T: Clone + for<'a, 'py> FromPyObject<'a, 'py>>(given: &Bound<'_, PyAny>, n: usize, what: &str) -> PyResult<Vec<T>> {
    if let Ok(one) = given.extract::<T>() {
        return Ok(vec![one; n]);
    }
    let all: Vec<T> = given.extract().map_err(|_| PyValueError::new_err(what.to_string()))?;
    if all.len() == n { Ok(all) } else { Err(PyValueError::new_err(format!("{what} Got {} for {n} properties.", all.len()))) }
}

/// The values to solve for, from the arguments of `Model.sweep`.
fn axes_from(
    model: &Model,
    vary: &Bound<'_, PyDict>,
    points: Option<&Bound<'_, PyAny>>,
    spacing: Option<&Bound<'_, PyAny>>,
    relative: bool,
) -> PyResult<Vec<Axis>> {
    let bad = PyValueError::new_err::<String>;
    let mut ranges = Vec::new();
    for (title, values) in vary {
        let title: String = title.extract()?;
        let (card, id) = split_title(&title)?;
        let values = values.cast_into::<PyDict>().map_err(|_| bad(format!("{title} must have a range per value, as in {{\"E\": (7e9, 7e11)}}.")))?;
        for (name, range) in values {
            let property = Property { card: card.into(), id, name: name.extract()? };
            let range: Vec<f64> = range.extract().map_err(|_| bad(format!("{property}: give its range as (lowest, highest).")))?;
            let &[lo, hi] = range.as_slice() else {
                return Err(bad(format!("{property}: give its range as (lowest, highest); points sets how many values are in between.")));
            };
            if !(lo < hi && lo.is_finite() && hi.is_finite()) {
                return Err(bad(format!("{property}: the range must go from a lower to a higher value.")));
            }
            ranges.push((property, lo, hi));
        }
    }
    let n = ranges.len();
    if !(1..=2).contains(&n) {
        return Err(bad(format!("Give one or two properties to vary, not {n}.")));
    }
    let counts: Vec<usize> = match points {
        Some(p) => per_property(p, n, "points must be a whole number, or one per property.")?,
        None => vec![9; n],
    };
    let spacings: Vec<String> = match spacing {
        Some(s) => per_property(s, n, "spacing must be \"log\" or \"linear\", or one per property.")?,
        None => vec!["log".into(); n],
    };
    let mut out = Vec::new();
    for (((property, mut lo, mut hi), count), spacing) in ranges.into_iter().zip(counts).zip(spacings) {
        let deck = property.value(model).map_err(map_nastran_err)?;
        if count < 2 {
            return Err(bad("points must be at least 2.".into()));
        }
        if relative {
            if deck == 0.0 {
                return Err(bad(format!("{property} is 0 in the deck, so its range cannot be relative.")));
            }
            (lo, hi) = (lo * deck, hi * deck);
        }
        let at = |i: usize| i as f64 / (count - 1) as f64;
        let mut values: Vec<f64> = match spacing.as_str() {
            "log" if lo > 0.0 => (0..count).map(|i| lo * (hi / lo).powf(at(i))).collect(),
            "log" => return Err(bad(format!("{property}: a range that reaches 0 or below needs spacing=\"linear\"."))),
            "linear" => (0..count).map(|i| lo + (hi - lo) * at(i)).collect(),
            _ => return Err(bad(format!("spacing must be \"log\" or \"linear\", not {spacing:?}."))),
        };
        values[count - 1] = hi;
        // The deck itself, without the round-off of the spacing.
        values.iter_mut().filter(|v| (**v - deck).abs() < 1e-12 * deck.abs()).for_each(|v| *v = deck);
        out.push(Axis { property, values });
    }
    Ok(out)
}

/// Modes for a grid of values of one or two material properties, from `Model.sweep`.
/// Arrays have one axis per property, in the order given, and then one for the modes.
#[pyclass(name = "SweepResult", module = "coleus", frozen)]
pub struct PySweepResult {
    inner: SweepResult,
    origin: Origin,
    /// As given to `sweep`.
    settings: Py<PyDict>,
    deck_values: Vec<f64>,
    relative: bool,
    title: String,
    file: String,
    path: Option<std::path::PathBuf>,
}

impl PySweepResult {
    fn n_modes_max(&self) -> usize {
        self.inner.points.iter().map(|p| p.modes.read.eigenvalues.len()).max().unwrap_or(0)
    }

    /// An array over the points, with `inner` more axes that `row` gives the values of.
    fn array<'py, T: Element>(
        &self,
        py: Python<'py>,
        inner: &[usize],
        missing: T,
        row: impl Fn(&SweepPoint) -> Vec<T>,
    ) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
        let size: usize = inner.iter().product();
        let mut flat = Vec::with_capacity(size * self.inner.points.len());
        for p in &self.inner.points {
            let mut values = row(p);
            values.resize_with(size, || missing.clone_ref(py));
            flat.append(&mut values);
        }
        let shape: Vec<usize> = self.inner.shape().iter().chain(inner).copied().collect();
        let array = numpy::ndarray::ArrayD::from_shape_vec(shape, flat);
        Ok(array.map_err(|e| PyRuntimeError::new_err(format!("sweep shape error: {e}")))?.into_pyarray(py))
    }

    /// Position of a point in the list; negative numbers count from the end.
    fn point(&self, index: &Bound<'_, PyTuple>) -> PyResult<usize> {
        let shape = self.inner.shape();
        let given: Vec<isize> = index.extract()?;
        if given.len() != shape.len() {
            return Err(PyIndexError::new_err(format!("give {} number(s), one per property", shape.len())));
        }
        given.iter().zip(&shape).try_fold(0, |at, (&i, &n)| {
            let k = if i < 0 { i + n as isize } else { i };
            let ok = (0..n as isize).contains(&k);
            if ok { Ok(at * n + k as usize) } else { Err(PyIndexError::new_err(format!("{i} is out of range for {n} values"))) }
        })
    }
}

#[pymethods]
impl PySweepResult {
    /// `TITLE` of the deck, or empty.
    #[getter]
    fn title(&self) -> &str {
        &self.title
    }

    /// Name of the file the model was read from, or empty.
    #[getter]
    fn file(&self) -> &str {
        &self.file
    }

    /// What was varied, as `(card, name)`, such as `("MAT1 1", "E")`.
    #[getter]
    fn properties(&self) -> Vec<(String, String)> {
        self.inner.axes.iter().map(|a| (format!("{} {}", a.property.card, a.property.id), a.property.name.clone())).collect()
    }

    /// The values of each property.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.inner.axes.iter().map(|a| a.values.clone().into_pyarray(py)).collect()
    }

    /// The value of each property in the deck.
    #[getter]
    fn deck_values(&self) -> Vec<f64> {
        self.deck_values.clone()
    }

    /// Whether the ranges were given relative to the deck.
    #[getter]
    fn relative(&self) -> bool {
        self.relative
    }

    /// Number of values of each property.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    /// Frequencies in Hz, ascending at each point; `NaN` where a point has fewer modes.
    #[getter]
    fn frequencies_hz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        self.array(py, &[self.n_modes_max()], f64::NAN, |p| p.modes.frequencies_hz())
    }

    /// Estimated relative error of each frequency; 0 at full solves.
    #[getter]
    fn frequency_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        self.array(py, &[self.n_modes_max()], f64::NAN, |p| p.modes.error.iter().map(|e| 0.5 * e).collect())
    }

    #[getter]
    fn is_rigid_body<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
        self.array(py, &[self.n_modes_max()], false, |p| p.modes.read.is_rigid_body.clone())
    }

    /// Which modes of different points have the same shape: equal numbers, or -1 for no mode.
    #[getter]
    fn tracks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
        self.array(py, &[self.n_modes_max()], -1, |p| p.track.iter().map(|&t| t as i64).collect())
    }

    /// Likeness (MAC) of each mode to the same track at the next value of each property, with
    /// one more axis for the property before that of the modes. `NaN` if it is not there.
    #[getter]
    fn track_mac<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let n = self.n_modes_max();
        self.array(py, &[self.inner.axes.len(), n], f64::NAN, |p| {
            p.mac.iter().flat_map(|m| (0..n).map(|i| m.get(i).copied().flatten().unwrap_or(f64::NAN))).collect()
        })
    }

    /// Which points were solved fully, instead of with the reduced basis.
    #[getter]
    fn is_full_solve<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
        self.array(py, &[], false, |p| vec![p.full])
    }

    /// Which points are proven to lack no mode. Only full solves can be.
    #[getter]
    fn is_verified<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
        self.array(py, &[], false, |p| vec![p.modes.certified()])
    }

    /// `settings` with which `Model.solve` solves a point fully.
    #[pyo3(signature = (*index))]
    fn settings<'py>(&self, py: Python<'py>, index: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyDict>> {
        let point = self.point(index)?;
        let out = self.settings.bind(py).copy()?;
        let cards = PyDict::new(py);
        if let Some(given) = out.get_item("cards")? {
            for (title, values) in given.cast_into::<PyDict>()? {
                cards.set_item(title, values.cast_into::<PyDict>()?.copy()?)?;
            }
        }
        for e in self.inner.edits(point).cards {
            let title = format!("{} {}", e.card, e.id);
            let card = match cards.get_item(&title)? {
                Some(c) => c.cast_into::<PyDict>()?,
                None => PyDict::new(py),
            };
            for (name, v) in e.values {
                card.set_item(name, v)?;
            }
            cards.set_item(title, card)?;
        }
        out.set_item("cards", cards)?;
        Ok(out)
    }

    /// The normal result of a point, with forces, stresses and all else. It is worked out anew in
    /// every call, from the modes that the sweep found.
    #[pyo3(signature = (*index, progress = None, cancel_token = None))]
    fn result(
        &self,
        py: Python<'_>,
        index: &Bound<'_, PyTuple>,
        progress: Option<Py<PyAny>>,
        cancel_token: Option<PyRef<'_, PyCancellationToken>>,
    ) -> PyResult<PySol103Result> {
        let point = self.point(index)?;
        let inner = run_cancellable(py, false, progress, token_of(cancel_token), |tok, sink| self.inner.result(point, tok, sink))?;
        let mut origin = self.origin.clone();
        origin.settings.replace(self.inner.edits(point));
        Ok(PySol103Result { inner, origin: Some(Arc::new(origin)), path: self.path.clone() })
    }

    /// See `Sol103Result.viewer_info`.
    fn viewer_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        viewer_info_to_py(py, py.detach(|| self.handle().data()).map_err(map_nastran_err)?)
    }

    /// See `Sol103Result.viewer_mesh_bytes`.
    fn viewer_mesh_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let buf = py.detach(|| self.handle().data().map(|d| d.pack())).map_err(map_nastran_err)?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Element, property and material values of element `eid` at a point.
    #[pyo3(signature = (eid, *index, card = None))]
    fn element_info<'py>(
        &self,
        py: Python<'py>,
        eid: u32,
        index: &Bound<'py, PyTuple>,
        card: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let edits = self.inner.edits(self.point(index)?);
        let source = self.inner.source().with_values(&edits).map_err(PyValueError::new_err)?;
        element_info_to_py(py, &ViewerHandle::new(source, ModelParams::default()), eid, card)
    }

    /// `(n_basis, 3 n_grids)` Basic translations of the shapes that all modes are made of.
    fn viewer_basis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (n, all) = (self.inner.basis_size(), self.inner.basis_translations.clone());
        let arr = numpy::ndarray::Array2::from_shape_vec((n, all.len() / n.max(1)), all);
        Ok(arr.map_err(|e| PyRuntimeError::new_err(format!("basis shape error: {e}")))?.into_pyarray(py))
    }

    /// Mode shapes in terms of `viewer_basis`, with the basis as the last axis.
    fn viewer_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let n = self.inner.basis_size();
        self.array(py, &[self.n_modes_max(), n], 0.0, |p| {
            let q = &p.modes.q;
            (0..q.ncols()).flat_map(|j| (0..n).map(move |i| if i < q.nrows() { q[(i, j)] } else { 0.0 })).collect()
        })
    }

    fn __repr__(&self) -> String {
        let axes: Vec<String> = self.inner.axes.iter().map(|a| format!("{} values of {}", a.values.len(), a.property)).collect();
        format!("<SweepResult: {}; {} of {} points solved fully>", axes.join(" x "), self.inner.n_full_solves, self.inner.points.len())
    }
}

impl PySweepResult {
    fn handle(&self) -> ViewerHandle {
        ViewerHandle::new(self.inner.source().clone(), ModelParams::default())
    }
}

/// Read the model of a `.bdf` file without solving it. It can be a deck for any
/// solution: errors in its constraints and solution settings only matter to `Model.solve`.
#[pyfunction]
fn read_bdf_file(py: Python<'_>, path: std::path::PathBuf) -> PyResult<PyModel> {
    py.detach(|| PyModel::new(nastran_bdf::parse_bdf_file_model(&path)?, Some(path))).map_err(map_nastran_err)
}

/// `read_bdf_file` for a string (`base_dir` resolves relative `INCLUDE`).
#[pyfunction]
#[pyo3(signature = (content, *, base_dir = None))]
fn read_bdf_str(py: Python<'_>, content: String, base_dir: Option<std::path::PathBuf>) -> PyResult<PyModel> {
    py.detach(|| {
        PyModel::new(nastran_bdf::parse_bdf_str_model(&content, base_dir.as_deref())?, None)
    })
    .map_err(map_nastran_err)
}

/// Python handle on a Rust [`CancellationToken`]. Cancelling is cooperative: the solve stops
/// at the next phase boundary (an in-flight factorization or Lanczos block step is atomic).
#[pyclass(name = "CancellationToken", module = "coleus", frozen)]
#[derive(Clone, Default)]
pub struct PyCancellationToken {
    inner: CancellationToken,
}

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

/// Run `job` on a dedicated worker thread while the calling thread waits with the GIL
/// released, waking every 50 ms to (a) deliver queued [`ProgressEvent`]s to the optional
/// Python `progress(step, phase, detail, fraction)` callback *on the calling thread* and
/// (b) call `check_signals()` so Ctrl-C works. A raised callback, a pending signal, or
/// `token.cancel()` from another thread all cancel the shared token; the worker then stops
/// at its next phase boundary and the Python exception (or `SolveCancelled`) is raised.
/// With `verbose`, `coleus._terminal` prints the progress, also between two events.
fn run_cancellable<T: Send>(
    py: Python<'_>,
    verbose: bool,
    progress: Option<Py<PyAny>>,
    token: CancellationToken,
    job: impl FnOnce(&CancellationToken, &dyn ProgressSink) -> Result<T, NastranError> + Send,
) -> PyResult<T> {
    if !verbose {
        return run_reporting(py, None, progress, token, job);
    }
    let terminal = py.import("coleus._terminal")?.getattr("Terminal")?.call0()?;
    let result = run_reporting(py, Some(&terminal), progress, token, job);
    let closed = terminal.call_method1("close", (result.is_ok(),));
    let value = result?;
    closed?;
    Ok(value)
}

fn run_reporting<T: Send>(
    py: Python<'_>,
    terminal: Option<&Bound<'_, PyAny>>,
    progress: Option<Py<PyAny>>,
    token: CancellationToken,
    job: impl FnOnce(&CancellationToken, &dyn ProgressSink) -> Result<T, NastranError> + Send,
) -> PyResult<T> {
    let (tx, rx) = mpsc::channel::<ProgressEvent>();
    // `Receiver` is `Send` but not `Sync`: move it into each GIL-released wait and back.
    let mut rx_slot = Some(rx);
    let done = AtomicBool::new(false);
    let mut pending: Option<PyErr> = None;
    let deliver = |e: ProgressEvent| -> PyResult<()> {
        let args = (e.step, e.phase, e.detail, e.fraction).into_pyobject(py)?;
        if let Some(t) = terminal {
            t.call1(&args)?;
        }
        if let Some(cb) = progress.as_ref() {
            cb.call1(py, &args)?;
        }
        Ok(())
    };
    let outcome = std::thread::scope(|scope| {
        let worker_token = token.clone();
        let done_ref = &done;
        let handle = scope.spawn(move || {
            let sink = move |e: ProgressEvent| {
                let _ = tx.send(e);
            };
            let r = job(&worker_token, &sink);
            done_ref.store(true, Ordering::Release);
            r
        });
        loop {
            let rx = rx_slot.take().expect("receiver present");
            let (events, finished, rx) = py.detach(move || {
                let mut evs = Vec::new();
                if let Ok(e) = rx.recv_timeout(Duration::from_millis(50)) {
                    evs.push(e);
                }
                while let Ok(e) = rx.try_recv() {
                    evs.push(e);
                }
                (evs, done_ref.load(Ordering::Acquire), rx)
            });
            rx_slot = Some(rx);
            if pending.is_none()
                && let Err(err) = events
                    .into_iter()
                    .try_for_each(&deliver)
                    .and_then(|()| terminal.map_or(Ok(()), |t| t.call_method0("tick").map(drop)))
            {
                token.cancel();
                pending = Some(err);
            }
            if pending.is_none()
                && let Err(err) = py.check_signals()
            {
                token.cancel();
                pending = Some(err);
            }
            if finished {
                break;
            }
        }
        handle.join()
    });
    // Deliver events emitted between the last poll and completion.
    if pending.is_none() {
        while let Some(Ok(e)) = rx_slot.as_ref().map(|r| r.try_recv()) {
            deliver(e)?;
        }
    }
    let result = match outcome {
        Ok(r) => r,
        Err(_) => return Err(PyRuntimeError::new_err("SOL 103 worker thread panicked")),
    };
    if let Some(err) = pending {
        return Err(err);
    }
    result.map_err(map_nastran_err)
}

/// In full, as the working directory can change.
fn full_path(path: &std::path::Path) -> std::path::PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn wrap_subcases(py: Python<'_>, solved: Vec<SubcaseResult>, origin: Option<Arc<Origin>>, path: Option<std::path::PathBuf>) -> PyResult<Vec<PySubcaseResult>> {
    let mut out = Vec::with_capacity(solved.len());
    for sc in solved {
        let py_res = Py::new(py, PySol103Result { inner: sc.result, origin: origin.clone(), path: path.clone() })?;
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

fn token_of(t: Option<PyRef<'_, PyCancellationToken>>) -> CancellationToken {
    t.map(|t| t.inner.clone()).unwrap_or_default()
}

/// Model that `results` were solved from, with only their subcases, to solve it again with other
/// settings. They must be from the same run.
#[pyfunction]
fn model_of_results(results: Vec<PyRef<'_, PySol103Result>>) -> PyResult<PyModel> {
    let handles: Vec<&ViewerHandle> = results.iter().filter_map(|r| r.inner.viewer.as_ref()).collect();
    let deck = if handles.len() == results.len() { ViewerHandle::deck_of(&handles) } else { None };
    let deck = deck.ok_or_else(|| PyValueError::new_err("the results are from different runs"))?;
    Ok(PyModel {
        title: deck.title.clone(),
        warnings: deck.parse_warnings.clone(),
        skipped: Vec::new(),
        handle: handles[0].clone(),
        deck: Ok(deck),
        default_modes: false,
        path: None,
    })
}

/// Like `model_of_results`, but the model is as it was before the settings that `results` were solved
/// with, and these come with it. They are empty if there were none.
#[pyfunction]
fn model_and_settings_of_results<'py>(py: Python<'py>, results: Vec<PyRef<'py, PySol103Result>>) -> PyResult<(PyModel, Bound<'py, PyDict>)> {
    let origin = results.first().and_then(|r| r.origin.clone());
    let edited = model_of_results(results)?;
    let Some(o) = origin else { return Ok((edited, PyDict::new(py))) };
    let mut deck = o.deck.clone();
    let of = |id| o.deck.subcases.iter().find(|s| s.id == id).cloned();
    let ids = edited.deck()?.subcases.iter().map(|s| s.id);
    deck.subcases = ids.map(of).collect::<Option<_>>().ok_or_else(|| PyRuntimeError::new_err("the results have other subcases than their model"))?;
    let model = PyModel {
        title: o.title.clone(),
        warnings: o.warnings.clone(),
        skipped: o.skipped.clone(),
        handle: o.handle.clone(),
        deck: Ok(deck),
        default_modes: o.default_modes,
        path: None,
    };
    Ok((model, o.settings.to_py(py)?))
}

/// Write several solved subcases (`SubcaseResult` list) into one `.op2` file.
#[pyfunction]
fn write_op2_subcases(
    py: Python<'_>,
    path: std::path::PathBuf,
    subcases: Vec<PyRef<'_, PySubcaseResult>>,
) -> PyResult<()> {
    let refs: Vec<(u32, PyRef<'_, PySol103Result>)> = subcases
        .iter()
        .map(|sc| (sc.subcase_id, sc.result.bind(py).borrow()))
        .collect();
    let pairs: Vec<(u32, &Sol103Result)> = refs.iter().map(|(id, r)| (*id, &r.inner)).collect();
    std::fs::File::create(&path)
        .and_then(|f| op2::write_op2(&pairs, op2::today_utc(), f))
        .map_err(|e| PyIOError::new_err(e.to_string()))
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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

/// Solved subcase wrapper returned by `coleus.run_bdf_file` / `run_bdf_str`.
#[pyclass(name = "SubcaseResult", module = "coleus")]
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
#[pyo3(signature = (py_model, *, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, diagnostic = false, max_sturm_probes = 24, progress = None, cancel_token = None, verbose = false))]
#[allow(clippy::too_many_arguments)]
fn run_sol103(
    py: Python<'_>,
    py_model: &Bound<'_, PyAny>,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    diagnostic: bool,
    max_sturm_probes: usize,
    progress: Option<Py<PyAny>>,
    cancel_token: Option<PyRef<'_, PyCancellationToken>>,
    verbose: bool,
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
        max_sturm_probes,
        ..SolveConfig::default()
    };

    let result = run_cancellable(py, verbose, progress, token_of(cancel_token), move |tok, sink| {
        nastran_sol103::run_sol103_shared(Arc::new(model), &config, tok, sink)
    })?;

    Ok(PySol103Result { inner: result, origin: None, path: None })
}

/// Parse and solve a NASTRAN `.bdf` file (multi-SUBCASE, INCLUDE, small/large/free-field) with GIL released.
#[pyfunction]
#[pyo3(signature = (path, *, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, max_sturm_probes = 24, progress = None, cancel_token = None, verbose = false))]
#[allow(clippy::too_many_arguments)]
fn run_bdf_file(
    py: Python<'_>,
    path: String,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    max_sturm_probes: usize,
    progress: Option<Py<PyAny>>,
    cancel_token: Option<PyRef<'_, PyCancellationToken>>,
    verbose: bool,
) -> PyResult<Vec<PySubcaseResult>> {
    let file = full_path(std::path::Path::new(&path));
    let config = SolveConfig {
        mode: SolveMode::Production,
        num_threads,
        seed,
        memory_budget_bytes: None,
        strict_coord_singularity,
        dense_threshold,
        max_sturm_probes,
        ..SolveConfig::default()
    };
    let solved = run_cancellable(py, verbose, progress, token_of(cancel_token), move |tok, sink| {
        let deck = nastran_bdf::parse_bdf_file(std::path::Path::new(&path))?;
        nastran_sol103::run_sol103_deck_shared(Arc::new(deck), &config, tok, sink)
    })?;
    wrap_subcases(py, solved, None, Some(file))
}

/// Parse and solve an in-memory NASTRAN `.bdf` string (optional `base_dir` for relative `INCLUDE`) with GIL released.
#[pyfunction]
#[pyo3(signature = (content, *, base_dir = None, dense_threshold = 500, num_threads = None, seed = 103, strict_coord_singularity = false, max_sturm_probes = 24, progress = None, cancel_token = None, verbose = false))]
#[allow(clippy::too_many_arguments)]
fn run_bdf_str(
    py: Python<'_>,
    content: String,
    base_dir: Option<String>,
    dense_threshold: usize,
    num_threads: Option<usize>,
    seed: u64,
    strict_coord_singularity: bool,
    max_sturm_probes: usize,
    progress: Option<Py<PyAny>>,
    cancel_token: Option<PyRef<'_, PyCancellationToken>>,
    verbose: bool,
) -> PyResult<Vec<PySubcaseResult>> {
    let config = SolveConfig {
        mode: SolveMode::Production,
        num_threads,
        seed,
        memory_budget_bytes: None,
        strict_coord_singularity,
        dense_threshold,
        max_sturm_probes,
        ..SolveConfig::default()
    };
    let solved = run_cancellable(py, verbose, progress, token_of(cancel_token), move |tok, sink| {
        let bd = base_dir.as_deref().map(std::path::Path::new);
        let deck = nastran_bdf::parse_bdf_str(&content, bd)?;
        nastran_sol103::run_sol103_deck_shared(Arc::new(deck), &config, tok, sink)
    })?;
    wrap_subcases(py, solved, None, None)
}

/// Return build and capability metadata for `coleus`.
#[pyfunction]
fn backend_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("name", "coleus")?;
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("faer_version", "0.24.4")?;
    info.set_item("abi", "abi3-py310")?;
    info.set_item("free_threaded_supported", false)?;
    info.set_item("progress_and_cancellation", true)?;
    info.set_item("output_formats", vec!["f06", "npy", "binary", "op2"])?;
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
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySol103Result>()?;
    m.add_class::<PySubcaseResult>()?;
    m.add_class::<PyCancellationToken>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<PySweepResult>()?;
    m.add("SolveCancelled", m.py().get_type::<SolveCancelled>())?;
    m.add_function(wrap_pyfunction!(write_op2_subcases, m)?)?;
    m.add_function(wrap_pyfunction!(run_sol103, m)?)?;
    m.add_function(wrap_pyfunction!(run_bdf_file, m)?)?;
    m.add_function(wrap_pyfunction!(run_bdf_str, m)?)?;
    m.add_function(wrap_pyfunction!(read_bdf_file, m)?)?;
    m.add_function(wrap_pyfunction!(model_of_results, m)?)?;
    m.add_function(wrap_pyfunction!(model_and_settings_of_results, m)?)?;
    m.add_function(wrap_pyfunction!(read_bdf_str, m)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(verify_numpy_abi3, m)?)?;
    m.add_function(wrap_pyfunction!(solve_spd_smoke, m)?)?;
    Ok(())
}
