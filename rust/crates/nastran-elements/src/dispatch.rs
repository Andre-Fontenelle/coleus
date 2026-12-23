//! Unified element registry used by the SOL 103 orchestrator: deterministic element-ID
//! ordering, DOF connectivity, batched `EMG` evaluation and `SDR2` recovery for every
//! supported element.

use std::collections::HashSet;

use nastran_core::{GIdx, Mat1, Model, ModelParams, NastranError, PRod, PSolid, ResolvedGeometry, USetTable};

use crate::line::{
    ElemMatrices, cbeam_forces, cbeam_matrices, cbush_forces, cbush_matrices, celas_force,
    celas_matrices, crod_forces, crod_matrices,
};
use crate::shell::{
    cquad4_matrices_with, cquad4_stresses, cquad4_stresses_modes, ctria3_matrices_with, ctria3_stresses, ctria3_stresses_modes,
};
use crate::solid::{SolidMaterial, csolid_matrices, csolid_stresses, csolid_stresses_modes, solid_quality_warnings};
use crate::util::DMat;
use crate::{eval_cbar_global, eval_cbar_local_forces, eval_conm2_global};

/// Reference to one element of a [`Model`] (index into the per-type vector).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ElemRef {
    CBar(usize),
    Conm2(usize),
    CBeam(usize),
    CRod(usize),
    CElas(usize),
    CBush(usize),
    CQuad4(usize),
    CTria3(usize),
    CSolid(usize),
}

/// Kind of `SDR2` output an element produces.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum OutputKind {
    /// Element forces (`OEF1`).
    Force,
    /// Element stresses (`OES1`).
    Stress,
    None,
}

/// All elements of `model` sorted by element ID; rejects duplicate element IDs
/// (including `RBE2`/`RBAR`/`RBE3`, which share the element-ID space).
pub fn collect_elements(model: &Model) -> Result<Vec<(u32, ElemRef)>, NastranError> {
    let mut v: Vec<(u32, ElemRef)> = Vec::new();
    v.extend(model.cbars.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CBar(i))));
    v.extend(model.conm2s.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::Conm2(i))));
    v.extend(model.cbeams.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CBeam(i))));
    v.extend(model.crods.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CRod(i))));
    v.extend(model.celas.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CElas(i))));
    v.extend(model.cbushes.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CBush(i))));
    v.extend(model.cquad4s.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CQuad4(i))));
    v.extend(model.ctria3s.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CTria3(i))));
    v.extend(model.csolids.iter().enumerate().map(|(i, e)| (e.eid, ElemRef::CSolid(i))));
    v.sort_by_key(|(eid, _)| *eid);
    let mut seen: HashSet<u32> = HashSet::with_capacity(v.len());
    for (eid, _) in &v {
        if !seen.insert(*eid) {
            return Err(NastranError::fatal_2101("IFP", format!("Duplicate element ID {eid}.")));
        }
    }
    let rigid = model.rbe2s.iter().map(|r| r.eid).chain(model.rbars.iter().map(|r| r.eid));
    for eid in rigid.chain(model.rbe3s.iter().map(|r| r.eid)) {
        if !seen.insert(eid) {
            return Err(NastranError::fatal_2101("IFP", format!("Duplicate element ID {eid} (rigid element).")));
        }
    }
    Ok(v)
}

fn mat1<'a>(model: &'a Model, mid: u32, card: &str, pid: u32) -> Result<&'a Mat1, NastranError> {
    model.materials.get(&mid).ok_or_else(|| {
        NastranError::fatal_2101("EMG", format!("{card} {pid} references undefined MAT1 {mid}."))
    })
}

/// The material of the property `p`, which exists.
fn solid_material<'a>(model: &'a Model, p: &PSolid) -> Result<SolidMaterial<'a>, NastranError> {
    if let Some(m) = model.mat9s.get(&p.mid) {
        return SolidMaterial::anisotropic(m, p);
    }
    let m = model.materials.get(&p.mid).ok_or_else(|| {
        NastranError::fatal_2101("EMG", format!("PSOLID {} references undefined material {} (MAT1/MAT9).", p.pid, p.mid))
    })?;
    Ok(m.into())
}

fn missing(card: &str, eid: u32, pcard: &str, pid: u32) -> NastranError {
    NastranError::fatal_2101("EMG", format!("{card} {eid} references undefined {pcard} {pid}."))
}

fn rod_section(model: &Model, idx: usize) -> Result<(PRod, &Mat1), NastranError> {
    let rod = &model.crods[idx];
    let sec = match (rod.pid, rod.inline) {
        (_, Some(s)) => s,
        (Some(pid), None) => *model.prods.get(&pid).ok_or_else(|| missing("CROD", rod.eid, "PROD", pid))?,
        (None, None) => {
            return Err(NastranError::fatal_2101("EMG", format!("CROD {} has no section.", rod.eid)));
        }
    };
    let m = mat1(model, sec.mid, "PROD", sec.pid)?;
    Ok((sec, m))
}

fn elas_k(model: &Model, idx: usize) -> Result<f64, NastranError> {
    let e = &model.celas[idx];
    match e.pid {
        Some(pid) => Ok(model.pelas.get(&pid).ok_or_else(|| missing("CELAS1", e.eid, "PELAS", pid))?.k),
        None => Ok(e.k),
    }
}

fn from_fixed<const N: usize>(dofs: [GIdx; N], k: Option<&[[f64; N]; N]>, m: Option<&[[f64; N]; N]>) -> ElemMatrices {
    let to = |a: &[[f64; N]; N]| DMat { rows: N, cols: N, data: a.iter().flatten().copied().collect() };
    ElemMatrices { dofs: dofs.to_vec(), k: k.map(to), m: m.map(to) }
}

/// Evaluate global (`CD`-frame) element stiffness and mass (`EMG`).
pub fn eval_element(
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    er: ElemRef,
) -> Result<ElemMatrices, NastranError> {
    eval_element_with(model, &model.params, geom, uset, er)
}

/// [`eval_element`] with `params` in place of `model.params`, so subcases with different
/// element-level `PARAM`s can share one model.
pub fn eval_element_with(
    model: &Model,
    params: &ModelParams,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    er: ElemRef,
) -> Result<ElemMatrices, NastranError> {
    let coup = params.coupmass;
    match er {
        ElemRef::CBar(i) => {
            let bar = &model.cbars[i];
            let prop = model.pbars.get(&bar.pid).ok_or_else(|| missing("CBAR", bar.eid, "PBAR", bar.pid))?;
            let mat = mat1(model, prop.mid, "PBAR", prop.pid)?;
            let (dofs, k, m) = eval_cbar_global(bar, prop, mat, geom, uset, coup)?;
            Ok(from_fixed(dofs, Some(&k), Some(&m)))
        }
        ElemRef::Conm2(i) => {
            let (dofs, m) = eval_conm2_global(&model.conm2s[i], geom, uset)?;
            Ok(from_fixed(dofs, None, Some(&m)))
        }
        ElemRef::CBeam(i) => {
            let el = &model.cbeams[i];
            let p = model.pbeams.get(&el.pid).ok_or_else(|| missing("CBEAM", el.eid, "PBEAM", el.pid))?;
            let mat = mat1(model, p.mid, "PBEAM", p.pid)?;
            cbeam_matrices(el, p, mat, geom, uset, coup)
        }
        ElemRef::CRod(i) => {
            let (sec, mat) = rod_section(model, i)?;
            crod_matrices(&model.crods[i], &sec, mat, geom, uset, coup)
        }
        ElemRef::CElas(i) => celas_matrices(&model.celas[i], elas_k(model, i)?, uset),
        ElemRef::CBush(i) => {
            let el = &model.cbushes[i];
            let p = model.pbushes.get(&el.pid).ok_or_else(|| missing("CBUSH", el.eid, "PBUSH", el.pid))?;
            cbush_matrices(el, p, geom, uset)
        }
        ElemRef::CQuad4(i) => cquad4_matrices_with(&model.cquad4s[i], model, params, geom, uset),
        ElemRef::CTria3(i) => ctria3_matrices_with(&model.ctria3s[i], model, params, geom, uset),
        ElemRef::CSolid(i) => {
            let el = &model.csolids[i];
            let p = model.psolids.get(&el.pid).ok_or_else(|| missing(el.kind.card_name(), el.eid, "PSOLID", el.pid))?;
            csolid_matrices(el, solid_material(model, p)?, geom, uset, coup)
        }
    }
}

/// Global DOF connectivity of an element (cheap; used for the symbolic `EMA` pattern).
pub fn element_dofs(model: &Model, uset: &USetTable, er: ElemRef) -> Result<Vec<GIdx>, NastranError> {
    let g6 = |gid: u32, out: &mut Vec<GIdx>| -> Result<(), NastranError> {
        for c in 1u8..=6 {
            out.push(uset.resolve_dof(gid, c, "EMG")?);
        }
        Ok(())
    };
    let mut d = Vec::new();
    match er {
        ElemRef::CBar(i) => {
            g6(model.cbars[i].ga, &mut d)?;
            g6(model.cbars[i].gb, &mut d)?;
        }
        ElemRef::Conm2(i) => g6(model.conm2s[i].gid, &mut d)?,
        ElemRef::CBeam(i) => {
            let e = &model.cbeams[i];
            g6(e.ga, &mut d)?;
            g6(e.gb, &mut d)?;
            if let (Some(a), Some(b)) = (e.sa, e.sb) {
                d.push(uset.resolve_dof(a, 0, "EMG")?);
                d.push(uset.resolve_dof(b, 0, "EMG")?);
            }
        }
        ElemRef::CRod(i) => {
            g6(model.crods[i].ga, &mut d)?;
            g6(model.crods[i].gb, &mut d)?;
        }
        ElemRef::CElas(i) => {
            let e = &model.celas[i];
            d.push(uset.resolve_dof(e.g1, e.c1, "EMG")?);
            if let Some(g2) = e.g2 {
                d.push(uset.resolve_dof(g2, e.c2, "EMG")?);
            }
        }
        ElemRef::CBush(i) => {
            g6(model.cbushes[i].ga, &mut d)?;
            if let Some(gb) = model.cbushes[i].gb {
                g6(gb, &mut d)?;
            }
        }
        ElemRef::CQuad4(i) => {
            for &g in &model.cquad4s[i].g {
                g6(g, &mut d)?;
            }
        }
        ElemRef::CTria3(i) => {
            for &g in &model.ctria3s[i].g {
                g6(g, &mut d)?;
            }
        }
        ElemRef::CSolid(i) => {
            for &g in &model.csolids[i].nodes {
                for c in 1u8..=3 {
                    d.push(uset.resolve_dof(g, c, "EMG")?);
                }
            }
        }
    }
    Ok(d)
}

pub fn output_kind(er: ElemRef) -> OutputKind {
    match er {
        ElemRef::Conm2(_) => OutputKind::None,
        ElemRef::CQuad4(_) | ElemRef::CTria3(_) | ElemRef::CSolid(_) => OutputKind::Stress,
        _ => OutputKind::Force,
    }
}

/// Element ID of an element reference.
pub fn element_id(model: &Model, er: ElemRef) -> u32 {
    match er {
        ElemRef::CBar(i) => model.cbars[i].eid,
        ElemRef::Conm2(i) => model.conm2s[i].eid,
        ElemRef::CBeam(i) => model.cbeams[i].eid,
        ElemRef::CRod(i) => model.crods[i].eid,
        ElemRef::CElas(i) => model.celas[i].eid,
        ElemRef::CBush(i) => model.cbushes[i].eid,
        ElemRef::CQuad4(i) => model.cquad4s[i].eid,
        ElemRef::CTria3(i) => model.ctria3s[i].eid,
        ElemRef::CSolid(i) => model.csolids[i].eid,
    }
}

/// `SDR2` recovery for one mode: element displacements `u_e` (ordered like [`element_dofs`])
/// to forces (`OEF1`) or stresses (`OES1`).
pub fn recover_element(
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    er: ElemRef,
    u_e: &[f64],
) -> Result<Vec<f64>, NastranError> {
    match er {
        ElemRef::CBar(i) => {
            let bar = &model.cbars[i];
            let prop = &model.pbars[&bar.pid];
            let mat = &model.materials[&prop.mid];
            let mut u = [0.0; 12];
            u.copy_from_slice(&u_e[..12]);
            Ok(eval_cbar_local_forces(bar, prop, mat, geom, uset, &u)?.to_vec())
        }
        ElemRef::Conm2(_) => Ok(Vec::new()),
        ElemRef::CBeam(i) => {
            let el = &model.cbeams[i];
            let p = &model.pbeams[&el.pid];
            cbeam_forces(el, p, &model.materials[&p.mid], geom, uset, u_e)
        }
        ElemRef::CRod(i) => {
            let (sec, mat) = rod_section(model, i)?;
            crod_forces(&model.crods[i], &sec, mat, geom, uset, u_e)
        }
        ElemRef::CElas(i) => Ok(celas_force(elas_k(model, i)?, u_e)),
        ElemRef::CBush(i) => {
            let el = &model.cbushes[i];
            cbush_forces(el, &model.pbushes[&el.pid], geom, uset, u_e)
        }
        ElemRef::CQuad4(i) => cquad4_stresses(&model.cquad4s[i], model, geom, uset, u_e),
        ElemRef::CTria3(i) => ctria3_stresses(&model.ctria3s[i], model, geom, uset, u_e),
        ElemRef::CSolid(i) => {
            let el = &model.csolids[i];
            let p = &model.psolids[&el.pid];
            csolid_stresses(el, solid_material(model, p)?, geom, uset, u_e)
        }
    }
}

/// Multi-mode `SDR2` recovery: `u_modes` holds `n_modes` element displacement vectors
/// back to back (mode-major, each ordered like [`element_dofs`]). Shells and solids do
/// their element setup once for all modes; results are bitwise identical to calling
/// [`recover_element`] per mode and concatenating.
pub fn recover_element_modes(
    model: &Model,
    geom: &ResolvedGeometry,
    uset: &USetTable,
    er: ElemRef,
    u_modes: &[f64],
    n_modes: usize,
) -> Result<Vec<f64>, NastranError> {
    match er {
        ElemRef::CQuad4(i) => cquad4_stresses_modes(&model.cquad4s[i], model, geom, uset, u_modes, n_modes),
        ElemRef::CTria3(i) => ctria3_stresses_modes(&model.ctria3s[i], model, geom, uset, u_modes, n_modes),
        ElemRef::CSolid(i) => {
            let el = &model.csolids[i];
            let p = &model.psolids[&el.pid];
            csolid_stresses_modes(el, solid_material(model, p)?, geom, uset, u_modes, n_modes)
        }
        _ => {
            let nd = if n_modes == 0 { 0 } else { u_modes.len() / n_modes };
            let mut out = Vec::new();
            for m in 0..n_modes {
                out.extend(recover_element(model, geom, uset, er, &u_modes[m * nd..(m + 1) * nd])?);
            }
            Ok(out)
        }
    }
}

/// Non-fatal element quality warnings (mid-side node placement, ...).
pub fn element_quality_warnings(model: &Model, geom: &ResolvedGeometry) -> Vec<String> {
    let mut w: Vec<String> = model.csolids.iter().flat_map(|el| solid_quality_warnings(el, geom)).collect();
    let no_axes = |p: &&PSolid| p.cordm.is_none() && model.mat9s.contains_key(&p.mid);
    let mut no_axes: Vec<u32> = model.psolids.values().filter(no_axes).map(|p| p.pid).collect();
    no_axes.sort_unstable();
    if let Some(first) = no_axes.first() {
        w.push(format!(
            "{} PSOLID(s) with a MAT9 have a blank CORDM, taken as the basic coordinate system; Autodesk Nastran takes the element system. Enter 0 to confirm (first: {first}).",
            no_axes.len()
        ));
    }
    let shells = (model.cquad4s.iter().map(|e| (e.eid, e.pid, 4, e.corner_t)))
        .chain(model.ctria3s.iter().map(|e| (e.eid, e.pid, 3, e.corner_t)));
    let (mut tapered, mut ignored) = (Vec::new(), Vec::new());
    for (eid, pid, nn, ct) in shells.filter(|s| !s.3.is_blank()) {
        match model.pshells.get(&pid) {
            Some(p) => {
                let t = ct.resolve(p.t);
                if t[..nn].iter().any(|v| (v - t[0]).abs() > 1e-9 * t[0].abs()) {
                    tapered.push(eid);
                }
            }
            None => ignored.push(eid),
        }
    }
    if let Some(first) = tapered.first() {
        w.push(format!(
            "{} shell element(s) with different corner thicknesses use their average thickness (first: {first}).",
            tapered.len()
        ));
    }
    if let Some(first) = ignored.first() {
        w.push(format!("Corner thicknesses ignored on {} PCOMP shell element(s) (first: {first}).", ignored.len()));
    }
    w
}
