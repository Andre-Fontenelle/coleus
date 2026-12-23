//! Phase 3 exit gate: commercial element library & rigid constraints.
//!
//! NAFEMS free-vibration targets (R0015) used here were cross-checked against published
//! third-party verification reports (FERS, fem-lab, fieldcraft) because the official
//! NAFEMS document and reference meshes are not redistributable; meshes are generated
//! programmatically and documented per test. Cases without a confirmed target (FV4, FV15,
//! FV22, FV41, FV52) are replaced by analytical / cross-element checks.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

use nastran_core::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CSolid, CTria3, CancellationToken, Conm2, CoordCard,
    CoordKind, EigrlCard, Mat1, Mat8, Model, Orient, PBar, PBeam, PBush, PComp, PElas, PRod,
    PShell, PSolid, Ply, Rbe2, Rbe3, Rbe3Group, ShellOrient, SolidKind, SolveConfig,
};
use nastran_sol103::{Sol103Result, run_sol103};

fn solve(model: &Model) -> Sol103Result {
    run_sol103(model, &SolveConfig::default(), &CancellationToken::new()).unwrap_or_else(|e| panic!("solve failed: {e}"))
}

fn elastic(r: &Sol103Result) -> Vec<f64> {
    r.frequencies_hz.iter().zip(&r.is_rigid_body).filter(|(_, rb)| !**rb).map(|(f, _)| *f).collect()
}

fn check(name: &str, got: &[f64], target: &[f64], tol: f64) {
    assert!(got.len() >= target.len(), "{name}: only {} modes", got.len());
    for (i, (&g, &t)) in got.iter().zip(target).enumerate() {
        let rel = (g - t).abs() / t;
        println!("{name} mode {}: {g:.4} Hz vs {t:.4} Hz ({:+.3}%)", i + 1, 100.0 * (g - t) / t);
        assert!(rel <= tol, "{name} mode {}: {g:.5} vs target {t:.5} (rel {rel:.3e} > {tol})", i + 1);
    }
}

fn steel() -> Mat1 {
    Mat1 { mid: 1, e: 200e9, nu: 0.3, rho: 8000.0, ..Default::default() }
}

// ---------------------------------------------------------------------------
// Plate helpers
// ---------------------------------------------------------------------------

/// `nx x ny` grid of points on a quadrilateral mapped bilinearly from corners
/// `c[0..4]` (counter-clockwise). Grid ID = 1 + i + j (nx + 1).
fn plate_grid(model: &mut Model, nx: usize, ny: usize, c: [[f64; 2]; 4]) {
    for j in 0..=ny {
        for i in 0..=nx {
            let (s, t) = (i as f64 / nx as f64, j as f64 / ny as f64);
            let mut p = [0.0; 2];
            for k in 0..2 {
                p[k] = (1.0 - s) * (1.0 - t) * c[0][k] + s * (1.0 - t) * c[1][k] + s * t * c[2][k] + (1.0 - s) * t * c[3][k];
            }
            model.grids.push((1 + i + j * (nx + 1)) as u32, [p[0], p[1], 0.0], 0, 0, &[]);
        }
    }
}

fn plate_elements(model: &mut Model, nx: usize, ny: usize, pid: u32, tri: bool) {
    let id = |i: usize, j: usize| (1 + i + j * (nx + 1)) as u32;
    let mut eid = 1u32;
    for j in 0..ny {
        for i in 0..nx {
            let g = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            if tri {
                // alternate diagonal direction for a symmetric "union-jack"-free pattern
                let (a, b) = if (i + j) % 2 == 0 { ([g[0], g[1], g[2]], [g[0], g[2], g[3]]) } else { ([g[0], g[1], g[3]], [g[1], g[2], g[3]]) };
                model.ctria3s.push(CTria3 { eid, pid, g: a, orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() });
                model.ctria3s.push(CTria3 { eid: eid + 1, pid, g: b, orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() });
                eid += 2;
            } else {
                model.cquad4s.push(CQuad4 { eid, pid, g, orient: ShellOrient::Theta(0.0), zoffs: 0.0, ..Default::default() });
                eid += 1;
            }
        }
    }
}

fn square_plate(n: usize, tri: bool) -> Model {
    let mut m = Model::default();
    plate_grid(&mut m, n, n, [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
    m.materials.insert(1, steel());
    m.pshells.insert(1, PShell::isotropic(1, 1, 0.05));
    plate_elements(&mut m, n, n, 1, tri);
    m
}

fn out_of_plane_only(m: &mut Model) {
    for &gid in &m.grids.ids.clone() {
        m.spcs.push((gid, vec![1, 2, 6]));
    }
}

// ---------------------------------------------------------------------------
// NAFEMS FV2 — pin-ended double cross, in-plane vibration (CBEAM)
// ---------------------------------------------------------------------------

#[test]
fn nafems_fv2_pin_ended_double_cross_cbeam() {
    let mut m = Model::default();
    m.materials.insert(1, steel());
    let a = 0.125;
    m.pbeams.insert(1, PBeam::simple(1, 1, a * a, a.powi(4) / 12.0, a.powi(4) / 12.0, 0.1406 * a.powi(4)));
    m.params.coupmass = 1;
    let n_el = 8usize; // elements per arm (NAFEMS mesh uses 4)
    m.grids.push(1, [0.0; 3], 0, 0, &[]);
    let mut eid = 1u32;
    for arm in 0..8 {
        let th = arm as f64 * PI / 4.0;
        let mut prev = 1u32;
        for k in 1..=n_el {
            let gid = (100 * (arm + 1) + k) as u32;
            let r = 5.0 * k as f64 / n_el as f64;
            m.grids.push(gid, [r * th.cos(), r * th.sin(), 0.0], 0, 0, &[]);
            m.cbeams.push(CBeam { eid, pid: 1, ga: prev, gb: gid, v: [0.0, 0.0, 1.0], pa: 0, pb: 0, wa: [0.0; 3], wb: [0.0; 3], sa: None, sb: None });
            eid += 1;
            prev = gid;
        }
        m.spcs.push((prev, vec![1, 2]));
    }
    for &gid in &m.grids.ids.clone() {
        m.spcs.push((gid, vec![3, 4, 5]));
    }
    m.eigrl = EigrlCard { nd: Some(16), ..Default::default() };
    let r = solve(&m);
    let mut target = vec![11.336];
    target.extend([17.709; 7]);
    target.push(45.345);
    target.extend([57.390; 7]);
    check("FV2", &r.frequencies_hz, &target, 0.01);
}

// ---------------------------------------------------------------------------
// NAFEMS FV12 / FV16 — thin square plates (CQUAD4 MITC4 & CTRIA3 MITC3)
// ---------------------------------------------------------------------------

/// sqrt(D / rho t) / (2 pi a^2) for the NAFEMS 10 m x 0.05 m steel plates.
fn thin_plate_scale() -> f64 {
    let d = 200e9 * 0.05f64.powi(3) / (12.0 * (1.0 - 0.09));
    (d / (8000.0 * 0.05)).sqrt() / (2.0 * PI * 100.0)
}

#[test]
fn nafems_fv12_free_thin_square_plate_cquad4() {
    let mut m = square_plate(16, false);
    out_of_plane_only(&mut m);
    m.params.coupmass = 1;
    m.eigrl = EigrlCard { nd: Some(9), ..Default::default() };
    let r = solve(&m);
    assert_eq!(r.is_rigid_body.iter().filter(|&&b| b).count(), 3);
    // Published targets sit up to ~1% above exact thin-plate values (Leissa: 4.190 vs 4.233).
    check("FV12", &elastic(&r), &[1.622, 2.360, 2.922, 4.233, 4.233, 7.416], 0.02);
    // Convergence: 32x32 lumped (lower bound) and consistent (upper bound) bracket the
    // exact thin-plate eigenvalues (Leissa, nu = 0.3) within 0.6%.
    let exact: Vec<f64> = [13.468, 19.596, 24.270, 34.801, 34.801, 61.093].iter().map(|l| l * thin_plate_scale()).collect();
    for coup in [-1, 1] {
        let mut f = square_plate(32, false);
        out_of_plane_only(&mut f);
        f.params.coupmass = coup;
        f.eigrl = EigrlCard { nd: Some(9), ..Default::default() };
        check(&format!("FV12-32x32-coup{coup}-vs-exact"), &elastic(&solve(&f)), &exact, 0.006);
    }
}

fn cantilever_plate(n: usize, tri: bool) -> Model {
    let mut m = square_plate(n, tri);
    out_of_plane_only(&mut m);
    for j in 0..=n {
        m.spcs.push(((1 + j * (n + 1)) as u32, vec![1, 2, 3, 4, 5, 6]));
    }
    m.params.coupmass = 1;
    m.eigrl = EigrlCard { nd: Some(6), ..Default::default() };
    m
}

const FV16_TARGET: [f64; 6] = [0.421, 1.029, 2.582, 3.306, 3.753, 6.555];

#[test]
fn nafems_fv16_cantilevered_thin_square_plate_cquad4() {
    let r = solve(&cantilever_plate(16, false));
    check("FV16-QUAD", &r.frequencies_hz, &FV16_TARGET, 0.02);
    // Fundamental converges to the accurate thin-plate value lambda_1 = 3.4711 (the NAFEMS
    // 0.421 Hz target corresponds to Leissa's older upper bound 3.4917).
    let f = solve(&cantilever_plate(32, false));
    check("FV16-32x32-mode1-vs-exact", &f.frequencies_hz[..1], &[3.4711 * thin_plate_scale()], 0.003);
}

#[test]
fn nafems_fv16_thin_plate_triangle_case_ctria3() {
    let r = solve(&cantilever_plate(20, true));
    check("FV16-TRIA", &r.frequencies_hz, &FV16_TARGET, 0.03);
}

// ---------------------------------------------------------------------------
// NAFEMS FV32 — cantilevered tapered membrane (in-plane CQUAD4)
// ---------------------------------------------------------------------------

#[test]
fn nafems_fv32_cantilevered_tapered_membrane() {
    let (nx, ny) = (16, 8);
    let mut m = Model::default();
    plate_grid(&mut m, nx, ny, [[0.0, 0.0], [10.0, 2.0], [10.0, 3.0], [0.0, 5.0]]);
    m.materials.insert(1, steel());
    let mut p = PShell::isotropic(1, 1, 0.05);
    p.mid2 = None;
    p.mid3 = None;
    m.pshells.insert(1, p);
    plate_elements(&mut m, nx, ny, 1, false);
    for &gid in &m.grids.ids.clone() {
        m.spcs.push((gid, vec![3, 4, 5]));
    }
    for j in 0..=ny {
        m.spcs.push(((1 + j * (nx + 1)) as u32, vec![1, 2, 6]));
    }
    m.eigrl = EigrlCard { nd: Some(6), ..Default::default() };
    let r = solve(&m);
    check("FV32", &r.frequencies_hz, &[44.623, 130.03, 162.70, 246.05, 379.90, 391.44], 0.015);
}

// ---------------------------------------------------------------------------
// Solids: free-free slender bar, all six topologies vs beam theory & each other
// ---------------------------------------------------------------------------

/// Lattice mesh of an `lx x 1 x 1` bar with `nx x 2 x 2` cells; returns the model.
fn solid_bar(kind: SolidKind, nx: usize) -> Model {
    let (ny, nz) = (2usize, 2usize);
    let (lx, ly, lz) = (10.0, 1.0, 1.0);
    let (mx, my, mz) = (2 * nx + 1, 2 * ny + 1, 2 * nz + 1);
    let lid = |i: usize, j: usize, k: usize| (1 + i + mx * (j + my * k)) as u32;
    let mut m = Model::default();
    m.materials.insert(1, Mat1 { mid: 1, e: 2.0e11, nu: 0.3, rho: 7800.0, ..Default::default() });
    m.psolids.insert(1, PSolid { pid: 1, mid: 1, cordm: None });
    m.params.coupmass = 1;
    let mut used: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
    let mut eid = 1u32;
    let quadratic = matches!(kind, SolidKind::Hexa20 | SolidKind::Penta15 | SolidKind::Tetra10);
    let mid = |a: (usize, usize, usize), b: (usize, usize, usize)| ((a.0 + b.0) / 2, (a.1 + b.1) / 2, (a.2 + b.2) / 2);
    let mut push = |m: &mut Model, corners: Vec<(usize, usize, usize)>, edges: &[(usize, usize)], k: SolidKind| {
        let mut nodes: Vec<(usize, usize, usize)> = corners.clone();
        if quadratic {
            for &(a, b) in edges {
                nodes.push(mid(corners[a], corners[b]));
            }
        }
        for &n in &nodes {
            used.insert(n);
        }
        m.csolids.push(CSolid { eid, pid: 1, kind: k, nodes: nodes.iter().map(|&(i, j, k)| lid(i, j, k)).collect() });
        eid += 1;
    };
    const HEX_E: [(usize, usize); 12] = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)];
    const PEN_E: [(usize, usize); 9] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)];
    const TET_E: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c = |a: usize, b: usize, d: usize| (2 * (i + a), 2 * (j + b), 2 * (k + d));
                let hex = vec![c(0, 0, 0), c(1, 0, 0), c(1, 1, 0), c(0, 1, 0), c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)];
                match kind {
                    SolidKind::Hexa8 | SolidKind::Hexa20 => push(&mut m, hex, &HEX_E, kind),
                    SolidKind::Penta6 | SolidKind::Penta15 => {
                        push(&mut m, vec![hex[0], hex[1], hex[2], hex[4], hex[5], hex[6]], &PEN_E, kind);
                        push(&mut m, vec![hex[0], hex[2], hex[3], hex[4], hex[6], hex[7]], &PEN_E, kind);
                    }
                    SolidKind::Tetra4 | SolidKind::Tetra10 => {
                        // Kuhn subdivision (conforming): paths v0 -> v7 along permutations of axes.
                        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                            let mut p = [0usize; 3];
                            let mut v = vec![c(0, 0, 0)];
                            for ax in perm {
                                p[ax] = 1;
                                v.push(c(p[0], p[1], p[2]));
                            }
                            // positive orientation
                            let f = |q: (usize, usize, usize)| [q.0 as f64, q.1 as f64, q.2 as f64];
                            let (a, b, cc, d) = (f(v[0]), f(v[1]), f(v[2]), f(v[3]));
                            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                            let e2 = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
                            let e3 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
                            let vol = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1]) - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0]) + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
                            if vol < 0.0 {
                                v.swap(1, 2);
                            }
                            push(&mut m, v, &TET_E, kind);
                        }
                    }
                }
            }
        }
    }
    for &(i, j, k) in &used {
        m.grids.push(lid(i, j, k), [lx * i as f64 / (mx - 1) as f64, ly * j as f64 / (my - 1) as f64, lz * k as f64 / (mz - 1) as f64], 0, 0, &[]);
    }
    m.eigrl = EigrlCard { nd: Some(11), ..Default::default() };
    m
}

/// Timoshenko free-free beam reference (Cowper shear factor, Saint-Venant J) via a fine CBAR model.
fn beam_reference() -> Vec<f64> {
    let mut m = Model::default();
    let (e, nu) = (2.0e11, 0.3);
    m.materials.insert(1, Mat1 { mid: 1, e, nu, rho: 7800.0, ..Default::default() });
    let kc = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    m.pbars.insert(1, PBar { pid: 1, mid: 1, area: 1.0, iz: 1.0 / 12.0, iy: 1.0 / 12.0, j: 0.140577, k1: Some(kc), k2: Some(kc), ..Default::default() });
    m.params.coupmass = 1;
    let n = 200;
    for i in 0..=n {
        m.grids.push(i as u32 + 1, [10.0 * i as f64 / n as f64, 0.5, 0.5], 0, 0, &[]);
    }
    for i in 0..n {
        m.cbars.push(CBar { eid: i as u32 + 1, pid: 1, ga: i as u32 + 1, gb: i as u32 + 2, v: [0.0, 1.0, 0.0], ..Default::default() });
    }
    m.eigrl = EigrlCard { nd: Some(11), ..Default::default() };
    elastic(&solve(&m))
}

#[test]
fn solid_elements_free_free_bar_bending_cross_checks() {
    // Reference: Timoshenko CBAR model (Cowper shear factor) without bending rotary
    // inertia, so it is an upper estimate (~2-3% high at L/h = 10) — hence the loose
    // tolerance; the tight checks are the element-vs-element agreements below.
    let beam = beam_reference();
    let mut results: HashMap<&str, Vec<f64>> = HashMap::new();
    for (name, kind, nx) in [
        ("CHEXA8-QM6", SolidKind::Hexa8, 40),
        ("CHEXA20", SolidKind::Hexa20, 10),
        ("CPENTA15", SolidKind::Penta15, 10),
        ("CTETRA10", SolidKind::Tetra10, 10),
    ] {
        let r = solve(&solid_bar(kind, nx));
        assert_eq!(r.is_rigid_body.iter().filter(|&&b| b).count(), 6, "{name} RB count");
        let el = elastic(&r);
        check(name, &el[..4], &beam[..4], 0.04);
        results.insert(name, el);
    }
    let h20 = &results["CHEXA20"];
    // QM6 bending matches the quadratic hexahedron (no shear locking, no hourglassing).
    for i in 0..4 {
        let rel = (results["CHEXA8-QM6"][i] - h20[i]).abs() / h20[i];
        assert!(rel < 0.01, "CHEXA8-QM6 vs CHEXA20 bending mode {i}: rel {rel:.3e}");
    }
    // Quadratic elements agree within 1.5% on bending + torsion (the Kuhn tet / wedge meshes
    // are not symmetric, so they split the degenerate bending pairs slightly).
    for other in ["CPENTA15", "CTETRA10"] {
        for i in 0..5 {
            let rel = (results[other][i] - h20[i]).abs() / h20[i];
            assert!(rel < 0.015, "{other} vs CHEXA20 mode {i}: rel {rel:.3e}");
        }
    }
    // Linear CPENTA6 / CTETRA4 (legacy meshes, excluded from coarse gates) are stiffer.
    for kind in [SolidKind::Penta6, SolidKind::Tetra4] {
        let el = elastic(&solve(&solid_bar(kind, 10)));
        assert!(el[0] > h20[0], "{kind:?} should be stiffer than CHEXA20");
    }
}

/// Exact 3D elasticity: with roller conditions (zero normal displacement, zero shear traction)
/// on all six faces of the `10 x 1 x 1` bar, the lowest modes are pure dilatational waves
/// `u_x = cos(n pi x / L)` with `f_n = n c_L / (2 L)`, `c_L = sqrt((lambda + 2 mu) / rho)`.
#[test]
fn solid_elements_roller_box_dilatational_modes_exact() {
    let (e, nu, rho): (f64, f64, f64) = (2.0e11, 0.3, 7800.0);
    let cl = (e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * rho)).sqrt();
    let target: Vec<f64> = (1..=3).map(|n| n as f64 * cl / 20.0).collect();
    for (kind, nx, tol) in [
        (SolidKind::Hexa8, 40, 0.01),
        (SolidKind::Hexa20, 10, 0.002),
        (SolidKind::Penta6, 40, 0.01),
        (SolidKind::Penta15, 10, 0.002),
        (SolidKind::Tetra4, 40, 0.01),
        (SolidKind::Tetra10, 10, 0.002),
    ] {
        let mut m = solid_bar(kind, nx);
        for i in 0..m.grids.len() {
            let (gid, x, y, z) = (m.grids.ids[i], m.grids.x[i], m.grids.y[i], m.grids.z[i]);
            let mut c = Vec::new();
            if x.abs() < 1e-9 || (x - 10.0).abs() < 1e-9 {
                c.push(1);
            }
            if y.abs() < 1e-9 || (y - 1.0).abs() < 1e-9 {
                c.push(2);
            }
            if z.abs() < 1e-9 || (z - 1.0).abs() < 1e-9 {
                c.push(3);
            }
            if !c.is_empty() {
                m.spcs.push((gid, c));
            }
        }
        m.eigrl = EigrlCard { nd: Some(3), ..Default::default() };
        check(&format!("{kind:?}-roller"), &solve(&m).frequencies_hz, &target, tol);
    }
}

// ---------------------------------------------------------------------------
// CBEAM warping (Vlasov) torsion & 1D/scalar elements vs closed form
// ---------------------------------------------------------------------------

#[test]
fn cbeam_warping_torsion_matches_vlasov_closed_form() {
    let (l, n) = (4.0, 40usize);
    let mat = Mat1 { mid: 1, e: 2.0e11, nu: 0.3, rho: 7850.0, ..Default::default() };
    let g = mat.e / 2.6;
    let (area, i1, i2, j, cw) = (5.0e-3, 8.0e-5, 2.0e-5, 2.0e-7, 4.0e-8);
    let mut m = Model::default();
    m.materials.insert(1, mat);
    let mut p = PBeam::simple(1, 1, area, i1, i2, j);
    p.cw = cw;
    m.pbeams.insert(1, p);
    m.params.coupmass = 1;
    for i in 0..=n {
        m.grids.push(i as u32 + 1, [l * i as f64 / n as f64, 0.0, 0.0], 0, 0, &[1, 2, 3, 5, 6]);
        m.spoint_ids.push(1000 + i as u32);
    }
    for i in 0..n {
        m.cbeams.push(CBeam {
            eid: i as u32 + 1, pid: 1, ga: i as u32 + 1, gb: i as u32 + 2, v: [0.0, 1.0, 0.0],
            pa: 0, pb: 0, wa: [0.0; 3], wb: [0.0; 3], sa: Some(1000 + i as u32), sb: Some(1001 + i as u32),
        });
    }
    // theta = 0 at both ends, warping free (theta'' = 0 natural).
    m.spcs.push((1, vec![4]));
    m.spcs.push((n as u32 + 1, vec![4]));
    m.eigrl = EigrlCard { nd: Some(3), ..Default::default() };
    let r = solve(&m);
    let ip = i1 + i2;
    let target: Vec<f64> = (1..=3)
        .map(|k| {
            let kl = k as f64 * PI / l;
            (kl * kl * (g * j + mat.e * cw * kl * kl) / (mat.rho * ip)).sqrt() / (2.0 * PI)
        })
        .collect();
    check("CBEAM-warping", &r.frequencies_hz, &target, 0.003);
}

#[test]
fn crod_celas_cbush_match_closed_form() {
    // Fixed-free CROD bar: f_n = (2n-1)/(4L) sqrt(E/rho)
    let mut m = Model::default();
    let mat = Mat1 { mid: 1, e: 7.0e10, nu: 0.33, rho: 2700.0, ..Default::default() };
    m.materials.insert(1, mat);
    m.prods.insert(1, PRod { pid: 1, mid: 1, area: 1e-4, j: 0.0, nsm: 0.0 });
    m.params.coupmass = 1;
    let n = 60;
    for i in 0..=n {
        m.grids.push(i as u32 + 1, [2.0 * i as f64 / n as f64, 0.0, 0.0], 0, 0, &[2, 3, 4, 5, 6]);
    }
    m.spcs.push((1, vec![1]));
    for i in 0..n {
        m.crods.push(CRod { eid: i as u32 + 1, ga: i as u32 + 1, gb: i as u32 + 2, pid: Some(1), inline: None });
    }
    m.eigrl = EigrlCard { nd: Some(3), ..Default::default() };
    let c = (mat.e / mat.rho).sqrt();
    let target: Vec<f64> = (1..=3).map(|k| (2 * k - 1) as f64 * c / 8.0).collect();
    check("CROD", &solve(&m).frequencies_hz, &target, 1e-3);

    // CELAS2 / CELAS1 2-DOF chain on SPOINT + grid, and grounded CBUSH under a CONM2.
    let mut s = Model::default();
    s.grids.push(1, [0.0; 3], 0, 0, &[]);
    s.spoint_ids.push(50);
    s.pelas.insert(9, PElas { pid: 9, k: 2.0e4, ge: 0.0 });
    s.celas.push(CElas { eid: 1, pid: None, k: 1.0e4, g1: 50, c1: 0, g2: None, c2: 0 });
    s.celas.push(CElas { eid: 2, pid: Some(9), k: 0.0, g1: 50, c1: 0, g2: Some(1), c2: 1 });
    s.pbushes.insert(3, PBush { pid: 3, k: [0.0, 4.0e4, 5.0e4, 1.0e3, 1.0e3, 1.0e3], ..Default::default() });
    s.cbushes.push(CBush { eid: 3, pid: 3, ga: 1, gb: None, orient: Orient::None, cid: Some(0), s: 0.5, ..Default::default() });
    s.conm2s.push(Conm2 { eid: 4, gid: 1, cid: 0, m: 2.0, offset: [0.0; 3], ixx: 0.1, iyy: 0.1, izz: 0.1, iyx: 0.0, izx: 0.0, izy: 0.0 });
    s.mpcs.clear();
    // Lump mass on the SPOINT via a scalar mass: represent with a stiff CELAS-free CONM2 alternative:
    // SPOINT mass is not available, so constrain the SPOINT out by making it massless (static condensation via OMIT).
    s.omits.push((50, vec![0]));
    s.eigrl = EigrlCard { nd: Some(6), ..Default::default() };
    let r = solve(&s);
    // x: springs in series 1e4 & 2e4 -> 6666.7; y: 4e4; z: 5e4; rotations 1e3 / 0.1
    let mut target = vec![
        (2.0e4 * 1.0e4 / 3.0e4 / 2.0f64).sqrt(),
        (4.0e4 / 2.0f64).sqrt(),
        (5.0e4 / 2.0f64).sqrt(),
        (1.0e3 / 0.1f64).sqrt(),
        (1.0e3 / 0.1f64).sqrt(),
        (1.0e3 / 0.1f64).sqrt(),
    ];
    target.iter_mut().for_each(|w| *w /= 2.0 * PI);
    target.sort_by(|a, b| a.partial_cmp(b).unwrap());
    check("CELAS/CBUSH", &r.frequencies_hz, &target, 1e-10);
}

// ---------------------------------------------------------------------------
// Rigid elements, CD-frame invariance, ZOFFS & PCOMP equivalences
// ---------------------------------------------------------------------------

/// Express a Basic vector in grid `gid`'s displacement (`CD`) frame.
fn to_cd(m: &Model, gid: u32, v: [f64; 3]) -> [f64; 3] {
    let ct = nastran_core::CoordTable::build(&m.coords).unwrap();
    let i = m.grids.ids.iter().position(|&g| g == gid).unwrap();
    let xb = ct.to_basic(m.grids.cp[i], [m.grids.x[i], m.grids.y[i], m.grids.z[i]]).unwrap();
    let (t, _) = ct.displacement_frame(gid, m.grids.cd[i], xb, false).unwrap();
    [0, 1, 2].map(|c| t[0][c] * v[0] + t[1][c] * v[1] + t[2][c] * v[2])
}

fn mixed_free_model(cd: u32) -> Model {
    let mut m = Model::default();
    m.coords.push(CoordCard { cid: 7, kind: CoordKind::Cylindrical, rid: 0, a: [0.3, -0.2, 0.1], b: [0.5, 0.4, 1.2], c: [1.5, 0.1, 0.0] });
    m.coords.push(CoordCard { cid: 8, kind: CoordKind::Spherical, rid: 0, a: [-1.0, 0.5, -0.5], b: [-0.8, 0.7, 0.5], c: [0.0, 0.0, 0.0] });
    m.materials.insert(1, Mat1 { mid: 1, e: 7.0e10, nu: 0.33, rho: 2700.0, ..Default::default() });
    m.pshells.insert(1, PShell::isotropic(1, 1, 0.01));
    m.psolids.insert(2, PSolid { pid: 2, mid: 1, cordm: None });
    m.pbeams.insert(3, PBeam { nsm: 0.5, m1: 0.01, n2: 0.005, ..PBeam::simple(3, 1, 4e-4, 2e-8, 1e-8, 5e-9) });
    m.params.coupmass = 1;
    let cds = [cd, if cd == 0 { 0 } else { 8 }];
    // 4x4 plate in the xy-plane (grids 1..25)
    let n = 4;
    for j in 0..=n {
        for i in 0..=n {
            let gid = (1 + i + j * (n + 1)) as u32;
            m.grids.push(gid, [0.25 * i as f64, 0.25 * j as f64, 0.0], 0, cds[gid as usize % 2], &[]);
        }
    }
    plate_elements(&mut m, n, n, 1, false);
    // one CHEXA8 hanging below grid 13 region, tied by RBE2 to the plate center (grid 13)
    let base = 100u32;
    let hx = [[0.4, 0.4, -0.3], [0.6, 0.4, -0.3], [0.6, 0.6, -0.3], [0.4, 0.6, -0.3], [0.4, 0.4, -0.1], [0.6, 0.4, -0.1], [0.6, 0.6, -0.1], [0.4, 0.6, -0.1]];
    for (k, p) in hx.iter().enumerate() {
        m.grids.push(base + k as u32, *p, 0, cds[k % 2], &[]);
    }
    m.csolids.push(CSolid { eid: 500, pid: 2, kind: SolidKind::Hexa8, nodes: (base..base + 8).collect() });
    m.rbe2s.push(Rbe2 { eid: 600, gn: 13, cm: vec![1, 2, 3, 4, 5, 6], gm: vec![104, 106] });
    // CBEAM with offsets cantilevered off grid 5, RBE3 reference at its tip carrying a CONM2
    m.grids.push(200, [1.0, 0.0, 0.3], 0, cds[0], &[]);
    m.grids.push(201, [1.2, 0.1, 0.5], 0, cds[1], &[]);
    // WA/WB are given in each grid's displacement frame: express the same Basic offsets there.
    let wa = to_cd(&m, 5, [0.0, 0.0, 0.02]);
    let wb = to_cd(&m, 200, [0.01, 0.0, 0.0]);
    m.cbeams.push(CBeam { eid: 700, pid: 3, ga: 5, gb: 200, v: [0.0, 1.0, 0.0], pa: 0, pb: 0, wa, wb, sa: None, sb: None });
    m.rbe3s.push(Rbe3 { eid: 800, refgrid: 201, refc: vec![1, 2, 3, 4, 5, 6], groups: vec![Rbe3Group { weight: 1.0, comps: vec![1, 2, 3, 4, 5, 6], grids: vec![200, 25, 24] }] });
    m.conm2s.push(Conm2 { eid: 900, gid: 201, cid: 0, m: 0.3, offset: [0.0, 0.05, 0.0], ixx: 1e-3, iyy: 2e-3, izz: 1e-3, iyx: 0.0, izx: 0.0, izy: 0.0 });
    m.crods.push(CRod { eid: 901, ga: 1, gb: 200, pid: None, inline: Some(PRod { pid: 0, mid: 1, area: 1e-5, j: 0.0, nsm: 0.0 }) });
    m.pbushes.insert(4, PBush { pid: 4, k: [1e5, 1e5, 1e5, 10.0, 10.0, 10.0], ..Default::default() });
    m.cbushes.push(CBush { eid: 902, pid: 4, ga: 21, gb: Some(103), orient: Orient::None, cid: Some(0), s: 0.5, ..Default::default() });
    m.eigrl = EigrlCard { nd: Some(16), ..Default::default() };
    m
}

#[test]
fn rbe2_rbe3_and_all_elements_invariant_under_rotated_cylindrical_spherical_cd() {
    let r0 = solve(&mixed_free_model(0));
    let r1 = solve(&mixed_free_model(7));
    assert_eq!(r0.is_rigid_body.iter().filter(|&&b| b).count(), 6);
    assert_eq!(r1.is_rigid_body.iter().filter(|&&b| b).count(), 6);
    assert!(r0.n_m_dofs > 0 && r0.n_m_dofs == r1.n_m_dofs);
    let (e0, e1) = (elastic(&r0), elastic(&r1));
    for i in 0..e0.len().min(10) {
        let rel = (e0[i] - e1[i]).abs() / e0[i];
        assert!(rel < 1e-7, "elastic mode {i}: CD=0 {} vs rotated CD {} (rel {rel:.2e})", e0[i], e1[i]);
    }
    // Element force/stress recovery is populated for every element family.
    for eid in [700u32, 901, 902] {
        assert!(r0.element_forces.contains_key(&eid), "missing OEF1 for {eid}");
    }
    for eid in [1u32, 500] {
        assert!(r0.element_stresses.contains_key(&eid), "missing OES1 for {eid}");
    }
}

fn free_plate_6x4(zoffs: f64, pid: u32) -> Model {
    let mut m = Model::default();
    plate_grid(&mut m, 6, 4, [[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0]]);
    m.materials.insert(1, Mat1 { mid: 1, e: 7.0e10, nu: 0.3, rho: 2700.0, ..Default::default() });
    let g = 7.0e10 / 2.6;
    m.mat8s.insert(2, Mat8 { mid: 2, e1: 7.0e10, e2: 7.0e10, nu12: 0.3, g12: g, g1z: Some(g), g2z: Some(g), rho: 2700.0 });
    m.pshells.insert(1, PShell::isotropic(1, 1, 0.02));
    // [0/90/45/-45]s laminate of the isotropic MAT8 == PSHELL isotropic (TS/T = 5/6)
    let plies: Vec<Ply> = [0.0, 90.0, 45.0, -45.0, -45.0, 45.0, 90.0, 0.0].iter().map(|&t| Ply { mid: 2, t: 0.0025, theta_deg: t }).collect();
    m.pcomps.insert(2, PComp { pid: 2, z0: None, nsm: 0.0, plies });
    m.pshells.get_mut(&1).unwrap().ts_t = 5.0 / 6.0;
    plate_elements(&mut m, 6, 4, pid, false);
    for q in &mut m.cquad4s {
        q.zoffs = zoffs;
    }
    m.params.coupmass = 1;
    m.eigrl = EigrlCard { nd: Some(14), ..Default::default() };
    m
}

#[test]
fn zoffs_free_plate_invariance_and_isotropic_pcomp_equivalence() {
    let base = elastic(&solve(&free_plate_6x4(0.0, 1)));
    let off = elastic(&solve(&free_plate_6x4(0.01, 1)));
    let comp = elastic(&solve(&free_plate_6x4(0.0, 2)));
    let comp_off = elastic(&solve(&free_plate_6x4(-0.004, 2)));
    for i in 0..8 {
        for (name, v) in [("ZOFFS", &off), ("PCOMP", &comp), ("PCOMP+ZOFFS", &comp_off)] {
            // ZOFFS re-parameterizes the same Reissner-Mindlin plate exactly, except that the
            // tiny Hughes-Brezzi drilling penalty is evaluated on the reference plane.
            let rel = (v[i] - base[i]).abs() / base[i];
            assert!(rel < 1e-5, "{name} mode {i}: {} vs {} (rel {rel:.2e})", v[i], base[i]);
        }
    }
    // Unsymmetric PCOMP: B != 0 must shift frequencies vs. the symmetric layup.
    let mut m = free_plate_6x4(0.0, 2);
    m.pcomps.get_mut(&2).unwrap().plies = vec![Ply { mid: 2, t: 0.01, theta_deg: 0.0 }, Ply { mid: 1, t: 0.01, theta_deg: 0.0 }];
    m.materials.get_mut(&1).unwrap().e = 2.0e11;
    let uns = elastic(&solve(&m));
    assert!(uns.iter().zip(&base).any(|(a, b)| (a - b).abs() / b > 1e-3));
}

// ---------------------------------------------------------------------------
// BDF round-trip of every Phase 3 card
// ---------------------------------------------------------------------------

#[test]
fn bdf_parses_all_phase3_cards_and_matches_programmatic_model() {
    // FV16 4x4 CQUAD4 plate in free-field BDF vs the programmatic model.
    let n = 4;
    let mut bdf = String::from("SOL 103\nCEND\nTITLE = Phase 3 deck\nRIGID = LAGRAN\nSTRESS = ALL\nMETHOD = 1\nSPC = 1\nBEGIN BULK\nEIGRL,1,,,6\nPARAM,K6ROT,100.\n");
    bdf.push_str("MAT1,1,2.+11,,0.3,8000.\nPSHELL,1,1,0.05,1,,1\n");
    for j in 0..=n {
        for i in 0..=n {
            bdf.push_str(&format!("GRID,{},,{},{},0.\n", 1 + i + j * (n + 1), 2.5 * i as f64, 2.5 * j as f64));
        }
    }
    let id = |i: usize, j: usize| 1 + i + j * (n + 1);
    let mut eid = 1;
    for j in 0..n {
        for i in 0..n {
            bdf.push_str(&format!("CQUAD4,{eid},1,{},{},{},{}\n", id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)));
            eid += 1;
        }
    }
    bdf.push_str(&format!("SPC1,1,126,1,THRU,{}\n", (n + 1) * (n + 1)));
    for j in 0..=n {
        bdf.push_str(&format!("SPC1,1,123456,{}\n", id(0, j)));
    }
    // Extra cards exercised by the parser (disconnected sub-structure is avoided: just parse).
    bdf.push_str(concat!(
        "MAT8,2,1.4+11,9.+9,0.3,5.+9,5.+9,3.+9,1600.\n",
        "PCOMP,2,,0.1,,,,,SYM\n,2,0.001,0.,,,,45.,\n",
        "PBEAM,3,1,1.-3,2.-6,1.-6,1.-7,3.-7,0.5\n,,,,,,,,\n,1.,1.,,,0.01,0.01,1.-9,1.-9\n,0.01,0.,0.01,0.,0.,0.005,0.,0.005\n",
        "PROD,4,1,1.-4,1.-8\nPELAS,5,1.+5\nPBUSH,6,K,1.+5,1.+5,1.+5,10.,10.,10.\nPSOLID,7,1\n",
        "SPOINT,900,901\n",
        "RBE2,1000,1,123456,2,3\n",
        "RBE3,1001,,5,123,1.0,123,4,10\n",
    ));
    bdf.push_str("ENDDATA\n");
    let deck = nastran_bdf::parse_bdf_str(&bdf, None).expect("parse phase 3 deck");
    assert!(deck.parse_warnings.iter().any(|w| w.contains("RIGID=LAGRAN")));
    let b = &deck.base_model;
    assert_eq!(b.cquad4s.len(), 16);
    assert_eq!(b.pcomps[&2].plies.len(), 4);
    assert!((b.pcomps[&2].plies[1].theta_deg - 45.0).abs() < 1e-12);
    let pb = b.pbeams[&3];
    assert!((pb.nsm - 0.5).abs() < 1e-12 && (pb.cw - 1e-9).abs() < 1e-20 && (pb.n2 - 0.005).abs() < 1e-15);
    assert!((pb.k1 - 1.0).abs() < 1e-12 && (pb.nsi - 0.01).abs() < 1e-15);
    assert_eq!(b.rbe2s[0].gm, vec![2, 3]);
    assert_eq!(b.rbe3s[0].groups[0].grids, vec![4, 10]);
    assert_eq!(b.pbushes[&6].k[3], 10.0);
    assert_eq!(deck.subcases[0].output_requests, vec!["STRESS".to_string()]);

    // Strip the unrelated rigid elements and compare frequencies with the programmatic model.
    let mut d2 = deck.clone();
    let m2 = std::sync::Arc::make_mut(&mut d2.base_model);
    m2.rbe2s.clear();
    m2.rbe3s.clear();
    let res = nastran_sol103::run_sol103_deck(&d2, &SolveConfig::default(), &CancellationToken::new()).unwrap();
    let mut prog = square_plate(n, false);
    out_of_plane_only(&mut prog);
    for j in 0..=n {
        prog.spcs.push(((1 + j * (n + 1)) as u32, vec![1, 2, 3, 4, 5, 6]));
    }
    prog.eigrl = EigrlCard { nd: Some(6), ..Default::default() };
    let rp = solve(&prog);
    for i in 0..6 {
        let rel = (res[0].result.frequencies_hz[i] - rp.frequencies_hz[i]).abs() / rp.frequencies_hz[i];
        assert!(rel < 1e-10, "BDF vs programmatic mode {i}: rel {rel:e}");
    }
    assert_eq!(res[0].result.element_stresses.len(), 16);
}
