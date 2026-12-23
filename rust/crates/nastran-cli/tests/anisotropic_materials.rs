//! `MAT9` on solids and `MAT2` on shells. Expected values are closed-form, or come from an equal
//! model that uses `MAT1` or `MAT8`.

use std::f64::consts::PI;

use nastran_core::{CancellationToken, NastranError, SolveConfig};
use nastran_sol103::{Sol103Result, run_sol103_deck};

fn try_solve(bulk: &str) -> Result<Sol103Result, NastranError> {
    let deck = format!("SOL 103\nCEND\nMETHOD = 1\nSTRESS = ALL\nBEGIN BULK\nEIGRL,1,,,8\n{bulk}ENDDATA\n");
    let deck = nastran_bdf::parse_bdf_str(&deck, None)?;
    Ok(run_sol103_deck(&deck, &SolveConfig::default(), &CancellationToken::new())?.remove(0).result)
}

#[track_caller]
fn solve(bulk: &str) -> Sol103Result {
    try_solve(bulk).unwrap_or_else(|e| panic!("solve failed: {e}"))
}

#[track_caller]
fn refusal(bulk: &str) -> String {
    try_solve(bulk).err().expect("the deck must be refused").to_string()
}

#[track_caller]
fn assert_same_modes(a: &Sol103Result, b: &Sol103Result, what: &str) {
    assert_eq!(a.frequencies_hz.len(), b.frequencies_hz.len());
    for (x, y) in a.frequencies_hz.iter().zip(&b.frequencies_hz) {
        assert!((x - y).abs() <= 1e-7 * y.abs(), "{what}: {:?} and {:?}", a.frequencies_hz, b.frequencies_hz);
    }
}

#[track_caller]
fn assert_differ(a: &Sol103Result, b: &Sol103Result, what: &str) {
    assert!((a.frequencies_hz[0] / b.frequencies_hz[0] - 1.0).abs() > 1e-3, "{what}: the case tests nothing");
}

/// The upper triangle of `g` by rows, as on a card of 8 fields per line, then `rho`.
fn matrix_card<const N: usize>(card: &str, mid: u32, g: &[[f64; N]; N], rho: f64) -> String {
    let mut fields = vec![mid.to_string()];
    fields.extend((0..N).flat_map(|i| (i..N).map(move |j| (i, j))).map(|(i, j)| format!("{:?}", g[i][j])));
    fields.push(format!("{rho:?}"));
    let lines: Vec<String> = fields.chunks(8).map(|c| c.join(",")).collect();
    format!("{card},{}\n", lines.join("\n,"))
}

fn diagonal(d: [f64; 6]) -> [[f64; 6]; 6] {
    let mut g = [[0.0; 6]; 6];
    for i in 0..6 {
        g[i][i] = d[i];
    }
    g
}

/// Every term is different and not zero.
fn full_matrix() -> [[f64; 6]; 6] {
    let mut g = diagonal([14e10, 9e10, 6e10, 2e10, 3e10, 4e10]);
    for i in 0..6 {
        for j in 0..i {
            let v = 1e9 * (2.0 + i as f64 + 0.7 * j as f64) * if (i + j) % 3 == 0 { -1.0 } else { 1.0 };
            (g[i][j], g[j][i]) = (v, v);
        }
    }
    g
}

/// Rotation by 0.5 about z, then 0.7 about x.
fn turn(p: [f64; 3]) -> [f64; 3] {
    let ((s, c), (t, d)) = (0.5f64.sin_cos(), 0.7f64.sin_cos());
    let q = [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    [q[0], d * q[1] - t * q[2], t * q[1] + d * q[2]]
}

/// `CORD2R 5` with the axes that `turn` makes of the basic ones.
fn turned_axes() -> String {
    let (b, c) = (turn([0.0, 0.0, 1.0]), turn([1.0, 0.0, 0.0]));
    format!("CORD2R,5,,0.,0.,0.,{:?},{:?},{:?}\n,{:?},{:?},{:?}\n", b[0], b[1], b[2], c[0], c[1], c[2])
}

/// Block of `n[0] x n[1] x n[2]` `CHEXA`s, or of two `CPENTA`s or six `CTETRA`s for each, at `at(x, y, z)`.
/// `rest` is the end of each `GRID`, for the point `i, j, k`.
fn block(card: &str, n: [usize; 3], l: [f64; 3], at: impl Fn([f64; 3]) -> [f64; 3], rest: impl Fn([usize; 3]) -> String) -> String {
    let id = |i: usize, j: usize, k: usize| 1 + i + (n[0] + 1) * (j + (n[1] + 1) * k);
    let mut s = String::new();
    for k in 0..=n[2] {
        for j in 0..=n[1] {
            for i in 0..=n[0] {
                let ijk = [i, j, k];
                let p = at([0, 1, 2].map(|a| l[a] * ijk[a] as f64 / n[a] as f64));
                s += &format!("GRID,{},,{:?},{:?},{:?},{}\n", id(i, j, k), p[0], p[1], p[2], rest(ijk));
            }
        }
    }
    let parts: &[&[usize]] = match card {
        "CHEXA" => &[&[0, 1, 2, 3, 4, 5, 6, 7]],
        "CPENTA" => &[&[0, 1, 2, 4, 5, 6], &[0, 2, 3, 4, 6, 7]],
        _ => &[&[0, 1, 2, 6], &[0, 2, 3, 6], &[0, 3, 7, 6], &[0, 7, 4, 6], &[0, 4, 5, 6], &[0, 5, 1, 6]],
    };
    let mut eid = 0;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = [
                    id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                    id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1),
                ];
                for part in parts {
                    eid += 1;
                    let fields: Vec<String> =
                        [eid, 1].into_iter().chain(part.iter().map(|&a| c[a])).map(|v| v.to_string()).collect();
                    let lines: Vec<String> = fields.chunks(8).map(|c| c.join(",")).collect();
                    s += &format!("{card},{}\n", lines.join("\n,"));
                }
            }
        }
    }
    s
}

const SOLIDS: [&str; 3] = ["CHEXA", "CPENTA", "CTETRA"];

/// Clamped at `x = 0`.
fn clamped([i, _, _]: [usize; 3]) -> String {
    if i == 0 { ",123456".into() } else { ",456".into() }
}

#[test]
fn isotropic_mat9_is_a_mat1() {
    let (e, nu) = (2e11, 0.3);
    let (lame, mu) = (e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)));
    let mut g = diagonal([lame + 2.0 * mu, lame + 2.0 * mu, lame + 2.0 * mu, mu, mu, mu]);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        (g[i][j], g[j][i]) = (lame, lame);
    }
    for card in SOLIDS {
        let mesh = block(card, [4, 1, 1], [1.0, 0.2, 0.1], |p| p, clamped);
        let mat1 = solve(&format!("{mesh}PSOLID,1,1\nMAT1,1,{e:?},,{nu},7850.\n"));
        for axes in ["0", "5"] {
            let mat9 = solve(&format!("{mesh}{}PSOLID,1,1,{axes}\n{}", turned_axes(), matrix_card("MAT9", 1, &g, 7850.0)));
            assert_same_modes(&mat9, &mat1, card);
        }
    }
}

/// Turning a body with its material axes changes nothing, but turning only one of them does.
#[test]
fn material_axes_turn_with_the_body() {
    let mat9 = matrix_card("MAT9", 1, &full_matrix(), 1600.0);
    for card in SOLIDS {
        let straight = block(card, [4, 1, 1], [1.0, 0.2, 0.1], |p| p, clamped);
        let turned = block(card, [4, 1, 1], [1.0, 0.2, 0.1], turn, clamped);
        let run = |mesh: &str, axes: &str| solve(&format!("{mesh}{}PSOLID,1,1,{axes}\n{mat9}", turned_axes()));
        let expected = run(&straight, "0");
        assert_same_modes(&run(&turned, "5"), &expected, card);
        assert_differ(&run(&turned, "0"), &expected, card);
    }
}

/// Column fixed at one end that moves only across its axis: `f = sqrt(G / rho) / (4 L)`, with `G` of that plane.
#[test]
fn mat9_shear_terms_are_in_the_order_xy_yz_zx() {
    let (g, rho, l, n) = ([1e10, 2e10, 4e10], 2000.0, 1.0, 40);
    let mat9 = matrix_card("MAT9", 1, &diagonal([1e11, 1e11, 1e11, g[0], g[1], g[2]]), rho);
    // (axis, direction of motion, shear modulus)
    for (axis, moves, g) in [(1, 1, g[0]), (2, 2, g[1]), (2, 1, g[2])] {
        let (mut count, mut size) = ([1; 3], [0.1; 3]);
        (count[axis], size[axis]) = (n, l);
        let others: String = (1..=6).filter(|c| *c != moves).map(|c| c.to_string()).collect();
        let mesh = block("CHEXA", count, size, |p| p, |ijk| format!(",{}", if ijk[axis] == 0 { "123456" } else { &others }));
        let f = solve(&format!("{mesh}PSOLID,1,1,0\n{mat9}")).frequencies_hz[0];
        let expected = (g / rho).sqrt() / (4.0 * l);
        assert!((f / expected - 1.0).abs() < 1e-3, "axis {axis}, motion {moves}: {f} Hz, expected {expected} Hz");
    }
}

/// Quarter of a thin ring that can only breathe: `f = sqrt(E_hoop / rho) / (2 pi R)`.
#[test]
fn mat9_in_cylindrical_axes() {
    let (e_hoop, rho, r) = (9e10, 1600.0, 2.0);
    let mat9 = matrix_card("MAT9", 1, &diagonal([1e10, e_hoop, 2e10, 5e9, 6e9, 7e9]), rho);
    let at = |p: [f64; 3]| {
        let (s, c) = (0.5 * PI * p[1]).sin_cos();
        [(r + p[0]) * c, (r + p[0]) * s, p[2]]
    };
    let mesh = block("CHEXA", [1, 30, 1], [0.01, 1.0, 0.01], at, |_| "6,23456".into());
    let axes = "CORD2C,6,,0.,0.,0.,0.,0.,1.\n,1.,0.,0.\n";
    let result = solve(&format!("{mesh}{axes}PSOLID,1,1,6\n{mat9}"));
    let expected = (e_hoop / rho).sqrt() / (2.0 * PI * r);
    let f = result.frequencies_hz[0];
    assert!((f / expected - 1.0).abs() < 5e-3, "{f} Hz, expected {expected} Hz");
}

#[test]
fn mat9_axes_must_be_known() {
    let mesh = block("CHEXA", [1, 1, 1], [1.0; 3], |p| p, clamped);
    let deck = |cordm: &str, g: &[[f64; 6]; 6]| format!("{mesh}PSOLID,1,1{cordm}\n{}", matrix_card("MAT9", 1, g, 1.0));
    let g = full_matrix();
    let warned = |r: &Sol103Result| r.warnings.iter().any(|w| w.contains("blank CORDM"));
    let (blank, basic) = (solve(&deck("", &g)), solve(&deck(",0", &g)));
    assert!(warned(&blank) && !warned(&basic));
    assert_same_modes(&blank, &basic, "blank CORDM");
    assert!(refusal(&deck(",-1", &g)).contains("CORDM = -1"));
    assert!(refusal(&deck(",-2", &g)).contains("CORDM = -2"));
    assert!(refusal(&deck(",77", &g)).contains("CORDM 77"));
    let mut bad = g;
    bad[3][3] = 0.0;
    assert!(refusal(&deck(",0", &bad)).contains("positive definite"));
    // An isotropic material needs no axes.
    solve(&format!("{mesh}PSOLID,1,1,-1\nMAT1,1,1.,,.3,1.\n"));
    assert!(refusal(&format!("{mesh}PSOLID,1,3\nMAT8,3,1.,1.,.3,1.\n")).contains("undefined material 3"));
}

/// Cantilever plate of `CQUAD4`s or `CTRIA3`s with the material angle `theta`.
fn plate(card: &str, theta: f64) -> String {
    let (nx, ny) = (6, 3);
    let id = |i: usize, j: usize| 1 + i + (nx + 1) * j;
    let mut s = String::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let fixed = if i == 0 { "123456" } else { "" };
            s += &format!("GRID,{},,{:?},{:?},0.,,{fixed}\n", id(i, j), i as f64 / 6.0, j as f64 / 6.0);
        }
    }
    let mut eid = 0;
    let mut add = |g: &[usize], theta: f64| {
        eid += 1;
        let g: Vec<String> = g.iter().map(|g| g.to_string()).collect();
        s += &format!("{card},{eid},1,{},{theta:?}\n", g.join(","));
    };
    for j in 0..ny {
        for i in 0..nx {
            let c = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            if card == "CQUAD4" {
                add(&c, theta);
            } else {
                // THETA is measured from the side G1-G2, which is along x in the first and against x in the second.
                add(&[c[0], c[1], c[2]], theta);
                add(&[c[2], c[3], c[0]], theta + 180.0);
            }
        }
    }
    s
}

const E1: f64 = 1.4e11;
const E2: f64 = 9e9;
const NU12: f64 = 0.3;
const G12: f64 = 5e9;
const G1Z: f64 = 5e9;
const G2Z: f64 = 3e9;

/// The matrices of a ply at the angle `theta` for `[x, y, xy]` and `[zx, yz]`, from the textbook formulas.
fn ply(theta: f64) -> ([[f64; 3]; 3], [[f64; 2]; 2]) {
    let d = 1.0 - NU12 * NU12 * E2 / E1;
    let (q11, q12, q22, q66) = (E1 / d, NU12 * E2 / d, E2 / d, G12);
    let (s, c) = theta.to_radians().sin_cos();
    let (s2, c2) = (s * s, c * c);
    let b11 = q11 * c2 * c2 + 2.0 * (q12 + 2.0 * q66) * s2 * c2 + q22 * s2 * s2;
    let b12 = (q11 + q22 - 4.0 * q66) * s2 * c2 + q12 * (s2 * s2 + c2 * c2);
    let b22 = q11 * s2 * s2 + 2.0 * (q12 + 2.0 * q66) * s2 * c2 + q22 * c2 * c2;
    let b16 = (q11 - q12 - 2.0 * q66) * s * c * c2 + (q12 - q22 + 2.0 * q66) * s * s2 * c;
    let b26 = (q11 - q12 - 2.0 * q66) * s * s2 * c + (q12 - q22 + 2.0 * q66) * s * c * c2;
    let b66 = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * s2 * c2 + q66 * (s2 * s2 + c2 * c2);
    let shear = [[G1Z * c2 + G2Z * s2, (G1Z - G2Z) * s * c], [(G1Z - G2Z) * s * c, G1Z * s2 + G2Z * c2]];
    ([[b11, b12, b16], [b12, b22, b26], [b16, b26, b66]], shear)
}

/// `MAT2 2` for the plane and `MAT2 3` for transverse shear.
fn mat2s(theta: f64) -> String {
    let (q, g) = ply(theta);
    let shear = [[g[0][0], g[0][1], 0.0], [g[0][1], g[1][1], 0.0], [0.0; 3]];
    matrix_card("MAT2", 2, &q, 1600.0) + &matrix_card("MAT2", 3, &shear, 0.0)
}

#[test]
fn mat2_is_a_turned_mat8() {
    let mat8 = format!("MAT8,1,{E1:?},{E2:?},{NU12},{G12:?},{G1Z:?},{G2Z:?},1600.\n");
    for card in ["CQUAD4", "CTRIA3"] {
        let shell = |t: f64, theta: f64| solve(&format!("{}PSHELL,1,2,{t},2,,3\n{}", plate(card, theta), mat2s(30.0)));
        for t in [0.01, 0.1] {
            let expected = solve(&format!("{}PSHELL,1,1,{t},1,,1\n{mat8}", plate(card, 30.0)));
            assert_same_modes(&shell(t, 0.0), &expected, card);
            let turned = solve(&format!("{}PSHELL,1,2,{t},2,,3\n{}", plate(card, 20.0), mat2s(10.0)));
            assert_same_modes(&turned, &expected, card);
            assert_differ(&shell(t, 30.0), &expected, card);
        }
    }
}

/// A ply of `MAT2` is rigid in transverse shear, as one of `MAT8` without `G1Z` and `G2Z`.
#[test]
fn mat2_plies() {
    let mat8 = format!("MAT8,1,{E1:?},{E2:?},{NU12},{G12:?},,,1600.\n");
    for card in ["CQUAD4", "CTRIA3"] {
        let mesh = plate(card, 0.0);
        let expected = solve(&format!("{mesh}PCOMP,1\n,1,.005,30.,,1,.01,75.\n{mat8}"));
        let mat2 = solve(&format!("{mesh}PCOMP,1\n,2,.005,0.,,2,.01,45.\n{}", mat2s(30.0)));
        assert_same_modes(&mat2, &expected, card);
    }
}

#[test]
fn mat2_rules() {
    let mesh = plate("CQUAD4", 0.0);
    let bad = matrix_card("MAT2", 2, &[[1e10, 2e10, 0.0], [2e10, 1e10, 0.0], [0.0, 0.0, 1e9]], 1.0);
    assert!(refusal(&format!("{mesh}PSHELL,1,2,.01,2\n{bad}")).contains("negative stiffness"));
    assert!(refusal(&format!("{mesh}PSHELL,1,2,.01,2,,2\n{}", mat2s(0.0))).contains("G13, G23 and G33"));
    assert!(refusal(&format!("{mesh}PSHELL,1,2,.01,2,,3\n,,,1\n{}", mat2s(0.0))).contains("MID4"));
    assert!(refusal(&format!("{mesh}PSHELL,1,9,.01\nMAT9,9,1.\n")).contains("undefined material 9"));
    assert!(refusal(&format!("{mesh}PSHELL,1,2,.01\n{0}{0}", mat2s(0.0))).contains("Duplicate"));

    // Stiffeners smeared along x add stiffness in that direction only: here, to a membrane that bends with a MAT1.
    let smeared = matrix_card("MAT2", 2, &[[1e11, 0.0, 0.0], [0.0; 3], [0.0; 3]], 0.0);
    let plain = "PSHELL,1,1,.01,1,,1\nMAT1,1,7.+10,,.3,2700.\n";
    let on_top: String = mesh.lines().filter(|l| l.starts_with("CQUAD4")).map(|l| {
        let f: Vec<&str> = l.split(',').collect();
        format!("CQUAD4,{},2,{}\n", 100 + f[1].parse::<u32>().unwrap(), f[3..].join(","))
    }).collect();
    let bare = solve(&format!("{mesh}{plain}")).frequencies_hz;
    let stiffened = solve(&format!("{mesh}{on_top}{plain}PSHELL,2,2,.01,2\n{smeared}")).frequencies_hz;
    // First bending along x: D11 grows from E h^3 / 12 (narrow plate) by G11 h^3 / 12.
    let ratio = stiffened[0] / bare[0];
    let expected = (1.0f64 + 1e11 / 7e10).sqrt();
    assert!((ratio / expected - 1.0).abs() < 0.03, "ratio {ratio}, expected about {expected}");
}
