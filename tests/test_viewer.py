"""Result viewer: on-demand data from the Rust core, and the local server."""
from __future__ import annotations

import http.client
import json
import math
import os
import signal
import struct
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.rust_only

_nastran_rs = pytest.importorskip("_nastran_rs")

import nastran_viewer  # noqa: E402

DECKS = Path(__file__).parent / "decks"
NONE = 0xFFFFFFFF
RIGID_OR_MASS = {"CONM2", "RBE2", "RBE3"}
STIFFNESS_TYPES = {
    "CBAR", "CBEAM", "CROD", "CONROD", "CELAS1", "CELAS2", "CBUSH", "CQUAD4", "CTRIA3", "CTETRA", "CPENTA", "CHEXA",
}


def solve(name: str) -> list:
    return _nastran_rs.run_bdf_file(str(DECKS / f"viewer_{name}.bdf"))


@pytest.fixture(scope="module")
def solved() -> dict[str, list]:
    return {name: solve(name) for name in ("lines", "shells", "solids")}


def mesh_of(res) -> dict:
    """Decode `viewer_mesh_bytes` as the page does."""
    buf, info = res.viewer_mesh_bytes(), res.viewer_info()
    magic, version, n, _ = struct.unpack_from("<4I", buf)
    assert (magic, version) == (int.from_bytes(b"NRVW", "little"), 1)
    mesh = {}
    for i in range(n):
        sid, kind, count, offset = struct.unpack_from("<4I", buf, 16 + 16 * i)
        assert offset % 8 == 0
        mesh[info["sections"][sid]] = np.frombuffer(buf, ("<u4", "<f8")[kind], count, offset)
    mesh["type"] = np.array(info["types"])[mesh["elem_type"]]
    mesh["prop"] = [None if p == NONE else tuple(info["properties"][p]) for p in mesh["elem_prop"]]
    return mesh


def element(mesh: dict, eid: int) -> int:
    return int(np.flatnonzero(mesh["elem_ids"] == eid)[0])


def grids_of(mesh: dict, e: int) -> list[int]:
    return mesh["conn_ids"][mesh["conn_offset"][e] : mesh["conn_offset"][e + 1]].tolist()


# --- strain energy -----------------------------------------------------------------------------

def test_strain_energies_sum_to_half_the_generalized_stiffness(solved) -> None:
    active = set()
    for subcases in solved.values():
        for sc in subcases:
            res = sc.result
            mesh, energy = mesh_of(res), res.element_strain_energy()
            assert energy.shape == (len(mesh["elem_ids"]), res.n_modes)
            np.testing.assert_array_equal(res.element_ids, mesh["elem_ids"])
            massless = np.isin(mesh["type"], list(RIGID_OR_MASS))
            np.testing.assert_array_equal(np.isnan(energy), np.repeat(massless[:, None], res.n_modes, 1))
            elastic = ~res.is_rigid_body
            assert elastic.any()
            total = np.nansum(energy, axis=0)[elastic]
            np.testing.assert_allclose(total, res.gen_stiff[elastic] / 2, rtol=1e-9)
            share = np.nan_to_num(energy[:, elastic] / total).max(axis=1)
            active |= set(mesh["type"][share > 1e-6])
    # The sum only tests the types that store energy in some mode.
    assert active == STIFFNESS_TYPES


def test_energy_bytes_are_percentages_and_computed_on_request_only() -> None:
    res = solve("lines")[0].result
    mesh_of(res), res.element_info(1)
    assert not res.strain_energy_ready
    buf = res.strain_energy_bytes(2)
    assert res.strain_energy_ready
    energy = res.element_strain_energy()[:, 2]
    assert struct.unpack_from("<d", buf)[0] == pytest.approx(np.nansum(energy), rel=1e-14)
    percent = np.frombuffer(buf, "<f4", offset=8)
    np.testing.assert_allclose(percent, 100 * energy / np.nansum(energy), rtol=1e-6)
    with pytest.raises(IndexError):
        res.strain_energy_bytes(res.n_modes)


# --- subcases ----------------------------------------------------------------------------------

def test_subcases_share_the_model_but_keep_their_own_k6rot_and_modes(solved) -> None:
    a, b, free = (sc.result for sc in solved["shells"])
    assert [r.n_modes for r in (a, b, free)] == [4, 6, 10]
    assert a.viewer_info()["model_key"] == b.viewer_info()["model_key"] == free.viewer_info()["model_key"]
    assert a.viewer_info()["model_key"] != solved["lines"][0].result.viewer_info()["model_key"]
    # The deck must react to K6ROT, or the energy balance above would not test it.
    assert abs(b.frequencies_hz[1] / a.frequencies_hz[1] - 1) > 0.5
    assert free.is_rigid_body.sum() == 6


# --- elements ----------------------------------------------------------------------------------

def test_every_line_and_marker_belongs_to_its_element(solved) -> None:
    mesh = mesh_of(solved["lines"][0].result)
    gid = mesh["grid_ids"]
    lines: dict[int, list] = {}
    for (a, b), e in zip(gid[mesh["lines"]].reshape(-1, 2).tolist(), mesh["line_elem"]):
        lines.setdefault(int(mesh["elem_ids"][e]), []).append((a, b))
    assert lines == {
        1: [(1, 2)], 2: [(2, 3)], 3: [(3, 4)], 4: [(4, 5)], 5: [(3, 6)], 6: [(4, 7)], 11: [(8, 9)],
        # RBE2: GN to each GM. RBE3: REFGRID to each independent grid.
        20: [(9, 10), (9, 11), (9, 12)],
        21: [(13, 10), (13, 11), (13, 12)],
    }
    markers = {
        int(mesh["elem_ids"][e]): (int(gid[g]), int(k))
        for g, e, k in zip(mesh["marker_grid"], mesh["marker_elem"], mesh["marker_kind"])
    }
    mass, grounded, zero_length = 0, 1, 2
    assert markers == {
        7: (5, zero_length), 9: (5, zero_length), 8: (5, grounded), 10: (8, grounded),
        12: (5, grounded),  # its other end is a scalar point
        30: (13, mass), 31: (5, mass),
    }
    # Springs 13 and 14 only touch scalar points, which have no position.
    drawn = set(lines) | set(markers)
    assert set(mesh["elem_ids"].tolist()) - drawn == {13, 14}


def test_shell_triangles_cover_their_elements(solved) -> None:
    mesh = mesh_of(solved["shells"][0].result)
    corners = mesh["grid_ids"][mesh["tris"]].reshape(-1, 3)
    for e, kind in enumerate(mesh["type"]):
        own = corners[mesh["tri_elem"] == e]
        assert len(own) == {"CQUAD4": 2, "CTRIA3": 1, "CONM2": 0}[kind]
        if len(own):
            assert set(own.ravel().tolist()) == set(grids_of(mesh, e))
            # The outlined edges are exactly the element's sides.
            g = grids_of(mesh, e)
            sides = {frozenset((a, b)) for a, b in zip(g, g[1:] + g[:1])}
            edges = [
                frozenset((int(t[k]), int(t[(k + 1) % 3])))
                for t, flags in zip(own, mesh["tri_edges"][mesh["tri_elem"] == e])
                for k in range(3)
                if flags >> k & 1
            ]
            assert set(edges) == sides and len(edges) == len(sides)
    assert (mesh["tri_neighbor"] == NONE).all()
    assert mesh["prop"][element(mesh, 101)] == ("PSHELL", 11)
    assert mesh["prop"][element(mesh, 103)] == ("PCOMP", 12)
    assert mesh["prop"][element(mesh, 200)] is None


def test_hiding_a_solid_group_leaves_closed_neighbors(solved) -> None:
    """Shown on its own, every group must be a closed surface: each edge used twice."""
    mesh = mesh_of(solved["solids"][0].result)
    tris = mesh["tris"].reshape(-1, 3)
    owner, neighbor = mesh["tri_elem"], mesh["tri_neighbor"]
    pid = np.array([p[1] for p in mesh["prop"]])
    for groups in (pid, mesh["type"]):
        for shown in [{g} for g in set(groups)] + [set(groups) - {g} for g in set(groups)]:
            visible = np.isin(groups, list(shown))
            draw = visible[owner] & ((neighbor == NONE) | ~visible[np.where(neighbor == NONE, 0, neighbor)])
            edges: dict[tuple, int] = {}
            for t in tris[draw].tolist():
                for k in range(3):
                    edge = tuple(sorted((t[k], t[(k + 1) % 3])))
                    edges[edge] = edges.get(edge, 0) + 1
            assert edges and all(n % 2 == 0 for n in edges.values())
    # Hexa-hexa (other PID), hexa-penta (other type) and penta-tetra, in both chains, both sides.
    pairs = {
        (int(mesh["elem_ids"][a]), int(mesh["elem_ids"][b])) for a, b in zip(owner, neighbor) if b != NONE
    }
    expected = {(1, 2), (2, 3), (3, 4), (11, 12), (12, 13), (13, 14)}
    assert pairs == expected | {(b, a) for a, b in expected}


def test_element_info(solved) -> None:
    lines = solved["lines"][0].result
    beam = lines.element_info(3)
    assert (beam["type"], beam["pid"], beam["grids"]) == ("CBEAM", 2, [3, 4])
    assert beam["property"]["title"] == "PBEAM 2" and dict(beam["property"]["values"])["A"] == 1e-3
    assert [m["title"] for m in beam["materials"]] == ["MAT1 2"]
    assert dict(beam["materials"][0]["values"])["E"] == 2e11
    conrod = lines.element_info(6)
    assert (conrod["type"], conrod["pid"], conrod["property"]) == ("CONROD", None, None)
    assert dict(conrod["values"])["A"] == 2e-4 and conrod["materials"][0]["title"] == "MAT1 1"
    assert dict(lines.element_info(8)["values"])["K"] == 2e4
    mass = lines.element_info(30)
    assert mass["pid"] is None and dict(mass["values"])["M"] == 25.0
    assert dict(lines.element_info(20)["values"]) == {"CM": "123456"}
    rbe3 = lines.element_info(21)
    assert rbe3["grids"] == [13, 10, 11, 12]
    assert dict(rbe3["values"]) == {"REFGRID": 13, "REFC": "123456", "WT1": 1.0, "C1": "123"}
    with pytest.raises(KeyError):
        lines.element_info(999)
    ply = dict(solved["shells"][0].result.element_info(103)["property"]["values"])
    assert ply["Total T"] == pytest.approx(0.01) and "45°" in ply["Ply 2"] and "Ply 4" in ply
    # Every element of every deck can be described.
    for subcases in solved.values():
        res = subcases[0].result
        for eid in res.element_ids.tolist():
            json.dumps(res.element_info(eid), allow_nan=False)


# --- grids -------------------------------------------------------------------------------------

def test_grid_coordinates_in_cp_and_basic(solved) -> None:
    mesh = mesh_of(solved["shells"][0].result)
    cp, basic = mesh["grid_xyz_cp"].reshape(-1, 3), mesh["grid_xyz_basic"].reshape(-1, 3)
    assert set(mesh["grid_cp"]) == {3} and set(mesh["grid_cp_kind"]) == {1}
    np.testing.assert_array_equal(cp[mesh["grid_ids"] == 25], [[2.0, 60.0, 2.0]])
    r, theta, z = cp.T
    want = np.column_stack([r * np.cos(np.radians(theta)), r * np.sin(np.radians(theta)), z])
    np.testing.assert_allclose(basic, want, atol=1e-14)

    # Rotated cylindrical system: its axis is basic X and its angle starts at basic Y.
    mesh = mesh_of(solved["lines"][0].result)
    i = int(np.flatnonzero(mesh["grid_ids"] == 11)[0])
    assert mesh["grid_cp"][i] == 7 and mesh["grid_xyz_cp"][3 * i : 3 * i + 3].tolist() == [0.5, 120.0, 5.0]
    a = math.radians(120)
    np.testing.assert_allclose(
        mesh["grid_xyz_basic"][3 * i : 3 * i + 3], [5.0, 0.5 * math.cos(a), 0.5 * math.sin(a)], atol=1e-14
    )
    assert mesh["grid_cp_kind"][0] == mesh["grid_cp"][0] == 0

    mesh = mesh_of(solved["solids"][0].result)
    tips = np.flatnonzero(mesh["grid_cp"] == 9)
    assert len(tips) == 2 and set(mesh["grid_cp_kind"][tips]) == {2}
    basic = mesh["grid_xyz_basic"].reshape(-1, 3)[tips]
    np.testing.assert_allclose(basic, [[2.4, 0.5, 2.0], [2.4, 3.5, 2.0]], atol=1e-9)


def test_existing_mesh_format_is_unchanged(solved) -> None:
    buf = solved["lines"][0].result.mesh_bytes()
    magic, version, n_nodes, n_line, n_tri = struct.unpack_from("<5I", buf)
    assert (magic, version) == (int.from_bytes(b"NRVM", "little"), 1)
    # As before: no rigid elements, and coincident grids still make a (zero-length) line.
    assert (n_nodes, n_line, n_tri) == (13, 2 * 9, 0)


# --- server ------------------------------------------------------------------------------------

def get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.headers, r.read()


def test_server_routes() -> None:
    subcases = solve("shells")
    with nastran_viewer.show(subcases, block=False, open_browser=False) as viewer:
        base = viewer.url
        assert base.startswith("http://127.0.0.1:")
        page = get(base)[2].decode()
        assert "importmap" in page and "http://" not in page and "https://" not in page
        for name in ("app.js", "scene.js", "data.js", "capture.js", "gif.js", "style.css", "vendor/three.module.min.js", "vendor/OrbitControls.js"):
            assert get(base + name)[0] == 200
        info = json.loads(get(base + "api/info")[2])["subcases"]
        assert [s["id"] for s in info] == [1, 2, 3] and [s["mesh"] for s in info] == [0, 0, 0]
        assert [len(s["frequencies"]) for s in info] == [4, 6, 10]
        assert sum(info[2]["rigid"]) == 6
        res = subcases[1].result
        assert get(base + "api/1/mesh")[2] == res.viewer_mesh_bytes()
        assert get(base + "api/1/mode/5")[2] == res.mode_bytes(5)
        assert json.loads(get(base + "api/1/element/103")[2])["type"] == "CQUAD4"
        # Looking at an element never computes energies; asking for them does.
        assert get(base + "api/1/energy/0")[0] == 204 and not res.strain_energy_ready
        assert get(base + "api/1/energy/0?compute")[2] == res.strain_energy_bytes(0)
        assert get(base + "api/1/energy/1")[0] == 200
        assert not subcases[0].result.strain_energy_ready
        for bad in ("api/9/mesh", "api/0/mode/4", "api/0/mode", "api/0/element/999", "api/0/element/99999999999",
                    "nope", "../pyproject.toml", "_server.py", "%2e%2e/_server.py"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(base + bad)
            assert e.value.code == 404, bad
        c = http.client.HTTPConnection("127.0.0.1", int(base.rsplit(":", 1)[1][:-1]))
        c.request("GET", "/api/info", headers={"Host": "evil.example"})
        assert c.getresponse().status == 403
        c.close()
    viewer.close()  # closing twice is fine
    with pytest.raises(urllib.error.URLError):
        get(base)


def test_show_accepts_results_and_rejects_the_rest(solved) -> None:
    with nastran_viewer.show(solved["lines"][0].result, block=False, open_browser=False) as viewer:
        assert len(json.loads(get(viewer.url + "api/info")[2])["subcases"]) == 1
    for bad in (None, "wing.bdf", [1], [solved["lines"][0].result]):
        with pytest.raises(TypeError, match="show\\(\\) takes"):
            nastran_viewer.show(bad, block=False, open_browser=False)
    with pytest.raises(ValueError, match="no subcases"):
        nastran_viewer.show([], block=False, open_browser=False)


@pytest.mark.skipif(os.name == "nt", reason="SIGINT cannot be sent to one process on Windows")
def test_show_blocks_until_ctrl_c() -> None:
    code = (
        # A background job starts with SIGINT ignored; restore what a terminal gives.
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler);"
        "import _nastran_rs, nastran_viewer;"
        f"nastran_viewer.show(_nastran_rs.run_bdf_file({str(DECKS / 'viewer_lines.bdf')!r}), open_browser=False);"
        "print('returned')"
    )
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=DECKS.parents[1])
    try:
        url = p.stdout.readline().split()[3]
        assert get(url)[0] == 200 and p.poll() is None
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=20)
    finally:
        p.kill()
    assert p.returncode == 0 and out.strip() == "returned"


# --- sweeps -------------------------------------------------------------------------------------

@pytest.fixture
def sweep_folder(tmp_path: Path) -> tuple[Path, object]:
    """A folder as `material-sweep --out` writes it, for 2 x 2 points that all have the same modes."""
    res = solve("shells")[0].result
    info, n = res.viewer_info(), res.n_modes
    shapes = np.stack([np.frombuffer(res.mode_bytes(m), "<f4") for m in range(n)])
    # A basis that is not the modes themselves.
    mix = np.eye(n) + 0.5 * np.eye(n, k=1)
    (np.linalg.inv(mix) @ shapes).astype("<f4").tofile(tmp_path / "basis.f32")
    np.stack([mix * (p + 1) for p in range(4)]).astype("<f8").tofile(tmp_path / "coefficients.f64")
    (tmp_path / "mesh.bin").write_bytes(res.viewer_mesh_bytes())
    point = {
        "full": True, "certified": True, "frequencies": res.frequencies_hz.tolist(), "rigid": [False] * n,
        "error": [0.0] * n, "track": list(range(n)), "mac_e": [1.0] * n, "mac_g": [None] * n,
    }
    (tmp_path / "sweep.json").write_text(json.dumps({
        "version": 1, "title": "T", "deck": "d.bdf", "mid": 1, "n_basis": n, "n_modes": n, "types": info["types"],
        "sections": info["sections"], "properties": info["properties"], "scales": [0.5, 2.0], "points": [point] * 4,
    }))
    return tmp_path, res


def test_sweep_is_served_like_subcases_with_shapes_put_together_from_the_basis(sweep_folder) -> None:
    folder, res = sweep_folder
    with nastran_viewer.show_sweep(folder, block=False, open_browser=False) as viewer:
        info = json.loads(get(viewer.url + "api/info")[2])
        assert [s["id"] for s in info["subcases"]] == ["E0.5-G0.5", "E0.5-G2", "E2-G0.5", "E2-G2"]
        assert {s["mesh"] for s in info["subcases"]} == {0}
        assert info["sweep"]["scales"] == [0.5, 2.0] and len(info["sweep"]["points"]) == 4
        assert get(viewer.url + "api/0/mesh")[2] == res.viewer_mesh_bytes()
        got = np.frombuffer(get(viewer.url + "api/2/mode/1")[2], "<f4")
        want = 3 * np.frombuffer(res.mode_bytes(1), "<f4")
        np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())
        assert get(viewer.url + "api/2/energy/1")[0] == 204
        assert get(viewer.url + "sweep.js")[0] == 200
        with pytest.raises(urllib.error.HTTPError):
            get(viewer.url + "api/4/mode/0")


def test_a_folder_without_a_sweep_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="material-sweep --out"):
        nastran_viewer.show_sweep(tmp_path, block=False, open_browser=False)


def test_a_normal_result_has_no_sweep(solved) -> None:
    with nastran_viewer.show(solved["lines"][0].result, block=False, open_browser=False) as viewer:
        assert json.loads(get(viewer.url + "api/info")[2])["sweep"] is None
