"""Result viewer: on-demand data from the Rust core, and the local server."""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.rust_only

coleus = pytest.importorskip("coleus")

from coleus._progress import Progress  # noqa: E402


DECKS = Path(__file__).parent / "decks"
NONE = 0xFFFFFFFF
RIGID_OR_MASS = {"CONM2", "RBE2", "RBE3", "RBAR"}
STIFFNESS_TYPES = {
    "CBAR", "CBEAM", "CROD", "CONROD", "CELAS1", "CELAS2", "CBUSH", "CQUAD4", "CTRIA3", "CTETRA", "CPENTA", "CHEXA",
}


def solve(name: str) -> list:
    return coleus.run_bdf_file(str(DECKS / f"viewer_{name}.bdf"))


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
        22: [(9, 14)],
    }
    markers = {
        int(mesh["elem_ids"][e]): (int(gid[g]), int(k))
        for g, e, k in zip(mesh["marker_grid"], mesh["marker_elem"], mesh["marker_kind"])
    }
    mass, grounded, zero_length = 0, 1, 2
    assert markers == {
        7: (5, zero_length), 9: (5, zero_length), 8: (5, grounded), 10: (8, grounded),
        12: (5, grounded),  # its other end is a scalar point
        30: (13, mass), 31: (5, mass), 32: (14, mass),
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


def test_elements_that_share_an_id() -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text().replace("ENDDATA", "CONM2,101,13,,5.\nRBE2,101,13,123,12\nENDDATA")
    model = coleus.read_bdf_str(deck)
    assert [model.element_info(101, card=c)["type"] for c in (None, "CONM2", "RBE2")] == ["CQUAD4", "CONM2", "RBE2"]
    with pytest.raises(KeyError, match="CBAR"):
        model.element_info(101, card="CBAR")
    heavier = {"cards": {"CONM2 101": {"M": 7.0}}}
    assert dict(model.element_info(101, heavier, card="CONM2")["values"])["M"] == 7.0
    with coleus.viewer.show(model, block=False, open_browser=False) as viewer:
        api = viewer.url + "api/0/element/101"
        assert json.loads(get(api)[2])["type"] == "CQUAD4"
        assert json.loads(get(api + "?card=CONM2&revision=0,0")[2])["type"] == "CONM2"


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
    assert (n_nodes, n_line, n_tri) == (14, 2 * 9, 0)


# --- server ------------------------------------------------------------------------------------

def test_mass_percent_does_not_depend_on_wtmass() -> None:
    from coleus.viewer._server import _mass_percent

    deck = (DECKS / "viewer_shells.bdf").read_text()
    assert "WTMASS" not in deck
    scaled = deck.replace("BEGIN BULK", "BEGIN BULK\nPARAM,WTMASS,.00259", 1)
    plain, other = (coleus.run_bdf_str(d)[0].result for d in (deck, scaled))
    assert (plain.wtmass, other.wtmass) == (1.0, 0.00259)
    assert np.allclose(_mass_percent(plain), _mass_percent(other), atol=1e-5)
    assert np.max(_mass_percent(plain)) > 1


def test_mass_percent_without_inertia() -> None:
    from types import SimpleNamespace

    from coleus.viewer._server import _mass_percent

    m0 = np.diag([2.0, 2.0, 2.0, 1e-17, 8.0, 8.0])
    row = _mass_percent(SimpleNamespace(wtmass=0.5, gpwg_m0=m0, effective_mass=np.array([[1, 0.5, 0, 0, 1, 4.0]])))
    assert row == [[100, 50, 0, None, 25, 100]]


def test_checks() -> None:
    with coleus.viewer.show(solve("checks")[0].result, block=False, open_browser=False) as viewer:
        checks = json.loads(get(viewer.url + "api/0/checks")[2])
    # Grids 50 (with a mass) and 51 are not connected to anything.
    assert checks["autospc"] == [["123456", [50, 51]]]
    assert checks["autospc_fixed"] and checks["modes_verified"]
    assert len(checks["warnings"]) == 2  # AUTOSPC's are not repeated
    assert "FOOBAR" in checks["warnings"][0] and "NOSUCH" in checks["warnings"][1]
    assert (checks["mass"], checks["wtmass"]) == (pytest.approx(57.0), 0.5)
    assert checks["cg"] == pytest.approx([58.5 / 57, 0.5, 1.8 / 57])


def test_inertia(solved) -> None:
    from coleus.viewer._server import _inertia

    # Two different reference points, neither at the center of gravity, give the same tensor.
    deck = (DECKS / "viewer_shells.bdf").read_text()
    moved = coleus.run_bdf_str(deck.replace("BEGIN BULK", "BEGIN BULK\nPARAM,GRDPNT,7", 1))[0].result
    shells = solved["shells"][0].result
    assert not np.allclose(moved.gpwg_m0, shells.gpwg_m0)
    assert np.allclose(_inertia(moved), _inertia(shells), rtol=1e-9, atol=1e-6)
    for subcases in solved.values():
        res = subcases[0].result
        principal = np.linalg.eigvalsh(_inertia(res))
        assert np.allclose(principal, res.gpwg_principal_inertias, atol=1e-6 * principal.max())
    # Two masses of 2 and 3 at a distance of (1, 2, 0): products of inertia are negative.
    m, d = 2 * 3 / 5, np.array([1.0, 2.0, 0.0])
    want = m * (d @ d * np.eye(3) - np.outer(d, d))
    assert want[0, 1] < 0
    masses = "\n".join(["GRID,1,,1.,1.,1.", "GRID,2,,2.,3.,1.", "CONM2,3,1,,2.", "CONM2,4,2,,3.",
                        "PBAR,1,1,1.-4,1.-8,1.-8,1.-8", "MAT1,1,1.+9,,.3", "CBAR,5,1,1,2,0.,0.,1.", "EIGRL,1,,,1", "SPC1,1,123456,1"])
    two = coleus.run_bdf_str(f"SOL 103\nCEND\nMETHOD = 1\nSPC = 1\nBEGIN BULK\n{masses}\nENDDATA\n")[0].result
    assert np.allclose(_inertia(two), want)


def test_checks_group_autospc_and_keep_other_warnings() -> None:
    from types import SimpleNamespace

    from coleus.viewer._server import _checks

    fixed = "USER WARNING (GPSP/AUTOSPC): Free (f-set) DOF G1:R1 (ratio 0.00e0 < EPZERO=1.0e-8) was auto-constrained into s-set."
    res = SimpleNamespace(
        warnings=[fixed, fixed + " [SKEWED SINGULARITY]", "USER WARNING (MCE1): RBE2 5 ties 900 grids."],
        autospc_dofs=[(1, 4, 0.0), (1, 5, 0.0), (2, 4, 0.0), (2, 5, 0.0), (3, 1, 0.0), (900, 1, 0.0)],
        grid_ids=np.array([1, 2, 3], dtype=np.uint32), gpwg_m0=np.eye(6), total_mass_input_units=1.0, wtmass=1.0,
        gpwg_cg=np.zeros(3), sturm_status="UNCERTIFIED",
    )
    checks = _checks(res)
    assert checks["autospc"] == [("", [900]), ("1", [3]), ("45", [1, 2])]
    assert checks["warnings"] == [fixed.split(": ", 1)[1] + " [SKEWED SINGULARITY]", "RBE2 5 ties 900 grids."]
    assert not checks["modes_verified"]


def test_model_only_matches_the_solved_model(solved) -> None:
    for name, subcases in solved.items():
        res, model = subcases[0].result, coleus.read_bdf_file(DECKS / f"viewer_{name}.bdf")
        assert model.viewer_mesh_bytes() == res.viewer_mesh_bytes()
        eid = int(res.element_ids[0])
        assert model.element_info(eid) == res.element_info(eid)
        checks = model.checks()
        assert checks["mass"] == pytest.approx(res.total_mass_input_units, rel=1e-12)
        assert np.allclose(checks["cg"], res.gpwg_cg)
        assert np.allclose(np.linalg.eigvalsh(checks["inertia"]), res.gpwg_principal_inertias, rtol=1e-6, atol=1e-6)


# A static deck that could not be solved: no such SPC set, material 9, GRID 99 or PSHELL 8.
UNFINISHED = """SOL 101
CEND
TITLE = Unfinished
SPC = 77
LOAD = 5
TEMPERATURE(LOAD) = 4
SUBCASE 1
  TITLE = Not this one
BEGIN BULK
PARAM,POST,-1
PARAM,WTMASS,.5
EIGRL,1,,,4
EIGRL,2,,,4
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
MAT1,1,7.+10,,.33,2700.
PSHELL,1,1,.01,1
PSHELL,2,9,.01,9
CQUAD4,1,1,1,2,3,4
CQUAD4,2,2,1,2,3,4
CTRIA3,3,1,1,2,99
CTRIA3,4,8,1,2,3
CQUAD8,5,1,1,2,3,4
CONM2,6,5,,3.
FORCE,5,3,,1.,0.,0.,1.
FORCE,5,4,,1.,0.,0.,1.
ENDDATA
"""


def test_model_only_of_an_unfinished_deck() -> None:
    model = coleus.read_bdf_str(UNFINISHED)
    assert (model.title, model.wtmass) == ("Unfinished", 0.5)
    assert model.skipped_cards == [("CQUAD8", 1), ("FORCE", 2)]
    mesh = mesh_of(model)
    assert mesh["elem_ids"].tolist() == [1, 2, 3, 4, 6]
    assert set(mesh["elem_ids"][mesh["tri_elem"]]) == {1, 2, 4}  # not the one without its grid
    with coleus.viewer.show(model, block=False, open_browser=False) as viewer:
        info = json.loads(get(viewer.url + "api/info")[2])["subcases"]
        assert [(s["title"], s["solved"], s["frequencies"]) for s in info] == [("Unfinished", False, [])]
        checks = json.loads(get(viewer.url + "api/0/checks")[2])
        for missing in ("api/0/mode/0", "api/0/energy/0?compute"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(viewer.url + missing)
            assert e.value.code == 404
    assert checks["mass"] == pytest.approx(30.0)  # of the elements that are complete
    assert checks["unconnected"] == [5] and checks["skipped"] == [["FORCE", 2]]
    for part, warning in zip(("CQUAD8: 1 not shown", "CTRIA3 3 references undefined GRID 99", "undefined material 9", "PSHELL/PCOMP 8"), checks["warnings"], strict=True):
        assert part in warning and "FATAL" not in warning


def post(url: str, body: object = None, **headers: str) -> tuple[int, dict]:
    host = url.split("/")[2]
    c = http.client.HTTPConnection(host)
    data = None if body is None else json.dumps(body)
    c.request("POST", "/" + url.split("/", 3)[3], data, {"Origin": f"http://{host}", **headers})
    r = c.getresponse()
    out = r.status, json.loads(r.read())
    c.close()
    return out


def wait_for_solve(url: str) -> dict:
    for _ in range(600):
        status = json.loads(get(url + "api/solve")[2])
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("still solving")


def test_solve_from_the_page(solved) -> None:
    with coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False) as viewer:
        assert json.loads(get(viewer.url + "api/solve")[2]) == {"state": "idle"}
        # No other site can start it.
        assert post(viewer.url + "api/solve", Origin="http://evil.example")[0] == 403
        assert post(viewer.url + "api/solve", Host="evil.example")[0] == 403
        assert post(viewer.url + "api/nope")[0] == 404
        assert json.loads(get(viewer.url + "api/solve")[2]) == {"state": "idle"}
        assert post(viewer.url + "api/solve")[0] == 200
        assert wait_for_solve(viewer.url) == {"state": "done"}
        info = json.loads(get(viewer.url + "api/info")[2])["subcases"]
        assert [s["id"] for s in info] == [1, 2, 3] and all(s["solved"] for s in info)
        for s, sc in zip(info, solved["shells"], strict=True):
            assert np.allclose(s["frequencies"], sc.result.frequencies_hz, rtol=1e-9, atol=1e-3)
        assert post(viewer.url + "api/solve")[1] == {"state": "done"}  # not again


def test_progress_has_the_stages_and_their_times() -> None:
    now = 0.0
    progress = Progress(3, clock=lambda: now)

    def at(time: float, step: int, phase: str = "", detail: str = "") -> tuple:
        nonlocal now
        now = time
        progress(step, phase, detail, 0.5)
        s = progress.state()
        return s["subcase"], s["stage"], s["seconds"]

    assert at(0, 1) == (1, 0, [0, None, None, None])
    assert at(2, 4) == (1, 0, [2, None, None, None])
    assert at(3, 0, "SUBCASE") == (1, 1, [3, 0, None, None])
    assert at(4, 8) == (1, 2, [3, 1, 0, None])
    assert at(9, 8, "READ", "4 of 9 modes found") == (1, 2, [3, 1, 5, None])
    now = 10.0  # the clock goes on between two reports
    assert progress.state()["seconds"] == [3, 1, 6, None] and progress.state()["elapsed"] == 10
    assert at(11, 9) == (1, 3, [3, 1, 7, 0])
    # The second subcase has the same matrices, the third needs its own.
    assert at(12, 0, "SUBCASE") == (2, 1, [3, 0, None, None])
    assert at(13, 12) == (2, 3, [3, 1, None, 0])
    assert at(14, 1) == (3, 0, [0, None, None, None])
    assert at(15, 0, "SUBCASE") == (3, 1, [1, 0, None, None])


def test_solve_status_says_where_the_solve_is() -> None:
    model = coleus.read_bdf_file(str(DECKS / "viewer_shells.bdf"))
    with coleus.viewer.show(model, block=False, open_browser=False) as viewer:
        first = post(viewer.url + "api/solve")[1]
        assert first["state"] in ("running", "done")
        if first["state"] == "running":
            assert first["subcases"] == 3 and first["stage"] in range(4) and 0 <= first["fraction"] <= 1
        assert wait_for_solve(viewer.url) == {"state": "done"}


def test_solve_reports_errors_and_keeps_the_model() -> None:
    with coleus.viewer.show(coleus.read_bdf_str(UNFINISHED), block=False, open_browser=False) as viewer:
        post(viewer.url + "api/solve")
        status = wait_for_solve(viewer.url)
        assert status["state"] == "failed" and "FATAL" not in status["error"] and status["error"]
        assert not json.loads(get(viewer.url + "api/info")[2])["subcases"][0]["solved"]


def test_model_solve_without_eigrl_and_cancelled() -> None:
    deck = (DECKS / "viewer_solids.bdf").read_text()
    deck = "\n".join(line for line in deck.splitlines() if not line.startswith(("EIGRL", "METHOD")))
    model = coleus.read_bdf_str(deck)
    result = model.solve()[0].result
    assert result.n_modes == 10 and any("No EIGRL" in w for w in result.warnings)
    token = coleus.CancellationToken()
    token.cancel()
    with pytest.raises(coleus.SolveCancelled):
        model.solve(cancel_token=token)


def test_model_settings() -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_shells.bdf")
    assert model.setup_error is None
    deck = model.settings
    assert len(set(deck["k6rot"])) > 1  # one value per subcase
    assert all(len(v) == 3 for v in deck.values())
    plain = model.solve()
    again = model.solve({"title": "Other", "modes": 3, "k6rot": 0.0, "wtmass": 4.0, "coupmass": True})
    assert all(sc.result.n_modes == 3 and sc.result.title.startswith("Other") for sc in again)
    assert all(sc.result.wtmass == 4.0 for sc in again)
    assert model.settings == deck  # the deck keeps its values
    assert [sc.result.n_modes for sc in model.solve()] == [sc.result.n_modes for sc in plain]
    # Only the mass factor changed: frequencies go with 1 / sqrt(WTMASS).
    factor = deck["wtmass"][0]
    heavy = model.solve({"wtmass": 4 * factor})[0].result.frequencies_hz
    f = plain[0].result.frequencies_hz
    n = min(len(f), len(heavy))
    assert np.allclose(heavy[:n], f[:n] / 2, rtol=1e-6, atol=1e-2)
    for bad in (
        {"modes": 0}, {"modes": 2.5}, {"modes": None, "v2": None}, {"v1": 9.0, "v2": 1.0}, {"wtmass": 0.0},
        {"wtmass": math.nan}, {"k6rot": -1.0}, {"grdpnt": 999999}, {"autospc": "yes"}, {"nope": 1},
    ):
        with pytest.raises(ValueError):
            model.validate(bad)


def test_settings_and_solving_again(tmp_path) -> None:
    path = tmp_path / "deck.bdf"
    path.write_text((DECKS / "viewer_solids.bdf").read_text())
    with coleus.viewer.show(path, block=False, open_browser=False) as viewer:
        def info() -> dict:
            return json.loads(get(viewer.url + "api/info")[2])

        deck = info()["model"]["deck"]
        assert post(viewer.url + "api/settings", {"modes": 2}, Origin="http://evil.example")[0] == 403
        status, answer = post(viewer.url + "api/settings", {"modes": 2, "wtmass": deck["wtmass"][0]})
        assert status == 200 and answer["model"]["settings"] == {"modes": 2}  # the other is as in the deck
        assert not answer["model"]["stale"]  # nothing solved yet
        status, answer = post(viewer.url + "api/settings", {"modes": -1})
        assert status == 400 and "modes" in answer["error"]
        assert info()["model"]["settings"] == {"modes": 2}
        for body in ([1], None):
            assert post(viewer.url + "api/settings", body)[0] == 400

        path.write_text("broken")  # solving does not read the file
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        assert len(info()["subcases"][0]["frequencies"]) == 2 and not info()["model"]["stale"]

        assert post(viewer.url + "api/settings", {"modes": 4})[1]["model"]["stale"]
        assert len(info()["subcases"][0]["frequencies"]) == 2  # until solved again
        post(viewer.url + "api/solve")
        wait_for_solve(viewer.url)
        assert len(info()["subcases"][0]["frequencies"]) == 4 and not info()["model"]["stale"]

        assert post(viewer.url + "api/reload")[0] == 400
        assert info()["subcases"][0]["solved"]  # kept, as the file cannot be read
        path.write_text("GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nCONM2,1,1,,2.\n")
        status, answer = post(viewer.url + "api/reload")
        assert status == 200 and not answer["subcases"][0]["solved"] and answer["model"]["settings"] == {}


def test_results_can_be_solved_again() -> None:
    results = coleus.run_bdf_file(str(DECKS / "viewer_shells.bdf"), dense_threshold=0)
    some = [r.result for r in results[1:]]
    model = coleus.model_of_results(some)
    everything = coleus.read_bdf_file(DECKS / "viewer_shells.bdf").settings
    assert model.settings == {k: v[1:] for k, v in everything.items()}
    again = model.solve()
    assert [r.subcase_id for r in again] == [r.subcase_id for r in results[1:]]
    for a, b in zip(again, some, strict=True):
        assert np.allclose(a.result.frequencies_hz, b.frequencies_hz, rtol=1e-6, atol=1e-2)
        # The option is kept: a deck this small is otherwise solved with the dense solver.
        assert a.result.solver_used == b.solver_used
    assert again[0].result.solver_used != solve("shells")[1].result.solver_used
    other = solve("shells")[0].result
    with pytest.raises(ValueError, match="different runs"):
        coleus.model_of_results([some[0], other])


def test_results_of_a_python_model_can_be_solved_again() -> None:
    import sol103_beam as s
    from tests._helpers import make_beam

    beam = make_beam(
        n_elem=6, L=1.2, b=0.04, h=0.02, coupmass=-1,
        conm2s=[s.Conm2(201, 4, 3.0, offset=(0.04, 0.02, 0.01), Ixx=0.01, Iyy=0.02, Izz=0.03)],
        spcs=[(1, (1, 2, 3, 4, 5, 6))], mpcs=[s.MPCEquation(terms=[(7, 2, 1.0), (6, 2, -1.0)])],
        eigrl=s.EigrlCard(nd=6),
    )
    result = coleus.run_sol103(beam)
    again = coleus.model_of_results([result]).solve()
    assert len(again) == 1 and again[0].result.title == result.title
    assert np.allclose(again[0].result.frequencies_hz, result.frequencies_hz, rtol=1e-9)


def test_settings_for_results_from_python() -> None:
    results = solve("solids")
    before = results[0].result.frequencies_hz.copy()
    with coleus.viewer.show(results, block=False, open_browser=False) as viewer:
        def info() -> dict:
            return json.loads(get(viewer.url + "api/info")[2])

        model = info()["model"]
        assert model["deck"] and not (model["stale"] or model["can_reload"] or model["error"])
        assert post(viewer.url + "api/solve")[1] == {"state": "idle"}  # they are up to date
        assert post(viewer.url + "api/settings", {"modes": 3})[1]["model"]["stale"]
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        assert len(info()["subcases"][0]["frequencies"]) == 3 and not info()["model"]["stale"]
        assert post(viewer.url + "api/settings", {})[1]["model"]["stale"]
        post(viewer.url + "api/solve")
        wait_for_solve(viewer.url)
        assert np.allclose(info()["subcases"][0]["frequencies"], before, rtol=1e-9, atol=1e-3)
    assert np.array_equal(results[0].result.frequencies_hz, before)

    mixed = [results[0], solve("shells")[0]]
    with coleus.viewer.show(mixed, block=False, open_browser=False) as viewer:
        model = json.loads(get(viewer.url + "api/info")[2])["model"]
        assert "different runs" in model["error"] and not model["deck"]
        assert post(viewer.url + "api/settings", {"modes": 3})[0] == 400
        assert post(viewer.url + "api/solve")[1] == {"state": "idle"}


@pytest.mark.parametrize(
    ("name", "old", "new", "cards"),
    [
        ("shells", "PSHELL,11,1,.01,1", "PSHELL,11,1,.02,1", {"PSHELL 11": {"T": 0.02}}),
        ("shells", "MAT8,2,1.35+11", "MAT8,2,2.+11", {"MAT8 2": {"E1": 2e11}}),
        ("shells", "PCOMP,12,,", "PCOMP,12,-.01,", {"PCOMP 12": {"Z0": -0.01}}),
        ("solids", "MAT1,2,2.+11,,.3,7850.", "MAT1,2,1.+11,,.2,5000.", {"MAT1 2": {"E": 1e11, "NU": 0.2, "RHO": 5e3}}),
        ("lines", "PBAR,1,1,1.-3,2.-7", "PBAR,1,1,2.-3,4.-7", {"PBAR 1": {"A": 2e-3, "I1": 4e-7}}),
        ("lines", "PBEAM,2,2,1.-3", "PBEAM,2,2,3.-3", {"PBEAM 2": {"A": 3e-3}}),
        ("lines", "PROD,3,2,1.-4", "PROD,3,2,3.-4", {"PROD 3": {"A": 3e-4}}),
        ("lines", "PELAS,4,3.+5", "PELAS,4,6.+5", {"PELAS 4": {"K": 6e5}}),
        ("lines", "PBUSH,5,K,1.+6", "PBUSH,5,K,2.+6", {"PBUSH 5": {"K1": 2e6}}),
        ("lines", "MAT1,1,7.+10,,.33", "MAT1,1,7.+10,3.+10,.33", {"MAT1 1": {"G": 3e10}}),
        ("lines", "PBAR,1,1,", "PBAR,1,2,", {"PBAR 1": {"MID": 2}}),
        ("lines", "PBEAM,2,2,", "PBEAM,2,1,", {"PBEAM 2": {"MID": 1}}),
        ("lines", "PROD,3,2,", "PROD,3,1,", {"PROD 3": {"MID": 1}}),
        ("solids", "PSOLID,1,1", "PSOLID,1,2", {"PSOLID 1": {"MID": 2}}),
        ("shells", "PSHELL,11,1,.01,1,,1", "PSHELL,11,2,.01,2,,2", {"PSHELL 11": {"MID1": 2, "MID2": 2, "MID3": 2}}),
        ("shells", "PSHELL,11,1,.01,1,,1", "PSHELL,11,1,.01,1", {"PSHELL 11": {"MID3": None}}),
        ("shells", "CQUAD4,103,12,3,4,9,8", "CQUAD4,103,12,3,4,9,8,30.,.02", {"CQUAD4 103": {"THETA": 30, "ZOFFS": 0.02}}),
        ("shells", "CQUAD4,101,11,1,2,7,6", "CQUAD4,101,11,1,2,7,6,,,\n,,,.02,.02,.02,.02", {"CQUAD4 101": dict.fromkeys(("T1", "T2", "T3", "T4"), 0.02)}),
        ("shells", "CTRIA3,116,12,19,20,25", "CTRIA3,116,12,19,20,25,45.", {"CTRIA3 116": {"THETA": 45}}),
        ("lines", "CBAR,2,1,2,3,0.,1.,0.", "CBAR,2,1,2,3,0.,0.,1.,,\n,5,56,0.,.1,0.,0.,.1,0.", {"CBAR 2": {"X2": 0, "X3": 1, "PA": 5, "PB": 56, "W2A": 0.1, "W2B": 0.1}}),
        ("lines", "CBEAM,4,2,4,5,0.,1.,0.", "CBEAM,4,2,4,5,0.,1.,0.,,\n,,45,0.,0.,.1", {"CBEAM 4": {"PB": 45, "W3A": 0.1}}),
        ("lines", "CONROD,6,4,7,1,2.-4", "CONROD,6,4,7,2,4.-4", {"CONROD 6": {"MID": 2, "A": 4e-4}}),
        ("lines", "CELAS2,8,2.+4", "CELAS2,8,9.+4", {"CELAS2 8": {"K": 9e4}}),
        ("lines", "CBUSH,11,5,8,9,0.,1.,0.", "CBUSH,11,5,8,9,0.,1.,0.,,\n,.1", {"CBUSH 11": {"S": 0.1}}),
        ("lines", "CONM2,30,13,,25.,.1,", "CONM2,30,13,,50.,.3,", {"CONM2 30": {"M": 50, "X1": 0.3}}),
        ("lines", "RBE2,20,9,123456,", "RBE2,20,9,23456,", {"RBE2 20": {"CM": 23456}}),
        ("lines", "RBE3,21,,13,123456,", "RBE3,21,,13,123,", {"RBE3 21": {"REFC": 123}}),
        ("lines", "RBAR,22,9,14,123456", "RBAR,22,9,14,123456,,,12356", {"RBAR 22": {"CMB": 12356}}),
    ],
)
def test_changed_values_are_like_editing_the_file(name, old, new, cards) -> None:
    deck = (DECKS / f"viewer_{name}.bdf").read_text()
    assert deck.count(old) == 1
    model = coleus.read_bdf_str(deck)
    file = coleus.read_bdf_str(deck.replace(old, new))
    changed = {"cards": cards}
    for title in cards:
        assert model.card_values(title, changed) == file.card_values(title) != model.card_values(title)
    before, after, expected = (m.solve(*s)[0].result for m, s in ((model, ()), (model, (changed,)), (file, ())))
    assert np.allclose(after.frequencies_hz, expected.frequencies_hz, rtol=1e-9, atol=1e-3)
    assert not np.allclose(after.frequencies_hz, before.frequencies_hz, rtol=1e-6, atol=1e-3)
    assert model.checks(changed)["mass"] == pytest.approx(file.checks()["mass"])
    eid = int(mesh_of(model)["elem_ids"][0])
    assert model.element_info(eid, changed) == file.element_info(eid)
    assert after.element_info(eid) == file.element_info(eid)


def test_every_value_of_every_card_can_be_set() -> None:
    for name in ("lines", "shells", "solids"):
        model = coleus.read_bdf_file(DECKS / f"viewer_{name}.bdf")
        info, elements = model.viewer_info(), mesh_of(model)
        titles = [f"{info['types'][t]} {i}" for t, i in zip(elements["elem_type"], elements["elem_ids"], strict=True)]
        titles += [f"{card} {pid}" for card, pid in info["properties"]] + model.materials()
        for title in titles:
            for field, old, _, can_be_blank, kind in model.card_values(title):
                new = {"MAT1": 1, "MAT1 or MAT9": 1, "MAT1 or MAT2 or MAT8": 1, "digits": 5, "number": 0.25}.get(kind, old)
                changed = {v[0]: v[1] for v in model.card_values(title, {"cards": {title: {field: new}}})}
                assert changed == {v[0]: v[1] for v in model.card_values(title)} | {field: new}, (title, field)
                if can_be_blank and field != "MID1":
                    model.validate({"cards": {title: {field: None}}})


def test_card_values() -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_shells.bdf")
    assert model.cards_of("PCOMP 12") == ["PCOMP 12", "MAT8 2"]
    assert model.users_of(1) == ["PSHELL 11"]
    assert model.properties() == ["PSHELL 11", "PCOMP 12"]
    assert model.materials() == ["MAT1 1", "MAT8 2"]
    assert coleus.read_bdf_file(DECKS / "viewer_lines.bdf").users_of(1) == ["CONROD 6", "PBAR 1"]
    g = 7e10 / 2.66
    assert model.card_values("MAT1 1")[1] == ("G", None, pytest.approx(g), True, "number")
    to_mat8 = {"cards": {"PSHELL 11": {"MID1": 2}}}
    assert model.cards_of("PSHELL 11", to_mat8) == ["PSHELL 11", "MAT1 1", "MAT8 2"]
    assert model.users_of(2, to_mat8) == ["PCOMP 12", "PSHELL 11"]
    # A blank G follows E, and can be set and made blank again.
    assert model.card_values("MAT1 1", {"cards": {"MAT1 1": {"E": 14e10}}})[1][2] == pytest.approx(2 * g)
    assert model.card_values("MAT1 1", {"cards": {"MAT1 1": {"G": 1e10}}})[1][1] == 1e10
    assert model.card_values("MAT1 1", {"cards": {"MAT1 1": {"G": None}}}) == model.card_values("MAT1 1")
    for cards in (
        {"MAT1 1": {"E": 0.0}}, {"MAT1 1": {"E": None}}, {"MAT1 1": {"NU": 0.6}}, {"MAT1 1": {"RHO": -1.0}},
        {"MAT1 1": {"E": math.inf}}, {"MAT1 1": {"E": "much"}}, {"MAT1 1": {"MID": 3.0}}, {"PSHELL 11": {"MID1": 99}}, {"PSHELL 11": {"MID1": None, "MID2": None}},
        {"PCOMP 12": {"Ply 1 MID": None}}, {"PCOMP 12": {"Ply 1 MID": 1.5}}, {"CQUAD4 999": {"ZOFFS": 1.0}}, {"CTRIA3 101": {"ZOFFS": 1.0}}, {"MAT1 99": {"E": 1.0}},
        {"PSHELL 11": {"T": 0.0}}, {"PSHELL": {"T": 1.0}}, {"NOPE 1": {"T": 1.0}},
    ):
        with pytest.raises(ValueError):
            model.validate({"cards": cards})
    with pytest.raises(KeyError):
        model.cards_of("PSHELL 99")


@pytest.mark.parametrize(
    ("name", "element", "old", "new", "added", "cards"),
    [
        ("lines", "CBAR 1", "CBAR,1,1,", "PBAR,50,60,2.-3,3.-7,2.-7,4.-7\nMAT1,60,1.+11,,.25,5000.\nCBAR,1,50,",
         {"MAT1 60": 0, "PBAR 50": 0},
         {"MAT1 60": {"E": 1e11, "NU": 0.25, "RHO": 5000}, "PBAR 50": {"MID": 60, "A": 2e-3, "I1": 3e-7, "I2": 2e-7, "J": 4e-7}}),
        ("lines", "CBEAM 3", "CBEAM,3,2,", "PBEAM,50,1,2.-3,3.-7,2.-7,0.,4.-7\nCBEAM,3,50,",
         {"PBEAM 50": 0}, {"PBEAM 50": {"MID": 1, "A": 2e-3, "I1": 3e-7, "I2": 2e-7, "J": 4e-7}}),
        ("lines", "CROD 5", "CROD,5,3,", "PROD,50,1,9.-4\nCROD,5,50,", {"PROD 50": 0}, {"PROD 50": {"MID": 1, "A": 9e-4}}),
        ("lines", "CELAS1 7", "CELAS1,7,4,", "PELAS,50,9.+5\nCELAS1,7,50,", {"PELAS 50": 0}, {"PELAS 50": {"K": 9e5}}),
        ("lines", "CBUSH 9", "CBUSH,9,5,", "PBUSH,50,K,1.+5,,2.+5\nCBUSH,9,50,", {"PBUSH 50": 0}, {"PBUSH 50": {"K1": 1e5, "K3": 2e5}}),
        ("shells", "CQUAD4 103", "CQUAD4,103,12,", "PSHELL,50,1,.03,1,,1\nCQUAD4,103,50,",
         {"PSHELL 50": 0}, {"PSHELL 50": {"MID1": 1, "MID2": 1, "MID3": 1, "T": 0.03}}),
        ("shells", "CQUAD4 101", "CQUAD4,101,11,",
         "PCOMP,50\n,3,.01,0.,,2,.02,90.\nMAT8,3,9.+10,8.+9,.25,4.+9\nCQUAD4,101,50,",
         {"MAT8 3": 0, "PCOMP 50": 2},
         {"MAT8 3": {"E1": 9e10, "E2": 8e9, "NU12": 0.25, "G12": 4e9},
          "PCOMP 50": {"Ply 1 MID": 3, "Ply 1 T": 0.01, "Ply 2 MID": 2, "Ply 2 T": 0.02, "Ply 2 THETA": 90}}),
        ("solids", None, "CHEXA,", "PSOLID,50,2\nCHEXA,", {"PSOLID 50": 0}, {"PSOLID 50": {"MID": 2}}),
    ],
)
def test_new_cards_are_like_those_in_a_file(name, element, old, new, added, cards) -> None:
    deck = (DECKS / f"viewer_{name}.bdf").read_text()
    model = coleus.read_bdf_str(deck)
    if element is None:  # the first solid
        eid, pid = re.search(r"^CHEXA,(\d+),(\d+),", deck, re.MULTILINE).groups()
        assert pid != "50"
        element, old, new = f"CHEXA {eid}", f"CHEXA,{eid},{pid},", f"PSOLID,50,2\nCHEXA,{eid},50,"
    assert deck.count(old) == 1
    file = coleus.read_bdf_str(deck.replace(old, new))
    changes = {"added": added, "cards": cards | {element: {"PID": 50}}}
    assert model.incomplete(changes) == {}
    for title in added:
        assert model.card_values(title, changes) == file.card_values(title)
    assert model.element_info(int(element.split()[1]), changes) == file.element_info(int(element.split()[1]))
    result, expected = model.solve(changes)[0].result, file.solve()[0].result
    assert np.allclose(result.frequencies_hz, expected.frequencies_hz, rtol=1e-9, atol=1e-3)
    assert not np.allclose(result.frequencies_hz, model.solve()[0].result.frequencies_hz, rtol=1e-7, atol=1e-3)
    assert result.viewer_info()["properties"] == file.viewer_info()["properties"]
    # Not used yet, it changes nothing.
    unused = model.solve({"added": added, "cards": cards})[0].result
    assert np.array_equal(unused.frequencies_hz, model.solve()[0].result.frequencies_hz)


@pytest.mark.parametrize(
    ("name", "old", "new", "title", "owner", "field", "changes"),
    [
        ("solids", "MAT1,2,2.+11,,.3,7850.", "MAT9,2,{},,,,,,2.+11\n,,,,,2.+11\n,8.+10,,,8.+10,,8.+10,7850.", "MAT9 2", "PSOLID 2", "MID", {"G11": 3e11}),
        ("shells", "MAT8,2,1.35+11", "MAT2,2,{},,,1.+10,,5.+9,1600.\n$", "MAT2 2", "PCOMP 12", "Ply 1 MID", {"G11": 3e11}),
    ],
)
def test_edit_matrix_materials(name: str, old: str, new: str, title: str, owner: str, field: str, changes: dict[str, float]) -> None:
    deck = (DECKS / f"viewer_{name}.bdf").read_text()
    assert deck.count(old) == 1
    model, file = (coleus.read_bdf_str(deck.replace(old, new.format(v))) for v in ("2.+11", "3.+11"))
    settings = {"cards": {title: changes}}
    assert title in model.materials() and title in model.cards_of(owner)
    assert field in [v[0] for v in model.card_values(owner)]
    assert model.card_values(title, settings) == file.card_values(title)
    edited, expected, before = (m.solve(c)[0].result.frequencies_hz for m, c in ((model, settings), (file, {}), (model, {})))
    assert np.allclose(edited, expected, rtol=1e-9, atol=1e-3)
    assert not np.allclose(edited, before, rtol=1e-6, atol=1e-3)


def test_new_cards_must_be_complete_and_have_a_free_id() -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_shells.bdf")
    kinds = ["PBAR", "PBEAM", "PROD", "PELAS", "PBUSH", "PSHELL", "PCOMP", "PSOLID"]
    added = {f"{card} {50 + i}": 2 for i, card in enumerate(kinds)} | {"MAT1 50": 0, "MAT8 51": 0, "MAT2 52": 0, "MAT9 53": 0}
    assert model.incomplete({"added": added}) == {
        "PBAR 50": ["MID", "A", "I1", "I2", "J"], "PBEAM 51": ["MID", "A", "I1", "I2", "J"], "PROD 52": ["MID", "A"],
        "PELAS 53": ["K"], "PSHELL 55": ["MID1 or MID2", "T"], "PCOMP 56": ["Ply 1 MID", "Ply 1 T", "Ply 2 MID", "Ply 2 T"],
        "PSOLID 57": ["MID"], "MAT1 50": ["E", "NU"], "MAT8 51": ["E1", "E2", "NU12", "G12"],
        "MAT2 52": ["G11", "G22", "G33"], "MAT9 53": ["G11", "G22", "G33", "G44", "G55", "G66"],
    }
    assert model.materials({"added": added}) == ["MAT1 1", "MAT8 2", "MAT1 50", "MAT8 51", "MAT2 52", "MAT9 53"]
    json.dumps([model.card_values(t, {"added": added}) for t in added], allow_nan=False)
    with pytest.raises(ValueError, match="MAT1 50 has no E, NU yet"):
        model.solve({"added": {"MAT1 50": 0}})
    for changes, message in [
        ({"added": {"MAT8 1": 0}}, "taken by MAT1 1"),
        ({"added": {"PSHELL 12": 0}}, "taken by PCOMP 12"),
        ({"added": {"PSHELL 0": 0}}, "from 1 to"),
        ({"added": {"PCOMP 50": 0}}, "number of plies"),
        ({"added": {"CQUAD4 50": 0}}, "Cannot add"),
        ({"added": {"MAT1 50": 0}, "cards": {"PSHELL 11": {"MID1": 50}}}, "MID1 of PSHELL 11 cannot be 50: MAT1 50 has no E, NU yet"),
        ({"added": {"PSHELL 50": 0}, "cards": {"CQUAD4 101": {"PID": 50}}}, "PSHELL 50 has no MID1 or MID2, T yet"),
        ({"added": {"PBAR 50": 0}, "cards": {"CQUAD4 101": {"PID": 50}}}, "PID of CQUAD4 101 must be the ID of a PSHELL or PCOMP"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.validate(changes)


def test_add_property_from_the_page() -> None:
    with coleus.viewer.show(solve("shells"), block=False, open_browser=False) as viewer:
        def change(settings: dict) -> dict:
            status, answer = post(viewer.url + "api/settings", settings)
            assert status == 200, answer
            return answer["model"]

        model = change({"added": {"PSHELL 50": 0}, "cards": {"PSHELL 50": {}}})
        assert model["settings"] == {"added": {"PSHELL 50": 0}} and model["stale"]
        assert model["incomplete"] == {"PSHELL 50": ["MID1 or MID2", "T"]}
        assert model["properties"] == ["PSHELL 11", "PCOMP 12", "PSHELL 50"]
        card = json.loads(get(viewer.url + "api/card/PSHELL/50")[2])[0]
        assert card["added"] and all(v["value"] == v["deck"] for v in card["values"])
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "failed", "error": "PSHELL 50 has no MID1 or MID2, T yet."}
        values = {"MID1": 1, "MID2": 1, "MID3": 1, "T": 0.02}
        model = change({"added": {"PSHELL 50": 0}, "cards": {"PSHELL 50": values, "CQUAD4 101": {"PID": 50}}})
        assert model["incomplete"] == {} and model["edited"] == ["CQUAD4 101", "PSHELL 50"]
        assert model["regrouped"] == [[101, "PSHELL 50"]]
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        assert ["PSHELL", 50] in json.loads(get(viewer.url + "api/0/tables")[2])["properties"]
        assert json.loads(get(viewer.url + "api/info")[2])["model"]["regrouped"] == []  # the mesh has it now
        element = json.loads(get(viewer.url + "api/0/element/101")[2])
        assert element["pid"] == 50 and "solved" not in element
        change({"cards": {"PSHELL 11": {"T": 0.5}}})
        element = json.loads(get(viewer.url + "api/0/element/101")[2])
        assert (element["pid"], element["solved"]["pid"]) == (11, 50)
        assert dict(element["property"]["values"])["T"] == 0.5
        assert dict(element["solved"]["property"]["values"])["T"] == 0.02
        model = change({})
        assert model["properties"] == ["PSHELL 11", "PCOMP 12"] and model["regrouped"] == [[101, "PSHELL 11"]]
        assert change({"cards": {"CQUAD4 101": {"PID": 12}}})["regrouped"] == [[101, "PCOMP 12"]]


def test_assign_property_to_all_elements_of_another() -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text()
    model = coleus.read_bdf_str(deck)
    replaced = re.findall(r"^(CQUAD4|CTRIA3),(\d+),12,", deck, re.MULTILINE)
    cards = {f"{card} {eid}": {"PID": 11} for card, eid in replaced}
    assert len(cards) > 8 and {card for card, _ in replaced} == {"CQUAD4", "CTRIA3"}
    file = coleus.read_bdf_str(re.sub(r"^(CQUAD4|CTRIA3),(\d+),12,", r"\1,\2,11,", deck, flags=re.MULTILINE))
    result, expected = model.solve({"cards": cards})[0].result, file.solve()[0].result
    assert np.allclose(result.frequencies_hz, expected.frequencies_hz, rtol=1e-9, atol=1e-3)
    assert {v["PID"] for v in model.values_of(list(cards)).values()} == {12}
    assert {v["PID"] for v in model.values_of(list(cards), {"cards": cards}).values()} == {11}
    with pytest.raises(KeyError):
        model.values_of(["CQUAD4 999"])
    with coleus.viewer.show(model, block=False, open_browser=False) as viewer:
        shown = post(viewer.url + "api/settings", {"cards": cards})[1]["model"]
        assert sorted(shown["regrouped"]) == sorted([int(eid), "PSHELL 11"] for _, eid in replaced)
        back = {title: {"PID": 12} for title in cards}
        assert post(viewer.url + "api/settings", {"cards": back})[1]["model"]["settings"] == {}


def test_sweep_with_a_new_material() -> None:
    model = coleus.read_bdf_file(str(DECKS / "viewer_lines.bdf"))
    settings = {"added": {"MAT1 50": 0}, "cards": {"PBAR 1": {"MID": 50}}}
    ranges = {"MAT1 50": {"E": (5e10, 2e11)}}
    with pytest.raises(ValueError, match="MAT1 50 has no"):
        model.sweep(ranges, points=3, settings=settings)
    settings["cards"]["MAT1 50"] = {"E": 7e10, "NU": 0.3, "RHO": 2700.0}
    sweep = model.sweep(ranges, points=3, settings=settings)
    expected = model.solve(sweep.settings(2))[0].result.frequencies_hz
    assert np.allclose(sweep.frequencies_hz[2], expected, rtol=1e-3, atol=1e-2)


def test_edit_property_from_the_page() -> None:
    with coleus.viewer.show(solve("solids"), block=False, open_browser=False) as viewer:
        def info() -> dict:
            return json.loads(get(viewer.url + "api/info")[2])

        def values(title: str) -> dict:
            cards = json.loads(get(viewer.url + "api/card/" + title)[2])
            return {c["title"]: {v["name"]: (v["value"], v["deck"]) for v in c["values"]} for c in cards}

        old = info()["subcases"][0]["frequencies"]
        assert values("PSOLID/1")["MAT1 1"]["E"] == (7e10, 7e10)
        cards = {"MAT1 1": {"E": 28e10, "RHO": 2700.0}, "MAT1 2": {"E": 8e11}}
        model = post(viewer.url + "api/settings", {"modes": None, "v2": 1e9, "cards": cards})[1]["model"]
        model = post(viewer.url + "api/settings", {"cards": cards})[1]["model"]
        assert model["settings"] == {"cards": {"MAT1 1": {"E": 28e10}, "MAT1 2": {"E": 8e11}}}  # RHO is as in the deck
        assert model["edited"] == ["MAT1 1", "MAT1 2", "PSOLID 1", "PSOLID 2", "PSOLID 3"] and model["stale"]
        assert values("PSOLID/1")["MAT1 1"]["E"] == (28e10, 7e10)
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        # All moduli are four times as high.
        assert np.allclose(info()["subcases"][0]["frequencies"], 2 * np.array(old), rtol=1e-6, atol=1e-2)
        assert values("PSOLID/1")["MAT1 1"]["E"] == (28e10, 7e10)  # still compared to the deck
        status, answer = post(viewer.url + "api/settings", {"cards": {"MAT1 1": {"E": -1}}})
        assert status == 400 and answer["error"] == "E must be above 0."
        assert post(viewer.url + "api/settings", {"cards": {"PSOLID 1": {"MID": 2}}})[1]["model"]["edited"] == ["PSOLID 1"]
        assert list(values("PSOLID/1")) == ["PSOLID 1", "MAT1 2"]
        for bad in ("PSOLID/99", "NOPE/1"):
            with pytest.raises(urllib.error.HTTPError) as e:
                values(bad)
            assert e.value.code == 404


def test_settings_change_the_mass_checks() -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_solids.bdf")
    before, after = model.checks(), model.checks({"wtmass": 7.0, "grdpnt": 1})
    assert (before["wtmass"], after["wtmass"]) == (model.settings["wtmass"][0], 7.0)
    # In input units and about the center of gravity, so neither changes these.
    assert after["mass"] == pytest.approx(before["mass"])
    assert np.allclose(after["cg"], before["cg"]) and np.allclose(after["inertia"], before["inertia"])


def test_show_takes_a_path(tmp_path) -> None:
    path = tmp_path / "plate.bdf"
    path.write_text("GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nCONM2,1,1,,2.\n")
    for given in (path, str(path)):
        with coleus.viewer.show(given, block=False, open_browser=False) as viewer:
            assert json.loads(get(viewer.url + "api/info")[2])["subcases"][0]["title"] == "plate.bdf"
    path.write_text("not a deck\n")
    with pytest.raises(ValueError, match="no GRID cards"):
        coleus.viewer.show(path, block=False, open_browser=False)
    with pytest.raises(Exception, match="nowhere"):
        coleus.viewer.show(tmp_path / "nowhere.bdf", block=False, open_browser=False)


def get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.headers, r.read()


def test_server_routes() -> None:
    subcases = solve("shells")
    with coleus.viewer.show(subcases, block=False, open_browser=False) as viewer:
        base = viewer.url
        assert base.startswith("http://127.0.0.1:")
        page = get(base)[2].decode()
        assert "importmap" in page and "http://" not in page and "https://" not in page
        for name in ("app.js", "scene.js", "data.js", "capture.js", "gif.js", "palette.js", "cut.js", "style.css", "vendor/three.module.min.js", "vendor/OrbitControls.js"):
            assert get(base + name)[0] == 200
        info = json.loads(get(base + "api/info")[2])["subcases"]
        assert [s["id"] for s in info] == [1, 2, 3] and [s["mesh"] for s in info] == [0, 0, 0]
        assert [len(s["frequencies"]) for s in info] == [4, 6, 10]
        assert sum(info[2]["rigid"]) == 6
        # All ten modes of the free model carry its whole mass, in every direction.
        assert np.allclose(np.sum(info[2]["mass_percent"], axis=0), 100, atol=1e-6)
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
    with coleus.viewer.show(solved["lines"][0].result, block=False, open_browser=False) as viewer:
        assert len(json.loads(get(viewer.url + "api/info")[2])["subcases"]) == 1
    for bad in (None, 1, [1], [solved["lines"][0].result]):
        with pytest.raises(TypeError, match="show\\(\\) takes"):
            coleus.viewer.show(bad, block=False, open_browser=False)
    with pytest.raises(ValueError, match="no subcases"):
        coleus.viewer.show([], block=False, open_browser=False)


@pytest.mark.skipif(os.name == "nt", reason="SIGINT cannot be sent to one process on Windows")
def test_show_blocks_until_ctrl_c() -> None:
    code = (
        # A background job starts with SIGINT ignored; restore what a terminal gives.
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler);"
        "import coleus;"
        f"coleus.viewer.show(coleus.run_bdf_file({str(DECKS / 'viewer_lines.bdf')!r}), open_browser=False);"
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

@pytest.fixture(scope="module")
def shells() -> object:
    return coleus.read_bdf_file(DECKS / "viewer_shells.bdf")


@pytest.fixture(scope="module")
def sweep(shells) -> object:
    return shells.sweep({"MAT1 1": {"E": (2e10, 2e11)}, "MAT8 2": {"E1": (0.5e11, 2e11)}}, points=(4, 3), subcase=1)


def same(a: np.ndarray, b: np.ndarray, rtol: float) -> None:
    """Equal columns, up to the sign of each."""
    sign = np.where((a * b).sum(0) < 0, -1, 1)
    assert (np.linalg.norm(sign * a - b, axis=0) <= rtol * np.linalg.norm(b, axis=0)).all()


def test_sweep_tables_and_results_equal_normal_solves(shells, sweep) -> None:
    assert sweep.shape == (4, 3) and sweep.frequencies_hz.shape == (4, 3, 4)
    assert sweep.properties == [("MAT1 1", "E"), ("MAT8 2", "E1")] and sweep.deck_values == [7e10, 1.35e11]
    np.testing.assert_allclose(sweep.values[0], np.geomspace(2e10, 2e11, 4))
    assert sweep.frequency_errors.max() <= 1e-3 and not sweep.is_full_solve.all()
    assert sweep.track_mac.shape == (4, 3, 2, 4) and np.isnan(sweep.track_mac[-1, :, 0]).all()
    for at in [(0, 0), (1, 1), (2, 1)]:
        ours, theirs = sweep.result(*at), shells.solve(sweep.settings(*at))[0].result
        np.testing.assert_allclose(sweep.frequencies_hz[at], theirs.frequencies_hz, rtol=1e-3)
        np.testing.assert_allclose(ours.frequencies_hz, theirs.frequencies_hz, rtol=1e-8)
        np.testing.assert_allclose(ours.effective_mass, theirs.effective_mass, atol=1e-6 * theirs.effective_mass.max())
        same(ours.phi_g, theirs.phi_g, 1e-4)
        eids = sorted(theirs.element_stresses)
        same(*(np.concatenate([s[e] for e in eids]) for s in (ours.element_stresses, theirs.element_stresses)), 1e-4)
        assert ours.f06_text.count("\n") == theirs.f06_text.count("\n")
    # Negative numbers count from the end, as in NumPy.
    np.testing.assert_allclose(sweep.result(-1, -1).frequencies_hz, sweep.frequencies_hz[3, 2], rtol=1e-3)


def test_a_result_of_a_sweep_can_be_shown_and_solved_again_with_its_constraints(sweep) -> None:
    res = sweep.result(3, 0)
    again = coleus.model_of_results([res]).solve()[0].result
    np.testing.assert_allclose(again.frequencies_hz, res.frequencies_hz, rtol=1e-8)


def test_sweep_options(shells) -> None:
    one = shells.sweep({"MAT1 1": {"NU": (0.0, 0.4)}}, points=3, spacing="linear", settings={"modes": 5}, subcase=3)
    assert one.shape == (3,) and one.frequencies_hz.shape == (3, 5)
    np.testing.assert_allclose(one.values[0], [0.0, 0.2, 0.4])
    assert one.is_rigid_body.all()  # subcase 3 is free
    assert one.settings(1) == {"modes": 5, "cards": {"MAT1 1": {"NU": 0.2}}}
    relative = shells.sweep({"MAT1 1": {"E": (0.1, 10)}}, points=3, relative=True, subcase=1)
    assert relative.values[0].tolist() == pytest.approx([7e9, 7e10, 7e11]) and relative.relative
    assert relative.values[0][1] == 7e10
    events = []
    shells.sweep({"MAT1 1": {"E": (6e10, 7e10)}}, points=2, subcase=1, progress=lambda *e: events.append(e))
    assert [e[1] for e in events] == ["SWEEP", "SWEEP", "DONE"] and events[-1][3] == 1.0


@pytest.mark.parametrize(
    ("vary", "options", "message"),
    [
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"subcase": None}, "choose one, as in subcase=1"),
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"subcase": 9}, "no such subcase"),
        ({}, {}, "one or two properties"),
        ({"MAT1 1": {"E": (1e10, 1e11), "NU": (0.1, 0.2), "RHO": (1, 2)}}, {}, "one or two properties"),
        ({"MAT1 9": {"E": (1e10, 1e11)}}, {}, "there is no MAT1 9"),
        ({"MAT1 1": {"E1": (1e10, 1e11)}}, {}, "only E, G, NU, RHO"),
        ({"PSHELL 11": {"T": (0.01, 0.02)}}, {}, "only values of MAT1 and MAT8"),
        ({"MAT1 1": {"E": (1e11, 1e10)}}, {}, "from a lower to a higher"),
        ({"MAT1 1": {"E": (1e10, 2e10, 3e10)}}, {}, "lowest, highest"),
        ({"MAT1 1": {"E": 1e10}}, {}, "lowest, highest"),
        ({"MAT1 1": {"NU": (0.0, 0.3)}}, {}, 'spacing="linear"'),
        ({"MAT1 1": {"NU": (0.1, 0.7)}}, {}, "at most 0.5"),
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"points": 1}, "at least 2"),
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"points": (3, 3)}, "Got 2 for 1"),
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"spacing": "cubic"}, "spacing must be"),
        ({"MAT1 1": {"E": (1e10, 1e11)}}, {"settings": {"v2": 100.0}}, "frequency range"),
    ],
)
def test_sweeps_that_make_no_sense_are_refused(shells, vary, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        shells.sweep(vary, **{"subcase": 1, **options})


def test_a_wrong_index_is_refused_and_a_sweep_can_be_cancelled(shells, sweep) -> None:
    for index in [(4, 0), (0, -4), (1,), (1, 1, 1)]:
        with pytest.raises(IndexError):
            sweep.result(*index)
    token = coleus.CancellationToken()
    token.cancel()
    with pytest.raises(coleus.SolveCancelled):
        shells.sweep({"MAT1 1": {"E": (1e10, 1e11)}}, subcase=1, cancel_token=token)
    with pytest.raises(coleus.SolveCancelled):
        sweep.result(0, 0, cancel_token=token)


def test_sweep_is_served_like_subcases_with_energies_on_request(sweep) -> None:
    with coleus.viewer.show(sweep, block=False, open_browser=False) as viewer:
        info = json.loads(get(viewer.url + "api/info")[2])
        assert len(info["subcases"]) == 12 and {s["mesh"] for s in info["subcases"]} == {0}
        assert info["subcases"][4]["id"] == f"E{sweep.values[0][1]:.3g}-E1{sweep.values[1][1]:.3g}"
        assert info["subcases"][4]["frequencies"] == sweep.frequencies_hz[1, 1].tolist()
        assert info["sweep"]["energies"] and [a["name"] for a in info["sweep"]["axes"]] == ["E", "E1"]
        assert info["model"]["error"] is None and info["model"]["deck"] is None  # nothing to solve
        assert get(viewer.url + "api/0/mesh")[2] == sweep.viewer_mesh_bytes()
        assert get(viewer.url + "sweep.js")[0] == 200
        # The shape put together from the basis is that of the normal result.
        res = sweep.result(1, 1)
        got, want = (np.frombuffer(b, "<f4")[:, None] for b in (get(viewer.url + "api/4/mode/1")[2], res.mode_bytes(1)))
        same(got, want, 0.03)
        assert get(viewer.url + "api/4/energy/1")[0] == 204
        assert get(viewer.url + "api/4/energy/1?compute")[2] == res.strain_energy_bytes(1)
        assert get(viewer.url + "api/4/energy/2")[0] == 200  # kept
        eid = int(res.element_ids[0])
        assert json.loads(get(viewer.url + f"api/4/element/{eid}")[2]) == json.loads(json.dumps(res.element_info(eid)))
        with pytest.raises(urllib.error.HTTPError):
            get(viewer.url + "api/12/mode/0")


def test_a_saved_sweep_shows_the_same_without_energies(sweep, tmp_path: Path) -> None:
    folder = tmp_path / "new" / "sweep"
    coleus.viewer.save_sweep(sweep, folder)
    with (
        coleus.viewer.show(sweep, block=False, open_browser=False) as live,
        coleus.viewer.show(folder, block=False, open_browser=False) as saved,
    ):
        a, b = (json.loads(get(v.url + "api/info")[2]) for v in (live, saved))
        assert a["sweep"].pop("energies") and not b["sweep"].pop("energies")
        assert a == b
        for page in ("mesh", "mode/2"):
            assert get(live.url + "api/7/" + page)[2] == get(saved.url + "api/7/" + page)[2]
        assert get(saved.url + "api/7/energy/1")[0] == 204
        assert get(saved.url + "api/7/element/1")[0] == 200


def test_only_sweeps_are_saved_and_opened_from_folders(solved, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="save_sweep"):
        coleus.viewer.show(tmp_path, block=False, open_browser=False)
    with pytest.raises(TypeError, match="SweepResult"):
        coleus.viewer.save_sweep(solved["lines"], tmp_path)
    (tmp_path / "sweep.json").write_text('{"version": 1}')
    with pytest.raises(ValueError, match="another version"):
        coleus.viewer.show(tmp_path, block=False, open_browser=False)


def test_a_normal_result_has_no_sweep(solved) -> None:
    with coleus.viewer.show(solved["lines"][0].result, block=False, open_browser=False) as viewer:
        assert json.loads(get(viewer.url + "api/info")[2])["sweep"] is None


# --- findings of the review -----------------------------------------------------------------------
# Each test has the finding in reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW.md that it is for. More are in
# test_viewer_page.py, for what only shows in a browser.

# A clamped plate with a spring of negative stiffness: its first mode has a negative eigenvalue.
UNSTABLE = """SOL 103
CEND
METHOD = 1
SPC = 1
BEGIN BULK
EIGRL,1,,,3
SPC1,1,123456,1,4
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,2.,0.,0.
GRID,6,,2.,1.,0.
MAT1,1,7.+10,,.33,2700.
PSHELL,1,1,.01,1
CQUAD4,1,1,1,2,3,4
CQUAD4,2,1,2,5,6,3
CELAS2,50,-2.+5,5,3
ENDDATA
"""


def _cube() -> str:
    """3 x 3 x 3 CHEXA with PSOLID 1, around element 14. PSOLID 2 is not used."""
    def grid(i: int, j: int, k: int) -> int:
        return 1 + i + 4 * j + 16 * k

    cells = [(i, j, k) for k in range(3) for j in range(3) for i in range(3)]
    solids = []
    for eid, (i, j, k) in enumerate(cells, 1):
        g = [grid(i + a, j + b, k + c) for c in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        solids.append(f"CHEXA,{eid},1,{','.join(map(str, g[:6]))}\n,{g[6]},{g[7]}")
    return "\n".join([
        "SOL 103", "CEND", "METHOD = 1", "SPC = 1", "BEGIN BULK", "EIGRL,1,,,3", "MAT1,1,7.+10,,.33,2700.",
        "PSOLID,1,1", "PSOLID,2,1", "SPC1,1,123456,1,THRU,16",
        *(f"GRID,{grid(i, j, k)},,{i}.,{j}.,{k}." for k in range(4) for j in range(4) for i in range(4)),
        *solids, "ENDDATA\n",
    ])


CUBE = _cube()
WITHOUT_MASS = UNSTABLE.replace(".33,2700.", ".33").replace("GRID,1,,0.,0.,0.", "GRID,1,,5.,5.,5.")


# V1, high; reviewers' A1. Trigger: a deck with an element whose property does not exist; assign one, solve, and reset
# the change. The answer of the server failed and so did every /api/info after it, so that the page was dead, also
# when loaded again. Cause: the title of the property was looked up among those that are defined.
def test_undefined_property_can_be_assigned_solved_and_reset() -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text().replace("CQUAD4,101,11,", "CQUAD4,101,99,")
    with coleus.viewer.show(coleus.read_bdf_str(deck), block=False, open_browser=False) as viewer:
        assert post(viewer.url + "api/settings", {"cards": {"CQUAD4 101": {"PID": 11}}})[0] == 200
        post(viewer.url + "api/solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        try:
            status, answer = post(viewer.url + "api/settings", {})
        except http.client.RemoteDisconnected:
            status, answer = None, get_error(viewer.url + "api/info")
        assert status == 200, answer
        assert answer["model"]["regrouped"] == [[101, "PSHELL 99"]]
        assert json.loads(get(viewer.url + "api/info")[2])["model"]["regrouped"] == [[101, "PSHELL 99"]]


def get_error(url: str) -> tuple[int, dict] | None:
    try:
        get(url)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    return None


# V1, high; reviewers' A1. An error while the answer to a change is put together closed the connection without an
# answer, which the page can only report as "Failed to fetch". Cause: that was done after the error handling.
def test_internal_error_after_a_change_is_reported(monkeypatch) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("no such luck")

    with coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False) as viewer:
        monkeypatch.setattr("coleus.viewer._server._info", broken)
        try:
            status, answer = post(viewer.url + "api/settings", {"modes": 3})
        except http.client.RemoteDisconnected:
            status, answer = None, {"error": "the connection was closed without an answer"}
        assert status == 500 and "no such luck" in answer["error"], answer


# V4, for the fix, written after it. The tests in test_viewer_page.py that were red before it see it from the page.
def test_requests_of_an_outdated_page_are_refused() -> None:
    def refused(url: str, body: dict | None = None) -> bool:
        if body is not None:
            return post(url, body)[0] == 409
        return (get_error(url) or (200,))[0] == 409

    with coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False) as viewer:
        api = viewer.url + "api/"
        assert json.loads(get(api + "info")[2])["revision"] == [0, 0]
        assert post(api + "settings?revision=0,0", {"modes": 3})[1]["revision"] == [1, 0]
        assert refused(api + "settings?revision=0,0", {"modes": 4})
        assert json.loads(get(api + "info")[2])["model"]["settings"] == {"modes": 3}
        assert refused(api + "0/element/101?revision=0,0") and not refused(api + "0/element/101?revision=1,0")
        post(api + "solve")
        assert wait_for_solve(viewer.url) == {"state": "done"}
        assert json.loads(get(api + "info")[2])["revision"] == [1, 1]
        for path in ("mesh", "tables", "checks", "mode/0", "energy/0", "element/101"):
            assert refused(f"{api}0/{path}?revision=1,0"), path
            assert not refused(f"{api}0/{path}?revision=1,1") and not refused(f"{api}0/{path}"), path
        # An edit does not change the modes, so that they can still be loaded meanwhile.
        assert post(api + "settings?revision=1,0", {"modes": 5})[0] == 200
        assert not refused(api + "0/mode/0?revision=1,1") and refused(api + "0/element/101?revision=1,1")


# V7, medium; reviewers' A9. After a property was assigned to solids, the mesh still had the faces between the groups of
# before, until the next solve: on their own the groups were open boxes, or nothing at all for an element inside.
def test_assigning_a_solid_updates_the_faces_between_groups() -> None:
    with coleus.viewer.show(coleus.read_bdf_str(CUBE), block=False, open_browser=False) as viewer:
        def faces() -> dict[int, int]:
            buf, tables = get(viewer.url + "api/0/mesh")[2], json.loads(get(viewer.url + "api/0/tables")[2])
            mesh = mesh_of(type("Shown", (), {"viewer_mesh_bytes": lambda _: buf, "viewer_info": lambda _: tables})())
            assert len(mesh["elem_ids"]) == 27
            owners = mesh["elem_ids"][mesh["tri_elem"]]
            return {eid: int((owners == eid).sum()) // 2 for eid in (13, 14)}

        assert faces() == {13: 1, 14: 0}  # only the skin
        post(viewer.url + "api/settings", {"cards": {"CHEXA 14": {"PID": 2}}})
        assert faces() == {13: 2, 14: 6}
        post(viewer.url + "api/settings", {})
        assert faces() == {13: 1, 14: 0}


# V8, medium; reviewers' A10. A MAT1 with E or NU blank was edited as if it had E and NU, and G blank. Trigger: change
# a value of such a card. The other one on the card then moved, while the blank one stayed, so that the frequencies
# differed by up to 8.6 % from those of the same edit in the file, or those of the sweep's own documentation.
# Cause: the parser works out E and NU and did not keep which of them was blank.
@pytest.mark.parametrize(
    ("old", "new", "values"),
    [
        ("7.+10,2.7+10,", "7.8+10,2.7+10,", {"E": 7.8e10}),
        ("7.+10,2.7+10,", "7.+10,2.6+10,", {"G": 2.6e10}),
        ("7.+10,2.7+10,", "7.8+10,3.+10,", {"E": 7.8e10, "G": 3e10}),
        ("7.+10,2.7+10,", "7.+10,2.7+10,.2", {"NU": 0.2}),
        (",2.7+10,.3", ",3.5+10,.3", {"G": 3.5e10}),
        (",2.7+10,.3", ",2.7+10,.1", {"NU": 0.1}),
        (",2.7+10,.3", "9.+10,2.7+10,.3", {"E": 9e10}),
    ],
)
def test_material_with_a_blank_constant_is_edited_like_the_file(old, new, values) -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text()
    assert deck.count("7.+10,,.33") == 1
    model, file = (coleus.read_bdf_str(deck.replace("7.+10,,.33", card)) for card in (old, new))
    changed = {"cards": {"MAT1 1": values}}
    after, expected = (m.solve(*s)[2].result.frequencies_hz for m, s in ((model, (changed,)), (file, ())))
    np.testing.assert_allclose(after, expected, rtol=1e-9, atol=1e-3)
    assert model.card_values("MAT1 1", changed) == file.card_values("MAT1 1")


# V8, for the fix, written after it. What the other edits of such a card do.
def test_edits_of_the_blank_constant_and_of_g() -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text()
    model = coleus.read_bdf_str(deck.replace("7.+10,,.33", "7.+10,2.7+10,"))

    def values(**edit: float | None) -> list[float | None]:
        found = {v[0]: v[1:3] for v in model.card_values("MAT1 1", {"cards": {"MAT1 1": edit}} if edit else None)}
        return [found["E"][0], found["G"][0], found["NU"][0], found["NU"][1]]

    nu = 7e10 / 5.4e10 - 1
    assert values() == [7e10, 2.7e10, None, pytest.approx(nu)]
    assert values(NU=0.2)[:3] == [7e10, 2.7e10, 0.2]  # all three on the card
    assert values(G=None)[:3] == [7e10, None, pytest.approx(nu)]  # now G is the one that follows
    with pytest.raises(ValueError, match="NU is blank"):
        values(E=2e11)
    # One at a time this would be out of range, but only the result counts.
    assert values(E=2e11, G=8e10)[3] == pytest.approx(0.25)


# V8, medium; reviewers' A10. In a sweep of E or NU, a G that is on the card moved with them if the other constant was
# blank, against docs/reduced_basis_sweep.md: "If it is on the card or varied, it is independent". Those that vary G were
# right before.
@pytest.mark.parametrize(
    ("card", "vary"),
    [("7.+10,2.7+10,", {"E": (3.5e10, 1.4e11)}), (",2.7+10,.3", {"E": (3.5e10, 1.4e11)}), (",2.7+10,.3", {"NU": (0.1, 0.4)}),
     ("7.+10,2.7+10,", {"NU": (0.1, 0.4)}), ("7.+10,2.7+10,", {"G": (2e10, 4e10)}), (",2.7+10,.3", {"G": (2e10, 4e10)}),
     ("7.+10,2.7+10,", {"E": (3.5e10, 1.4e11), "G": (2e10, 4e10)})],
)
def test_sweep_keeps_the_constants_that_are_not_varied(card, vary) -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text()
    model = coleus.read_bdf_str(deck.replace("7.+10,,.33", card))
    start = dict(model.element_info(101)["materials"][0]["values"])
    sweep = model.sweep({"MAT1 1": vary}, points=3, spacing="linear", subcase=3, settings={"modes": 9})
    last = (2,) * len(vary)
    want = start | {name: high for name, (_, high) in vary.items()}
    got = dict(sweep.element_info(101, *last)["materials"][0]["values"])
    assert got == pytest.approx(want)
    # The same as a deck with all three on the card, and as solving the point again.
    full = coleus.read_bdf_str(deck.replace("7.+10,,.33", f"{want['E']:.9e},{want['G']:.9e},{want['NU']:.9f}"))
    expected = full.solve({"modes": 9})[2].result.frequencies_hz[6:]
    for f in (sweep.frequencies_hz[last], sweep.result(*last).frequencies_hz, model.solve(sweep.settings(*last))[2].result.frequencies_hz):
        np.testing.assert_allclose(f[6:], expected, rtol=1e-3 if f is sweep.frequencies_hz[last] else 1e-6)


# V9, medium; reviewers' A11. A mode with a negative eigenvalue came to the page as one at 0 Hz, and the model checks
# said "No problems found.", though the flag of the solver is the one sign that the model is wrong.
def test_unstable_modes_are_reported() -> None:
    results = coleus.run_bdf_str(UNSTABLE)
    assert results[0].result.is_negative_eig.tolist() == [True, False, False]
    with coleus.viewer.show(results, block=False, open_browser=False) as viewer:
        checks = json.loads(get(viewer.url + "api/0/checks")[2])
        assert [w for w in checks["warnings"] if "unstable" in w], checks["warnings"]
        assert json.loads(get(viewer.url + "api/info")[2])["subcases"][0].get("unstable") == [True, False, False]


# V14, low; reviewers' A12. After `Viewer.close()`, a page that was connected before still got answers and could even
# start a solve, against its documentation. Trigger: any open page, as browsers keep their connections. Cause: only
# the socket for new connections was closed.
def test_closed_viewer_does_not_answer_on_open_connections() -> None:
    viewer = coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False)
    host = viewer.url.split("/")[2]
    connections = [http.client.HTTPConnection(host, timeout=30) for _ in range(2)]
    for c in connections:
        c.request("GET", "/api/info")
        assert c.getresponse().read()
    solver = viewer._server.solver
    viewer.close()
    answers = []
    for c, method, path in zip(connections, ("GET", "POST"), ("/api/info", "/api/solve"), strict=True):
        try:
            c.request(method, path, headers={"Origin": f"http://{host}"})
            answers.append(c.getresponse().status)
        except (http.client.HTTPException, OSError):
            answers.append(None)
        c.close()
    solver.cancel()
    assert answers == [None, None] and solver.status == {"state": "idle"}


# V16, low; reviewers' A14. In a sweep, the strain energies of points that the page has left were all computed before
# those of the one it shows. Trigger: move the slider while coloring by strain energy. The energies wanted came
# seconds late. Cause: only the running computation was cancelled, not those waiting for it.
def test_only_the_last_point_wanted_is_computed() -> None:
    import threading

    from coleus.viewer._sweep import Sweep

    class Lock:
        """Tells how many threads have come to it."""

        def __init__(self) -> None:
            self.lock, self.asked = threading.Lock(), threading.Semaphore(0)

        def __enter__(self) -> None:
            self.asked.release()
            self.lock.acquire()

        def __exit__(self, *_: object) -> None:
            self.lock.release()

    computed, go_on = [], threading.Event()

    class Live:
        def result(self, index: int, cancel_token: object) -> str:
            computed.append(index)
            assert go_on.wait(30)
            return f"result {index}"

    data = {"points": [{}] * 5, "axes": [{"values": [1, 2, 3, 4, 5]}]}
    sweep = Sweep(data, np.zeros((1, 3)), np.zeros((5, 1, 1)), b"", Live())
    sweep._lock = Lock()
    got = {}

    def want(index: int) -> None:
        try:
            got[index] = sweep.result(index)
        except coleus.SolveCancelled:
            got[index] = None

    threads = [threading.Thread(target=want, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
        assert sweep._lock.asked.acquire(timeout=30)
    go_on.set()
    for t in threads:
        t.join(30)
    assert computed == [0, 4]
    assert got[4] == "result 4" and got[1] is got[2] is got[3] is None


# V17, low; reviewers' A15. MID4 of a PSHELL could not be seen or changed in the editor, and copies made there lacked it.
# The solver does not support MID4, so a user could not get rid of what it complained about either.
def test_mid4_can_be_seen_and_made_blank() -> None:
    deck = (DECKS / "viewer_shells.bdf").read_text()
    model = coleus.read_bdf_str(deck.replace("PSHELL,11,1,.01,1,,1", "PSHELL,11,1,.01,1,,1,,\n,,,1"))
    assert dict(model.element_info(101)["property"]["values"])["MID4"] == 1
    assert {v[0]: v[1] for v in model.card_values("PSHELL 11")}.get("MID4") == 1
    with pytest.raises(Exception, match="MID4"):
        model.solve()
    result = model.solve({"cards": {"PSHELL 11": {"MID4": None}}})[0].result
    np.testing.assert_allclose(result.frequencies_hz, coleus.read_bdf_str(deck).solve()[0].result.frequencies_hz)


# V18, low; reviewers' F3 + A19. The checks gave a model without mass a center of gravity at 0, 0, 0. Trigger: a deck
# without densities. Cause: that is what the solver has for "none", and the viewer passed it on.
def test_model_without_mass_has_no_center_of_gravity() -> None:
    with coleus.viewer.show(coleus.read_bdf_str(WITHOUT_MASS), block=False, open_browser=False) as viewer:
        checks = json.loads(get(viewer.url + "api/0/checks")[2])
    assert (checks["mass"], checks["cg"]) == (0, None)
