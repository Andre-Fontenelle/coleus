"""Changes, undo and solve history of the viewer, and its command line.

The U-numbers are the issues in section 2 of reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW.md.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.rust_only

coleus = pytest.importorskip("coleus")

from coleus.viewer import _history, _server  # noqa: E402
from tests.test_viewer import DECKS, UNSTABLE, get, post, wait_for_solve  # noqa: E402

THIN = {"cards": {"PSHELL 11": {"T": 0.008}}}


class Page:
    """What the page asks of the server."""

    def __init__(self, viewer: Any) -> None:
        self.viewer, self.url = viewer, viewer.url

    def info(self) -> dict[str, Any]:
        return json.loads(get(self.url + "api/info")[2])

    @property
    def model(self) -> dict[str, Any]:
        return self.info()["model"]

    def post(self, path: str, body: object = None) -> dict[str, Any]:
        status, answer = post(f"{self.url}api/{path}", body)
        assert status == 200, answer
        return answer

    def change(self, settings: dict[str, Any]) -> dict[str, Any]:
        return self.post("settings", settings)["model"]

    def solve(self) -> dict[str, Any]:
        self.post("solve")
        assert wait_for_solve(self.url) == {"state": "done"}
        return self.info()

    def compare(self, number: int, subcase: int = 0) -> dict[str, Any]:
        return json.loads(get(f"{self.url}api/runs/{number}/{subcase}")[2])


@pytest.fixture
def page() -> Iterator[Page]:
    with coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False) as viewer:
        yield Page(viewer)


def test_undo_and_redo(page) -> None:  # U3
    assert page.model["undo"] is None
    assert page.change(THIN)["undo"] == "PSHELL #11 T"
    both = {**THIN, "modes": 3}
    assert page.change(both)["undo"] == "solve settings"
    assert page.change(both)["undo"] == "solve settings"  # nothing changed, so there is nothing more to undo
    model = page.post("undo")["model"]
    assert model["settings"] == THIN and model["redo"] == "solve settings" and model["undo"] == "PSHELL #11 T"
    assert page.post("undo")["model"]["settings"] == {}
    assert post(page.url + "api/undo")[0] == 400
    assert page.post("redo")["model"]["settings"] == THIN
    # Another change leaves nothing to make again.
    assert page.change({"wtmass": 2.0})["redo"] is None
    assert post(page.url + "api/undo?revision=0,0")[0] == 409


def test_undo_of_a_new_card_and_of_many_elements(page) -> None:  # U3
    new = {"added": {"PSHELL 20": 0}, "cards": {"PSHELL 20": {"MID1": 1, "T": 0.02}}}
    assert page.change(new)["undo"] == "new PSHELL #20"
    many = {**new, "cards": {**new["cards"], **{f"CQUAD4 {e}": {"PID": 20} for e in (101, 102)}}}
    assert page.change(many)["undo"] == "2 elements"
    assert page.post("undo")["model"]["settings"] == new
    model = page.post("undo")["model"]
    assert model["settings"] == {} and "PSHELL 20" not in model["properties"]


def test_list_of_changes(page) -> None:  # U4
    model = page.change({
        "modes": 3, "added": {"PSHELL 20": 0},
        "cards": {
            "PSHELL 11": {"T": 0.008}, "PSHELL 20": {"MID1": 1, "T": 0.02}, "MAT1 1": {"E": 8e10},
            "CQUAD4 101": {"PID": 20}, "CQUAD4 102": {"PID": 20},
        },
    })  # fmt: skip
    rows = {json.dumps(row, sort_keys=True) for row in model["changes"]}
    expected = [
        {"setting": "modes", "value": 3, "file": None, "varies": True},
        {"card": "PSHELL 20", "new": True},
        {"card": "PSHELL 11", "name": "T", "value": 0.008, "file": 0.01},
        {"card": "MAT1 1", "name": "E", "value": 8e10, "file": 7e10},
        {"elements": 2, "family": "PSHELL", "name": "PID", "value": 20, "was": [11], "first": ["CQUAD4 101", "CQUAD4 102"]},
    ]
    assert rows == {json.dumps(row, sort_keys=True) for row in expected}
    assert page.change({"cards": {"CQUAD4 101": {"PID": 12}}})["changes"][0]["card"] == "CQUAD4 101"


def test_changes_can_be_taken_out(page) -> None:  # U5
    page.change({**THIN, "autospc": False, "v1": None})
    settings = page.viewer.settings
    assert settings["cards"] == THIN["cards"]
    settings["cards"].clear()
    assert page.viewer.settings["cards"] == THIN["cards"]  # it was a copy
    text = get(page.url + "api/changes")[2].decode()
    assert f"read_bdf_file({str(DECKS / 'viewer_shells.bdf')!r})" in text  # in full since V25
    scope: dict[str, Any] = {}
    exec(text, scope)
    assert scope["settings"] == page.viewer.settings
    results = coleus.read_bdf_file(DECKS / "viewer_shells.bdf").solve(page.viewer.settings)
    shown = page.solve()["subcases"]
    assert np.allclose(shown[0]["frequencies"], results[0].result.frequencies_hz)


def test_going_back_to_a_solve_brings_its_settings_and_results(page, monkeypatch) -> None:  # U14
    nominal = page.solve()
    page.change(THIN)
    thin = page.solve()
    page.change({"modes": 2})
    page.solve()
    runs = page.model["runs"]
    assert [(r["number"], r["nominal"], r["shown"], r["n_changes"]) for r in runs] == [
        (1, True, False, 0), (2, False, False, 1), (3, False, True, 1),
    ]  # fmt: skip
    assert runs[1]["frequencies"] == [s["frequencies"] for s in thin["subcases"]] != runs[0]["frequencies"]

    monkeypatch.setattr(_server.Solver, "_run", None)  # nothing is solved from here on
    back = page.post("runs/2")
    assert back["model"]["settings"] == THIN and not back["model"]["stale"]
    assert back["subcases"] == thin["subcases"] and back["model"]["undo"] == "back to solve 2"
    back = page.post("runs/1")
    assert back["model"]["settings"] == {} and back["subcases"] == nominal["subcases"]
    # Undo changes the settings only. Solving them again finds the results of before.
    assert page.post("undo")["model"]["stale"]
    assert page.solve()["subcases"] == thin["subcases"]
    assert post(page.url + "api/runs/9")[0] in (400, 404) and post(page.url + "api/runs/1?revision=0,0")[0] == 409


def test_modes_are_compared_with_the_nominal_solve(page) -> None:  # U14
    page.change({"cards": {"MAT1 1": {"E": 14e10}, "MAT8 2": {"E1": 2.7e11, "E2": 1.8e10, "G12": 1e10, "G1Z": 1e10, "G2Z": 6e9}}})
    page.solve()
    alone = page.compare(1)
    assert alone["reference"] == 1 and not alone["nominal"] and alone["known"]
    page.change({})
    page.solve()  # the nominal solve can come later
    c = page.compare(1)
    assert c["reference"] == 2 and c["nominal"] and c["known"]
    # Everything is twice as stiff, apart from K6ROT: the same shapes, at sqrt(2) times the frequency.
    assert [m["match"] for m in c["modes"]] == list(range(len(c["modes"])))
    assert min(m["mac"] for m in c["modes"]) > 0.98
    assert np.allclose(np.array(c["frequencies"]) / c["reference_frequencies"], np.sqrt(2), rtol=0.02)
    free = page.compare(1, 2)
    assert sum(free["rigid"]) == 6 and min(m["mac"] for m in free["modes"]) > 0.95


def test_modes_of_other_solves_are_found_by_their_shape(page, monkeypatch) -> None:
    page.solve()
    page.change({"modes": 2})
    page.solve()
    page.change(THIN)
    page.solve()

    def similar(number: int, mode: int) -> list[dict[str, Any]]:
        return json.loads(get(f"{page.url}api/runs/{number}/0/similar/{mode}")[2])

    def missing(path: str) -> bool:
        with pytest.raises(urllib.error.HTTPError, match="404"):
            get(page.url + path)
        return True

    # The same model with fewer modes: the first two are equal, and there is none for the third.
    assert [(s["number"], s["mode"]) for s in similar(1, 1)] == [(2, 1), (3, 1)]
    assert similar(1, 1)[0]["mac"] > 0.999 > similar(1, 1)[1]["mac"] > 0.5
    assert similar(1, 2)[0] == {"number": 2, "mode": None, "mac": None}
    # The shapes are those that the page gets for a solve that is shown.
    third = get(page.url + "api/0/mode/1")[2]
    assert get(page.url + "api/runs/3/0/mode/1")[2] == third != get(page.url + "api/runs/1/0/mode/1")[2]
    page.post("runs/1")
    assert get(page.url + "api/runs/3/0/mode/1")[2] == third
    assert missing("api/runs/2/0/mode/2") and missing("api/runs/9/0/mode/0")
    assert missing("api/runs/2/0/similar/2")
    monkeypatch.setattr(_server, "KEEP_RESULTS", 0)
    page.change({"modes": 3})
    page.solve()
    assert [s["mode"] for s in similar(1, 0)] == [None, None, 0]
    assert missing("api/runs/3/0/mode/1")


def test_dropped_results_keep_frequencies_and_mac(page, monkeypatch) -> None:  # U14
    page.solve()
    page.change(THIN)
    page.solve()
    before = page.compare(2)
    monkeypatch.setattr(_server, "KEEP_RESULTS", 0)
    page.change({"modes": 2})
    page.solve()
    runs = page.model["runs"]
    assert [r["kept"] for r in runs] == [True, False, True]  # the nominal one stays, for comparing
    assert page.compare(2) == before
    back = page.post("runs/2")
    assert back["model"]["settings"] == THIN and back["model"]["stale"]
    page.solve()
    assert [r["number"] for r in page.model["runs"]] == [1, 2, 3] and page.model["runs"][1]["shown"]


def test_results_are_the_nominal_solve_and_reading_the_file_again_drops_all(tmp_path: Path) -> None:  # U14, U3
    path = tmp_path / "deck.bdf"
    path.write_text((DECKS / "viewer_solids.bdf").read_text())
    with coleus.viewer.show(coleus.run_bdf_file(str(path)), block=False, open_browser=False) as viewer:
        [run] = Page(viewer).model["runs"]
        assert run["nominal"] and run["shown"]
    with coleus.viewer.show(path, block=False, open_browser=False) as viewer:
        page = Page(viewer)
        assert page.model["runs"] == []
        page.change({"modes": 2})
        page.solve()
        model = page.post("reload")["model"]
        assert model["runs"] == model["changes"] == [] and model["undo"] is None


def test_no_solve_can_be_chosen_while_solving(page, monkeypatch) -> None:  # U14
    page.solve()
    page.viewer._server.solver._token = object()
    status, answer = post(page.url + "api/runs/1")
    assert status == 400 and "being solved" in answer["error"]
    page.viewer._server.solver._token = None


def _result(phi: np.ndarray, eigenvalues: list[float]) -> SimpleNamespace:
    n = phi.shape[0] // 6
    dofs = np.array([(g + 1, c, 0) for g in range(n) for c in range(1, 7)])
    xyz = np.column_stack([np.arange(n), np.zeros(n), np.zeros(n)])
    return SimpleNamespace(g_dof_map=dofs, phi_g=phi, eigenvalues=eigenvalues, is_rigid_body=[False] * len(eigenvalues), grid_xyz_basic=xyz)


def test_mac_of_modes_with_equal_frequencies_and_of_rotations_only() -> None:  # U14
    rng = np.random.default_rng(1)
    phi = np.linalg.qr(rng.normal(size=(24, 3)))[0]
    c, s = np.cos(0.8), np.sin(0.8)
    turned = phi @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    apart = _history.mac(_result(phi, [1.0, 2.0, 3.0]), _result(turned, [1.0, 2.0, 3.0]))
    assert apart[0, 0] < 0.6
    # The first two have the same frequency, so any mix of them is the same pair of modes.
    equal = _history.mac(_result(phi, [2.0, 2.0, 3.0]), _result(turned, [2.0, 2.0, 3.0]))
    assert np.allclose(np.diag(equal), 1) and equal[0, 1] == equal[1, 0] == 0
    # Twisting of a line of grids has no translations.
    twist = np.zeros((24, 2))
    twist[3::6, 0], twist[3::6, 1] = [1, 2, 3, 4], [1, -1, 1, -1]
    assert np.allclose(np.diag(_history.mac(_result(twist, [1.0, 2.0]), _result(twist, [1.0, 2.0]))), 1)


def test_pairs_use_each_mode_once() -> None:  # U14
    table = np.array([[0.9, 0.8], [0.95, 0.1], [0.0, 0.0]])
    assert _history.pair(table) == [(1, 0.8), (0, 0.95), None]


def test_names_of_subcases_and_title() -> None:  # U21
    result = coleus.run_bdf_file(str(DECKS / "viewer_solids.bdf"))[0]
    assert result.result.title.endswith("DEFAULT")
    with coleus.viewer.show([result, result], block=False, open_browser=False) as viewer:
        a, b = Page(viewer).info()["subcases"]
        assert "DEFAULT" not in a["title"] + a["name"] and a["name"] != b["name"]
    with coleus.viewer.show(DECKS / "viewer_shells.bdf", block=False, open_browser=False) as viewer:
        assert [s["name"] for s in Page(viewer).solve()["subcases"]] == ["1: K6ROT 100", "2: K6ROT 1E4", "3: Free"]


def test_grdpnt_of_minus_one_can_be_set() -> None:  # U22
    model = coleus.read_bdf_file(DECKS / "viewer_solids.bdf")
    model.validate({"grdpnt": -1})
    assert np.allclose(model.solve({"grdpnt": -1})[0].result.gpwg_cg, model.solve({"grdpnt": 0})[0].result.gpwg_cg)
    with pytest.raises(ValueError, match="0 or -1"):
        model.validate({"grdpnt": -2})


def test_tapered_beam_says_that_its_values_are_averages() -> None:  # U23
    deck = (DECKS / "viewer_lines.bdf").read_text()
    card = next(line for line in deck.splitlines() if line.startswith("PBEAM,2,"))
    tapered = f"{card}\n,,,,,,,,\n,YES,1.,2.-3,4.-7,2.-7,6.-8,4.-7"
    for text, expected in ((deck, None), (deck.replace(card, tapered), "averages over the length")):
        values = dict(coleus.read_bdf_str(text).element_info(3)["property"]["values"])
        assert values.get("Tapered") == expected
        assert np.isclose(values["A"], 1.5e-3 if expected else 1e-3)


# --- command line (U17) ---------------------------------------------------------------------------

def _start(*args: str) -> subprocess.Popen[str]:
    code = (
        "import signal, sys, runpy, webbrowser; signal.signal(signal.SIGINT, signal.default_int_handler);"
        "webbrowser.open = lambda url: None; sys.argv = ['coleus.viewer', *sys.argv[1:]];"
        "runpy.run_module('coleus.viewer', run_name='__main__')"
    )
    return subprocess.Popen([sys.executable, "-c", code, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=DECKS.parents[1])


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [(["--help"], 0, "--no-solve"), (["nowhere.bdf"], 2, "no file or folder nowhere.bdf"), ([], 2, "path"), (["{empty}"], 1, "cannot be shown")],
)
def test_command_line_errors_are_one_line(tmp_path: Path, args, code, message) -> None:
    empty = tmp_path / "empty.bdf"
    empty.write_text("BEGIN BULK\nENDDATA\n")
    p = _start(*(a.format(empty=empty) for a in args))
    out, err = p.communicate(timeout=30)
    assert p.returncode == code and message in out + err and "Traceback" not in err


@pytest.mark.skipif(os.name == "nt", reason="SIGINT cannot be sent to one process on Windows")
@pytest.mark.parametrize("what", ["solved", "not solved", "cannot be solved"])
def test_command_line_shows_the_model(tmp_path: Path, what) -> None:
    path = tmp_path / "deck.bdf"
    deck = (DECKS / "viewer_solids.bdf").read_text()
    path.write_text("\n".join(line for line in deck.splitlines() if not line.startswith("MAT1")) if what == "cannot be solved" else deck)
    p = _start(str(path), *(["--no-solve"] if what == "not solved" else []))
    try:
        # Before it are the stages of the solve (U37).
        url = next(line for line in p.stdout if line.startswith("Viewer running")).split()[3]
        [subcase] = json.loads(get(url + "api/info")[2])["subcases"]
        assert subcase["solved"] == (what == "solved")
        p.send_signal(signal.SIGINT)
        _, err = p.communicate(timeout=20)
    finally:
        p.kill()
    assert p.returncode == 0 and "Traceback" not in err and ("Not solved" in err) == (what == "cannot be solved")


# --- findings of the second review ---------------------------------------------------------------
# The V-numbers from 20 on are those of reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW_ROUND2.md.

# V27, low; reviewers' A5 and B2. The page could not know which modes of a solve are unstable, nor which of the reference
# solve are rigid or unstable, so it wrote "0 Hz" and "0.000002664". Its tests are in test_viewer_page.py.
def test_solves_come_with_flags_of_their_modes() -> None:
    with coleus.viewer.show(coleus.read_bdf_str(UNSTABLE), block=False, open_browser=False) as viewer:
        page = Page(viewer)
        page.solve()
        page.change({"cards": {"PSHELL 1": {"T": 0.011}}})
        page.solve()
        assert [run["unstable"] for run in page.model["runs"]] == [[[True, False, False]]] * 2
        c = page.compare(2)
        assert c["reference_unstable"] == [True, False, False] and c["reference_rigid"] == [False] * 3


# V29, low; reviewers' A8. The limit of 2 GB for the results that are kept left out element forces and stresses, about
# half of the memory for shells: 59 of 121 MB for an aircraft of 30,000 elements. Trigger: any solve; the viewer then
# holds up to twice as much as the README says. Cause: `Run.size` counted shapes and constraint forces only.
def test_size_of_kept_results_has_element_forces_and_stresses(page) -> None:
    page.solve()
    [run] = page.viewer._server.solver.runs
    expected = 0
    for sc in run.subcases:
        r = sc.result
        tables = [*r.element_forces.values(), *r.element_stresses.values()]
        assert sum(t.nbytes for t in tables) > 0.2 * (r.phi_g.nbytes + r.q_g.nbytes)
        expected += r.phi_g.nbytes + r.q_g.nbytes + sum(t.nbytes for t in tables)
    assert run.size() == pytest.approx(expected, rel=0.01)


def _cantilever(i1: str = "1.-8") -> str:
    """Line of bars whose bending modes come in pairs of equal frequency if I1 is 1.-8."""
    bars = [f"GRID,{i + 1},,{i / 10},0.,0." for i in range(11)] + [f"CBAR,{i + 1},1,{i + 1},{i + 2},0.,1.,1." for i in range(10)]
    head = ["SOL 103", "CEND", "METHOD = 1", "SPC = 1", "BEGIN BULK", "EIGRL,1,,,6", "MAT1,1,7.+10,,.33,2700."]
    return "\n".join([*head, f"PBAR,1,1,1.-4,{i1},1.-8,2.-8", "SPC1,1,123456,1", *bars, "ENDDATA"])


# V22, medium; reviewers' A3. The MAC and the matched modes were wrong if only one of two solves has equal frequencies.
# Steps: a cantilever with I1 = I2; solve, change I1 by 2 %, solve. Seen: MACs of 0.50, 0.50, 0.59, 0.59 for bending
# modes that are as good as the same; 0.5 is the limit for "probably another mode". Cause: groups of equal frequencies,
# whose shapes are any mix of each other, were only turned onto a group of the other solve and not onto its single modes.
def test_modes_are_matched_if_only_one_solve_has_equal_frequencies() -> None:
    with coleus.viewer.show(coleus.read_bdf_str(_cantilever()), block=False, open_browser=False) as viewer:
        page = Page(viewer)
        pairs = page.solve()["subcases"][0]["frequencies"]
        assert pairs[0] == pytest.approx(pairs[1], rel=1e-9) and pairs[2] == pytest.approx(pairs[3], rel=1e-9)
        page.change({"cards": {"PBAR 1": {"I1": 1.02e-8}}})
        apart = page.solve()["subcases"][0]["frequencies"]
        assert apart[1] > 1.005 * apart[0]
        modes = page.compare(2)["modes"][:4]
        assert [m["match"] for m in modes] == [0, 1, 2, 3] and min(m["mac"] for m in modes) > 0.99
        # The other way around, for the nodal lines.
        for mode in range(4):
            [other] = json.loads(get(f"{page.url}api/runs/1/0/similar/{mode}")[2])
            assert other["mode"] == mode and other["mac"] > 0.99


# V22, medium; reviewers' A3. The same with made-up shapes: a pair against two single modes in it, of which one leans out
# of it, and one that has nothing to do with it. Seen: 0.51 and 0.41 for the first two. Modes that are only close in
# frequency are different ones, so they are not turned: that passed before the fix too.
def test_mac_of_a_group_and_single_modes() -> None:
    phi = np.linalg.qr(np.random.default_rng(1).normal(size=(24, 4)))[0]
    turn = lambda a, b, angle: np.cos(angle) * a + np.sin(angle) * b  # noqa: E731
    mixed = np.column_stack([turn(phi[:, 0], phi[:, 1], 0.8), turn(phi[:, 1], phi[:, 0], -0.8), phi[:, 2]])
    single = _result(np.column_stack([phi[:, 0], turn(phi[:, 1], phi[:, 3], 0.4), phi[:, 2]]), [1.9, 2.1, 3.0])
    group = _result(mixed, [2.0, 2.0, 3.0])
    expected = np.diag([1, np.cos(0.4) ** 2, 1])
    # The translations and rotations have different weights, so make the shapes orthogonal as they are compared.
    for r in (single, group):
        r.phi_g[np.arange(24) % 6 > 2] /= 0.03
    assert np.allclose(_history.mac(single, group), expected, atol=1e-9)
    assert np.allclose(_history.mac(group, single), expected, atol=1e-9)
    close = _history.mac(single, _result(group.phi_g, [2.0, 2.0001, 3.0]))
    assert close[0, 0] < 0.6


def _composite() -> str:
    """The shells, with the plies of PCOMP 12 written one by one, and a PSOLID that has a CORDM."""
    deck = (DECKS / "viewer_shells.bdf").read_text()
    return deck.replace("BEGIN BULK", "BEGIN BULK\nMAT9,9,1.+11,3.+9,3.+9,0.,0.,0.,1.+10\n,3.+9,0.,0.,0.,1.+10,0.,0.,0.\n,5.+9,0.,0.,5.+9,0.,5.+9,1600.\nPSOLID,30,9,3")


# V21, medium, and V30, low; reviewers' A2 and A9. The settings had no way to say that a card is a copy, so all that
# cannot be edited (CORDM of a PSOLID) was lost, and all that is not accepted as a new value was refused. The tests of
# the copies made in the page are in test_viewer_page.py. This one is about `copied` in the settings that the page sends,
# and those of `Model.solve`: seen before the fix, "unknown setting: copied".
def test_copied_cards_are_whole_and_only_their_own_values_are_exempt() -> None:
    model = coleus.read_bdf_str(_composite().replace("MAT1,1,7.+10,,.33,2700.", "MAT1,1,7.+10,,.6,-1."))
    solid = {"added": {"PSOLID 31": 0}, "copied": {"PSOLID 31": "PSOLID 30"}}
    assert model.incomplete(solid) == {} and model.card_values("PSOLID 31", solid) == model.card_values("PSOLID 30")
    assert model.card_values("PSOLID 31", {**solid, "cards": {"PSOLID 31": {"MID": 1}}})[0][1] == 1
    metal = {"added": {"MAT1 7": 0}, "copied": {"MAT1 7": "MAT1 1"}}
    model.validate({**metal, "cards": {"MAT1 7": {"NU": 0.6, "RHO": -1.0}}})
    for values, message in (({"NU": 0.61}, "NU must be"), ({"RHO": -1.1}, "RHO must be"), ({"E": 0.0}, "E must be")):
        with pytest.raises(ValueError, match=message):
            model.validate({**metal, "cards": {"MAT1 7": values}})
    with pytest.raises(ValueError, match="NU must be"):  # not for the original, nor for a card that is not a copy
        model.validate({"cards": {"MAT1 1": {"NU": 0.6}}})
    with pytest.raises(ValueError, match="NU must be"):
        model.validate({"added": {"MAT1 7": 0}, "cards": {"MAT1 7": {"E": 7e10, "NU": 0.6}}})
    for copied, message in (
        ({"MAT1 8": "MAT1 1"}, "MAT1 8"), ({"MAT1 7": "MAT1 99"}, "MAT1 99"), ({"MAT1 7": "MAT8 2"}, "MAT8 2"), ({"MAT1 7": 1}, "copied"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            model.validate({"added": {"MAT1 7": 0}, "copied": copied})
    # Plies are added and taken away at the end, as for a new card.
    plies = [model.card_values("PCOMP 13", {"added": {"PCOMP 13": n}, "copied": {"PCOMP 13": "PCOMP 12"}}) for n in (4, 2, 5)]
    assert plies[0] == model.card_values("PCOMP 12") and [v[1] for v in plies[1][2:]] == [v[1] for v in plies[0][2:8]]
    assert [v[1] for v in plies[2][-3:]] == [None, None, 0.0]


# V25, medium; reviewers' B4. "Copy changes" gave code that does not run. Steps: show a file of another folder, change T,
# "Copy changes", and run the text. Seen: "name 'coleus' is not defined"; with the import, "Cannot open BDF file"; and in
# a folder that has another file of that name, the frequencies of the wrong model without a word. Cause: the text had no
# import, and only the name of the file.
@pytest.mark.parametrize("name", ["deck.bdf", "it's a \"wing\" ü.bdf", "back\\slash.bdf"])
def test_copied_changes_run_anywhere(tmp_path: Path, monkeypatch, name) -> None:
    if os.name == "nt" and set(name) & set('"\\'):
        pytest.skip("Windows does not allow these characters in a file name")
    models, elsewhere = tmp_path / "models", tmp_path / "elsewhere"
    models.mkdir()
    elsewhere.mkdir()
    deck = (DECKS / "viewer_shells.bdf").read_text()
    (models / name).write_text(deck)
    (elsewhere / name).write_text(deck.replace("MAT1,1,7.+10", "MAT1,1,1.+10"))
    monkeypatch.chdir(tmp_path)
    with coleus.viewer.show(Path("models") / name, block=False, open_browser=False) as viewer:
        page = Page(viewer)
        page.change(THIN)
        text = get(page.url + "api/changes")[2].decode()
        expected = page.solve()["subcases"][0]["frequencies"]
    (elsewhere / "changes.py").write_text(f"{text}\nprint([float(f) for f in results[0].result.frequencies_hz])\n", "utf-8")
    p = subprocess.run([sys.executable, "changes.py"], cwd=elsewhere, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == pytest.approx(expected, rel=1e-9)


# V25, medium; reviewers' B4. For a model without a file, the text was the settings alone, as if that were all of it.
def test_copied_changes_of_a_model_without_a_file_say_what_is_missing() -> None:
    model = coleus.read_bdf_str((DECKS / "viewer_shells.bdf").read_text())
    with coleus.viewer.show(model, block=False, open_browser=False) as viewer:
        page = Page(viewer)
        page.change(THIN)
        text = get(page.url + "api/changes")[2].decode()
    scope: dict[str, Any] = {}
    exec(text, scope)
    assert scope["settings"] == THIN and "results" not in scope
    assert "not read from a file" in text and "model.solve(settings)" in text


# V24, medium; reviewers' A4. Results that were solved with changes in Python, and those of a sweep point, were called
# nominal, "Values of the file". Steps: show(model.solve(settings)) for a file with T 0.01 and settings with T 0.02; or
# show(sweep.result(0)). Seen: no changes, a nominal solve, 0.02 as the value of the file, and `{}` as the changes to
# copy, which do not give these results. Cause: a result only had the deck with the changes in it, and not the changes.
@pytest.mark.parametrize("kind", ["solve", "sweep"])
def test_results_with_settings_from_python_are_not_nominal(kind) -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_shells.bdf")
    settings = {"modes": 3, "added": {"PSHELL 20": 0}, "cards": {"PSHELL 20": {"MID1": 1, "MID2": 1, "T": 0.02}, "CQUAD4 101": {"PID": 20}}}
    if kind == "solve":
        results = shown = model.solve(settings)
        first = results[0].result
    else:
        sweep = model.sweep({"MAT1 1": {"E": (2e10, 7e10)}}, points=3, settings=settings, subcase=1)
        first = shown = sweep.result(0)
        settings["cards"]["MAT1 1"] = {"E": 2e10}
    with coleus.viewer.show(shown, block=False, open_browser=False) as viewer:
        page = Page(viewer)
        m = page.model
        [run] = m["runs"]
        assert not run["nominal"] and run["shown"] and run["n_changes"] == len(m["changes"]) > 0 and not m["stale"]
        assert viewer.settings["cards"].items() >= settings["cards"].items() and viewer.settings["modes"] == 3
        assert not m["can_reload"] and m["undo"] is None
        # They are changes from the file: what was copied out gives the same results, and without them it is the file.
        again = model.solve(viewer.settings)[0].result.frequencies_hz
        assert np.allclose(again, first.frequencies_hz, rtol=1e-6, atol=1e-3)
        page.change({**viewer.settings, "cards": {**viewer.settings["cards"], "PSHELL 11": {"T": 0.05}}})
        [change] = [c for c in page.model["changes"] if c.get("card") == "PSHELL 11"]
        assert change["file"] == 0.01
        if kind == "sweep":
            [change] = [c for c in page.model["changes"] if c.get("card") == "MAT1 1"]
            assert (change["value"], change["file"]) == (2e10, 7e10)
        page.change({})
        nominal = page.solve()
        assert nominal["model"]["runs"][1]["nominal"]
        assert np.allclose(nominal["subcases"][0]["frequencies"], model.solve()[0].result.frequencies_hz, rtol=1e-9, atol=1e-3)


# V24, for the fix, written after it. Settings that change nothing leave the solve nominal, and `model_of_results` still
# gives the model with the changes in it, as before.
def test_results_without_changes_are_nominal_and_models_of_results_are_as_before() -> None:
    model = coleus.read_bdf_file(DECKS / "viewer_shells.bdf")
    same = {"cards": {"PSHELL 11": {"T": 0.01}}, "wtmass": 1.0}
    point = model.sweep({"MAT1 1": {"E": (2e10, 7e10)}}, points=3, subcase=1).result(-1)  # the value of the file
    for results in (model.solve(), model.solve({}), model.solve(same), point):
        with coleus.viewer.show(results, block=False, open_browser=False) as viewer:
            [run] = Page(viewer).model["runs"]
            assert run["nominal"] and viewer.settings == {}
    thick = model.solve({"cards": {"PSHELL 11": {"T": 0.02}}})
    edited = coleus.model_of_results([r.result for r in thick])
    assert edited.values_of(["PSHELL 11"])["PSHELL 11"]["T"] == 0.02
    assert np.allclose(edited.solve()[0].result.frequencies_hz, thick[0].result.frequencies_hz)


# --- style and UX of the second review --------------------------------------------------------------

# U44. The page headed a deck without TITLE by "NASTRAN SOL 103" once it was solved. It is to be TITLE or, without one, the
# name of the file, and nothing if there is no file. What the solver writes in its own files stays as it was.
def test_title_is_that_of_the_deck_or_its_file(tmp_path: Path) -> None:
    def titles(shown: object) -> list[str]:
        with coleus.viewer.show(shown, block=False, open_browser=False) as viewer:
            return [s["title"] for s in Page(viewer).info()["subcases"]]

    text = (DECKS / "viewer_shells.bdf").read_text()
    named, nameless = tmp_path / "named.bdf", tmp_path / "wing.bdf"
    named.write_text(text)
    nameless.write_text(text.replace("TITLE = Viewer shells\n", ""))
    for path, title in ((named, "Viewer shells"), (nameless, "wing.bdf")):
        model, results = coleus.read_bdf_file(path), coleus.run_bdf_file(str(path))
        assert titles(path) == titles(model) == [title]
        assert titles(results) == titles(model.solve()) == titles(model.solve({"modes": 2})) == [title] * 3
        assert titles(results[0].result) == titles([results[0], coleus.run_bdf_file(str(path))[0]])[:1] == [title]
        assert set(titles(model.sweep({"MAT1 1": {"E": (6e10, 7e10)}}, points=2, subcase=1))) == {title}
    results = coleus.run_bdf_str(nameless.read_text())
    assert titles(results) == [""] * 3 and titles(coleus.read_bdf_str(nameless.read_text())) == [""]
    assert results[0].result.title == "NASTRAN SOL 103 - K6ROT 100" and results[0].result.title in results[0].result.f06_text


# U25 and U37. Ctrl-C dropped the changes made in the page without a word, and nothing was printed while a deck was solved.
@pytest.mark.skipif(os.name == "nt", reason="SIGINT cannot be sent to one process on Windows")
@pytest.mark.parametrize("changed", [True, False])
def test_command_line_prints_the_stages_and_the_changes(tmp_path: Path, changed) -> None:
    path = tmp_path / "deck.bdf"
    path.write_text((DECKS / "viewer_shells.bdf").read_text())
    p = _start(str(path))
    try:
        before = []
        for line in p.stdout:
            if line.startswith("Viewer running"):
                break
            before.append(line)
        assert "Find the modes" in "".join(before)
        if changed:
            assert post(line.split()[3] + "api/settings", THIN)[0] == 200
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=20)
    finally:
        p.kill()
    assert p.returncode == 0 and "Traceback" not in err
    assert ("changes made in the viewer" in out) == changed
    if changed:
        scope: dict[str, Any] = {}
        exec(out[out.index("import coleus"):], scope)  # it runs, also from another folder
        assert scope["settings"] == THIN and len(scope["results"]) == 3
