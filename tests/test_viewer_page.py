"""The viewer's page in a real browser, for what only shows there.

Needs Playwright (`pip install playwright`) and an installed Google Chrome; without them these tests are skipped.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.rust_only

coleus = pytest.importorskip("coleus")
playwright = pytest.importorskip("playwright.sync_api", reason="the tests of the viewer's page need Playwright")

from tests.test_viewer import CUBE, DECKS, UNFINISHED, UNSTABLE, WITHOUT_MASS, get, post, wait_for_solve  # noqa: E402

NONE = 0xFFFFFFFF
SHELLS = (DECKS / "viewer_shells.bdf").read_text()
Page = Any

# Counts the requests whose answers the page has not read yet, for `settled`.
COUNT_REQUESTS = """
window.pending = 0;
const counted = (f) => function (...args) {
  window.pending++;
  return f.apply(this, args).finally(() => { window.pending--; });
};
window.fetch = counted(window.fetch);
for (const name of ["json", "arrayBuffer"]) Response.prototype[name] = counted(Response.prototype[name]);
"""


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with playwright.sync_playwright() as p:
        try:
            # Drawing in software gives the same pixels on every computer, also without a GPU.
            b = p.chromium.launch(channel="chrome", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        except playwright.Error as e:
            pytest.skip(f"the tests of the viewer's page need Google Chrome: {e.message.splitlines()[0]}")
        yield b
        b.close()


@pytest.fixture
def show(browser) -> Iterator[Callable[..., Page]]:
    """Opens the page of a model, results or sweep, or another page of the viewer of `page`."""
    viewers, contexts = [], []

    def open_page(results: object = None, *, beside: Page = None) -> Page:
        if beside is None:
            viewers.append(coleus.viewer.show(results, block=False, open_browser=False))
        url = viewers[-1].url
        contexts.append(browser.new_context(viewport={"width": 1100, "height": 700}, reduced_motion="reduce"))
        page = contexts[-1].new_page()
        page.set_default_timeout(15_000)
        page.add_init_script(COUNT_REQUESTS)
        page.errors = []
        page.on("pageerror", lambda e: page.errors.append(e.message))
        page.goto(url)
        settled(page)
        return page

    yield open_page
    for c in contexts:
        c.close()
    for v in viewers:
        v.close()


def settled(page: Page) -> None:
    """Waits until the page has loaded all it wants, and has drawn it."""
    page.evaluate("window.quiet = 0")
    page.wait_for_function("""() => {
        const hidden = (id) => document.getElementById(id).hidden;
        const done = globalThis.nastranViewer?.state.mesh && window.pending === 0 && hidden("busy") && !nastranViewer.state.solving;
        window.quiet = done ? window.quiet + 1 : 0;
        return window.quiet > 4;
    }""", polling="raf")


def choose(page: Page, *titles: str, typed: str | None = None) -> None:
    """Goes through the lists of the palette. `typed` is the text for the last one, if not its title."""
    if not page.locator("#palette").is_visible():
        page.click("#open-palette")
    for i, title in enumerate(titles):
        page.fill("#palette input", typed if typed is not None and i == len(titles) - 1 else title)
        name = page.locator(".title", has_text=re.compile(f"^{re.escape(title)}$"))
        page.locator("#commands [role=option]").filter(has=name).first.click()


def enter(page: Page, value: str) -> None:
    """Answers the palette's question for a value."""
    page.locator("#palette p", has_text="Enter saves").wait_for()
    page.fill("#palette input", value)
    page.press("#palette input", "Enter")
    settled(page)


def close_palette(page: Page) -> None:
    page.keyboard.press("Escape")
    page.locator("#palette").wait_for(state="hidden")


def select(page: Page, title: str) -> None:
    """Selects "CQUAD4 #101" or "Grid #3"."""
    choose(page, title, typed=title.split("#")[1])
    settled(page)


def solve(page: Page) -> None:
    choose(page, "Solve for modes (SOL 103)")
    settled(page)


def panel(page: Page) -> dict[str, str]:
    """The rows in the panel of the selected element, as `{"MAT1 #1 E": "7e+10"}`."""
    return page.evaluate("""() => {
        const out = {};
        let heading = "";
        for (const e of document.querySelectorAll("#info h2, #info dt")) {
            if (e.tagName === "H2") heading = `${e.firstChild.textContent} `;
            else out[heading + e.textContent] = e.nextSibling.textContent;
        }
        return out;
    }""")


def state(page: Page, what: str) -> Any:
    return page.evaluate(f"nastranViewer.state.{what}")


def selected(page: Page) -> int:
    return page.evaluate("nastranViewer.view.uniforms.uSelected.value")


def error(page: Page) -> str | None:
    return page.evaluate("document.getElementById('error').hidden ? null : document.querySelector('#error span').textContent")


def info(page: Page) -> dict[str, Any]:
    return json.loads(get(page.url + "api/info")[2])


# Each test below has the finding of the review in reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW.md that it is for.

# --- what the panel shows -----------------------------------------------------------------------

def shells_sweep(**options: Any) -> object:
    model = coleus.read_bdf_str(SHELLS)
    return model.sweep({"MAT1 1": {"E": (2e10, 2e11)}}, **{"points": 3, "subcase": 1, **options})


# V2, high; reviewers' A2. In a sweep, the element panel kept the values of the point in which the element was
# selected. Trigger: select an element, then move the slider. E and G in the panel were then those of another point
# than the shape and frequency beside them, without any sign. Cause: only `select` fetched the values.
def test_element_panel_follows_the_point_of_a_sweep(show) -> None:
    page = show(shells_sweep())
    page.locator("#sweep input[type=range]").fill("0")
    select(page, "CQUAD4 #101")
    assert float(panel(page)["MAT1 #1 E"]) == 2e10
    page.locator("#sweep input[type=range]").fill("2")
    settled(page)
    assert float(panel(page)["MAT1 #1 E"]) == 2e11
    assert float(panel(page)["MAT1 #1 G"]) == pytest.approx(2e11 / 2.66, rel=1e-6)


# V2, high; reviewers' A3. The same with results of different runs: after a change of subcase the panel kept the
# property of the other run, and nothing else on the page shows that value.
def test_element_panel_follows_the_subcase(show) -> None:
    thick = SHELLS.replace("PSHELL,11,1,.01", "PSHELL,11,1,.05")
    runs = [coleus.run_bdf_str(deck)[0] for deck in (SHELLS, thick)]
    page = show(runs)
    select(page, "CQUAD4 #101")
    assert panel(page)["PSHELL #11 T"] == "0.01"
    page.select_option("#subcase", "1")
    settled(page)
    assert panel(page)["PSHELL #11 T"] == "0.05"


# V2, high; reviewers' A2 + A3. While the values of the new point are on their way, those of the old one must not
# stand there as if they were current, and answers that come late must not replace newer ones.
def test_element_panel_shows_no_values_of_another_point_meanwhile(show) -> None:
    page = show(shells_sweep())
    slider = page.locator("#sweep input[type=range]")
    slider.fill("0")
    select(page, "CQUAD4 #101")
    page.evaluate("""() => {
        const { fetch } = window;
        window.held = [];
        window.fetch = (url, ...rest) => fetch(url, ...rest).then((answer) => (
            url.includes("/element/") ? new Promise((resolve) => { window.held.push(() => resolve(answer)); }) : answer));
    }""")
    shown = "() => nastranViewer.state.shape && document.getElementById('mode-text').textContent"
    before = page.evaluate(shown)
    for k in ("1", "2"):
        slider.fill(k)
        page.wait_for_function(f"(before) => ({shown})() !== before && document.getElementById('busy').hidden", arg=before)
        before = page.evaluate(shown)
        for _ in range(5):  # as many frames for the shape to arrive
            page.evaluate("new Promise(requestAnimationFrame)")
        assert panel(page).get("MAT1 #1 E") is None, f"point {k} is shown with an old value"
    page.wait_for_function("window.held.length === 2")
    page.evaluate("window.held.reverse().forEach((resolve) => resolve())")
    settled(page)
    assert float(panel(page)["MAT1 #1 E"]) == 2e11


# V3, high; reviewers' A4. Numbers in the panel were rounded to 7 digits, IDs included. Trigger: any ID of 8 digits.
# "REFGRID 12345678" read 12345680, which can be another grid of the model, and nothing else says which one is meant.
# Cause: IDs come as plain numbers and went through the format for real values.
def test_long_ids_are_shown_in_full(show) -> None:
    deck = (DECKS / "viewer_lines.bdf").read_text()
    for old, new in [
        ("MAT1,1,", "MAT1,12345678,"), ("PBAR,1,1,", "PBAR,1,12345678,"), ("CONROD,6,4,7,1,", "CONROD,6,4,7,12345678,"),
        ("GRID,13,", "GRID,12345680,,9.,9.,0.\nGRID,12345678,"), ("RBE3,21,,13,", "RBE3,21,,12345678,"),
        ("CONM2,30,13,", "CONM2,30,12345678,"),
    ]:
        assert deck.count(old) == 1
        deck = deck.replace(old, new)
    page = show(coleus.read_bdf_str(deck))
    select(page, "RBE3 #21")
    assert panel(page)["Element REFGRID"] == "12345678"
    select(page, "CBAR #1")
    assert panel(page)["PBAR #1 MID"] == "12345678"
    assert panel(page)["MAT1 #12345678 E"] == "7e+10"  # moduli keep their exponent


# V15, low; reviewers' A13. With results that have no modes, every click on an element gave the error "mode 0 out of
# range". Trigger: an EIGRL range in which there is no mode. Cause: the energy of mode 0 was asked for if the model
# was solved, not if there is a mode.
def test_elements_can_be_selected_without_modes(show) -> None:
    deck = SHELLS.replace("EIGRL,1,,,4", "EIGRL,1,.001,.002")
    results = coleus.run_bdf_str(deck)[:1]
    assert results[0].result.n_modes == 0
    page = show(results)
    select(page, "CQUAD4 #101")
    assert error(page) is None
    assert not [row for row in panel(page) if row.startswith("Strain energy")]
    assert panel(page)["PSHELL #11 T"] == "0.01"


# --- two pages, and edits while something else goes on ---------------------------------------------

def set_value(page: Page, command: str, card: str, name: str, value: str) -> None:
    choose(page, command, card, name)
    enter(page, value)


# V4, medium; reviewers' A6 + F1. With two pages on one viewer, after one of them solved, the other showed its old
# frequencies with the new mode shapes, and said nothing. Cause: modes are asked for by number, whatever results the
# server has by then.
def test_page_notices_that_another_one_solved(show) -> None:
    first = show(coleus.run_bdf_str(SHELLS)[:1])
    second = show(beside=first)
    choose(second, "Solve settings", "Mass factor (WTMASS)")
    enter(second, "4")
    close_palette(second)
    old = info(first)["subcases"][0]["frequencies"]
    solve(second)
    new = info(first)["subcases"][0]["frequencies"]
    assert new[1] == pytest.approx(old[1] / 2, rel=1e-3)
    first.click("#next-mode")
    settled(first)
    assert state(first, "info.subcases[0].frequencies[1]") == new[1]
    assert float(first.locator("#mode-text").text_content().split()[0]) == pytest.approx(new[1], rel=1e-3)
    assert error(first) is None


# V4, medium; reviewers' A5 + F1. An edit in one page silently threw away those made in another. Trigger: two pages
# on one viewer, or one that was opened again while the old one is still there. The next solve was then of another
# model than intended. Cause: a page sends all settings it knows of, and these replace those on the server.
def test_edit_does_not_discard_that_of_another_page(show) -> None:
    first = show(coleus.read_bdf_str(SHELLS))
    second = show(beside=first)
    set_value(second, "Edit property", "PSHELL #11", "T", ".07")
    set_value(first, "Edit material", "MAT1 #1", "RHO", "2800")
    cards = info(first)["model"]["settings"]["cards"]
    assert cards.get("PSHELL 11") == {"T": 0.07}
    assert cards.get("MAT1 1") is None
    assert "meanwhile" in first.locator("#palette p.error").text_content()
    # The page has the present settings now, so the same once more is right.
    first.press("#palette input", "Enter")
    settled(first)
    assert info(first)["model"]["settings"]["cards"] == {"PSHELL 11": {"T": 0.07}, "MAT1 1": {"RHO": 2800}}


# V4, for the fix: this passed before it too. The server has new results up to 300 ms before the page that solved
# hears of it. What the page asks for in that time is out of date, which is not worth an error.
def test_own_solve_never_gives_an_error(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[:1])
    set_value(page, "Edit material", "MAT1 #1", "E", "28e10")
    close_palette(page)
    # Tell the page that the solve is still running, until it is let go.
    page.evaluate("""() => {
        const { fetch } = window;
        window.running = true;
        window.fetch = (url, options) => (window.running && url === "/api/solve" && !options
            ? Promise.resolve(new Response('{"state": "running", "fraction": 0.5}')) : fetch(url, options));
    }""")
    choose(page, "Solve for modes (SOL 103)")
    page.wait_for_function("nastranViewer.state.solving")
    assert wait_for_solve(page.url)["state"] == "done"
    page.click("#next-mode")
    page.wait_for_function("window.pending === 0 && nastranViewer.state.shape")
    set_value_while_solving(page)
    assert error(page) is None and not page.locator("#palette p.error").count()
    close_palette(page)
    page.evaluate("window.running = false")
    settled(page)
    assert error(page) is None
    new = info(page)["subcases"][0]["frequencies"]
    assert state(page, "info.subcases[0].frequencies") == new and state(page, "mode") == 1
    assert info(page)["model"]["settings"]["cards"] == {"MAT1 1": {"E": 28e10}, "PSHELL 11": {"T": 0.02}}


def set_value_while_solving(page: Page) -> None:
    choose(page, "Edit property", "PSHELL #11", "T")
    page.locator("#palette p", has_text="Enter saves").wait_for()
    page.fill("#palette input", ".02")
    page.press("#palette input", "Enter")
    page.locator("#commands [role=option].changed").first.wait_for()


def test_progress_panel_shows_the_stage_of_the_solve(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.evaluate("""() => {
        const { fetch } = window;
        const names = ["Build the matrices", "Constraints and reduction", "Find the modes", "Recover shapes, forces and stresses"];
        window.stages = (...times) => names.map((name, i) => [name, times[i]]);
        window.answer = { state: "running", fraction: 0.4, elapsed: 0.2, time: "0.2 s", stage: 2, stages: stages("1.1 s", "0.6 s", "3 min 05 s", ""),
            doing: "43 of 100 modes found, shift 2, iteration 17", phase: "READ", detail: "", subcase: 2, subcases: 3 };
        window.fetch = (url, options) => (window.answer && url === "/api/solve"
            ? Promise.resolve(new Response(JSON.stringify(window.answer))) : fetch(url, options));
    }""")
    choose(page, "Solve for modes (SOL 103)")
    page.wait_for_function("nastranViewer.state.solving")
    panel = page.locator("#progress")
    assert panel.is_hidden()  # too short to be worth it so far
    page.evaluate("Object.assign(window.answer, { elapsed: 187, time: '3 min 07 s' })")
    panel.wait_for()
    assert panel.locator("summary").inner_text().split() == ["Solving", "40", "%", "3", "min", "07", "s"]
    assert page.locator("#progress-subcase").inner_text() == "Subcase 2 of 3"
    assert panel.locator("li .time").all_text_contents() == ["1.1 s", "0.6 s", "3 min 05 s", ""]
    now = panel.locator("li[aria-current=step]")
    assert now.locator("span").first.inner_text() == "Find the modes"
    assert now.locator("p").inner_text() == "43 of 100 modes found, shift 2, iteration 17"
    # It stays closed while the solve goes on.
    panel.locator("summary").click()
    page.evaluate("Object.assign(window.answer, { stage: 3, doing: 'Forces, stresses and effective mass', stages: stages('1.0 s', '1.0 s', '3 min 10 s', '2.0 s') })")
    now.locator("p", has_text="Forces, stresses and effective mass").wait_for(state="attached")
    assert not now.locator("p").is_visible()
    page.evaluate("window.answer = null")
    settled(page)
    assert panel.is_hidden() and page.errors == []


# V13, low; reviewers' A5. An edit made while the page loads the results of a solve was lost from the page, and with
# the next edit also from the server. The window is short; here the mesh is kept back to be in it. Cause: `showModel`
# put the state from before the wait over the one from the edit.
def test_edit_while_results_are_loaded_is_kept(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.evaluate("""() => {
        const { fetch } = window;
        window.held = [];
        window.fetch = (url, ...rest) => fetch(url, ...rest).then((answer) => (
            window.held && url.includes("/mesh") ? new Promise((resolve) => { window.held.push(() => resolve(answer)); }) : answer));
    }""")
    choose(page, "Solve for modes (SOL 103)")
    page.wait_for_function("window.held.length === 1")
    choose(page, "Edit property", "PSHELL #11", "T")
    page.locator("#palette p", has_text="Enter saves").wait_for()
    page.fill("#palette input", ".07")
    page.press("#palette input", "Enter")
    page.locator("#commands [role=option].changed").first.wait_for()
    close_palette(page)
    page.evaluate("() => { const { held } = window; window.held = null; held.forEach((resolve) => resolve()); }")
    settled(page)
    assert state(page, "info.subcases[0].solved")
    assert state(page, "info.model.settings") == {"cards": {"PSHELL 11": {"T": 0.07}}}
    assert page.locator("#stale").is_visible()  # the results do not have it
    set_value(page, "Edit material", "MAT1 #1", "RHO", "2800")
    assert info(page)["model"]["settings"]["cards"] == {"PSHELL 11": {"T": 0.07}, "MAT1 1": {"RHO": 2800}}


# --- reading the file again, and other meshes -----------------------------------------------------

# V5, medium; reviewers' A7. After "Reload file", or a change to a subcase with another mesh, an element that nobody
# had selected was drawn as selected, without a panel to close. Trigger: select an element and remove another one
# from the file. Cause: the selection was dropped, but not the index that the shaders highlight.
def test_nothing_is_highlighted_after_the_mesh_changed(show, tmp_path: Path) -> None:
    path = tmp_path / "solids.bdf"
    deck = (DECKS / "viewer_solids.bdf").read_text()
    path.write_text(deck)
    page = show(path)
    select(page, "CPENTA #3")
    assert selected(page) == 2
    assert deck.count("CHEXA,1,1,1,2,3,4,5,6\n,7,8\n") == 1
    path.write_text(deck.replace("CHEXA,1,1,1,2,3,4,5,6\n,7,8\n", ""))
    choose(page, "Reload file")
    settled(page)
    assert state(page, "selection") is None and page.locator("#info").is_hidden()
    assert selected(page) == NONE


# V6, medium; reviewers' A8. After "Reload file" with the shape animated, going to an ID threw a TypeError and the
# camera did not move, for every ID until the next solve. Cause: `flyTo` looked at the control for the shape, which
# is hidden then but keeps its value, and not at whether there is a shape.
def test_going_to_an_id_works_after_a_reload_of_an_animated_model(show, tmp_path: Path) -> None:
    path = tmp_path / "solids.bdf"
    path.write_text((DECKS / "viewer_solids.bdf").read_text())
    page = show(path)
    solve(page)
    page.locator("input[name=shape][value=animated]").check(force=True)
    choose(page, "Reload file", "Reload, and drop 1 solve")
    settled(page)
    camera = "nastranViewer.view.camera.position.toArray()"
    before = page.evaluate(camera)
    select(page, "Grid #15")
    assert page.errors == []
    assert page.evaluate(camera) != before


def test_elements_that_share_an_id_are_told_apart(show) -> None:
    deck = SHELLS.replace("ENDDATA", "CONM2,101,13,,5.\nENDDATA")
    page = show(coleus.read_bdf_str(deck))
    for card in ("CONM2", "CQUAD4"):
        select(page, f"{card} #101")
        settled(page)
        assert page.evaluate("nastranViewer.state.selection.details.type") == card
        assert ("Element M" in panel(page)) == (card == "CONM2")
    assert page.errors == []


# V7, medium; reviewers' A9. After assigning a property to solids, the faces between the groups were still those of
# the old property. Trigger: assign a property to an element inside a block, and hide the rest: nothing was drawn,
# though the list said that the group has 1 element. Cause: the faces were only worked out again by the next solve.
def test_reassigned_solid_is_drawn_when_the_others_are_hidden(show) -> None:
    page = show(coleus.read_bdf_str(CUBE))
    page.locator("input[name=grouping][value=property]").check(force=True)
    select(page, "CHEXA #14")
    assert panel(page)["Not drawn"] == "inside the model"
    camera = "nastranViewer.view.camera.position.toArray()"
    place, first = page.evaluate(camera), "nastranViewer.state.groups.property.groups.find((g) => g.name === 'PSOLID #1')"
    page.evaluate(f"{first}.opacity = 0.5")
    choose(page, "Assign property", "PSOLID #2")
    choose(page, "Change 1 element", typed="14")
    settled(page)
    close_palette(page)
    faces = page.evaluate("Array.from(nastranViewer.state.mesh.tri_elem).filter((e) => e === 13).length")
    assert faces == 12
    assert "Not drawn" not in panel(page) and panel(page)["Property ID"] == "2"
    # The rest stays as it was.
    assert selected(page) == 13 and page.evaluate(camera) == place and page.evaluate(f"{first}.opacity") == 0.5
    page.locator("#groups li", has_text="PSOLID #1").locator(".slider").press("Enter")
    drawn = page.evaluate("""() => {
        const { view, state } = nastranViewer;
        view.fit(); // close enough that the grids are far from the middle
        const p = view.camera.position.clone().set(0, 0, 0).project(view.camera); // the middle of the block
        const { clientWidth: w, clientHeight: h } = view.canvas;
        const hit = view.pick(((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h);
        return hit && state.mesh.elem_ids[hit.element];
    }""")
    assert drawn == 14


# --- materials -----------------------------------------------------------------------------------

# V8, medium; reviewers' A10. The list of values of a MAT1 with a blank NU showed NU as if it were on the card, and G,
# which is on it, as "auto", which is the opposite of the file.
def test_the_blank_constant_of_a_material_is_the_one_marked_auto(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS.replace("MAT1,1,7.+10,,.33", "MAT1,1,7.+10,2.7+10,")))
    choose(page, "Edit material", "MAT1 #1")
    page.locator("#commands .title", has_text=re.compile("^NU$")).wait_for()
    rows = dict(page.evaluate("[...document.querySelectorAll('#commands [role=option]')].filter((r) => r.children.length > 1).map((r) => [...r.children].slice(0, 2).map((c) => c.textContent))"))
    assert (rows["E"], rows["G"], rows["NU"]) == ("7e+10", "2.7e+10", "0.2962963 auto")


# V8, for the fix: this passed before it too. A copy has all three constants, whichever of them was blank.
@pytest.mark.parametrize("card", ["7.+10,2.7+10,", ",2.7+10,.3"])
def test_copy_of_a_material_keeps_the_blank_constant(show, card) -> None:
    page = show(coleus.read_bdf_str(SHELLS.replace("MAT1,1,7.+10,,.33", f"MAT1,1,{card}")))
    choose(page, "Add material", "Copy MAT1 #1")
    enter(page, "7")
    copy = info(page)["model"]["settings"]["cards"]["MAT1 7"]
    e, g, nu = (copy.get(name) for name in ("E", "G", "NU"))
    assert None not in (e, nu) and info(page)["model"]["incomplete"] == {}
    assert (g or e / 2 / (1 + nu)) == pytest.approx(2.7e10) and e / 2 / (1 + nu) == pytest.approx(2.7e10)


# V17, low; reviewers' A15. MID4 of a PSHELL was dropped without notice when the property was copied. The original is
# refused by the solver, as it does not support MID4, while the copy was solved as if there were no coupling.
def test_copy_of_a_shell_property_keeps_mid4(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS.replace("PSHELL,11,1,.01,1,,1", "PSHELL,11,1,.01,1,,1,,\n,,,1")))
    choose(page, "Add property", "Copy PSHELL #11")
    enter(page, "20")
    assert info(page)["model"]["settings"]["cards"]["PSHELL 20"].get("MID4") == 1


# V18, low; reviewers' F3 + A19. For a model without mass, the checks gave a center of gravity at 0, 0, 0, and it was
# drawn there on the model.
def test_no_center_of_gravity_without_mass(show) -> None:
    page = show(coleus.read_bdf_str(WITHOUT_MASS))
    choose(page, "Model checks")
    settled(page)
    text = page.locator("#checks-list").inner_text()
    assert page.errors == [] and "Inertia matrix" in text
    assert "Center of gravity X" not in text and "Show the center of gravity" not in text
    assert state(page, "checks.get(0).cg") is None


# --- unstable modes ------------------------------------------------------------------------------

# V9, medium; reviewers' A11. A mode with a negative eigenvalue was shown as a plain "0 Hz" and its strain energy as
# "No strain energy" for all elements, so that nothing told that the model is unstable. Trigger: a negative
# stiffness. Cause: the page did not get the flag that the solver sets.
def test_unstable_modes_are_marked(show) -> None:
    page = show(coleus.run_bdf_str(UNSTABLE))
    texts = {
        "sidebar": page.locator("#mode-text").text_content(),
        "list": page.locator("#mode option").first.text_content(),
    }
    choose(page, "Mode overview")
    texts["overview"] = page.locator("#overview-modes tr").first.inner_text()
    page.select_option("#color", "energy")
    settled(page)
    legend = page.locator("#legend").inner_text()
    select(page, "CQUAD4 #1")
    texts["panel"] = panel(page)["Strain energy, mode 1"]
    assert {k: "unstable" in v.lower() for k, v in texts.items()} == dict.fromkeys(texts, True), texts
    assert "No strain energy" not in legend and "not defined" in legend.lower()
    page.click("#next-mode")
    settled(page)
    assert "Hz" in page.locator("#mode-text").text_content() and "No strain energy" in page.locator("#legend").inner_text()


# V9, medium; reviewers' A11. In a sweep, one unstable mode broke the bars of all modes in the Sensitivity tab: they
# take the logarithm of the frequency, so that it had "NaN %" and the widths of all bars were NaN too.
def test_sensitivities_with_an_unstable_mode(show) -> None:
    model = coleus.read_bdf_str(UNSTABLE)
    page = show(model.sweep({"MAT1 1": {"E": (6e10, 8e10)}}, points=3))
    assert state(page, "info.subcases[1].frequencies[0]") == 0
    page.locator("input[name=sweep-side][value=sensitivity]").check(force=True)
    texts = page.locator("#sweep .charts > div").nth(1).locator("svg text").all_text_contents()
    widths = page.evaluate("[...document.querySelectorAll('#sweep .bar')].map((b) => b.getAttribute('width'))")
    assert not [t for t in texts if "NaN" in t or "Infinity" in t], texts
    assert len(widths) == 3 and all(np.isfinite(float(w)) for w in widths), widths
    shares = texts[1::2]  # after the number of each mode
    assert shares[0] == "unknown"
    # Slightly above 100 %, as the spring takes the same from the stiffness at any E.
    assert all(100 <= float(share.split()[0]) < 110 for share in shares[1:]), shares
    assert "unstable" in page.locator("#mode-text").text_content().lower()


# V10, medium; reviewers' A16. With a narrow range of frequencies the ticks of the sweep's chart had 16 digits and were
# cut off at the left: a mode at 0.73 Hz was on an axis from "65012" to "99404". Cause: with fewer than two round
# values in the range, its ends were written out as they are.
def test_ticks_of_a_narrow_frequency_range_fit(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS).sweep({"MAT1 1": {"E": (6e10, 8e10)}}, points=3, subcase=1, settings={"modes": 1}))
    ticks = page.evaluate("""[...document.querySelectorAll("#sweep .plot")[0].querySelectorAll("text[text-anchor=end]")]
        .map((t) => [t.textContent, t.getBBox().x])""")
    f = [f for s in state(page, "info.subcases") for f in s["frequencies"]]
    assert len(ticks) == 2 and all(x >= 0 for _, x in ticks), ticks
    assert sorted(float(t) for t, _ in ticks) == pytest.approx([min(f) / 1.1, max(f) * 1.1], rel=0.01)


# --- pictures ------------------------------------------------------------------------------------

# Colors at the middle of an element in the copied picture, in the first frame of the GIF, or on the screen.
PIXEL = """async ([what, eid]) => {
    const { view, state } = nastranViewer;
    const e = state.mesh.elem_ids.indexOf(eid), grids = [...state.mesh.conn.subarray(state.mesh.conn_offset[e], state.mesh.conn_offset[e + 1])];
    const at = view.camera.position.clone().set(0, 0, 0), part = at.clone();
    for (const g of grids) at.add(view.gridPosition(g, part));
    at.divideScalar(grids.length).project(view.camera);
    let blob = new Promise((resolve) => {
        if (what === "copy") navigator.clipboard.write = async ([item]) => resolve(await item.getType("image/png"));
        if (what === "gif") { const { createObjectURL } = URL; URL.createObjectURL = (b) => { URL.createObjectURL = createObjectURL; resolve(b); return createObjectURL(b); }; }
        if (what === "screen") requestAnimationFrame(() => { view.canvas.toBlob(resolve); });
    });
    if (what === "copy") document.getElementById("copy-image").click();
    if (what === "gif") document.getElementById("save-gif").click();
    const image = await createImageBitmap(await blob);
    const canvas = new OffscreenCanvas(image.width, image.height), ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    return Array.from(ctx.getImageData(Math.round(((at.x + 1) / 2) * image.width), Math.round(((1 - at.y) / 2) * image.height), 1, 1).data);
}"""


# V11, medium; reviewers' A17 + B1. Copied pictures and GIFs colored by a result showed the selected element in yellow,
# which is the color of a high value in the legend of the same picture. Trigger: select an element with a low value
# and copy the image. Nobody who gets the picture can know that it is the selection.
@pytest.mark.parametrize("what", ["copy", "gif"])
@pytest.mark.parametrize("color", ["energy", "3"])
def test_selection_does_not_change_the_colors_of_results_in_pictures(show, what, color) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[:1])
    page.select_option("#color", color)
    settled(page)
    select(page, "CQUAD4 #101")
    marked = page.evaluate(PIXEL, [what, 101])
    page.click("#info button[aria-label='Clear selection']")
    settled(page)
    assert marked == page.evaluate(PIXEL, [what, 101]) and marked[3] == 255


# V11, for the fix: this passed before it too. Among group colors the selection cannot be taken for a value, so a
# picture keeps it, and so does the screen in any case.
def test_selection_stays_on_the_screen_and_in_pictures_of_groups(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[:1])
    select(page, "CQUAD4 #101")
    marked = page.evaluate(PIXEL, ["copy", 101])
    page.click("#info button[aria-label='Clear selection']")
    settled(page)
    assert marked != page.evaluate(PIXEL, ["copy", 101])
    page.select_option("#color", "energy")
    select(page, "CQUAD4 #101")
    for what in ("copy", "gif"):
        page.evaluate(PIXEL, [what, 101])
        assert selected(page) == state(page, "selection.element")


# --- failures -------------------------------------------------------------------------------------

def refuse(route: Any) -> None:
    route.fulfill(status=500, json={"error": "out of memory"})


# V12, medium; reviewers' F2 + A18. If a mode could not be loaded, the sidebar named it while the one before was still
# drawn. The panel then gave the energy of the old mode as that of the new one, and a GIF got the wrong name.
# Cause: the mode was changed before it was loaded, and not changed back.
def test_page_goes_back_to_the_mode_that_is_drawn(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[2:])
    page.select_option("#mode", "7")
    page.select_option("#color", "energy")
    settled(page)
    page.route(re.compile("/mode/"), refuse)
    page.click("#previous-mode")
    settled(page)
    assert error(page) == "out of memory"
    assert (page.locator("#mode-count").text_content(), state(page, "mode")) == ("Mode 8 of 10", 7)
    assert page.locator("#mode").input_value() == "7"
    page.unroute(re.compile("/mode/"))
    select(page, "CQUAD4 #102")
    percent = np.frombuffer(get(page.url + "api/0/energy/7?compute")[2], "<f4", offset=8)[1]
    assert float(panel(page)["Strain energy, mode 8"].split()[0]) == pytest.approx(percent, rel=1e-3)


# V12, medium; reviewers' F2 + A18. The same for a subcase, and for a point of a sweep.
@pytest.mark.parametrize("kind", ["subcase", "point"])
def test_page_goes_back_to_the_subcase_that_is_drawn(show, kind) -> None:
    page = show(shells_sweep() if kind == "point" else coleus.run_bdf_str(SHELLS))
    select(page, "CQUAD4 #101")
    before = state(page, "subcase"), page.locator("#mode-text").text_content(), panel(page)
    page.route(re.compile("/mode/"), refuse)
    if kind == "point":
        page.locator("#sweep input[type=range]").fill("2")
    else:
        page.select_option("#subcase", "2")
    settled(page)
    assert error(page) == "out of memory"
    assert (state(page, "subcase"), page.locator("#mode-text").text_content(), panel(page)) == before
    if kind == "point":
        assert page.locator("#sweep input[type=range]").input_value() == str(before[0])
    else:
        assert page.locator("#subcase").input_value() == "0"


# V19, low; reviewers' B21 + A20. Any TypeError while something was loaded was reported as "The viewer is no longer
# running.", though it was, which sends the user looking in the wrong place. Trigger: an error in the page itself, here
# from an answer without what the page expects. Cause: a failed connection was told by the type of the error alone.
def test_errors_of_the_page_are_not_taken_for_a_lost_server(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[:1])
    logged = []
    page.on("console", lambda m: logged.append(m.text) if m.type == "error" else None)
    page.evaluate("nastranViewer.state.meshes.clear()")
    page.route(re.compile("/tables"), lambda route: route.fulfill(json={}))
    page.click("#next-mode")
    settled(page)
    assert "undefined" in error(page)
    assert any("undefined" in text for text in logged)


# V19, for the fix: this passed before it too. A server that is gone is still reported as such, also if it goes
# while an answer is on its way.
def test_a_lost_server_is_reported(show, monkeypatch) -> None:
    from coleus.viewer._server import _Handler

    page = show(coleus.run_bdf_str(SHELLS)[:1])
    page.route(re.compile("/mode/"), lambda route: route.abort())
    page.click("#next-mode")
    settled(page)
    assert error(page) == "The viewer is no longer running."
    page.unroute(re.compile("/mode/"))
    page.click("#next-mode")
    settled(page)
    assert error(page) is None

    def half(self, status, body=b"", content_type="application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2])
        self.close_connection = True

    monkeypatch.setattr(_Handler, "_send", half)
    page.click("#next-mode")
    settled(page)
    assert error(page) == "The viewer is no longer running."


# The tests below are for the issues in section 2 of the review, on style and use.

def history(page: Page) -> None:
    choose(page, "Changes and solves")
    settled(page)


def set_thickness(page: Page, value: str) -> None:
    choose(page, "Edit property", "PSHELL #11", "T")
    enter(page, value)
    close_palette(page)


# --- changes: U2, U3, U4, U5 ----------------------------------------------------------------------

def test_changes_are_announced_listed_and_undone(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    modified = page.locator("#modified")
    assert modified.is_hidden()
    set_thickness(page, ".02")
    choose(page, "Edit material", "MAT1 #1", "E")
    enter(page, "8.+10")
    close_palette(page)
    assert modified.inner_text() == "Modified: 2 changes"
    solve(page)
    assert modified.is_visible()  # also while the results are up to date
    modified.click()
    rows = page.locator("#history-list ul:not(.runs) li")
    assert [r.split("\n") for r in rows.all_inner_texts()] == [
        ["PSHELL #11 T", "0.02", "file: 0.01", "Reset"], ["MAT1 #1 E", "8e+10", "file: 7e+10", "Reset"],
    ]  # fmt: skip
    rows.first.get_by_role("button", name="Reset").click()
    settled(page)
    assert rows.count() == 1 and list(info(page)["model"]["settings"]["cards"]) == ["MAT1 1"]
    page.keyboard.press("Meta+z" if page.evaluate("navigator.platform.startsWith('Mac')") else "Control+z")
    settled(page)
    assert rows.count() == 2
    page.get_by_role("button", name="Reset all").click()
    settled(page)
    assert modified.is_hidden() and page.errors == []
    page.get_by_role("button", name="Undo", exact=True).click()
    settled(page)
    assert modified.inner_text() == "Modified: 2 changes"


def test_only_the_edited_card_is_called_changed(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    choose(page, "Edit material", "MAT1 #1", "E")
    enter(page, "8.+10")
    close_palette(page)
    choose(page, "Edit property")
    assert page.locator("#commands [role=option]", has_text="PSHELL #11").inner_text().split() == ["PSHELL", "#11", "material", "changed", "›"]


def test_assigning_says_how_many_elements_change(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    of = page.evaluate("""() => { const { mesh: m } = nastranViewer.state; return Array.from(m.elem_ids, (id, e) => [id, m.properties[m.elem_prop[e]]?.[1]]); }""")
    have = sum(pid == 11 for _, pid in of)
    other = sum(pid == 12 for _, pid in of)
    assert have and other
    choose(page, "Assign property", "PSHELL #11")
    page.fill("#palette input", "1-99999")
    row = page.locator("#commands [role=option]").first.inner_text()
    assert f"Change {other} element" in row and f"{have} already ha" in row
    page.fill("#palette input", str(next(i for i, pid in of if pid == 11)))
    assert "Nothing to change" in page.locator("#commands [role=option]").first.inner_text()


def test_reading_the_file_again_asks_first(show, tmp_path: Path) -> None:
    path = tmp_path / "shells.bdf"
    path.write_text(SHELLS)
    page = show(path)
    set_thickness(page, ".02")
    choose(page, "Reload file", "Keep them")
    assert info(page)["model"]["settings"] != {}
    choose(page, "Reload file", "Reload, and drop 1 change")
    settled(page)
    assert info(page)["model"]["settings"] == {} and page.locator("#modified").is_hidden()


def test_changes_are_copied_as_python(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    set_thickness(page, ".02")
    text = page.evaluate("""() => new Promise((resolve) => {
        navigator.clipboard.write = async ([item]) => resolve(await (await item.getType("text/plain")).text());
        document.getElementById("open-palette").click();
        const input = document.querySelector("#palette input");
        input.value = "copy changes";
        input.oninput();
        document.querySelector("#commands [role=option]").click();
    })""")
    scope: dict[str, Any] = {}
    exec(text, scope)
    assert scope["settings"] == {"cards": {"PSHELL 11": {"T": 0.02}}}


# --- solves: U6, U14 ------------------------------------------------------------------------------

def test_solve_and_its_settings_have_buttons_until_solved(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.click("#solve-settings")
    choose(page, "Number of modes (ND)")
    enter(page, "2")
    close_palette(page)
    page.click("#solve")
    settled(page)
    assert page.locator("#unsolved").is_hidden() and page.locator("#mode option").count() == 2
    page.reload()
    settled(page)
    assert page.locator("#unsolved").is_hidden()


def test_deck_that_cannot_be_solved_says_why(show) -> None:
    page = show(coleus.read_bdf_str(UNFINISHED))
    assert info(page)["model"]["error"] in page.locator("#not-solvable").inner_text()
    assert page.locator("#solve").is_hidden() and page.locator("#solve-settings").is_hidden()


def test_clicking_a_solve_goes_back_to_it(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    solve(page)
    first = page.locator("#mode-text").inner_text()
    set_thickness(page, ".02")
    solve(page)
    second = page.locator("#mode-text").inner_text()
    assert first != second and page.locator("#run-shown").inner_text() == "Results: solve 2, 1 change"
    page.click("#run-shown")
    settled(page)
    runs = page.locator("#history .run")
    assert runs.count() == 2 and "nominal" in runs.nth(0).get_attribute("class") and "nominal" not in runs.nth(1).get_attribute("class")
    assert "PSHELL #11 T 0.02" in runs.nth(1).inner_text() and runs.nth(1).get_attribute("aria-current") == "true"
    rows = page.locator("#comparison tbody tr")
    assert rows.count() == page.locator("#mode option").count()
    assert all(0 <= float(r.split("\t")[-1]) <= 1 for r in rows.all_inner_texts())
    camera = page.evaluate("nastranViewer.view.camera.position.toArray()")
    runs.nth(0).click()
    settled(page)
    assert page.locator("#mode-text").inner_text() == first and info(page)["model"]["settings"] == {}
    assert page.locator("#modified").is_hidden() and page.locator("#stale").is_hidden()
    runs.nth(1).click()
    settled(page)
    assert page.locator("#mode-text").inner_text() == second and page.locator("#modified").is_visible()
    assert page.evaluate("nastranViewer.view.camera.position.toArray()") == camera
    rows.nth(1).click()
    settled(page)
    assert state(page, "mode") == 1 and rows.nth(1).get_attribute("aria-current") == "true"
    assert page.errors == []


# --- editing: U7, U8 ------------------------------------------------------------------------------

def test_card_headings_lead_to_their_values(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    select(page, "CQUAD4 #101")
    number = page.evaluate("nastranViewer.state.groups.property.groups.find((g) => g.name === 'PSHELL #11').count")
    assert page.locator("#info .users").first.inner_text() == f"used by {number} elements"
    page.click("#info button[aria-label='Edit PSHELL #11']")
    page.locator("#palette").wait_for()
    choose(page, "T")
    trail = page.locator("#palette nav")
    assert trail.inner_text().split("\n") == ["Commands", "PSHELL #11", "T"]
    enter(page, ".02")
    assert panel(page)["PSHELL #11 T"].startswith("0.02")
    choose(page, "T")
    trail.get_by_role("button", name="PSHELL #11").click()
    assert page.locator("#commands [role=option]").count() > 5
    trail.get_by_role("button", name="Commands").click()
    assert trail.is_hidden() and page.locator("#commands [role=option]", has_text="Edit property").count() == 1


# --- pictures: U9 ---------------------------------------------------------------------------------

def test_pictures_say_what_they_show(show, tmp_path: Path) -> None:
    path = tmp_path / "wing box.bdf"
    path.write_text(SHELLS)
    page = show(path)
    set_thickness(page, ".02")
    solve(page)
    pixels = """() => new Promise((resolve) => {
        const texts = [], { fillText } = CanvasRenderingContext2D.prototype;
        CanvasRenderingContext2D.prototype.fillText = function (text, ...rest) { texts.push(text); return fillText.call(this, text, ...rest); };
        navigator.clipboard.write = async ([item]) => {
            const image = await createImageBitmap(await item.getType("image/png"));
            CanvasRenderingContext2D.prototype.fillText = fillText;
            const ctx = new OffscreenCanvas(image.width, image.height).getContext("2d");
            ctx.drawImage(image, 0, 0);
            resolve({ texts, corner: Array.from(ctx.getImageData(image.width - 2, 2, 1, 1).data) });
        };
        document.getElementById("copy-image").click();
    })"""
    picture = page.evaluate(pixels)
    assert picture["corner"][3] == 0
    f = page.locator("#mode-text").inner_text()
    assert picture["texts"][-3:] == ["Viewer shells", f"Subcase 1: K6ROT 100, Mode 1, {f}", "Modified: 1 change from the file"]
    choose(page, "Picture options", "Dark background")
    page.locator("#commands .title", has_text="Caption").click()
    close_palette(page)
    picture = page.evaluate(pixels)
    assert picture["corner"] == [18, 22, 28, 255] and not any("Mode 1" in t for t in picture["texts"])
    page.evaluate("() => { navigator.clipboard.write = async () => { throw new Error('no'); }; }")
    with page.expect_download() as download:
        page.click("#copy-image")
    assert download.value.suggested_filename == "wing-box-subcase-1-mode-1.png"


# --- groups and layout: U10, U11 ------------------------------------------------------------------

def test_a_group_stands_out_while_it_is_pointed_at(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.locator("input[name=grouping][value=property]").check(force=True)
    alphas = """() => {
        const { view, state } = nastranViewer, { groups, of } = state.groups.property, data = view.uniforms.uElem.value.image.data;
        return Object.fromEntries(groups.map((g) => [g.name, data[4 * of.indexOf(g.index) + 3]]));
    }"""
    before = page.evaluate(alphas)
    assert set(before.values()) == {255}
    row = page.locator("#groups li", has_text="PSHELL #11")
    row.hover()
    page.wait_for_function(f"Object.values(({alphas})()).some((a) => a < 255)")
    during = page.evaluate(alphas)
    assert during.pop("PSHELL #11") == 255 and max(during.values()) < 40
    page.mouse.move(800, 400)
    page.wait_for_function(f"Object.values(({alphas})()).every((a) => a === 255)")
    # A click still hides the group.
    row.locator(".name").click(force=True)
    page.mouse.move(800, 400)
    page.wait_for_timeout(250)
    assert page.evaluate(alphas)["PSHELL #11"] == 0
    row.hover()
    row.get_by_role("button", name="Edit PSHELL #11").click()
    page.locator("#palette nav", has_text="PSHELL #11").wait_for()


@pytest.mark.parametrize("size", [(900, 600), (700, 500), (600, 700)])
def test_narrow_windows_leave_room_for_the_model(show, size) -> None:
    page = show(coleus.run_bdf_str(SHELLS))
    page.set_viewport_size({"width": size[0], "height": size[1]})
    choose(page, "Mode overview")
    settled(page)
    box = {name: page.locator(name).bounding_box() for name in ("#view", "#overview", "#actions", "#gizmo")}
    assert box["#view"]["width"] >= 300
    assert box["#overview"]["y"] >= box["#actions"]["y"] + box["#actions"]["height"]
    assert box["#actions"]["x"] + box["#actions"]["width"] <= box["#gizmo"]["x"]
    page.click("#close-overview")
    page.click("#hide-controls")
    page.wait_for_function("document.getElementById('view').clientWidth === innerWidth")
    page.click("#show-controls")
    assert page.locator("#controls").is_visible() and page.errors == []


# --- the rest: U12, U16, U20 ----------------------------------------------------------------------

def test_mode_and_track_are_told_apart(show) -> None:
    page = show(shells_sweep())
    page.evaluate("""() => {
        const { sweep, subcase } = nastranViewer.state;
        sweep.names.set(sweep.points[subcase].track[1], 7);
    }""")
    page.click("#next-mode")
    settled(page)
    assert "(track 7)" in page.locator("#mode-count").inner_text()
    page.click("#previous-mode")
    settled(page)
    assert "track" not in page.locator("#mode-count").inner_text()


def test_problems_are_counted_and_link_to_their_elements(show) -> None:
    deck = "\n".join(line for line in CUBE.splitlines() if not line.startswith(("PSOLID", "MAT1")))
    page = show(coleus.read_bdf_str(deck))
    warnings = json.loads(get(page.url + "api/0/checks")[2])["warnings"]
    more = [int(m[1]) for w in warnings if (m := re.match(r"(\d+) more elements", w))]
    assert more
    assert page.locator("#show-checks span").inner_text() == f"{len(warnings) - 1 + more[0]} problems"
    page.click("#show-checks")
    link = page.locator("#checks-list li button").first
    eid = int(link.inner_text())
    link.click()
    settled(page)
    assert page.evaluate("(() => { const { state } = nastranViewer; return state.mesh.elem_ids[state.selection.element]; })()") == eid


def test_saved_sweep_says_why_there_are_no_values(show, tmp_path: Path) -> None:
    coleus.viewer.save_sweep(shells_sweep(), tmp_path / "sweep")
    page = show(tmp_path / "sweep")
    select(page, "CQUAD4 #101")
    assert "saved sweep has no element values" in page.locator("#info").inner_text()


# --- nodal lines ----------------------------------------------------------------------------------

def _plate(n: int = 4, length: float = 1.0) -> str:
    """Plate of width 1, clamped along x = 0."""
    k = n + 1
    lines = ["SOL 103", "CEND", "METHOD = 1", "SPC = 1", "BEGIN BULK", "EIGRL,1,,,3", "MAT1,1,7.+10,,.33,2700.", "PSHELL,1,1,.01,1"]
    lines += [f"GRID,{j * k + i + 1},,{length * i / n},{j / n},0." for j in range(k) for i in range(k)]
    lines += [f"CQUAD4,{j * n + i + 1},1,{j * k + i + 1},{j * k + i + 2},{j * k + i + k + 2},{j * k + i + k + 1}" for j in range(n) for i in range(n)]
    lines += [f"SPC1,1,123456,{j * k + 1}" for j in range(k)]
    return "\n".join([*lines, "ENDDATA"])


# Colors where the displacement changes sign along a side of a triangle, and at the middle of the triangles that are
# far from there. Without the pixels at the outline of the plate.
NODAL = """async () => {
    const { view, state: { mesh } } = nastranViewer, component = view.uniforms.uComponent.value;
    document.querySelector("input[name=style]:checked").dispatchEvent(new Event("change")); // draws again, as only that frame can be read
    const blob = await new Promise((r) => requestAnimationFrame(() => view.canvas.toBlob(r)));
    const image = await createImageBitmap(blob), ctx = new OffscreenCanvas(image.width, image.height).getContext("2d");
    ctx.drawImage(image, 0, 0);
    const at = (p) => { p.project(view.camera); return [((p.x + 1) / 2) * image.width, ((1 - p.y) / 2) * image.height]; };
    const color = (p) => Array.from(ctx.getImageData(...at(p).map(Math.floor), 1, 1).data);
    const v = (g) => view.uniforms.uDisp.value.image.data[4 * g + component];
    const point = (g) => view.gridPosition(g, view.camera.position.clone());
    const zero = [], away = [];
    for (let t = 0; t < mesh.tris.length; t += 3) {
        const g = Array.from(mesh.tris.subarray(t, t + 3)), high = Math.max(...g.map(v)), low = Math.min(...g.map(v));
        for (let k = 0; k < 3; k++) {
            const a = g[k], b = g[(k + 1) % 3];
            if (Math.abs(v(a)) > 1e-6 && Math.abs(v(b)) > 1e-6 && v(a) * v(b) < 0) zero.push(color(point(a).lerp(point(b), v(a) / (v(a) - v(b)))));
        }
        const middle = point(g[0]).add(point(g[1])).add(point(g[2])).divideScalar(3);
        const mean = g.reduce((sum, i) => sum + v(i), 0) / 3;
        if (Math.abs(mean) > 0.3 * (high - low)) away.push(color(middle));
    }
    // Free grids that do not move. Not beside the support, where all of a triangle can be still.
    const still = [];
    for (let g = 0; g < mesh.nGrids; g++) if (g % 5 > 1 && Math.abs(v(g)) < 1e-6) still.push(g);
    return { zero, away, still: still.map((g) => color(point(g).lerp(point(g - 1), 0.1))) };
}"""


def test_nodal_line_is_drawn_where_the_displacement_is_zero(show) -> None:
    page = show(coleus.run_bdf_str(_plate()))
    page.evaluate("nastranViewer.view.view([0, 0, 1], true)")
    page.select_option("#color", "2")
    page.locator("input[name=style][value=nodal]").check(force=True)
    settled(page)

    def on_line(c: list[int]) -> bool:
        return c[0] > 180 and c[1] < 90

    def gray(c: list[int]) -> bool:
        return max(c[:3]) - min(c[:3]) < 15 and min(c[:3]) > 50  # software rendering puts edge color inside the faces

    legend = page.locator("#legend")
    # Bending: only the support is still.
    assert "Nodal line" in legend.inner_text() and "not change sign" in legend.inner_text()
    colors = page.evaluate(NODAL)
    assert not colors["zero"] and len(colors["away"]) > 10 and all(map(gray, colors["away"]))
    # Torsion: along the middle, where the edges of the elements are. Then bending again, across the elements.
    # The line is the same with the shape as it is, and at any instant of its motion.
    for mode in (1, 2):
        page.click("#next-mode")
        settled(page)
        assert state(page, "mode") == mode and "not change sign" not in legend.inner_text()
        for shape in ("deformed", "undeformed"):
            page.locator(f"input[name=shape][value={shape}]").check(force=True)
            settled(page)
            colors = page.evaluate(NODAL)
            assert len(colors["away"]) > 10 and all(map(gray, colors["away"]))
            assert all(map(on_line, colors["zero"]))
        if mode == 2:
            assert len(colors["zero"]) >= 4
        else:
            assert len(colors["still"]) == 3 and all(map(on_line, colors["still"]))
    # Magnitude is zero in single points at most.
    page.select_option("#color", "3")
    settled(page)
    assert page.locator("input[name=style][value=nodal]").is_disabled() and "Nodal" not in legend.inner_text()
    assert page.errors == []


# Colors at the points where the displacement of the given lines changes sign along a side of an element.
CROSSINGS = """async (key) => {
    const { view, state: { mesh } } = nastranViewer, u = view.uniforms, own = key === "own", c = own ? u.uComponent.value : key % 4;
    document.querySelector("input[name=style]:checked").dispatchEvent(new Event("change")); // draws again, as only that frame can be read
    const image = await createImageBitmap(await new Promise((r) => requestAnimationFrame(() => view.canvas.toBlob(r))));
    const ctx = new OffscreenCanvas(image.width, image.height).getContext("2d");
    ctx.drawImage(image, 0, 0);
    const data = (own ? u.uDisp : key < 4 ? u.uLinesA : u.uLinesB).value.image.data, v = (g) => data[4 * g + c];
    const out = [];
    for (let t = 0; t < mesh.tris.length; t += 3) for (let k = 0; k < 3; k++) {
        const a = mesh.tris[t + k], b = mesh.tris[t + ((k + 1) % 3)];
        if (!(Math.abs(v(a)) > 1e-6 && Math.abs(v(b)) > 1e-6 && v(a) * v(b) < 0)) continue;
        const p = view.gridPosition(a, view.camera.position.clone()).lerp(view.gridPosition(b, view.camera.position.clone()), v(a) / (v(a) - v(b))).project(view.camera);
        out.push(Array.from(ctx.getImageData(Math.floor(((p.x + 1) / 2) * image.width), Math.floor(((1 - p.y) / 2) * image.height), 1, 1).data));
    }
    return out;
}"""


def test_solves_have_nodal_lines_of_their_own_while_they_are_listed(show) -> None:
    def near(color: str, pixels: list[list[int]]) -> int:
        rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        return sum(all(abs(a - b) < 40 for a, b in zip(rgb, p)) for p in pixels)

    # A band across the plate has a property of its own, so that a change there moves the line of the third mode.
    deck = _plate(8).replace("PSHELL,1,1,.01,1", "PSHELL,1,1,.01,1\nPSHELL,2,1,.01,1")
    deck = re.sub(r"CQUAD4,(\d+),1,", lambda m: f"CQUAD4,{m[1]},{2 if int(m[1]) % 8 in (5, 6, 7, 0) else 1},", deck)
    page = show(coleus.read_bdf_str(deck))
    solve(page)
    for thickness in (".02", ".005"):
        choose(page, "Edit property", "PSHELL #2", "T")
        enter(page, thickness)
        close_palette(page)
        solve(page)
    page.evaluate("nastranViewer.view.view([0, 0, 1], true)")
    page.locator("label", has=page.locator("#edges")).click()
    page.select_option("#color", "2")
    page.locator("input[name=style][value=nodal]").check(force=True)
    page.evaluate("nastranViewer.state && document.querySelector('input[name=shape][value=undeformed]').click()")
    for _ in range(2):
        page.click("#next-mode")
    settled(page)
    count = "nastranViewer.view.uniforms.uLineCount.value"
    legend, marks = page.locator("#legend"), page.locator("#history .run .swatch:visible")
    assert page.evaluate(count) == 0 and "Nominal" not in legend.inner_text()

    page.click("#run-shown")
    settled(page)
    page.wait_for_function(f"{count} === 2")
    green, magenta, blue = "#1a7f37", "#d81b60", "#2563eb"
    text = legend.inner_text()
    assert "Nominal: mode" in text and "Solve 2: mode" in text and "Solve 3: mode 3" in text
    assert marks.count() == 3
    lines = [page.evaluate(CROSSINGS, key) for key in ("own", 0, 1)]
    for color, pixels in zip((blue, green, magenta), lines):
        assert len(pixels) >= 8 and near(color, pixels) >= 0.7 * len(pixels), (color, pixels)

    # Another solve on the screen: every solve keeps its color.
    page.locator("#history .run").nth(1).click()
    settled(page)
    page.wait_for_function(f"{count} === 2")
    assert "Solve 2: mode 3" in legend.inner_text()
    pixels = page.evaluate(CROSSINGS, "own")
    assert near(magenta, pixels) >= 0.7 * len(pixels) > 0

    # Only in this style, and only with the panel.
    page.locator("input[name=style][value=flat]").check(force=True)
    settled(page)
    assert "Solve 2" not in legend.inner_text() and marks.count() == 0
    page.locator("input[name=style][value=nodal]").check(force=True)
    page.wait_for_function(f"{count} === 2")
    page.click("#close-history")
    settled(page)
    assert page.evaluate(count) == 0 and "Solve 2" not in legend.inner_text()
    assert page.errors == []


def test_solves_without_a_similar_mode_have_no_nodal_line(show) -> None:
    page = show(coleus.read_bdf_str(_plate()))
    solve(page)
    choose(page, "Solve settings", "Number of modes (ND)")
    enter(page, "1")
    close_palette(page)
    solve(page)
    page.select_option("#color", "2")
    page.locator("input[name=style][value=nodal]").check(force=True)
    page.click("#run-shown")
    settled(page)
    page.wait_for_function("nastranViewer.view.uniforms.uLineCount.value === 1")
    page.locator("#history .run").nth(0).click()
    settled(page)
    page.click("#next-mode")
    settled(page)
    page.locator("#legend p", has_text="Without a line: solve 2 (no similar mode)").wait_for()
    assert page.evaluate("nastranViewer.view.uniforms.uLineCount.value") == 0
    assert page.locator("#history .run .swatch:visible").count() == 1 and page.errors == []


# --- findings of the second review ---------------------------------------------------------------
# The V-numbers from 20 on are those of reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW_ROUND2.md.

# V20, high; reviewers' A1. After every solve, and after going back to an earlier one, the subcase menu named the first
# subcase while the modes of another one were shown. Steps: results of three subcases, choose the third, change T of
# PSHELL 11, solve. Seen: `state.subcase` 2 and the 10 modes of subcase 3, below a menu that says "1: K6ROT 100". The
# first subcase could not be chosen directly either, as the menu already had it. Cause: filling a menu selects its first
# entry, and the subcase that was kept was not written back.
def test_subcase_menu_names_the_subcase_shown_after_a_solve(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS))

    def check() -> None:
        assert state(page, "subcase") == 2 and page.locator("#mode option").count() == 10
        assert page.locator("#subcase").input_value() == "2"
        assert page.locator("#subcase-text").text_content() == "3: Free"

    page.select_option("#subcase", "2")
    settled(page)
    check()
    set_thickness(page, ".02")
    solve(page)
    check()
    page.click("#run-shown")
    settled(page)
    page.locator("#history .run").nth(0).click()
    settled(page)
    check()
    page.click("#close-history")
    page.select_option("#subcase", "0")
    settled(page)
    assert state(page, "subcase") == 0 and page.locator("#subcase-text").text_content() == "1: K6ROT 100"


# V26, medium; reviewers' A6. Without a GPU, quads and the faces of hexa and penta elements were covered with black
# speckles. Steps: open viewer_solids.bdf in Chrome with software rendering, as in a virtual machine and in these tests,
# with the edges on. Seen: 45,497 of 80,518 pixels of the model were nearly black, against 1,326 on a GPU. Cause: where a
# face has a hidden diagonal, both edges of a `smoothstep` in the shader were 0, which GLSL leaves undefined.
def test_faces_have_no_black_speckles(show) -> None:
    page = show(coleus.read_bdf_file(DECKS / "viewer_solids.bdf"))
    drawn, dark = page.evaluate("""async () => {
        const { view } = nastranViewer;
        view.render();
        const c = new OffscreenCanvas(view.canvas.width, view.canvas.height), ctx = c.getContext("2d");
        ctx.drawImage(view.canvas, 0, 0);
        const { data } = ctx.getImageData(0, 0, c.width, c.height);
        let drawn = 0, dark = 0;
        for (let i = 0; i < data.length; i += 4) if (data[i + 3] > 200) {
            drawn++;
            if (data[i] + data[i + 1] + data[i + 2] < 200) dark++;
        }
        return [drawn, dark];
    }""")
    assert drawn > 20_000
    assert 0 < dark < 0.05 * drawn, f"{dark} of {drawn} pixels are nearly black"  # the edges are dark


# Keeps the answers about the model checks back, for `window.held` to let them go one by one.
HOLD_CHECKS = """() => {
    const { fetch } = window;
    window.held = [];
    window.fetch = (url, ...rest) => (url.includes("/checks") ? new Promise((resolve, reject) => {
        fetch(url, ...rest).then((answer) => { window.held.push({ resolve: () => resolve(answer), reject: () => reject(new Error("lost")) }); });
    }) : fetch(url, ...rest));
}"""


# V28, low; reviewers' A7. A late answer replaced newer model checks. Steps: a model that is not solved, model checks
# open, change T twice; the answer after the first change arrives last. Seen: the total mass went to the right value and
# back to that of the first change, and stayed. Cause: an answer was stored without asking whether it was still wanted.
# This was only ever seen with an answer that is held back, as here: the server takes seconds for the checks of a large
# model and answers in parallel, so the order is not guaranteed, but no natural case was found.
@pytest.mark.parametrize("late", ["resolve", "reject"])
def test_late_answer_does_not_replace_newer_model_checks(show, late) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    choose(page, "Model checks")
    settled(page)
    page.evaluate(HOLD_CHECKS)
    for k, thickness in enumerate((".02", ".03")):
        choose(page, "Edit property", "PSHELL #11", "T")
        page.locator("#palette p", has_text="Enter saves").wait_for()
        page.fill("#palette input", thickness)
        page.press("#palette input", "Enter")
        page.wait_for_function(f"window.held.length === {k + 1}")
        page.keyboard.press("Escape")
        page.locator("#palette").wait_for(state="hidden")
    right = json.loads(get(page.url + "api/0/checks")[2])["mass"]
    page.evaluate("window.held[1].resolve()")
    page.wait_for_function("nastranViewer.state.checks.has(0)")
    before = page.locator("#checks-list").inner_text()
    assert state(page, "checks.get(0).mass") == right
    page.evaluate(f"window.held[0].{late}()")
    settled(page)
    assert state(page, "checks.get(0).mass") == right
    assert page.locator("#checks-list").inner_text() == before and "Not available" not in before


# V28, for the fix: this passed before it too. The checks of results stay when the settings change, so an answer about
# them must not be dropped for that: nothing would ask for it again.
def test_checks_of_results_arrive_after_an_edit(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS))
    page.evaluate(HOLD_CHECKS)
    page.select_option("#subcase", "1")
    page.wait_for_function("window.held.length === 1")
    choose(page, "Edit property", "PSHELL #11", "T")
    page.locator("#palette p", has_text="Enter saves").wait_for()
    page.fill("#palette input", ".02")
    page.press("#palette input", "Enter")
    page.wait_for_function("nastranViewer.state.info.revision[0] === 1")
    page.evaluate("window.held[0].resolve()")
    page.wait_for_function("nastranViewer.state.checks.has(1)")


# V31, low; reviewers' B6. In a sweep in a window of 900x650 the panel of the selected element shrank to its heading: 49
# of its 532 px were visible. Steps: open a sweep in such a window and select an element. Cause: in a narrow view the
# panel left 300 px free, most of the height that the charts above leave to the view.
def test_element_panel_can_be_read_in_a_small_window_with_a_sweep(show) -> None:
    page = show(shells_sweep())
    for size in ({"width": 900, "height": 650}, {"width": 900, "height": 560}):
        page.set_viewport_size(size)
        select(page, "CQUAD4 #101")
        panel_box, view_box = page.locator("#info").bounding_box(), page.locator("#stage").bounding_box()
        # As much as there is below its top, up to the height of about six rows.
        room = view_box["y"] + view_box["height"] - panel_box["y"]
        assert panel_box["height"] >= min(140, room - 12) - 1, size
        assert panel_box["height"] <= room, size


def _error_map(page: Page) -> tuple[str, list[str]]:
    """The legend of the sweep's error map, and the colors of the points that were not solved fully."""
    page.locator("#sweep label", has_text="Error").click()
    settled(page)
    full = [p["full"] for p in info(page)["sweep"]["points"]]
    colors = page.evaluate("""() => {
        const { sweep } = nastranViewer.state;
        return [...document.querySelectorAll("#sweep .cell")].map((c) => [Number(c.getAttribute("x")), c.getAttribute("fill")]).sort((a, b) => a[0] - b[0]).map((c) => c[1]);
    }""")
    return page.locator("#sweep .charts p").last.inner_text(), [c for c, f in zip(colors, full) if not f]


# V32, low; reviewers' B19. If all errors of a sweep are tiny, the legend of its error map said "from 0 % or less (dark)
# to 0 % (bright)", and the map still ran up to bright yellow, as for a problem. Steps: a sweep of E of a model with one
# material, tab "Error". Seen: the brightest cell stood for an error of 9e-11. Cause: the scale always went up to the
# highest error, while errors below one in a million are written as 0 %.
def test_error_map_of_a_sweep_without_errors_has_one_color(show) -> None:
    deck = _plate()
    sweep = coleus.read_bdf_str(deck).sweep({"MAT1 1": {"E": (2e10, 2e11)}}, points=9, tolerance=1e-9)
    errors = sweep.frequency_errors.max(axis=1)
    assert 0 < errors.max() < 1e-6
    legend, colors = _error_map(show(sweep))
    assert len(colors) > 2 and len(set(colors)) == 1
    assert "0.0001 %" in legend and "bright" not in legend and "Dots: full solves." in legend


# V32, for the fix: this passed before it too. Errors that count have their scale as before.
def test_error_map_of_a_sweep_with_errors_has_a_scale(show) -> None:
    page = show(shells_sweep(points=9))
    page.evaluate("nastranViewer.state.sweep.points.forEach((p, i) => { if (!p.full) p.error = [1e-5 * (i + 1)]; })")
    legend, colors = _error_map(page)
    assert re.match(r"Worst mode, from 0\.00\d+ % or less \(dark\) to 0\.00\d+ % \(bright\)\. Dots: full solves\.", legend)
    assert len(set(colors)) == len(colors) > 2


# V32, low; reviewers' B19. With one error that counts among negligible ones, the lower end still read "0 % or less".
def test_error_map_starts_at_the_smallest_error_that_counts(show) -> None:
    page = show(shells_sweep(points=9))
    page.evaluate("nastranViewer.state.sweep.points.forEach((p, i) => { if (!p.full) p.error = [i % 2 ? 1e-9 : 2e-5]; })")
    legend, colors = _error_map(page)
    assert legend == "Worst mode, from 0.0001 % or less (dark) to 0.002 % (bright). Dots: full solves."
    assert len(set(colors)) == 2


# V33, low; reviewers' B26. If a picture or GIF could not be made, the reason only went to the console, also "The image is
# too large.", which was written for the user. Steps: make `toBlob` give null, as browsers do for a canvas that is too
# large, and copy the image; or make the download throw, and save a GIF. Seen: an uncaught error in the page, and no error
# box. Cause: neither the buttons nor the commands of the palette caught it.
@pytest.mark.parametrize("command", [False, True], ids=["button", "palette"])
@pytest.mark.parametrize(
    ("button", "title", "reason"),
    [("#copy-image", "Copy image", "The image is too large."), ("#save-gif", "Save GIF", "No room to save this.")], ids=["picture", "GIF"],
)
def test_a_picture_that_cannot_be_made_says_why(show, command, button, title, reason) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[:1])
    page.evaluate("""() => {
        HTMLCanvasElement.prototype.toBlob = (done) => done(null);
        navigator.clipboard.write = async ([item]) => { await item.getType("image/png"); }; // never the real clipboard
        HTMLAnchorElement.prototype.click = () => { throw new Error("No room to save this."); };
    }""")
    if command:
        choose(page, title)
    else:
        page.click(button)
    for _ in range(100):
        page.wait_for_timeout(100)
        if page.errors or error(page):
            break
    assert (error(page), page.errors) == (reason, [])
    assert page.locator(button).is_enabled()


# V27, low; reviewers' A5 and B2. In the solve history, the comparison and the legend of the nodal lines, unstable modes
# read "0 Hz", though the rest of the page says "Unstable" (V9). Steps: a plate with a negative stiffness; solve, change
# T, solve, open "Changes and solves" and look at the nodal lines. Seen: both solves headed "0 Hz", a row "Unstable, 1,
# 0", and "Nominal: mode 1, 0 Hz". Cause: the page got no flags for these solves, and wrote each frequency by itself.
def test_unstable_modes_are_marked_in_the_solves(show) -> None:
    page = show(coleus.read_bdf_str(UNSTABLE))
    solve(page)
    set_value(page, "Edit property", "PSHELL #1", "T", ".011")
    close_palette(page)
    solve(page)
    page.click("#run-shown")
    settled(page)
    page.select_option("#color", "2")
    page.locator("input[name=style][value=nodal]").check(force=True)
    settled(page)
    seen = {
        "solves": page.locator("#history .run .first").all_inner_texts(),
        "comparison": page.locator("#comparison tbody tr").first.inner_text().split("\t")[:4],
        "legend": re.findall(r"(?:Nominal|Solve 2): mode.*", page.locator("#legend").inner_text()),
    }
    assert seen == {
        "solves": ["Unstable", "Unstable"], "comparison": ["1", "Unstable", "1", "Unstable"],
        "legend": ["Nominal: mode 1, unstable", "Solve 2: mode 1, unstable"],
    }  # fmt: skip


# V27, low; reviewers' B2. The rigid-body modes of the reference solve read "0.000002664" beside "Rigid" for those of the
# solve shown. Steps: a free model; solve, change T, solve, open "Changes and solves". Cause: as above.
def test_rigid_modes_of_the_reference_solve_are_marked(show) -> None:
    page = show(coleus.run_bdf_str(SHELLS)[2:])
    set_thickness(page, ".02")
    solve(page)
    page.click("#run-shown")
    settled(page)
    rows = [r.split("\t") for r in page.locator("#comparison tbody tr").all_inner_texts()]
    assert [(r[1], r[3], r[4]) for r in rows[:6]] == [("Rigid", "Rigid", "")] * 6
    assert all(float(r[3]) > 0 for r in rows[6:])


def _square(cards: str = "PSHELL,1,1,.01,1,,1", n: int = 8) -> str:
    """Simply supported square plate. Its modes 2 and 3 have the same frequency."""
    k = n + 1
    lines = ["SOL 103", "CEND", "METHOD = 1", "BEGIN BULK", "EIGRL,1,,,6", "MAT1,1,7.+10,,.3,2700.", cards]
    lines += [f"GRID,{j * k + i + 1},,{i / n},{j / n},0.,,{126 if 0 < i < n and 0 < j < n else 1236}" for j in range(k) for i in range(k)]
    lines += [f"CQUAD4,{j * n + i + 1},1,{j * k + i + 1},{j * k + i + 2},{j * k + i + k + 2},{j * k + i + k + 1}" for j in range(n) for i in range(n)]
    return "\n".join([*lines, "ENDDATA"])


def _show_lines_of_mode_2(page: Page) -> None:
    page.click("#next-mode")
    page.select_option("#color", "2")
    page.locator("input[name=style][value=nodal]").check(force=True)
    page.click("#run-shown")
    settled(page)


# How alike the shape shown and that of the first other line are, in the displacement that has the nodal lines.
ALIKE = """() => {
    const u = nastranViewer.view.uniforms, c = u.uComponent.value, a = u.uDisp.value.image.data, b = u.uLinesA.value.image.data;
    let ab = 0, aa = 0, bb = 0;
    for (let i = 0; i < a.length; i += 4) { ab += a[i + c] * b[i]; aa += a[i + c] ** 2; bb += b[i] ** 2; }
    return ab ** 2 / (aa * bb);
}"""


# V23, medium; reviewers' A3 and B's round 2. The nodal lines of other solves were drawn from their shapes as they came
# out, which are any mix of each other if their frequencies are equal. Steps: a simply supported square plate; solve, set
# NSM of the PSHELL to 5, solve, and look at the nodal lines of mode 2. The added mass is uniform, so nothing moves.
# Seen: the two lines crossed at nearly a right angle beside a listed MAC of 1.00; the shapes as drawn had 0.01. Cause:
# the comparison turned such modes onto each other, and `run_mode` did not.
def test_nodal_lines_of_equal_frequencies_are_turned_onto_the_shown_mode(show) -> None:
    page = show(coleus.read_bdf_str(_square()))
    solve(page)
    set_value(page, "Edit property", "PSHELL #1", "NSM", "5")
    close_palette(page)
    solve(page)
    _show_lines_of_mode_2(page)
    page.wait_for_function("nastranViewer.view.uniforms.uLineCount.value === 1")
    assert page.locator("#comparison tbody tr").nth(1).inner_text().split("\t")[-1] == "1.00"
    assert page.evaluate(ALIKE) > 0.999
    # The line belongs to the mode shown: that of mode 3 is another one.
    page.click("#next-mode")
    settled(page)
    page.wait_for_function("nastranViewer.view.uniforms.uLineCount.value === 1")
    assert state(page, "mode") == 2 and page.evaluate(ALIKE) > 0.999


def _one_solve_with_a_pair(show: Callable[..., Page]) -> Page:
    """Solve 2 is of a plate that is 3 % stiffer in one direction, so only the nominal one has equal frequencies."""
    deck = _square("MAT8,2,7.+10,7.+10,.3,2.7+10,2.7+10,2.7+10,2700.\nPSHELL,1,2,.01,2,,2")
    page = show(coleus.read_bdf_str(deck))
    solve(page)
    set_value(page, "Edit material", "MAT8 #2", "E2", "7.2+10")
    close_palette(page)
    solve(page)
    pair = info(page)["model"]["runs"][0]["frequencies"][0][1:3]
    assert pair[0] == pytest.approx(pair[1], rel=1e-9)
    _show_lines_of_mode_2(page)
    return page


# V23, medium; reviewers' A3 and B's round 2. The same if only the other solve has equal frequencies. Steps: as above, but
# E2 of the material goes up by 3 %, which separates modes 2 and 3. Seen: the shapes as drawn had a MAC of 0.92; with
# another change they are as far apart as in the test above.
def test_nodal_line_of_a_solve_with_equal_frequencies_is_turned_onto_a_single_mode(show) -> None:
    page = _one_solve_with_a_pair(show)
    page.wait_for_function("nastranViewer.view.uniforms.uLineCount.value === 1")
    assert page.evaluate(ALIKE) > 0.99


# V23, medium; reviewers' A3 and B's round 2. If only the solve on the screen has equal frequencies, its own shapes are
# any mix, and the definite ones of the other solve cannot be turned onto them. Steps: as above, then go back to the
# nominal solve. Seen: a line of solve 2, which is not at the place where the line shown would go to. Now there is no line,
# and the legend says why.
def test_no_nodal_line_if_only_the_solve_shown_has_equal_frequencies(show) -> None:
    page = _one_solve_with_a_pair(show)
    page.locator("#history .run").nth(0).click()
    settled(page)
    page.wait_for_function("window.pending === 0")
    assert "Without a line: solve 2 (equal frequencies in the solve shown)" in page.locator("#legend").inner_text()
    assert page.evaluate("nastranViewer.view.uniforms.uLineCount.value") == 0
    # The first mode is alone, and has its line.
    page.click("#previous-mode")
    settled(page)
    page.wait_for_function("nastranViewer.view.uniforms.uLineCount.value === 1")
    assert page.errors == []


# Column of two CHEXA of an orthotropic material, whose stiff axis is along the column only because of CORDM.
ORTHOTROPIC = """SOL 103
CEND
METHOD = 1
SPC = 1
BEGIN BULK
EIGRL,1,,,4
CORD2R,5,0,0.,0.,0.,1.,0.,0.
,0.,0.,1.
SPC1,1,123456,1,2,3,4
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,3.
GRID,6,,1.,0.,3.
GRID,7,,1.,1.,3.
GRID,8,,0.,1.,3.
GRID,9,,0.,0.,6.
GRID,10,,1.,0.,6.
GRID,11,,1.,1.,6.
GRID,12,,0.,1.,6.
MAT9,1,1.+11,3.+9,3.+9,0.,0.,0.,1.+10
,3.+9,0.,0.,0.,1.+10,0.,0.,0.
,5.+9,0.,0.,5.+9,0.,5.+9,1600.
MAT9,2,1.+11,3.+9,3.+9,0.,0.,0.,1.+10
,3.+9,0.,0.,0.,1.+10,0.,0.,0.
,5.+9,0.,0.,5.+9,0.,5.+9,1600.
PSOLID,1,1,5
CHEXA,1,1,1,2,3,4,5,6
,7,8
CHEXA,2,1,5,6,7,8,9,10
,11,12
ENDDATA
"""


# V21, medium; reviewers' A2. Copies of a PSOLID lost CORDM without a word, so an identical copy had other frequencies.
# Steps: a PSOLID with CORDM 5 and a MAT9; "Copy PSOLID #1", assign the copy to all elements and solve; or, in the panel
# of CHEXA 1, choose the equal MAT9 #2 for "Only CHEXA #1". Seen: 29.9 Hz became 10.1 Hz in the reviewer's run of the
# second. Cause: the page made copies from the values that can be edited, and CORDM is not one of them.
@pytest.mark.parametrize("how", ["copy", "only this element"])
def test_copy_of_a_solid_property_keeps_cordm(show, how) -> None:
    model = coleus.read_bdf_str(ORTHOTROPIC)
    expected = model.solve()[0].result.frequencies_hz
    page = show(model)
    if how == "copy":
        choose(page, "Add property", "Copy PSOLID #1")
        enter(page, "2")
        close_palette(page)
        choose(page, "Assign property", "PSOLID #2")
        choose(page, "All elements of PSOLID #1", typed="PSOLID #1")
    else:
        select(page, "CHEXA #1")
        page.locator("#info button.id", has_text=re.compile("^1$")).last.click()
        choose(page, "MAT9 #2", "Only CHEXA #1")
    settled(page)
    if page.locator("#palette").is_visible():
        close_palette(page)
    solve(page)
    assert error(page) is None and "PSOLID 2" in info(page)["model"]["properties"]
    assert info(page)["subcases"][0]["frequencies"] == pytest.approx(list(expected), rel=1e-6)
    # Copied out of the viewer, the changes give the same.
    assert model.solve(info(page)["model"]["settings"])[0].result.frequencies_hz == pytest.approx(expected, rel=1e-6)


# V30, low; reviewers' A9. A card with a value that the solver takes and the rules for editing do not could not be
# copied. Steps: "Copy MAT1 #1" of a MAT1 with E 7.+10 and G 2.+10, from which NU follows as 0.75, or with NU 0.6 or RHO
# -1. on the card. Seen: "NU must be above -1 and at most 0.5." and "RHO must be 0 or above.", and no new card. Cause: a
# copy was sent as if each of its values had been typed.
@pytest.mark.parametrize(("card", "name", "value"), [("7.+10,2.+10,,2700.", "NU", 0.75), ("7.+10,,.6,2700.", "NU", 0.6), ("7.+10,,.33,-1.", "RHO", -1.0)])
def test_card_with_unusual_values_can_be_copied(show, card, name, value) -> None:
    page = show(coleus.read_bdf_str(SHELLS.replace("MAT1,1,7.+10,,.33,2700.", f"MAT1,1,{card}")))
    choose(page, "Add material", "Copy MAT1 #1")
    page.locator("#palette p", has_text="Enter saves").wait_for()
    page.fill("#palette input", "7")
    page.press("#palette input", "Enter")
    settled(page)
    assert page.locator("#palette p.error").count() == 0, page.locator("#palette p.error").text_content()
    values = {v["name"]: v["value"] for v in json.loads(get(page.url + "api/card/MAT1/7")[2])[0]["values"]}
    assert values[name] == pytest.approx(value)
    # What is typed is still checked.
    choose(page, name)
    enter(page, "-2")
    assert f"{name} must be" in page.locator("#palette p.error").text_content()


# V21 and V30, for the fix, written after it. A copy must not change without notice after it was made: neither when its
# source is edited, reset or removed later, nor by undo and redo. A copy of a copy is as whole as the first.
def test_copies_do_not_depend_on_their_source(show) -> None:
    page = show(coleus.read_bdf_str(ORTHOTROPIC.replace("MAT9,2,1.+11", "MAT9,2,2.+11")))

    def copy(source: str, pid: str) -> None:
        choose(page, "Add property", f"Copy PSOLID #{source}")
        enter(page, pid)
        close_palette(page)

    def solid(pid: int) -> dict[str, Any]:
        """All that is on the card, also what cannot be edited."""
        settings = info(page)["model"]["settings"]
        cards = {"CHEXA 1": {"PID": pid}}
        values = model.element_info(1, {**settings, "cards": {**settings.get("cards", {}), **cards}})["property"]["values"]
        return {name: int(v) for name, v in values}

    model = coleus.read_bdf_str(ORTHOTROPIC.replace("MAT9,2,1.+11", "MAT9,2,2.+11"))
    choose(page, "Edit property", "PSOLID #1", "MID", "MAT9 #2")
    settled(page)
    close_palette(page)
    copy("1", "2")
    copy("2", "3")
    assert solid(1) == solid(2) == solid(3) == {"MID": 2, "CORDM": 5}
    # The source goes back to the values of the file, and the first copy is removed.
    choose(page, "Edit property", "PSOLID #1", "Reset to the file's values")
    settled(page)
    close_palette(page)
    assert solid(1) == {"MID": 1, "CORDM": 5} and solid(2) == solid(3) == {"MID": 2, "CORDM": 5}
    choose(page, "Edit property", "PSOLID #2", "Remove PSOLID #2")
    settled(page)
    close_palette(page)
    settings = info(page)["model"]["settings"]
    assert solid(3) == {"MID": 2, "CORDM": 5} and list(settings["added"]) == list(settings["copied"]) == ["PSOLID 3"]
    # Back through all of it, and forward again.
    steps = 5
    for _ in range(steps):
        choose(page, "Undo last change")
        settled(page)
    assert info(page)["model"]["settings"] == {}
    for _ in range(steps):
        choose(page, "Redo")
        settled(page)
    assert info(page)["model"]["settings"] == settings
    choose(page, "Edit property", "Reset all properties, materials and elements")
    settled(page)
    assert info(page)["model"]["settings"] == {} and error(page) is None and page.errors == []


# V21, for the fix, written after it. The plies of a copied PCOMP come with it, and their number can be changed.
def test_copy_of_a_composite_has_its_plies(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))

    def values(pid: int) -> dict[str, Any]:
        return {v["name"]: v["value"] for v in json.loads(get(f"{page.url}api/card/PCOMP/{pid}")[2])[0]["values"]}

    choose(page, "Add property", "Copy PCOMP #12")
    enter(page, "20")
    assert values(20) == values(12) and "Ply 4 T" in values(20)
    for n in ("3", "5"):
        choose(page, "Number of plies")
        enter(page, n)
        assert sum(name.endswith(" T") for name in values(20)) == int(n)
        assert values(20)["Ply 3 THETA"] == values(12)["Ply 3 THETA"]
    # The fourth is a new one, not that of the source again.
    assert values(20)["Ply 4 T"] is None and info(page)["model"]["incomplete"]["PCOMP 20"]


# V24, medium; reviewers' A4. Results that were solved with changes in Python were called "Nominal", "Values of the file",
# and the panel said "None. The model is as in the file." Steps: show(model.solve({"cards": {"PSHELL 11": {"T": 0.02}}}))
# for a file with T 0.01, open "Changes and solves". Later edits then had "file: 0.02". The causes are at the test in
# test_viewer_history.py.
def test_results_with_changes_from_python_say_so(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS).solve({"cards": {"PSHELL 11": {"T": 0.02}}})[:1])
    assert page.locator("#modified").inner_text() == "Modified: 1 change"
    assert page.locator("#run-shown").inner_text() == "Results: solve 1, 1 change"
    page.click("#modified")
    settled(page)
    text = page.locator("#history-list").inner_text()
    assert "file: 0.01" in text and "as in the file" not in text and "Values of the file" not in text and "Nominal" not in text
    assert "PSHELL #11 T 0.02" in page.locator("#history .run").inner_text()
    page.get_by_role("button", name="Reset all").click()
    settled(page)
    solve(page)
    runs = page.locator("#history .run").all_inner_texts()
    assert len(runs) == 2 and "Values of the file" in runs[1]
    page.click("#open-palette")
    page.fill("#palette input", "Reload file")
    assert page.locator("#commands .title", has_text="Reload file").count() == 0  # there is no path to read it from


# --- style and UX of the second review -------------------------------------------------------------
# The U-numbers from 24 on are those of reviews/NASTRAN_VIEWER_ADVERSARIAL_REVIEW_ROUND2.md.

# U24. Small changes of frequency read "−0.0 %", and tables dropped zeros at the end, so "2.7" stood above "2.832".
def test_frequencies_have_four_digits_and_small_changes_show(show) -> None:
    page = show(coleus.read_bdf_str(_plate()))
    texts = page.evaluate("""async () => {
        const { changeInPercent: change, frequency } = await import("/common.js");
        return {
            changes: [[99.9688, 100], [100, 100], [100 + 1e-9, 100], [112.34, 100], [100.996, 100], [50, 100]].map((c) => change(...c)),
            frequencies: [2.7, 2.832, 0, 1234.5, 12345.6, 9999.9, 0.05].map((f) => frequency(f, false, false)),
        };
    }""")
    assert texts["changes"] == ["−0.031 %", "0 %", "0 %", "+12.3 %", "+1.0 %", "−50.0 %"]
    assert texts["frequencies"] == ["2.700", "2.832", "0", "1235", "12350", "10000", "0.05000"]
    solve(page)
    set_value(page, "Edit property", "PSHELL #1", "T", ".010001")
    close_palette(page)
    solve(page)
    history(page)
    for row in page.locator("#comparison tbody tr").all_inner_texts():
        assert re.fullmatch(r"\+0\.0\d\d %", row.split("\t")[4]), row


# How much of the free width and of the height the model at rest takes, where its middle is in pixels from the left, and
# whether all of it is in the window.
EXTENT = """() => {
    const { view, state: { mesh } } = nastranViewer, p = view.camera.position.clone(), { clientWidth: w, clientHeight: h } = view.container;
    const scale = view.scaleNow, xs = [], ys = [];
    view.setScale(0);
    for (let g = 0; g < mesh.nGrids; g++) { view.gridPosition(g, p).project(view.camera); xs.push((p.x + 1) / 2 * w); ys.push((1 - p.y) / 2 * h); }
    view.setScale(scale);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return { width: (x1 - x0) / w, height: (y1 - y0) / h, x0, x1, inside: x0 >= 0 && x1 <= w && y0 >= 0 && y1 <= h };
}"""


# U26. "Fit" put a sphere around the model in the window, so a long model used 40 % of its width at most.
def test_fit_uses_the_window(show) -> None:
    page = show(coleus.read_bdf_str(_plate(length=10.0)))
    for angle in ("Isometric", "From −Y", "From +Z", "From −X"):
        choose(page, "Change view angle", angle)
        settled(page)
        extent = page.evaluate(EXTENT)
        assert extent["inside"]
        if angle != "From −X":  # there it is a line from the end, with nothing to fit
            assert max(extent["width"], extent["height"]) > 0.7, (angle, extent)
    # Also after the window has changed, unless the user has zoomed.
    choose(page, "Change view angle", "From +Z")
    page.set_viewport_size({"width": 760, "height": 700})
    settled(page)
    extent = page.evaluate(EXTENT)
    assert extent["inside"] and extent["width"] > 0.7


# U26, for the fix: the shape at its largest amplitude stays in the window, as pictures and GIFs have the same view.
def test_fit_leaves_room_for_the_motion(show) -> None:
    page = show(coleus.run_bdf_str(_plate(length=3.0)))
    page.locator("#amplitude").fill("50")
    for direction in ([1, -1, 1], [0, -1, 0]):
        page.evaluate("(d) => { nastranViewer.view.view(d); nastranViewer.view.fit(); }", direction)
        settled(page)
        assert page.evaluate("""() => {
            const { view, state: { mesh } } = nastranViewer, p = view.camera.position.clone();
            let largest = 0;
            for (const sign of [1, -1]) {
                view.setScale(sign * mesh.size / 2);
                for (let g = 0; g < mesh.nGrids; g++) { view.gridPosition(g, p).project(view.camera); largest = Math.max(largest, Math.abs(p.x), Math.abs(p.y)); }
            }
            return largest;
        }""") <= 1


# U27. The panel of the element covers the right of the view, and neither "Fit" nor "Find element" knew of it.
def test_fit_and_find_center_the_model_beside_the_panel(show) -> None:
    page = show(coleus.run_bdf_str(_plate(length=10.0)))
    page.set_viewport_size({"width": 1440, "height": 800})
    settled(page)
    select(page, "CQUAD4 #6")
    left = page.evaluate("document.getElementById('info').getBoundingClientRect().left - document.getElementById('view').getBoundingClientRect().left")
    middle = page.evaluate("""() => {
        const { view } = nastranViewer, p = view.controls.target.clone().project(view.camera);
        return (p.x + 1) / 2 * view.container.clientWidth;
    }""")
    assert middle == pytest.approx(left / 2, abs=2)
    choose(page, "Fit the model in the window")
    settled(page)
    extent = page.evaluate(EXTENT)
    assert extent["inside"] and extent["x1"] < left
    # What is clicked is still what is there.
    for e in (0, 5, 15):
        x, y = page.evaluate("""(e) => {
            const { view, state: { mesh } } = nastranViewer, p = view.camera.position.clone(), sum = p.clone().set(0, 0, 0);
            const grids = mesh.conn.subarray(mesh.conn_offset[e], mesh.conn_offset[e + 1]);
            for (const g of grids) sum.add(view.gridPosition(g, p));
            sum.divideScalar(grids.length).project(view.camera);
            return [(sum.x + 1) / 2 * view.container.clientWidth, (1 - sum.y) / 2 * view.container.clientHeight];
        }""", e)
        assert page.evaluate("([x, y]) => nastranViewer.view.pick(x, y)", [x, y]) == {"element": e}
    page.get_by_role("button", name="Clear selection").click()
    choose(page, "Fit the model in the window")
    settled(page)
    assert page.evaluate("nastranViewer.view.shift") == 0


# U28. One label per cell of the window was drawn at its point, not in the cell, so labels lay over each other and a
# half-covered ID read as another number.
@pytest.mark.parametrize("shape", ["deformed", "animated"])
def test_labels_do_not_cover_each_other(show, shape) -> None:
    page = show(coleus.run_bdf_str(_plate(24)))
    page.locator("#grid-labels").check(force=True)
    page.locator("#element-labels").check(force=True)
    page.locator(f"input[name=shape][value={shape}]").check(force=True)
    boxes = page.evaluate("""async () => {
        const { labels, drawLabels } = await import("/labels.js");
        const { ctx } = labels, out = [];
        labels.stale = true;
        labels.time = -Infinity;
        for (const [name, tag] of [["fillText", false], ["fillRect", true]]) {
            ctx[name] = (...args) => {
                if (tag) out.push([args[0], args[1], args[0] + args[2], args[1] + args[3]]);
                else if (ctx.fillStyle === "#ffffff") { const w = ctx.measureText(args[0]).width / 2; out.push([args[1] - w, args[2] - 8, args[1] + w, args[2]]); }
            };
        }
        drawLabels(performance.now(), false);
        delete ctx.fillText;
        delete ctx.fillRect;
        return { boxes: out, grids: labels.grids.length, elements: labels.elements.length };
    }""")
    b = np.array(boxes["boxes"])
    assert boxes["grids"] > 20 and boxes["elements"] > 20 and len(b) == boxes["grids"] + boxes["elements"]
    x, y = (np.minimum(b[:, None, k + 2], b[None, :, k + 2]) - np.maximum(b[:, None, k], b[None, :, k]) for k in (0, 1))
    meets = (x > 0.01) & (y > 0.01)
    assert meets.sum() == len(b)  # each only with itself


# U29. The answer that drops everything was preselected, so Enter twice lost all changes and solves for good.
def test_enter_twice_does_not_reload(show, tmp_path: Path) -> None:
    path = tmp_path / "shells.bdf"
    path.write_text(SHELLS)
    page = show(path)
    set_thickness(page, ".02")
    page.click("#open-palette")
    page.fill("#palette input", "Reload file")
    page.keyboard.press("Enter")
    page.keyboard.press("Enter")
    settled(page)
    assert info(page)["model"]["settings"] != {}


# U30. IDs without an element were ignored in silence, and the list of changes did not say which elements were changed.
def test_assigning_reports_unknown_ids_and_lists_the_elements(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    ids = sorted(page.evaluate("Array.from(nastranViewer.state.mesh.elem_ids)"))
    first = [i for i in ids if element_property(page, i) == 11]
    choose(page, "Assign property", "PCOMP #12")
    rows = page.locator("#commands [role=option]")
    page.fill("#palette input", f"{first[0]}, 90001, 95000-95010")
    assert "Change 1 element" in rows.first.inner_text() and "no element 90001, 95000–95010" in rows.first.inner_text()
    page.fill("#palette input", "90001")
    assert "Nothing to change" in rows.first.inner_text() and "no element 90001" in rows.first.inner_text()
    # The gaps in a range are normal.
    page.fill("#palette input", f"{first[0]}-{first[-1]}")
    assert "no element" not in rows.first.inner_text()
    rows.first.click()
    settled(page)
    close_palette(page)
    page.click("#modified")
    settled(page)
    text = page.locator("#history-list ul:not(.runs) li").inner_text()
    assert "PCOMP #12" in text and "file: PSHELL #11" in text and f"#{first[0]}" in text
    page.get_by_role("button", name=f"#{first[1]}", exact=True).click()
    settled(page)
    assert page.locator("#info strong").inner_text() == f"CQUAD4 #{first[1]}"


def element_property(page: Page, eid: int) -> int:
    return page.evaluate("(id) => { const { mesh: m } = nastranViewer.state; return m.properties[m.elem_prop[m.elem_ids.indexOf(id)]]?.[1]; }", eid)


# U32 and U40. "Copy changes" from the palette, and undo and redo with the keyboard, gave no sign of what they did.
def test_commands_without_a_place_of_their_own_say_what_they_did(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.evaluate("navigator.clipboard.write = async () => {}")
    notice = page.locator("#notice")
    set_thickness(page, ".02")
    mod = "Meta" if page.evaluate("navigator.platform.startsWith('Mac')") else "Control"
    choose(page, "Copy changes")
    notice.get_by_text("Changes copied as Python code").wait_for()
    page.keyboard.press(f"{mod}+z")
    notice.get_by_text("Undone: PSHELL #11 T").wait_for()
    page.keyboard.press(f"{mod}+Shift+z")
    notice.get_by_text("Redone: PSHELL #11 T").wait_for()
    page.wait_for_function("document.getElementById('notice').textContent === ''")


# U36. The button that cancels a solve read "× Solving… 28 %", and as a live region it was read out every 0.3 s.
def test_a_solve_is_cancelled_with_a_button_that_says_so(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    page.evaluate("""() => {
        const { fetch } = window;
        window.said = [];
        window.answer = { state: "running", fraction: 0.28, elapsed: 5, time: "5.0 s", stage: 0, stages: [["Build the matrices", "5.0 s"]],
            doing: "", phase: "", detail: "", subcase: 1, subcases: 1 };
        window.fetch = (url, options) => {
            if (url === "/api/solve/cancel") window.answer = { state: "cancelled" };
            return url.startsWith("/api/solve") ? Promise.resolve(new Response(JSON.stringify(window.answer))) : fetch(url, options);
        };
        new MutationObserver(() => window.said.push(document.getElementById("solve-status").textContent)).observe(document.getElementById("solve-status"), { childList: true });
    }""")
    choose(page, "Solve for modes (SOL 103)")
    cancel = page.locator("#progress").get_by_role("button", name="Cancel", exact=True)
    cancel.wait_for()
    assert page.locator("#progress-percent").inner_text() == "28 %"
    assert page.evaluate("document.querySelector('#progress [role=status], #progress [aria-live]')") is None
    page.locator("#progress summary").click()
    assert cancel.is_visible()  # also with the stages closed
    cancel.click()
    settled(page)
    assert page.locator("#progress").is_hidden() and page.evaluate("window.said") == ["Solving", "Cancelled"]


# U38. Properties and materials were not found by their ID, and "Solve now" was preselected above the values of a card.
def test_the_palette_finds_cards_by_id(show) -> None:
    page = show(coleus.read_bdf_str(SHELLS))
    titles = page.locator("#commands .title")
    page.click("#open-palette")
    for typed, expected in (("PCOMP 12", ["PCOMP #12"]), ("mat8 #2", ["MAT8 #2"]), ("material 1", ["MAT1 #1"]), ("pid 11", ["PSHELL #11"])):
        page.fill("#palette input", typed)
        assert titles.all_inner_texts()[: len(expected)] == expected
    page.fill("#palette input", "2")
    assert {"Grid #2", "MAT8 #2"} <= set(titles.all_inner_texts())
    page.fill("#palette input", "pshell 11")
    page.keyboard.press("Enter")
    page.locator("#commands .title", has_text=re.compile("^T$")).wait_for()
    assert page.locator("#commands [aria-selected=true] .title").inner_text() == "MID1"
    assert titles.all_inner_texts()[-1] == "Solve now"
    close_palette(page)
    choose(page, "Solve settings")
    assert page.locator("#commands [aria-selected=true] .title").inner_text() != "Solve now"


# U41. The inertia matrix did not say its point, axes and sign, the energy behind the percentage had no name, and round-off
# of the center of gravity was shown as "-0.000001086".
def test_mass_and_energy_say_what_they_are(show) -> None:
    page = show(coleus.run_bdf_str(_plate(length=10.0)))
    page.evaluate("""() => {
        const { fetch } = window;
        window.fetch = async (url, ...rest) => {
            const answer = await fetch(url, ...rest);
            return url.includes("/checks") ? new Response(JSON.stringify({ ...await answer.json(), wtmass: 2, cg: [5.0000000001, 0.5, -0.000001086] })) : answer;
        };
        nastranViewer.state.checks.clear();
    }""")
    page.click("#next-mode")
    page.select_option("#color", "energy")
    settled(page)
    page.evaluate("import('/checks.js').then((m) => m.loadChecks())")
    choose(page, "Model checks")
    settled(page)
    text = page.locator("#checks-list").inner_text()
    assert "About the center of gravity, in basic axes, before WTMASS." in text and "minus sign" in text
    cg = page.locator("#checks-list dd").all_inner_texts()[2:5]
    assert cg == ["5", "0.5", "0"]
    select(page, "CQUAD4 #1")
    assert re.fullmatch(r"[\d.]+ % \(energy .+\)", panel(page)["Strain energy, mode 2"])


# U44. A deck without TITLE was headed by its file name until it was solved, and then by "NASTRAN SOL 103".
def test_the_title_is_that_of_the_deck_or_the_name_of_its_file(show, tmp_path: Path) -> None:
    title = "document.getElementById('title').textContent"
    path = tmp_path / "wing.bdf"
    path.write_text(_plate())
    page = show(path)
    assert page.evaluate(title) == "wing.bdf"
    solve(page)
    assert page.evaluate(title) == "wing.bdf"
    choose(page, "Solve settings", "Title")
    enter(page, "Wing")
    close_palette(page)
    solve(page)
    assert page.evaluate(title) == "Wing"
    page = show(coleus.read_bdf_str(_plate()))
    assert page.evaluate(title) == ""
    solve(page)
    assert page.evaluate(title) == "" and "NASTRAN SOL 103" not in page.locator("body").inner_text()
