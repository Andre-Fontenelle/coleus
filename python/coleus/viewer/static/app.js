// Puts the page together: loading, solving, moving through the results, colors, camera and events.
// The parts with a panel or a task of their own are in the other files; state.js has what they share.

import * as THREE from "three";
import { dropChecks, loadChecks, showChecks, showMarks } from "./checks.js";
import { $, checked, count, el, frequency, runName, short } from "./common.js";
import { NONE, getJson, loadEnergy, loadMesh, loadMode, postJson, sameMesh } from "./data.js";
import {
  NEW_MATERIALS, NEW_PROPERTIES, addOptions, assignCommand, cardCommand, elementOptions, materialOptions, propertyOptions, settingOptions,
} from "./editing.js";
import { makeGroups, regroup, showGroups, showShares, toggleAll } from "./groups.js";
import { copyChanges, markLines, markRow, showHistory, step } from "./history.js";
import { showInfo } from "./info.js";
import { drawLabels, labels, point } from "./labels.js";
import { createPalette, describeKeys } from "./palette.js";
import { dropLines, runColor, runLines } from "./nodal.js";
import { PERIOD, PICTURE_OPTIONS, copyImage, saveGif } from "./pictures.js";
import { showProgress } from "./progress.js";
import { COLOR, FLAT, NODAL, RAMPS, STYLE } from "./scene.js";
import {
  app, canEdit, canSolve, current, energyUsable, hasEnergies, isDrawnMode, isRigid, isSolved, isSolving, isUnstable, state, view,
} from "./state.js";

/** Components below this fraction of the mode's peak are round-off. */
const NEGLIGIBLE = 1e-6;
/** The panels between the sidebar and the view. At most one is open. */
const PANELS = ["history", "overview", "checks"];
let dirty = true;
let latest = 0;

const redraw = () => { dirty = true; };
const relabel = () => { dirty = labels.stale = true; };

function showError(e) {
  console.error(e);
  const close = el("button", { type: "button", textContent: "×", ariaLabel: "Close", onclick: () => { $("error").hidden = true; } });
  $("error").replaceChildren(el("span", { textContent: e.message }), close);
  $("error").hidden = false;
}

// ---- loading ------------------------------------------------------------------------------

/** Run a loading step; its result is dropped if a newer step started meanwhile. `failed` is called after an error. */
async function load(text, step, failed) {
  const ticket = ++latest;
  const stale = () => ticket !== latest;
  $("busy").textContent = text;
  // Fast loads show no message, to avoid flicker.
  const timer = setTimeout(() => { if (!stale()) $("busy").hidden = false; }, 120);
  try {
    await step(stale);
    if (!stale()) $("error").hidden = true;
  } catch (e) {
    if (stale()) return;
    if (e.outdated) return void await catchUp().catch(showError);
    showError(e);
    failed?.();
  } finally {
    clearTimeout(timer);
    if (!stale()) $("busy").hidden = true;
  }
}

/** The sign of a mode is arbitrary: keep the one that is most like the shape shown before. */
function alignSign(shape, before) {
  let dot = 0;
  for (let i = 0; i < shape.disp.length; i++) if (i % 4 !== 3) dot += shape.disp[i] * before.disp[i];
  if (dot >= 0) return;
  for (let i = 0; i < shape.disp.length; i++) if (i % 4 !== 3) shape.disp[i] = -shape.disp[i];
  for (let k = 0; k < 3; k++) [shape.lowest[k], shape.highest[k]] = [-shape.highest[k], -shape.lowest[k]];
}

/** Selects the subcase and mode that are still drawn, after another could not be loaded. */
function goBack() {
  if (!state.drawn || isDrawnMode()) return;
  Object.assign(state, state.drawn);
  $("subcase").value = state.subcase;
  showModes();
  showInfo();
}

/** Bring mesh, mode shape and energy in line with the selected subcase, mode and coloring. */
const refresh = () => load("Loading…", async (stale) => {
  const { subcase, mode, meshes, info: { revision } } = state;
  const key = current().mesh;
  if (!meshes.has(key)) meshes.set(key, await loadMesh(key, revision));
  const shape = current().frequencies.length ? await loadMode(subcase, mode, revision) : null;
  if (stale()) return;
  if (state.mesh !== meshes.get(key)) {
    state.mesh = meshes.get(key);
    flight = null;
    const same = view.setMesh(state.mesh); // which fits another model in the window
    labels.face = new Uint8Array(state.mesh.nElems);
    labels.grids = labels.elements = [];
    const before = same ? state.groups : null;
    state.groups = { type: makeGroups("type", before?.type), property: makeGroups("property", before?.property) };
    if (!same) select(null);
    showGroups();
    if (state.checks.has(subcase)) showChecks(); // it links to elements and grids
    showMarks();
    applyCut();
  }
  if (state.sweep && shape && state.shape) alignSign(shape, state.shape);
  state.shape = shape;
  state.energy = null;
  state.drawn = { subcase, mode };
  if (shape) view.setMode(shape);
  applyColor();
  showInfo();
  if (state.selection?.element !== undefined && state.selection.subcase !== subcase) select(state.selection);
  relabel();
  if (!shape) return;
  const wanted = $("color").value === "energy";
  // Without `wanted` this only fetches energies that were computed before.
  if (wanted) $("busy").textContent = "Computing strain energies…";
  const energy = await loadEnergy(subcase, mode, wanted, revision);
  if (stale()) return;
  state.energy = energy;
  applyColor();
  showInfo();
}, goBack);

function showModes() {
  const { frequencies, rigid, unstable } = current();
  $("mode").replaceChildren(...frequencies.map((f, i) =>
    el("option", { value: i, textContent: `${i + 1}: ${short(f)} Hz${rigid[i] ? " (rigid body)" : unstable[i] ? " (unstable)" : ""}` })));
  state.mode = Math.min(state.mode, Math.max(0, frequencies.length - 1));
  showTitle();
  $("subcase-text").textContent = $("subcase").selectedOptions[0].textContent;
  for (const part of document.querySelectorAll(".results")) part.hidden = !isSolved();
  $("save-gif").hidden = !isSolved();
  $("unsolved").hidden = isSolved();
  const { error } = state.info.model;
  $("solve").hidden = $("solve-settings").hidden = Boolean(error);
  $("not-solvable").hidden = !error;
  $("not-solvable").textContent = error ? `This cannot be solved: ${error}` : "";
  showOverview();
  showMode();
  loadChecks();
}

function showMode() {
  const { frequencies, rigid } = current();
  const { mode } = state, count = frequencies.length;
  $("mode").value = mode;
  $("mode-count").textContent = count ? `Mode ${mode + 1} of ${count}${state.sweep?.trackNote(state.subcase, mode) ?? ""}` : "Mode";
  $("mode-text").textContent = !count ? "none" : rigid[mode] ? "Rigid body" : isUnstable() ? "Unstable" : `${short(frequencies[mode])} Hz`;
  $("previous-mode").disabled = mode === 0;
  $("next-mode").disabled = mode >= count - 1;
  markMode();
  markRow();
  state.sweep?.update(state.subcase, mode);
}

/** Shows mode `mode` of point `point` of a sweep. */
function goToPoint(point, mode) {
  if (point === state.subcase) return setMode(mode);
  $("subcase").value = state.subcase = point;
  state.mode = mode;
  showModes();
  showInfo();
  refresh();
}

function setMode(mode) {
  state.mode = mode;
  showMode();
  refresh();
}

// ---- solving -------------------------------------------------------------------------------

/** Solves the model on the server and shows its modes. The model can be used meanwhile. */
async function solve(start = true) {
  if (isSolving()) return;
  let ran = start;
  /** What cannot be done meanwhile. */
  const block = (on) => {
    state.solving = on;
    if (!on) showProgress(null);
    $("solve").disabled = $("solve-again").disabled = on;
    showHistory();
  };
  try {
    let status = await (start ? postJson("/api/solve") : getJson("/api/solve"));
    if (start) $("error").hidden = true;
    $("cancel-solve").disabled = false;
    $("cancel-solve").textContent = "Cancel";
    while (status.state === "running") {
      ran = true;
      if (!isSolving()) {
        block(true);
        $("solve-status").textContent = "Solving"; // for screen readers, which need not hear of every step
      }
      showProgress(status);
      await new Promise((resolve) => { setTimeout(resolve, 300); });
      status = await getJson("/api/solve");
    }
    if (isSolving()) block(false);
    if (ran) $("solve-status").textContent = { done: "Solved", cancelled: "Cancelled" }[status.state] ?? "";
    if (status.state === "failed" && ran) throw new Error(`Not solved: ${status.error}`);
    if (status.state === "done" && ran) await showModel(await getJson("/api/info"));
  } catch (e) {
    showError(e);
  } finally {
    if (isSolving()) block(false);
  }
}

async function cancelSolve() {
  $("cancel-solve").disabled = true;
  $("cancel-solve").textContent = "Cancelling…";
  await postJson("/api/solve/cancel").catch(() => {}); // `solve` notices if the server is gone
}

/** Replaces what is shown, after solving or reading the file again. */
async function showModel(info) {
  const mesh = await loadMesh(0, info.revision).catch((e) => { if (!e.outdated) throw e; });
  // It may have been edited or solved while that was loaded.
  if (!mesh || state.info.revision.some((n, i) => n > info.revision[i])) return catchUp();
  // Normally it is the same, and keeping it leaves the camera, groups and selection as they are.
  state.meshes = new Map([[0, state.mesh && sameMesh(state.mesh, mesh) ? state.mesh : mesh]]);
  dropLines();
  dropChecks();
  Object.assign(state, { info, subcase: Math.min(state.subcase, info.subcases.length - 1), shape: null, energy: null, drawn: null });
  if (!isSolved()) $("overview").hidden = true;
  showSubcases();
  await refresh();
  regroup();
  const { element, grid } = state.selection ?? {};
  if (state.selection) select(grid === undefined ? { element } : { grid }); // its properties may have changed
}

/** Shows the present state of the server, which another page can have changed. */
const catchUp = async () => showModel(await getJson("/api/info"));

/** Reads the file again, after asking if that loses something. */
async function reloadFile() {
  const { changes, runs } = state.info.model;
  const lost = [changes.length && count(changes.length, "change"), runs.length && count(runs.length, "solve")].filter(Boolean).join(" and ");
  if (!lost) return readFile();
  return palette.open([{
    title: "Reload file", prompt: `This drops ${lost} and cannot be undone`,
    options: [{ title: "Keep them", run: () => {} }, { title: `Reload, and drop ${lost}`, run: readFile }],
  }]);
}

async function readFile() {
  try {
    await showModel(await postJson("/api/reload"));
    $("error").hidden = true;
  } catch (e) {
    showError(e);
  }
}
// ---- solution settings -----------------------------------------------------------------------

/** Keeps `settings`, which differ from the deck, for the next solve. Throws if they are not valid, or outdated. */
async function changeSettings(settings) {
  const info = await postJson("/api/settings", settings, state.info.revision).catch(async (e) => {
    if (e.outdated) await catchUp();
    throw e;
  });
  return takeInfo(info);
}

/** Brings the page in line with `info`, in which only the settings are new. */
async function takeInfo(info) {
  const grouping = ({ regrouped, settings }) => JSON.stringify([regrouped, Object.keys(settings.added ?? {})]);
  const regrouped = grouping(info.model) !== grouping(state.info.model);
  const solids = (model) => JSON.stringify(model.regrouped.filter(([, title]) => title.startsWith("PSOLID ")));
  const faces = solids(info.model) !== solids(state.info.model);
  state.info.model = info.model;
  // The rest of `info` can be about newer results, which `solve` is about to show.
  state.info.revision = [info.revision[0], state.info.revision[1]];
  if (regrouped) regroup();
  if (state.selection?.element !== undefined) select(state.selection); // its panel lists the values
  if (!isSolved()) {
    if (!info.subcases[0].solved) state.info.subcases[0].title = info.subcases[0].title;
    dropChecks();
    loadChecks();
  }
  showTitle();
  if (faces) { // other ones are between groups now
    state.meshes = new Map();
    await refresh();
  }
}
/** Title of the page, and whether the results are out of date. */
function showTitle() {
  $("title").textContent = current().title;
  $("stale").hidden = !state.info.model.stale;
  showHistory();
}

function showSubcases() {
  const { subcases } = state.info;
  $("subcase").replaceChildren(...subcases.map((s, i) => el("option", { value: i, textContent: s.name })));
  $("subcase").value = state.subcase; // a menu that is filled selects its first entry
  $("subcase-row").hidden = Boolean(state.sweep) || subcases.length < 2;
  showModes();
}

// ---- mode overview ---------------------------------------------------------------------------

/** One cell with a share of the model's mass in percent; null if the model has none in that direction. */
function massCell(percent) {
  if (percent === null) return el("td", { className: "small", textContent: "–", title: "The model has no mass in this direction" });
  const small = percent < 0.05;
  const cell = el("td", { className: small ? "mass small" : "mass", textContent: small ? "0" : percent.toFixed(1) });
  cell.style.setProperty("--share", Math.min(100, percent));
  return cell;
}

/** Fills the table with the modes of the current subcase. */
function showOverview() {
  if ($("overview").hidden) return;
  const { frequencies, rigid, unstable, mass_percent: mass } = current();
  const sums = [0, 1, 2, 3, 4, 5].map((k) => {
    let sum = 0;
    return mass.map((row) => (row[k] === null ? null : (sum += row[k])));
  });
  const running = checked("mass") === "total";
  $("overview-modes").replaceChildren(...frequencies.map((f, i) => el("tr", { onclick: () => setMode(i) },
    el("td", {}, el("button", { type: "button", textContent: i + 1, ariaLabel: `Show mode ${i + 1}` })),
    el("td", { textContent: frequency(f, rigid[i], unstable[i]) }),
    ...sums.map((s, k) => massCell(running ? s[i] : mass[i][k])))));
  $("overview-sum").replaceChildren(el("td", { colSpan: 2, textContent: "All modes" }),
    ...sums.map((s) => el("td", { textContent: (s.at(-1) ?? null) === null ? "–" : s.at(-1).toFixed(1) })));
}

/** Highlights the current mode in the table, and scrolls to it. */
function markMode() {
  if ($("overview").hidden) return;
  const { rows } = $("overview-modes");
  for (const row of rows) row.removeAttribute("aria-current");
  rows[state.mode]?.setAttribute("aria-current", "true");
  rows[state.mode]?.scrollIntoView({ block: "nearest" });
}

/** Opens one of the panels beside the view, or none. */
function openPanel(name) {
  for (const id of PANELS) $(id).hidden = id !== name;
  $("show-checks").setAttribute("aria-expanded", name === "checks");
  $("modified").setAttribute("aria-expanded", name === "history");
  if (!state.info) return;
  showHistory();
  showOverview();
  markMode();
  showMarks();
  if (state.mesh) applyColor(); // the solves have their nodal lines on the model while they are listed
}

const togglePanel = (name) => openPanel($(name).hidden ? name : null);

// ---- color and legend -----------------------------------------------------------------------

function applyColor() {
  const u = view.uniforms;
  const choice = $("color").value;
  const { shape, energy } = state;
  const signed = ["0", "1", "2"].includes(choice);
  // Magnitude and strain energy are never negative, so the other styles have no use there.
  for (const input of document.querySelectorAll('input[name="style"]')) input.disabled = !signed;
  $("style").hidden = choice === "group";
  if (!signed) document.querySelector('input[name="style"][value="gradient"]').checked = true;
  const style = STYLE[checked("style").toUpperCase()];
  u.uStyle.value = style;

  const legend = [];
  if (choice === "group" || !shape) {
    u.uColorMode.value = COLOR.GROUP;
  } else if (choice === "energy") {
    const usable = energyUsable();
    u.uColorMode.value = COLOR.ENERGY;
    u.uRange.value = usable ? energy.max : 0;
    view.setEnergy(usable ? energy.percent : null);
    const title = el("div", { className: "with-action" }, el("strong", { textContent: "Strain energy" }));
    if (usable) {
      title.append(el("button", { type: "button", id: "find-element", title: "Select the element with the highest strain energy in this mode, and zoom in on it", onclick: findElement },
        el("span", { textContent: "Find element" })));
    }
    legend.push(title);
    if (isRigid()) legend.push(el("p", { textContent: "Not meaningful for a rigid-body mode." }));
    else if (isUnstable()) legend.push(el("p", { textContent: "Not defined for an unstable mode." }));
    else if (!energy) legend.push(el("p", { textContent: "Computing…" }));
    else {
      legend.push(bar(RAMPS.sequential), ticks("0 %", `${short(energy.max)} %`), swatch(FLAT.neutral, "No strain energy"));
    }
  } else {
    const component = Number(choice);
    const [low, high] = [-shape.lowest[component], shape.highest[component]];
    const max = Math.max(low, high) < NEGLIGIBLE ? 0 : Math.max(low, high);
    const text = (v) => short(v * shape.peak);
    // Half a cycle later every grid has moved the other way, so both signs reach the larger peak.
    const [up, down] = checked("shape") === "animated" ? [max, max] : [high, low];
    u.uColorMode.value = COLOR.DISPLACEMENT;
    u.uComponent.value = component;
    u.uRange.value = max;
    legend.push(el("strong", { textContent: $("color").selectedOptions[0].textContent }));
    const solves = runLines();
    view.setNodalLines(solves ? runColor(solves.shown) : NODAL.line, solves?.lines.map((l) => ({ color: runColor(l.run), shape: l.shape })) ?? [], component);
    if (solves) {
      const row = (run, i) => {
        const [f, ...flags] = [run.frequencies, run.rigid, run.unstable].map((of) => of[state.subcase][i]);
        const text = frequency(f, ...flags, " Hz");
        return swatch(runColor(run), `${runName(run)}: mode ${i + 1}, ${flags.some(Boolean) ? text.toLowerCase() : text}`);
      };
      legend.push(el("div", { textContent: "Nodal lines (wide: the solve shown)" }), ...[{ run: solves.shown, mode: state.mode }, ...solves.lines].sort((a, b) => a.run.number - b.run.number).map((l) => row(l.run, l.mode)));
      if (solves.missing.length) legend.push(el("p", { textContent: `Without a line: ${solves.missing.map(({ run, why }) => `${runName(run).toLowerCase()} (${why})`).join(", ")}` }));
    } else if (max === 0) legend.push(el("p", { textContent: "Zero in this mode." }));
    else if (style === STYLE.NODAL) {
      legend.push(swatch(NODAL.line, "Nodal line (zero displacement)"));
      if (Math.min(low, high) < NEGLIGIBLE) legend.push(el("p", { textContent: "It does not change sign in this mode." }));
    } else if (style === STYLE.FLAT) legend.push(swatch(FLAT.positive, `Positive, up to ${text(up)}`), swatch(FLAT.negative, `Negative, down to ${text(-down)}`));
    else if (signed) legend.push(bar(RAMPS.diverging), ticks(text(-max), "0", text(max)));
    else legend.push(bar(RAMPS.sequential), ticks("0", text(max)));
  }
  $("legend").replaceChildren(...legend);
  $("legend").hidden = legend.length === 0;
  markLines();
  showShares();
  redraw();
}

function bar(data) {
  const c = el("canvas", { width: 256, height: 1 });
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(data), 256, 1), 0, 0);
  return c;
}
const ticks = (...values) => el("div", { className: "ticks" }, ...values.map((v) => el("span", { textContent: v })));
function swatch(color, text) {
  const s = el("span", { className: "swatch" });
  s.style.background = color;
  return el("div", {}, s, text);
}

// ---- selection -----------------------------------------------------------------------------
async function select(given) {
  const hit = given && { ...given }; // another object, to tell answers to an earlier request apart
  const { subcase } = state;
  const u = view.uniforms;
  u.uSelected.value = hit?.element ?? NONE;
  u.uSelectedGrid.value = hit?.grid ?? NONE;
  state.selection = hit;
  redraw();
  showInfo();
  if (hit?.element === undefined) return;
  const { elem_ids: ids, elem_type: type, types } = state.mesh;
  try {
    const details = await getJson(`/api/${subcase}/element/${ids[hit.element]}?card=${types[type[hit.element]]}`, state.info.revision);
    if (state.selection !== hit) return;
    Object.assign(hit, { details, subcase });
    showInfo();
    // Energies may have been computed since this mode was loaded, for instance from Python.
    if (!state.energy && state.shape) {
      const { subcase, mode } = state;
      const energy = await loadEnergy(subcase, mode, false, state.info.revision);
      if (energy && !state.energy && subcase === state.subcase && mode === state.mode) {
        state.energy = energy;
        showInfo();
      }
    }
  } catch (e) {
    if (e.outdated) catchUp().catch(showError);
    else showError(e);
  }
}

// ---- section cut -----------------------------------------------------------------------------

/** Opens the controls with a cut through the middle of the longest side, or turns the cut off. */
function toggleCut(on = !state.cut.on) {
  state.cut.on = on;
  $("cut").hidden = !on;
  if (on) {
    if (!document.querySelector('input[name="cut-axis"]:checked')) {
      const { half } = state.mesh;
      document.querySelector(`input[name="cut-axis"][value="${half.indexOf(Math.max(...half))}"]`).checked = true;
    }
    faceCut();
  }
  applyCut();
  if (on) {
    $("cut").scrollIntoView({ block: "nearest" });
    $("cut-position").focus({ preventScroll: true });
  }
}

/** Removes the side nearer to the viewer, so that the cut is in sight. */
function faceCut() {
  const axis = Number(checked("cut-axis"));
  state.cut.sign = view.camera.position.getComponent(axis) < view.controls.target.getComponent(axis) ? -1 : 1;
}

function applyCut() {
  if (!state.cut.on) view.setCut(null);
  else {
    const { half, center, size } = state.mesh;
    // A flat model has nothing to cut across its plane.
    for (const input of document.querySelectorAll('input[name="cut-axis"]')) input.disabled = half[input.value] < 1e-6 * size;
    const axis = Number(checked("cut-axis")), { sign } = state.cut;
    const percent = Number($("cut-position").value), at = half[axis] * (percent / 50 - 1);
    $("cut-position").style.setProperty("--fill", `${percent}%`);
    $("cut-text").textContent = `${"XYZ"[axis]} = ${short(Number((at + center[axis]).toPrecision(12)))}`;
    // Slightly to the side that stays, as faces exactly in the plane would be drawn in part. At the
    // end of the range nothing is to be cut.
    const whole = percent === (sign > 0 ? 100 : 0);
    view.setCut({ normal: [0, 1, 2].map((k) => (k === axis ? sign : 0)), offset: sign * at + (whole ? 1e-5 : -1e-5) * size });
  }
  relabel();
}

// ---- finding an element ---------------------------------------------------------------------

let flight = null; // camera move in progress: a function of the time, true once it has arrived

/** Selects the element with the highest strain energy in this mode, and moves the camera to it. */
function findElement() {
  if (!energyUsable()) return;
  const { percent } = state.energy;
  let best = -1;
  for (let e = 0; e < percent.length; e++) if (percent[e] > (best < 0 ? -Infinity : percent[best])) best = e;
  if (best < 0) return;
  goTo({ element: best });
}

/** Solids have no drawn faces where they touch others of their group. */
function isDrawn(e) {
  const { tri_elem: tris, line_elem: lines, marker_elem: markers } = state.mesh;
  return [tris, lines, markers].some((a) => a.includes(e)) || Boolean(view.cut?.range.has(e));
}

/** Selects `{ element }` or `{ grid }` and moves the camera to it. Shows it again if its group is hidden or it is cut away. */
function goTo(hit) {
  const { element, grid } = hit;
  const { groups, of } = state.groups[checked("grouping")];
  const { conn, conn_offset: offset, nElems } = state.mesh;
  if (element !== undefined ? !view.elementShown(element) : !view.gridShown(grid)) {
    if (element !== undefined) groups[of[element]].visible = true;
    else {
      // A grid is hidden if all its elements are.
      for (let e = 0; e < nElems; e++) {
        if (conn.subarray(offset[e], offset[e + 1]).includes(grid)) groups[of[e]].visible = true;
      }
    }
    showGroups();
  }
  const grids = element === undefined ? [grid] : [...conn.subarray(offset[element], offset[element + 1])];
  if (state.cut.on && view.isCutAway(grids)) toggleCut(false);
  select(hit);
  flyTo(hit);
}

/** A number, alone or after what it is an ID of: "12", "#12", "grid 12", "G12", "CQUAD4 #12", or "G12:T3" as in warnings. */
const ID = /^\s*(?:([a-z]\w*)[\s#]+|(grid|g|element|e))?#?(\d+)(?::[TR]\d)?\s*$/i;

/** Grids and elements with the ID typed, as `{ name, hit }`; null if it is not an ID. */
function matches(typed) {
  const found = ID.exec(typed);
  if (!found) return null;
  const { mesh } = state;
  const kind = (found[1] ?? found[2] ?? "").toUpperCase(), id = Number(found[3]);
  const out = [];
  const grid = mesh.gridIndex.get(id);
  if (grid !== undefined && ["", "G", "GRID"].includes(kind)) out.push({ name: `Grid #${id}`, hit: { grid } });
  // The IDs ascend. A mass or a rigid element can have the ID of another element.
  for (let element = mesh.elem_ids.indexOf(id); element >= 0 && mesh.elem_ids[element] === id; element++) {
    const type = mesh.types[mesh.elem_type[element]];
    if (["", "E", "ELEMENT", type].includes(kind)) out.push({ name: `${type} #${id}`, hit: { element } });
  }
  return out;
}

/**
 * What the camera should leave free: `share` is the part of the view's width that no panel covers, `shift` how far its
 * middle is to the left of that of the view, in pixels, and `room` how far the model can move, in its units.
 */
function framing() {
  const box = $("view").getBoundingClientRect();
  let left = 0, right = 0;
  for (const id of PANELS) {
    const panel = $(id);
    // In a wide window they have a place of their own.
    if (!panel.hidden && getComputedStyle(panel).position === "absolute") left = Math.max(left, panel.getBoundingClientRect().right - box.left);
  }
  if (!$("info").hidden) right = box.right - $("info").getBoundingClientRect().left;
  const share = (box.width - left - right) / box.width;
  const room = isSolved() && checked("shape") !== "undeformed" ? amplitude() : 0;
  // In a narrow window too little would be left; the model is then behind the panels.
  return share < 0.4 ? { share: 1, shift: 0, room } : { share, shift: (right - left) / 2, room };
}

/** Moves the camera to `{ element }`, and around it if others are in the way, or to `{ grid }`. */
function flyTo({ element: e, grid }) {
  const { conn, conn_offset: offset, size } = state.mesh;
  const grids = grid === undefined ? conn.subarray(offset[e], offset[e + 1]) : [grid];
  // A moving element is viewed around its position at rest, from far enough to keep it in view.
  const animated = checked("shape") === "animated" && state.shape;
  const scale = view.scaleNow;
  const box = new THREE.Box3(), moved = new THREE.Vector3();
  let motion = 0;
  if (animated) view.setScale(0);
  for (const g of grids) {
    if (g === NONE) continue;
    box.expandByPoint(view.gridPosition(g, point));
    const d = 4 * g;
    if (animated) motion = Math.max(motion, amplitude() * moved.fromArray(state.shape.disp, d).length());
  }
  if (box.isEmpty()) { view.setScale(scale); return; }
  const target = box.getCenter(new THREE.Vector3());
  const radius = Math.max(box.getSize(moved).length() / 2, (grid === undefined ? 0.004 : 0.015) * size);
  const { share, shift } = framing();
  const half = Math.tan((view.camera.fov * Math.PI) / 360) * Math.min(1, view.camera.aspect * share);
  let distance = Math.max(6 * radius, 1.3 * (radius + motion)) / half;
  const from = { shift: view.shift, target: view.controls.target.clone(), offset: view.camera.position.clone().sub(view.controls.target) };
  const start = from.offset.length(), first = from.offset.normalize();
  const clear = grid === undefined ? view.clearDirection(e, target, distance) : first;
  if (!clear) distance *= 3; // seen through others: show what it is inside of
  view.setScale(scale);
  const turn = new THREE.Quaternion().setFromUnitVectors(first, clear ?? first);
  const time = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 700;
  const turned = new THREE.Quaternion();
  let begin = null;
  flight = (now) => {
    begin ??= now;
    const t = time ? Math.min(1, (now - begin) / time) : 1;
    const s = t * t * (3 - 2 * t);
    view.setShift(from.shift + (shift - from.shift) * s);
    view.place(
      moved.lerpVectors(from.target, target, s),
      point.copy(first).applyQuaternion(turned.identity().slerp(turn, s)),
      start * (distance / start) ** s,
    );
    return t === 1;
  };
  redraw();
}
// ---- axis gizmo ----------------------------------------------------------------------------

const AXES = [
  ["X", [1, 0, 0], "#e8706a"], ["Y", [0, 1, 0], "#7fc97f"], ["Z", [0, 0, 1], "#6fa8dc"],
];
const gizmo = [];
{
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  $("gizmo").append(svg);
  for (const [name, axis, color] of AXES) {
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("stroke", color);
    line.setAttribute("stroke-width", 2);
    svg.append(line);
    for (const sign of [1, -1]) {
      const label = (sign > 0 ? "+" : "−") + name;
      const direction = axis.map((v) => v * sign);
      const button = el("button", {
        type: "button", textContent: sign > 0 ? name : "", title: `View from ${label}`, ariaLabel: `View from ${label}`,
        onclick: () => { flight = null; view.view(direction); relabel(); },
      });
      button.style.background = color;
      if (sign < 0) button.style.opacity = 0.55;
      $("gizmo").append(button);
      gizmo.push({ direction: new THREE.Vector3(...direction), button, line: sign > 0 ? line : null });
    }
  }
  const button = (textContent, title, onclick) => el("button", { type: "button", textContent, title, onclick });
  $("gizmo").append(el("div", {},
    button("Iso", "Isometric view", () => { flight = null; view.view([1, -1, 1]); relabel(); }),
    button("Fit", "Fit the model in the window", () => { if (state.mesh) { flight = null; view.fit(); relabel(); } })));
}

function drawGizmo() {
  for (const { direction, button, line } of gizmo) {
    point.copy(direction).transformDirection(view.camera.matrixWorldInverse);
    const x = 55 + 40 * point.x, y = 55 - 40 * point.y;
    button.style.left = `${x}px`;
    button.style.top = `${y}px`;
    button.style.zIndex = Math.round(10 + 9 * point.z);
    if (line) for (const [k, v] of [["x1", 55], ["y1", 55], ["x2", x], ["y2", y]]) line.setAttribute(k, v);
  }
}

// ---- frame loop ----------------------------------------------------------------------------

function amplitude() { return (Number($("amplitude").value) / 100) * state.mesh.size; }

function frame(now) {
  requestAnimationFrame(frame);
  if (!state.mesh) return;
  if (flight?.(now)) flight = null;
  const shape = checked("shape");
  const animated = shape === "animated" && state.shape;
  if (!dirty && !animated && !labels.stale) return;
  dirty = false;
  // Colors follow the motion; a still shape has the colors of the peak.
  const phase = animated ? Math.sin((2 * Math.PI * now) / PERIOD) : 1;
  drawModel(phase, shape === "undeformed" ? 0 : phase);
  drawLabels(now, animated);
  drawGizmo();
}

/** Draws the model at an instant of the motion: `phase` sets the colors, `factor` the displacement. */
function drawModel(phase, factor) {
  view.uniforms.uPhase.value = phase;
  view.setScale(state.shape ? factor * amplitude() : 0);
  view.render();
}

function resize() {
  view.resize();
  const c = $("labels"), ratio = window.devicePixelRatio;
  c.width = $("view").clientWidth * ratio;
  c.height = $("view").clientHeight * ratio;
  c.style.width = `${$("view").clientWidth}px`;
  c.style.height = `${$("view").clientHeight}px`;
  relabel();
}
/** Runs `copyImage` or `saveGif`, and shows why if there is no picture. */
const makePicture = (make) => make().catch(showError);

// ---- events --------------------------------------------------------------------------------

$("subcase").onchange = (e) => { state.subcase = Number(e.target.value); showModes(); showInfo(); refresh(); };
$("mode").onchange = (e) => setMode(Number(e.target.value));
$("previous-mode").onclick = () => setMode(state.mode - 1);
$("next-mode").onclick = () => setMode(state.mode + 1);
$("cut-position").oninput = applyCut;
$("close-cut").onclick = () => { toggleCut(false); $("open-palette").focus(); };
$("flip-cut").onclick = () => { state.cut.sign *= -1; applyCut(); };
for (const input of document.querySelectorAll('input[name="cut-axis"]')) input.onchange = () => { faceCut(); applyCut(); };
$("cancel-solve").onclick = cancelSolve;
$("solve-again").onclick = $("solve").onclick = () => solve();
$("solve-settings").onclick = () => palette.open([findCommand("Solve settings")]);
$("modified").onclick = $("run-shown").onclick = () => togglePanel("history");
for (const id of ["hide-controls", "show-controls"]) $(id).onclick = () => toggleControls();
$("show-checks").onclick = () => togglePanel("checks");
for (const id of PANELS) $(`close-${id}`).onclick = () => { openPanel(null); $("open-palette").focus(); };
$("color").onchange = () => {
  if ($("color").value === "energy" && !state.energy && state.shape) refresh();
  else applyColor();
};
$("amplitude").oninput = () => {
  const { value, max, style } = $("amplitude");
  style.setProperty("--fill", `${(100 * value) / max}%`);
  $("amplitude-text").textContent = `${value} % of model size`;
  relabel();
};
$("edges").onchange = (e) => { view.uniforms.uEdges.value = e.target.checked; redraw(); };
$("grids").onchange = (e) => { view.uniforms.uShowGrids.value = e.target.checked; redraw(); };
$("grid-labels").onchange = $("element-labels").onchange = relabel;
$("toggle-all").onclick = () => { if (state.mesh) toggleAll(); };
$("copy-image").onclick = () => { if (state.mesh) makePicture(copyImage); };
$("save-gif").onclick = () => { if (state.shape) makePicture(saveGif); };
for (const [name, handler] of [["shape", () => { applyColor(); relabel(); }], ["style", applyColor], ["grouping", showGroups], ["mass", () => { showOverview(); markMode(); }]]) {
  for (const input of document.querySelectorAll(`input[name="${name}"]`)) input.onchange = handler;
}
view.controls.addEventListener("change", relabel);
view.controls.addEventListener("start", () => { flight = null; }); // the user takes over

let down = null;
view.canvas.addEventListener("pointerdown", (e) => { down = e.button === 0 ? [e.offsetX, e.offsetY] : null; });
view.canvas.addEventListener("pointerup", (e) => {
  // A drag moves the camera; only a click selects.
  if (!down || !state.mesh || Math.hypot(e.offsetX - down[0], e.offsetY - down[1]) > 4) return;
  select(view.pick(e.offsetX, e.offsetY));
});

// ---- commands ------------------------------------------------------------------------------

/** Hides the sidebar, to leave more room for the model, or shows it again. */
function toggleControls(hide = !$("controls").hidden) {
  const inside = [$("controls"), $("show-controls")].some((e) => e.contains(document.activeElement));
  $("controls").hidden = hide;
  $("show-controls").hidden = !hide;
  if (inside) $(hide ? "show-controls" : "hide-controls").focus();
}

const hasMesh = () => state.mesh !== null, hasShape = () => state.shape !== null;
const lookFrom = (direction) => { flight = null; view.view(direction); relabel(); };

/** The command palette, once it is made from the commands below. */
let palette = null;

/** What the palette offers. Add `keys` to any of these to give it a keyboard shortcut: see palette.js. */
const COMMANDS = [
  {
    title: () => (isSolving() ? "Cancel solving" : "Solve for modes (SOL 103)"), words: "run analysis sol 103 normal modes eigenvalues frequencies solver",
    available: () => hasMesh() && (isSolving() || canSolve()), run: () => (isSolving() ? cancelSolve() : solve()),
  },
  {
    title: "Solve settings", words: "solution parameters param eigrl modes frequency wtmass coupmass autospc k6rot grdpnt title",
    available: () => hasMesh() && Boolean(state.info?.model.deck), options: settingOptions,
  },
  {
    title: "Edit property", words: "change values material thickness area stiffness pid mid", prompt: "ID of a property",
    available: () => canEdit() && state.info.model.properties.length > 0, options: propertyOptions,
  },
  {
    title: "Edit material", words: "change values e g nu rho modulus density mid mat1 mat8", prompt: "ID of a material",
    available: () => canEdit() && state.info.model.materials.length > 0, options: materialOptions,
  },
  {
    title: "Edit element", words: "change values offset orientation theta mass conm2 conrod celas2 rbe rbar eid", prompt: "ID of an element",
    available: () => canEdit(), search: elementOptions,
  },
  {
    title: "Assign property", words: "apply use replace pid many elements range", prompt: "Property to assign to elements",
    available: () => canEdit() && state.info.model.properties.length > 0, options: () => state.info.model.properties.map(assignCommand),
  },
  {
    title: "Add property", words: "new create copy pshell pcomp psolid pbar pbeam prod pelas pbush pid", prompt: "Kind of property, or one to copy",
    available: () => canEdit(), options: () => addOptions(NEW_PROPERTIES, state.info.model.properties, () => findCommand("Edit property")),
  },
  {
    title: "Add material", words: "new create copy mat1 mat8 mid", prompt: "Kind of material, or one to copy",
    available: () => canEdit(), options: () => addOptions(NEW_MATERIALS, state.info.model.materials, () => findCommand("Edit material")),
  },
  ...["Solve settings", "Edit property", "Edit material", "Edit element", "Assign property", "Add property", "Add material"].map((title) => ({
    title, words: "parameters param eigrl", available: () => hasMesh() && Boolean(state.info?.model.error),
    run: () => showError(new Error(`This cannot be solved: ${state.info.model.error}`)),
  })),
  { title: "Undo last change", words: "revert back", keys: "Mod+Z", detail: () => state.info.model.undo ?? "", available: () => canEdit() && state.info.model.undo !== null, run: () => step(true) },
  { title: "Redo", words: "again", keys: "Mod+Shift+Z", detail: () => state.info.model.redo ?? "", available: () => canEdit() && state.info.model.redo !== null, run: () => step(false) },
  { title: () => ($("history").hidden ? "Changes and solves" : "Close changes and solves"), words: "history list compare mac frequencies nominal modified revert", available: () => canEdit(), run: () => togglePanel("history") },
  { title: "Copy changes", words: "export python settings edits", available: () => canEdit() && state.info.model.changes.length > 0, run: copyChanges },
  { title: "Reload file", words: "read again open bdf refresh", available: () => hasMesh() && !isSolving() && Boolean(state.info?.model.can_reload), run: reloadFile },
  { title: () => ($("overview").hidden ? "Mode overview" : "Close mode overview"), words: "table frequencies effective mass", available: () => hasMesh() && isSolved() && !state.sweep, run: () => togglePanel("overview") },
  { title: () => ($("checks").hidden ? "Model checks" : "Close model checks"), words: "warnings problems autospc total mass center of gravity inertia matrix", available: () => hasMesh() && !state.sweep, run: () => togglePanel("checks") },
  { title: "Find element with the highest strain energy", words: "maximum peak", available: () => hasShape() && hasEnergies() && !isRigid() && !isUnstable(), run: findHighestEnergy },
  { title: "Next mode", keys: "Mod+ArrowRight", available: () => state.info !== null && state.mode < current().frequencies.length - 1, run: () => setMode(state.mode + 1) },
  { title: "Previous mode", keys: "Mod+ArrowLeft", available: () => state.info !== null && state.mode > 0, run: () => setMode(state.mode - 1) },
  { title: () => (state.cut.on ? "Turn off section cut" : "Section cut"), words: "plane slice clip inside", available: hasMesh, run: () => toggleCut() },
  { title: "Copy image", words: "screenshot picture clipboard png", available: hasMesh, run: () => makePicture(copyImage) },
  { title: "Save GIF", words: "animation export download", available: () => hasShape() && !$("save-gif").disabled, run: () => makePicture(saveGif) },
  { title: "Picture options", words: "caption background image gif", available: hasMesh, options: PICTURE_OPTIONS },
  { title: () => ($("controls").hidden ? "Show the sidebar" : "Hide the sidebar"), words: "controls collapse", run: () => toggleControls() },
  { title: "Fit the model in the window", words: "view zoom reset", available: hasMesh, run: () => { flight = null; view.fit(); relabel(); } },
  {
    title: "Change view angle", words: "camera orientation isometric standard views +x -x +y -y +z -z", available: hasMesh,
    options: [
      { title: "Isometric", run: () => lookFrom([1, -1, 1]) },
      ...AXES.flatMap(([name, axis]) => [1, -1].map((sign) => (
        { title: `From ${sign > 0 ? "+" : "−"}${name}`, words: `${sign > 0 ? "+" : "-"}${name}`, run: () => lookFrom(axis.map((v) => v * sign)) }))),
    ],
  },
];

const findCommand = (title) => COMMANDS.find((c) => c.title === title && c.available());

/** Colors by strain energy first, which computes it if needed. */
async function findHighestEnergy() {
  const { subcase, mode } = state;
  $("color").value = "energy";
  if (state.energy) applyColor();
  else await refresh();
  if (subcase === state.subcase && mode === state.mode) findElement();
}

/** Properties and materials with the ID typed, as commands. */
function matchingCards(typed) {
  if (!canEdit()) return [];
  const { properties, materials } = state.info.model;
  const [, word, letter, id] = ID.exec(typed) ?? [];
  if (!id) return [];
  const kind = (word ?? letter ?? "").toUpperCase();
  const listed = (titles, names) => titles.filter((t) => t.split(" ")[1] === String(Number(id)) && ["", ...names, t.split(" ")[0]].includes(kind));
  return [...listed(properties, ["PROPERTY", "PID"]), ...listed(materials, ["MATERIAL", "MID"])].map((title) => {
    const command = cardCommand(title);
    return { ...command, detail: () => command.detail() || "Edit its values" };
  });
}

/** Grids, elements, cards and modes with the number typed, as commands. */
function searchNumber(typed) {
  if (!state.mesh) return [];
  const found = (matches(typed) ?? []).map(({ name, hit }) => ({ title: name, detail: "Select and zoom in", run: () => goTo(hit) }));
  found.push(...matchingCards(typed));
  const mode = Number(/^\s*(?:mode\s*)?#?(\d+)\s*$/i.exec(typed)?.[1]) - 1;
  const { frequencies, rigid, unstable } = current();
  if (mode in frequencies) found.push({ title: `Mode ${mode + 1}`, detail: rigid[mode] ? "Rigid body" : unstable[mode] ? "Unstable" : `${short(frequencies[mode])} Hz`, run: () => setMode(mode) });
  return found;
}

{
  const keys = "Mod+K";
  palette = createPalette($("palette"), COMMANDS, searchNumber, keys);
  $("open-palette").onclick = palette.toggle;
  $("open-palette").querySelector("kbd").textContent = describeKeys(keys);
  // The buttons that do the same as a command with a shortcut mention it.
  for (const [id, title] of [["previous-mode", "Previous mode"], ["next-mode", "Next mode"], ["copy-image", "Copy image"], ["save-gif", "Save GIF"]]) {
    const command = COMMANDS.find((c) => c.title === title);
    if (command.keys) $(id).title += ` (${describeKeys(command.keys)})`;
  }
}

Object.assign(app, {
  applyColor, catchUp, changeSettings, drawModel, goTo, isDrawn, matches, palette, redraw, relabel, select, setMode, showError, showModel, solve, takeInfo,
});

view.framing = framing;
new ResizeObserver(resize).observe($("view"));
resize();
$("amplitude").oninput();
if (innerWidth < 700) toggleControls(true);
globalThis.nastranViewer = { view, state }; // for use from the browser console
requestAnimationFrame(frame);

await load("Loading…", async () => {
  state.info = await getJson("/api/info");
  if (state.info.sweep) {
    if (!hasEnergies()) $("color").querySelector('[value="energy"]').remove();
    const { SweepPanel } = await import("./sweep.js");
    state.sweep = new SweepPanel($("sweep"), state.info, goToPoint);
    state.subcase = state.sweep.nominal;
  }
  showSubcases();
});
if (state.info) {
  refresh();
  solve(false); // the page may have been reloaded meanwhile
}
