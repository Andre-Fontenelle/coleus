// Page state and controls. All drawing is in scene.js.

import * as THREE from "three";
import { compose, download, drawLegend } from "./capture.js";
import { NONE, getJson, loadEnergy, loadMesh, loadMode, postJson, sameMesh } from "./data.js";
import { Gif } from "./gif.js";
import { createPalette, describeKeys } from "./palette.js";
import { COLOR, FLAT, RAMPS, SceneView } from "./scene.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};
const checked = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
/** Seven digits, but all of a whole number up to the highest ID: most of these are IDs. */
const num = (v) => (Number.isInteger(v) && Math.abs(v) < 2 ** 32 ? String(v) : String(Number(v.toPrecision(7))));
/** Like `num`, but always with an exponent, as moduli and stiffnesses usually are written. */
const scientific = (v) => (v === 0 ? "0" : Number(v.toPrecision(7)).toExponential());
const short = (v) => (v === 0 ? "0" : Number(v.toPrecision(4)).toString());

const PALETTE = [
  "#6fa8dc", "#e6a15c", "#7bc48a", "#d98a9b", "#b39ddb", "#d9c667", "#6cc5c1", "#c08a6b", "#a3b86c", "#8f9fe0",
  "#d58bd0", "#90a4ae",
];
/** At most this many labels of each kind, one per cell of the window. */
const MAX_LABELS = 250;
const LABEL_CELL = [58, 18];
const PERIOD = 2000; // ms per animation cycle
/** Components below this fraction of the mode's peak are round-off. */
const NEGLIGIBLE = 1e-6;

const view = new SceneView($("view"));
const state = {
  info: null, subcase: 0, mode: 0, mesh: null, meshes: new Map(), shape: null, energy: null, drawn: null,
  groups: null, selection: null, checks: new Map(), marked: new Map(), showCg: true,
  cut: { on: false, sign: 1 },
};
let dirty = true;
let labelsStale = true;
let latest = 0;
let sweep = null; // the panel of sweep.js, if this is a sweep

const redraw = () => { dirty = true; };
const relabel = () => { dirty = labelsStale = true; };
const current = () => state.info.subcases[state.subcase];
/** False for a model that was only read: it has no modes. */
const isSolved = () => state.info !== null && current().solved;
/** Only a sweep that was read from a folder has none. */
const hasEnergies = () => isSolved() && state.info.sweep?.energies !== false;
const isRigid = () => current().rigid[state.mode];
/** A negative eigenvalue, which has no frequency. */
const isUnstable = () => current().unstable[state.mode];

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

/** Whether the selected subcase and mode are those that are drawn. */
const isDrawnMode = () => state.drawn?.subcase === state.subcase && state.drawn.mode === state.mode;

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
    const same = view.setMesh(state.mesh);
    labels.face = new Uint8Array(state.mesh.nElems);
    labels.grids = labels.elements = [];
    const before = same ? state.groups : null;
    state.groups = { type: makeGroups("type", before?.type), property: makeGroups("property", before?.property) };
    if (!same) select(null);
    showGroups();
    showMarks();
    applyCut();
  }
  if (sweep && shape && state.shape) alignSign(shape, state.shape);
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
  showOverview();
  showMode();
  loadChecks();
}

function showMode() {
  const { frequencies, rigid } = current();
  const { mode } = state, count = frequencies.length;
  $("mode").value = mode;
  $("mode-count").textContent = count ? `Mode ${mode + 1} of ${count}` : "Mode";
  $("mode-text").textContent = !count ? "none" : rigid[mode] ? "Rigid body" : isUnstable() ? "Unstable" : `${short(frequencies[mode])} Hz`;
  $("previous-mode").disabled = mode === 0;
  $("next-mode").disabled = mode >= count - 1;
  markMode();
  sweep?.update(state.subcase, mode);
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
  const button = $("cancel-solve"), label = button.querySelector("span");
  if (isSolving()) return;
  let ran = start;
  try {
    let status = await (start ? postJson("/api/solve") : getJson("/api/solve"));
    if (start) $("error").hidden = true;
    button.disabled = false;
    while (status.state === "running") {
      ran = true;
      button.hidden = false;
      label.textContent = button.disabled ? "Cancelling…" : `Solving… ${Math.round(100 * status.fraction)} %`;
      await new Promise((resolve) => { setTimeout(resolve, 300); });
      status = await getJson("/api/solve");
    }
    if (status.state === "failed" && ran) throw new Error(`Not solved: ${status.error}`);
    if (status.state === "done" && ran) await showModel(await getJson("/api/info"));
  } catch (e) {
    showError(e);
  } finally {
    button.hidden = true;
  }
}

const isSolving = () => !$("cancel-solve").hidden;

async function cancelSolve() {
  $("cancel-solve").disabled = true;
  $("cancel-solve").querySelector("span").textContent = "Cancelling…";
  await postJson("/api/solve/cancel").catch(() => {}); // `solve` notices if the server is gone
}

/** Replaces what is shown, after solving or reading the file again. */
async function showModel(info) {
  const mesh = await loadMesh(0, info.revision).catch((e) => { if (!e.outdated) throw e; });
  // It may have been edited or solved while that was loaded.
  if (!mesh || state.info.revision.some((n, i) => n > info.revision[i])) return catchUp();
  // Normally it is the same, and keeping it leaves the camera, groups and selection as they are.
  state.meshes = new Map([[0, state.mesh && sameMesh(state.mesh, mesh) ? state.mesh : mesh]]);
  state.checks.clear();
  state.marked.clear();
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

async function reloadFile() {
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
    state.checks.clear();
    state.marked.clear();
    loadChecks();
  }
  showTitle();
  if (faces) { // other ones are between groups now
    state.meshes = new Map();
    await refresh();
  }
}

/** A number as typed, also in the form 2.59-4. */
function parseNumber(typed) {
  const text = typed.trim().replace(/^([+-]?[\d.]+)([+-]\d+)$/, "$1e$2").replace(/d/i, "e");
  if (text === "" || !Number.isFinite(Number(text))) throw new Error(`"${typed}" is not a number.`);
  return Number(text);
}

/** The palette's list of settings, each with its value and, if changed, that of the deck. */
function settingOptions() {
  const { settings, deck } = state.info.model;
  const inDeck = (key) => (deck[key].every((v) => v === deck[key][0]) ? deck[key][0] : undefined);
  const value = (key) => (key in settings ? settings[key] : inDeck(key));
  const setting = (title, key, words, format, how) => {
    const show = (v) => (v === undefined ? "varies by subcase" : format(v));
    const save = (v) => changeSettings({ ...state.info.model.settings, [key]: v }).catch((e) => {
      throw new Error(e.message.replace(`${key} must`, `${title} must`));
    });
    return {
      title, words, changed: () => key in settings,
      detail: key in settings ? `${show(value(key))}  (file: ${show(inDeck(key))})` : show(value(key)),
      ...how(save, value(key)),
    };
  };
  const typed = (hint, parse = parseNumber) => (save, now) => ({
    input: { hint, value: () => (now === undefined || now === null ? "" : String(now)), save: (text) => save(parse(text)) },
  });
  const toggled = (save, now) => ({ stay: true, run: () => save(!now) });
  const orNothing = (text) => (text.trim() === "" ? null : parseNumber(text));
  const hertz = (v) => (v === null ? "no limit" : `${num(v)} Hz`);
  const cut = (v) => (v.length > 28 ? `${v.slice(0, 27)}…` : v || "none");
  return [
    { title: "Solve now", words: "run", available: canSolve, run: () => solve() },
    setting("Number of modes (ND)", "modes", "eigrl nd roots", (v) => (v === null ? "all in range" : String(v)), typed("The lowest ones are found (EIGRL ND). Leave it empty for all in the frequency range.", orNothing)),
    setting("Lowest frequency (V1)", "v1", "eigrl v1 range", hertz, typed("In Hz (EIGRL V1). Leave it empty for no limit.", orNothing)),
    setting("Highest frequency (V2)", "v2", "eigrl v2 range", hertz, typed("In Hz (EIGRL V2). Leave it empty for no limit.", orNothing)),
    setting("Mass factor (WTMASS)", "wtmass", "param wtmass weight", num, typed("Masses are multiplied by it (PARAM,WTMASS).")),
    setting("Mass matrix (COUPMASS)", "coupmass", "param coupmass lumped coupled consistent", (v) => (v ? "Coupled" : "Lumped"), toggled),
    setting("Fix directions without stiffness (AUTOSPC)", "autospc", "param autospc", (v) => (v ? "On" : "Off"), toggled),
    setting("Shell drilling stiffness (K6ROT)", "k6rot", "param k6rot", num, typed("PARAM,K6ROT.")),
    setting("Mass reference point (GRDPNT)", "grdpnt", "param grdpnt grid", (v) => (v > 0 ? `Grid #${v}` : "Origin"), typed("ID of a grid, or 0 for the origin (PARAM,GRDPNT).")),
    setting("Title", "title", "name", cut, typed("Shown at the top of the page.", (text) => text.trim())),
    { title: "Reset to the file's values", words: "undo", stay: true, available: () => Object.keys(settings).some((key) => !["cards", "added"].includes(key)), run: () => { const { cards = {}, added = {} } = settings; return changeSettings({ cards, added }); } },
  ];
}

// ---- editing cards ---------------------------------------------------------------------------

/** What to know about a value before changing it. */
const VALUE_HINTS = [
  [/^MAT1 /, /^G$/, "Used for torsion and transverse shear only."],
  [/^PSHELL /, /^Z/, "For stresses only, so it does not change the modes."],
  [/^PELAS /, /^GE$/, "Damping, which does not change the modes."],
  [/^(CBAR|CBEAM|CBUSH) /, /^X/, "Part of the orientation vector, in basic axes."],
  [/^(CBAR|CBEAM) /, /^W/, "Offset of the end from its grid, in the displacement axes of the grid."],
  [/^(CBAR|CBEAM) /, /^P/, "Released directions of the end, such as 456."],
  [/^CONM2 /, /^X/, "Offset of the mass from its grid, in the axes of its CID."],
  [/^(CQUAD4|CTRIA3) /, /^T\d/, "Thickness at a corner. The element uses the average, and T of the PSHELL for blank corners."],
  [/^RBE/, /^(CM|REFC|C\d)/, "Directions from 1 to 6, such as 123."],
];

/** The command that lists the values of the card `title`, such as "PSHELL 11", and of its materials. */
function cardCommand(title) {
  let cards = null;
  const load = async () => { cards = await getJson(`/api/card/${title.replace(" ", "/")}`); };
  const status = () => {
    const { settings, incomplete, edited } = state.info.model;
    if (settings.added && title in settings.added) return title in incomplete ? "incomplete" : "new";
    return edited.includes(title) ? "changed" : "";
  };
  return {
    title: withHash(title), words: title.split(" ")[1], changed: () => status() !== "", detail: status, load, options: () => valueOptions(cards, load),
  };
}

const resetCards = {
  title: "Reset all properties, materials and elements", words: "undo file values remove new", stay: true,
  available: () => { const { cards, added } = state.info.model.settings; return Boolean(cards ?? added); },
  run: () => { const { cards, added, ...others } = state.info.model.settings; return changeSettings(others); },
};

const propertyOptions = () => [...state.info.model.properties.map(cardCommand), resetCards];
const materialOptions = () => [...state.info.model.materials.map(cardCommand), resetCards];

/** Changed elements to list; any other can be found by its ID. */
const MAX_LISTED = 50;

/** The element with the typed ID. Without one, the selected element and those with changed values. */
function elementOptions(typed) {
  const { mesh } = state;
  const listed = (e) => cardCommand(`${mesh.types[mesh.elem_type[e]]} ${mesh.elem_ids[e]}`);
  if (typed.trim()) return (matches(typed) ?? []).filter((m) => m.hit.element !== undefined).map((m) => listed(m.hit.element));
  const selected = state.selection?.element;
  const changed = state.info.model.edited.filter((t) => /^(C|RBE)/.test(t)).slice(0, MAX_LISTED).map((t) => mesh.elem_ids.indexOf(Number(t.split(" ")[1])));
  return [...new Set([...(selected === undefined ? [] : [selected]), ...changed])].filter((e) => e >= 0).map(listed).concat(resetCards);
}

/** Types of the elements that can refer to a property. */
const SHELLS = ["CQUAD4", "CTRIA3"];
const ELEMENTS_OF = {
  PSHELL: SHELLS, PCOMP: SHELLS, PSOLID: ["CHEXA", "CPENTA", "CTETRA"], PBAR: ["CBAR"], PBEAM: ["CBEAM"], PROD: ["CROD"], PELAS: ["CELAS1"], PBUSH: ["CBUSH"],
};

/** Ranges of IDs typed as "1-50, 77" or "1 thru 50", or null if it is something else. */
function parseIds(typed) {
  const parts = typed.trim().toLowerCase().replace(/\s*(-|–|thru|to)\s*/g, "-").split(/[\s,;]+/).filter(Boolean);
  const ranges = parts.map((p) => /^(\d+)(?:-(\d+))?$/.exec(p)).map((m) => m && [Number(m[1]), Number(m[2] ?? m[1])]);
  return ranges.length && ranges.every(Boolean) ? ranges : null;
}

/** What the property `title` can be assigned to: the elements with the typed IDs, or all those of another property. */
function assignOptions(title, typed) {
  const { mesh } = state, { groups, of } = state.groups.property;
  const [card, pid] = title.split(" "), name = withHash(title);
  const suits = mesh.types.map((type) => ELEMENTS_OF[card].includes(type));
  const assign = (elements) => {
    const settings = structuredClone(state.info.model.settings);
    settings.cards ??= {};
    for (const e of elements) (settings.cards[`${mesh.types[mesh.elem_type[e]]} ${mesh.elem_ids[e]}`] ??= {}).PID = Number(pid);
    return changeSettings(settings);
  };
  const count = (n) => `${n.toLocaleString("en-US")} element${n === 1 ? "" : "s"}`;
  const out = [];
  const ranges = parseIds(typed);
  if (ranges) {
    const found = [];
    let others = 0;
    mesh.elem_ids.forEach((id, e) => {
      if (!ranges.some(([from, to]) => id >= from && id <= to)) return;
      if (suits[mesh.elem_type[e]]) found.push(e);
      else others++;
    });
    if (found.length) {
      out.push({ title: `${count(found.length)} with ${ranges.length === 1 && ranges[0][0] === ranges[0][1] ? "this ID" : "these IDs"}`, back: true, detail: others ? `${count(others)} of other types left out` : "", run: () => assign(found) });
    }
  }
  const words = typed.trim().toLowerCase();
  const used = groups.filter((g) => g.count && g.name !== name && g.card && mesh.elem_type.some((t, e) => of[e] === g.index && suits[t]));
  for (const g of used.sort((a, b) => a.order - b.order)) {
    if (!g.name.toLowerCase().includes(words)) continue;
    out.push({ title: `All elements of ${g.name}`, back: true, detail: count(g.count), run: () => assign(Array.from(of.keys()).filter((e) => of[e] === g.index)) });
  }
  return out;
}

/** The command that assigns the property `title` to elements. */
const assignCommand = (title) => ({
  title: withHash(title), words: title.split(" ")[1], prompt: "Element IDs such as 1-50, 77, or a property to replace",
  detail: () => `${(state.groups.property.groups.find((g) => g.name === withHash(title))?.count ?? 0).toLocaleString("en-US")} elements`,
  available: () => !(title in state.info.model.incomplete), search: (typed) => assignOptions(title, typed),
});

/** Cards that can be added, with what they are for. */
const NEW_PROPERTIES = [
  ["PSHELL", "Shell"], ["PCOMP", "Composite shell"], ["PSOLID", "Solid"], ["PBAR", "CBAR"], ["PBEAM", "CBEAM"], ["PROD", "Rod"], ["PELAS", "Spring"], ["PBUSH", "CBUSH"],
];
const NEW_MATERIALS = [["MAT1", "Isotropic"], ["MAT8", "Orthotropic shell"]];

/** The ID after the highest one of the cards `titles`. */
const nextId = (titles) => titles.reduce((a, title) => Math.max(a, Number(title.split(" ")[1])), 0) + 1;

/** Adds the card `name` to `settings`, as a copy of the card `source` if there is one. */
async function addCard(settings, name, source) {
  const values = source ? (await getJson(`/api/card/${source.replace(" ", "/")}`))[0].values : [];
  (settings.added ??= {})[name] = name.startsWith("PCOMP") ? Math.max(1, values.filter((v) => /^Ply \d+ T$/.test(v.name)).length) : 0;
  // A new MAT1 has no G yet from which a blank E or NU could follow, so the copy gets the number.
  const value = (v) => v.value ?? (/^(E|NU)$/.test(v.name) ? v.implied : null);
  (settings.cards ??= {})[name] = Object.fromEntries(values.filter((v) => v.value !== null || v.can_be_blank).map((v) => [v.name, value(v)]));
}

/** New cards of each kind and copies of the `existing` ones. Goes on to the values, in the list of the command `edit`. */
function addOptions(kinds, existing, edit) {
  const add = (title, words, detail, card, source) => ({
    title, words, detail,
    input: {
      hint: `ID of the new ${card}.`, value: () => String(nextId(existing)),
      save: async (typed) => {
        const id = parseNumber(typed);
        if (!Number.isInteger(id) || id < 1) throw new Error("The ID must be a whole number above 0.");
        const settings = structuredClone(state.info.model.settings), name = `${card} ${id}`;
        await addCard(settings, name, source);
        await changeSettings(settings);
        const command = cardCommand(name);
        await command.load();
        return [COMMANDS.find((c) => c.title === edit), command];
      },
    },
  });
  return [
    ...kinds.map(([card, what]) => add(`New ${card}`, what, what, card)),
    ...existing.map((title) => add(`Copy ${withHash(title)}`, title.split(" ")[1], "", title.split(" ")[0], title)),
  ];
}

/** The values on `cards`, which `load` reads again. */
function valueOptions(cards, load) {
  const change = async (edit) => {
    const settings = structuredClone(state.info.model.settings);
    settings.cards ??= {};
    edit(settings.cards);
    await changeSettings(settings);
    await load();
  };
  const { incomplete } = state.info.model;
  const row = ({ title: card, properties, elements, added }, own, v) => {
    const names = SCIENTIFIC.find(([cardNames]) => cardNames.test(card))?.[1];
    const format = v.kind !== "number" ? String : names?.test(v.name) ? scientific : num;
    const show = (value, implied) => (value ?? implied) === null ? "blank" : format(value ?? implied);
    // "auto" is a blank field for which the solver works out a number.
    const missing = v.value === null && Boolean(incomplete[card]?.some((names) => names.split(" or ").includes(v.name)));
    const now = missing ? "not set" : show(v.value, v.implied) + (v.value === null && v.implied !== null ? " auto" : "");
    const same = v.value === v.deck && v.implied === v.deck_implied;
    const set = (value) => change((all) => {
      const values = all[card] ??= {};
      values[v.name] = value;
      // The first material of a new shell is for all it does; each can be changed after that.
      if (added && card.startsWith("PSHELL") && /^MID[1-3]$/.test(v.name) && !cards[0].values.some((o) => /^MID/.test(o.name) && o.value !== null)) {
        for (const name of ["MID1", "MID2", "MID3"]) values[name] = value;
      }
    });
    const command = {
      title: own ? v.name : `${v.name} (${withHash(card)})`, words: card,
      changed: () => !same || missing, detail: same ? now : `${now}  (file: ${show(v.deck, v.deck_implied)})`,
    };
    if (!["number", "digits"].includes(v.kind)) {
      const { materials, properties: all } = state.info.model;
      const targets = [...materials, ...all].filter((t) => v.kind.split(" or ").includes(t.split(" ")[0]));
      const status = (t, value) => (value === v.value ? "current" : value === v.deck ? "file" : cardCommand(t).detail());
      return {
        ...command, prompt: `${v.name === "PID" ? "Property" : "Material"} for ${v.name === "PID" ? withHash(card) : v.name}`,
        options: [
          ...targets.map((t) => { const id = Number(t.split(" ")[1]); return { title: withHash(t), words: String(id), back: true, detail: status(t, id), run: () => set(id) }; }),
          ...(v.can_be_blank ? [{ title: "None (blank)", back: true, detail: v.value === null ? "current" : "", run: () => set(null) }] : []),
        ],
      };
    }
    const count = (n, one, many) => n && `${n} ${own ? "" : "other "}${n === 1 ? one : many}`;
    const users = [count(properties, "property", "properties"), count(elements, "CONROD", "CONRODs")].filter(Boolean).join(" and ");
    const hint = [
      VALUE_HINTS.find(([cardNames, name]) => cardNames.test(card) && name.test(v.name))?.[2],
      card.startsWith("MAT1 ") && v.name === "G" ? "Leave it empty to follow E and NU." : v.can_be_blank && "Leave it empty for a blank field.",
      users && `${withHash(card)} is ${own ? "" : "also "}used by ${users}, which change${properties + elements === 1 ? "s" : ""} too.`,
    ].filter(Boolean).join(" ");
    return {
      ...command,
      input: {
        hint, value: () => (v.value === null ? "" : names?.test(v.name) ? v.value.toExponential() : String(v.value)),
        save: (typed) => set(v.can_be_blank && typed.trim() === "" ? null : parseNumber(typed)),
      },
    };
  };
  const [{ title: name, added, plies, values }] = cards;
  const pid = values.find((v) => v.name === "PID");
  const property = pid && state.info.model.properties.find((t) => { const [card, id] = t.split(" "); return Number(id) === pid.value && pid.kind.split(" or ").includes(card); });
  const link = property && cardCommand(property);
  const edited = () => state.info.model.settings.cards ?? {};
  const fromFile = cards.filter((c) => !c.added);
  return [
    { title: "Solve now", words: "run", available: () => canSolve() && Object.keys(incomplete).length === 0, run: () => solve() },
    ...(added && name.startsWith("PCOMP") ? [{
      title: "Number of plies", detail: String(plies),
      input: {
        hint: "Plies are added or removed at the end, which is the top.", value: () => String(plies),
        save: async (typed) => {
          const n = parseNumber(typed);
          if (!Number.isInteger(n) || n < 1) throw new Error("The number of plies must be a whole number above 0.");
          const settings = structuredClone(state.info.model.settings);
          settings.added[name] = n;
          for (const key of Object.keys(settings.cards?.[name] ?? {})) if (Number(/^Ply (\d+) /.exec(key)?.[1]) > n) delete settings.cards[name][key];
          await changeSettings(settings);
          await load();
        },
      },
    }] : []),
    ...cards.flatMap((card, i) => card.values.map((v) => row(card, i === 0, v))),
    ...(/^P/.test(name) ? [{ ...assignCommand(name), title: "Assign to elements", words: "apply pid use" }] : []),
    ...(link ? [{ ...link, words: "property", detail: () => link.detail() || "property" }] : []),
    {
      title: "Reset to the file's values", words: "undo", stay: true, available: () => fromFile.some((c) => c.title in edited()),
      run: () => change((all) => { for (const c of fromFile) delete all[c.title]; }),
    },
    {
      title: `Remove ${withHash(name)}`, words: "delete undo", back: true, available: () => added,
      run: () => {
        const settings = structuredClone(state.info.model.settings);
        delete settings.added[name];
        delete settings.cards?.[name];
        return changeSettings(settings).catch((e) => { throw new Error(`${withHash(name)} is still in use. ${e.message}`); });
      },
    },
  ];
}

/** Whether there is a model that was not solved yet with the current settings. */
const canSolve = () => state.info !== null && !isSolving() && (!isSolved() || state.info.model.stale);

/** Title of the page, and whether the results are out of date. */
function showTitle() {
  $("title").textContent = current().title || "NASTRAN viewer";
  $("stale").hidden = !state.info.model.stale;
}

function showSubcases() {
  const { subcases } = state.info;
  $("subcase").replaceChildren(...subcases.map((s, i) => el("option", { value: i, textContent: s.label ? `${s.id}: ${s.label}` : s.id })));
  $("subcase-row").hidden = Boolean(sweep) || subcases.length < 2;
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
    el("td", { textContent: rigid[i] ? "Rigid" : unstable[i] ? "Unstable" : short(f) }),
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
  for (const id of ["overview", "checks"]) $(id).hidden = id !== name;
  $("show-checks").setAttribute("aria-expanded", name === "checks");
  if (!state.info) return;
  showOverview();
  markMode();
  showMarks();
}

const togglePanel = (name) => openPanel($(name).hidden ? name : null);

// ---- model checks ----------------------------------------------------------------------------

/** In place of directions, for the grids of a model that was not solved. */
const UNCONNECTED = "unconnected";
/** AUTOSPC groups in which a translation has no stiffness, or a scalar point. */
const isLoose = ([directions]) => directions === "" || /[123]/.test(directions);
const MAX_LINKS = 24;

async function loadChecks() {
  if (sweep) return; // these need the normal result of the point, which takes long
  const { subcase } = state;
  if (!state.checks.has(subcase)) {
    try {
      const checks = await getJson(`/api/${subcase}/checks`, state.info.revision);
      state.checks.set(subcase, checks);
      // Mark what probably is a mistake. Rotations can be missing at every grid of a solid model.
      state.marked.set(subcase, new Set([UNCONNECTED, ...checks.autospc.filter(isLoose).map(([directions]) => directions)]));
    } catch (e) {
      if (e.outdated) return void catchUp().catch(showError);
      if (subcase === state.subcase) $("checks-list").replaceChildren(el("p", { textContent: `Not available: ${e.message}` }));
      return;
    }
  }
  if (subcase === state.subcase) { showChecks(); showMarks(); }
}

/** Five digits, which fits the panel; the tooltip has more. */
const inertia = (v) => (v !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3) ? v.toExponential(3) : String(Number(v.toPrecision(5))));

function showChecks() {
  const c = state.checks.get(state.subcase);
  const marked = state.marked.get(state.subcase);
  const problems = c.warnings.length + (c.autospc.some(isLoose) ? 1 : 0);
  // Only there when it has something to say; the panel can always be opened from the palette.
  $("show-checks").hidden = problems === 0;
  $("show-checks").querySelector("span").textContent = `${problems} problem${problems === 1 ? "" : "s"}`;
  const heading = (textContent) => el("h2", { textContent });
  const text = (textContent, className = "") => el("p", { textContent, className });

  const group = ([directions, ids]) => {
    const input = el("input", { type: "checkbox", checked: marked.has(directions), title: "Mark these grids on the model" });
    input.onchange = () => { marked[input.checked ? "add" : "delete"](directions); showMarks(); };
    const name = directions === "" ? "Scalar points" : directions === UNCONNECTED ? "Mark on the model" : [...directions].map((d) => (d < 4 ? `T${d}` : `R${d - 3}`)).join(" ");
    const count = `${ids.length} ${directions === "" ? "point" : "grid"}${ids.length === 1 ? "" : "s"}`;
    const row = directions === "" ? el("label", {}, el("span", { textContent: name }), count)
      : el("label", {}, input, el("span", { textContent: name }), count);
    const loose = isLoose([directions]) || directions === UNCONNECTED;
    const links = !loose ? [] : ids.slice(0, MAX_LINKS).map((id) => (directions === "" ? el("span", { textContent: ` ${id} ` })
      : el("button", { type: "button", textContent: id, title: `Select grid ${id} and zoom in on it`, onclick: () => goTo({ grid: state.mesh.gridIndex.get(id) }) })));
    if (loose && ids.length > MAX_LINKS) links.push(` and ${ids.length - MAX_LINKS} more`);
    return el("li", { className: loose ? "" : "usual" }, row, ...links);
  };
  const loose = c.autospc.filter(isLoose), usual = c.autospc.filter((g) => !isLoose(g));
  const what = c.autospc_fixed ? "fixed by AUTOSPC" : "left free (AUTOSPC is off)";
  const rigid = current().rigid.filter(Boolean).length;

  $("checks-list").replaceChildren(
    ...(problems ? [] : [text("No problems found.")]),
    ...(c.warnings.length ? [heading("Warnings"), el("ul", {}, ...c.warnings.map((w) => el("li", { textContent: w })))] : []),
    ...(loose.length ? [
      heading("Loose grids"),
      text(`These have no stiffness in at least one translation, ${what}. Often a connection is missing.`, "note"),
      el("ul", {}, ...loose.map(group)),
    ] : []),
    ...(usual.length ? [
      heading("Rotations without stiffness"),
      text(`Usual for grids of solids, rods and flat shells; ${what}.`, "note"),
      el("ul", {}, ...usual.map(group)),
    ] : []),
    ...(c.unconnected?.length ? [
      heading("Unconnected grids"),
      text("No element uses these, apart from masses. Usual for orientation points.", "note"),
      el("ul", {}, group([UNCONNECTED, c.unconnected])),
    ] : []),
    ...(c.skipped?.length ? [
      heading("Cards not shown"),
      list(c.skipped.map(([name, count]) => [name, String(count)])),
    ] : []),
    ...(c.mass === null ? [] : massRows(c)),
    ...(isSolved() ? [
      heading("Modes"),
      list([["Rigid-body modes", String(rigid)], ["All modes found", c.modes_verified ? "yes, verified" : "not verified"]]),
    ] : []),
  );
}

/** Mass, center of gravity and inertia, for the checks panel. */
function massRows(c) {
  const heading = (textContent) => el("h2", { textContent });
  const showCg = el("input", { type: "checkbox", checked: state.showCg });
  showCg.onchange = () => { state.showCg = showCg.checked; redraw(); };
  return [
    heading("Mass"),
    list([
      [c.wtmass === 1 ? "Total" : "Total, before WTMASS", c.mass],
      ...(c.wtmass === 1 ? [] : [["Total × WTMASS", c.mass * c.wtmass]]),
      ...(c.cg?.map((v, k) => [`Center of gravity ${"XYZ"[k]}`, v]) ?? [["Center of gravity", "none"]]),
    ]),
    ...(c.cg ? [el("label", {}, showCg, "Show the center of gravity")] : []),
    heading("Inertia matrix"),
    el("table", {},
      el("thead", {}, el("tr", {}, ...["", "X", "Y", "Z"].map((textContent) => el("th", { textContent })))),
      el("tbody", {}, ...c.inertia.map((row, k) => el("tr", {}, el("th", { textContent: "XYZ"[k] }),
        ...row.map((v) => el("td", { textContent: inertia(v), title: num(v) })))))),
  ];
}

/** Marks the chosen groups on the model while the panel is open. */
function showMarks() {
  redraw();
  const checks = state.checks.get(state.subcase);
  if (!state.mesh || !checks) return;
  const marked = state.marked.get(state.subcase);
  const all = [...checks.autospc, [UNCONNECTED, checks.unconnected ?? []]];
  const groups = $("checks").hidden ? [] : all.filter(([directions]) => directions !== "" && marked.has(directions));
  view.setMarks(groups.flatMap(([, ids]) => ids.map((id) => state.mesh.gridIndex.get(id))));
}

/** The usual symbol, at the undeformed position, also through the model. */
function drawCg(ctx) {
  const checks = state.checks.get(state.subcase);
  if ($("checks").hidden || !state.showCg || !checks?.cg) return;
  if (!inWindow(point.fromArray(checks.cg.map((v, k) => v - state.mesh.center[k])))) return;
  const ratio = window.devicePixelRatio, r = 8 * ratio;
  const x = ((point.x + 1) / 2) * ctx.canvas.width, y = ((1 - point.y) / 2) * ctx.canvas.height;
  for (let quarter = 0; quarter < 4; quarter++) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, r, (quarter * Math.PI) / 2, ((quarter + 1) * Math.PI) / 2);
    ctx.fillStyle = quarter % 2 ? "#ffffff" : "#12161c";
    ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.save();
  ctx.lineWidth = 1.5 * ratio;
  ctx.strokeStyle = "#ffffff";
  ctx.stroke();
  ctx.restore();
  ctx.strokeText("CG", x, y - r - 4 * ratio);
  ctx.fillStyle = "#ffffff";
  ctx.fillText("CG", x, y - r - 4 * ratio);
}

// ---- groups -------------------------------------------------------------------------------

/** With more properties than this, those on the same type of card share a row that can be opened. */
const MAX_PROPERTY_ROWS = 20;

/**
 * Elements without a property are grouped by type in both groupings. `rows` has what the list shows:
 * one row per group or, for many properties, per card. Groups that are also in `before` look the same.
 */
function makeGroups(kind, before) {
  const m = state.mesh;
  const { regrouped, settings } = state.info.model;
  // Changes since the solve count too.
  const now = new Map(regrouped);
  const property = (e) => (m.elem_prop[e] === NONE ? null : now.get(m.elem_ids[e]) ?? m.properties[m.elem_prop[e]].join(" "));
  const byKey = new Map();
  const of = new Uint32Array(m.nElems);
  const groups = [];
  const add = (key, group) => {
    byKey.set(key, groups.length);
    groups.push({ index: groups.length, count: 0, opacity: 1, visible: true, ...group });
  };
  const addProperty = (title) => {
    const [card, pid] = title.split(" ");
    add(title, { card, name: withHash(title), order: Number(pid) });
  };
  for (let e = 0; e < m.nElems; e++) {
    const title = kind === "property" ? property(e) : null;
    const key = title ?? m.elem_type[e];
    if (!byKey.has(key)) {
      if (title) addProperty(title);
      else add(key, { name: m.types[key] + (kind === "property" ? " (no property)" : ""), order: 1e9 + key });
    }
    of[e] = byKey.get(key);
    groups[of[e]].count++;
  }
  // New properties are listed before they have elements.
  if (kind === "property") for (const title of Object.keys(settings.added ?? {})) if (title.startsWith("P") && !byKey.has(title)) addProperty(title);
  const sorted = [...groups].sort((a, b) => a.order - b.order || (a.name < b.name ? -1 : 1));
  const old = new Map(before?.groups.map((g) => [g.name, g]));
  sorted.forEach((g, i) => {
    const { color = before ? null : PALETTE[i % PALETTE.length], opacity = 1, visible = true } = old.get(g.name) ?? {};
    Object.assign(g, { color, opacity, visible });
  });
  // Groups that join the others take the color that is used least.
  const uses = (color) => groups.filter((g) => g.color === color).length;
  for (const g of sorted) g.color ??= PALETTE.reduce((a, b) => (uses(b) < uses(a) ? b : a));
  const nested = groups.filter((g) => g.card).length > MAX_PROPERTY_ROWS;
  const rows = [], byCard = new Map();
  for (const g of sorted) {
    const row = nested && byCard.get(g.card);
    if (row) {
      row.members.push(g);
      row.name = g.card;
    } else {
      rows.push({ name: g.name, members: [g], open: false });
      if (g.card) byCard.set(g.card, rows.at(-1));
    }
  }
  const open = new Set(before?.rows.filter((r) => r.open).map((r) => r.name));
  for (const r of rows) r.open = open.has(r.name);
  return { groups, rows, of };
}

/** Brings the groups by property in line with new properties and changed PIDs. */
function regroup() {
  if (!state.groups) return;
  state.groups.property = makeGroups("property", state.groups.property);
  if (checked("grouping") === "property") showGroups();
}

function applyGroups() {
  const { groups, of } = state.groups[checked("grouping")];
  const looks = groups.map((g) => [
    ...[1, 3, 5].map((i) => parseInt(g.color.slice(i, i + 2), 16)), g.visible ? Math.round(255 * g.opacity) : 0,
  ]);
  view.setLook((e) => looks[of[e]]);
  $("toggle-all").textContent = groups.some((g) => g.visible) ? "Hide all" : "Show all";
  relabel();
}

const OPACITY_STEP = 0.05;

/** The rows in the list, including those of the groups below an open row. */
let shownRows = [];

/** Click a row to hide or show its groups, drag across it to set their opacity. */
function groupRow(r) {
  const { members } = r, many = members.length > 1;
  const same = (key) => members.every((g) => g[key] === members[0][key]);
  const fill = el("div", { className: "fill" });
  const slider = el("div", { className: "slider", tabIndex: 0, role: "slider", title: many ? `${r.name}: ${members.length} properties` : r.name, ariaLabel: `Opacity of ${r.name}`, ariaValueMin: 0, ariaValueMax: 100 }, fill);
  const color = el("input", { type: "color", title: many ? "Change color of all" : "Change color", ariaLabel: `Color of ${r.name}` });
  const value = el("span", { className: "value" });
  r.middle = el("span");
  const row = el("li", {}, slider, color, el("span", { className: "name", textContent: many ? `${r.name} (${members.length})` : r.name }), r.middle, value);
  if (many) {
    r.arrow = el("button", { type: "button", className: "arrow", ariaLabel: `Properties of ${r.name}`, ariaExpanded: r.open });
    r.arrow.onclick = () => {
      r.open = !r.open;
      showGroups();
      r.arrow.focus({ preventScroll: true });
    };
    color.before(r.arrow);
  }
  /** Average opacity, with 0 for hidden groups. */
  const average = () => members.reduce((sum, g) => sum + (g.visible ? g.opacity : 0), 0) / members.length;
  r.show = () => {
    const percent = Math.round(100 * average()), visible = members.filter((g) => g.visible).length;
    row.className = [visible ? "" : "off", r.child ? "child" : "", same("color") ? "" : "mixed"].join(" ");
    fill.style.width = `${percent}%`;
    color.value = members[0].color;
    fill.style.background = color.style.borderColor = same("color") ? members[0].color : "";
    color.style.setProperty("--colors", members.slice(0, 4).map((g, i, a) => `${g.color} 0 ${(100 * (i + 1)) / a.length}%`).join(", "));
    value.textContent = !visible ? "Hidden" : visible < members.length ? `${visible} of ${members.length}` : same("opacity") ? `${percent} %` : "Mixed";
    slider.ariaValueNow = percent;
    slider.ariaValueText = value.textContent;
  };
  const changed = () => {
    for (const other of shownRows) other.show(); // the row this one belongs to, or those below it
    applyGroups();
  };
  const toggle = () => {
    const visible = !members.some((g) => g.visible);
    for (const g of members) g.visible = visible;
    changed();
  };
  const opacities = () => members.map((g) => g.opacity);
  /** Zero hides the groups, which keep their opacity in `before` for when they are shown again. */
  const set = (opacity, before) => {
    const steps = Math.round(20 * Math.min(1, opacity)), visible = steps > 0;
    const next = (i) => (visible ? steps / 20 : before[i]);
    if (members.every((g, i) => g.visible === visible && g.opacity === next(i))) return;
    members.forEach((g, i) => Object.assign(g, { visible, opacity: next(i) }));
    changed();
  };

  let drag = null;
  slider.onpointerdown = (e) => {
    if (e.button !== 0) return;
    drag = { x: e.clientX, before: opacities(), moved: false };
    slider.setPointerCapture(e.pointerId);
  };
  slider.onpointermove = (e) => {
    if (!drag || (!drag.moved && Math.abs(e.clientX - drag.x) < 4)) return;
    drag.moved = true;
    const box = slider.getBoundingClientRect();
    set((e.clientX - box.left) / box.width, drag.before);
  };
  slider.onpointerup = () => { if (drag && !drag.moved) toggle(); drag = null; };
  slider.onpointercancel = () => { drag = null; };
  slider.onkeydown = (e) => {
    const step = { ArrowRight: OPACITY_STEP, ArrowUp: OPACITY_STEP, ArrowLeft: -OPACITY_STEP, ArrowDown: -OPACITY_STEP }[e.key];
    if (step) set(average() + step, opacities());
    else if (e.key === " " || e.key === "Enter") toggle();
    else return;
    e.preventDefault();
  };
  color.oninput = () => {
    const picked = color.value;
    for (const g of members) g.color = picked;
    changed();
  };
  r.show();
  return row;
}

/** Whether the current mode has strain energies to show. */
const energyUsable = () => Boolean(state.energy) && !isRigid() && !isUnstable() && state.energy.total > 0;

/** The middle column: each row's share of the mode's strain energy while coloring by it, else its element count. */
function showShares() {
  if (!state.groups) return;
  const { groups, rows, of } = state.groups[checked("grouping")];
  const byEnergy = $("color").value === "energy" && Boolean(state.shape);
  $("group-columns").hidden = !byEnergy;
  // Stays null for groups whose elements have no strain energy, such as rigid ones.
  const shares = groups.map(() => null);
  if (byEnergy && energyUsable()) {
    state.energy.percent.forEach((p, e) => { if (!Number.isNaN(p)) shares[of[e]] += p; });
  }
  const shareOf = (r) => r.members.reduce((sum, g) => (shares[g.index] === null ? sum : sum + shares[g.index]), null);
  // The highest property is marked, and also the highest row, which can be of another card.
  const top = shares.reduce((a, b) => Math.max(a, b), 0), topRow = rows.reduce((a, r) => Math.max(a, shareOf(r)), 0);
  shownRows.forEach((r) => {
    const share = shareOf(r);
    r.middle.textContent = !byEnergy ? r.members.reduce((sum, g) => sum + g.count, 0)
      : share !== null ? `${share < 0.05 ? "0" : share.toFixed(1)} %`
      : state.energy ? "–" : "…";
    r.middle.className = share !== null && share === (r.child ? top : topRow) ? "count top" : "count";
  });
}

function showGroups() {
  shownRows = state.groups[checked("grouping")].rows.flatMap((r) => [
    r, ...(r.open ? r.members.map((g) => ({ name: g.name, members: [g], child: true })) : []),
  ]);
  $("groups").replaceChildren(...shownRows.map(groupRow));
  showShares();
  applyGroups();
}

function toggleAll() {
  const { groups } = state.groups[checked("grouping")];
  const visible = !groups.some((g) => g.visible);
  for (const g of groups) g.visible = visible;
  showGroups();
}

// ---- color and legend -----------------------------------------------------------------------

function applyColor() {
  const u = view.uniforms;
  const choice = $("color").value;
  const { shape, energy } = state;
  const signed = ["0", "1", "2"].includes(choice);
  // Magnitude and strain energy are never negative, so flat coloring has no use there.
  for (const input of document.querySelectorAll('input[name="style"]')) input.disabled = !signed;
  const flat = signed && checked("style") === "flat";
  $("style").hidden = choice === "group";
  if (!signed) document.querySelector('input[name="style"][value="gradient"]').checked = true;
  u.uFlat.value = flat;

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
    if (max === 0) legend.push(el("p", { textContent: "Zero in this mode." }));
    else if (flat) legend.push(swatch(FLAT.positive, `Positive, up to ${text(up)}`), swatch(FLAT.negative, `Negative, down to ${text(-down)}`));
    else if (signed) legend.push(bar(RAMPS.diverging), ticks(text(-max), "0", text(max)));
    else legend.push(bar(RAMPS.sequential), ticks("0", text(max)));
  }
  $("legend").replaceChildren(...legend);
  $("legend").hidden = legend.length === 0;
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

const list = (rows) => el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, typeof v === "number" ? num(v) : v)]));

/** An ID in the panel that opens the palette with `command` to choose another. */
const idButton = (textContent, command) => el("button", { type: "button", className: "id", title: `Change ${command.prompt}`, textContent, onclick: () => palette.show([command]) });

/** Lets the user choose another property for the element `title`, which has the property `current`. */
function choosePid(title, current) {
  const { properties, incomplete } = state.info.model, type = title.split(" ")[0];
  const run = (p) => {
    const settings = structuredClone(state.info.model.settings);
    ((settings.cards ??= {})[title] ??= {}).PID = Number(p.split(" ")[1]);
    changeSettings(settings).catch(showError);
  };
  return {
    title: "Property", prompt: `the property of ${withHash(title)}`,
    options: properties.filter((p) => ELEMENTS_OF[p.split(" ")[0]].includes(type) && !(p in incomplete))
      .map((p) => ({ title: withHash(p), words: p.split(" ")[1], detail: p === current ? "current" : "", run: () => run(p) })),
  };
}

/**
 * Lets the user choose another material for `field` of the card `owner`: a CONROD, or the property of
 * the element `title`. If more elements have that property, the change can be for this one only.
 */
function chooseMid(owner, field, title, current) {
  const { materials, incomplete } = state.info.model;
  const kinds = /^(PSHELL|PCOMP) /.test(owner) ? ["MAT1", "MAT8"] : ["MAT1"];
  const count = owner === title ? 1 : state.groups.property.groups.find((g) => g.name === withHash(owner))?.count ?? 1;
  const run = async (mid, alone) => {
    try {
      const settings = structuredClone(state.info.model.settings);
      let target = owner;
      if (alone) {
        target = `${owner.split(" ")[0]} ${nextId(state.info.model.properties)}`;
        await addCard(settings, target, owner);
        (settings.cards[title] ??= {}).PID = Number(target.split(" ")[1]);
      }
      ((settings.cards ??= {})[target] ??= {})[field] = mid;
      await changeSettings(settings);
    } catch (e) {
      showError(e);
    }
  };
  const option = (m) => {
    const mid = Number(m.split(" ")[1]), row = { title: withHash(m), words: String(mid), detail: mid === current ? "current" : "" };
    if (count === 1) return { ...row, run: () => run(mid, false) };
    return {
      ...row, prompt: `Use ${withHash(m)} for`,
      options: [
        { title: `Only ${withHash(title)}`, detail: `gets a copy of ${withHash(owner)}`, run: () => run(mid, true) },
        { title: `All ${count.toLocaleString("en-US")} elements of ${withHash(owner)}`, run: () => run(mid, false) },
      ],
    };
  };
  return {
    title: "Material", prompt: `the material for ${field} of ${withHash(owner)}`,
    options: materials.filter((m) => kinds.includes(m.split(" ")[0]) && !(m in incomplete)).map(option),
  };
}

const CP_NAMES = [
  ["rectangular", "X", "Y", "Z"], ["cylindrical", "R", "θ (deg)", "Z"], ["spherical", "R", "θ (deg)", "φ (deg)"],
];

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
  const eid = state.mesh.elem_ids[hit.element];
  try {
    const details = await getJson(`/api/${subcase}/element/${eid}`, state.info.revision);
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

function energyRow(e) {
  if (!["CONM2", "RBE2", "RBE3"].includes(state.mesh.types[state.mesh.elem_type[e]])) {
    if (isRigid()) return "not meaningful (rigid-body mode)";
    if (isUnstable()) return "not defined (unstable mode)";
    if (!isDrawnMode()) return "…"; // `energy` is that of another mode
    if (!state.energy) return "not computed yet (color by strain energy)";
    const p = state.energy.percent[e];
    return `${short(p)} % (${short((p / 100) * state.energy.total)})`;
  }
  return "none (no stiffness)";
}

/** Which rows of a card are moduli or stiffnesses. K1 and K2 of beams are shear factors, not these. */
const SCIENTIFIC = [[/^MAT/, /^[EG]/], [/^(CELAS|PELAS|PBUSH)/, /^K/]];

/** "MAT8 3" as "MAT8 #3": many card names end in a digit, so this sets the ID apart. */
const withHash = (title) => title.replace(/ (\d+)$/, " #$1");

/**
 * Heading and rows of an element, property or material card named `title`. `solved` has the rows that
 * the results were solved with, if they may differ, and `choose(field, id)` the command to change a material.
 */
function card(title, rows, solved, choose, heading = withHash(title)) {
  const names = SCIENTIFIC.find(([cards]) => cards.test(title))?.[1];
  const format = (name, v) => (typeof v !== "number" ? v : names?.test(name) ? scientific(v) : num(v));
  const before = new Map(solved);
  return [el("h2", { textContent: heading }), list(rows.map(([name, v]) => {
    const text = format(name, v);
    const shown = choose && /^MID[1-4]?$/.test(name) ? idButton(text, choose(name, v)) : text;
    return [name, before.has(name) && before.get(name) !== v ? changedValue(shown, format(name, before.get(name))) : shown];
  }))];
}

/** A value that is not the one the results were solved with. */
const changedValue = (now, before) => el("span", { className: "changed" }, now, ` (solved: ${before})`);

/** The rows of a property card, with the plies of a laminate as a table so that they line up. */
function propertyCard({ title, values }, materials, solved, choose) {
  const names = new Map(materials.map((m) => [m.title.split(" ")[1], withHash(m.title)]));
  const rows = [], plies = [];
  for (const [name, v] of values) {
    const ply = name.startsWith("Ply ") && /^MID (\d+), T (.+), (.+°)$/.exec(v);
    if (ply) {
      const material = names.get(ply[1]) ?? `MID ${ply[1]}`;
      const before = new Map(solved).get(name);
      const cells = [name.slice(4), choose ? idButton(material, choose(`${name} MID`, Number(ply[1]))) : material, num(Number(ply[2])), ply[3]];
      plies.push(el("tr", before !== undefined && before !== v ? { className: "changed", title: `Solved with ${before}` } : {}, ...cells.map((c) => el("td", {}, c))));
    }
    else rows.push([name, v]);
  }
  if (!plies.length) return card(title, rows, solved, choose);
  return [...card(title, rows, solved), el("table", {},
    el("thead", {}, el("tr", {}, ...["Ply", "Material", "T", "Angle"].map((textContent) => el("th", { textContent })))),
    el("tbody", {}, ...plies))];
}

function showInfo() {
  const box = $("info");
  const s = state.selection;
  box.hidden = !s;
  if (!s) return;
  const m = state.mesh;
  const close = el("button", { type: "button", textContent: "×", ariaLabel: "Clear selection", onclick: () => select(null) });
  const head = (text) => el("header", {}, el("strong", { textContent: text }), close);
  if (s.grid !== undefined) {
    const g = s.grid;
    const [kind, ...names] = CP_NAMES[m.grid_cp_kind[g]];
    const cp = m.grid_cp[g];
    const at = (a) => [0, 1, 2].map((k) => a[3 * g + k]);
    box.replaceChildren(
      head(`Grid #${m.grid_ids[g]}`),
      el("h2", { textContent: cp === 0 ? "CP 0 (basic)" : `CP ${cp} (${kind})` }),
      list(at(m.grid_xyz_cp).map((v, k) => [names[k], v])),
      el("h2", { textContent: "Basic" }), list(at(m.grid_xyz_basic).map((v, k) => ["XYZ"[k], v])),
    );
    return;
  }
  const e = s.element;
  const d = s.subcase === state.subcase ? s.details : null; // those of another subcase or point can differ
  const prop = m.elem_prop[e];
  const grids = Array.from(m.conn_ids.subarray(m.conn_offset[e], m.conn_offset[e + 1])).join(", ");
  const title = `${m.types[m.elem_type[e]]} ${m.elem_ids[e]}`, owner = d?.property?.title;
  /** The rows of the same card when the results were solved. */
  const solved = (name) => [d.solved?.property, ...(d.solved?.materials ?? [])].find((c) => c?.title === name)?.values;
  const choose = (of) => (canEdit() ? (field, id) => chooseMid(of, field, title, id) : null);
  const cards = d ? [
    ...(d.values.length ? card(d.type, d.values, d.solved?.values, choose(title), "Element") : []),
    ...(d.property ? propertyCard(d.property, d.materials, solved(owner), choose(owner)) : []),
    ...d.materials.flatMap((c) => card(c.title, c.values, solved(c.title))),
  ] : [];
  let pid = prop === NONE ? "none" : String(d?.pid ?? m.properties[prop][1]);
  if (owner && canEdit()) pid = idButton(pid, choosePid(title, owner));
  if (d?.solved && d.solved.pid !== d.pid) pid = changedValue(pid, d.solved.pid);
  box.replaceChildren(
    head(withHash(title)),
    list([
      ["Grids", grids], ["Property ID", pid],
      ...(hasEnergies() && current().frequencies.length ? [[`Strain energy, mode ${state.mode + 1}`, energyRow(e)]] : []),
      ...(isDrawn(e) ? [] : [["Not drawn", "inside the model"]]),
    ]),
    ...cards,
  );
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
  const element = mesh.elem_ids.indexOf(id);
  const type = element < 0 ? null : mesh.types[mesh.elem_type[element]];
  if (type && ["", "E", "ELEMENT", type].includes(kind)) out.push({ name: `${type} #${id}`, hit: { element } });
  return out;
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
  const half = Math.tan((view.camera.fov * Math.PI) / 360) * Math.min(1, view.camera.aspect);
  let distance = Math.max(6 * radius, 1.3 * (radius + motion)) / half;
  const from = { target: view.controls.target.clone(), offset: view.camera.position.clone().sub(view.controls.target) };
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
    view.place(
      moved.lerpVectors(from.target, target, s),
      point.copy(first).applyQuaternion(turned.identity().slerp(turn, s)),
      start * (distance / start) ** s,
    );
    return t === 1;
  };
  redraw();
}

// ---- labels --------------------------------------------------------------------------------

const labels = { ctx: $("labels").getContext("2d"), grids: [], elements: [], face: null, time: 0 };
const point = new THREE.Vector3();
const part = new THREE.Vector3();

/** In place of the number of a face: the one where the section plane cuts a solid. */
const CAP_FACE = 255;

/**
 * Label position of element `e`: the center of its drawn face `face`, or, if it has no faces, the
 * mean of its grid positions. False if it has neither.
 */
function elementPosition(e, out, face = labels.face[e]) {
  if (face === CAP_FACE) {
    if (view.capCenter(e, out)) return true;
    face = 0; // the plane has moved since
  }
  const { conn, conn_offset: offset, faces, faceOffset } = state.mesh;
  const [ids, from, to] = faceOffset[e + 1] > faceOffset[e]
    ? [faces, 3 * (faceOffset[e] + face), 3 * (faceOffset[e] + face + 1)] : [conn, offset[e], offset[e + 1]];
  let n = 0;
  out.set(0, 0, 0);
  for (let i = from; i < to; i++) {
    if (ids[i] !== NONE) { out.add(view.gridPosition(ids[i], part)); n++; }
  }
  if (n) out.divideScalar(n);
  return n > 0;
}

/** Projects `p` to the window; false if it is outside. */
function inWindow(p) {
  p.project(view.camera);
  return Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1 && Math.abs(p.z) <= 1;
}

/** Finds a visible point of element `e`, trying the face labeled before first. */
function locateElement(e, visible) {
  const { faceOffset } = state.mesh;
  const n = Math.max(1, faceOffset[e + 1] - faceOffset[e]);
  if (view.cut?.range.has(e) && elementPosition(e, point, CAP_FACE) && inWindow(point) && visible(e, point)) {
    labels.face[e] = CAP_FACE;
    return true;
  }
  const first = labels.face[e] === CAP_FACE ? 0 : labels.face[e];
  for (let k = 0; k < n; k++) {
    const face = (first + k) % n;
    if (elementPosition(e, point, face) && inWindow(point) && visible(e, point)) {
      labels.face[e] = face;
      return true;
    }
  }
  return false;
}

/**
 * Choose what to label: nearest to the viewer first, at most one per cell. `locate(i)` sets
 * `point` to the window position of item `i`, or returns false if it is not visible.
 */
function chooseLabels(count, locate, keep) {
  const { clientWidth: w, clientHeight: h } = $("view");
  const cells = new Map();
  for (let i = 0; i < count; i++) {
    if (!locate(i)) continue;
    if (keep.has(i)) point.z -= 2;
    const cell = Math.floor(((point.x + 1) / 2) * w / LABEL_CELL[0]) + 1000 * Math.floor(((1 - point.y) / 2) * h / LABEL_CELL[1]);
    const old = cells.get(cell);
    if (!old || point.z < old.z) cells.set(cell, { i, z: point.z });
  }
  return [...cells.values()].sort((a, b) => a.z - b.z).slice(0, MAX_LABELS).map((c) => c.i);
}

function drawLabels(now, animated) {
  const { ctx } = labels;
  const m = state.mesh;
  const show = { grids: $("grid-labels").checked, elements: $("element-labels").checked };
  // Going through all grids is too slow for every frame of a large model. The motion can hide or
  // uncover some; labels that stay visible are kept then, so that they do not keep changing.
  const moving = animated && !labelsStale && (show.grids || show.elements);
  if ((labelsStale && now - labels.time > 150) || (moving && now - labels.time > 250)) {
    const keep = (items) => new Set(moving ? items : []);
    labelsStale = false;
    labels.time = now;
    const visible = show.grids || show.elements ? view.visibility({ grid: show.grids, element: show.elements }) : null;
    labels.grids = show.grids ? chooseLabels(m.nGrids, (i) => view.gridShown(i) && inWindow(view.gridPosition(i, point)) && visible.grid(i, point), keep(labels.grids)) : [];
    labels.elements = show.elements ? chooseLabels(m.nElems, (i) => view.elementShown(i) && locateElement(i, visible.element), keep(labels.elements)) : [];
  }
  const { width, height } = ctx.canvas;
  const ratio = window.devicePixelRatio;
  ctx.clearRect(0, 0, width, height);
  ctx.font = `${11 * ratio}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.lineJoin = "round";
  ctx.lineWidth = 3 * ratio;
  ctx.strokeStyle = "#12161ccc";
  // Grid IDs are plain text above the grid, element IDs are on a tag at the element's center.
  const draw = (items, ids, position, tag) => {
    for (const i of items) {
      position(i, point);
      point.project(view.camera);
      const x = ((point.x + 1) / 2) * width, y = ((1 - point.y) / 2) * height + (tag ? 4 : -6) * ratio;
      if (tag) {
        const w = ctx.measureText(ids[i]).width + 6 * ratio;
        ctx.fillStyle = "#ffd479";
        ctx.fillRect(x - w / 2, y - 10.5 * ratio, w, 13.5 * ratio);
      } else ctx.strokeText(ids[i], x, y);
      ctx.fillStyle = tag ? "#12161c" : "#ffffff";
      ctx.fillText(ids[i], x, y);
    }
  };
  if (show.elements) draw(labels.elements, m.elem_ids, elementPosition, true);
  if (show.grids) draw(labels.grids, m.grid_ids, (i, out) => view.gridPosition(i, out), false);
  drawCg(ctx);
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
  if (!dirty && !animated && !labelsStale) return;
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

// ---- pictures ------------------------------------------------------------------------------

const GIF_FRAMES = 40; // per cycle; a multiple of 4
const GIF_SIZE = 1200; // pixels, of the longer side at most

const fileName = (extension) => !isSolved() ? `model.${extension}` : `subcase-${current().id}-mode-${state.mode + 1}.${extension}`;

/** Shows `text` on a button, and its own text again after a while if `done`. */
function tell(button, text, done = false) {
  const label = button.querySelector("span");
  label.dataset.text ??= label.textContent;
  clearTimeout(Number(label.dataset.timer));
  label.textContent = text;
  if (done) label.dataset.timer = setTimeout(() => { label.textContent = label.dataset.text; }, 2000);
}

/** Runs `draw`. Among the colors of a result the selected element would look like a high value, so it is not marked. */
function forPicture(draw) {
  const { uSelected, uColorMode } = view.uniforms, selected = uSelected.value;
  if (uColorMode.value !== COLOR.GROUP) uSelected.value = NONE;
  try {
    return draw();
  } finally {
    uSelected.value = selected;
    redraw();
  }
}

/** Copies the view as it is now. Saves it instead if the browser does not let the page copy. */
async function copyImage() {
  const button = $("copy-image");
  const canvas = el("canvas", { width: view.canvas.width, height: view.canvas.height });
  const scale = canvas.width / $("view").clientWidth;
  forPicture(() => {
    view.render(); // the drawing buffer is empty once the browser has shown it
    compose(canvas.getContext("2d"), [view.canvas, $("labels")], drawLegend($("legend"), $("view"), scale), scale);
  });
  const png = new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("The image is too large."))), "image/png");
  });
  try {
    // Safari only allows this right in the click, so the image is handed over as a promise.
    await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
    tell(button, "Copied", true);
  } catch {
    download(await png, fileName("png"));
    tell(button, "Saved", true);
  }
}

/** Saves one cycle of the motion, whatever shape is shown. Browsers cannot copy a GIF. */
async function saveGif() {
  const button = $("save-gif");
  button.disabled = true;
  tell(button, "0 %");
  try {
    await new Promise((resolve) => { setTimeout(resolve, 30); }); // show that before the page is busy
    const name = fileName("gif");
    const gif = forPicture(captureCycle);
    // The way back shows the same frames. Start at the peak, which is what a still preview shows.
    const last = GIF_FRAMES / 2;
    const order = Array.from({ length: GIF_FRAMES }, (_, i) => Math.abs(last - i));
    download(await gif.encode(order, PERIOD / GIF_FRAMES / 10, (p) => tell(button, `${Math.round(100 * p)} %`)), name);
    tell(button, "Saved", true);
  } catch (e) {
    tell(button, "Failed", true);
    throw e;
  } finally {
    button.disabled = false;
  }
}

/** Frames from the lowest to the highest point of the motion. Runs in one go, so nothing can change meanwhile. */
function captureCycle() {
  const { clientWidth, clientHeight } = $("view");
  const scale = Math.min(1, GIF_SIZE / Math.max(clientWidth, clientHeight));
  const gif = new Gif(Math.round(clientWidth * scale), Math.round(clientHeight * scale));
  const ctx = el("canvas", { width: gif.width, height: gif.height }).getContext("2d", { willReadFrequently: true });
  const shape = document.querySelector('input[name="shape"]:checked');
  document.querySelector('input[name="shape"][value="animated"]').checked = true;
  try {
    applyColor(); // the legend differs for a moving shape
    const legend = drawLegend($("legend"), $("view"), scale);
    // See-through elements must not vanish: keep even the faintest, on white.
    const threshold = view.hasTransparent ? Math.min(128, view.lowestAlpha / 2) : 128;
    labelsStale = false;
    for (let i = 0; i <= GIF_FRAMES / 2; i++) {
      const phase = Math.sin(Math.PI * (2 * i / GIF_FRAMES - 0.5));
      drawModel(phase, phase);
      labels.time = -Infinity; // choose labels anew in every frame
      drawLabels(0, true);
      compose(ctx, [view.canvas, $("labels")], legend, scale);
      gif.add(ctx.getImageData(0, 0, gif.width, gif.height).data, threshold, view.hasTransparent);
    }
  } finally {
    shape.checked = true;
    labels.time = 0;
    applyColor();
    relabel();
  }
  return gif;
}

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
$("solve-again").onclick = () => solve();
$("show-checks").onclick = () => togglePanel("checks");
for (const id of ["overview", "checks"]) $(`close-${id}`).onclick = () => { openPanel(null); $("open-palette").focus(); };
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
$("copy-image").onclick = () => { if (state.mesh) copyImage(); };
$("save-gif").onclick = () => { if (state.shape) saveGif(); };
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

const hasMesh = () => state.mesh !== null, hasShape = () => state.shape !== null;
const lookFrom = (direction) => { flight = null; view.view(direction); relabel(); };

/** What the palette offers. Add `keys` to any of these to give it a keyboard shortcut: see palette.js. */
/** The command palette, once it is made from the commands below. */
let palette = null;

/** Whether the model can be solved again with other values. */
const canEdit = () => hasMesh() && Boolean(state.info?.model.deck);

const COMMANDS = [
  {
    title: () => (isSolving() ? "Cancel solving" : "Solve for modes (SOL 103)"), words: "run analysis sol 103 normal modes eigenvalues frequencies solver",
    available: () => hasMesh() && (isSolving() || canSolve()), run: () => (isSolving() ? cancelSolve() : solve()),
  },
  {
    title: "Solution settings", words: "parameters param eigrl modes frequency wtmass coupmass autospc k6rot grdpnt title",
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
    title: "Edit element", words: "change values offset orientation theta mass conm2 conrod celas2 rbe eid", prompt: "ID of an element",
    available: () => canEdit(), search: elementOptions,
  },
  {
    title: "Assign property", words: "apply use replace pid many elements range", prompt: "Property to assign to elements",
    available: () => canEdit() && state.info.model.properties.length > 0, options: () => state.info.model.properties.map(assignCommand),
  },
  {
    title: "Add property", words: "new create copy pshell pcomp psolid pbar pbeam prod pelas pbush pid", prompt: "Kind of property, or one to copy",
    available: () => canEdit(), options: () => addOptions(NEW_PROPERTIES, state.info.model.properties, "Edit property"),
  },
  {
    title: "Add material", words: "new create copy mat1 mat8 mid", prompt: "Kind of material, or one to copy",
    available: () => canEdit(), options: () => addOptions(NEW_MATERIALS, state.info.model.materials, "Edit material"),
  },
  ...["Solution settings", "Edit property", "Edit material", "Edit element", "Assign property", "Add property", "Add material"].map((title) => ({
    title, words: "parameters param eigrl", available: () => hasMesh() && Boolean(state.info?.model.error),
    run: () => showError(new Error(`This cannot be solved: ${state.info.model.error}`)),
  })),
  { title: "Reload file", words: "read again open bdf refresh", available: () => hasMesh() && !isSolving() && Boolean(state.info?.model.can_reload), run: reloadFile },
  { title: () => ($("overview").hidden ? "Mode overview" : "Close mode overview"), words: "table frequencies effective mass", available: () => hasMesh() && isSolved() && !sweep, run: () => togglePanel("overview") },
  { title: () => ($("checks").hidden ? "Model checks" : "Close model checks"), words: "warnings problems autospc total mass center of gravity inertia matrix", available: () => hasMesh() && !sweep, run: () => togglePanel("checks") },
  { title: "Find element with the highest strain energy", words: "maximum peak", available: () => hasShape() && hasEnergies() && !isRigid() && !isUnstable(), run: findHighestEnergy },
  { title: "Next mode", keys: "Mod+ArrowRight", available: () => state.info !== null && state.mode < current().frequencies.length - 1, run: () => setMode(state.mode + 1) },
  { title: "Previous mode", keys: "Mod+ArrowLeft", available: () => state.info !== null && state.mode > 0, run: () => setMode(state.mode - 1) },
  { title: () => (state.cut.on ? "Turn off section cut" : "Section cut"), words: "plane slice clip inside", available: hasMesh, run: () => toggleCut() },
  { title: "Copy image", words: "screenshot picture clipboard png", available: hasMesh, run: copyImage },
  { title: "Save GIF", words: "animation export download", available: () => hasShape() && !$("save-gif").disabled, run: saveGif },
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

/** Colors by strain energy first, which computes it if needed. */
async function findHighestEnergy() {
  const { subcase, mode } = state;
  $("color").value = "energy";
  if (state.energy) applyColor();
  else await refresh();
  if (subcase === state.subcase && mode === state.mode) findElement();
}

/** Grids, elements and modes with the number typed, as commands. */
function searchNumber(typed) {
  if (!state.mesh) return [];
  const found = (matches(typed) ?? []).map(({ name, hit }) => ({ title: name, detail: "Select and zoom in", run: () => goTo(hit) }));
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

new ResizeObserver(resize).observe($("view"));
resize();
$("amplitude").oninput();
globalThis.nastranViewer = { view, state }; // for use from the browser console
requestAnimationFrame(frame);

await load("Loading…", async () => {
  state.info = await getJson("/api/info");
  if (state.info.sweep) {
    if (!hasEnergies()) $("color").querySelector('[value="energy"]').remove();
    const { SweepPanel } = await import("./sweep.js");
    sweep = new SweepPanel($("sweep"), state.info, goToPoint);
    state.subcase = sweep.nominal;
  }
  showSubcases();
});
if (state.info) {
  refresh();
  solve(false); // the page may have been reloaded meanwhile
}
