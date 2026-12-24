// The panel with the model checks, and the marks on the model that belong to it.

import { $, count, el, list, num, themeColor } from "./common.js";
import { getJson } from "./data.js";
import { cardCommand } from "./editing.js";
import { inWindow, point } from "./labels.js";
import { app, canEdit, current, isSolved, state, view } from "./state.js";

/** In place of directions, for the grids of a model that was not solved. */
const UNCONNECTED = "unconnected";
/** AUTOSPC groups in which a translation has no stiffness, or a scalar point. */
const isLoose = ([directions]) => directions === "" || /[123]/.test(directions);
const MAX_LINKS = 24;

/** Forgets the checks. An answer that is still on its way is for those before, so it is not kept. */
export function dropChecks() {
  state.checks = new Map();
  state.marked = new Map();
}

export async function loadChecks() {
  if (state.sweep) return; // these need the normal result of the point, which takes long
  const { subcase, checks: known } = state;
  if (!known.has(subcase)) {
    try {
      const checks = await getJson(`/api/${subcase}/checks`, state.info.revision);
      if (state.checks !== known) return; // dropped meanwhile, and asked for again
      state.checks.set(subcase, checks);
      // Mark what probably is a mistake. Rotations can be missing at every grid of a solid model.
      state.marked.set(subcase, new Set([UNCONNECTED, ...checks.autospc.filter(isLoose).map(([directions]) => directions)]));
    } catch (e) {
      if (state.checks !== known) return;
      if (e.outdated) return void app.catchUp().catch(app.showError);
      if (subcase === state.subcase) $("checks-list").replaceChildren(el("p", { textContent: `Not available: ${e.message}` }));
      return;
    }
  }
  if (subcase === state.subcase) { showChecks(); showMarks(); }
}

/** Five digits, which fits the panel; the tooltip has more. */
const inertia = (v) => (v !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3) ? v.toExponential(3) : String(Number(v.toPrecision(5))));

/** "CQUAD4 41", "Shell element 41", "GRID 7", "(first: 41)", "G7:T3" or "PSHELL 3" in a warning. */
const NAMED = /\b(?:([A-Za-z]\w*) |(first): |(G))#?(\d+)\b/g;

/** The text of a warning, with the IDs of elements and grids as links to them, and those of cards to their values. */
function withLinks(text) {
  if (!state.mesh) return [text]; // shown again once it is there
  const { properties, materials } = state.info.model;
  const out = [];
  let from = 0;
  for (const m of text.matchAll(NAMED)) {
    const [whole, word, first, , id] = m;
    const kind = first ? "element" : word ?? "grid", at = m.index + whole.length - id.length;
    const [hit] = app.matches(`${kind} ${id}`) ?? [];
    const named = () => (kind === "material" ? materials.find((t) => t.endsWith(` ${id}`))
      : [...properties, ...materials].find((t) => t === `${kind.toUpperCase()} ${id}`));
    const card = canEdit() && named();
    if (!hit && !card) continue;
    const link = hit ? { title: `Select ${hit.name} and zoom in on it`, onclick: () => app.goTo(hit.hit) }
      : { title: `Show the values of ${card}`, onclick: () => app.palette.open([cardCommand(card)]) };
    out.push(text.slice(from, at), el("button", { type: "button", textContent: id, ...link }));
    from = at + id.length;
  }
  return [...out, text.slice(from)];
}

export function showChecks() {
  const c = state.checks.get(state.subcase);
  const marked = state.marked.get(state.subcase);
  // The last warning can stand for many that are not listed.
  const problems = c.warnings.reduce((sum, w) => sum + (Number(/^(\d+) more elements have problems/.exec(w)?.[1]) || 1), 0) + (c.autospc.some(isLoose) ? 1 : 0);
  // Only there when it has something to say; the panel can always be opened from the palette.
  $("show-checks").hidden = problems === 0;
  $("show-checks").querySelector("span").textContent = count(problems, "problem");
  const heading = (textContent) => el("h2", { textContent });
  const text = (textContent, className = "") => el("p", { textContent, className });

  const group = ([directions, ids]) => {
    const input = el("input", { type: "checkbox", checked: marked.has(directions), title: "Mark these grids on the model" });
    input.onchange = () => { marked[input.checked ? "add" : "delete"](directions); showMarks(); };
    const name = directions === "" ? "Scalar points" : directions === UNCONNECTED ? "Mark on the model"
      : [...directions].map((d) => (d < 4 ? `T${d}` : `R${d - 3}`)).join(" ");
    const number = count(ids.length, directions === "" ? "point" : "grid");
    const row = directions === "" ? el("label", {}, el("span", { textContent: name }), number)
      : el("label", {}, input, el("span", { textContent: name }), number);
    const loose = isLoose([directions]) || directions === UNCONNECTED;
    const link = (id) => (directions === "" ? el("span", { textContent: ` ${id} ` }) : el("button", {
      type: "button", textContent: id, title: `Select grid ${id} and zoom in on it`, onclick: () => app.goTo({ grid: state.mesh.gridIndex.get(id) }),
    }));
    const links = loose ? ids.slice(0, MAX_LINKS).map(link) : [];
    if (loose && ids.length > MAX_LINKS) links.push(` and ${ids.length - MAX_LINKS} more`);
    return el("li", { className: loose ? "" : "usual" }, row, ...links);
  };
  const loose = c.autospc.filter(isLoose), usual = c.autospc.filter((g) => !isLoose(g));
  const what = c.autospc_fixed ? "fixed by AUTOSPC" : "left free (AUTOSPC is off)";
  const rigid = current().rigid.filter(Boolean).length;

  $("checks-list").replaceChildren(
    ...(problems ? [] : [text("No problems found.")]),
    ...(c.warnings.length ? [heading("Warnings"), el("ul", {}, ...c.warnings.map((w) => el("li", {}, ...withLinks(w))))] : []),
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

/** Without digits that are below a millionth of `size`, which are only round-off. The tooltip has the full number. */
function rounded(v, size) {
  const digits = 6 - Math.ceil(Math.log10(size));
  const text = num(Number(v.toFixed(Math.min(100, Math.max(0, digits)))) || 0);
  return el("span", { textContent: text, title: num(v) });
}

/** Mass, center of gravity and inertia, for the checks panel. */
function massRows(c) {
  const largest = Math.max(...c.inertia.flat().map(Math.abs));
  const about = [`About the ${c.cg ? "center of gravity" : "reference point"}, in basic axes`, ...(c.wtmass === 1 ? [] : ["before WTMASS"])].join(", ");
  const heading = (textContent) => el("h2", { textContent });
  const showCg = el("input", { type: "checkbox", checked: state.showCg });
  showCg.onchange = () => { state.showCg = showCg.checked; app.redraw(); };
  return [
    heading("Mass"),
    list([
      [c.wtmass === 1 ? "Total" : "Total, before WTMASS", c.mass],
      ...(c.wtmass === 1 ? [] : [["Total × WTMASS", c.mass * c.wtmass]]),
      ...(c.cg?.map((v, k) => [`Center of gravity ${"XYZ"[k]}`, state.mesh ? rounded(v, state.mesh.size) : v]) ?? [["Center of gravity", "none"]]),
    ]),
    ...(c.cg ? [el("label", {}, showCg, "Show the center of gravity")] : []),
    heading("Inertia matrix"),
    el("p", { className: "note", textContent: `${about}. The products of inertia have a minus sign, as in −Ixy.` }),
    el("table", {},
      el("thead", {}, el("tr", {}, ...["", "X", "Y", "Z"].map((textContent) => el("th", { textContent })))),
      el("tbody", {}, ...c.inertia.map((row, k) => el("tr", {}, el("th", { textContent: "XYZ"[k] }),
        ...row.map((v) => el("td", { textContent: inertia(Math.abs(v) < 1e-6 * largest ? 0 : v), title: num(v) })))))),
  ];
}

/** Marks the chosen groups on the model while the panel is open. */
export function showMarks() {
  app.redraw();
  const checks = state.checks.get(state.subcase);
  if (!state.mesh || !checks) return;
  const marked = state.marked.get(state.subcase);
  const all = [...checks.autospc, [UNCONNECTED, checks.unconnected ?? []]];
  const groups = $("checks").hidden ? [] : all.filter(([directions]) => directions !== "" && marked.has(directions));
  view.setMarks(groups.flatMap(([, ids]) => ids.map((id) => state.mesh.gridIndex.get(id))));
}

/** The usual symbol, at the undeformed position, also through the model. */
export function drawCg(ctx) {
  const checks = state.checks.get(state.subcase);
  if ($("checks").hidden || !state.showCg || !checks?.cg) return;
  if (!inWindow(point.fromArray(checks.cg.map((v, k) => v - state.mesh.center[k])))) return;
  const ratio = window.devicePixelRatio, r = 8 * ratio;
  const x = ((point.x + 1) / 2) * ctx.canvas.width, y = ((1 - point.y) / 2) * ctx.canvas.height;
  for (let quarter = 0; quarter < 4; quarter++) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, r, (quarter * Math.PI) / 2, ((quarter + 1) * Math.PI) / 2);
    ctx.fillStyle = quarter % 2 ? "#ffffff" : themeColor("bg");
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
