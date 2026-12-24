// The panel with the values of the selected grid or element.

import { $, cardNumber, count, el, list, num, short, withHash } from "./common.js";
import { NONE } from "./data.js";
import { cardCommand, chooseMid, choosePid, elementsWith } from "./editing.js";
import { app, canEdit, current, hasEnergies, isDrawnMode, isRigid, isUnstable, state } from "./state.js";

/** An ID in the panel that opens the palette with `command` to choose another. */
const idButton = (textContent, command) => el("button", {
  type: "button", className: "id", title: `Change ${command.prompt}`, textContent, onclick: () => app.palette.open([command]),
});

const CP_NAMES = [
  ["rectangular", "X", "Y", "Z"], ["cylindrical", "R", "θ (deg)", "Z"], ["spherical", "R", "θ (deg)", "φ (deg)"],
];

function energyRow(e) {
  if (!["CONM2", "RBE2", "RBE3", "RBAR"].includes(state.mesh.types[state.mesh.elem_type[e]])) {
    if (isRigid()) return "not meaningful (rigid-body mode)";
    if (isUnstable()) return "not defined (unstable mode)";
    if (!isDrawnMode()) return "…"; // `energy` is that of another mode
    if (!state.energy) return "not computed yet (color by strain energy)";
    const p = state.energy.percent[e];
    const text = `${short(p)} % (energy ${short((p / 100) * state.energy.total)})`;
    return el("span", { title: "The energy depends on how the mode shape is scaled; the percentage does not" }, text);
  }
  return "none (no stiffness)";
}

/** Heading of a card, which leads to all its values. `users` says what a change affects. */
function heading(title, text, users) {
  if (!canEdit()) return el("h2", { textContent: text });
  const name = withHash(title);
  return el("h2", { className: "with-action" }, text, el("button", {
    type: "button", textContent: "Edit", title: `Change the values of ${name}${users ? `, which ${users}` : ""}`, ariaLabel: `Edit ${name}`,
    onclick: () => app.palette.open([cardCommand(title)]),
  }));
}

/**
 * Heading and rows of an element, property or material card named `title`, with `how` it is headed. `solved` has the rows that
 * the results were solved with, if they may differ, and `choose(field, id)` the command to change a material.
 */
function card(title, rows, solved, choose, { text = withHash(title), users } = {}) {
  const format = (name, v) => (typeof v !== "number" ? v : cardNumber(title, name, v));
  const before = new Map(solved);
  return [heading(title, text, users), ...(users ? [el("p", { className: "users", textContent: users })] : []), list(rows.map(([name, v]) => {
    const value = format(name, v);
    const shown = choose && /^MID[1-4]?$/.test(name) ? idButton(value, choose(name, v)) : value;
    return [name, before.has(name) && before.get(name) !== v ? changedValue(shown, format(name, before.get(name))) : shown];
  }))];
}

/** "used by 1,200 elements", with those of all its properties for a material. */
function usedBy(title, users) {
  const n = users ? users.properties.reduce((sum, p) => sum + elementsWith(p), users.elements) : elementsWith(title);
  return n ? `used by ${count(n, "element")}` : "";
}

/** A value that is not the one the results were solved with. */
const changedValue = (now, before) => el("span", { className: "changed" }, now, ` (solved: ${before})`);

/** The rows of a property card, with the plies of a laminate as a table so that they line up. */
function propertyCard({ title, values }, materials, solved, choose, how) {
  const names = new Map(materials.map((m) => [m.title.split(" ")[1], withHash(m.title)]));
  const rows = [], plies = [];
  for (const [name, v] of values) {
    const ply = name.startsWith("Ply ") && /^MID (\d+), T (.+), (.+°)$/.exec(v);
    if (ply) {
      const material = names.get(ply[1]) ?? `MID ${ply[1]}`;
      const before = new Map(solved).get(name);
      const cells = [name.slice(4), choose ? idButton(material, choose(`${name} MID`, Number(ply[1]))) : material, num(Number(ply[2])), ply[3]];
      const changed = before !== undefined && before !== v;
      plies.push(el("tr", changed ? { className: "changed", title: `Solved with ${before}` } : {}, ...cells.map((c) => el("td", {}, c))));
    }
    else rows.push([name, v]);
  }
  if (!plies.length) return card(title, rows, solved, choose, how);
  return [...card(title, rows, solved, null, how), el("table", {},
    el("thead", {}, el("tr", {}, ...["Ply", "Material", "T", "Angle"].map((textContent) => el("th", { textContent })))),
    el("tbody", {}, ...plies))];
}

export function showInfo() {
  const box = $("info");
  const s = state.selection;
  box.hidden = !s;
  if (!s) return;
  const m = state.mesh;
  const close = el("button", { type: "button", textContent: "×", ariaLabel: "Clear selection", onclick: () => app.select(null) });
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
    ...(d.values.length ? card(title, d.values, d.solved?.values, choose(title), { text: "Element" }) : []),
    ...(d.property ? propertyCard(d.property, d.materials, solved(owner), choose(owner), { users: usedBy(owner) }) : []),
    ...d.materials.flatMap((c) => card(c.title, c.values, solved(c.title), null, { users: d.users ? usedBy(c.title, d.users[c.title]) : "" })),
  ] : [];
  let pid = prop === NONE ? "none" : String(d?.pid ?? m.properties[prop][1]);
  if (owner && canEdit()) pid = idButton(pid, choosePid(title, owner));
  if (d?.solved && d.solved.pid !== d.pid) pid = changedValue(pid, d.solved.pid);
  box.replaceChildren(
    head(withHash(title)),
    list([
      ["Grids", grids], ["Property ID", pid],
      ...(hasEnergies() && current().frequencies.length ? [[`Strain energy, mode ${state.mode + 1}`, energyRow(e)]] : []),
      ...(app.isDrawn(e) ? [] : [["Not drawn", "inside the model"]]),
    ]),
    ...cards,
    ...(state.info.sweep?.energies === false ? [
      el("p", { textContent: "A saved sweep has no element values. They are there while the sweep itself is shown, from Python." }),
    ] : []),
  );
}
