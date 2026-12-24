// The list of element groups, with their colors and opacities.

import { $, checked, count, el, withHash } from "./common.js";
import { NONE } from "./data.js";
import { cardCommand } from "./editing.js";
import { app, canEdit, energyUsable, state, view } from "./state.js";

/** Chosen to stay apart also with red-green color blindness. */
const PALETTE = [
  "#6fa8dc", "#e6a15c", "#7bc48a", "#d98a9b", "#d5bfff", "#97851d", "#c3f0e0", "#805b2c", "#8fe584", "#665895",
  "#a65cd9", "#727a83",
];
/** Opacity of the other groups while one is pointed at. */
const DIMMED = 0.1;

/** With more properties than this, those on the same type of card share a row that can be opened. */
const MAX_PROPERTY_ROWS = 20;

/**
 * Elements without a property are grouped by type in both groupings. `rows` has what the list shows:
 * one row per group or, for many properties, per card. Groups that are also in `before` look the same.
 */
export function makeGroups(kind, before) {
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
export function regroup() {
  if (!state.groups) return;
  state.groups.property = makeGroups("property", state.groups.property);
  if (checked("grouping") === "property") showGroups();
}

/** The groups pointed at in the list, which stand out in the view; null if there are none. */
let pointed = null;
let timer = 0;

/** Makes the groups `members` stand out by fading the others, or null for none. Waits a moment for the pointer to rest. */
function pointAt(members, wait = 150) {
  clearTimeout(timer);
  const next = members && new Set(members.map((g) => g.index));
  if (!next && !pointed) return;
  timer = setTimeout(() => { pointed = next; look(); app.redraw(); }, next ? wait : 0);
}

/** Runs `draw` without groups that stand out. */
export function withoutPointing(draw) {
  clearTimeout(timer);
  if (pointed) { pointed = null; look(); }
  return draw();
}

function look() {
  if (!state.groups) return;
  const { groups, of } = state.groups[checked("grouping")];
  const opacity = (g) => (!pointed ? g.opacity : pointed.has(g.index) ? 1 : Math.min(DIMMED, g.opacity));
  const looks = groups.map((g) => [
    ...[1, 3, 5].map((i) => parseInt(g.color.slice(i, i + 2), 16)), g.visible || pointed?.has(g.index) ? Math.round(255 * opacity(g)) : 0,
  ]);
  view.setLook((e) => looks[of[e]]);
}

function applyGroups() {
  look();
  $("toggle-all").textContent = state.groups[checked("grouping")].groups.some((g) => g.visible) ? "Hide all" : "Show all";
  app.relabel();
}

const OPACITY_STEP = 0.05;

/** The rows in the list, including those of the groups below an open row. */
let shownRows = [];

/** Click a row to hide or show its groups, drag across it to set their opacity. */
function groupRow(r) {
  const { members } = r, many = members.length > 1;
  const same = (key) => members.every((g) => g[key] === members[0][key]);
  const fill = el("div", { className: "fill" });
  const what = many ? `${r.name}: ${count(members.length, "property", "properties")}` : r.name;
  const slider = el("div", {
    className: "slider", tabIndex: 0, role: "slider", title: `${what}. Click to hide or show, drag for the opacity.`,
    ariaLabel: `Opacity of ${r.name}`, ariaValueMin: 0, ariaValueMax: 100,
  }, fill);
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
  } else if (members[0].card && canEdit()) {
    const edit = el("button", {
      type: "button", className: "edit", title: `Edit ${r.name}`, ariaLabel: `Edit ${r.name}`,
      onclick: () => app.palette.open([cardCommand(r.name.replace("#", ""))]),
    });
    edit.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 16 .8-3.6L13.5 3.7l2.8 2.8-8.7 8.7z"/></svg>';
    r.middle.before(edit);
  }
  row.onpointerenter = (e) => { if (e.pointerType !== "touch") pointAt(members); };
  row.onpointerleave = () => pointAt(null);
  slider.onfocus = () => { if (slider.matches(":focus-visible")) pointAt(members); };
  slider.onblur = () => pointAt(null);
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
    withoutPointing(app.redraw); // to show what the click or drag does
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
    if (["ArrowRight", "ArrowUp", "ArrowLeft", "ArrowDown", " ", "Enter"].includes(e.key)) withoutPointing(app.redraw);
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

/** The middle column: each row's share of the mode's strain energy while coloring by it, else its element count. */
export function showShares() {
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

export function showGroups() {
  pointed = null;
  shownRows = state.groups[checked("grouping")].rows.flatMap((r) => [
    r, ...(r.open ? r.members.map((g) => ({ name: g.name, members: [g], child: true })) : []),
  ]);
  $("groups").replaceChildren(...shownRows.map(groupRow));
  showShares();
  applyGroups();
}

export function toggleAll() {
  const { groups } = state.groups[checked("grouping")];
  const visible = !groups.some((g) => g.visible);
  for (const g of groups) g.visible = visible;
  showGroups();
}
