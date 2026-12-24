// What the model is colored by: how the scene shows it, and the legend that explains it.

import { $, checked, el, frequency, runName, short } from "./common.js";
import { runColor, runLines } from "./nodal.js";
import { COLOR, FLAT, NODAL, RAMPS, STYLE } from "./scene.js";
import { app, energyUsable, isRigid, isUnstable, state, view } from "./state.js";

/** Components below this fraction of the mode's peak are round-off. */
const NEGLIGIBLE = 1e-6;

/**
 * What is chosen, as far as there is something to show: `mode` and `style` as in scene.js. For a displacement also its
 * `component`, whether that is `signed`, and how far it goes to each side, as fractions of the peak of the mode.
 */
export function coloring() {
  const choice = $("color").value, style = STYLE[checked("style").toUpperCase()];
  if (choice === "group" || !state.shape) return { mode: COLOR.GROUP, style };
  if (choice === "energy") return { mode: COLOR.ENERGY, style };
  const component = Number(choice);
  const low = -state.shape.lowest[component], high = state.shape.highest[component];
  const max = Math.max(low, high) < NEGLIGIBLE ? 0 : Math.max(low, high);
  return { mode: COLOR.DISPLACEMENT, style, component, signed: component < 3, low, high, max };
}

/** Sets the colors of the model. */
export function colorModel({ mode, style, component, max }) {
  const u = view.uniforms;
  u.uStyle.value = style;
  u.uColorMode.value = mode;
  if (mode === COLOR.ENERGY) {
    const usable = energyUsable();
    u.uRange.value = usable ? state.energy.max : 0;
    view.setEnergy(usable ? state.energy.percent : null);
  } else if (mode === COLOR.DISPLACEMENT) {
    u.uComponent.value = component;
    u.uRange.value = max;
    const solves = runLines();
    const lines = solves?.lines.map((l) => ({ color: runColor(l.run), shape: l.shape })) ?? [];
    view.setNodalLines(solves ? runColor(solves.shown) : NODAL.line, lines, component);
  }
}

/** Shows what the colors mean. */
export function showLegend(colors) {
  const rows = colors.mode === COLOR.ENERGY ? energyRows() : colors.mode === COLOR.DISPLACEMENT ? displacementRows(colors) : [];
  $("legend").replaceChildren(...rows);
  $("legend").hidden = rows.length === 0;
}

const note = (textContent) => el("p", { textContent });
const ticks = (...values) => el("div", { className: "ticks" }, ...values.map((v) => el("span", { textContent: v })));

function bar(data) {
  const c = el("canvas", { width: 256, height: 1 });
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(data), 256, 1), 0, 0);
  return c;
}

function swatch(color, text) {
  const s = el("span", { className: "swatch" });
  s.style.background = color;
  return el("div", {}, s, text);
}

function energyRows() {
  const title = el("div", { className: "with-action" }, el("strong", { textContent: "Strain energy" }));
  if (isRigid()) return [title, note("Not meaningful for a rigid-body mode.")];
  if (isUnstable()) return [title, note("Not defined for an unstable mode.")];
  if (!state.energy) return [title, note("Computing…")];
  if (energyUsable()) {
    title.append(el("button", {
      type: "button", id: "find-element", onclick: app.findElement,
      title: "Select the element with the highest strain energy in this mode, and zoom in on it",
    }, el("span", { textContent: "Find element" })));
  }
  return [title, bar(RAMPS.sequential), ticks("0 %", `${short(state.energy.max)} %`), swatch(FLAT.neutral, "No strain energy")];
}

function displacementRows({ style, signed, low, high, max }) {
  const title = el("strong", { textContent: $("color").selectedOptions[0].textContent });
  const solves = runLines();
  if (solves) return [title, ...solveRows(solves)];
  if (max === 0) return [title, note("Zero in this mode.")];
  const text = (v) => short(v * state.shape.peak);
  if (style === STYLE.NODAL) {
    const line = swatch(NODAL.line, "Nodal line (zero displacement)");
    return [title, line, ...(Math.min(low, high) < NEGLIGIBLE ? [note("It does not change sign in this mode.")] : [])];
  }
  if (style === STYLE.FLAT) {
    // Half a cycle later every grid has moved the other way, so both signs reach the larger peak.
    const [up, down] = checked("shape") === "animated" ? [max, max] : [high, low];
    return [title, swatch(FLAT.positive, `Positive, up to ${text(up)}`), swatch(FLAT.negative, `Negative, down to ${text(-down)}`)];
  }
  return signed ? [title, bar(RAMPS.diverging), ticks(text(-max), "0", text(max))] : [title, bar(RAMPS.sequential), ticks("0", text(max))];
}

/** One row for the nodal line of each solve, and why others have none. */
function solveRows({ shown, lines, missing }) {
  const row = ({ run, mode }) => {
    const [f, ...flags] = [run.frequencies, run.rigid, run.unstable].map((of) => of[state.subcase][mode]);
    const text = frequency(f, ...flags, " Hz");
    return swatch(runColor(run), `${runName(run)}: mode ${mode + 1}, ${flags.some(Boolean) ? text.toLowerCase() : text}`);
  };
  const all = [{ run: shown, mode: state.mode }, ...lines].sort((a, b) => a.run.number - b.run.number);
  const without = missing.map(({ run, why }) => `${runName(run).toLowerCase()} (${why})`).join(", ");
  return [
    el("div", { textContent: "Nodal lines (wide: the solve shown)" }), ...all.map(row),
    ...(without ? [note(`Without a line: ${without}`)] : []),
  ];
}
