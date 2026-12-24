// Nodal lines of all solves at once, for as long as the panel with the solves is open. Each other solve
// takes part with its mode that is most like the one on the screen, as modes can change places.

import { $, checked } from "./common.js";
import { getJson, loadRunMode } from "./data.js";
import { MAX_LINES } from "./scene.js";
import { app, isDrawnMode, isSolved, state } from "./state.js";

/** Shapes less alike than this are probably not the same mode. */
export const ALIKE = 0.5;
/** Of the nominal solve, and of the others in turn. All of them stand out from the light gray of the model. */
const NOMINAL = "#1a7f37";
const COLORS = ["#d81b60", "#2563eb", "#e07a00", "#7c3aed", "#0891b2", "#8b4513", "#111827", "#b91c1c"];

/** A solve keeps its color, whichever is shown. */
export function runColor(run) {
  if (run.nominal) return NOMINAL;
  const others = state.info.model.runs.filter((r) => !r.nominal);
  return COLORS[others.findIndex((r) => r.number === run.number) % COLORS.length];
}

let wanted = "";
let found = null; // { key, lines, missing }

/** What to compare: empty if the lines of the solves are not asked for. */
function key() {
  const nodal = ["0", "1", "2"].includes($("color").value) && checked("style") === "nodal";
  const { runs } = state.info.model, shown = runs.find((r) => r.shown);
  if (!nodal || $("history").hidden || !shown || !isSolved() || !isDrawnMode()) return "";
  return [shown.number, state.subcase, state.mode, ...runs.map((r) => `${r.number}${r.kept}`)].join(" ");
}

/**
 * The lines to draw beside that of the shown solve, as `lines` of `{ run, mode, shape }`, and why there is none for
 * the solves in `missing`. Null if they are not asked for. Colors the model again once they are loaded.
 */
export function runLines() {
  const now = key();
  if (now !== wanted) {
    wanted = now;
    if (now) load(now).catch((e) => { if (wanted === now) app.showError(e); });
  }
  if (!now) return null;
  const { runs } = state.info.model, shown = runs.find((r) => r.shown);
  return { shown, ...(found?.key === now ? found : { lines: [], missing: [] }) };
}

/** Forgets what was loaded. The numbers of the solves start again when the file is read again. */
export function dropLines() {
  wanted = "";
  found = null;
}

async function load(now) {
  const { subcase, mode, info: { model: { runs } } } = state, shown = runs.find((r) => r.shown);
  const similar = new Map((await getJson(`/api/runs/${shown.number}/${subcase}/similar/${mode}`)).map((s) => [s.number, s]));
  const lines = [], missing = [], used = new Set([runColor(shown)]);
  // The nominal solve matters most, and then the latest ones.
  for (const run of [...runs].reverse().sort((a, b) => b.nominal - a.nominal)) {
    if (run === shown) continue;
    const s = similar.get(run.number), color = runColor(run);
    if (!run.kept || !s) missing.push({ run, why: "results dropped" });
    else if (s.mode === null || s.mac < ALIKE) missing.push({ run, why: "no similar mode" });
    // The shape shown is then any mix of several, of which the other solve has only a part.
    else if (s.mixed) missing.push({ run, why: "equal frequencies in the solve shown" });
    else if (lines.length === MAX_LINES || used.has(color)) missing.push({ run, why: "too many solves" });
    else {
      used.add(color);
      lines.push({ run, mode: s.mode });
    }
  }
  const shapes = await Promise.all(lines.map((l) => loadRunMode(l.run.number, subcase, l.mode, shown.number, mode)));
  if (wanted !== now) return;
  lines.forEach((l, i) => { l.shape = shapes[i]; });
  const inOrder = (a, b) => a.run.number - b.run.number;
  found = { key: now, lines: lines.sort(inOrder), missing: missing.sort(inOrder) };
  app.applyColor();
}
