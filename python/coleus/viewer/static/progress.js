// The panel that shows where a solve is: its stages, with the time each took, and what it is doing now.

import { $, el } from "./common.js";

/** As in LAST_STEPS of _progress.py, with the names of the solver's steps for the tooltip. */
const STAGES = [
  ["Build the matrices", "Steps 1 to 4: GP1/GP4, EMG/EMA, GPWG, MCE1/MCE2"],
  ["Constraints and reduction", "Steps 5 to 7: GPSP/SCE1, SMP1/SMP2, RBMG1-4"],
  ["Find the modes", "Step 8: READ. Takes most of the time for a large model"],
  ["Recover shapes, forces and stresses", "Steps 9 to 12: MODERS, SDR1, SDR2/OQG1, OFP"],
];
const STEPS = [
  "Starting", "Numbering the degrees of freedom", "Element matrices and assembly", "Mass properties",
  "Rigid elements and MPCs", "Singularities and SPCs", "Static reduction", "Rigid-body check", "Preparing the search",
  "Normalizing the modes", "Shapes of the whole model", "Forces, stresses and effective mass", "Collecting the results",
];
/** Shorter solves are over before anyone could read the panel. */
const SHOW_AFTER = 1;

/** "3.2 s", "48 s", "3 min 05 s" or "1 h 04 min". */
export function duration(seconds) {
  if (seconds < 9.95) return `${seconds.toFixed(1)} s`;
  const s = Math.round(seconds), two = (n) => String(n).padStart(2, "0");
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${two(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${two(Math.floor((s % 3600) / 60))} min`;
}

/** Shows the answer of /api/solve, or hides the panel if there is no solve to show. */
export function showProgress(status) {
  const panel = $("progress");
  panel.hidden = status?.state !== "running" || !(status.elapsed >= SHOW_AFTER);
  if (panel.hidden) return;
  const { stage, seconds, step, phase, detail, subcase, subcases } = status;
  $("progress-time").textContent = duration(status.elapsed);
  $("progress-bar").value = status.fraction;
  $("progress-subcase").hidden = subcases < 2;
  $("progress-subcase").textContent = `Subcase ${subcase} of ${subcases}`;
  // Only the search for the modes describes itself in words.
  const now = step === 8 && detail.includes("modes found") ? detail : STEPS[step];
  $("progress-stages").replaceChildren(...STAGES.map(([name, title], i) => {
    const item = el("li", { title, className: i < stage ? "done" : i === stage ? "now" : "" },
      el("span", { textContent: name }), el("span", { className: "time", textContent: seconds[i] === null ? "" : duration(seconds[i]) }));
    if (i === stage) {
      item.ariaCurrent = "step";
      item.append(el("p", { textContent: now, title: `${phase} ${detail}`.trim() }));
    }
    return item;
  }));
}
