// The panel that shows where a solve is: its stages, with the time each took, and what it is doing now.

import { $, el } from "./common.js";

/** The solver's steps in each stage, for its tooltip. */
const STEPS_OF = [
  "Steps 1 to 4: GP1/GP4, EMG/EMA, GPWG, MCE1/MCE2",
  "Steps 5 to 7: GPSP/SCE1, SMP1/SMP2, RBMG1-4",
  "Step 8: READ. Takes most of the time for a large model",
  "Steps 9 to 12: MODERS, SDR1, SDR2/OQG1, OFP",
];
/** Shorter solves, in seconds, are over before anyone could read the panel. */
const SHOW_AFTER = 0.4;

/** Shows the answer of /api/solve, or hides the panel if there is no solve to show. */
export function showProgress(status) {
  const panel = $("progress");
  panel.hidden = status?.state !== "running" || !(status.elapsed >= SHOW_AFTER);
  if (panel.hidden) return;
  const { stage, stages, phase, detail, subcase, subcases } = status;
  $("progress-percent").textContent = `${Math.round(100 * status.fraction)} %`;
  $("progress-time").textContent = status.time;
  $("progress-bar").value = status.fraction;
  $("progress-subcase").hidden = subcases < 2;
  $("progress-subcase").textContent = `Subcase ${subcase} of ${subcases}`;
  $("progress-stages").replaceChildren(...stages.map(([name, time], i) => {
    const item = el("li", { title: STEPS_OF[i], className: i < stage ? "done" : i === stage ? "now" : "" },
      el("span", { textContent: name }), el("span", { className: "time", textContent: time }));
    if (i === stage) {
      item.ariaCurrent = "step";
      item.append(el("p", { textContent: status.doing, title: `${phase} ${detail}`.trim() }));
    }
    return item;
  }));
}
