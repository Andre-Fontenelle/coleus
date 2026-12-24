// What the page shows, for all parts of it.

import { $ } from "./common.js";
import { SceneView } from "./scene.js";

export const view = new SceneView($("view"));
export const state = {
  info: null, subcase: 0, mode: 0, mesh: null, meshes: new Map(), shape: null, energy: null, drawn: null,
  groups: null, selection: null, checks: new Map(), marked: new Map(), showCg: true,
  cut: { on: false, sign: 1 },
  solving: false,
  sweep: null, // the panel of sweep.js, if this is a sweep
};

/** What the parts of the page ask of each other. app.js fills it in, as it knows all of them. */
export const app = {};

export const current = () => state.info.subcases[state.subcase];
/** False for a model that was only read: it has no modes. */
export const isSolved = () => state.info !== null && current().solved;
/** Only a sweep that was read from a folder has none. */
export const hasEnergies = () => isSolved() && state.info.sweep?.energies !== false;
export const isRigid = () => current().rigid[state.mode];
/** A negative eigenvalue, which has no frequency. */
export const isUnstable = () => current().unstable[state.mode];
/** Whether the current mode has strain energies to show. */
export const energyUsable = () => Boolean(state.energy) && !isRigid() && !isUnstable() && state.energy.total > 0;
/** Whether the selected subcase and mode are those that are drawn. */
export const isDrawnMode = () => state.drawn?.subcase === state.subcase && state.drawn.mode === state.mode;
export const isSolving = () => state.solving;
/** Whether there is a model that was not solved yet with the current settings. */
export const canSolve = () => state.info !== null && !isSolving() && (!isSolved() || state.info.model.stale);
/** Whether the model can be solved again with other values. */
export const canEdit = () => state.mesh !== null && Boolean(state.info?.model.deck);
