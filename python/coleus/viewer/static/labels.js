// ID labels on the model.

import * as THREE from "three";
import { drawCg } from "./checks.js";
import { $, themeColor } from "./common.js";
import { NONE } from "./data.js";
import { state, view } from "./state.js";

/** At most this many labels of each kind, one per cell of the window. */
const MAX_LABELS = 250;
const LABEL_CELL = [58, 18];

/** Scratch position, for whoever needs one at the moment. */
export const point = new THREE.Vector3();
const part = new THREE.Vector3();

export const labels = { ctx: $("labels").getContext("2d"), grids: [], elements: [], face: null, time: 0, stale: true };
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
export function inWindow(p) {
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
 * What could be labeled: nearest to the viewer first, at most one per cell. `locate(i)` sets `point` to the window
 * position of item `i`, or returns false if it is not visible. Those in `keep` go before the others in their cell.
 */
function candidates(count, locate, keep, ids, tag) {
  const { clientWidth: w, clientHeight: h } = $("view");
  const cells = new Map();
  for (let i = 0; i < count; i++) {
    if (!locate(i)) continue;
    const kept = keep.has(i);
    if (kept) point.z -= 2;
    const x = ((point.x + 1) / 2) * w, y = ((1 - point.y) / 2) * h;
    const cell = Math.floor(x / LABEL_CELL[0]) + 1000 * Math.floor(y / LABEL_CELL[1]);
    const old = cells.get(cell);
    if (!old || point.z < old.z) cells.set(cell, { i, x, y, z: point.z, kept });
  }
  return [...cells.values()].map((c) => ({ ...c, box: labelBox(c.x, c.y, ids[c.i], tag) }));
}

/** The room of a label for the point `(x, y)`, as left, top, right and bottom in CSS pixels. */
function labelBox(x, y, id, tag) {
  const half = labels.ctx.measureText(id).width / window.devicePixelRatio / 2 + (tag ? 3 : 1);
  return tag ? [x - half, y - 6.5, x + half, y + 7] : [x - half, y - 15, x + half, y - 5];
}
const meet = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

/**
 * Chooses labels that do not cover each other, from near to far. The two kinds take turns, so that neither leaves no
 * room for the other. Those that are shown already go first, so that they do not come and go while the model moves.
 */
function chooseLabels(grids, elements) {
  const chosen = [[], []];
  for (const kept of [true, false]) {
    const queues = [grids, elements].map((all) => all.filter((c) => c.kept === kept).sort((a, b) => a.z - b.z));
    const next = [0, 0];
    const waiting = (k) => next[k] < queues[k].length && chosen[k].length < MAX_LABELS;
    while (waiting(0) || waiting(1)) {
      const k = !waiting(1) || (waiting(0) && chosen[0].length <= chosen[1].length) ? 0 : 1;
      const label = queues[k][next[k]++];
      if (!chosen.flat().some((other) => meet(label.box, other.box))) chosen[k].push(label);
    }
  }
  [labels.grids, labels.elements] = chosen.map((of) => of.map((c) => c.i));
}

export function drawLabels(now, animated) {
  const { ctx } = labels;
  const m = state.mesh;
  const ratio = window.devicePixelRatio;
  ctx.font = `${11 * ratio}px system-ui, sans-serif`;
  const show = { grids: $("grid-labels").checked, elements: $("element-labels").checked };
  // Going through all grids is too slow for every frame of a large model. The motion can hide or
  // uncover some; labels that stay visible are kept then, so that they do not keep changing.
  const moving = animated && !labels.stale && (show.grids || show.elements);
  if ((labels.stale && now - labels.time > 150) || (moving && now - labels.time > 250)) {
    const keep = (items) => new Set(moving ? items : []);
    labels.stale = false;
    labels.time = now;
    const visible = show.grids || show.elements ? view.visibility({ grid: show.grids, element: show.elements }) : null;
    const locateGrid = (i) => view.gridShown(i) && inWindow(view.gridPosition(i, point)) && visible.grid(i, point);
    const locateShown = (i) => view.elementShown(i) && locateElement(i, visible.element);
    chooseLabels(
      show.grids ? candidates(m.nGrids, locateGrid, keep(labels.grids), m.grid_ids, false) : [],
      show.elements ? candidates(m.nElems, locateShown, keep(labels.elements), m.elem_ids, true) : [],
    );
  }
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.textAlign = "center";
  ctx.lineJoin = "round";
  ctx.lineWidth = 3 * ratio;
  ctx.strokeStyle = `${themeColor("bg")}cc`;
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
      ctx.fillStyle = tag ? themeColor("bg") : "#ffffff";
      ctx.fillText(ids[i], x, y);
    }
  };
  if (show.elements) draw(labels.elements, m.elem_ids, elementPosition, true);
  if (show.grids) draw(labels.grids, m.grid_ids, (i, out) => view.gridPosition(i, out), false);
  drawCg(ctx);
}
