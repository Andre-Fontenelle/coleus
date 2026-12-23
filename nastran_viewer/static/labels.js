// ID labels on the model.

import * as THREE from "three";
import { drawCg } from "./checks.js";
import { $ } from "./common.js";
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

export function drawLabels(now, animated) {
  const { ctx } = labels;
  const m = state.mesh;
  const show = { grids: $("grid-labels").checked, elements: $("element-labels").checked };
  // Going through all grids is too slow for every frame of a large model. The motion can hide or
  // uncover some; labels that stay visible are kept then, so that they do not keep changing.
  const moving = animated && !labels.stale && (show.grids || show.elements);
  if ((labels.stale && now - labels.time > 150) || (moving && now - labels.time > 250)) {
    const keep = (items) => new Set(moving ? items : []);
    labels.stale = false;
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
