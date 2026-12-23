// Faces where a plane cuts solid elements. The mesh has only the outer faces of solids, so without
// these a cut solid would look hollow.

import { NONE } from "./data.js";

/** Edges between the corner grids, which come first in the connectivity. */
const EDGES = {
  CTETRA: [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]],
  CPENTA: [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]],
  CHEXA: [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
};

/**
 * Cuts the undeformed solids of `mesh` where `normal · position = offset`. Every vertex of a cut face
 * is on an edge of its element: at `a + t (b - a)`, with `a` and `b` grid indices. This holds for the
 * deformed shape as well, so the faces only change when the plane does.
 *
 * Returns the triangles as `a`, `b` and `t` per vertex, and `elem` and `edges` per triangle (bit k is
 * set if the side from corner k to the next is one of the face, not a diagonal), and `range`, which
 * gives the first and last vertex of each element cut.
 */
export function cutSolids(mesh, normal, offset) {
  const { positions: p, conn, conn_offset: start, elem_type: type, types } = mesh;
  const distance = new Float32Array(mesh.nGrids);
  for (let g = 0; g < mesh.nGrids; g++) {
    distance[g] = normal[0] * p[3 * g] + normal[1] * p[3 * g + 1] + normal[2] * p[3 * g + 2] - offset;
  }
  // Two directions in the plane, to sort the corners of a face around its center.
  const k = normal.findIndex((v) => Math.abs(v) > 0.5);
  const u = [0, 0, 0], v = [0, 0, 0];
  u[(k + 1) % 3] = 1;
  v[(k + 2) % 3] = 1;
  const along = (d, g) => d[0] * p[3 * g] + d[1] * p[3 * g + 1] + d[2] * p[3 * g + 2];

  const edgesOf = types.map((name) => EDGES[name]);
  const a = [], b = [], t = [], elem = [], edges = [], range = new Map();
  for (let e = 0; e < mesh.nElems; e++) {
    const list = edgesOf[type[e]];
    if (!list) continue;
    const corners = [];
    for (const [i, j] of list) {
      const g = conn[start[e] + i], h = conn[start[e] + j];
      if (g === NONE || h === NONE || distance[g] > 0 === distance[h] > 0) continue;
      const s = distance[g] / (distance[g] - distance[h]);
      corners.push({ g, h, s, x: along(u, g) + s * (along(u, h) - along(u, g)), y: along(v, g) + s * (along(v, h) - along(v, g)) });
    }
    const n = corners.length;
    if (n < 3) continue;
    const x = corners.reduce((sum, c) => sum + c.x, 0) / n, y = corners.reduce((sum, c) => sum + c.y, 0) / n;
    for (const c of corners) c.angle = Math.atan2(c.y - y, c.x - x);
    corners.sort((c, d) => c.angle - d.angle);
    const first = a.length;
    for (let i = 1; i < n - 1; i++) {
      for (const c of [corners[0], corners[i], corners[i + 1]]) { a.push(c.g); b.push(c.h); t.push(c.s); }
      elem.push(e);
      edges.push((i === 1 ? 1 : 0) | 2 | (i === n - 2 ? 4 : 0));
    }
    range.set(e, [first, a.length]);
  }
  return { a: Uint32Array.from(a), b: Uint32Array.from(b), t: Float32Array.from(t), elem, edges, range };
}
