// Loading and decoding of the viewer's binary buffers.

export const NONE = 0xffffffff;

async function request(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error ?? `${url}: HTTP ${res.status}`);
  }
  return res;
}

export const getJson = async (url) => (await request(url)).json();
export const postJson = async (url, body) => (await request(url, { method: "POST", body: body && JSON.stringify(body) })).json();

/** Whether two meshes from `loadMesh` are the same in every number. */
export const sameMesh = (a, b) => JSON.stringify(a.properties) === JSON.stringify(b.properties) && Object.keys(a).every((key) =>
  !ArrayBuffer.isView(a[key]) || (a[key].length === b[key].length && a[key].every((v, i) => v === b[key][i])));

/** Layout: see `ViewerData::pack` in viewer.rs. */
function decodeMesh(buf, sections) {
  const head = new Uint32Array(buf, 0, 4);
  if (head[0] !== 0x5756524e || head[1] !== 1) throw new Error("unsupported mesh format");
  const table = new Uint32Array(buf, 16, 4 * head[2]);
  const mesh = {};
  for (let i = 0; i < head[2]; i++) {
    const [id, type, count, offset] = table.subarray(4 * i, 4 * i + 4);
    mesh[sections[id]] = new (type === 0 ? Uint32Array : Float64Array)(buf, offset, count);
  }
  return mesh;
}

/**
 * `faces`: three grid indices per drawn face, whose mean is a point on it near its center.
 * `faceOffset[e]` to `faceOffset[e + 1]` are the faces of element `e`.
 */
function addFaces(mesh) {
  const { tris, tri_elem: owner, tri_edges: edges } = mesh;
  const found = [];
  let last = "";
  for (let t = 0; t < owner.length; t++) {
    const g = tris.subarray(3 * t, 3 * t + 3);
    // An edge inside the face is the diagonal that splits a quadrilateral: use its midpoint,
    // once for both triangles.
    const inner = [0, 1, 2].find((k) => !((edges[t] >> k) & 1));
    const face = inner === undefined ? [...g] : [g[inner], g[(inner + 1) % 3], NONE].sort((a, b) => a - b);
    const key = `${owner[t]} ${face}`;
    if (key !== last) found.push([owner[t], face]);
    last = key;
  }
  found.sort((a, b) => a[0] - b[0]);
  mesh.faces = new Uint32Array(3 * found.length);
  mesh.faceOffset = new Uint32Array(mesh.nElems + 1);
  found.forEach(([e, face], i) => { mesh.faces.set(face, 3 * i); mesh.faceOffset[e + 1]++; });
  for (let e = 0; e < mesh.nElems; e++) mesh.faceOffset[e + 1] += mesh.faceOffset[e];
}

/** Mesh arrays, plus positions relative to the model center (small enough for `float32`). */
export async function loadMesh(subcase) {
  const [tables, buf] = await Promise.all([
    getJson(`/api/${subcase}/tables`),
    request(`/api/${subcase}/mesh`).then((r) => r.arrayBuffer()),
  ]);
  const mesh = decodeMesh(buf, tables.sections);
  mesh.types = tables.types;
  mesh.properties = tables.properties;
  const xyz = mesh.grid_xyz_basic;
  const n = (mesh.nGrids = mesh.grid_ids.length);
  mesh.nElems = mesh.elem_ids.length;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < 3 * n; i++) {
    const k = i % 3;
    if (xyz[i] < lo[k]) lo[k] = xyz[i];
    if (xyz[i] > hi[k]) hi[k] = xyz[i];
  }
  const center = lo.map((v, k) => (v + hi[k]) / 2);
  mesh.size = Math.hypot(...hi.map((v, k) => v - lo[k])) || 1;
  mesh.center = center;
  mesh.half = lo.map((v, k) => (hi[k] - v) / 2);
  mesh.positions = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++) mesh.positions[i] = xyz[i] - center[i % 3];

  mesh.gridIndex = new Map();
  mesh.grid_ids.forEach((id, i) => mesh.gridIndex.set(id, i));
  // Grid indices of the connected grids; NONE for scalar points, which have no position.
  mesh.conn = mesh.conn_ids.map((id) => mesh.gridIndex.get(id) ?? NONE);
  addFaces(mesh);
  return mesh;
}

/** Translations scaled to a peak magnitude of 1, as `[x, y, z, magnitude]` per grid. */
export async function loadMode(subcase, mode) {
  const raw = new Float32Array(await (await request(`/api/${subcase}/mode/${mode}`)).arrayBuffer());
  const n = raw.length / 3;
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.hypot(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]));
  const disp = new Float32Array(4 * n);
  const lowest = [0, 0, 0, 0], highest = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) disp[4 * i + k] = peak ? raw[3 * i + k] / peak : 0;
    disp[4 * i + 3] = Math.hypot(disp[4 * i], disp[4 * i + 1], disp[4 * i + 2]);
    for (let k = 0; k < 4; k++) {
      lowest[k] = Math.min(lowest[k], disp[4 * i + k]);
      highest[k] = Math.max(highest[k], disp[4 * i + k]);
    }
  }
  return { disp, lowest, highest, peak };
}

/** Percentage of the mode's strain energy per element, or null if not computed yet. */
export async function loadEnergy(subcase, mode, compute) {
  const res = await request(`/api/${subcase}/energy/${mode}${compute ? "?compute" : ""}`);
  if (res.status === 204) return null;
  const buf = await res.arrayBuffer();
  const percent = new Float32Array(buf, 8);
  let max = 0;
  for (const v of percent) if (v > max) max = v;
  return { total: new Float64Array(buf, 0, 1)[0], percent, max };
}
