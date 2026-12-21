/**
 * Packed binary stream decoder for Rust Production-mode results.
 * ==============================================================
 * `GET /api/rust/runs/{id}/mesh.bin` (little-endian):
 *   u32[5] header  = [magic "NRVM", version, nNodes, nLineIdx, nTriIdx]
 *   f32[3*nNodes]  = Basic node positions
 *   u32[nLineIdx]  = line segments (pairs of node indices)
 *   u32[nTriIdx]   = triangles (triples of node indices; shells + exterior solid faces)
 * `GET /api/rust/runs/{id}/modes/{k}.bin` = f32[3*nNodes] Basic translations of mode k.
 *
 * Every section is 4-byte aligned, so the typed arrays below are zero-copy views of the
 * fetched ArrayBuffer; nothing goes through JSON.
 */

export const MESH_MAGIC = 0x4d56524e; // "NRVM" read as little-endian u32
const HEADER_WORDS = 5;

export function decodeMesh(buffer) {
  if (buffer.byteLength < HEADER_WORDS * 4) throw new Error("mesh.bin too short");
  const header = new Uint32Array(buffer, 0, HEADER_WORDS);
  const [magic, version, nNodes, nLineIdx, nTriIdx] = header;
  if (magic !== MESH_MAGIC) throw new Error(`bad mesh magic 0x${magic.toString(16)}`);
  if (version !== 1) throw new Error(`unsupported mesh version ${version}`);
  const expected = 4 * (HEADER_WORDS + 3 * nNodes + nLineIdx + nTriIdx);
  if (buffer.byteLength !== expected) {
    throw new Error(`mesh.bin size ${buffer.byteLength} != expected ${expected}`);
  }
  let off = HEADER_WORDS * 4;
  const positions = new Float32Array(buffer, off, 3 * nNodes);
  off += 12 * nNodes;
  const lines = new Uint32Array(buffer, off, nLineIdx);
  off += 4 * nLineIdx;
  const tris = new Uint32Array(buffer, off, nTriIdx);
  return { nNodes, positions, lines, tris };
}

export function decodeMode(buffer, nNodes) {
  if (buffer.byteLength !== 12 * nNodes) {
    throw new Error(`mode buffer size ${buffer.byteLength} != 12 * ${nNodes}`);
  }
  return new Float32Array(buffer);
}

async function fetchBuffer(url, signal) {
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`${url}: HTTP ${resp.status}`);
  return resp.arrayBuffer();
}

export async function fetchMesh(url, signal) {
  return decodeMesh(await fetchBuffer(url, signal));
}

export async function fetchMode(url, nNodes, signal) {
  return decodeMode(await fetchBuffer(url, signal), nNodes);
}
