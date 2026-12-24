// WebGL scene. Vertex buffers hold only grid and element indices, and stay as they are after a mesh is
// loaded, apart from those of the faces where a section plane cuts solids. Positions, mode shapes, looks
// and energies are textures the shaders look up, so amplitude and animation only change uniforms. Picking draws the same geometry
// with the same vertex shaders into an ID buffer, so it always matches the shape on screen.

import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { cutSolids } from "./cut.js";
import { NONE } from "./data.js";

const TEX_W = 1024;
const PASS = { OPAQUE: 0, TRANSPARENT: 1, PICK: 2, SELECTED: 3 };
const KIND = { ELEMENT: 1, GRID: 2 };
export const COLOR = { GROUP: 0, DISPLACEMENT: 1, ENERGY: 2 };

const lerp = (a, b, t) => a + (b - a) * t;
function ramp(stops) {
  const rgb = stops.map((s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)));
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (rgb.length - 1);
    const k = Math.min(Math.floor(t), rgb.length - 2);
    for (let c = 0; c < 3; c++) out[4 * i + c] = Math.round(lerp(rgb[k][c], rgb[k + 1][c], t - k));
    out[4 * i + 3] = 255;
  }
  return out;
}
export const RAMPS = {
  sequential: ramp(["#4a3a8c", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"]),
  diverging: ramp(["#2166ac", "#67a9cf", "#d1e5f0", "#f2f2f2", "#fddbc7", "#ef8a62", "#b2182b"]),
};
export const FLAT = { positive: "#d6604d", negative: "#4393c3", neutral: "#9aa3ad" };
/** The line where a displacement is zero, and the rest of the model beside it. */
export const NODAL = { line: "#d81b60", model: "#d3d7dc" };
/** Nodal lines that can be drawn over that of the shape on the screen: 4 in each texture. */
export const MAX_LINES = 8;
export const STYLE = { GRADIENT: 0, FLAT: 1, NODAL: 2 };

const COMMON = /* glsl */ `
  precision highp float; precision highp int; precision highp sampler2D;
  uniform int uPass;
`;
const VERTEX = COMMON + /* glsl */ `
  uniform sampler2D uPos, uDisp, uElem, uEnergy, uGrid, uLinesA, uLinesB;
  uniform float uScale;
  uniform int uComponent, uLineCount;
  uniform vec2 uViewport;
  uniform bool uOpaqueOnly; // leave transparent elements out of the ID buffer
  uniform float uPixelRatio;
  uniform uint uSelected;
  uniform vec4 uCut; // normal and offset of the section plane, through the undeformed shape
  out float vCut;    // distance to it; what is beyond is not drawn
  flat out vec4 vElem;   // group color, opacity
  flat out float vEnergy;
  flat out uint vId;
  out float vValue;
  out vec4 vLinesA, vLinesB; // the displacement in other solves

  ivec2 texel(uint i) { return ivec2(int(i) % ${TEX_W}, int(i) / ${TEX_W}); }
  vec3 viewPosition(uint g) {
    vec3 p = texelFetch(uPos, texel(g), 0).xyz + uScale * texelFetch(uDisp, texel(g), 0).xyz;
    return (modelViewMatrix * vec4(p, 1.0)).xyz;
  }
  // "lift" moves the point toward the eye by that fraction of its distance: it stays in place on
  // screen, but in front of the geometry it is attached to.
  vec4 project(uint g, float lift) { return projectionMatrix * vec4(viewPosition(g) * (1.0 - lift), 1.0); }
  float cut(uint g) { return dot(uCut.xyz, texelFetch(uPos, texel(g), 0).xyz) - uCut.w; }
  // Round-off counts as zero. Otherwise there would be nodal lines all over the parts that do not move.
  float value(uint g) { float v = texelFetch(uDisp, texel(g), 0)[uComponent]; return abs(v) < 1e-6 ? 0.0 : v; }
  vec4 linesA(uint g) { return uLineCount > 0 ? texelFetch(uLinesA, texel(g), 0) : vec4(0.0); }
  vec4 linesB(uint g) { return uLineCount > 4 ? texelFetch(uLinesB, texel(g), 0) : vec4(0.0); }
  // Loads the element's look; false if this pass does not draw it.
  bool element(uint e) {
    vId = e;
    vElem = texelFetch(uElem, texel(e), 0);
    vEnergy = texelFetch(uEnergy, texel(e), 0).r;
    if (vElem.a == 0.0) return false;
    if (uPass == ${PASS.OPAQUE}) return vElem.a == 1.0;
    if (uPass == ${PASS.TRANSPARENT}) return vElem.a < 1.0;
    if (uPass == ${PASS.SELECTED}) { vElem.a = 0.5; return e == uSelected; }
    return !uOpaqueOnly || vElem.a == 1.0;
  }
  const vec4 CLIPPED = vec4(2.0, 2.0, 2.0, 1.0);
`;
const FRAGMENT = COMMON + /* glsl */ `
  uniform int uColorMode, uComponent, uStyle, uLineCount;
  uniform vec3 uLineColors[${MAX_LINES}];
  uniform float uPixelRatio;
  uniform float uRange; // peak of the motion, so the scale does not move
  uniform float uPhase; // instant shown: 1 at the peak, -1 at the opposite one
  uniform sampler2D uSequential, uDiverging;
  uniform vec3 uPositive, uNegative, uNeutral, uNodalLine, uNodalModel;
  uniform uint uSelected;
  flat in vec4 vElem;
  flat in float vEnergy;
  flat in uint vId;
  in float vValue;
  in vec4 vLinesA, vLinesB;
  in float vCut;
  out vec4 outColor;

  vec4 packId(int kind) {
    return vec4(uvec4(vId & 255u, (vId >> 8) & 255u, (vId >> 16) & 255u, uint(kind))) / 255.0;
  }
  vec3 surfaceColor() {
    vec3 c = vElem.rgb;
    if (uColorMode == ${COLOR.DISPLACEMENT}) {
      if (uStyle == ${STYLE.NODAL}) c = uNodalModel;
      else if (uRange <= 0.0) c = uNeutral;
      else if (uComponent == 3) c = texture(uSequential, vec2(abs(uPhase) * vValue / uRange, 0.5)).rgb;
      else if (uStyle == ${STYLE.GRADIENT}) c = texture(uDiverging, vec2(0.5 + 0.5 * uPhase * vValue / uRange, 0.5)).rgb;
      else if (abs(vValue) < 1e-6 || uPhase == 0.0) c = uNeutral;
      else c = uPhase * vValue > 0.0 ? uPositive : uNegative;
    } else if (uColorMode == ${COLOR.ENERGY}) {
      // Strain energy is quadratic in the displacement.
      c = vEnergy < 0.0 || uRange <= 0.0 ? uNeutral
        : texture(uSequential, vec2(uPhase * uPhase * vEnergy / uRange, 0.5)).rgb;
    }
    return vId == uSelected ? mix(c, vec3(1.0, 0.85, 0.1), 0.7) : c;
  }
  // "c" with a line over it where "v" is zero, if this is closer to it than "reach" pixels. The displacement is linear
  // in a face, so its gradient gives the distance. The line does not depend on the phase: all points move in step.
  vec3 withLine(vec3 c, float v, vec3 color, float reach) {
    float gradient = length(vec2(dFdx(v), dFdy(v)));
    if (gradient == 0.0) return c;
    float d = abs(v) / gradient, r = reach * uPixelRatio;
    return mix(color, c, smoothstep(r - 0.5, r + 0.5, d));
  }
  // The line of the shape on the screen is wider than those of other solves over it, so that it is seen behind them.
  vec3 withNodalLines(vec3 c, float widen) {
    if (uColorMode != ${COLOR.DISPLACEMENT} || uStyle != ${STYLE.NODAL}) return c;
    c = withLine(c, vValue, uNodalLine, widen * (uLineCount > 0 ? 3.0 : 1.7));
    for (int k = 0; k < uLineCount; k++) c = withLine(c, k < 4 ? vLinesA[k] : vLinesB[k - 4], uLineColors[k], widen * 1.2);
    return c;
  }
`;

const FACE = {
  vertexShader: VERTEX + /* glsl */ `
    in uint aGrid, aElem, aNeighbor, aEdges;
    out vec3 vView, vBary;
    void main() {
      bool draw = element(aElem);
      if (draw && aNeighbor != ${NONE}u && uPass != ${PASS.SELECTED}) {
        // Face shared with another element: only one of its two copies is ever drawn, and none
        // while the other element is opaque and so hides it.
        float other = texelFetch(uElem, texel(aNeighbor), 0).a;
        draw = other == 0.0 || (other < 1.0 && (vElem.a == 1.0 || aElem < aNeighbor));
      }
      int corner = gl_VertexID % 3;
      vBary = vec3(corner == 0, corner == 1, corner == 2);
      for (int k = 0; k < 3; k++) if ((aEdges >> k & 1u) == 0u) vBary[(k + 2) % 3] = 1.0;
      vValue = value(aGrid);
      vLinesA = linesA(aGrid); vLinesB = linesB(aGrid);
      vCut = cut(aGrid);
      vView = viewPosition(aGrid);
      gl_Position = draw ? projectionMatrix * vec4(vView, 1.0) : CLIPPED;
    }`,
  fragmentShader: FRAGMENT + /* glsl */ `
    uniform bool uEdges;
    uniform vec3 uSelectedCenter; // of the selected element, relative to the eye
    in vec3 vView, vBary;
    void main() {
      if (vCut > 0.0) discard;
      if (uPass == ${PASS.PICK}) { outColor = packId(${KIND.ELEMENT}); return; }
      vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
      if (uPass == ${PASS.SELECTED}) {
        // The far side of a solid is behind its own near side, which is no reason to show it.
        vec3 r = vView - uSelectedCenter;
        float outward = dot(n, r);
        if (abs(outward) > 0.05 * length(r) && outward * dot(n, vView) > 0.0) discard;
      }
      vec3 c = surfaceColor() * (0.5 + 0.5 * abs(dot(n, normalize(vView))));
      if (uEdges && uPass != ${PASS.SELECTED}) {
        vec3 d = fwidth(vBary);
        // A hidden side has d = 0, and smoothstep is undefined for equal edges.
        vec3 a = smoothstep(vec3(0.0), max(1.3 * d, 1e-6), vBary);
        // Fade out when elements are only a few pixels wide.
        float strength = 0.75 * (1.0 - smoothstep(0.12, 0.4, max(d.x, max(d.y, d.z))));
        c = mix(c, vec3(0.05, 0.07, 0.1), strength * (1.0 - min(a.x, min(a.y, a.z))));
      }
      if (uPass != ${PASS.SELECTED}) c = withNodalLines(c, 1.0); // over the edges, which it often runs along
      outColor = vec4(c, vElem.a);
    }`,
};

// Where the section plane cuts a solid: see cut.js.
const CAP = {
  vertexShader: VERTEX + /* glsl */ `
    in uint aA, aB, aElem, aEdges;
    in float aT;
    out vec3 vView, vBary;
    void main() {
      int corner = gl_VertexID % 3;
      vBary = vec3(corner == 0, corner == 1, corner == 2);
      for (int k = 0; k < 3; k++) if ((aEdges >> k & 1u) == 0u) vBary[(k + 2) % 3] = 1.0;
      vValue = mix(value(aA), value(aB), aT);
      vLinesA = mix(linesA(aA), linesA(aB), aT); vLinesB = mix(linesB(aA), linesB(aB), aT);
      vCut = 0.0;
      vView = mix(viewPosition(aA), viewPosition(aB), aT);
      gl_Position = element(aElem) ? projectionMatrix * vec4(vView, 1.0) : CLIPPED;
    }`,
  fragmentShader: FACE.fragmentShader,
};

const LINE = {
  vertexShader: VERTEX + /* glsl */ `
    in uint aA, aB, aElem;
    in float aWidth;
    void main() {
      if (!element(aElem)) { gl_Position = CLIPPED; return; }
      vec4 a = project(aA, 0.0), b = project(aB, 0.0);
      float va = value(aA), vb = value(aB), ca = cut(aA), cb = cut(aB);
      // Cut at the near plane, behind which the division by w is meaningless.
      float da = a.z + a.w, db = b.z + b.w, at = float(gl_VertexID % 4 >= 2); // place of this end on the line
      if (da < 0.0 && db > 0.0) { float t = da / (da - db); a = mix(a, b, t); va = mix(va, vb, t); ca = mix(ca, cb, t); at = max(at, t); }
      else if (db < 0.0 && da > 0.0) { float t = db / (db - da); b = mix(b, a, t); vb = mix(vb, va, t); cb = mix(cb, ca, t); at = min(at, 1.0 - t); }
      vec2 d = (b.xy / b.w - a.xy / a.w) * uViewport;
      float len = length(d);
      d = len > 1e-6 ? d / len : vec2(1.0, 0.0);
      int corner = gl_VertexID % 4;
      vec4 p = corner < 2 ? a : b;
      float side = corner % 2 == 0 ? -1.0 : 1.0;
      p.xy += vec2(-d.y, d.x) * side * aWidth * uPixelRatio / uViewport * p.w;
      vValue = corner < 2 ? va : vb;
      vCut = corner < 2 ? ca : cb;
      vLinesA = mix(linesA(aA), linesA(aB), at); vLinesB = mix(linesB(aA), linesB(aB), at);
      gl_Position = p;
    }`,
  fragmentShader: FRAGMENT + /* glsl */ `
    void main() {
      if (vCut > 0.0) discard;
      outColor = uPass == ${PASS.PICK} ? packId(${KIND.ELEMENT}) : vec4(withNodalLines(surfaceColor(), 2.4), vElem.a); // a point on a line, so make it larger
    }`,
};

// Markers have a fixed size on screen: circle for a mass, triangle for a grounded spring,
// diamond for an element of zero length. The outer ones stay visible around the inner ones.
const MARKER = {
  vertexShader: VERTEX + /* glsl */ `
    in uint aGrid, aElem, aKind;
    flat out uint vKind;
    void main() {
      vKind = aKind;
      vValue = value(aGrid);
      vCut = cut(aGrid);
      gl_Position = element(aElem) && vCut <= 0.0 ? project(aGrid, 0.005 - 0.001 * float(aKind)) : CLIPPED;
      gl_PointSize = (aKind == 0u ? 10.0 : aKind == 1u ? 17.0 : 22.0) * uPixelRatio;
    }`,
  fragmentShader: FRAGMENT + /* glsl */ `
    flat in uint vKind;
    void main() {
      vec2 p = 2.0 * gl_PointCoord - 1.0;
      float d = vKind == 0u ? length(p)
        : vKind == 1u ? max(2.0 * abs(p.x) - p.y, p.y)
        : abs(p.x) + abs(p.y);
      if (d > 1.0) discard;
      if (uPass == ${PASS.PICK}) outColor = packId(${KIND.ELEMENT});
      else outColor = vec4(d > 0.72 ? vec3(0.05, 0.07, 0.1) : surfaceColor(), vElem.a);
    }`,
};

const GRID = {
  vertexShader: VERTEX + /* glsl */ `
    in uint aGrid;
    uniform uint uSelectedGrid;
    uniform bool uShowGrids;
    void main() {
      vId = aGrid;
      vValue = 0.0; vEnergy = 0.0;
      vCut = cut(aGrid);
      bool selected = aGrid == uSelectedGrid;
      float look = texelFetch(uGrid, texel(aGrid), 0).r;
      bool marked = look > 0.9;
      bool behind = uPass == ${PASS.SELECTED};
      vElem = vec4(selected ? vec3(1.0, 0.85, 0.1) : marked ? vec3(1.0, 0.5, 0.2) : vec3(0.93), behind ? 0.5 : 1.0);
      bool draw = look > 0.0 && vCut <= 0.0 && (uPass == ${PASS.PICK} || selected || marked || (uShowGrids && !behind));
      gl_Position = draw ? project(aGrid, 0.001) : CLIPPED;
      gl_PointSize = (uPass == ${PASS.PICK} ? 5.0 : selected ? 12.0 : marked ? 10.0 : 5.0) * uPixelRatio;
    }`,
  fragmentShader: FRAGMENT + /* glsl */ `
    void main() {
      float d = length(2.0 * gl_PointCoord - 1.0);
      if (d > 1.0) discard;
      outColor = uPass == ${PASS.PICK} ? packId(${KIND.GRID}) : vec4(d > 0.7 ? vec3(0.05, 0.07, 0.1) : vElem.rgb, vElem.a);
    }`,
};

function texture(count, format, type, ArrayType, channels) {
  const h = Math.max(1, Math.ceil(count / TEX_W));
  const t = new THREE.DataTexture(new ArrayType(TEX_W * h * channels), TEX_W, h, format, type);
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
}

function rampTexture(data) {
  const t = new THREE.DataTexture(data, 256, 1);
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

/** Buffer geometry from named integer or float arrays with one value per vertex. */
function geometry(attributes, vertexCount, index) {
  const g = new THREE.BufferGeometry();
  for (const [name, array] of Object.entries(attributes)) g.setAttribute(name, new THREE.BufferAttribute(array, 1));
  if (index) g.setIndex(new THREE.BufferAttribute(index, 1));
  g.setDrawRange(0, index ? index.length : vertexCount);
  return g;
}

const repeat = (array, times) => {
  const out = new Uint32Array(array.length * times);
  for (let i = 0; i < out.length; i++) out[i] = array[Math.floor(i / times)];
  return out;
};

export class SceneView {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.autoClear = false;
    container.prepend(this.renderer.domElement);
    this.canvas = this.renderer.domElement;
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.pickTarget = null;
    this.idTarget = null;
    this.mesh = null;
    this.mode = null;
    this.scaleNow = 0;
    this.shift = 0;
    this.fitDistance = null;
    /** What to leave free when the model is fitted in the window: see `framing` in app.js. */
    this.framing = () => ({ share: 1, shift: 0, room: 0 });
    this.geometries = [];
    this.materials = [];
    const c = (hex) => new THREE.Vector3(...[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));
    this.uniforms = {
      uPos: { value: null }, uDisp: { value: null }, uElem: { value: null }, uEnergy: { value: null },
      uGrid: { value: null }, uLinesA: { value: null }, uLinesB: { value: null }, uLineCount: { value: 0 },
      uLineColors: { value: Array.from({ length: MAX_LINES }, () => new THREE.Vector3()) }, uScale: { value: 0 }, uComponent: { value: 3 },
      uViewport: { value: new THREE.Vector2(1, 1) }, uPixelRatio: { value: 1 },
      uColorMode: { value: COLOR.GROUP }, uStyle: { value: STYLE.GRADIENT }, uRange: { value: 0 }, uPhase: { value: 1 },
      uSequential: { value: rampTexture(RAMPS.sequential) }, uDiverging: { value: rampTexture(RAMPS.diverging) },
      uPositive: { value: c(FLAT.positive) }, uNegative: { value: c(FLAT.negative) }, uNeutral: { value: c(FLAT.neutral) },
      uNodalLine: { value: c(NODAL.line) }, uNodalModel: { value: c(NODAL.model) },
      uCut: { value: new THREE.Vector4(0, 0, 0, 1) }, uSelected: { value: NONE }, uSelectedCenter: { value: new THREE.Vector3() },
      uSelectedGrid: { value: NONE }, uShowGrids: { value: false }, uOpaqueOnly: { value: false }, uEdges: { value: true },
    };
    this.resize();
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.uniforms.uPixelRatio.value = this.renderer.getPixelRatio();
    const fitted = this.isFitted;
    // The field of view is vertical: in a view narrower than high, step back to keep the width in view.
    const back = Math.min(1, this.camera.aspect) / Math.min(1, w / h);
    if (this.mesh) this.camera.position.sub(this.controls.target).multiplyScalar(back).add(this.controls.target);
    this.camera.aspect = w / h;
    this.setShift(this.shift);
    if (fitted) this.fit();
  }

  /** Moves the picture to the left by `pixels`, without changing the point that the camera turns around. */
  setShift(pixels) {
    this.shift = pixels;
    const w = Math.max(1, this.container.clientWidth), h = Math.max(1, this.container.clientHeight);
    if (pixels) this.camera.setViewOffset(w, h, pixels, 0, w, h);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }

  /** Whether the camera is as far away as `fit` put it. It can have turned since. */
  get isFitted() {
    if (!this.mesh || this.fitDistance === null) return false;
    const { target } = this.controls, distance = this.camera.position.distanceTo(target);
    return target.length() < 1e-6 * this.mesh.size && Math.abs(distance / this.fitDistance - 1) < 1e-4;
  }

  /** Keeps the camera, and returns true, if the grids and elements are those of the present mesh. */
  setMesh(mesh) {
    const equal = (key) => this.mesh?.[key].length === mesh[key].length && mesh[key].every((v, i) => v === this.mesh[key][i]);
    const same = equal("positions") && equal("elem_ids");
    for (const o of [...this.geometries, ...this.materials]) o.dispose();
    this.capGeometry?.dispose();
    for (const k of ["uPos", "uDisp", "uElem", "uEnergy", "uGrid", "uLinesA", "uLinesB"]) this.uniforms[k].value?.dispose();
    this.geometries = [];
    this.materials = [];
    this.mesh = mesh;
    this.marks = new Set();
    const u = this.uniforms;
    const f32 = (n, channels) => texture(n, channels === 4 ? THREE.RGBAFormat : THREE.RedFormat, THREE.FloatType, Float32Array, channels);
    u.uPos.value = f32(mesh.nGrids, 4);
    for (let i = 0; i < mesh.nGrids; i++) u.uPos.value.image.data.set(mesh.positions.subarray(3 * i, 3 * i + 3), 4 * i);
    u.uDisp.value = f32(mesh.nGrids, 4);
    u.uEnergy.value = f32(mesh.nElems, 1);
    u.uLinesA.value = f32(mesh.nGrids, 4);
    u.uLinesB.value = f32(mesh.nGrids, 4);
    u.uLineCount.value = 0;
    u.uElem.value = texture(mesh.nElems, THREE.RGBAFormat, THREE.UnsignedByteType, Uint8Array, 4);
    u.uGrid.value = texture(mesh.nGrids, THREE.RedFormat, THREE.UnsignedByteType, Uint8Array, 1);

    const nLines = mesh.line_elem.length;
    const quads = new Uint32Array(6 * nLines);
    const ends = [new Uint32Array(nLines), new Uint32Array(nLines)];
    const widths = new Float32Array(4 * nLines);
    for (let i = 0; i < nLines; i++) {
      quads.set([0, 1, 2, 2, 1, 3].map((k) => 4 * i + k), 6 * i);
      ends[0][i] = mesh.lines[2 * i];
      ends[1][i] = mesh.lines[2 * i + 1];
      const rigid = mesh.types[mesh.elem_type[mesh.line_elem[i]]].startsWith("RB");
      widths.fill(rigid ? 1.5 : 3, 4 * i, 4 * i + 4);
    }
    this.offCenter = new Uint8Array(mesh.nElems);
    for (const e of mesh.marker_elem) this.offCenter[e] = 1;
    for (const e of mesh.line_elem) if (mesh.types[mesh.elem_type[e]].startsWith("RBE")) this.offCenter[e] = 1;
    const nTris = mesh.tri_elem.length;
    const nMarkers = mesh.marker_elem.length;
    const parts = [
      [FACE, THREE.Mesh, nTris && geometry({
        aGrid: mesh.tris, aElem: repeat(mesh.tri_elem, 3), aNeighbor: repeat(mesh.tri_neighbor, 3),
        aEdges: repeat(mesh.tri_edges, 3),
      }, 3 * nTris)],
      [LINE, THREE.Mesh, nLines && geometry({
        aA: repeat(ends[0], 4), aB: repeat(ends[1], 4), aElem: repeat(mesh.line_elem, 4), aWidth: widths,
      }, 4 * nLines, quads)],
      [MARKER, THREE.Points, nMarkers && geometry({
        aGrid: mesh.marker_grid, aElem: mesh.marker_elem, aKind: mesh.marker_kind,
      }, nMarkers)],
    ];
    const grids = geometry({ aGrid: Uint32Array.from({ length: mesh.nGrids }, (_, i) => i) }, mesh.nGrids);

    this.capGeometry = new THREE.BufferGeometry();
    const object = (shader, Type, geom, pass) => {
      const blend = pass === PASS.TRANSPARENT || pass === PASS.SELECTED;
      const material = new THREE.ShaderMaterial({
        ...shader,
        glslVersion: THREE.GLSL3,
        uniforms: { ...u, uPass: { value: pass } },
        side: THREE.DoubleSide,
        transparent: blend,
        depthWrite: !blend,
        depthFunc: pass === PASS.SELECTED ? THREE.GreaterDepth : THREE.LessEqualDepth,
        blending: blend ? THREE.NormalBlending : THREE.NoBlending,
        // Lines and markers lie in the faces they are attached to.
        polygonOffset: shader === FACE || shader === CAP,
        polygonOffsetFactor: 1.5,
        polygonOffsetUnits: 4,
      });
      const o = new Type(geom, material);
      o.frustumCulled = false;
      this.materials.push(material);
      if (!this.geometries.includes(geom)) this.geometries.push(geom);
      return o;
    };
    const scene = (pass) => {
      const s = new THREE.Scene();
      for (const [shader, Type, geom] of parts) if (geom) s.add(object(shader, Type, geom, pass));
      return s;
    };
    this.opaque = scene(PASS.OPAQUE);
    this.opaque.add(object(GRID, THREE.Points, grids, PASS.OPAQUE));
    this.transparent = scene(PASS.TRANSPARENT);
    this.selected = scene(PASS.SELECTED);
    this.selected.add(object(GRID, THREE.Points, grids, PASS.SELECTED));
    this.pickElements = scene(PASS.PICK);
    this.caps = [[this.opaque, PASS.OPAQUE], [this.transparent, PASS.TRANSPARENT], [this.pickElements, PASS.PICK]].map(([s, pass]) => {
      const o = object(CAP, THREE.Mesh, this.capGeometry, pass);
      s.add(o);
      return o;
    });
    this.setCut(null);
    this.pickGrids = new THREE.Scene();
    this.pickGrids.add(object(GRID, THREE.Points, grids, PASS.PICK));
    if (!same) this.view([1, -1.4, 0.9], true);
    return same;
  }

  /** Hides what is beyond the plane `normal · position = offset` in the undeformed shape; null shows everything. */
  setCut(plane) {
    const { normal, offset } = plane ?? { normal: [0, 0, 0], offset: 1 };
    this.uniforms.uCut.value.set(...normal, offset);
    this.cut = plane && cutSolids(this.mesh, normal, offset);
    this.capGeometry.dispose();
    const { a = [], b, t, elem, edges } = this.cut ?? {};
    if (a.length) {
      this.capGeometry = geometry({ aA: a, aB: b, aT: t, aElem: repeat(elem, 3), aEdges: repeat(edges, 3) }, a.length);
    }
    for (const o of this.caps) {
      o.visible = a.length > 0;
      o.geometry = this.capGeometry;
    }
  }

  /** Whether all these grids are beyond the section plane. */
  isCutAway(grids) {
    const { x, y, z, w } = this.uniforms.uCut.value, p = this.mesh.positions;
    return grids.every((g) => g === NONE || x * p[3 * g] + y * p[3 * g + 1] + z * p[3 * g + 2] > w);
  }

  /** Center of the face where the plane cuts solid `e`, written to `out`; false if it does not. */
  capCenter(e, out) {
    const range = this.cut?.range.get(e);
    if (!range) return false;
    const { a, b, t } = this.cut, p = new THREE.Vector3(), q = new THREE.Vector3();
    out.set(0, 0, 0);
    for (let i = range[0]; i < range[1]; i++) out.add(this.gridPosition(a[i], p).lerp(this.gridPosition(b[i], q), t[i]));
    out.divideScalar(range[1] - range[0]);
    return true;
  }

  setMode(mode) {
    this.mode = mode;
    const t = this.uniforms.uDisp.value;
    t.image.data.set(mode.disp);
    t.needsUpdate = true;
  }

  /** Color of the nodal line, and at most `MAX_LINES` others over it: `{ color, shape }`, for displacement `component`. */
  setNodalLines(color, lines, component) {
    const u = this.uniforms, set = (v, hex) => v.set(...[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));
    set(u.uNodalLine.value, color);
    u.uLineCount.value = lines.length;
    lines.forEach((line, k) => {
      set(u.uLineColors.value[k], line.color);
      const t = (k < 4 ? u.uLinesA : u.uLinesB).value, to = t.image.data, from = line.shape.disp;
      for (let g = 0; g < this.mesh.nGrids; g++) {
        const v = from[4 * g + component];
        to[4 * g + (k % 4)] = Math.abs(v) < 1e-6 ? 0 : v; // as in the shaders
      }
      t.needsUpdate = true;
    });
  }

  /** Percentages per element (NaN: no stiffness), or null to show every element as neutral. */
  setEnergy(percent) {
    const t = this.uniforms.uEnergy.value;
    const n = this.mesh.nElems;
    for (let e = 0; e < n; e++) t.image.data[e] = !percent || Number.isNaN(percent[e]) ? -1 : Math.max(0, percent[e]);
    t.needsUpdate = true;
  }

  /** `look(e)` returns `[r, g, b, a]` bytes. A grid is shown if one of its elements is, or if it has none. */
  setLook(look) {
    const { mesh, uniforms: u } = this;
    const rgba = u.uElem.value.image.data;
    const HIDDEN = 1, SHOWN = 2;
    const state = new Uint8Array(mesh.nGrids);
    this.lowestAlpha = 255; // of the elements shown
    for (let e = 0; e < mesh.nElems; e++) {
      const c = look(e);
      rgba.set(c, 4 * e);
      if (c[3] > 0) this.lowestAlpha = Math.min(this.lowestAlpha, c[3]);
      for (let i = mesh.conn_offset[e]; i < mesh.conn_offset[e + 1]; i++) {
        if (mesh.conn[i] !== NONE) state[mesh.conn[i]] |= c[3] > 0 ? SHOWN : HIDDEN;
      }
    }
    for (let g = 0; g < mesh.nGrids; g++) u.uGrid.value.image.data[g] = state[g] === HIDDEN ? 0 : this.marks.has(g) ? 255 : 128;
    u.uElem.value.needsUpdate = u.uGrid.value.needsUpdate = true;
  }

  /** Highlights these grids, as far as they are shown. */
  setMarks(grids) {
    this.marks = new Set(grids);
    const { image } = this.uniforms.uGrid.value;
    for (let g = 0; g < this.mesh.nGrids; g++) if (image.data[g]) image.data[g] = this.marks.has(g) ? 255 : 128;
    this.uniforms.uGrid.value.needsUpdate = true;
  }

  get hasTransparent() { return this.lowestAlpha < 255; }
  elementShown(e) { return this.uniforms.uElem.value.image.data[4 * e + 3] > 0; }
  gridShown(g) { return this.uniforms.uGrid.value.image.data[g] > 0; }

  /** Current position of grid `g`, written to `out`. Same formula as in the shaders. */
  gridPosition(g, out) {
    const p = this.mesh.positions, d = this.mode?.disp, s = d ? this.scaleNow : 0;
    return out.set(
      p[3 * g] + (s && s * d[4 * g]), p[3 * g + 1] + (s && s * d[4 * g + 1]), p[3 * g + 2] + (s && s * d[4 * g + 2]),
    );
  }

  /** Peak displacement on screen, in model units. */
  setScale(s) { this.scaleNow = this.uniforms.uScale.value = s; }

  /** Look at the model from `direction`; `fit` also centers it and fits it in the window, and so does another direction after that. */
  view(direction, fit = this.isFitted) {
    const dir = new THREE.Vector3(...direction).normalize();
    // Straight up or down, keep +Y pointing up on screen.
    if (Math.abs(dir.z) > 0.9999) dir.set(0, -1e-4, dir.z).normalize();
    let distance = this.camera.position.distanceTo(this.controls.target);
    if (fit) {
      this.controls.target.set(0, 0, 0);
      const { share, shift, room } = this.framing();
      this.setShift(shift);
      distance = this.fitDistance = this.distanceToFit(dir, share, room);
    }
    this.camera.position.copy(this.controls.target).addScaledVector(dir, distance);
    this.controls.update();
  }

  /** From how far away in direction `dir` the grids fit in the window, if each can move by `room` to all sides. */
  distanceToFit(dir, share, room) {
    const right = new THREE.Vector3().crossVectors(this.camera.up, dir).normalize(), up = new THREE.Vector3().crossVectors(dir, right);
    const MARGIN = 0.94;
    const tall = MARGIN * Math.tan((this.camera.fov * Math.PI) / 360), wide = tall * this.camera.aspect * share;
    const p = this.mesh.positions;
    let distance = 0;
    for (let i = 0; i < p.length; i += 3) {
      const along = (axis) => p[i] * axis.x + p[i + 1] * axis.y + p[i + 2] * axis.z;
      const needed = Math.max((Math.abs(along(right)) + room) / wide, (Math.abs(along(up)) + room) / tall);
      // The last term is for a line seen from its end, which has no width or height.
      distance = Math.max(distance, along(dir) + room + Math.max(needed, 0.3 * this.mesh.size));
    }
    return distance;
  }

  fit() { this.view(this.camera.position.clone().sub(this.controls.target).toArray(), true); }

  /** Puts the camera at `distance` from `target`, which becomes the point it turns around, in `direction`. */
  place(target, direction, distance) {
    this.controls.target.copy(target);
    this.camera.position.copy(target).addScaledVector(direction, distance);
    this.controls.update();
  }

  /** The direction to look at element `e` from: close to the present one, but with a good view of it. Null if others always hide it. */
  clearDirection(e, target, distance) {
    const before = [this.controls.target.clone(), this.camera.position.clone()], { shift } = this;
    this.setShift(0); // the element is in the middle of the small rendering
    const now = before[1].clone().sub(before[0]).normalize();
    const directions = [now];
    for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
      // A bit off the axes, where faces would be seen exactly edge-on and "up" may be undefined.
      if (x || y || z) directions.push(new THREE.Vector3(x + 0.13 * (y || 1), y - 0.17 * (x || 1), z + 0.11).normalize());
    }
    const pixels = directions.map((d) => { this.place(target, d, distance); return this.countPixels(e); });
    this.controls.target.copy(before[0]);
    this.camera.position.copy(before[1]);
    this.controls.update();
    this.setShift(shift);
    const most = Math.max(...pixels);
    if (most === 0) return null;
    return directions.filter((_, i) => pixels[i] >= most / 2).reduce((a, b) => (b.dot(now) > a.dot(now) ? b : a));
  }

  /** How many pixels of element `e` are visible, in a small rendering of the present view. */
  countPixels(e) {
    const size = 160, u = this.uniforms, ratio = u.uPixelRatio.value;
    this.countTarget ??= new THREE.WebGLRenderTarget(size, size, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    this.updateClipping();
    u.uPixelRatio.value = size / Math.max(1, this.container.clientHeight);
    u.uViewport.value.set(size, size);
    u.uOpaqueOnly.value = u.uElem.value.image.data[4 * e + 3] === 255; // see-through elements do not hide it
    this.renderer.setRenderTarget(this.countTarget);
    this.renderer.clear();
    this.renderer.render(this.pickElements, this.camera);
    const px = new Uint8Array(4 * size * size);
    this.renderer.readRenderTargetPixels(this.countTarget, 0, 0, size, size, px);
    this.renderer.setRenderTarget(null);
    u.uOpaqueOnly.value = false;
    u.uPixelRatio.value = ratio;
    const id = ((KIND.ELEMENT << 24) | e) >>> 0;
    return new Uint32Array(px.buffer).reduce((n, v) => n + (v === id ? 1 : 0), 0);
  }

  updateClipping() {
    const r = 0.55 * this.mesh.size + Math.abs(this.scaleNow);
    const d = this.camera.position.length();
    this.camera.near = Math.max(d - r, 1e-3 * r);
    this.camera.far = d + r;
    this.camera.updateProjectionMatrix();
  }

  render() {
    if (!this.mesh) return;
    this.updateClipping();
    this.renderer.getDrawingBufferSize(this.uniforms.uViewport.value);
    this.renderer.clear();
    this.renderer.render(this.opaque, this.camera);
    if (this.hasTransparent) this.renderer.render(this.transparent, this.camera);
    // What is selected or marked but behind others, half see-through, so that it is never lost.
    const e = this.uniforms.uSelected.value;
    if (e !== NONE) this.locateSelected(e);
    if (e !== NONE || this.uniforms.uSelectedGrid.value !== NONE || this.marks.size) this.renderer.render(this.selected, this.camera);
  }

  locateSelected(e) {
    const { conn, conn_offset: offset } = this.mesh;
    const center = this.uniforms.uSelectedCenter.value.set(0, 0, 0), p = new THREE.Vector3();
    const grids = conn.subarray(offset[e], offset[e + 1]).filter((g) => g !== NONE);
    for (const g of grids) center.add(this.gridPosition(g, p));
    center.divideScalar(Math.max(1, grids.length)).applyMatrix4(this.camera.matrixWorldInverse);
  }

  /** What is drawn at CSS pixel `(x, y)`: `{grid}` if there is one, else `{element}` or null. */
  pick(x, y) {
    const ratio = this.uniforms.uPixelRatio.value;
    const radius = Math.round(6 * ratio);
    const size = 2 * radius + 1;
    if (this.pickTarget?.width !== size) {
      this.pickTarget?.dispose();
      this.pickTarget = new THREE.WebGLRenderTarget(size, size, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    }
    const full = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const [px, py] = [Math.floor(x * ratio), Math.floor(y * ratio)];
    this.updateClipping();
    this.camera.setViewOffset(full.x, full.y, px - radius + this.shift * ratio, py - radius, size, size);
    this.uniforms.uViewport.value.set(size, size);
    this.renderer.setRenderTarget(this.pickTarget);
    this.renderer.clear();
    this.renderer.render(this.pickElements, this.camera);
    const element = this.nearestId(size, KIND.ELEMENT);
    // Drawn over the elements' depth, so hidden grids cannot be picked.
    this.renderer.render(this.pickGrids, this.camera);
    const grid = this.nearestId(size, KIND.GRID);
    this.renderer.setRenderTarget(null);
    this.setShift(this.shift);
    if (grid !== null) return { grid };
    return element === null ? null : { element };
  }

  /**
   * What is visible in the window, at one ID per CSS pixel. Returns `{ grid, element }`, functions
   * of an index and its position in normalized device coordinates (`grid` or `element` is null
   * unless wanted). What lies behind transparent elements counts as visible.
   */
  visibility(want) {
    const u = this.uniforms;
    const w = Math.max(1, this.container.clientWidth), h = Math.max(1, this.container.clientHeight);
    if (this.idTarget?.width !== w || this.idTarget?.height !== h) {
      this.idTarget?.dispose();
      this.idTarget = new THREE.WebGLRenderTarget(w, h, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    }
    const ratio = u.uPixelRatio.value;
    this.updateClipping();
    u.uPixelRatio.value = 1;
    u.uViewport.value.set(w, h);
    this.renderer.setRenderTarget(this.idTarget);
    const read = () => {
      const px = new Uint8Array(4 * w * h);
      this.renderer.readRenderTargetPixels(this.idTarget, 0, 0, w, h, px);
      return new Uint32Array(px.buffer);
    };
    const drawElements = (opaqueOnly) => {
      u.uOpaqueOnly.value = opaqueOnly;
      this.renderer.clear();
      this.renderer.render(this.pickElements, this.camera);
    };
    const elementIds = [];
    if (want.element) {
      drawElements(false);
      elementIds.push(read());
    }
    if (this.hasTransparent || !want.element) drawElements(true);
    if (want.element && this.hasTransparent) elementIds.push(read());
    let gridIds = null;
    if (want.grid) {
      this.renderer.render(this.pickGrids, this.camera);
      gridIds = read();
    }
    this.renderer.setRenderTarget(null);
    u.uOpaqueOnly.value = false;
    u.uPixelRatio.value = ratio;

    const at = (ids, id, p, radius) => {
      const x = Math.floor(((p.x + 1) / 2) * w), y = Math.floor(((p.y + 1) / 2) * h);
      for (let j = Math.max(0, y - radius); j <= Math.min(h - 1, y + radius); j++) {
        for (let i = Math.max(0, x - radius); i <= Math.min(w - 1, x + radius); i++) if (ids[j * w + i] === id) return true;
      }
      return false;
    };
    // Rigid elements and markers need not be drawn at their center: any visible pixel will do.
    const seen = new Uint8Array(this.mesh.nElems);
    for (const ids of elementIds) for (const id of ids) if (id >>> 24 === KIND.ELEMENT) seen[id & 0xffffff] = 1;
    return {
      grid: gridIds && ((g, p) => at(gridIds, ((KIND.GRID << 24) | g) >>> 0, p, 1)),
      element: want.element ? (e, p) => seen[e] === 1 && (this.offCenter[e] === 1
        || elementIds.some((ids) => at(ids, ((KIND.ELEMENT << 24) | e) >>> 0, p, 2))) : null,
    };
  }

  nearestId(size, kind) {
    const px = new Uint8Array(4 * size * size);
    this.renderer.readRenderTargetPixels(this.pickTarget, 0, 0, size, size, px);
    const c = (size - 1) / 2;
    let best = null, bestDistance = Infinity;
    for (let i = 0; i < size * size; i++) {
      const d = ((i % size) - c) ** 2 + (Math.floor(i / size) - c) ** 2;
      if (px[4 * i + 3] === kind && d < bestDistance) {
        bestDistance = d;
        best = px[4 * i] | (px[4 * i + 1] << 8) | (px[4 * i + 2] << 16);
      }
    }
    return best;
  }
}
