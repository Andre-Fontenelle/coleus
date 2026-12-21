/**
 * Rust Production-mode viewer: submit a BDF job, follow phase-boundary progress,
 * cancel, then stream the mesh + mode shapes as packed typed arrays into Three.js.
 */
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { fetchMesh, fetchMode } from "./binaryStream.js";

const $ = (id) => document.getElementById(id);

class ModeViewer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0f18);
    this.camera = new THREE.PerspectiveCamera(40, 1, 1e-3, 1e7);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xdbeafe, 0.7));
    const key = new THREE.DirectionalLight(0xffffff, 1.1);
    key.position.set(3, 4, 5);
    this.scene.add(key);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    this.mode = null;
    this.amplitude = 0;
    this.clock = new THREE.Clock();
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 200);
    const h = Math.max(this.container.clientHeight, 200);
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setMesh(mesh) {
    this.group.clear();
    this.mesh = mesh;
    this.base = mesh.positions; // zero-copy view of the fetched buffer
    this.live = new Float32Array(mesh.positions); // deformed copy updated per frame
    const pos = new THREE.BufferAttribute(this.live, 3);
    pos.setUsage(THREE.DynamicDrawUsage);
    this.posAttr = pos;
    if (mesh.tris.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", pos);
      g.setIndex(new THREE.BufferAttribute(mesh.tris, 1));
      g.computeVertexNormals();
      this.triGeom = g;
      const m = new THREE.MeshStandardMaterial({
        color: 0x38bdf8, roughness: 0.55, metalness: 0.05, side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
      this.group.add(new THREE.Mesh(g, m));
    }
    if (mesh.lines.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", pos);
      g.setIndex(new THREE.BufferAttribute(mesh.lines, 1));
      this.group.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xfbbf24 })));
    }
    if (!mesh.tris.length && !mesh.lines.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", pos);
      this.group.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0xfbbf24, size: 4, sizeAttenuation: false })));
    }
    const box = new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(this.base, 3));
    const center = box.getCenter(new THREE.Vector3());
    this.diag = Math.max(box.getSize(new THREE.Vector3()).length(), 1e-9);
    this.controls.target.copy(center);
    this.camera.position.copy(center).add(new THREE.Vector3(0.6, 0.45, 0.9).multiplyScalar(this.diag * 1.2));
    this.camera.near = this.diag * 1e-4;
    this.camera.far = this.diag * 100;
    this.camera.updateProjectionMatrix();
    this.mode = null;
  }

  setMode(modeArr, scaleFrac) {
    let maxAbs = 0;
    for (let i = 0; i < modeArr.length; i++) maxAbs = Math.max(maxAbs, Math.abs(modeArr[i]));
    this.mode = modeArr;
    this.amplitude = maxAbs > 0 ? (scaleFrac * this.diag) / maxAbs : 0;
  }

  frame() {
    this.controls.update();
    if (this.mode && this.base) {
      const s = this.amplitude * Math.sin(2 * Math.PI * 0.8 * this.clock.getElapsedTime());
      const b = this.base, m = this.mode, out = this.live;
      for (let i = 0; i < out.length; i++) out[i] = b[i] + s * m[i];
      this.posAttr.needsUpdate = true;
      if (this.triGeom) this.triGeom.computeVertexNormals();
    }
    this.renderer.render(this.scene, this.camera);
  }
}

const viewer = new ModeViewer($("prod-viewport"));
let currentJob = null;
let pollTimer = null;
let runSummary = null;

function setStatus(text, cls = "") {
  const el = $("prod-status");
  el.textContent = text;
  el.className = `prod-status ${cls}`;
}

function logEvents(events) {
  $("prod-log").textContent = events
    .map((e) => `[${(100 * e.fraction).toFixed(1).padStart(5)}%] step ${String(e.step).padStart(2)} ${e.phase.padEnd(10)} ${e.detail}`)
    .join("\n");
  $("prod-log").scrollTop = $("prod-log").scrollHeight;
}

async function submitJob() {
  const bdf = $("prod-bdf").value;
  if (!bdf.trim()) { setStatus("Paste or load a BDF deck first.", "err"); return; }
  $("prod-solve").disabled = true;
  $("prod-cancel").disabled = false;
  $("prod-modes").innerHTML = "";
  $("prod-downloads").innerHTML = "";
  setStatus("Submitting…");
  const resp = await fetch("/api/rust/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ bdf, dense_threshold: Number($("prod-dense").value) }),
  });
  const job = await resp.json();
  if (!resp.ok) { setStatus(job.detail || `HTTP ${resp.status}`, "err"); resetButtons(); return; }
  currentJob = job.job_id;
  pollTimer = setInterval(poll, 250);
}

function resetButtons() {
  $("prod-solve").disabled = false;
  $("prod-cancel").disabled = true;
}

async function poll() {
  const resp = await fetch(`/api/rust/jobs/${currentJob}`);
  const job = await resp.json();
  $("prod-progress").value = job.fraction;
  logEvents(job.events);
  if (job.status === "queued") setStatus("Queued behind another Rust solve (single worker lock)…");
  else if (job.status === "running") setStatus(job.cancel_requested ? "Cancelling at next phase boundary…" : "Running…");
  else {
    clearInterval(pollTimer);
    resetButtons();
    if (job.status === "done") {
      setStatus(`Done: ${job.runs.length} subcase(s).`, "ok");
      renderSubcases(job.runs);
    } else if (job.status === "cancelled") setStatus("Cancelled.", "err");
    else setStatus(job.error || "Failed.", "err");
  }
}

async function cancelJob() {
  if (currentJob) await fetch(`/api/rust/jobs/${currentJob}/cancel`, { method: "POST" });
}

function renderSubcases(runs) {
  const sel = $("prod-subcase");
  sel.innerHTML = runs.map((r) => `<option value="${r.run_id}">SUBCASE ${r.subcase_id}${r.label ? " — " + r.label : ""}</option>`).join("");
  sel.onchange = () => loadRun(sel.value);
  if (runs.length) loadRun(runs[0].run_id);
}

async function loadRun(runId) {
  runSummary = await (await fetch(`/api/rust/runs/${runId}`)).json();
  const mesh = await fetchMesh(runSummary.stream.mesh);
  viewer.setMesh(mesh);
  $("prod-info").textContent =
    `${runSummary.title} · ${runSummary.n_grids} grids · ${runSummary.n_g_dofs} DOFs · ` +
    `${runSummary.n_modes} modes · Sturm ${runSummary.sturm_status}`;
  $("prod-modes").innerHTML = runSummary.modes
    .map((m) => `<button class="prod-mode" data-k="${m.mode_no}">${m.mode_no}: ${m.cycles_hz.toPrecision(6)} Hz${m.is_rigid_body ? " (RB)" : ""}</button>`)
    .join("");
  for (const btn of document.querySelectorAll(".prod-mode")) {
    btn.onclick = () => showMode(Number(btn.dataset.k), mesh.nNodes);
  }
  $("prod-downloads").innerHTML = Object.entries(runSummary.downloads)
    .map(([fmt, url]) => `<a href="${url}" download>${fmt}</a>`).join(" · ");
  const firstElastic = runSummary.modes.find((m) => !m.is_rigid_body) || runSummary.modes[0];
  if (firstElastic) showMode(firstElastic.mode_no, mesh.nNodes);
}

async function showMode(k, nNodes) {
  const url = runSummary.stream.mode.replace("{mode_no}", String(k));
  viewer.setMode(await fetchMode(url, nNodes), Number($("prod-scale").value));
  for (const b of document.querySelectorAll(".prod-mode")) b.classList.toggle("active", Number(b.dataset.k) === k);
}

$("prod-solve").onclick = submitJob;
$("prod-cancel").onclick = cancelJob;
$("prod-file").onchange = async (e) => {
  const f = e.target.files[0];
  if (f) $("prod-bdf").value = await f.text();
};
