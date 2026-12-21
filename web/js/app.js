/**
 * Main Controller — NASTRAN SOL 103 Interactive Educational Explorer
 */

import { Sol103Viewer3D } from "./viewer3d.js";
import { ConfigPanel } from "./configPanel.js";
import { StepExplorer } from "./stepExplorer.js";
import { ResultsPanel } from "./resultsPanel.js";

const presetSelect = document.getElementById("preset-select");
const btnSolve = document.getElementById("btn-solve");
const btnSolveSide = document.getElementById("btn-solve-side");
const statusPill = document.getElementById("solve-status");
const modeSelect = document.getElementById("mode-select");
const btnPrevMode = document.getElementById("btn-prev-mode");
const btnNextMode = document.getElementById("btn-next-mode");
const btnPlayPause = document.getElementById("btn-play-pause");
const chkUndeformed = document.getElementById("chk-undeformed");
const chkDeformed = document.getElementById("chk-deformed");
const ampSlider = document.getElementById("amp-slider");
const speedSlider = document.getElementById("speed-slider");
const errorToast = document.getElementById("error-toast");

let presets = {};
let latestRun = null;
let selectedModeIdx = 0;
let isPlaying = true;
let errorTimer = null;
let solveSeq = 0;
let activeSolveController = null;

function showError(msg) {
  errorToast.innerHTML = `<div style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px"><span><strong>SOL 103 Error:</strong> ${msg}</span><button type="button" id="err-close" style="background:transparent;border:none;color:#fecaca;font-size:15px;cursor:pointer;line-height:1">×</button></div>`;
  errorToast.querySelector("#err-close").onclick = () => errorToast.classList.add("hidden");
  errorToast.classList.remove("hidden");
}

function clearError() {
  errorToast.classList.add("hidden");
}

// Instantiate UI modules
const viewer = new Sol103Viewer3D(
  document.getElementById("three-container"),
  document.getElementById("viewer-hud")
);

const configPanel = new ConfigPanel(
  document.getElementById("config-form-container"),
  () => runSolve()
);

const stepExplorer = new StepExplorer(
  document.getElementById("step-nav"),
  document.getElementById("dof-funnel"),
  document.getElementById("step-detail-container"),
  () => {
    // Clicking any step pill switches to the Steps tab automatically
    activateTab("steps");
  }
);

const resultsPanel = new ResultsPanel(
  document.getElementById("results-container"),
  (modeIdx) => selectMode(modeIdx)
);

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

function selectMode(idx) {
  if (!latestRun || !latestRun.modes.length) return;
  selectedModeIdx = Math.max(0, Math.min(idx, latestRun.modes.length - 1));
  modeSelect.value = String(selectedModeIdx);
  viewer.setMode(selectedModeIdx);
  resultsPanel.setSelectedMode(selectedModeIdx);
}

function populateModeDropdown(modes) {
  modeSelect.innerHTML = "";
  modes.forEach((m, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    const label = m.is_rigid_body
      ? `Mode ${m.mode_no} — 0.00 Hz (Rigid-Body)`
      : m.analytical_desc
      ? `Mode ${m.mode_no} — ${m.cycles_hz.toFixed(2)} Hz (${m.analytical_desc})`
      : `Mode ${m.mode_no} — ${m.cycles_hz.toFixed(2)} Hz`;
    opt.textContent = label;
    modeSelect.appendChild(opt);
  });
}

async function runSolve(keepCamera = false) {
  if (activeSolveController) {
    activeSolveController.abort();
  }
  const controller = new AbortController();
  activeSolveController = controller;
  const mySeq = ++solveSeq;

  const cfg = configPanel.readConfig();
  const backendSelect = document.getElementById("backend-select");
  if (backendSelect) cfg.backend = backendSelect.value;
  statusPill.textContent = "Solving...";
  statusPill.className = "status-pill loading";

  const t0 = performance.now();
  try {
    const resp = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
      signal: controller.signal,
    });
    const data = await resp.json();
    if (mySeq !== solveSeq) return; // Superseded by a newer solve request
    if (!resp.ok) {
      let errMsg = `HTTP ${resp.status}`;
      if (typeof data.detail === "string") {
        errMsg = data.detail;
      } else if (Array.isArray(data.detail)) {
        errMsg = data.detail
          .map((d) => {
            const loc = Array.isArray(d.loc) ? d.loc.slice(1).join(".") : "";
            return loc ? `${loc}: ${d.msg}` : d.msg;
          })
          .join(" | ");
      }
      throw new Error(errMsg);
    }
    const ms = Math.round(performance.now() - t0);
    latestRun = data;

    // Default to first elastic mode (more exciting visually than a rigid-body mode!)
    const firstElastic = data.modes.findIndex((m) => !m.is_rigid_body);
    selectedModeIdx = firstElastic >= 0 ? firstElastic : 0;

    populateModeDropdown(data.modes);
    viewer.setModelAndModes(data.model_3d, data.modes, keepCamera);
    selectMode(selectedModeIdx);
    stepExplorer.setRunData(data);
    resultsPanel.setRunData(data, selectedModeIdx);

    const autospcWarn = data.autospc_count > 0 ? ` · ⚠ AUTOSPC(${data.autospc_count})` : "";
    const rustTag = data.backend === "rust" && data.dual_check
      ? ` · Rust ${data.rust.sturm_status} (Δλ ${data.dual_check.max_rel_elastic_eig_diff.toExponential(1)}${data.dual_check.passed ? " ✓" : " ✗"})`
      : "";
    statusPill.textContent = `Solved in ${ms} ms · ${data.modes.length} modes · g=${data.dof_flow.g}→a=${data.dof_flow.a}${autospcWarn}${rustTag}`;
    statusPill.title = data.autospc_count > 0 ? `AUTOSPC auto-constrained ${data.autospc_count} DOF(s) — inspect Step 5 GPST!` : "";
    statusPill.className = data.autospc_count > 0 ? "status-pill warn" : "status-pill";
    clearError();
  } catch (err) {
    if (err.name === "AbortError" || mySeq !== solveSeq) return;
    console.error("SOL 103 UI error:", err);
    statusPill.textContent = "Error";
    statusPill.title = err.message;
    statusPill.className = "status-pill error";
    showError(err.message);
  }
}

// Wire controls
btnSolve.addEventListener("click", () => runSolve(true));
btnSolveSide.addEventListener("click", () => runSolve(true));

presetSelect.addEventListener("change", () => {
  const p = presets[presetSelect.value];
  if (p) {
    configPanel.setConfig(p.config);
    runSolve(false);
  }
});

modeSelect.addEventListener("change", () => selectMode(Number(modeSelect.value)));
btnPrevMode.addEventListener("click", () => {
  if (latestRun && latestRun.modes.length) {
    selectMode((selectedModeIdx - 1 + latestRun.modes.length) % latestRun.modes.length);
  }
});
btnNextMode.addEventListener("click", () => {
  if (latestRun && latestRun.modes.length) {
    selectMode((selectedModeIdx + 1) % latestRun.modes.length);
  }
});

btnPlayPause.addEventListener("click", () => {
  isPlaying = !isPlaying;
  btnPlayPause.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
  btnPlayPause.classList.toggle("active", isPlaying);
  viewer.setAnimation({ playing: isPlaying });
});

chkUndeformed.addEventListener("change", () => viewer.setVisibility({ showUndeformed: chkUndeformed.checked }));
chkDeformed.addEventListener("change", () => viewer.setVisibility({ showDeformed: chkDeformed.checked }));
ampSlider.addEventListener("input", () => viewer.setAnimation({ amplitude: Number(ampSlider.value) }));
speedSlider.addEventListener("input", () => viewer.setAnimation({ speed: Number(speedSlider.value) }));

document.querySelectorAll(".btn-cam").forEach((btn) => {
  btn.addEventListener("click", () => viewer.setCameraView(btn.dataset.cam));
});

// Initialize: load presets & run Case 1
async function init() {
  try {
    fetch("/api/backends").then((r) => r.json()).then((b) => {
      const opt = document.querySelector('#backend-select option[value="rust"]');
      if (opt && !b.rust) { opt.disabled = true; opt.textContent += " (not installed)"; }
    }).catch(() => {});
    const resp = await fetch("/api/presets");
    const json = await resp.json();
    presets = json.presets;
    presetSelect.innerHTML = "";
    Object.entries(presets).forEach(([key, val]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = val.label;
      presetSelect.appendChild(opt);
    });
    presetSelect.value = "case1_free_free";
    configPanel.setConfig(presets.case1_free_free.config);
    await runSolve(false);
  } catch (err) {
    showError(err.message);
  }
}

init();
