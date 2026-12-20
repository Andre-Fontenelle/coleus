/**
 * Final SOL 103 Outputs Panel: Natural Frequencies & Mode Shapes
 * ==============================================================
 * Displays:
 *   1. Interactive Eigenvalue / Frequency table (click any mode to highlight
 *      and animate it on the 3D visualizer; includes exact analytical comparison
 *      whenever the current model matches a closed-form benchmark)
 *   2. Selected Mode's full Nodal Mode Shape table (T1..R3) with signed visual
 *      magnitude bars + Modal Effective Mass breakdown
 */

import { createInfoButton, createSetBadge } from "./infoBubble.js";

const COMP_NAMES = ["T1", "T2", "T3", "R1", "R2", "R3"];

export class ResultsPanel {
  constructor(containerEl, onModeSelect) {
    this.container = containerEl;
    this.onModeSelect = onModeSelect;
    this.data = null;
    this.selectedModeIdx = 0;
  }

  setRunData(payload, selectedModeIdx = 0) {
    this.data = payload;
    this.selectedModeIdx = Math.min(selectedModeIdx, Math.max(0, payload.modes.length - 1));
    this.render();
  }

  setSelectedMode(idx) {
    this.selectedModeIdx = idx;
    this.render();
  }

  render() {
    if (!this.data || !this.data.modes.length) {
      this.container.innerHTML = `<div style="color:#94a3b8">No modes extracted for the current EIGRL filter settings.</div>`;
      return;
    }

    const modes = this.data.modes;
    const hasAna = this.data.has_analytical;
    const selMode = modes[this.selectedModeIdx] || modes[0];

    this.container.innerHTML = "";
    const grid = document.createElement("div");
    grid.className = "results-grid";

    // --- LEFT: NATURAL FREQUENCIES & EIGENVALUES TABLE ---
    const freqCard = document.createElement("div");
    freqCard.className = "res-card";
    const fTitle = document.createElement("h3");
    fTitle.textContent = "Natural Frequencies & Eigenvalues (LAMA)";
    fTitle.appendChild(
      createInfoButton({
        title: "Real Eigenvalues Summary (Step 8–9 / Step 12 LAMA)",
        setName: "h-set (Modes)",
        description: "Sorted normal modes extracted by SOL 103. Click any row to visualize and animate its mode shape on the 3D beam model.",
        formula: "f_i = ω_i / (2π) = √λ_i / (2π)",
      })
    );
    fTitle.appendChild(createSetBadge("h-set"));
    freqCard.appendChild(fTitle);

    const fScroll = document.createElement("div");
    fScroll.style.maxHeight = "340px";
    fScroll.style.overflow = "auto";
    const fTbl = document.createElement("table");
    fTbl.className = "data-table";
    fTbl.innerHTML = `
      <thead>
        <tr>
          <th>Mode</th>
          <th>Freq (Hz)</th>
          <th>ω (rad/s)</th>
          <th>λ (rad/s)²</th>
          <th>Gen. Mass</th>
          ${hasAna ? "<th>Analytical (Hz)</th><th>Rel/Abs Err</th>" : "<th>Residual</th>"}
        </tr>
      </thead>
      <tbody></tbody>
    `;
    const fBody = fTbl.querySelector("tbody");
    modes.forEach((m, idx) => {
      const tr = document.createElement("tr");
      tr.className = `mode-row ${idx === this.selectedModeIdx ? "selected" : ""}`;
      const badge = m.is_negative_eig
        ? `<span style="color:#f87171;font-size:10px;font-weight:700"> (NEG λ)</span>`
        : m.is_rigid_body
        ? `<span style="color:#94a3b8;font-size:10px"> (RB)</span>`
        : m.analytical_desc
        ? `<span style="color:#34d399;font-size:10px"> · ${m.analytical_desc}</span>`
        : "";
      const extraCols = hasAna
        ? `<td>${m.analytical_hz !== null ? m.analytical_hz.toFixed(4) : "—"}</td><td>${m.analytical_err !== null ? m.analytical_err.toExponential(2) : "—"}</td>`
        : `<td>${m.residual.toExponential(2)}</td>`;
      tr.innerHTML = `
        <td><strong>#${m.mode_no}</strong>${badge}</td>
        <td style="color:#7dd3fc;font-weight:700">${m.cycles_hz.toFixed(4)}</td>
        <td>${m.radians.toFixed(2)}</td>
        <td>${m.eigenvalue.toExponential(3)}</td>
        <td>${m.gen_mass.toExponential(2)}</td>
        ${extraCols}
      `;
      tr.onclick = () => {
        this.selectedModeIdx = idx;
        this.render();
        if (this.onModeSelect) this.onModeSelect(idx);
      };
      fBody.appendChild(tr);
    });
    fScroll.appendChild(fTbl);
    freqCard.appendChild(fScroll);

    // --- RIGHT: SELECTED MODE SHAPE VECTOR (PHIG / OUGV1) + MEFFMASS ---
    const shapeCard = document.createElement("div");
    shapeCard.className = "res-card";
    const sTitle = document.createElement("h3");
    sTitle.textContent = `Mode #${selMode.mode_no} Shape (${selMode.cycles_hz.toFixed(4)} Hz)`;
    sTitle.appendChild(
      createInfoButton({
        title: `Eigenvector Φ_g for Mode #${selMode.mode_no} (Step 10 SDR1 / Step 12 OUGV1)`,
        setName: "g-set",
        description: "Full global physical modal displacements (T1–T3 translations, R1–R3 rotations) at every GRID point after back-expanding from a-set through Guyan (GO), SPC zeros, and MPC (GM).",
      })
    );
    sTitle.appendChild(createSetBadge("g-set"));
    shapeCard.appendChild(sTitle);

    // Effective mass strip for selected mode
    const meffDiv = document.createElement("div");
    meffDiv.style.display = "flex";
    meffDiv.style.flexWrap = "wrap";
    meffDiv.style.gap = "6px";
    meffDiv.style.marginBottom = "8px";
    meffDiv.style.fontFamily = "var(--mono)";
    meffDiv.style.fontSize = "10.5px";
    const meffLbl = document.createElement("span");
    meffLbl.style.color = "#94a3b8";
    meffLbl.textContent = "MEFFMASS:";
    meffDiv.appendChild(meffLbl);
    selMode.meffmass.forEach((val, d) => {
      const chip = document.createElement("span");
      chip.className = "module-chip";
      chip.style.color = val > 1e-4 ? "#34d399" : "#64748b";
      chip.textContent = `${COMP_NAMES[d]}=${val.toFixed(3)}`;
      meffDiv.appendChild(chip);
    });
    meffDiv.appendChild(
      createInfoButton({
        title: `Modal Effective Mass — Mode #${selMode.mode_no} (Step 11)`,
        setName: "h-set × Rigid-Body 6-DOF",
        description: "Amount of structural mass (T1–T3, kg) and rotational inertia about GRDPNT (R1–R3, kg·m²) actively participating in this mode along each rigid-body axis.",
        formula: "M_{eff,i,d} = (φ_{g,i}^T M_gg d_{g,d})^2 / m_i",
      })
    );
    shapeCard.appendChild(meffDiv);

    const sScroll = document.createElement("div");
    sScroll.style.maxHeight = "290px";
    sScroll.style.overflow = "auto";
    const sTbl = document.createElement("table");
    sTbl.className = "data-table";
    sTbl.innerHTML = `
      <thead>
        <tr>
          <th>Grid</th>
          <th>T1 (x)</th>
          <th>T2 (y)</th>
          <th>T3 (z)</th>
          <th>R1 (θx)</th>
          <th>R2 (θy)</th>
          <th>R3 (θz)</th>
        </tr>
      </thead>
      <tbody></tbody>
    `;
    const sBody = sTbl.querySelector("tbody");
    const maxAbs = Math.max(1e-12, ...selMode.nodal_displacements.flat().map((v) => Math.abs(v)));
    this.data.model_3d.grids.forEach((g, gIdx) => {
      const vec = selMode.nodal_displacements[gIdx];
      const tr = document.createElement("tr");
      const cells = vec
        .map((v) => {
          const pct = Math.min(100, (Math.abs(v) / maxAbs) * 100);
          const col = Math.abs(v) < 1e-11 ? "#475569" : v > 0 ? "#fca5a5" : "#93c5fd";
          const bg =
            Math.abs(v) < 1e-11
              ? "transparent"
              : v > 0
              ? `linear-gradient(90deg, rgba(239,68,68,0.18) ${pct}%, transparent ${pct}%)`
              : `linear-gradient(90deg, rgba(59,130,246,0.18) ${pct}%, transparent ${pct}%)`;
          return `<td style="color:${col};background:${bg}">${Math.abs(v) < 1e-11 ? "0" : v.toExponential(2)}</td>`;
        })
        .join("");
      tr.innerHTML = `<td><strong>G${g.gid}</strong></td>${cells}`;
      sBody.appendChild(tr);
    });
    sScroll.appendChild(sTbl);
    shapeCard.appendChild(sScroll);

    grid.appendChild(freqCard);
    grid.appendChild(shapeCard);
    this.container.appendChild(grid);
  }
}
