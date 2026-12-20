/**
 * Complete Configurable Parameter Panel
 * =====================================
 * Exposes every configurable parameter from sol103_beam.py:
 *   - Geometry & Mesh (Length, N_elem, rect/custom PBAR A/Iz/Iy/J, orientation v)
 *   - Material MAT1 (E, nu, rho)
 *   - Start & End CONM2 Masses (m, Ixx/Iyy/Izz, CG offset x/y/z)
 *   - SPC boundary conditions (Start & End grids + quick presets)
 *   - OMIT Guyan Reduction (End grid + interior rotations toggle)
 *   - SUPORT Reference DOFs (Start grid)
 *   - MPC Linear Constraint Equation Builder
 *   - EIGRL (V1, V2, ND, NORM) & PARAM (COUPMASS, WTMASS, AUTOSPC, EPZERO, GRDPNT)
 */

const COMP_LABELS = ["T1", "T2", "T3", "R1", "R2", "R3"];

function numInput(id, value, step = "any", extra = "") {
  return `<input type="number" id="${id}" value="${value ?? ""}" step="${step}" ${extra} />`;
}

function renderDofCheckRow(prefix, label, selectedComps, cssClass) {
  const set = new Set(selectedComps || []);
  const chips = COMP_LABELS.map((name, i) => {
    const comp = i + 1;
    const checked = set.has(comp);
    return `
      <label class="dof-chip ${checked ? cssClass : ""}" data-chip-class="${cssClass}">
        <input type="checkbox" data-dof-prefix="${prefix}" data-comp="${comp}" ${checked ? "checked" : ""} />
        ${name}
      </label>`;
  }).join("");
  return `<div class="dof-row"><span class="dof-row-label">${label}</span><div class="dof-checks">${chips}</div></div>`;
}

export class ConfigPanel {
  constructor(containerEl, onSolveTrigger) {
    this.container = containerEl;
    this.onSolveTrigger = onSolveTrigger;
    this.config = null;
  }

  setConfig(cfg) {
    this.config = structuredClone(cfg);
    this.render();
  }

  _getDofComps(list, gidTarget) {
    const found = (list || []).find((x) => x.gid === gidTarget);
    return found ? found.comps : [];
  }

  render() {
    const c = this.config;
    const endGid = -1; // -1 always resolves to final grid (num_elements + 1) on backend
    const spcStart = this._getDofComps(c.spcs, 1);
    const spcEnd = this._getDofComps(c.spcs, endGid).length
      ? this._getDofComps(c.spcs, endGid)
      : this._getDofComps(c.spcs, c.num_elements + 1);
    const omitStart = this._getDofComps(c.omits, 1);
    const omitEnd = this._getDofComps(c.omits, endGid).length
      ? this._getDofComps(c.omits, endGid)
      : this._getDofComps(c.omits, c.num_elements + 1);
    const supStart = this._getDofComps(c.suports, 1);

    this.container.innerHTML = `
      <!-- GEOMETRY & CBAR/PBAR -->
      <details class="cfg-section" open>
        <summary>Geometry &amp; Beam (GRID, CBAR, PBAR)</summary>
        <div class="cfg-body">
          <div class="field-grid">
            <div class="field"><label>Length L (m)</label>${numInput("cfg-length", c.length, "0.1", 'min="0.05"')}</div>
            <div class="field"><label>Elements N_elem (1–40)</label>${numInput("cfg-nelem", c.num_elements, "1", 'min="1" max="40"')}</div>
          </div>
          <div class="field">
            <label>Cross-Section Mode (PBAR)</label>
            <select id="cfg-sec-mode">
              <option value="rect" ${c.section_mode === "rect" ? "selected" : ""}>Rectangular (auto A, Iz, Iy, J)</option>
              <option value="custom" ${c.section_mode === "custom" ? "selected" : ""}>Custom PBAR Properties</option>
            </select>
          </div>
          <div id="sec-rect-box" class="field-grid" style="${c.section_mode === "rect" ? "" : "display:none"}">
            <div class="field"><label>Width b (y, m)</label>${numInput("cfg-b", c.width_b, "0.005")}</div>
            <div class="field"><label>Height h (z, m)</label>${numInput("cfg-h", c.height_h, "0.005")}</div>
          </div>
          <div id="sec-custom-box" class="field-grid" style="${c.section_mode === "custom" ? "" : "display:none"}">
            <div class="field"><label>Area A (m²)</label>${numInput("cfg-A", c.A)}</div>
            <div class="field"><label>Iz / I1 (m⁴)</label>${numInput("cfg-Iz", c.Iz)}</div>
            <div class="field"><label>Iy / I2 (m⁴)</label>${numInput("cfg-Iy", c.Iy)}</div>
            <div class="field"><label>Torsion J (m⁴)</label>${numInput("cfg-J", c.J)}</div>
          </div>
          <div class="field">
            <label>CBAR Orientation Vector v = (vx, vy, vz)</label>
            <div class="field-grid-3">
              ${numInput("cfg-vx", c.orientation[0], "0.1")}
              ${numInput("cfg-vy", c.orientation[1], "0.1")}
              ${numInput("cfg-vz", c.orientation[2], "0.1")}
            </div>
          </div>
        </div>
      </details>

      <!-- MATERIAL MAT1 -->
      <details class="cfg-section" open>
        <summary>Material (MAT1)</summary>
        <div class="cfg-body">
          <div class="field-grid-3">
            <div class="field"><label>E (Pa)</label>${numInput("cfg-E", c.material.E)}</div>
            <div class="field"><label>Poisson ν</label>${numInput("cfg-nu", c.material.nu, "0.01")}</div>
            <div class="field"><label>Density ρ</label>${numInput("cfg-rho", c.material.rho, "100")}</div>
          </div>
        </div>
      </details>

      <!-- END MASSES CONM2 -->
      <details class="cfg-section" open>
        <summary>End Masses (CONM2 @ Start &amp; End)</summary>
        <div class="cfg-body">
          <div style="font-size:11px;font-weight:700;color:#fbbf24">Grid 1 (Start End, x = 0)</div>
          <div class="field-grid">
            <div class="field"><label>Mass m₁ (kg)</label>${numInput("cfg-m1", c.mass_start.m, "0.5")}</div>
            <div class="field"><label>Ixx₁ (kg·m²)</label>${numInput("cfg-ixx1", c.mass_start.Ixx, "0.005")}</div>
            <div class="field"><label>Iyy₁ (kg·m²)</label>${numInput("cfg-iyy1", c.mass_start.Iyy, "0.005")}</div>
            <div class="field"><label>Izz₁ (kg·m²)</label>${numInput("cfg-izz1", c.mass_start.Izz, "0.005")}</div>
          </div>
          <div class="field">
            <label>CG Offset r₁ = (x, y, z) m</label>
            <div class="field-grid-3">
              ${numInput("cfg-ox1", c.mass_start.offset[0], "0.01")}
              ${numInput("cfg-oy1", c.mass_start.offset[1], "0.01")}
              ${numInput("cfg-oz1", c.mass_start.offset[2], "0.01")}
            </div>
          </div>

          <div style="font-size:11px;font-weight:700;color:#fbbf24;margin-top:4px">End Grid (x = L)</div>
          <div class="field-grid">
            <div class="field"><label>Mass m₂ (kg)</label>${numInput("cfg-m2", c.mass_end.m, "0.5")}</div>
            <div class="field"><label>Ixx₂ (kg·m²)</label>${numInput("cfg-ixx2", c.mass_end.Ixx, "0.005")}</div>
            <div class="field"><label>Iyy₂ (kg·m²)</label>${numInput("cfg-iyy2", c.mass_end.Iyy, "0.005")}</div>
            <div class="field"><label>Izz₂ (kg·m²)</label>${numInput("cfg-izz2", c.mass_end.Izz, "0.005")}</div>
          </div>
          <div class="field">
            <label>CG Offset r₂ = (x, y, z) m</label>
            <div class="field-grid-3">
              ${numInput("cfg-ox2", c.mass_end.offset[0], "0.01")}
              ${numInput("cfg-oy2", c.mass_end.offset[1], "0.01")}
              ${numInput("cfg-oz2", c.mass_end.offset[2], "0.01")}
            </div>
          </div>
        </div>
      </details>

      <!-- CONSTRAINTS: SPC, OMIT, SUPORT -->
      <details class="cfg-section" open>
        <summary>Boundary Conditions (SPC, OMIT, SUPORT)</summary>
        <div class="cfg-body">
          <div style="font-size:11px;font-weight:700;color:#fca5a5">SPC — Single-Point Constraints (s-set)</div>
          ${renderDofCheckRow("spc-start", "Grid 1", spcStart, "checked-spc")}
          ${renderDofCheckRow("spc-end", "End Grid", spcEnd, "checked-spc")}
          <div class="quick-btn-row">
            <button type="button" class="btn-secondary" id="q-free">Free-Free</button>
            <button type="button" class="btn-secondary" id="q-cant">Cantilever</button>
            <button type="button" class="btn-secondary" id="q-pin">Pinned-Pinned</button>
            <button type="button" class="btn-secondary" id="q-planar">Planar XY</button>
          </div>

          <div style="font-size:11px;font-weight:700;color:#fcd34d;margin-top:6px">OMIT — Guyan Static Condensation (o-set)</div>
          ${renderDofCheckRow("omit-start", "Grid 1", omitStart, "checked-omit")}
          ${renderDofCheckRow("omit-end", "End Grid", omitEnd, "checked-omit")}
          <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:#94a3b8">
            <input type="checkbox" id="cfg-omit-int" ${c.omit_interior_rotations ? "checked" : ""} />
            Omit all interior rotational DOFs (when N_elem &gt; 1)
          </label>

          <div style="font-size:11px;font-weight:700;color:#f9a8d4;margin-top:6px">SUPORT — Rigid-Body Reference (r-set)</div>
          ${renderDofCheckRow("sup-start", "Grid 1", supStart, "checked-suport")}
        </div>
      </details>

      <!-- MPC EQUATION BUILDER -->
      <details class="cfg-section" id="cfg-mpc-section" ${(c.mpcs || []).length > 0 ? "open" : ""}>
        <summary id="cfg-mpc-summary">Multi-Point Constraints (MPC / m-set) [${(c.mpcs || []).length}]</summary>
        <div class="cfg-body">
          <div style="font-size:10.5px;color:#94a3b8">
            Linear equation Σ cᵢ uᵢ = 0. First term is eliminated (<strong>m-set</strong>) and cannot overlap with SPC/OMIT/SUPORT. Use GID <code>-1</code> for the End Grid.
          </div>
          <div id="mpc-list"></div>
          <button type="button" class="btn-secondary" id="btn-add-mpc">+ Add MPC Equation (u_xEnd + u_x1 = 0)</button>
        </div>
      </details>

      <!-- EIGRL & PARAM -->
      <details class="cfg-section" open>
        <summary>EIGRL &amp; NASTRAN PARAMs</summary>
        <div class="cfg-body">
          <div class="field-grid-3">
            <div class="field"><label>EIGRL V1 (Hz)</label>${numInput("cfg-v1", c.eigrl.v1 ?? "", "any", 'placeholder="auto"')}</div>
            <div class="field"><label>EIGRL V2 (Hz)</label>${numInput("cfg-v2", c.eigrl.v2 ?? "", "any", 'placeholder="auto"')}</div>
            <div class="field"><label>EIGRL ND</label>${numInput("cfg-nd", c.eigrl.nd ?? "", "1", 'placeholder="all" min="1"')}</div>
          </div>
          <div class="field-grid">
            <div class="field">
              <label>EIGRL NORM</label>
              <select id="cfg-norm">
                <option value="MASS" ${c.eigrl.norm === "MASS" ? "selected" : ""}>MASS (φᵀMφ = 1)</option>
                <option value="MAX" ${c.eigrl.norm === "MAX" ? "selected" : ""}>MAX (‖φ‖∞ = 1)</option>
              </select>
            </div>
            <div class="field">
              <label>PARAM,COUPMASS</label>
              <select id="cfg-coupmass">
                <option value="-1" ${c.params.coupmass < 0 ? "selected" : ""}>-1 (Lumped)</option>
                <option value="1" ${c.params.coupmass > 0 ? "selected" : ""}>+1 (Consistent)</option>
              </select>
            </div>
          </div>
          <div class="field-grid-3">
            <div class="field"><label>WTMASS</label>${numInput("cfg-wtmass", c.params.wtmass, "0.1")}</div>
            <div class="field"><label>EPZERO</label>${numInput("cfg-epzero", c.params.epzero)}</div>
            <div class="field"><label>GRDPNT</label>${numInput("cfg-grdpnt", c.params.grdpnt, "1", 'min="0"')}</div>
          </div>
          <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:#cbd5e1">
            <input type="checkbox" id="cfg-autospc" ${c.params.autospc ? "checked" : ""} />
            PARAM,AUTOSPC,YES (Auto-constrain GPSP singularities)
          </label>
        </div>
      </details>
    `;

    this._bindEvents();
    this._renderMpcList();
  }

  _bindEvents() {
    // Toggle rect/custom section inputs
    const secMode = this.container.querySelector("#cfg-sec-mode");
    secMode.addEventListener("change", () => {
      const isRect = secMode.value === "rect";
      this.container.querySelector("#sec-rect-box").style.display = isRect ? "" : "none";
      this.container.querySelector("#sec-custom-box").style.display = isRect ? "none" : "";
    });

    // DOF chip visual toggle
    this.container.querySelectorAll(".dof-chip input").forEach((chk) => {
      chk.addEventListener("change", () => {
        const lbl = chk.closest(".dof-chip");
        lbl.classList.toggle(lbl.dataset.chipClass, chk.checked);
      });
    });

    // Quick SPC buttons
    const setSpcRow = (prefix, comps) => {
      const s = new Set(comps);
      this.container.querySelectorAll(`input[data-dof-prefix="${prefix}"]`).forEach((chk) => {
        const on = s.has(Number(chk.dataset.comp));
        chk.checked = on;
        const lbl = chk.closest(".dof-chip");
        lbl.classList.toggle(lbl.dataset.chipClass, on);
      });
    };
    this.container.querySelector("#q-free").onclick = () => {
      setSpcRow("spc-start", []);
      setSpcRow("spc-end", []);
    };
    this.container.querySelector("#q-cant").onclick = () => {
      setSpcRow("spc-start", [1, 2, 3, 4, 5, 6]);
      setSpcRow("spc-end", []);
      setSpcRow("sup-start", []);
    };
    this.container.querySelector("#q-pin").onclick = () => {
      setSpcRow("spc-start", [1, 2, 3, 4]);
      setSpcRow("spc-end", [2, 3]);
      setSpcRow("sup-start", []);
    };
    this.container.querySelector("#q-planar").onclick = () => {
      setSpcRow("spc-start", [3, 4, 5]);
      setSpcRow("spc-end", [3, 4, 5]);
    };

    // Add MPC button
    this.container.querySelector("#btn-add-mpc").onclick = () => {
      this.config.mpcs = this.config.mpcs || [];
      this.config.mpcs.push({
        terms: [
          { gid: -1, comp: 1, coeff: 1.0 },
          { gid: 1, comp: 1, coeff: 1.0 },
        ],
      });
      this._renderMpcList();
    };
  }

  _renderMpcList() {
    const host = this.container.querySelector("#mpc-list");
    const summaryEl = this.container.querySelector("#cfg-mpc-summary");
    const mpcs = this.config.mpcs || [];
    if (summaryEl) {
      summaryEl.textContent = `Multi-Point Constraints (MPC / m-set) [${mpcs.length}]`;
    }
    if (!mpcs.length) {
      host.innerHTML = `<div style="font-size:11px;color:#64748b">No active MPC equations.</div>`;
      return;
    }
    host.innerHTML = "";
    mpcs.forEach((eq, eqIdx) => {
      const card = document.createElement("div");
      card.className = "mpc-eq-card";
      const fmtTerm = (t) => `${t.coeff}·u(${t.gid === -1 ? "End" : "G" + t.gid}:${COMP_LABELS[t.comp - 1]})`;
      const depTerm = eq.terms[0];
      const eqSummary = eq.terms.map(fmtTerm).join(" + ") + " = 0";

      const header = document.createElement("div");
      header.style.display = "flex";
      header.style.justifyContent = "space-between";
      header.style.alignItems = "center";
      header.innerHTML = `<span style="font-size:11px;font-weight:700;color:#d8b4fe">MPC #${eqIdx + 1} · m-set: ${depTerm.gid === -1 ? "End" : "G" + depTerm.gid}:${COMP_LABELS[depTerm.comp - 1]}</span>`;
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-secondary";
      delBtn.textContent = "Remove";
      delBtn.onclick = () => {
        this.config.mpcs.splice(eqIdx, 1);
        this._renderMpcList();
      };
      header.appendChild(delBtn);
      card.appendChild(header);

      const eqLine = document.createElement("div");
      eqLine.style.fontFamily = "var(--mono)";
      eqLine.style.fontSize = "10.5px";
      eqLine.style.color = "#e9d5ff";
      eqLine.textContent = eqSummary;
      card.appendChild(eqLine);

      eq.terms.forEach((t, tIdx) => {
        const row = document.createElement("div");
        row.className = "mpc-term-row";
        row.innerHTML = `
          <input type="number" class="mpc-gid" value="${t.gid}" title="Grid ID (-1 = End Grid)" />
          <select class="mpc-comp">
            ${COMP_LABELS.map((n, i) => `<option value="${i + 1}" ${t.comp === i + 1 ? "selected" : ""}>${n}</option>`).join("")}
          </select>
          <input type="number" class="mpc-coeff" value="${t.coeff}" step="any" title="Coefficient" />
          <span style="font-size:10px;color:#64748b">${tIdx === 0 ? "m" : "n"}</span>
        `;
        row.querySelector(".mpc-gid").onchange = (e) => {
          t.gid = Number(e.target.value);
          this._renderMpcList();
        };
        row.querySelector(".mpc-comp").onchange = (e) => {
          t.comp = Number(e.target.value);
          this._renderMpcList();
        };
        row.querySelector(".mpc-coeff").onchange = (e) => {
          t.coeff = Number(e.target.value);
          this._renderMpcList();
        };
        card.appendChild(row);
      });
      host.appendChild(card);
    });
  }

  readConfig() {
    const val = (id) => Number(this.container.querySelector(`#${id}`).value);
    const optNum = (id) => {
      const s = this.container.querySelector(`#${id}`).value.trim();
      return s === "" ? null : Number(s);
    };
    const readDofs = (prefix) =>
      Array.from(this.container.querySelectorAll(`input[data-dof-prefix="${prefix}"]:checked`)).map((el) =>
        Number(el.dataset.comp)
      );

    const spcs = [];
    const s1 = readDofs("spc-start");
    const s2 = readDofs("spc-end");
    if (s1.length) spcs.push({ gid: 1, comps: s1 });
    if (s2.length) spcs.push({ gid: -1, comps: s2 });

    const omits = [];
    const o1 = readDofs("omit-start");
    const o2 = readDofs("omit-end");
    if (o1.length) omits.push({ gid: 1, comps: o1 });
    if (o2.length) omits.push({ gid: -1, comps: o2 });

    const suports = [];
    const r1 = readDofs("sup-start");
    if (r1.length) suports.push({ gid: 1, comps: r1 });

    return {
      title: this.config.title || "Interactive SOL 103 Beam Model",
      length: val("cfg-length"),
      num_elements: Math.max(1, Math.min(40, Math.round(val("cfg-nelem")))),
      section_mode: this.container.querySelector("#cfg-sec-mode").value,
      width_b: val("cfg-b"),
      height_h: val("cfg-h"),
      A: val("cfg-A"),
      Iz: val("cfg-Iz"),
      Iy: val("cfg-Iy"),
      J: val("cfg-J"),
      orientation: [val("cfg-vx"), val("cfg-vy"), val("cfg-vz")],
      material: {
        E: val("cfg-E"),
        nu: val("cfg-nu"),
        rho: val("cfg-rho"),
      },
      mass_start: {
        m: val("cfg-m1"),
        offset: [val("cfg-ox1"), val("cfg-oy1"), val("cfg-oz1")],
        Ixx: val("cfg-ixx1"),
        Iyy: val("cfg-iyy1"),
        Izz: val("cfg-izz1"),
        Iyx: 0.0,
        Izx: 0.0,
        Izy: 0.0,
      },
      mass_end: {
        m: val("cfg-m2"),
        offset: [val("cfg-ox2"), val("cfg-oy2"), val("cfg-oz2")],
        Ixx: val("cfg-ixx2"),
        Iyy: val("cfg-iyy2"),
        Izz: val("cfg-izz2"),
        Iyx: 0.0,
        Izx: 0.0,
        Izy: 0.0,
      },
      spcs,
      mpcs: this.config.mpcs || [],
      omits,
      omit_interior_rotations: this.container.querySelector("#cfg-omit-int").checked,
      suports,
      eigrl: {
        v1: optNum("cfg-v1"),
        v2: optNum("cfg-v2"),
        nd: optNum("cfg-nd") !== null ? Math.round(optNum("cfg-nd")) : null,
        norm: this.container.querySelector("#cfg-norm").value,
      },
      params: {
        coupmass: Number(this.container.querySelector("#cfg-coupmass").value),
        wtmass: val("cfg-wtmass"),
        autospc: this.container.querySelector("#cfg-autospc").checked,
        epzero: val("cfg-epzero"),
        grdpnt: Math.max(0, Math.round(val("cfg-grdpnt"))),
      },
    };
  }
}
