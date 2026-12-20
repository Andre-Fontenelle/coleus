/**
 * 12-Step NASTRAN SOL 103 Pipeline Navigator & Step Detail Inspector
 * ==================================================================
 * Clearly attributes every intermediate matrix, table, and metric to its
 * SOL 103 step number, DMAP module(s), and NASTRAN DOF set(s), with an
 * interactive (i) info bubble next to every single displayed item.
 */

import { createInfoButton, createSetBadge } from "./infoBubble.js";
import { createMatrixCard } from "./matrixInspector.js";

const SHORT_NAMES = {
  1: "IFP / GP4",
  2: "EMG",
  3: "EMA / GPWG",
  4: "MCE1–2",
  5: "GPSP / SCE1",
  6: "SMP1–2",
  7: "RBMG1–4",
  8: "READ / Lanczos",
  9: "MODERS",
  10: "SDR1",
  11: "SDR2 / MEFF",
  12: "OFP",
};

const SET_DESCRIPTIONS = {
  g: { title: "g-set (Global Structural Set)", desc: "All structural grid-point DOFs (6 per GRID) in the global displacement coordinate system prior to any constraint reduction." },
  m: { title: "m-set (MPC Dependent Set)", desc: "Dependent DOFs eliminated in Step 4 (MCE1/MCE2) by linear Multi-Point Constraint equations u_m = G_m u_n." },
  n: { title: "n-set (Independent Set)", desc: "DOFs remaining after MPC elimination (n = g − m). Matrices KNN and MNN live in this set." },
  s: { title: "s-set (Single-Point Constrained Set)", desc: "DOFs restrained to zero displacement (u_s = 0) by user SPC/SPC1/PS cards and GPSP AUTOSPC singularities in Step 5 (SCE1)." },
  f: { title: "f-set (Free Structural Set)", desc: "Unconstrained free DOFs remaining after SPC removal (f = n − s). Matrices KFF and MFF live here." },
  o: { title: "o-set (Omitted / Guyan Set)", desc: "DOFs statically condensed out in Step 6 (SMP1/SMP2) via Guyan reduction u_o = G_o u_a (exact when massless)." },
  a: { title: "a-set (Analysis Set)", desc: "Active master DOFs retained for eigenvalue extraction in Step 8 (READ) after Guyan reduction (a = f − o). Matrices KAA and MAA live here." },
  r: { title: "r-set (SUPORT Reference Set)", desc: "Reference support DOFs defining statically determinate rigid-body constraints for Step 7 (RBMG1–RBMG4) grounding verification." },
  l: { title: "l-set (Leftover Elastic Set)", desc: "Elastic DOFs remaining after extracting the SUPORT r-set (l = a − r). If no SUPORT is specified, l = a." },
  h: { title: "h-set (Modal Coordinate Set)", desc: "Generalized modal coordinates corresponding to the extracted normal modes (MHH and KHH live in h-set × h-set)." },
};

export class StepExplorer {
  constructor(navEl, funnelEl, detailEl, onStepChange) {
    this.navEl = navEl;
    this.funnelEl = funnelEl;
    this.detailEl = detailEl;
    this.onStepChange = onStepChange;
    this.currentStep = 1;
    this.data = null;
  }

  setRunData(payload) {
    this.data = payload;
    this._renderNav();
    this._renderFunnel();
    this.selectStep(this.currentStep, false);
  }

  selectStep(stepNo, notify = true) {
    if (!this.data) return;
    this.currentStep = stepNo;
    this.navEl.querySelectorAll(".step-pill").forEach((pill) => {
      pill.classList.toggle("active", Number(pill.dataset.step) === stepNo);
    });
    const stepObj = this.data.steps.find((s) => s.step === stepNo);
    if (stepObj) this._renderStepDetail(stepObj);
    if (notify && this.onStepChange) this.onStepChange(stepNo);
  }

  _renderNav() {
    this.navEl.innerHTML = "";
    this.data.steps.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `step-pill ${s.step === this.currentStep ? "active" : ""}`;
      btn.dataset.step = String(s.step);
      btn.innerHTML = `<span class="step-num">${s.step}</span><span>${SHORT_NAMES[s.step] || s.title}</span>`;
      btn.onclick = () => this.selectStep(s.step);
      this.navEl.appendChild(btn);
    });
  }

  _renderFunnel() {
    const f = this.data.dof_flow;
    this.funnelEl.innerHTML = `<span style="font-weight:600;color:#cbd5e1">DOF Set Flow:</span>`;

    const addNode = (setKey, count, subText = "") => {
      const wrap = document.createElement("span");
      wrap.style.display = "inline-flex";
      wrap.style.alignItems = "center";
      wrap.style.gap = "3px";
      const badge = createSetBadge(`${setKey}-set = ${count}${subText}`);
      wrap.appendChild(badge);
      const info = SET_DESCRIPTIONS[setKey];
      wrap.appendChild(createInfoButton({ title: info.title, setName: `${setKey}-set`, description: info.desc }));
      this.funnelEl.appendChild(wrap);
    };

    const addArrow = (txt) => {
      const a = document.createElement("span");
      a.className = "funnel-arrow";
      a.textContent = txt;
      this.funnelEl.appendChild(a);
    };

    addNode("g", f.g);
    addArrow(`─[-m:${f.m}]→`);
    addNode("n", f.n);
    addArrow(`─[-s:${f.s}]→`);
    addNode("f", f.f);
    addArrow(`─[-o:${f.o}]→`);
    addNode("a", f.a);
    addArrow(`─[r:${f.r}]→`);
    addNode("l", f.l);
    addArrow("═[READ]⇒");
    addNode("h", f.h, " modes");
  }

  _renderStepDetail(step) {
    this.detailEl.innerHTML = "";

    // --- HERO HEADER ---
    const hero = document.createElement("div");
    hero.className = "step-hero";

    const top = document.createElement("div");
    top.className = "step-hero-top";

    const titleGroup = document.createElement("div");
    titleGroup.className = "step-title-group";
    titleGroup.innerHTML = `<span class="step-tag">STEP ${step.step} OF 12</span><h3 style="font-size:15px">${step.title}</h3>`;

    const badgeGroup = document.createElement("div");
    badgeGroup.style.display = "flex";
    badgeGroup.style.gap = "5px";
    badgeGroup.style.flexWrap = "wrap";
    step.modules.forEach((mod) => {
      const chip = document.createElement("span");
      chip.className = "module-chip";
      chip.textContent = mod;
      badgeGroup.appendChild(chip);
    });
    step.sets.forEach((st) => badgeGroup.appendChild(createSetBadge(st)));

    top.appendChild(titleGroup);
    top.appendChild(badgeGroup);
    hero.appendChild(top);

    const descP = document.createElement("p");
    descP.style.color = "#cbd5e1";
    descP.style.fontSize = "12.5px";
    descP.textContent = step.summary;
    hero.appendChild(descP);

    if (step.equation) {
      const eqDiv = document.createElement("div");
      eqDiv.className = "step-eq";
      eqDiv.textContent = step.equation;
      hero.appendChild(eqDiv);
    }

    // Prev / Next step buttons inside hero
    const navRow = document.createElement("div");
    navRow.style.display = "flex";
    navRow.style.justifyContent = "space-between";
    navRow.style.marginTop = "8px";
    const btnPrev = document.createElement("button");
    btnPrev.className = "btn-secondary";
    btnPrev.textContent = "← Previous Step";
    btnPrev.disabled = step.step === 1;
    btnPrev.onclick = () => this.selectStep(step.step - 1);

    const btnNext = document.createElement("button");
    btnNext.className = "btn-secondary";
    btnNext.textContent = "Next Step →";
    btnNext.disabled = step.step === 12;
    btnNext.onclick = () => this.selectStep(step.step + 1);

    navRow.appendChild(btnPrev);
    navRow.appendChild(btnNext);
    hero.appendChild(navRow);
    this.detailEl.appendChild(hero);

    // --- SCALAR / INTERMEDIATE METRICS WITH INFO BUBBLES ---
    if (step.metrics && step.metrics.length > 0) {
      const mGrid = document.createElement("div");
      mGrid.className = "metrics-grid";
      step.metrics.forEach((m) => {
        const card = document.createElement("div");
        card.className = "metric-card";

        const topRow = document.createElement("div");
        topRow.className = "metric-top";

        const lblWrap = document.createElement("div");
        lblWrap.className = "metric-label";
        const lblText = document.createElement("span");
        lblText.textContent = m.label;
        lblWrap.appendChild(lblText);
        lblWrap.appendChild(
          createInfoButton({
            title: `${m.label} (Step ${step.step})`,
            setName: m.set_name,
            description: m.info,
          })
        );

        topRow.appendChild(lblWrap);
        topRow.appendChild(createSetBadge(m.set_name));

        const valDiv = document.createElement("div");
        valDiv.className = "metric-val";
        valDiv.textContent = m.unit ? `${m.value} ${m.unit}` : String(m.value);

        card.appendChild(topRow);
        card.appendChild(valDiv);
        mGrid.appendChild(card);
      });
      this.detailEl.appendChild(mGrid);
    }

    // --- EXTRA TABLE (Step 1 USET DOF Classification) ---
    if (step.extra_table) {
      const et = step.extra_table;
      const box = document.createElement("div");
      box.className = "matrix-card";
      box.style.marginBottom = "12px";

      const hdr = document.createElement("div");
      hdr.className = "matrix-header";
      const tArea = document.createElement("div");
      tArea.className = "matrix-title-area";
      tArea.innerHTML = `<span class="step-tag">STEP ${step.step}</span><span class="matrix-name">${et.title}</span>`;
      tArea.appendChild(createInfoButton({ title: et.title, setName: et.set_name, description: et.info }));
      tArea.appendChild(createSetBadge(et.set_name));
      hdr.appendChild(tArea);
      if (et.truncated) {
        const note = document.createElement("span");
        note.style.fontSize = "11px";
        note.style.color = "#fbbf24";
        note.textContent = `Showing first ${et.rows.length} of ${et.total_rows} DOFs`;
        hdr.appendChild(note);
      }
      box.appendChild(hdr);

      const body = document.createElement("div");
      body.className = "matrix-body";
      const chipGrid = document.createElement("div");
      chipGrid.style.display = "flex";
      chipGrid.style.flexWrap = "wrap";
      chipGrid.style.gap = "5px";
      et.rows.forEach((r) => {
        const pill = document.createElement("span");
        pill.style.display = "inline-flex";
        pill.style.alignItems = "center";
        pill.style.gap = "4px";
        pill.style.background = "#0e1523";
        pill.style.border = "1px solid #26344d";
        pill.style.borderRadius = "4px";
        pill.style.padding = "2px 6px";
        pill.style.fontFamily = "var(--mono)";
        pill.style.fontSize = "10.5px";
        pill.innerHTML = `<span style="color:#64748b">[${r.index}]</span><span>${r.dof}</span>`;
        pill.appendChild(createSetBadge(r.leaf_set));
        chipGrid.appendChild(pill);
      });
      body.appendChild(chipGrid);
      box.appendChild(body);
      this.detailEl.appendChild(box);
    }

    // --- INTERMEDIATE MATRICES ---
    if (step.matrices && step.matrices.length > 0) {
      const mList = document.createElement("div");
      mList.className = "matrices-list";
      step.matrices.forEach((meta) => {
        mList.appendChild(createMatrixCard(this.data.run_id, meta));
      });
      this.detailEl.appendChild(mList);
    }

    // --- STEP 12 .f06 PREVIEW ---
    if (step.f06_text) {
      const f06Card = document.createElement("div");
      f06Card.className = "matrix-card";
      const hdr = document.createElement("div");
      hdr.className = "matrix-header";
      const tArea = document.createElement("div");
      tArea.className = "matrix-title-area";
      tArea.innerHTML = `<span class="step-tag">STEP 12</span><span class="matrix-name">NASTRAN .f06 Output Report (GPWG, LAMA, OUGV1)</span>`;
      tArea.appendChild(
        createInfoButton({
          title: "NASTRAN .f06 Output File (OFP)",
          setName: "h-set / g-set",
          description: "Formatted text summary produced by NASTRAN's Output File Processor (OFP), containing the Grid Point Weight Generator, Real Eigenvalues (LAMA), and Real Eigenvectors (OUGV1).",
        })
      );
      hdr.appendChild(tArea);
      f06Card.appendChild(hdr);

      const body = document.createElement("div");
      body.className = "matrix-body";
      const pre = document.createElement("pre");
      pre.className = "f06-pre";
      pre.textContent = step.f06_text;
      body.appendChild(pre);
      f06Card.appendChild(body);
      this.detailEl.appendChild(f06Card);
    }
  }
}
