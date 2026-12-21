/**
 * Large-Matrix-Aware Inspector Component
 * ======================================
 * Supports both:
 *   1. Sparsity / Signed-Log-Magnitude HTML5 Canvas Heatmap (effortlessly renders
 *      hundreds of DOFs with live hover crosshair & click-to-jump into table)
 *   2. Paginated / Windowed Numeric Table (fetches only a slice from FastAPI so
 *      even 300x300+ matrices never freeze the browser DOM)
 *
 * Every matrix header carries its Step number, DMAP module, DOF-set badges
 * (row_set × col_set), shape/sparsity stats, and an interactive (i) info bubble.
 */

import { createInfoButton, createSetBadge } from "./infoBubble.js";

function formatSci(val) {
  if (Math.abs(val) < 1e-13) return "0";
  if (Math.abs(val) >= 1e-3 && Math.abs(val) < 1e4) {
    return Number(val.toPrecision(4)).toString();
  }
  return val.toExponential(2);
}

function signedLogColor(val, maxAbs) {
  if (maxAbs <= 0 || Math.abs(val) <= 1e-13 * maxAbs) {
    return [14, 21, 35]; // Dark slate zero background
  }
  // Log intensity in [0.18, 1.0] so small nonzeros remain visibly distinct from exact zero
  const ratio = Math.abs(val) / maxAbs;
  const logMag = Math.max(0.18, Math.min(1.0, 1.0 + Math.log10(ratio + 1e-14) / 7.5));
  if (val > 0) {
    // Positive: warm coral -> bright red
    return [
      Math.round(55 + 190 * logMag),
      Math.round(28 + 52 * (1 - logMag)),
      Math.round(38 + 30 * (1 - logMag)),
    ];
  }
  // Negative: cool indigo -> bright blue
  return [
    Math.round(28 + 35 * (1 - logMag)),
    Math.round(62 + 88 * logMag),
    Math.round(95 + 155 * logMag),
  ];
}

export function createMatrixCard(runId, meta) {
  const card = document.createElement("div");
  card.className = "matrix-card";

  const [rows, cols] = meta.shape;
  const isLarge = rows > 14 || cols > 14;
  let currentView = isLarge ? "heatmap" : "table";
  let pageR0 = 0;
  let pageC0 = 0;
  const pageSize = 14;
  let heatmapData = null;
  let sliceData = null;

  // --- HEADER ---
  const header = document.createElement("div");
  header.className = "matrix-header";

  const titleArea = document.createElement("div");
  titleArea.className = "matrix-title-area";

  const stepBadge = document.createElement("span");
  stepBadge.className = "step-tag";
  stepBadge.textContent = `STEP ${meta.step}`;
  titleArea.appendChild(stepBadge);

  const nameSpan = document.createElement("span");
  nameSpan.className = "matrix-name";
  nameSpan.textContent = meta.name;
  titleArea.appendChild(nameSpan);

  // Info bubble right next to matrix name!
  titleArea.appendChild(
    createInfoButton({
      title: `${meta.name}  (Step ${meta.step} · ${meta.module})`,
      setName: `${meta.row_set} × ${meta.col_set}`,
      description: meta.description,
      formula: meta.formula,
    })
  );

  titleArea.appendChild(createSetBadge(meta.row_set));
  const xSpan = document.createElement("span");
  xSpan.style.color = "#64748b";
  xSpan.textContent = "×";
  titleArea.appendChild(xSpan);
  titleArea.appendChild(createSetBadge(meta.col_set));

  const rightArea = document.createElement("div");
  rightArea.style.display = "flex";
  rightArea.style.alignItems = "center";
  rightArea.style.gap = "10px";
  rightArea.style.flexWrap = "wrap";

  const stats = document.createElement("div");
  stats.className = "matrix-stats";
  stats.innerHTML =
    `<span>${rows}×${cols}</span>` +
    `<span>nnz=${meta.nnz} (${meta.sparsity_pct}% zero)</span>` +
    `<span>‖·‖_F=${meta.frob_norm.toExponential(2)}</span>` +
    (meta.is_symmetric ? `<span style="color:#34d399">SYM</span>` : "");

  const viewTabs = document.createElement("div");
  viewTabs.className = "matrix-view-tabs";

  const btnHeatmap = document.createElement("button");
  btnHeatmap.className = `mview-btn ${currentView === "heatmap" ? "active" : ""}`;
  btnHeatmap.textContent = "Heatmap / Sparsity";

  const btnTable = document.createElement("button");
  btnTable.className = `mview-btn ${currentView === "table" ? "active" : ""}`;
  btnTable.textContent = "Numeric Table";

  viewTabs.appendChild(btnHeatmap);
  viewTabs.appendChild(btnTable);
  rightArea.appendChild(stats);
  rightArea.appendChild(viewTabs);

  header.appendChild(titleArea);
  header.appendChild(rightArea);
  card.appendChild(header);

  // --- BODY ---
  const body = document.createElement("div");
  body.className = "matrix-body";
  card.appendChild(body);

  if (rows === 0 || cols === 0) {
    body.innerHTML = `<div style="color:#94a3b8;font-size:12px">Empty matrix (${rows}×${cols}) — this set is inactive for the current configuration.</div>`;
    return card;
  }

  function renderFetchError(status, detail) {
    const expiredHint = status === 404
      ? " This run expired from the server cache — click ▶ Run SOL 103 to refresh."
      : "";
    body.innerHTML = "";
    const msg = document.createElement("div");
    msg.style.cssText = "color:#fbbf24;font-size:12px;padding:6px 2px";
    msg.textContent = `Matrix unavailable (HTTP ${status}: ${detail}).${expiredHint}`;
    body.appendChild(msg);
  }

  async function renderHeatmap() {
    body.innerHTML = `<div style="color:#94a3b8;font-size:11.5px">Loading heatmap...</div>`;
    if (!heatmapData) {
      const resp = await fetch(`/api/runs/${runId}/matrix/${meta.id}/heatmap?max_dim=140`);
      const payload = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        renderFetchError(resp.status, payload.detail || resp.statusText || "Request failed");
        return;
      }
      heatmapData = payload;
    }
    const { grid_rows: gr, grid_cols: gc, values, downsampled, row_labels, col_labels, row_edges, col_edges } = heatmapData;

    const wrap = document.createElement("div");
    wrap.className = "heatmap-wrap";

    const maxCanvasPx = 300;
    const cellPx = Math.max(2, Math.min(20, Math.floor(maxCanvasPx / Math.max(gr, gc))));
    const cw = Math.max(gc * cellPx, 60);
    const ch = Math.max(gr * cellPx, 60);

    const canvas = document.createElement("canvas");
    canvas.className = "heatmap-canvas";
    canvas.width = gc * cellPx;
    canvas.height = gr * cellPx;
    canvas.style.width = `${cw}px`;
    canvas.style.height = `${ch}px`;

    const ctx = canvas.getContext("2d");
    const maxAbs = meta.max_abs;
    for (let i = 0; i < gr; i++) {
      for (let j = 0; j < gc; j++) {
        const [r, g, b] = signedLogColor(values[i][j], maxAbs);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(j * cellPx, i * cellPx, cellPx, cellPx);
      }
    }

    const side = document.createElement("div");
    side.className = "heatmap-side";

    const hoverBox = document.createElement("div");
    hoverBox.className = "heatmap-hover-box";
    hoverBox.innerHTML =
      `<div style="color:#94a3b8">Hover cells to inspect values</div>` +
      `<div style="color:#64748b">Click any cell to jump to that slice in the Numeric Table</div>` +
      (downsampled ? `<div style="color:#fbbf24;margin-top:4px">Large matrix (${rows}×${cols}) downsampled to ${gr}×${gc} (peak-magnitude preserving)</div>` : "");

    const legendWrap = document.createElement("div");
    legendWrap.innerHTML =
      `<div class="colorbar-bar"></div>` +
      `<div class="colorbar-labels"><span>-${formatSci(maxAbs)}</span><span>0 (sparse)</span><span>+${formatSci(maxAbs)}</span></div>`;

    side.appendChild(hoverBox);
    side.appendChild(legendWrap);
    wrap.appendChild(canvas);
    wrap.appendChild(side);

    canvas.addEventListener("mousemove", (e) => {
      const rect = canvas.getBoundingClientRect();
      const bj = Math.min(gc - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * gc)));
      const bi = Math.min(gr - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * gr)));
      const v = values[bi][bj];
      if (!downsampled) {
        hoverBox.innerHTML =
          `<div><strong>Row [${bi}]:</strong> ${row_labels[bi]}</div>` +
          `<div><strong>Col [${bj}]:</strong> ${col_labels[bj]}</div>` +
          `<div><strong>Value:</strong> <span style="color:#7dd3fc">${v.toExponential(6)}</span></div>`;
      } else {
        const rA = row_edges[bi], rB = Math.max(row_edges[bi + 1] - 1, rA);
        const cA = col_edges[bj], cB = Math.max(col_edges[bj + 1] - 1, cA);
        hoverBox.innerHTML =
          `<div><strong>Rows:</strong> ${rA}..${rB} &nbsp;|&nbsp; <strong>Cols:</strong> ${cA}..${cB}</div>` +
          `<div><strong>Peak Entry:</strong> <span style="color:#7dd3fc">${v.toExponential(6)}</span></div>` +
          `<div style="color:#94a3b8">Click to open exact numeric slice</div>`;
      }
    });

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const bj = Math.min(gc - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * gc)));
      const bi = Math.min(gr - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * gr)));
      pageR0 = downsampled ? row_edges[bi] : Math.floor(bi / pageSize) * pageSize;
      pageC0 = downsampled ? col_edges[bj] : Math.floor(bj / pageSize) * pageSize;
      switchView("table");
    });

    body.innerHTML = "";
    body.appendChild(wrap);
  }

  async function renderTable() {
    body.innerHTML = `<div style="color:#94a3b8;font-size:11.5px">Loading slice...</div>`;
    const r1 = Math.min(rows, pageR0 + pageSize);
    const c1 = Math.min(cols, pageC0 + pageSize);
    const resp = await fetch(`/api/runs/${runId}/matrix/${meta.id}/slice?r0=${pageR0}&r1=${r1}&c0=${pageC0}&c1=${c1}`);
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      renderFetchError(resp.status, payload.detail || resp.statusText || "Request failed");
      return;
    }
    sliceData = payload;

    const controls = document.createElement("div");
    controls.className = "slice-controls";
    if (rows > pageSize || cols > pageSize) {
      controls.innerHTML =
        `<span>Rows <strong>${sliceData.r0}–${sliceData.r1 - 1}</strong> of ${rows}</span>` +
        `<button class="btn-secondary" data-act="r-prev">↑ Prev</button>` +
        `<button class="btn-secondary" data-act="r-next">↓ Next</button>` +
        `<span style="margin-left:8px">Cols <strong>${sliceData.c0}–${sliceData.c1 - 1}</strong> of ${cols}</span>` +
        `<button class="btn-secondary" data-act="c-prev">← Prev</button>` +
        `<button class="btn-secondary" data-act="c-next">→ Next</button>` +
        `<button class="btn-secondary" data-act="diag" style="margin-left:auto">Reset [0,0]</button>`;

      controls.querySelector('[data-act="r-prev"]').onclick = () => {
        pageR0 = Math.max(0, pageR0 - pageSize);
        renderTable();
      };
      controls.querySelector('[data-act="r-next"]').onclick = () => {
        if (pageR0 + pageSize < rows) {
          pageR0 += pageSize;
          renderTable();
        }
      };
      controls.querySelector('[data-act="c-prev"]').onclick = () => {
        pageC0 = Math.max(0, pageC0 - pageSize);
        renderTable();
      };
      controls.querySelector('[data-act="c-next"]').onclick = () => {
        if (pageC0 + pageSize < cols) {
          pageC0 += pageSize;
          renderTable();
        }
      };
      controls.querySelector('[data-act="diag"]').onclick = () => {
        pageR0 = 0;
        pageC0 = 0;
        renderTable();
      };
    }

    const scroll = document.createElement("div");
    scroll.className = "matrix-table-scroll";
    const tbl = document.createElement("table");
    tbl.className = "num-table";

    const thead = document.createElement("thead");
    const trH = document.createElement("tr");
    const corner = document.createElement("th");
    corner.className = "row-hdr";
    corner.textContent = "DOF";
    trH.appendChild(corner);
    sliceData.col_labels.forEach((lbl) => {
      const th = document.createElement("th");
      th.textContent = lbl;
      trH.appendChild(th);
    });
    thead.appendChild(trH);
    tbl.appendChild(thead);

    const tbody = document.createElement("tbody");
    const tol = Math.max(1e-12 * meta.max_abs, 1e-14);
    sliceData.values.forEach((rowVals, i) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.className = "row-hdr";
      th.textContent = sliceData.row_labels[i];
      tr.appendChild(th);
      rowVals.forEach((val) => {
        const td = document.createElement("td");
        td.textContent = formatSci(val);
        td.title = val.toExponential(8);
        if (Math.abs(val) <= tol) td.className = "zero-cell";
        else if (val > 0) td.className = "pos-cell";
        else td.className = "neg-cell";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    scroll.appendChild(tbl);

    body.innerHTML = "";
    if (controls.childNodes.length) body.appendChild(controls);
    body.appendChild(scroll);
  }

  function switchView(view) {
    currentView = view;
    btnHeatmap.classList.toggle("active", view === "heatmap");
    btnTable.classList.toggle("active", view === "table");
    if (view === "heatmap") renderHeatmap();
    else renderTable();
  }

  btnHeatmap.addEventListener("click", () => switchView("heatmap"));
  btnTable.addEventListener("click", () => switchView("table"));

  // Initial render
  switchView(currentView);
  return card;
}
