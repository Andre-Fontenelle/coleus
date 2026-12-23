// Panel for a sweep over E and G of one material: how every mode moves, and what is known about it.
// A mode is followed by its shape. What belongs together was decided by `track_modes` in Rust.

import { RAMPS } from "./scene.js";

const NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attributes = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const el = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};
const short = (v) => Number(v.toPrecision(4)).toString();
/** A fraction as a percentage with two digits; errors below one in a million are only round-off. */
const percent = (v) => (Math.abs(v) >= 0.0995 ? `${Math.round(100 * v)} %` : Math.abs(v) < 1e-6 ? "0 %" : `${Number((100 * v).toPrecision(2))} %`);
const times = (v) => `×${Number(v.toPrecision(3))}`;
/** Shapes less alike than this from one point to the next are drawn as a dashed line. */
const WEAK = 0.7;

const rampColor = (t) => {
  const i = 4 * Math.round(255 * Math.min(1, Math.max(0, t)));
  return `rgb(${RAMPS.sequential.slice(i, i + 3).join(",")})`;
};

/** Round values between `lo` and `hi` for a logarithmic axis. */
function logTicks(lo, hi) {
  const all = [];
  for (let d = Math.floor(Math.log10(lo)); d <= Math.log10(hi); d++) for (const m of [1, 2, 5]) all.push(m * 10 ** d);
  const inside = all.filter((v) => v >= lo * 0.999 && v <= hi * 1.001).map((v) => Number(v.toPrecision(1)));
  return inside.length > 1 ? inside : [lo, hi];
}

export class SweepPanel {
  /** `goTo(point, mode)` is called to show another mode shape; the app answers with `update`. */
  constructor(root, info, goTo) {
    this.root = root;
    this.goTo = goTo;
    this.scales = info.sweep.scales;
    this.points = info.sweep.points.map((p, i) => ({ ...p, frequencies: info.subcases[i].frequencies, rigid: info.subcases[i].rigid }));
    this.n = this.scales.length;
    this.axis = "e";
    this.side = "frequency";
    this.hover = null;
    const one = this.scales.reduce((a, s, i) => (Math.abs(Math.log(s)) < Math.abs(Math.log(this.scales[a])) ? i : a), 0);
    this.nominal = one * this.n + one;
    this.point = this.nominal;
    this.mode = 0;
    this.nameTracks();
    this.wanted = this.points[this.point].track[0];
    this.build(info.sweep);
    root.hidden = false;
    new ResizeObserver(() => this.draw()).observe(root);
  }

  /** Tracks are numbered as the modes of the nominal point; those that it lacks come after them. */
  nameTracks() {
    this.names = new Map();
    const name = (t) => { if (!this.names.has(t)) this.names.set(t, this.names.size + 1); };
    this.points[this.nominal].track.forEach(name);
    const rest = this.points.flatMap((p) => p.track.map((t, k) => [p.frequencies[k], t]));
    rest.sort((a, b) => a[0] - b[0]).forEach(([, t]) => name(t));
  }

  build({ mid, deck }) {
    const segmented = (name, label, choices, onchange) => el("div", { className: "segmented", role: "radiogroup", ariaLabel: label },
      ...choices.map(([value, text, title], i) => el("label", { title },
        el("input", { type: "radio", name, value, checked: i === 0, onchange: () => onchange(value) }), el("span", { textContent: text }))));
    const slider = (key) => {
      const input = el("input", { type: "range", min: 0, max: this.n - 1, step: 1, ariaLabel: `${key.toUpperCase()} multiplier` });
      const output = el("output");
      input.oninput = () => this.moveTo(...(key === "e" ? [Number(input.value), this.ij[1]] : [this.ij[0], Number(input.value)]));
      return { input, output, row: el("label", { className: "slider-row" }, input, el("span", { textContent: key.toUpperCase() }), output) };
    };
    this.sliders = { e: slider("e"), g: slider("g") };
    const plot = () => el("div", { className: "plot" });
    this.lines = plot();
    this.other = plot();
    this.note = el("p");
    this.otherNote = el("p");
    this.tip = el("div", { id: "sweep-tip", hidden: true });
    document.body.append(this.tip);
    this.root.replaceChildren(
      el("header", {}, el("strong", { textContent: `E and G of MAT1 #${mid}`, title: deck }),
        this.sliders.e.row, this.sliders.g.row,
        segmented("sweep-axis", "Horizontal axis", [["e", "Along E"], ["g", "Along G"]], (v) => { this.axis = v; this.draw(); })),
      el("div", { className: "charts" },
        el("div", {}, this.lines, this.note),
        el("div", {}, segmented("sweep-side", "Second chart", [
          ["frequency", "Frequency", "Frequency of the selected mode at every point"],
          ["sensitivity", "Sensitivity", "How much each mode depends on the property on the horizontal axis"],
          ["error", "Error", "Estimated frequency error of the worst mode at every point"],
        ], (v) => { this.side = v; this.draw(); }), this.other, this.otherNote)));
    this.lines.onpointermove = (e) => this.showNearest(e);
    this.lines.onpointerleave = () => { this.setHover(null); this.tip.hidden = true; };
    this.lines.onclick = (e) => { const hit = this.nearest(e); if (hit) this.goTo(hit.point, hit.mode); };
  }

  get ij() { return [Math.floor(this.point / this.n), this.point % this.n]; }
  /** The points along the horizontal axis through the present one. */
  slice() {
    const [i, j] = this.ij;
    return this.scales.map((_, k) => (this.axis === "e" ? k * this.n + j : i * this.n + k));
  }
  at(point) { return `E ${times(this.scales[Math.floor(point / this.n)])}, G ${times(this.scales[point % this.n])}`; }

  /** Goes to another point and stays on the same track, also through points that lack it. */
  moveTo(i, j) {
    const point = i * this.n + j;
    const found = this.points[point].track.indexOf(this.wanted);
    this.moving = true;
    this.goTo(point, found >= 0 ? found : Math.min(this.mode, this.points[point].track.length - 1));
    this.moving = false;
  }

  update(point, mode) {
    this.point = point;
    this.mode = mode;
    if (!this.moving) this.wanted = this.points[point].track[mode];
    this.draw();
  }

  draw() {
    const [i, j] = this.ij;
    for (const [key, k] of [["e", i], ["g", j]]) {
      const { input, output } = this.sliders[key];
      input.value = k;
      input.style.setProperty("--fill", `${(100 * k) / (this.n - 1)}%`);
      output.textContent = input.ariaValueText = times(this.scales[k]);
    }
    const lost = !this.points[this.point].track.includes(this.wanted);
    this.note.textContent = lost
      ? `Track ${this.names.get(this.wanted)} is not among the ${this.points[this.point].track.length} modes found here; mode ${this.mode + 1} is shown instead.`
      : `Each line follows one mode shape, numbered as at ${this.at(this.nominal)}. Dashed: the shape changes a lot.`;
    this.drawLines();
    if (this.side === "sensitivity") this.drawSensitivity();
    else this.drawMap();
  }

  svg(box) {
    const { clientWidth: w, clientHeight: h } = box;
    const s = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" });
    box.replaceChildren(s);
    return [s, w, h];
  }

  // ---- frequencies ----------------------------------------------------------------------------

  drawLines() {
    const [s, w, h] = this.svg(this.lines);
    if (w < 80 || h < 60) return;
    const slice = this.slice();
    const other = this.axis === "e" ? "G" : "E";
    const [left, right, top, bottom] = [40, w - 30, 6, h - 32];
    // The same scale at every point, so that the lines move and not the axis.
    this.range ??= (() => {
      const f = this.points.flatMap((p) => p.frequencies.filter((v, k) => v > 0 && !p.rigid[k]));
      return [Math.min(...f) / 1.1, Math.max(...f) * 1.1];
    })();
    const [lo, hi] = this.range.map(Math.log);
    const x = (k) => left + ((right - left) * k) / (this.n - 1);
    const y = (f) => bottom - ((bottom - top) * (Math.log(f) - lo)) / (hi - lo);
    s.setAttribute("aria-label", `Frequency of every mode against ${this.axis.toUpperCase()}`);

    for (const f of logTicks(...this.range)) {
      s.append(svgEl("line", { class: "grid", x1: left, x2: right, y1: y(f), y2: y(f) }),
        svgEl("text", { x: left - 6, y: y(f) + 4, "text-anchor": "end" }, f));
    }
    const every = Math.ceil(this.n / ((right - left) / 44));
    this.scales.forEach((v, k) => {
      if (k % every === 0) s.append(svgEl("text", { x: x(k), y: bottom + 14, "text-anchor": "middle" }, times(v)));
    });
    s.append(svgEl("text", { x: (left + right) / 2, y: h - 4, "text-anchor": "middle" },
      `Frequency (Hz) against ${this.axis.toUpperCase()}, at ${other} ${times(this.scales[this.ij[other === "G" ? 1 : 0]])}`));
    const now = slice.indexOf(this.point);
    s.append(svgEl("line", { class: "here", x1: x(now), x2: x(now), y1: top, y2: bottom }));

    this.vertices = [];
    this.trackLines = new Map();
    const labels = [];
    const groups = new Map();
    slice.forEach((point, k) => {
      const p = this.points[point];
      p.track.forEach((t, mode) => {
        if (p.rigid[mode] || !(p.frequencies[mode] > 0)) return;
        const v = { x: x(k), y: y(p.frequencies[mode]), k, point, mode, track: t };
        this.vertices.push(v);
        if (!groups.has(t)) groups.set(t, []);
        groups.get(t).push(v);
      });
    });
    const order = [...groups].sort(([a], [b]) => (a === this.wanted) - (b === this.wanted));
    for (const [t, vertices] of order) {
      const on = t === this.wanted ? " on" : "";
      const g = svgEl("g");
      vertices.forEach((v, i) => {
        const next = vertices[i + 1];
        if (next && next.k === v.k + 1) {
          const mac = this.points[v.point][`mac_${this.axis}`][v.mode] ?? 0;
          g.append(svgEl("path", { class: `track${mac < WEAK ? " weak" : ""}${on}`, d: `M${v.x} ${v.y}L${next.x} ${next.y}` }));
        }
        const present = v.point === this.point && v.mode === this.mode;
        g.append(svgEl("circle", { class: `dot${on}${present ? " on now" : ""}`, cx: v.x, cy: v.y, r: present ? 5 : on ? 3 : 1.7 }));
      });
      s.append(g);
      this.trackLines.set(t, g);
      const end = vertices.at(-1);
      if (end.k === this.n - 1) labels.push({ t, y: end.y });
    }
    // Leave out numbers that would overlap, but never the selected one.
    labels.sort((a, b) => (b.t === this.wanted) - (a.t === this.wanted) || b.y - a.y);
    const placed = [];
    for (const { t, y: at } of labels) {
      if (placed.some((p) => Math.abs(p - at) < 11)) continue;
      placed.push(at);
      s.append(svgEl("text", { x: right + 9, y: at + 4, class: t === this.wanted ? "on" : "" }, this.names.get(t)));
    }
    this.setHover(this.hover);
  }

  nearest(e) {
    const box = this.lines.getBoundingClientRect();
    const [x, y] = [e.clientX - box.left, e.clientY - box.top];
    let best = null, least = 30 ** 2;
    for (const v of this.vertices ?? []) {
      const d = (v.x - x) ** 2 + (v.y - y) ** 2;
      if (d < least) [best, least] = [v, d];
    }
    return best;
  }

  showNearest(e) {
    const v = this.nearest(e);
    this.lines.style.cursor = v ? "pointer" : "";
    this.setHover(v?.track ?? null);
    if (v) this.showTip(e, this.describe(v.point, v.mode));
    else this.tip.hidden = true;
  }

  describe(point, mode) {
    const p = this.points[point];
    return `Track ${this.names.get(p.track[mode])}: ${short(p.frequencies[mode])} Hz\nMode ${mode + 1} at ${this.at(point)}`;
  }

  setHover(track) {
    if (this.hover !== track) for (const c of this.trackLines?.get(this.hover)?.children ?? []) c.classList.remove("hover");
    this.hover = track;
    for (const c of this.trackLines?.get(track)?.children ?? []) if (c.tagName === "path") c.classList.add("hover");
  }

  showTip(e, text) {
    this.tip.textContent = text;
    this.tip.hidden = false;
    const { offsetWidth: w, offsetHeight: h } = this.tip;
    this.tip.style.left = `${Math.min(e.clientX + 14, innerWidth - w - 6)}px`;
    this.tip.style.top = `${Math.min(e.clientY + 14, innerHeight - h - 6)}px`;
  }

  hoverable(node, text, onclick) {
    node.classList.add("pickable");
    node.onpointermove = (e) => this.showTip(e, text);
    node.onpointerleave = () => { this.tip.hidden = true; };
    node.onclick = onclick;
    return node;
  }

  // ---- maps over E and G ------------------------------------------------------------------------

  drawMap() {
    const [s, w, h] = this.svg(this.other);
    if (w < 80 || h < 60) return;
    const error = this.side === "error";
    const values = this.points.map((p) => {
      if (error) return p.full ? null : Math.max(...p.error);
      const mode = p.track.indexOf(this.wanted);
      return mode < 0 || p.rigid[mode] ? null : p.frequencies[mode];
    });
    const known = values.filter((v) => v > 0);
    const hi = known.length ? Math.max(...known) : 1;
    // The unscaled deck is solved exactly: its error is round-off, which must not set the scale.
    const lo = Math.max(known.length ? Math.min(...known) : 1, error ? hi / 100 : 0);
    const [left, top] = [46, 4];
    const [cw, ch] = [(w - left - 4) / this.n, (h - top - 32) / this.n];
    s.setAttribute("aria-label", error ? "Estimated error at every point" : "Frequency of the selected track at every point");
    const every = [Math.ceil(44 / cw), Math.ceil(13 / ch)];
    let present = null;
    values.forEach((v, point) => {
      const [i, j] = [Math.floor(point / this.n), point % this.n];
      const [x, y] = [left + i * cw, top + (this.n - 1 - j) * ch];
      const fill = v > 0 ? rampColor(hi > lo ? Math.log(v / lo) / Math.log(hi / lo) : 0.5) : "#2a323c";
      const what = !error ? (v === null ? `Track ${this.names.get(this.wanted)} is not among the modes found here` : `${short(v)} Hz`)
        : v === null ? `Full solve${this.points[point].certified ? ", no mode missing" : ", not certified"}` : `Estimated error ${percent(v)}`;
      const cell = this.hoverable(svgEl("rect", { class: "cell", x: x + 0.5, y: y + 0.5, width: Math.max(1, cw - 1), height: Math.max(1, ch - 1), fill }),
        `${what}\n${this.at(point)}`, () => this.moveTo(i, j));
      if (point === this.point) present = cell;
      s.append(cell);
      if (error && v === null) s.append(svgEl("circle", { cx: x + cw / 2, cy: y + ch / 2, r: 2.5, fill: "#e4e8ed", "pointer-events": "none" }));
    });
    present.classList.add("now");
    s.append(present); // above its neighbors
    this.scales.forEach((v, k) => {
      if (k % every[0] === 0) s.append(svgEl("text", { x: left + (k + 0.5) * cw, y: h - 18, "text-anchor": "middle" }, times(v)));
      if (k % every[1] === 0) s.append(svgEl("text", { x: left - 5, y: top + (this.n - 0.5 - k) * ch + 4, "text-anchor": "end" }, times(v)));
    });
    s.append(svgEl("text", { x: left + (w - left) / 2, y: h - 3, "text-anchor": "middle" }, "E, with G upwards"));
    this.otherNote.textContent = error
      ? `Worst mode, from ${percent(lo)} or less (dark) to ${percent(hi)} (bright). Dots: full solves.`
      : `Track ${this.names.get(this.wanted)}, from ${short(lo)} Hz (dark) to ${short(hi)} Hz (bright).`;
  }

  // ---- sensitivity ------------------------------------------------------------------------------

  /** `2 d ln f / d ln p` along the track, from the neighboring points; null if it has none. */
  sensitivity(mode) {
    const slice = this.slice(), k = slice.indexOf(this.point);
    const track = this.points[this.point].track[mode];
    const at = [k - 1, k, k + 1].map((m) => {
      const p = this.points[slice[m]], i = p ? p.track.indexOf(track) : -1;
      return i < 0 || p.rigid[i] ? null : [Math.log(this.scales[m]), Math.log(p.frequencies[i])];
    }).filter(Boolean);
    return at.length < 2 ? null : (2 * (at.at(-1)[1] - at[0][1])) / (at.at(-1)[0] - at[0][0]);
  }

  drawSensitivity() {
    const [s, w, h] = this.svg(this.other);
    if (w < 80 || h < 60) return;
    const { track } = this.points[this.point];
    const name = this.axis.toUpperCase();
    s.setAttribute("aria-label", `Sensitivity of every mode to ${name}`);
    const values = track.map((_, mode) => this.sensitivity(mode));
    const max = Math.max(...values.map((v) => v ?? 0), 0.01);
    const [left, right, top] = [34, w - 44, 2];
    const row = (h - top) / track.length;
    const every = Math.ceil(11 / row);
    values.forEach((v, mode) => {
      const on = mode === this.mode;
      const y = top + mode * row;
      if (mode % every === 0 || on) s.append(svgEl("text", { x: left - 6, y: y + row / 2 + 4, "text-anchor": "end", class: on ? "on" : "" }, this.names.get(track[mode])));
      const text = v === null ? "unknown" : percent(v);
      const width = Math.max(1, ((right - left) * Math.max(0, v ?? 0)) / max);
      s.append(svgEl("rect", { class: `bar${on ? " on" : ""}`, x: left, y: y + row * 0.15, width, height: row * 0.7 }));
      if (row >= 11 || on) s.append(svgEl("text", { x: left + width + 5, y: y + row / 2 + 4 }, text));
      s.append(this.hoverable(svgEl("rect", { x: 0, y, width: w, height: row, fill: "transparent" }),
        `${this.describe(this.point, mode)}\nSensitivity to ${name}: ${text}`, () => this.goTo(this.point, mode)));
    });
    this.otherNote.textContent = `100 %: the frequency grows as √${name}. Tracks in order of frequency at ${this.at(this.point)}.`;
  }
}
