// Panel for a sweep over one or two material properties: how every mode moves, and what is known about it.
// A mode is followed by its shape. What belongs together was decided by `track_modes` in Rust.

import { el, short, themeColor, withHash } from "./common.js";
import { RAMPS } from "./scene.js";

const NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attributes = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
/** Errors below one in a million are only round-off. */
const NEGLIGIBLE = 1e-6;
/** A fraction as a percentage with two digits. */
const percent = (v) => (Math.abs(v) >= 0.0995 ? `${Math.round(100 * v)} %` : Math.abs(v) < NEGLIGIBLE ? "0 %" : `${Number((100 * v).toPrecision(2))} %`);
const times = (v) => `×${Number(v.toPrecision(3))}`;
/** Three digits, with an exponent as short as possible for moduli and the like. */
const plain = (v) => {
  const n = Number(v.toPrecision(3));
  return n !== 0 && (Math.abs(n) >= 1e5 || Math.abs(n) < 1e-3) ? n.toExponential().replace("e+", "e") : String(n);
};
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
  return inside.length > 1 ? inside : [lo, hi].map((v) => Number(v.toPrecision(3)));
}

export class SweepPanel {
  /** `goTo(point, mode)` is called to show another mode shape; the app answers with `update`. */
  constructor(root, info, goTo) {
    this.root = root;
    this.goTo = goTo;
    this.relative = info.sweep.relative;
    const [first, second] = info.sweep.axes;
    // The card is only needed to tell two properties with the same name apart.
    this.axes = info.sweep.axes.map((a) => ({ ...a, label: second?.name === first.name ? `${a.name} of ${withHash(a.card)}` : a.name }));
    this.points = info.sweep.points.map((p, i) => ({ ...p, frequencies: info.subcases[i].frequencies, rigid: info.subcases[i].rigid }));
    this.shape = [first.values.length, second?.values.length ?? 1];
    this.axis = 0;
    this.side = second ? "frequency" : "sensitivity";
    this.hover = null;
    const nearest = this.axes.map(({ values, deck }) => {
      const away = (v) => (v > 0 && deck > 0 ? Math.abs(Math.log(v / deck)) : Math.abs(v - deck));
      return values.reduce((best, v, i) => (away(v) < away(values[best]) ? i : best), 0);
    });
    this.nominal = this.index(nearest);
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

  build({ file }) {
    const segmented = (name, label, choices, onchange) => el("div", { className: "segmented", role: "radiogroup", ariaLabel: label },
      ...choices.map(([value, text, title], i) => el("label", { title },
        el("input", { type: "radio", name, value, checked: i === 0, onchange: () => onchange(value) }), el("span", { textContent: text }))));
    const slider = ({ label }, k) => {
      const input = el("input", { type: "range", min: 0, max: this.shape[k] - 1, step: 1, ariaLabel: label });
      const output = el("output");
      input.oninput = () => this.moveTo(this.ij.map((i, axis) => (axis === k ? Number(input.value) : i)));
      return { input, output, row: el("label", { className: "slider-row" }, input, el("span", { textContent: label }), output) };
    };
    this.sliders = this.axes.map(slider);
    const [first, second] = this.axes;
    const cards = [...new Set(this.axes.map((a) => withHash(a.card)))].join(" and ");
    const plot = () => el("div", { className: "plot" });
    this.lines = plot();
    this.other = plot();
    this.note = el("p");
    this.otherNote = el("p");
    this.tip = el("div", { id: "sweep-tip", hidden: true });
    document.body.append(this.tip);
    const axes = () => segmented("sweep-axis", "Horizontal axis", [[0, `Along ${first.label}`], [1, `Along ${second.label}`]],
      (v) => { this.axis = v; this.draw(); });
    this.root.replaceChildren(
      el("header", {}, el("strong", { textContent: `${this.axes.map((a) => a.name).join(" and ")} of ${cards}`, title: file }),
        ...this.sliders.map((s) => s.row),
        ...(second ? [axes()] : [])),
      el("div", { className: "charts" },
        el("div", {}, this.lines, this.note),
        el("div", {}, segmented("sweep-side", "Second chart", [
          ...(second ? [["frequency", "Frequency", "Frequency of the selected mode at every point"]] : []),
          ["sensitivity", "Sensitivity", "How much each mode depends on the property on the horizontal axis"],
          ["error", "Error", "Estimated frequency error of the worst mode at every point"],
        ], (v) => { this.side = v; this.draw(); }), this.other, this.otherNote)));
    this.lines.onpointermove = (e) => this.showNearest(e);
    this.lines.onpointerleave = () => { this.setHover(null); this.tip.hidden = true; };
    this.lines.onclick = (e) => { const hit = this.nearest(e); if (hit) this.goTo(hit.point, hit.mode); };
  }

  /** Position of a point along each axis; the second is 0 if there is only one. */
  position(point) { return [Math.floor(point / this.shape[1]), point % this.shape[1]]; }
  index([i, j = 0]) { return i * this.shape[1] + j; }
  get ij() { return this.position(this.point); }
  /** A value of an axis, the way the ranges were given. */
  tick(axis, k) { const { values, deck } = this.axes[axis]; return this.relative ? times(values[k] / deck) : plain(values[k]); }
  /** The same with its unit's counterpart: "7.1e10 (×1)". */
  both(axis, k) { const { values, deck } = this.axes[axis]; return deck > 0 ? `${plain(values[k])} (${times(values[k] / deck)})` : plain(values[k]); }
  /** The points along the horizontal axis through the present one. */
  slice() {
    return this.axes[this.axis].values.map((_, k) => this.index(this.ij.map((i, axis) => (axis === this.axis ? k : i))));
  }
  at(point) { const ij = this.position(point); return this.axes.map((a, axis) => `${a.label} ${this.tick(axis, ij[axis])}`).join(", "); }

  /** " (track 3)" for a mode whose line in the chart has another number, else nothing. */
  trackNote(point, mode) {
    const name = this.names.get(this.points[point].track[mode]);
    return name === undefined || name === mode + 1 ? "" : ` (track ${name})`;
  }

  /** Goes to another point and stays on the same track, also through points that lack it. */
  moveTo(ij) {
    const point = this.index(ij);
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
    this.sliders.forEach(({ input, output }, axis) => {
      const k = this.ij[axis];
      input.value = k;
      input.style.setProperty("--fill", `${(100 * k) / (this.shape[axis] - 1)}%`);
      output.textContent = input.ariaValueText = this.both(axis, k);
    });
    const lost = !this.points[this.point].track.includes(this.wanted);
    this.note.textContent = lost
      ? `Track ${this.names.get(this.wanted)} is not among the ${this.points[this.point].track.length} modes found here; `
        + `mode ${this.mode + 1} is shown instead.`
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
    const { label } = this.axes[this.axis], n = this.shape[this.axis];
    const [left, right, top, bottom] = [40, w - 30, 6, h - 32];
    // The same scale at every point, so that the lines move and not the axis.
    this.range ??= (() => {
      const f = this.points.flatMap((p) => p.frequencies.filter((v, k) => v > 0 && !p.rigid[k]));
      return [Math.min(...f) / 1.1, Math.max(...f) * 1.1];
    })();
    const [lo, hi] = this.range.map(Math.log);
    const x = (k) => left + ((right - left) * k) / (n - 1);
    const y = (f) => bottom - ((bottom - top) * (Math.log(f) - lo)) / (hi - lo);
    s.setAttribute("aria-label", `Frequency of every mode against ${label}`);

    for (const f of logTicks(...this.range)) {
      s.append(svgEl("line", { class: "grid", x1: left, x2: right, y1: y(f), y2: y(f) }),
        svgEl("text", { x: left - 6, y: y(f) + 4, "text-anchor": "end" }, f));
    }
    const every = Math.ceil(n / ((right - left) / 46));
    for (let k = 0; k < n; k += every) s.append(svgEl("text", { x: x(k), y: bottom + 14, "text-anchor": "middle" }, this.tick(this.axis, k)));
    const other = 1 - this.axis;
    const where = this.axes[other] ? `, at ${this.axes[other].label} ${this.tick(other, this.ij[other])}` : "";
    s.append(svgEl("text", { x: (left + right) / 2, y: h - 4, "text-anchor": "middle" },
      `Frequency (Hz) against ${label}${where}`));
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
          const mac = this.points[v.point].mac[this.axis][v.mode] ?? 0;
          g.append(svgEl("path", { class: `track${mac < WEAK ? " weak" : ""}${on}`, d: `M${v.x} ${v.y}L${next.x} ${next.y}` }));
        }
        const present = v.point === this.point && v.mode === this.mode;
        g.append(svgEl("circle", { class: `dot${on}${present ? " on now" : ""}`, cx: v.x, cy: v.y, r: present ? 5 : on ? 3 : 1.7 }));
      });
      s.append(g);
      this.trackLines.set(t, g);
      const end = vertices.at(-1);
      if (end.k === n - 1) labels.push({ t, y: end.y });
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

  // ---- maps over both properties ------------------------------------------------------------------------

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
    const lo = Math.max(known.length ? Math.min(...known) : 1, error ? Math.max(hi / 100, NEGLIGIBLE) : 0);
    // Then there is nothing to tell apart, and the brightest color would look like a problem.
    const exact = error && (!known.length || hi < NEGLIGIBLE);
    const [n, rows] = this.shape;
    const [first, second] = this.axes;
    const [left, top] = [second ? 50 : 8, 4];
    const [cw, ch] = [(w - left - 4) / n, Math.min(h - top - 32, second ? Infinity : 60) / rows];
    const below = top + rows * ch;
    s.setAttribute("aria-label", error ? "Estimated error at every point" : "Frequency of the selected track at every point");
    const every = [Math.ceil(46 / cw), Math.ceil(13 / ch)];
    let present = null;
    values.forEach((v, point) => {
      const [i, j] = this.position(point);
      const [x, y] = [left + i * cw, top + (rows - 1 - j) * ch];
      const fill = exact && v !== null ? rampColor(0) : v > 0 ? rampColor(hi > lo ? Math.log(v / lo) / Math.log(hi / lo) : 0.5) : "#2a323c";
      const what = !error ? (v === null ? `Track ${this.names.get(this.wanted)} is not among the modes found here` : `${short(v)} Hz`)
        : v === null ? `Full solve${this.points[point].certified ? ", no mode missing" : ", not certified"}` : `Estimated error ${percent(v)}`;
      const cell = this.hoverable(svgEl("rect", { class: "cell", x: x + 0.5, y: y + 0.5, width: Math.max(1, cw - 1), height: Math.max(1, ch - 1), fill }),
        `${what}\n${this.at(point)}`, () => this.moveTo([i, j]));
      if (point === this.point) present = cell;
      s.append(cell);
      if (error && v === null) s.append(svgEl("circle", { cx: x + cw / 2, cy: y + ch / 2, r: 2.5, fill: themeColor("text"), "pointer-events": "none" }));
    });
    present.classList.add("now");
    s.append(present); // above its neighbors
    for (let k = 0; k < n; k += every[0]) s.append(svgEl("text", { x: left + (k + 0.5) * cw, y: below + 14, "text-anchor": "middle" }, this.tick(0, k)));
    for (let k = 0; second && k < rows; k += every[1]) {
      s.append(svgEl("text", { x: left - 5, y: top + (rows - 0.5 - k) * ch + 4, "text-anchor": "end" }, this.tick(1, k)));
    }
    const label = second ? `${first.label}, with ${second.label} upwards` : first.label;
    s.append(svgEl("text", { x: left + (w - left) / 2, y: below + 29, "text-anchor": "middle" }, label));
    this.otherNote.textContent = exact ? `Worst mode, below ${Number((100 * NEGLIGIBLE).toPrecision(1))} % at every point. Dots: full solves.` : error
      ? `Worst mode, from ${percent(lo)} or less (dark) to ${percent(hi)} (bright). Dots: full solves.`
      : `Track ${this.names.get(this.wanted)}, from ${short(lo)} Hz (dark) to ${short(hi)} Hz (bright).`;
  }

  // ---- sensitivity ------------------------------------------------------------------------------

  /** `2 d ln f / d ln p` along the track, from the neighboring points; null if there are none, or none above 0. */
  sensitivity(mode) {
    const slice = this.slice(), k = slice.indexOf(this.point);
    const track = this.points[this.point].track[mode];
    const at = [k - 1, k, k + 1].map((m) => {
      const p = this.points[slice[m]], i = p ? p.track.indexOf(track) : -1;
      const v = this.axes[this.axis].values[m];
      return i < 0 || p.rigid[i] || !(v > 0) || !(p.frequencies[i] > 0) ? null : [Math.log(v), Math.log(p.frequencies[i])];
    }).filter(Boolean);
    return at.length < 2 ? null : (2 * (at.at(-1)[1] - at[0][1])) / (at.at(-1)[0] - at[0][0]);
  }

  drawSensitivity() {
    const [s, w, h] = this.svg(this.other);
    if (w < 80 || h < 60) return;
    const { track } = this.points[this.point];
    const name = this.axes[this.axis].label;
    s.setAttribute("aria-label", `Sensitivity of every mode to ${name}`);
    const values = track.map((_, mode) => this.sensitivity(mode));
    const max = Math.max(...values.map((v) => Math.abs(v ?? 0)), 0.01);
    const [left, right, top] = [34, w - 44, 2];
    const row = (h - top) / track.length;
    const every = Math.ceil(11 / row);
    values.forEach((v, mode) => {
      const on = mode === this.mode;
      const y = top + mode * row;
      if (mode % every === 0 || on) {
        const at = { x: left - 6, y: y + row / 2 + 4, "text-anchor": "end", class: on ? "on" : "" };
        s.append(svgEl("text", at, this.names.get(track[mode])));
      }
      const text = v === null ? "unknown" : percent(v);
      const width = Math.max(1, ((right - left) * Math.abs(v ?? 0)) / max);
      s.append(svgEl("rect", { class: `bar${v < 0 ? " falls" : ""}${on ? " on" : ""}`, x: left, y: y + row * 0.15, width, height: row * 0.7 }));
      if (row >= 11 || on) s.append(svgEl("text", { x: left + width + 5, y: y + row / 2 + 4 }, text));
      s.append(this.hoverable(svgEl("rect", { x: 0, y, width: w, height: row, fill: "transparent" }),
        `${this.describe(this.point, mode)}\nSensitivity to ${name}: ${text}`, () => this.goTo(this.point, mode)));
    });
    this.otherNote.textContent = `Tracks in order of frequency at ${this.at(this.point)}.`;
  }
}
