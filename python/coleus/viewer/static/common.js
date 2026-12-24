// Small helpers for all parts of the page.

export const $ = (id) => document.getElementById(id);
export const el = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};
export const checked = (name) => document.querySelector(`input[name="${name}"]:checked`).value;

/** Seven digits, but all of a whole number up to the highest ID: most of these are IDs. */
export const num = (v) => (Number.isInteger(v) && Math.abs(v) < 2 ** 32 ? String(v) : String(Number(v.toPrecision(7))));
/** Like `num`, but always with an exponent, as moduli and stiffnesses usually are written. */
export const scientific = (v) => (v === 0 ? "0" : Number(v.toPrecision(7)).toExponential());
/** Four digits, without zeros at the end. */
export const short = (v) => (v === 0 ? "0" : Number(v.toPrecision(4)).toString());
/** Four digits, also if the last ones are zeros, so that numbers below each other can be compared. */
const fourDigits = (v) => (v === 0 || Number(v.toPrecision(4)) >= 1e4 ? short(v) : v.toPrecision(4));
/** The frequency of a mode in a table or line of text, with `unit` after a number. Rigid-body and unstable modes have none. */
export const frequency = (f, rigid, unstable, unit = "") => (rigid ? "Rigid" : unstable ? "Unstable" : fourDigits(f) + unit);
/** Changes below this, in percent, are only round-off. */
const NO_CHANGE = 1e-4;
/** The change from `before` to `now`, such as "+12.3 %" or "−0.031 %". */
export function changeInPercent(now, before) {
  const change = 100 * (now / before - 1), size = Math.abs(change);
  if (size < NO_CHANGE) return "0 %";
  return `${change > 0 ? "+" : "−"}${size < 1 ? size.toPrecision(2) : size.toFixed(1)} %`;
}
const themeColors = new Map();
/** One of the colors at the top of style.css, for what is drawn on a canvas. */
export function themeColor(name) {
  if (!themeColors.has(name)) themeColors.set(name, getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim());
  return themeColors.get(name);
}
/** "1 grid" or "1,200 grids". */
export const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** "MAT8 3" as "MAT8 #3": many card names end in a digit, so this sets the ID apart. */
export const withHash = (title) => title.replace(/ (\d+)$/, " #$1");

/** Which values of a card are moduli or stiffnesses. K1 and K2 of beams are shear factors, not these. */
const SCIENTIFIC = [[/^MAT/, /^[EG]/], [/^(CELAS|PELAS|PBUSH)/, /^K/]];
export const isScientific = (title, name) => Boolean(SCIENTIFIC.find(([cards]) => cards.test(title))?.[1].test(name));
/** The value `name` of the card `title` as text. */
export const cardNumber = (title, name, v) => (isScientific(title, name) ? scientific(v) : num(v));

/** What a solve is called. */
export const runName = (run) => (run.nominal ? "Nominal" : `Solve ${run.number}`);

let noticeTimer = 0;
/** Says for a moment what was done, for commands that show it nowhere else. */
export function notify(text) {
  clearTimeout(noticeTimer);
  $("notice").textContent = text;
  noticeTimer = setTimeout(() => { $("notice").textContent = ""; }, 3000);
}

/** A list of names and values. */
export const list = (rows) => el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, typeof v === "number" ? num(v) : v)]));
