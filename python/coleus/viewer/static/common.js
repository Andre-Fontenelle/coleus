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
export const short = (v) => (v === 0 ? "0" : Number(v.toPrecision(4)).toString());
/** The frequency of a mode in a table or line of text, with `unit` after a number. Rigid-body and unstable modes have none. */
export const frequency = (f, rigid, unstable, unit = "") => (rigid ? "Rigid" : unstable ? "Unstable" : short(f) + unit);
/** "1 grid" or "1,200 grids". */
export const count = (n, one, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** "MAT8 3" as "MAT8 #3": many card names end in a digit, so this sets the ID apart. */
export const withHash = (title) => title.replace(/ (\d+)$/, " #$1");

/** Which values of a card are moduli or stiffnesses. K1 and K2 of beams are shear factors, not these. */
const SCIENTIFIC = [[/^MAT/, /^[EG]/], [/^(CELAS|PELAS|PBUSH)/, /^K/]];
export const isScientific = (title, name) => Boolean(SCIENTIFIC.find(([cards]) => cards.test(title))?.[1].test(name));
/** The value `name` of the card `title` as text. */
export const cardNumber = (title, name, v) => (isScientific(title, name) ? scientific(v) : num(v));

/** A list of names and values. */
/** What a solve is called. */
export const runName = (run) => (run.nominal ? "Nominal" : `Solve ${run.number}`);

export const list = (rows) => el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, typeof v === "number" ? num(v) : v)]));
