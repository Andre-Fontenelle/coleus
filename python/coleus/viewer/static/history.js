// The panel with the changes from the file and all solves so far. Both are kept on the server.

import { download } from "./capture.js";
import { $, cardNumber, changeInPercent, count, el, frequency, notify, runName, withHash } from "./common.js";
import { getJson, postJson } from "./data.js";
import { SETTINGS, cardCommand, edit, removeCard } from "./editing.js";
import { ALIKE, runColor, runLines } from "./nodal.js";
import { tell } from "./pictures.js";
import { app, canEdit, isSolved, isSolving, state } from "./state.js";

/** Changes to list in the panel. */
const MAX_LISTED = 200;

const button = (textContent, title, onclick, props = {}) => el("button", { type: "button", textContent, title, onclick, ...props });
const attempt = (step) => () => Promise.resolve(step()).catch(app.showError);

// ---- changes ---------------------------------------------------------------------------------

/** Name and values of a change, as text. */
function describe(change) {
  if (change.new) return { name: `New ${withHash(change.card)}`, now: "" };
  if (change.setting) {
    const { title, format } = SETTINGS[change.setting];
    return { name: title, now: format(change.value), file: change.varies ? "varies by subcase" : format(change.file) };
  }
  if (change.elements) {
    const { properties, elements_of: of } = state.info.model;
    const suits = (t, pid) => of[t.split(" ")[0]].includes(of[change.family][0]) && Number(t.split(" ")[1]) === pid;
    const property = (pid) => withHash(properties.find((t) => suits(t, pid)) ?? `PID ${pid}`);
    const more = change.was.length > 3 ? ` and ${change.was.length - 3} more` : "";
    const file = change.was.slice(0, 3).map(property).join(", ") + more;
    return { name: `Property of ${count(change.elements, "element")}`, now: property(change.value), file };
  }
  const value = (v) => (v === null ? "blank" : cardNumber(change.card, change.name, v));
  return { name: `${withHash(change.card)} ${change.name}`, now: value(change.value), file: value(change.file) };
}

/** Puts back the value of the file. */
function reset(change) {
  if (change.new) return removeCard(change.card);
  return edit((all) => {
    if (change.setting) delete all[change.setting];
    else if (change.elements) {
      const types = state.info.model.elements_of[change.family];
      for (const [title, values] of Object.entries(all.cards)) if (types.includes(title.split(" ")[0]) && values.PID === change.value) delete values.PID;
    } else delete all.cards[change.card][change.name];
  });
}

const resetAll = () => edit((all) => { for (const key of Object.keys(all)) delete all[key]; });

/** Undoes the last change, or makes it again. */
export async function step(back) {
  const what = state.info.model[back ? "undo" : "redo"];
  try {
    await app.takeInfo(await postJson(back ? "/api/undo" : "/api/redo", undefined, state.info.revision));
    notify(`${back ? "Undone" : "Redone"}: ${what}`);
  } catch (e) {
    if (e.outdated) await app.catchUp();
    app.showError(e);
  }
}

/** Copies the changes as Python code for `Model.solve`. Saves them if the browser does not let the page copy. */
export async function copyChanges() {
  const blob = fetch("/api/changes").then((r) => r.text()).then((text) => new Blob([text], { type: "text/plain" }));
  const done = (text) => ($("history").hidden ? notify(`Changes ${text.toLowerCase()} as Python code`) : tell($("copy-changes"), text, true));
  try {
    await navigator.clipboard.write([new ClipboardItem({ "text/plain": blob })]);
    done("Copied");
  } catch {
    try {
      download(await blob, "changes.py");
      done("Saved");
    } catch (e) {
      app.showError(e);
    }
  }
}

/** The first of the elements that got another property, to find them on the model. */
function elementLinks({ elements, first }) {
  const link = (title) => button(`#${title.split(" ")[1]}`, `Select ${withHash(title)} and zoom in on it`, () => app.goTo(app.matches(title)[0].hit));
  const more = elements > first.length ? ` and ${(elements - first.length).toLocaleString("en-US")} more` : "";
  return el("div", {}, el("span", {}, ...first.flatMap((title, i) => (i ? [", ", link(title)] : [link(title)])), more));
}

function changeRow(change) {
  const { name, now, file } = describe(change);
  const title = change.card && canEdit()
    ? button(name, `Show the values of ${withHash(change.card)}`, () => app.palette.open([cardCommand(change.card)])) : el("span", { textContent: name });
  const [undo, what] = change.new ? ["Remove", "Remove this card"] : ["Reset", "Go back to the value of the file"];
  return el("li", {}, el("div", {}, title, el("span", { className: "now", textContent: now })), ...(change.elements ? [elementLinks(change)] : []),
    el("div", { className: "file" }, el("span", { textContent: file === undefined ? "" : `file: ${file}` }),
      button(undo, what, attempt(() => reset(change)), { ariaLabel: `${undo} ${name}` })));
}

// ---- solves ----------------------------------------------------------------------------------

/** What the settings of a solve were, in a few words. */
function runText(run) {
  if (run.nominal) return "Values of the file";
  const texts = run.changes.map((c) => { const { name, now } = describe(c); return now ? `${name} ${now}` : name; });
  return texts.slice(0, run.n_changes > 3 ? 2 : 3).join(", ") + (run.n_changes > 3 ? `, and ${run.n_changes - 2} more` : "");
}

/** Goes back to the settings of a solve, and to its results if they were kept. */
async function goToRun(run) {
  await app.showModel(await postJson(`/api/runs/${run.number}`, undefined, state.info.revision).catch(async (e) => {
    if (e.outdated) await app.catchUp();
    throw e;
  }));
}

function runRow(run) {
  const { stale } = state.info.model, i = state.subcase;
  const first = run.frequencies[i]?.findIndex((f, k) => !run.rigid[i][k]) ?? -1;
  const here = run.shown && !stale;
  const dropped = run.kept ? "" : "; its results were dropped to save memory, so solve it again to see them";
  const lowest = first < 0 ? "" : frequency(run.frequencies[i][first], false, run.unstable[i][first], " Hz");
  const row = button("", here ? "The model as it is now" : `Go back to the model as it was solved here${dropped}`,
    attempt(() => goToRun(run)), { disabled: isSolving(), className: ["run", run.nominal ? "nominal" : "", run.shown ? "shown" : ""].join(" ") });
  row.dataset.number = run.number;
  row.append(el("strong", {}, el("span", { className: "swatch", hidden: true }), runName(run)),
    el("span", { className: "first", textContent: lowest, title: "Lowest frequency, without rigid-body modes" }),
    el("span", { className: "text", textContent: runText(run) }));
  if (run.shown) row.setAttribute("aria-current", "true");
  return el("li", {}, row);
}

let wanted = "";

/** The modes of the solve that is shown, beside those of the nominal one. */
async function showComparison() {
  const box = $("comparison"), run = state.info.model.runs.find((r) => r.shown);
  const key = run && isSolved() ? `/api/runs/${run.number}/${state.subcase}` : "";
  wanted = key;
  if (!key) return box.replaceChildren();
  let c;
  try {
    c = await getJson(key);
  } catch (e) {
    if (wanted === key) box.replaceChildren(el("p", { textContent: `Not available: ${e.message}` }));
    return;
  }
  if (wanted !== key) return;
  const alone = c.number === c.reference;
  const name = (number, nominal) => (nominal ? "the nominal solve" : `solve ${number}`);
  const heading = `Modes of ${name(c.number, alone && c.nominal)}${alone ? "" : `, and the most similar ones of ${name(c.reference, c.nominal)}`}`;
  const cells = (m, i) => {
    if (alone) return [];
    if (!m) return ["–", "–", "–", "–"].map((textContent) => el("td", { textContent }));
    const f = c.frequencies[i], before = c.reference_frequencies[m.match], rigid = c.reference_rigid[m.match], alike = m.mac >= ALIKE;
    const change = c.rigid[i] || rigid || !(before > 0) || !(f > 0) ? "" : changeInPercent(f, before);
    const className = alike ? "" : "unlike", title = alike ? "" : "The shapes are not much alike, so this is probably another mode";
    return [String(m.match + 1), frequency(before, rigid, c.reference_unstable[m.match]), change, m.mac.toFixed(2)]
      .map((textContent) => el("td", { textContent, className, title }));
  };
  const note = alone ? "Later solves are compared with this one." : c.known ? ""
    : "The shapes were dropped to save memory, so these cannot be compared any more.";
  const columns = ["Mode", "Hz", ...(alone ? [] : [c.nominal ? "Nominal" : `Solve ${c.reference}`, "Hz", "Change", "MAC"])];
  const head = (textContent) => el("th", { textContent, title: textContent === "MAC" ? "How alike the shapes are, from 0 to 1" : "" });
  const row = (m, i) => el("tr", { onclick: () => app.setMode(i) },
    el("td", {}, button(String(i + 1), "", null, { ariaLabel: `Show mode ${i + 1}` })),
    el("td", { textContent: frequency(c.frequencies[i], c.rigid[i], c.unstable[i]) }), ...cells(m, i));
  box.replaceChildren(
    el("h2", { textContent: heading }),
    ...(note ? [el("p", { textContent: note })] : []),
    el("table", {}, el("thead", {}, el("tr", {}, ...columns.map(head))), el("tbody", {}, ...c.modes.map(row))));
  markRow();
}

/** Gives the solves that have a nodal line on the model its color. */
export function markLines() {
  const solves = state.info && !$("history").hidden ? runLines() : null;
  const drawn = solves ? [solves.shown, ...solves.lines.map((l) => l.run)] : [];
  for (const row of $("history-list").querySelectorAll(".run")) {
    const run = drawn.find((r) => r.number === Number(row.dataset.number)), mark = row.querySelector(".swatch");
    mark.hidden = !run;
    if (run) mark.style.background = runColor(run);
  }
}

/** Highlights the mode that is shown. */
export function markRow() {
  $("comparison").querySelectorAll("tbody tr").forEach((row, i) => {
    if (i === state.mode) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  });
}

// ---- both ------------------------------------------------------------------------------------

/** Brings the panel, and the lines in the sidebar that lead to it, in line with the model. */
export function showHistory() {
  const { changes, runs, undo, redo } = state.info.model, run = runs.find((r) => r.shown);
  $("modified").hidden = changes.length === 0;
  $("modified").textContent = `Modified: ${count(changes.length, "change")}`;
  $("run-shown").hidden = !run;
  if (run) {
    $("run-shown").textContent = `Results: ${run.nominal ? "nominal solve" : `solve ${run.number}, ${count(run.n_changes, "change")}`}`;
    $("run-shown").classList.toggle("changed", !run.nominal);
  }
  if ($("history").hidden) return;
  const copy = el("button", {
    type: "button", id: "copy-changes", title: "Copy the changes as Python code, for Model.solve", onclick: copyChanges, disabled: !changes.length,
  }, el("span", { textContent: "Copy" }));
  $("history-list").replaceChildren(
    el("h2", { textContent: "Changes from the file" }),
    el("div", { className: "tools" },
      button("Undo", undo ? `Undo: ${undo}` : "", () => step(true), { disabled: undo === null }),
      button("Redo", redo ? `Redo: ${redo}` : "", () => step(false), { disabled: redo === null }),
      copy, button("Reset all", "Go back to the file in everything. This can be undone.", attempt(resetAll), { disabled: !changes.length })),
    ...(changes.length ? [] : [el("p", { textContent: "None. The model is as in the file." })]),
    el("ul", {}, ...changes.slice(0, MAX_LISTED).map(changeRow)),
    ...(changes.length > MAX_LISTED ? [el("p", { textContent: `and ${(changes.length - MAX_LISTED).toLocaleString("en-US")} more` })] : []),
    el("h2", { textContent: "Solves" }),
    ...(runs.length ? [el("ul", { className: "runs" }, ...runs.map(runRow))] : [el("p", { textContent: "None yet." })]),
  );
  markLines();
  showComparison();
}
