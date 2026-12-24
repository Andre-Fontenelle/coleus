// Changing the solution settings and the values on cards: the lists that the palette offers for it.
// A command is described in palette.js.

import { cardNumber, count, isScientific, num, withHash } from "./common.js";
import { getJson } from "./data.js";
import { app, canSolve, state } from "./state.js";

/** Lets `change` alter a copy of the settings, and keeps it. Throws if it is not valid. */
export async function edit(change) {
  const settings = structuredClone(state.info.model.settings);
  await change(settings);
  return app.changeSettings(settings);
}
/** The changed values of the card `title` in `settings`, to add to. */
const valuesIn = (settings, title) => ((settings.cards ??= {})[title] ??= {});

export const solveNow = (available = canSolve) => ({ title: "Solve now", words: "run", available, run: () => app.solve() });

/** A number as typed, also in the form 2.59-4. */
function parseNumber(typed) {
  const text = typed.trim().replace(/^([+-]?[\d.]+)([+-]\d+)$/, "$1e$2").replace(/d/i, "e");
  if (text === "" || !Number.isFinite(Number(text))) throw new Error(`"${typed}" is not a number.`);
  return Number(text);
}

const hertz = (v) => (v === null ? "no limit" : `${num(v)} Hz`);
const onOff = (v) => (v ? "On" : "Off");
const shorten = (v) => (v.length > 28 ? `${v.slice(0, 27)}…` : v || "none");
/** Name of each solve setting, and how its value is shown. */
export const SETTINGS = {
  modes: { title: "Number of modes (ND)", format: (v) => (v === null ? "all in range" : String(v)) },
  v1: { title: "Lowest frequency (V1)", format: hertz },
  v2: { title: "Highest frequency (V2)", format: hertz },
  wtmass: { title: "Mass factor (WTMASS)", format: num },
  coupmass: { title: "Mass matrix (COUPMASS)", format: (v) => (v ? "Coupled" : "Lumped") },
  autospc: { title: "Fix directions without stiffness (AUTOSPC)", format: onOff },
  k6rot: { title: "Shell drilling stiffness (K6ROT)", format: num },
  grdpnt: { title: "Mass reference point (GRDPNT)", format: (v) => (v > 0 ? `Grid #${v}` : v === -1 ? "Origin (-1)" : "Origin") },
  title: { title: "Title", format: shorten },
};
const isSetting = (key) => !["cards", "added", "copied"].includes(key);

/** The palette's list of settings, each with its value and, if changed, that of the deck. */
export function settingOptions() {
  const { settings, deck } = state.info.model;
  const inDeck = (key) => (deck[key].every((v) => v === deck[key][0]) ? deck[key][0] : undefined);
  const value = (key) => (key in settings ? settings[key] : inDeck(key));
  const setting = (key, words, how) => {
    const { title, format } = SETTINGS[key];
    const show = (v) => (v === undefined ? "varies by subcase" : format(v));
    const save = (v) => edit((all) => { all[key] = v; }).catch((e) => {
      throw new Error(e.message.replace(`${key} must`, `${title} must`));
    });
    return {
      title, words, changed: () => key in settings,
      detail: key in settings ? `${show(value(key))}  (file: ${show(inDeck(key))})` : show(value(key)),
      ...how(save, value(key)),
    };
  };
  const typed = (hint, parse = parseNumber) => (save, now) => ({
    input: { hint, value: () => (now === undefined || now === null ? "" : String(now)), save: (text) => save(parse(text)) },
  });
  const toggled = (save, now) => ({ stay: true, run: () => save(!now) });
  const orNothing = (text) => (text.trim() === "" ? null : parseNumber(text));
  return [
    setting("modes", "eigrl nd roots", typed("The lowest ones are found (EIGRL ND). Leave it empty for all in the frequency range.", orNothing)),
    setting("v1", "eigrl v1 range", typed("In Hz (EIGRL V1). Leave it empty for no limit.", orNothing)),
    setting("v2", "eigrl v2 range", typed("In Hz (EIGRL V2). Leave it empty for no limit.", orNothing)),
    setting("wtmass", "param wtmass weight", typed("Masses are multiplied by it (PARAM,WTMASS).")),
    setting("coupmass", "param coupmass lumped coupled consistent", toggled),
    setting("autospc", "param autospc", toggled),
    setting("k6rot", "param k6rot", typed("PARAM,K6ROT.")),
    setting("grdpnt", "param grdpnt grid", typed("ID of a grid, or 0 for the origin (PARAM,GRDPNT). "
      + "-1 also is the origin, but leaves the mass properties out of the .f06 file.")),
    setting("title", "name", typed("Shown at the top of the page. Without one, the name of the file is.", (text) => text.trim())),
    {
      title: "Reset to the file's values", words: "undo", stay: true, available: () => Object.keys(settings).some(isSetting),
      run: () => edit((all) => { for (const key of Object.keys(all).filter(isSetting)) delete all[key]; }),
    },
    solveNow(),
  ];
}

// ---- editing cards ---------------------------------------------------------------------------

/** What to know about a value before changing it. */
const VALUE_HINTS = [
  [/^MAT1 /, /^G$/, "Used for torsion and transverse shear only."],
  [/^MAT2 /, /^G/, "Term of the stiffness matrix for the directions 1, 2 and 12 (shear). For MID3 of a PSHELL, G11, G12 and G22 are the "
    + "transverse shear moduli and the others must be 0."],
  [/^MAT9 /, /^G/, "Term of the stiffness matrix for x, y, z, xy, yz and zx, in this order, in the axes of CORDM of the PSOLID."],
  [/^PSHELL /, /^Z/, "For stresses only, so it does not change the modes."],
  [/^PELAS /, /^GE$/, "Damping, which does not change the modes."],
  [/^(CBAR|CBEAM|CBUSH) /, /^X/, "Part of the orientation vector, in basic axes."],
  [/^(CBAR|CBEAM) /, /^W/, "Offset of the end from its grid, in the displacement axes of the grid."],
  [/^(CBAR|CBEAM) /, /^P/, "Released directions of the end, such as 456."],
  [/^CONM2 /, /^X/, "Offset of the mass from its grid, in the axes of its CID."],
  [/^(CQUAD4|CTRIA3) /, /^T\d/, "Thickness at a corner. The element uses the average, and T of the PSHELL for blank corners."],
  [/^RBE/, /^(CM|REFC|C\d)/, "Directions from 1 to 6, such as 123."],
  [/^RBAR /, /^CN/, "Independent directions of the end, such as 123. CNA and CNB must have 6 in total."],
  [/^RBAR /, /^CM/, "Dependent directions of the end, such as 456. If CMA and CMB are blank, all that are not independent."],
];

/** The command that lists the values of the card `title`, such as "PSHELL 11", and of its materials. */
export function cardCommand(title) {
  let cards = null;
  const load = async () => { cards = await getJson(`/api/card/${title.replace(" ", "/")}`); };
  const status = () => {
    const { settings, incomplete, edited } = state.info.model;
    if (settings.added && title in settings.added) return title in incomplete ? "incomplete" : "new";
    if (settings.cards && title in settings.cards) return "changed";
    return edited.includes(title) ? "material changed" : "";
  };
  return {
    title: withHash(title), words: title.split(" ")[1], changed: () => status() !== "", detail: status, load, options: () => valueOptions(cards, load),
  };
}

const resetCards = {
  title: "Reset all properties, materials and elements", words: "undo file values remove new", stay: true,
  available: () => { const { cards, added } = state.info.model.settings; return Boolean(cards ?? added); },
  run: () => edit((all) => { delete all.cards; delete all.added; delete all.copied; }),
};

export const propertyOptions = () => [...state.info.model.properties.map(cardCommand), resetCards];
export const materialOptions = () => [...state.info.model.materials.map(cardCommand), resetCards];

/** Changed elements to list; any other can be found by its ID. */
const MAX_LISTED = 50;

/** The element with the typed ID. Without one, the selected element and those with changed values. */
export function elementOptions(typed) {
  const { mesh } = state;
  const listed = (e) => cardCommand(`${mesh.types[mesh.elem_type[e]]} ${mesh.elem_ids[e]}`);
  if (typed.trim()) return (app.matches(typed) ?? []).filter((m) => m.hit.element !== undefined).map((m) => listed(m.hit.element));
  const selected = state.selection?.element;
  const changed = state.info.model.edited.filter((t) => /^(C|RB)/.test(t)).slice(0, MAX_LISTED).flatMap((t) => app.matches(t) ?? []).map((m) => m.hit.element);
  return [...new Set([...(selected === undefined ? [] : [selected]), ...changed])].filter((e) => e >= 0).map(listed).concat(resetCards);
}

/** Types of the elements that can refer to the property `title`. */
const elementsOf = (title) => state.info.model.elements_of[title.split(" ")[0]];

/** Ranges of IDs typed as "1-50, 77" or "1 thru 50", or null if it is something else. */
function parseIds(typed) {
  const parts = typed.trim().toLowerCase().replace(/\s*(-|–|thru|to)\s*/g, "-").split(/[\s,;]+/).filter(Boolean);
  const ranges = parts.map((p) => /^(\d+)(?:-(\d+))?$/.exec(p)).map((m) => m && [Number(m[1]), Number(m[2] ?? m[1])]);
  return ranges.length && ranges.every(Boolean) ? ranges : null;
}

/** Which of the `ranges` have no element at all, in words. IDs that a range skips are normal. */
function missingIds(ranges) {
  const ids = new Set(state.mesh.elem_ids);
  const missing = ranges.filter(([from, to]) => (from === to ? !ids.has(from) : !state.mesh.elem_ids.some((id) => id >= from && id <= to)))
    .map(([from, to]) => (from === to ? `${from}` : `${from}–${to}`));
  if (!missing.length) return "";
  return `no element ${missing.slice(0, 5).join(", ")}${missing.length > 5 ? ` and ${missing.length - 5} more` : ""}`;
}

/** What the property `title` can be assigned to: the elements with the typed IDs, or all those of another property. */
function assignOptions(title, typed) {
  const { mesh } = state, { groups, of } = state.groups.property;
  const pid = Number(title.split(" ")[1]), name = withHash(title);
  const suits = mesh.types.map((type) => elementsOf(title).includes(type));
  const assign = (elements) => edit((all) => {
    for (const e of elements) valuesIn(all, `${mesh.types[mesh.elem_type[e]]} ${mesh.elem_ids[e]}`).PID = pid;
  });
  const out = [], last = [];
  const ranges = parseIds(typed);
  if (ranges) {
    const found = [];
    let others = 0, already = 0;
    mesh.elem_ids.forEach((id, e) => {
      if (!ranges.some(([from, to]) => id >= from && id <= to)) return;
      if (!suits[mesh.elem_type[e]]) others++;
      else if (groups[of[e]].name === name) already++;
      else found.push(e);
    });
    const left = [
      others && `${count(others, "element")} of other types left out`,
      already && `${already.toLocaleString("en-US")} already ${already === 1 ? "has" : "have"} it`,
      missingIds(ranges),
    ];
    if (left.some(Boolean) || found.length) {
      // The number can also be that of a property to replace, which then comes first.
      (found.length || already ? out : last).push({
        title: found.length ? `Change ${count(found.length, "element")}` : "Nothing to change", back: true, detail: left.filter(Boolean).join(", "),
        run: () => (found.length ? assign(found) : undefined),
      });
    }
  }
  const words = typed.trim().toLowerCase();
  const used = groups.filter((g) => g.count && g.name !== name && g.card && mesh.elem_type.some((t, e) => of[e] === g.index && suits[t]));
  for (const g of used.sort((a, b) => a.order - b.order)) {
    if (!g.name.toLowerCase().includes(words)) continue;
    const run = () => assign(Array.from(of.keys()).filter((e) => of[e] === g.index));
    out.push({ title: `All elements of ${g.name}`, back: true, detail: count(g.count, "element"), run });
  }
  return [...out, ...last];
}

/** How many elements have the property `title`. */
export const elementsWith = (title) => state.groups.property.groups.find((g) => g.name === withHash(title))?.count ?? 0;

/** The command that assigns the property `title` to elements. */
export const assignCommand = (title) => ({
  title: withHash(title), words: title.split(" ")[1], prompt: "Element IDs such as 1-50, 77, or a property to replace",
  detail: () => count(elementsWith(title), "element"),
  available: () => !(title in state.info.model.incomplete), search: (typed) => assignOptions(title, typed),
});

/** Cards that can be added, with what they are for. */
export const NEW_PROPERTIES = [
  ["PSHELL", "Shell"], ["PCOMP", "Composite shell"], ["PSOLID", "Solid"], ["PBAR", "CBAR"],
  ["PBEAM", "CBEAM"], ["PROD", "Rod"], ["PELAS", "Spring"], ["PBUSH", "CBUSH"],
];
export const NEW_MATERIALS = [["MAT1", "Isotropic"], ["MAT8", "Orthotropic shell"], ["MAT2", "Anisotropic shell"], ["MAT9", "Anisotropic solid"]];

/** The ID after the highest one of the cards `titles`. */
const nextId = (titles) => titles.reduce((a, title) => Math.max(a, Number(title.split(" ")[1])), 0) + 1;

/**
 * Adds the card `name` to `settings`, as a copy of the card `source` if there is one. The server copies all that the file has
 * on the card, also what cannot be edited, and the present values go on top. So a later change to the source does not
 * change the copy.
 */
async function addCard(settings, name, source) {
  const values = source ? (await getJson(`/api/card/${source.replace(" ", "/")}`))[0].values : [];
  (settings.added ??= {})[name] = name.startsWith("PCOMP") ? Math.max(1, values.filter((v) => /^Ply \d+ T$/.test(v.name)).length) : 0;
  const original = settings.copied?.[source] ?? (source in settings.added ? undefined : source);
  if (original) (settings.copied ??= {})[name] = original;
  // A new MAT1 has no G yet from which a blank E or NU could follow, so the copy gets the number.
  const value = (v) => v.value ?? (/^(E|NU)$/.test(v.name) ? v.implied : null);
  (settings.cards ??= {})[name] = Object.fromEntries(values.filter((v) => v.value !== null || v.can_be_blank).map((v) => [v.name, value(v)]));
}

/** New cards of each kind and copies of the `existing` ones. Goes on to the values, in the list of the command `editor()`. */
export function addOptions(kinds, existing, editor) {
  const add = (title, words, detail, card, source) => ({
    title, words, detail,
    input: {
      hint: `ID of the new ${card}.`, value: () => String(nextId(existing)),
      save: async (typed) => {
        const id = parseNumber(typed);
        if (!Number.isInteger(id) || id < 1) throw new Error("The ID must be a whole number above 0.");
        const name = `${card} ${id}`;
        await edit((all) => addCard(all, name, source));
        const command = cardCommand(name);
        await command.load();
        return [editor(), command];
      },
    },
  });
  return [
    ...kinds.map(([card, what]) => add(`New ${card}`, what, what, card)),
    ...existing.map((title) => add(`Copy ${withHash(title)}`, title.split(" ")[1], "", title.split(" ")[0], title)),
  ];
}

/** Takes a new card out again. */
export const removeCard = (name) => edit((all) => { delete all.added[name]; delete all.copied?.[name]; delete all.cards?.[name]; })
  .catch((e) => { throw new Error(`${withHash(name)} is still in use. ${e.message}`); });

/** The values on `cards`, which `load` reads again. */
function valueOptions(cards, load) {
  const change = async (alter) => { await edit(alter); await load(); };
  const { incomplete } = state.info.model;
  const row = ({ title: card, properties, elements, added }, own, v) => {
    const format = v.kind !== "number" ? String : (value) => cardNumber(card, v.name, value);
    const show = (value, implied) => (value ?? implied) === null ? "blank" : format(value ?? implied);
    // "auto" is a blank field for which the solver works out a number.
    const missing = v.value === null && Boolean(incomplete[card]?.some((names) => names.split(" or ").includes(v.name)));
    const now = missing ? "not set" : show(v.value, v.implied) + (v.value === null && v.implied !== null ? " auto" : "");
    const same = v.value === v.deck && v.implied === v.deck_implied;
    const set = (value) => change((all) => {
      const values = valuesIn(all, card);
      values[v.name] = value;
      // The first material of a new shell is for all it does; each can be changed after that.
      if (added && card.startsWith("PSHELL") && /^MID[1-3]$/.test(v.name) && !cards[0].values.some((o) => /^MID/.test(o.name) && o.value !== null)) {
        for (const name of ["MID1", "MID2", "MID3"]) values[name] = value;
      }
    });
    const command = {
      title: own ? v.name : `${v.name} (${withHash(card)})`, words: card,
      changed: () => !same || missing, detail: same ? now : `${now}  (file: ${show(v.deck, v.deck_implied)})`,
    };
    if (!["number", "digits"].includes(v.kind)) {
      const { materials, properties: all } = state.info.model;
      const targets = [...materials, ...all].filter((t) => v.kind.split(" or ").includes(t.split(" ")[0]));
      const status = (t, value) => (value === v.value ? "current" : value === v.deck ? "file" : cardCommand(t).detail());
      return {
        ...command, prompt: `${v.name === "PID" ? "Property" : "Material"} for ${v.name === "PID" ? withHash(card) : v.name}`,
        options: [
          ...targets.map((t) => {
            const id = Number(t.split(" ")[1]);
            return { title: withHash(t), words: String(id), back: true, detail: status(t, id), run: () => set(id) };
          }),
          ...(v.can_be_blank ? [{ title: "None (blank)", back: true, detail: v.value === null ? "current" : "", run: () => set(null) }] : []),
        ],
      };
    }
    const some = (n, one, many) => n && count(n, `${own ? "" : "other "}${one}`, `${own ? "" : "other "}${many}`);
    const users = [some(properties, "property", "properties"), some(elements, "CONROD", "CONRODs")].filter(Boolean).join(" and ");
    const hint = [
      VALUE_HINTS.find(([cardNames, name]) => cardNames.test(card) && name.test(v.name))?.[2],
      card.startsWith("MAT1 ") && v.name === "G" ? "Leave it empty to follow E and NU." : v.can_be_blank && "Leave it empty for a blank field.",
      users && `${withHash(card)} is ${own ? "" : "also "}used by ${users}, which change${properties + elements === 1 ? "s" : ""} too.`,
    ].filter(Boolean).join(" ");
    return {
      ...command,
      input: {
        hint, value: () => (v.value === null ? "" : isScientific(card, v.name) ? v.value.toExponential() : String(v.value)),
        save: (typed) => set(v.can_be_blank && typed.trim() === "" ? null : parseNumber(typed)),
      },
    };
  };
  const [{ title: name, added, plies, values }] = cards;
  const pid = values.find((v) => v.name === "PID");
  const property = pid && state.info.model.properties.find((t) => {
    const [card, id] = t.split(" ");
    return Number(id) === pid.value && pid.kind.split(" or ").includes(card);
  });
  const link = property && cardCommand(property);
  const edited = () => state.info.model.settings.cards ?? {};
  const fromFile = cards.filter((c) => !c.added);
  return [
    ...(added && name.startsWith("PCOMP") ? [{
      title: "Number of plies", detail: String(plies),
      input: {
        hint: "Plies are added or removed at the end, which is the top.", value: () => String(plies),
        save: async (typed) => {
          const n = parseNumber(typed);
          if (!Number.isInteger(n) || n < 1) throw new Error("The number of plies must be a whole number above 0.");
          await change((all) => {
            all.added[name] = n;
            // Plies that come back later are new ones, not those of the file. All values are listed, so nothing else is lost.
            if (n < plies) delete all.copied?.[name];
            for (const key of Object.keys(all.cards?.[name] ?? {})) if (Number(/^Ply (\d+) /.exec(key)?.[1]) > n) delete all.cards[name][key];
          });
        },
      },
    }] : []),
    ...cards.flatMap((card, i) => card.values.map((v) => row(card, i === 0, v))),
    ...(/^P/.test(name) ? [{ ...assignCommand(name), title: "Assign to elements", words: "apply pid use" }] : []),
    ...(link ? [{ ...link, words: "property", detail: () => link.detail() || "property" }] : []),
    {
      title: "Reset to the file's values", words: "undo", stay: true, available: () => fromFile.some((c) => c.title in edited()),
      run: () => change((all) => { for (const c of fromFile) delete all.cards?.[c.title]; }),
    },
    {
      title: `Remove ${withHash(name)}`, words: "delete undo", back: true, available: () => added,
      run: () => removeCard(name),
    },
    solveNow(() => canSolve() && Object.keys(incomplete).length === 0),
  ];
}

/** Lets the user choose another property for the element `title`, which has the property `current`. */
export function choosePid(title, current) {
  const { properties, incomplete } = state.info.model, type = title.split(" ")[0];
  const run = (p) => edit((all) => { valuesIn(all, title).PID = Number(p.split(" ")[1]); }).catch(app.showError);
  return {
    title: `Property of ${withHash(title)}`, prompt: `the property of ${withHash(title)}`,
    options: properties.filter((p) => elementsOf(p).includes(type) && !(p in incomplete))
      .map((p) => ({ title: withHash(p), words: p.split(" ")[1], detail: p === current ? "current" : "", run: () => run(p) })),
  };
}

/**
 * Lets the user choose another material for `field` of the card `owner`: a CONROD, or the property of
 * the element `title`. If more elements have that property, the change can be for this one only.
 */
export function chooseMid(owner, field, title, current) {
  const { materials, incomplete } = state.info.model;
  const kinds = /^(PSHELL|PCOMP) /.test(owner) ? ["MAT1", "MAT2", "MAT8"] : owner.startsWith("PSOLID ") ? ["MAT1", "MAT9"] : ["MAT1"];
  const users = owner === title ? 1 : elementsWith(owner) || 1;
  const run = (mid, alone) => edit(async (all) => {
    let target = owner;
    if (alone) {
      target = `${owner.split(" ")[0]} ${nextId(state.info.model.properties)}`;
      await addCard(all, target, owner);
      valuesIn(all, title).PID = Number(target.split(" ")[1]);
    }
    valuesIn(all, target)[field] = mid;
  }).catch(app.showError);
  const option = (m) => {
    const mid = Number(m.split(" ")[1]), row = { title: withHash(m), words: String(mid), detail: mid === current ? "current" : "" };
    if (users === 1) return { ...row, run: () => run(mid, false) };
    return {
      ...row, prompt: `Use ${withHash(m)} for`,
      options: [
        { title: `Only ${withHash(title)}`, detail: `gets a copy of ${withHash(owner)}`, run: () => run(mid, true) },
        { title: `All ${count(users, "element")} of ${withHash(owner)}`, run: () => run(mid, false) },
      ],
    };
  };
  return {
    title: `Material for ${field} of ${withHash(owner)}`, prompt: `the material for ${field} of ${withHash(owner)}`,
    options: materials.filter((m) => kinds.includes(m.split(" ")[0]) && !(m in incomplete)).map(option),
  };
}
