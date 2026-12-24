// Command palette and keyboard shortcuts.
//
// A command is `{ title, run, options, search, load, prompt, input, stay, back, keys, words, detail, changed, available }`. It needs
// a title, and one of `run`, `options` and `input`:
//   title      text in the list, or a function that returns it
//   run        called without arguments
//   options    commands to choose from in a second list, which may have shortcuts of their own, or a
//              function that returns them. An option can have options of its own.
//   search     function that returns the options for a typed text, instead of `options`, if there are
//              too many to list
//   load       async function to call before `options` are listed
//   prompt     what to type while the options are listed, if it is not the title
//   input      asks for a text: `{ value, hint, save }`, with functions for the text to start from and
//              for what to do with the new one. If `save` throws, its message is shown instead of closing.
//              It can return the commands that lead to another list to show next.
//   stay       true to keep the list open after `run`, for example to change more
//   back       true to return to the list before this one after `run`, for options that set a value
//   keys       shortcut such as "Mod+Shift+O"; "Mod" is Cmd on a Mac and Ctrl elsewhere. The last
//              part is a `KeyboardEvent.key`. Setting it is all it takes to add a shortcut.
//   words      more words to find it by
//   detail     text at the right of the title, or a function that returns it
//   changed    function that returns true to highlight the detail
//   available  function that returns false while the command cannot be used

const MAC = /^(Mac|iP)/.test(navigator.platform);
const SYMBOLS = { ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", " ": "Space" };

const text = (value) => (typeof value === "function" ? value() : value);
const usable = (command) => command.available?.() ?? true;

/** A shortcut as people write it on this system: "⌘K" or "Ctrl+K". */
export function describeKeys(keys) {
  const parts = keys.split("+"), key = parts.pop();
  const names = MAC ? { Mod: "⌘", Shift: "⇧", Alt: "⌥" } : { Mod: "Ctrl", Shift: "Shift", Alt: "Alt" };
  return [...parts.map((p) => names[p]), SYMBOLS[key] ?? key].join(MAC ? "" : "+");
}

function pressed(event, keys) {
  const parts = keys.split("+"), key = parts.pop();
  const [mod, other] = MAC ? [event.metaKey, event.ctrlKey] : [event.ctrlKey, event.metaKey];
  return event.key.toLowerCase() === key.toLowerCase() && !other
    && mod === parts.includes("Mod") && event.shiftKey === parts.includes("Shift") && event.altKey === parts.includes("Alt");
}

/** The commands that contain every word typed, those with a title that starts with the text first. */
function filter(commands, typed) {
  const query = typed.trim().toLowerCase(), words = query.split(/\s+/);
  const rank = (command) => {
    const title = text(command.title).toLowerCase(), all = `${title} ${command.words ?? ""}`.toLowerCase();
    if (!words.every((w) => all.includes(w))) return null;
    if (title.startsWith(query)) return 0;
    if ((command.words ?? "").toLowerCase().split(" ").includes(query)) return 0.5;
    return words.every((w) => ` ${title}`.includes(` ${w}`)) ? 1 : 2;
  };
  return commands.map((command) => ({ command, rank: rank(command) })).filter((c) => c.rank !== null)
    .sort((a, b) => a.rank - b.rank).map((c) => c.command);
}

/**
 * Runs `dialog` as the palette. `search(typed)` returns further commands made for that text, listed
 * first. Returns `toggle`, which opens and closes it, for a command with the shortcut `openKeys`, and
 * `open`, which opens the list that a path of commands leads to, after loading it if needed.
 */
export function createPalette(dialog, commands, search, openKeys) {
  const input = dialog.querySelector("input"), list = dialog.querySelector('[role="listbox"]');
  const none = dialog.querySelector("p"), nothing = none.textContent;
  const placeholder = input.placeholder;
  const trail = document.createElement("nav");
  trail.setAttribute("aria-label", "Where this is");
  dialog.prepend(trail);
  let shown = [], active = 0;
  let path = []; // the commands that led to this list
  let parent = null; // the last of them, whose options are listed
  let asking = null; // the command whose input is being typed
  let busy = false;

  const activate = (i) => {
    active = i;
    [...list.children].forEach((row, k) => row.setAttribute("aria-selected", k === i));
    list.children[i]?.scrollIntoView({ block: "nearest" });
    if (shown.length) input.setAttribute("aria-activedescendant", `command-${i}`);
    else input.removeAttribute("aria-activedescendant");
  };
  const say = (message, error = false) => {
    none.textContent = message;
    none.className = error ? "error" : "";
    none.hidden = false;
  };
  /** The commands that led here, to go back to any of them. */
  const showTrail = () => {
    const names = [...path, ...(asking ? [asking] : [])].map((c) => text(c.title));
    trail.hidden = names.length === 0;
    trail.replaceChildren(...["Commands", ...names].map((name, i) => {
      if (i === names.length) return Object.assign(document.createElement("span"), { textContent: name });
      const onclick = () => { show(path.slice(0, i), names[i]); input.focus(); };
      return Object.assign(document.createElement("button"), { type: "button", textContent: name, onclick });
    }));
  };
  /** Lists the options of the last command in `to`, or all commands. Selects the one called `selected`. */
  const show = (to, selected) => {
    path = to;
    parent = path.at(-1) ?? null;
    asking = null;
    input.value = "";
    input.placeholder = parent ? parent.prompt ?? text(parent.title) : placeholder;
    showTrail();
    if (!dialog.open) dialog.showModal();
    update();
    activate(Math.max(0, shown.findIndex((c) => text(c.title) === selected)));
  };
  const ask = (command) => {
    asking = command;
    shown = [];
    list.replaceChildren();
    input.removeAttribute("aria-activedescendant");
    input.placeholder = text(command.title);
    input.value = command.input.value();
    input.select();
    say(`${command.input.hint} Enter saves, Esc closes.`);
    showTrail();
    if (!dialog.open) dialog.showModal();
  };
  /** Does `step`, then shows a list: this one, with the same command selected, or another. */
  const stay = async (step, to = path, selected = text((asking ?? shown[active]).title)) => {
    if (busy) return;
    busy = true;
    try {
      const next = await step();
      if (dialog.open) show(Array.isArray(next) ? next : to, selected);
    } catch (e) {
      say(e.message, true);
    } finally {
      busy = false;
    }
  };
  const run = (command) => {
    if (command.options || command.search) {
      const to = [...(dialog.open ? path : []), command];
      return command.load ? stay(command.load, to, "") : show(to);
    }
    if (command.input) return ask(command);
    if (command.back) return stay(command.run, path.slice(0, -1), text(parent.title));
    if (command.stay) return stay(command.run);
    dialog.close();
    command.run();
  };
  const span = (className, textContent) => Object.assign(document.createElement("span"), { className, textContent });
  const update = () => {
    const typed = input.value;
    if (parent?.search) shown = parent.search(typed).filter(usable);
    else if (parent) shown = filter(text(parent.options).filter(usable), typed);
    else shown = [...search(typed), ...filter(commands.filter(usable), typed)];
    list.replaceChildren(...shown.map((command, i) => {
      const row = Object.assign(document.createElement("div"), {
        id: `command-${i}`, role: "option", className: command.changed?.() ? "changed" : "", onclick: () => run(command),
      });
      row.append(span("title", text(command.title)));
      if (command.detail) row.append(span("detail", text(command.detail)));
      if (command.options || command.search) row.append(span("detail", "›"));
      if (command.keys) row.append(Object.assign(document.createElement("kbd"), { textContent: describeKeys(command.keys) }));
      // Only when the pointer moves: a list that changes under a resting pointer must not select.
      row.onpointermove = () => { if (active !== i) activate(i); };
      return row;
    }));
    say(parent ? "Nothing found. Press Backspace to go back." : nothing);
    none.hidden = shown.length > 0;
    activate(0);
  };
  const toggle = () => {
    if (dialog.open) dialog.close();
    else show([]);
  };

  input.oninput = () => { if (!asking) update(); };
  dialog.onkeydown = (e) => {
    if (asking) {
      if (e.key === "Backspace" && !input.value) show(path, text(asking.title));
      else if (e.key === "Enter" && !e.isComposing) stay(() => asking.input.save(input.value));
      else return;
      e.preventDefault();
      return;
    }
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step && shown.length) activate((active + step + shown.length) % shown.length);
    else if (e.key === "Backspace" && parent && !input.value) show(path.slice(0, -1), text(parent.title));
    else if (e.key === "Enter" && !e.isComposing) { if (shown[active]) run(shown[active]); }
    else return;
    e.preventDefault();
  };
  list.onpointerdown = (e) => e.preventDefault(); // keep the focus in the field
  dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); }; // outside of it

  // Before anything else sees the key: sliders use the arrows, and browsers go back or forward.
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && dialog.open && !e.isComposing) {
      e.preventDefault();
      e.stopPropagation();
      dialog.close();
      return;
    }
    const open = pressed(e, openKeys);
    // While the palette is open, keys such as Cmd+Left belong to its text field.
    const all = () => commands.flatMap((c) => [c, ...(Array.isArray(c.options) ? c.options : [])]);
    const command = open || dialog.open ? null : all().find((c) => c.keys && pressed(e, c.keys));
    if (!open && !command) return;
    e.preventDefault();
    e.stopPropagation();
    if (open) toggle();
    else if (usable(command)) run(command);
  }, true);
  const open = async (to) => {
    await to.at(-1).load?.();
    show(to);
  };
  return { toggle, open };
}
