// Command palette and keyboard shortcuts.
//
// A command is `{ title, run, options, keys, words, detail, available }`. It needs a title, and either
// `run` or `options`:
//   title      text in the list, or a function that returns it
//   run        called without arguments
//   options    commands to choose from in a second list, which may have shortcuts of their own
//   keys       shortcut such as "Mod+Shift+O"; "Mod" is Cmd on a Mac and Ctrl elsewhere. The last
//              part is a `KeyboardEvent.key`. Setting it is all it takes to add a shortcut.
//   words      more words to find it by
//   detail     text at the right of the title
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
    return title.startsWith(query) ? 0 : words.every((w) => ` ${title}`.includes(` ${w}`)) ? 1 : 2;
  };
  return commands.map((command) => ({ command, rank: rank(command) })).filter((c) => c.rank !== null)
    .sort((a, b) => a.rank - b.rank).map((c) => c.command);
}

/**
 * Runs `dialog` as the palette. `search(typed)` returns further commands made for that text, listed
 * first. Returns the function that opens and closes it, for a command with the shortcut `openKeys`.
 */
export function createPalette(dialog, commands, search, openKeys) {
  const input = dialog.querySelector("input"), list = dialog.querySelector('[role="listbox"]');
  const none = dialog.querySelector("p"), nothing = none.textContent;
  const placeholder = input.placeholder;
  let shown = [], active = 0;
  let parent = null; // the command whose options are listed

  const activate = (i) => {
    active = i;
    [...list.children].forEach((row, k) => row.setAttribute("aria-selected", k === i));
    list.children[i]?.scrollIntoView({ block: "nearest" });
    if (shown.length) input.setAttribute("aria-activedescendant", `command-${i}`);
    else input.removeAttribute("aria-activedescendant");
  };
  /** Lists the options of `command`, or all commands if it is null. */
  const show = (command) => {
    parent = command;
    input.value = "";
    input.placeholder = command ? text(command.title) : placeholder;
    none.textContent = command ? "Nothing found. Press Backspace to go back." : nothing;
    if (!dialog.open) dialog.showModal();
    update();
  };
  const run = (command) => {
    if (command.options) return show(command);
    dialog.close();
    command.run();
  };
  const span = (className, textContent) => Object.assign(document.createElement("span"), { className, textContent });
  const update = () => {
    const typed = input.value;
    shown = parent ? filter(parent.options.filter(usable), typed) : [...search(typed), ...filter(commands.filter(usable), typed)];
    list.replaceChildren(...shown.map((command, i) => {
      const row = Object.assign(document.createElement("div"), { id: `command-${i}`, role: "option", onclick: () => run(command) });
      row.append(span("title", text(command.title)));
      if (command.detail) row.append(span("detail", text(command.detail)));
      if (command.options) row.append(span("detail", "›"));
      if (command.keys) row.append(Object.assign(document.createElement("kbd"), { textContent: describeKeys(command.keys) }));
      // Only when the pointer moves: a list that changes under a resting pointer must not select.
      row.onpointermove = () => { if (active !== i) activate(i); };
      return row;
    }));
    none.hidden = shown.length > 0;
    activate(0);
  };
  const toggle = () => {
    if (dialog.open) dialog.close();
    else show(null);
  };

  input.oninput = update;
  dialog.onkeydown = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step && shown.length) activate((active + step + shown.length) % shown.length);
    else if (e.key === "Backspace" && parent && !input.value) show(null);
    else if (e.key === "Enter" && !e.isComposing) { if (shown[active]) run(shown[active]); }
    else return;
    e.preventDefault();
  };
  list.onpointerdown = (e) => e.preventDefault(); // keep the focus in the field
  dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); }; // outside of it

  // Before anything else sees the key: sliders use the arrows, and browsers go back or forward.
  window.addEventListener("keydown", (e) => {
    const open = pressed(e, openKeys);
    // While the palette is open, keys such as Cmd+Left belong to its text field.
    const command = open || dialog.open ? null : commands.flatMap((c) => [c, ...(c.options ?? [])]).find((c) => c.keys && pressed(e, c.keys));
    if (!open && !command) return;
    e.preventDefault();
    e.stopPropagation();
    if (open) toggle();
    else if (usable(command)) run(command);
  }, true);
  return toggle;
}
