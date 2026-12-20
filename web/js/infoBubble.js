/**
 * Shared NASTRAN DOF-set badge helpers and interactive (i) info-bubble popover.
 */

export function setBadgeClass(setName = "") {
  const s = setName.toLowerCase();
  if (s.startsWith("g-set") || s === "g") return "set-g";
  if (s.startsWith("m-set") || s === "m") return "set-m";
  if (s.startsWith("n-set") || s === "n") return "set-n";
  if (s.startsWith("s-set") || s === "s") return "set-s";
  if (s.startsWith("f-set") || s === "f") return "set-f";
  if (s.startsWith("o-set") || s === "o") return "set-o";
  if (s.startsWith("a-set") || s === "a") return "set-a";
  if (s.startsWith("r-set") || s === "r") return "set-r";
  if (s.startsWith("l-set") || s === "l") return "set-l";
  if (s.startsWith("h-set") || s === "h") return "set-h";
  return "set-default";
}

export function createSetBadge(setName) {
  const span = document.createElement("span");
  span.className = `set-badge ${setBadgeClass(setName)}`;
  span.textContent = setName;
  return span;
}

let pinnedAnchor = null;

function getPopoverEls() {
  return {
    pop: document.getElementById("info-popover"),
    title: document.getElementById("info-pop-title"),
    set: document.getElementById("info-pop-set"),
    body: document.getElementById("info-pop-body"),
    formula: document.getElementById("info-pop-formula"),
  };
}

export function showInfoPopover(anchorEl, { title, setName, description, formula = "" }) {
  const { pop, title: tEl, set: sEl, body: bEl, formula: fEl } = getPopoverEls();
  tEl.textContent = title;
  sEl.textContent = setName || "General";
  sEl.className = `set-badge ${setBadgeClass(setName || "")}`;
  bEl.textContent = description;

  if (formula) {
    fEl.textContent = formula;
    fEl.classList.remove("hidden");
  } else {
    fEl.classList.add("hidden");
  }

  pop.classList.remove("hidden");

  // Position near anchor while keeping inside viewport
  const rect = anchorEl.getBoundingClientRect();
  const popRect = pop.getBoundingClientRect();
  let left = rect.right + 8;
  let top = rect.top - 6;
  if (left + popRect.width > window.innerWidth - 12) {
    left = Math.max(12, rect.left - popRect.width - 8);
  }
  if (top + popRect.height > window.innerHeight - 12) {
    top = Math.max(12, window.innerHeight - popRect.height - 12);
  }
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

export function hideInfoPopover(force = false) {
  if (pinnedAnchor && !force) return;
  pinnedAnchor = null;
  const { pop } = getPopoverEls();
  pop.classList.add("hidden");
}

export function createInfoButton({ title, setName, description, formula = "" }) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "info-btn";
  btn.textContent = "i";
  btn.setAttribute("aria-label", `Info about ${title}`);

  btn.addEventListener("mouseenter", () => {
    if (!pinnedAnchor) showInfoPopover(btn, { title, setName, description, formula });
  });
  btn.addEventListener("mouseleave", () => {
    if (!pinnedAnchor) hideInfoPopover();
  });
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (pinnedAnchor === btn) {
      hideInfoPopover(true);
    } else {
      pinnedAnchor = btn;
      showInfoPopover(btn, { title, setName, description, formula });
    }
  });
  return btn;
}

// Dismiss pinned popover on outside click or Escape
document.addEventListener("click", () => hideInfoPopover(true));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") hideInfoPopover(true);
});
