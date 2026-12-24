// Copying a picture of the view and saving the motion as a GIF.

import { compose, download, drawLegend } from "./capture.js";
import { $, count, el, short } from "./common.js";
import { NONE } from "./data.js";
import { Gif } from "./gif.js";
import { withoutPointing } from "./groups.js";
import { drawLabels, labels } from "./labels.js";
import { COLOR } from "./scene.js";
import { app, current, isRigid, isSolved, isUnstable, state, view } from "./state.js";

export const PERIOD = 2000; // ms per animation cycle
const GIF_FRAMES = 40; // per cycle; a multiple of 4
const GIF_SIZE = 1200; // pixels, of the longer side at most

/** What pictures have besides the view. */
const options = { caption: true, dark: false };
export const PICTURE_OPTIONS = [
  ["Caption", "caption", "title text model mode frequency"],
  ["Dark background", "dark", "transparent white black"],
].map(([title, key, words]) => (
  { title, words, stay: true, detail: () => (options[key] ? "On" : "Off"), run: () => { options[key] = !options[key]; } }));

/** The name of the model's file, without its extension. */
const modelName = () => (state.info.sweep?.file || state.info.model.file).replace(/\.[^.]*$/, "");

/** Such as "wing-mode-3.png". */
function fileName(extension) {
  const { subcases } = state.info;
  const parts = [modelName() || current().title || "model"];
  if (isSolved()) {
    if (subcases.length > 1) parts.push(state.sweep ? current().id : `subcase-${current().id}`);
    parts.push(`mode-${state.mode + 1}`);
  }
  return `${parts.join("-").replace(/[^\p{L}\p{N}._-]+/gu, "-")}.${extension}`;
}

/** Lines that say what is shown: the model, the mode, and whether it differs from the file. */
export function caption() {
  const { subcases, model } = state.info, { frequencies, title, name } = current();
  const mode = state.mode, run = model.runs.find((r) => r.shown);
  const changes = isSolved() ? run?.n_changes ?? 0 : model.changes.length;
  return [
    title,
    !isSolved() || !frequencies.length ? "" : [
      ...(state.sweep ? [state.sweep.at(state.subcase)] : subcases.length > 1 ? [`Subcase ${name}`] : []),
      `Mode ${mode + 1}`, isRigid() ? "Rigid body" : isUnstable() ? "Unstable" : `${short(frequencies[mode])} Hz`,
    ].join(", "),
    changes ? `Modified: ${count(changes, "change")} from the file` : "",
  ].filter(Boolean);
}

/** `compose` with the legend and what `options` add. */
function draw(ctx, legend, scale) {
  compose(ctx, [view.canvas, $("labels")], legend, scale, {
    background: options.dark ? getComputedStyle(document.body).backgroundColor : null, caption: options.caption ? caption() : [],
  });
}

/** Shows `text` on a button, and its own text again after a while if `done`. */
export function tell(button, text, done = false) {
  const label = button.querySelector("span");
  label.dataset.text ??= label.textContent;
  clearTimeout(Number(label.dataset.timer));
  label.textContent = text;
  button.classList.add("telling"); // shown also where the button is only an icon
  if (done) label.dataset.timer = setTimeout(() => { label.textContent = label.dataset.text; button.classList.remove("telling"); }, 2000);
}

/** Runs `make`. Among the colors of a result the selected element would look like a high value, so it is not marked. */
function forPicture(make) {
  const { uSelected, uColorMode } = view.uniforms, selected = uSelected.value;
  if (uColorMode.value !== COLOR.GROUP) uSelected.value = NONE;
  try {
    return withoutPointing(make);
  } finally {
    uSelected.value = selected;
    app.redraw();
  }
}

/** Copies the view as it is now. Saves it instead if the browser does not let the page copy. */
export async function copyImage() {
  const button = $("copy-image");
  const canvas = el("canvas", { width: view.canvas.width, height: view.canvas.height });
  const scale = canvas.width / $("view").clientWidth;
  forPicture(() => {
    view.render(); // the drawing buffer is empty once the browser has shown it
    draw(canvas.getContext("2d"), drawLegend($("legend"), $("view"), scale), scale);
  });
  const png = new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("The image is too large."))), "image/png");
  });
  try {
    // Safari only allows this right in the click, so the image is handed over as a promise.
    await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
    tell(button, "Copied", true);
  } catch {
    download(await png, fileName("png"));
    tell(button, "Saved", true);
  }
}

/** Saves one cycle of the motion, whatever shape is shown. Browsers cannot copy a GIF. */
export async function saveGif() {
  const button = $("save-gif");
  button.disabled = true;
  tell(button, "0 %");
  try {
    await new Promise((resolve) => { setTimeout(resolve, 30); }); // show that before the page is busy
    const name = fileName("gif");
    const gif = forPicture(captureCycle);
    // The way back shows the same frames. Start at the peak, which is what a still preview shows.
    const last = GIF_FRAMES / 2;
    const order = Array.from({ length: GIF_FRAMES }, (_, i) => Math.abs(last - i));
    download(await gif.encode(order, PERIOD / GIF_FRAMES / 10, (p) => tell(button, `${Math.round(100 * p)} %`)), name);
    tell(button, "Saved", true);
  } catch (e) {
    tell(button, "Failed", true);
    throw e;
  } finally {
    button.disabled = false;
  }
}

/** Frames from the lowest to the highest point of the motion. Runs in one go, so nothing can change meanwhile. */
function captureCycle() {
  const { clientWidth, clientHeight } = $("view");
  const scale = Math.min(1, GIF_SIZE / Math.max(clientWidth, clientHeight));
  const gif = new Gif(Math.round(clientWidth * scale), Math.round(clientHeight * scale));
  const ctx = el("canvas", { width: gif.width, height: gif.height }).getContext("2d", { willReadFrequently: true });
  const shape = document.querySelector('input[name="shape"]:checked');
  document.querySelector('input[name="shape"][value="animated"]').checked = true;
  try {
    app.applyColor(); // the legend differs for a moving shape
    const legend = drawLegend($("legend"), $("view"), scale);
    // See-through elements must not vanish: keep even the faintest, on white.
    const threshold = view.hasTransparent ? Math.min(128, view.lowestAlpha / 2) : 128;
    labels.stale = false;
    for (let i = 0; i <= GIF_FRAMES / 2; i++) {
      const phase = Math.sin(Math.PI * (2 * i / GIF_FRAMES - 0.5));
      app.drawModel(phase, phase);
      labels.time = -Infinity; // choose labels anew in every frame
      drawLabels(0, true);
      draw(ctx, legend, scale);
      gif.add(ctx.getImageData(0, 0, gif.width, gif.height).data, threshold, view.hasTransparent);
    }
  } finally {
    shape.checked = true;
    labels.time = 0;
    app.applyColor();
    app.relabel();
  }
  return gif;
}
