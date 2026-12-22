// Pictures of the view: the model, its labels and the legend, on a transparent background.

/** The legend as `{ image, x, y, width, height }` in CSS pixels of `container`; null if it is hidden. */
export function drawLegend(legend, container, scale) {
  if (legend.hidden) return null;
  const origin = container.getBoundingClientRect(), box = legend.getBoundingClientRect();
  const image = document.createElement("canvas");
  image.width = Math.ceil(box.width * scale);
  image.height = Math.ceil(box.height * scale);
  const ctx = image.getContext("2d");
  ctx.scale(scale, scale);
  ctx.translate(-box.x, -box.y);
  const style = getComputedStyle(legend);
  ctx.beginPath();
  ctx.roundRect(box.x + 0.5, box.y + 0.5, box.width - 1, box.height - 1, parseFloat(style.borderTopLeftRadius));
  ctx.fillStyle = style.backgroundColor.replace(/rgba\((.+),[^,]+\)/, "rgb($1)"); // opaque
  ctx.fill();
  ctx.strokeStyle = style.borderTopColor;
  ctx.stroke();
  for (const c of legend.querySelectorAll("canvas")) {
    const r = c.getBoundingClientRect();
    ctx.drawImage(c, r.x, r.y, r.width, r.height);
  }
  for (const s of legend.querySelectorAll(".swatch")) {
    const r = s.getBoundingClientRect();
    ctx.fillStyle = s.style.background;
    ctx.fillRect(r.x, r.y, r.width, r.height);
  }
  const texts = document.createTreeWalker(legend, NodeFilter.SHOW_TEXT,
    (node) => (node.parentElement.closest("button") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT));
  const range = document.createRange();
  while (texts.nextNode()) {
    const node = texts.currentNode;
    const { fontWeight, fontSize, fontFamily, color } = getComputedStyle(node.parentElement);
    ctx.font = `${fontWeight} ${fontSize} ${fontFamily}`;
    ctx.fillStyle = color;
    // One entry per line the browser broke the text into.
    const lines = [];
    for (let i = 0; i < node.length; i++) {
      range.setStart(node, i);
      range.setEnd(node, i + 1);
      const r = range.getBoundingClientRect();
      const line = lines.at(-1);
      if (line && (r.width === 0 || Math.abs(r.y - line.y) < 2)) line.text += node.data[i];
      else lines.push({ text: node.data[i], x: r.x, y: r.y });
    }
    for (const { text, x, y } of lines) ctx.fillText(text, x, y + ctx.measureText(text).fontBoundingBoxAscent);
  }
  return { image, x: box.x - origin.x, y: box.y - origin.y, width: box.width, height: box.height };
}

/** Draws the canvases in `layers` over each other, and then the legend, on `ctx`; `scale` is its pixels per CSS pixel. */
export function compose(ctx, layers, legend, scale) {
  const { width, height } = ctx.canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.imageSmoothingQuality = "high";
  for (const layer of layers) ctx.drawImage(layer, 0, 0, width, height);
  if (legend) ctx.drawImage(legend.image, legend.x * scale, legend.y * scale, legend.width * scale, legend.height * scale);
}

export function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}
