// Animated GIF encoder: one palette of 255 colors for all frames, plus a fully transparent one.
// GIF has no partial transparency, so every pixel is either opaque or not there at all.

const CLEAR = 0x8000; // transparent pixel of a reduced frame
const TRANSPARENT = 255; // its palette index
const nextTask = () => new Promise((resolve) => { setTimeout(resolve); });

export class Gif {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.frames = [];
    // Pixel count and summed color of each of the 2^15 colors with 5 bits per channel.
    this.count = new Float64Array(CLEAR);
    this.sum = new Float64Array(3 * CLEAR);
  }

  /**
   * Adds a frame of RGBA bytes. Pixels with an alpha below `threshold` become transparent; the
   * others become opaque, blended with white if `matte` is set.
   */
  add(rgba, threshold, matte) {
    const { count, sum } = this;
    const frame = new Uint16Array(this.width * this.height);
    for (let i = 0; i < frame.length; i++) {
      const a = rgba[4 * i + 3];
      if (a < threshold || a === 0) { frame[i] = CLEAR; continue; }
      let r = rgba[4 * i], g = rgba[4 * i + 1], b = rgba[4 * i + 2];
      if (matte && a < 255) {
        const t = a / 255;
        r = Math.round(255 + (r - 255) * t);
        g = Math.round(255 + (g - 255) * t);
        b = Math.round(255 + (b - 255) * t);
      }
      const c = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
      frame[i] = c;
      count[c]++;
      sum[3 * c] += r;
      sum[3 * c + 1] += g;
      sum[3 * c + 2] += b;
    }
    this.frames.push(frame);
  }

  /** Splits the colors in use into at most 255 groups; returns the palette and each color's index. */
  palette() {
    const { count, sum } = this;
    const mean = (c, k) => sum[3 * c + k] / count[c];
    const group = (colors) => {
      const best = { colors, error: 0, axis: 0, middle: 0, color: [0, 0, 0] };
      let n = 0;
      for (const c of colors) n += count[c];
      for (let k = 0; k < 3; k++) {
        let s = 0, squares = 0;
        for (const c of colors) { s += sum[3 * c + k]; squares += count[c] * mean(c, k) ** 2; }
        best.color[k] = n ? Math.round(s / n) : 0;
        const error = n ? squares - (s * s) / n : 0;
        if (error > best.error) Object.assign(best, { error, axis: k, middle: s / n });
      }
      return best;
    };
    const used = [];
    for (let c = 0; c < CLEAR; c++) if (count[c]) used.push(c);
    const groups = [group(used)];
    while (groups.length < TRANSPARENT) {
      const worst = groups.reduce((a, b) => (b.error > a.error ? b : a));
      const low = worst.colors.filter((c) => mean(c, worst.axis) <= worst.middle);
      const high = worst.colors.filter((c) => mean(c, worst.axis) > worst.middle);
      if (worst.error < 1e-3 || !low.length || !high.length) break;
      groups[groups.indexOf(worst)] = group(low);
      groups.push(group(high));
    }
    const table = new Uint8Array(3 * 256);
    const index = new Uint8Array(CLEAR + 1);
    index[CLEAR] = TRANSPARENT;
    groups.forEach((g, i) => {
      table.set(g.color, 3 * i);
      for (const c of g.colors) index[c] = i;
    });
    return { table, index };
  }

  /**
   * Encodes the frames in `order` (indices, may repeat), each shown for `delay` hundredths of a
   * second, as an endless loop. Lets the page run between frames and reports progress from 0 to 1.
   */
  async encode(order, delay, onProgress = () => {}) {
    const { width, height } = this;
    const { table, index } = this.palette();
    const word = (v) => [v & 255, v >> 8];
    const ascii = (s) => Array.from(s, (c) => c.charCodeAt(0));
    const parts = [
      new Uint8Array([...ascii("GIF89a"), ...word(width), ...word(height), 0xf7, TRANSPARENT, 0]), table,
      new Uint8Array([0x21, 0xff, 11, ...ascii("NETSCAPE2.0"), 3, 1, 0, 0, 0]),
    ];
    const encoded = new Map();
    // Clear each frame before the next one, or it would show through the transparent pixels.
    const header = new Uint8Array([
      0x21, 0xf9, 4, (2 << 2) | 1, ...word(delay), TRANSPARENT, 0,
      0x2c, 0, 0, 0, 0, ...word(width), ...word(height), 0, 8,
    ]);
    for (const [i, f] of order.entries()) {
      if (!encoded.has(f)) {
        encoded.set(f, compress(this.frames[f], index));
        onProgress((i + 1) / order.length);
        await nextTask();
      }
      parts.push(header, encoded.get(f));
    }
    parts.push(new Uint8Array([0x3b]));
    return new Blob(parts, { type: "image/gif" });
  }
}

const children = new Uint16Array(4096 * 256); // code of a known sequence plus one more pixel, or 0

/** LZW data of one frame, in blocks of at most 255 bytes. */
function compress(frame, index) {
  const RESET = 256, END = 257;
  let out = new Uint8Array(1 << 16), length = 1, block = 0; // `block` is where its size goes
  let bits = 0, bitCount = 0, size = 9, next = END + 1;
  const used = [];
  const byte = (b) => {
    if (length + 2 > out.length) { const grown = new Uint8Array(2 * out.length); grown.set(out); out = grown; }
    out[length++] = b;
    if (length - block === 256) { out[block] = 255; block = length++; }
  };
  const write = (code) => {
    bits |= code << bitCount;
    bitCount += size;
    while (bitCount >= 8) { byte(bits & 255); bits >>>= 8; bitCount -= 8; }
  };
  write(RESET);
  let current = index[frame[0]];
  for (let i = 1; i < frame.length; i++) {
    const pixel = index[frame[i]];
    const key = (current << 8) | pixel;
    if (children[key]) { current = children[key]; continue; }
    write(current);
    if (next < 4096) {
      if (next === 1 << size) size++;
      children[key] = next++;
      used.push(key);
    } else {
      write(RESET);
      for (const k of used) children[k] = 0;
      used.length = 0;
      size = 9;
      next = END + 1;
    }
    current = pixel;
  }
  write(current);
  // The decoder adds one more sequence for that code, which can make the last one wider.
  if (next === 1 << size && size < 12) size++;
  write(END);
  if (bitCount > 0) byte(bits & 255);
  for (const k of used) children[k] = 0;
  out[block] = length - block - 1;
  // An empty last block is the terminator already.
  if (out[block] > 0) { if (length === out.length) { const grown = new Uint8Array(length + 1); grown.set(out); out = grown; } out[length++] = 0; }
  return out.slice(0, length);
}
