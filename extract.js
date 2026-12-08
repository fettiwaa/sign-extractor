#!/usr/bin/env node
// Signature extractor: finds signatures in images/PDFs and saves them as
// transparent-background PNGs.
//
//   node extract.js <file...> [options]
//
// Options:
//   -o, --out <dir>        Output folder (default: ./output)
//   --no-ai                Skip Claude detection; clean up the whole image instead
//   --color <hex|original> Ink colour of the result (default: original ink colour)
//   --threshold <0-255>    Force the ink/background cut-off (default: automatic)
//   --padding <px>         Transparent margin around the result (default: 10)
//   --min-speck <px>       Remove dots smaller than this many pixels (default: auto)
//   --max-pages <n>        Refuse PDFs with more pages than this (default: 20)
//
// AI detection uses Claude (claude-opus-5-5) to locate each signature on a
// page, so a full document can be given. It needs credentials:
//   ant auth login        # or set ANTHROPIC_API_KEY
// Without credentials (or with --no-ai) the whole image is treated as the
// signature, which works for photos/scans that contain just the signature.

import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import Anthropic from "@anthropic-ai/sdk";

const MODEL = "claude-opus-5-5";
// Claude 4.7+ image limits; we resize to fit so returned coordinates map 1:1.
const MAX_EDGE = 2576;
const MAX_TOKENS_VISUAL = 4784;

// ------------------------------------------------------------ options ----

export const DEFAULTS = { ai: true, color: "original", threshold: null, padding: 10, minSpeck: null, maxPages: 20 };

// An error caused by the caller's input; the web server answers it with HTTP 400.
function inputError(message) {
  return Object.assign(new Error(message), { status: 400 });
}

// Checks every option and returns them normalised. Throws inputError on bad values.
export function validateOptions(o) {
  const int = (name, v, min, max) => {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(v);
    if (!Number.isInteger(n) || n < min || n > max) throw inputError(`${name} must be a whole number from ${min} to ${max}, got "${v}"`);
    return n;
  };
  if (o.color !== "original") parseHex(o.color);
  return {
    ...o,
    ai: Boolean(o.ai),
    threshold: int("threshold", o.threshold, 0, 255),
    padding: int("padding", o.padding, 0, 200) ?? DEFAULTS.padding,
    minSpeck: int("min-speck", o.minSpeck, 0, 100000),
    maxPages: int("max-pages", o.maxPages, 1, 1000) ?? DEFAULTS.maxPages,
  };
}

// ---------------------------------------------------------------- CLI ----

function parseArgs(argv) {
  const opts = { inputs: [], out: "output", ...DEFAULTS };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    if (a === "-o" || a === "--out") opts.out = next();
    else if (a === "--no-ai") opts.ai = false;
    else if (a === "--color") opts.color = next();
    else if (a === "--threshold") opts.threshold = next();
    else if (a === "--padding") opts.padding = next();
    else if (a === "--min-speck") opts.minSpeck = next();
    else if (a === "--max-pages") opts.maxPages = next();
    else if (a === "-h" || a === "--help") opts.help = true;
    else if (a.startsWith("-")) throw new Error(`Unknown option ${a}`);
    else opts.inputs.push(a);
  }
  return opts;
}

// -------------------------------------------------------------- input ----

// Yields { label, buffer } — one entry per image or PDF page. PDF pages are
// rendered one at a time, so a long PDF never sits in memory all at once.
async function* loadPages(data, filename, maxPages) {
  const base = path.basename(filename, path.extname(filename)).replace(/[^\p{L}\p{N}_.-]+/gu, "_") || "image";
  const isPdf = path.extname(filename).toLowerCase() === ".pdf" || data.subarray(0, 5).toString() === "%PDF-";
  if (!isPdf) {
    yield { label: base, buffer: data };
    return;
  }
  const { pdf } = await import("pdf-to-img");
  const doc = await pdf(data, { scale: 3 }); // ~216 dpi, enough for clean ink edges
  try {
    // Each page can mean one Claude call, so cap the count before rendering anything.
    if (doc.length > maxPages) throw inputError(`PDF has ${doc.length} pages; the limit is ${maxPages}. Split it, or use --max-pages on the command line.`);
    for (let n = 1; n <= doc.length; n++) yield { label: `${base}_p${n}`, buffer: await doc.getPage(n) };
  } finally {
    await doc.destroy();
  }
}

// ------------------------------------------------------ AI detection ----

function resizedSize(width, height) {
  const fits = (w, h) =>
    Math.ceil(w / 28) * 28 <= MAX_EDGE &&
    Math.ceil(h / 28) * 28 <= MAX_EDGE &&
    Math.ceil(w / 28) * Math.ceil(h / 28) <= MAX_TOKENS_VISUAL;
  if (fits(width, height)) return [width, height];
  if (height > width) {
    const [h, w] = resizedSize(height, width);
    return [w, h];
  }
  const aspect = width / height;
  let lo = 1, hi = width;
  while (lo + 1 < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (fits(mid, Math.max(Math.round(mid / aspect), 1))) lo = mid;
    else hi = mid;
  }
  return [lo, Math.max(Math.round(lo / aspect), 1)];
}

const BOX_SCHEMA = {
  type: "object",
  properties: {
    signatures: {
      type: "array",
      items: {
        type: "object",
        properties: {
          x_min: { type: "integer" },
          y_min: { type: "integer" },
          x_max: { type: "integer" },
          y_max: { type: "integer" },
        },
        required: ["x_min", "y_min", "x_max", "y_max"],
        additionalProperties: false,
      },
    },
  },
  required: ["signatures"],
  additionalProperties: false,
};

let client = null;

// Returns boxes in original-image pixels, or null if detection is unavailable.
async function detectSignatures(buffer, width, height) {
  client ??= new Anthropic();
  const [rw, rh] = resizedSize(width, height);
  const png = await sharp(buffer).flatten({ background: "#ffffff" }).resize(rw, rh, { fit: "fill" }).png().toBuffer();

  const response = await client.beta.messages.create({
    model: MODEL,
    max_tokens: 4000,
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default",
    output_config: { effort: "medium", format: { type: "json_schema", schema: BOX_SCHEMA } },
    messages: [
      {
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/png", data: png.toString("base64") } },
          {
            type: "text",
            text:
              `This image is ${rw}x${rh} pixels. Find every handwritten signature (including initials written as a signature). ` +
              `Ignore printed text, typed names, stamps, signature lines and form labels. ` +
              `For each signature give a tight bounding box in absolute pixel coordinates of this image ` +
              `(origin top-left) that contains all of its ink strokes. Return an empty list if there is none.`,
          },
        ],
      },
    ],
  });

  if (response.stop_reason === "refusal") throw new Error("Claude declined to analyse this image");
  const text = response.content.find((b) => b.type === "text")?.text;
  if (!text) throw new Error(`No answer from Claude (stop_reason: ${response.stop_reason})`);

  const sx = width / rw, sy = height / rh;
  const clamp = (v, max) => Math.min(Math.max(v, 0), max);
  return JSON.parse(text).signatures
    .map((b) => {
      const x0 = clamp(Math.min(b.x_min, b.x_max), rw) * sx, x1 = clamp(Math.max(b.x_min, b.x_max), rw) * sx;
      const y0 = clamp(Math.min(b.y_min, b.y_max), rh) * sy, y1 = clamp(Math.max(b.y_min, b.y_max), rh) * sy;
      // Pad generously: Claude's boxes can clip stroke ends; the cleanup step trims back down.
      const px = (x1 - x0) * 0.08 + 8, py = (y1 - y0) * 0.15 + 8;
      const left = Math.floor(clamp(x0 - px, width)), top = Math.floor(clamp(y0 - py, height));
      return {
        left,
        top,
        width: Math.ceil(clamp(x1 + px, width)) - left,
        height: Math.ceil(clamp(y1 + py, height)) - top,
      };
    })
    .filter((b) => b.width > 4 && b.height > 4);
}

// -------------------------------------------- background removal -------

function otsu(values) {
  const hist = new Array(256).fill(0);
  for (const v of values) hist[v]++;
  const total = values.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0, wB = 0, best = 0, threshold = 0;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    if (between > best) { best = between; threshold = t; }
  }
  return threshold;
}

// Estimate the paper brightness at every pixel (handles shadows / uneven light
// in phone photos): shrink, take a local max (removes ink), blur, scale back up.
async function paperLevel(gray, w, h) {
  const f = Math.max(4, Math.round(Math.max(w, h) / 150));
  const sw = Math.max(1, Math.round(w / f)), sh = Math.max(1, Math.round(h / f));
  const small = await sharp(gray, { raw: { width: w, height: h, channels: 1 } }).resize(sw, sh).raw().toBuffer();
  const r = 3;
  const maxed = Buffer.alloc(sw * sh);
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) {
      let m = 0;
      for (let dy = -r; dy <= r; dy++) {
        const yy = Math.min(sh - 1, Math.max(0, y + dy));
        for (let dx = -r; dx <= r; dx++) {
          const v = small[yy * sw + Math.min(sw - 1, Math.max(0, x + dx))];
          if (v > m) m = v;
        }
      }
      maxed[y * sw + x] = m;
    }
  return sharp(maxed, { raw: { width: sw, height: sh, channels: 1 } })
    .blur(2)
    .resize(w, h, { kernel: "cubic" })
    .raw()
    .toBuffer();
}

// Drop connected blobs smaller than minArea (dust, scanner noise) and blobs
// that never get properly dark (shadow / lighting haze).
function removeSpecks(alpha, w, h, minArea) {
  const seen = new Uint8Array(w * h);
  const stack = new Int32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (!alpha[i] || seen[i]) continue;
    let top = 0, count = 0, peak = 0;
    const members = [];
    stack[top++] = i;
    seen[i] = 1;
    while (top) {
      const p = stack[--top];
      members.push(p);
      count++;
      if (alpha[p] > peak) peak = alpha[p];
      const x = p % w, y = (p - x) / w;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const q = ny * w + nx;
          if (alpha[q] && !seen[q]) { seen[q] = 1; stack[top++] = q; }
        }
    }
    if (count < minArea || peak < 160) for (const p of members) alpha[p] = 0;
  }
}

function parseHex(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) throw inputError(`color must be "original" or a hex colour like #1a237e, got "${hex}"`);
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// Returns a PNG buffer with transparent background, or null if no ink found.
async function removeBackground(input, opts) {
  const { data: rgb, info } = await sharp(input).flatten({ background: "#ffffff" }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width: w, height: h } = info;
  const n = w * h;

  const gray = Buffer.alloc(n);
  for (let i = 0; i < n; i++) gray[i] = Math.round(0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]);
  const paper = await paperLevel(gray, w, h);

  // Ink darkness relative to local paper brightness, 0 (paper) .. 255 (black).
  const dark = Buffer.alloc(n);
  for (let i = 0; i < n; i++) dark[i] = Math.max(0, Math.min(255, Math.round(255 * (1 - gray[i] / Math.max(paper[i], 1)))));

  // Never let the cut-off fall into paper noise, even on near-blank crops.
  const t = opts.threshold ?? Math.max(otsu(dark), 30);
  const lo = t * 0.6, hi = Math.min(255, t * 1.4 + 20);

  const alpha = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const a = (dark[i] - lo) / (hi - lo);
    alpha[i] = a <= 0 ? 0 : a >= 1 ? 255 : Math.round(a * 255);
  }
  // Faint pixels are only real if they sit on the edge of solid ink (anti-aliased
  // stroke borders); faint areas on their own are shadows or lighting haze.
  const strongNear = new Uint8Array(n);
  const R = 2;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (alpha[y * w + x] < 160) continue;
      for (let dy = -R; dy <= R; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -R; dx <= R; dx++) {
          const xx = x + dx;
          if (xx >= 0 && xx < w) strongNear[yy * w + xx] = 1;
        }
      }
    }
  for (let i = 0; i < n; i++) if (!strongNear[i]) alpha[i] = 0;

  removeSpecks(alpha, w, h, opts.minSpeck ?? Math.max(6, Math.round((w * h) / 40000)));

  // Bounding box of what's left.
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (alpha[y * w + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) return null;

  const fixed = opts.color === "original" ? null : parseHex(opts.color);
  const pad = Math.max(0, opts.padding | 0);
  const ow = x1 - x0 + 1 + pad * 2, oh = y1 - y0 + 1 + pad * 2;
  const out = Buffer.alloc(ow * oh * 4); // starts fully transparent
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++) {
      const i = y * w + x;
      const A = alpha[i];
      if (!A) continue;
      const o = ((y - y0 + pad) * ow + (x - x0 + pad)) * 4;
      for (let c = 0; c < 3; c++) {
        let v;
        if (fixed) v = fixed[c];
        else {
          // Undo blending with white paper so soft edges keep the ink colour, not a grey halo.
          const a = A / 255;
          v = Math.round((rgb[i * 3 + c] - 255 * (1 - a)) / a);
        }
        out[o + c] = Math.max(0, Math.min(255, v));
      }
      out[o + 3] = A;
    }
  return sharp(out, { raw: { width: ow, height: oh, channels: 4 } }).png().toBuffer();
}

// ----------------------------------------------------------- pipeline ----

// Extract every signature from one file (image or PDF).
// Returns [{ name, png }]. log(level, message) receives progress notes.
export async function extractFromFile(data, filename, options = {}, log = () => {}) {
  const opts = validateOptions({ ...DEFAULTS, ...options });
  const results = [];
  // Checked per file, so signing in while the server runs takes effect on the next upload.
  let aiDisabled = false;

  for await (const { label, buffer } of loadPages(data, filename, opts.maxPages)) {
    const meta = await sharp(buffer).metadata();
    let regions = null;

    if (opts.ai && !aiDisabled) {
      try {
        regions = await detectSignatures(buffer, meta.width, meta.height);
        log("info", `${label}: Claude found ${regions.length} signature(s)`);
      } catch (err) {
        if (err instanceof Anthropic.AuthenticationError || err instanceof Anthropic.CredentialsError) {
          log("warn", "No working Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY). Continuing without AI detection.");
          aiDisabled = true;
        } else {
          log("warn", `${label}: AI detection failed (${err.message}); using whole image.`);
        }
        regions = null;
      }
    }

    if (regions && !regions.length) continue;
    const crops = regions ?? [null];
    let k = 1;
    for (const region of crops) {
      const piece = region ? await sharp(buffer).extract(region).toBuffer() : buffer;
      const png = await removeBackground(piece, opts);
      if (!png) {
        log("warn", `${label}: no ink found${region ? " in detected area" : ""}`);
        continue;
      }
      const name = crops.length > 1 ? `${label}_sig${k++}.png` : `${label}_signature.png`;
      results.push({ name, png });
    }
  }
  return results;
}

// --------------------------------------------------------------- main ----

// Adds _2, _3, ... when two inputs in one run would produce the same file name
// (a/scan.png and b/scan.png, or scan.png and scan.jpg). Case-insensitive, as on Windows.
function uniqueName(name, used) {
  const ext = path.extname(name), stem = name.slice(0, name.length - ext.length);
  let candidate = name;
  for (let k = 2; used.has(candidate.toLowerCase()); k++) candidate = `${stem}_${k}${ext}`;
  used.add(candidate.toLowerCase());
  return candidate;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help || !args.inputs.length) {
    console.log("Usage: node extract.js <image-or-pdf...> [-o outdir] [--no-ai] [--color original|#hex] [--threshold 0-255] [--padding 0-200] [--min-speck px] [--max-pages n]");
    console.log("   or: node server.js   (drag-and-drop web UI)");
    process.exit(args.help ? 0 : 1);
  }
  const opts = { ...validateOptions(args), inputs: args.inputs, out: args.out };
  await fs.mkdir(opts.out, { recursive: true });

  const log = (level, msg) => (level === "warn" ? console.warn("! " + msg) : console.log("• " + msg));
  const used = new Set();
  let saved = 0;
  for (const file of opts.inputs) {
    let results;
    try {
      results = await extractFromFile(await fs.readFile(file), file, opts, log);
    } catch (err) {
      console.error(`✗ ${file}: ${err.message}`);
      continue;
    }
    for (const { name, png } of results) {
      const dest = path.join(opts.out, uniqueName(name, used));
      await fs.writeFile(dest, png);
      console.log(`✓ ${dest}`);
      saved++;
    }
  }
  console.log(`
Done: ${saved} signature(s) saved to ${path.resolve(opts.out)}`);
}

// Run the CLI only when this file is executed directly (not when imported by server.js).
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((err) => {
    console.error(err.message ?? err);
    process.exit(1);
  });
}
