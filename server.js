#!/usr/bin/env node
// Drag-and-drop web UI for the signature extractor.
//   node server.js            -> http://localhost:4321
//   PORT=8080 node server.js  -> custom port
// Listens on this computer only (127.0.0.1); files never leave it except the
// page images sent to Claude when AI detection is on.
//
// Other websites open in your browser can reach localhost too, so every request
// is checked: the Host must be this server (blocks DNS rebinding), a cross-site
// Origin is refused, and uploads need a token that changes on every launch and
// is only given to the page this server serves.

import http from "node:http";
import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { exec } from "node:child_process";
import { fileURLToPath } from "node:url";
import { extractFromFile, validateOptions, DEFAULTS } from "./extract.js";

const PORT = Number(process.env.PORT) || 4321;
const MAX_UPLOAD = 50 * 1024 * 1024;
const here = path.dirname(fileURLToPath(import.meta.url));

const TOKEN = crypto.randomBytes(24).toString("hex");
const ALLOWED_HOSTS = new Set([`localhost:${PORT}`, `127.0.0.1:${PORT}`]);
const ALLOWED_ORIGINS = new Set([...ALLOWED_HOSTS].map((h) => `http://${h}`));

function send(res, status, body, type = "application/json") {
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(type === "application/json" ? JSON.stringify(body) : body);
}

function tokenMatches(value) {
  const given = Buffer.from(String(value ?? ""));
  const expected = Buffer.from(TOKEN);
  return given.length === expected.length && crypto.timingSafeEqual(given, expected);
}

function decodeFilename(raw) {
  try {
    return decodeURIComponent(raw || "upload");
  } catch {
    return "upload";
  }
}

async function readBody(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_UPLOAD) throw Object.assign(new Error("File is larger than 50 MB"), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

const server = http.createServer(async (req, res) => {
  try {
    if (!ALLOWED_HOSTS.has(req.headers.host)) return send(res, 403, { error: "Forbidden host" });
    const origin = req.headers.origin;
    if (origin && !ALLOWED_ORIGINS.has(origin)) return send(res, 403, { error: "Forbidden origin" });
    const url = new URL(req.url, `http://${req.headers.host}`);

    if (req.method === "GET" && url.pathname === "/") {
      const html = await fs.readFile(path.join(here, "public", "index.html"), "utf8");
      return send(res, 200, html.replace("__API_TOKEN__", TOKEN), "text/html; charset=utf-8");
    }

    if (req.method === "POST" && url.pathname === "/api/extract") {
      if (!tokenMatches(req.headers["x-token"])) {
        return send(res, 403, { error: "Missing or outdated token. Reload the page (the server was restarted)." });
      }
      const q = url.searchParams;
      const ai = q.get("ai") ?? "1";
      if (ai !== "0" && ai !== "1") return send(res, 400, { error: `ai must be 0 or 1, got "${ai}"` });
      // Validate before reading the upload, so bad settings fail fast.
      const options = validateOptions({
        ...DEFAULTS,
        ai: ai === "1",
        color: q.get("color") ?? "original",
        threshold: q.get("threshold"),
        padding: q.get("padding"),
      });

      const filename = decodeFilename(req.headers["x-filename"]);
      const data = await readBody(req);
      if (!data.length) return send(res, 400, { error: "Empty file" });

      const logs = [];
      const results = await extractFromFile(data, filename, options, (level, message) => logs.push({ level, message }));
      console.log(`${filename}: ${results.length} signature(s)`);
      return send(res, 200, {
        logs,
        results: results.map(({ name, png }) => ({ name, dataUrl: "data:image/png;base64," + png.toString("base64") })),
      });
    }

    send(res, 404, { error: "Not found" });
  } catch (err) {
    console.error(err);
    const unsupported = /unsupported image format|Input buffer/i.test(err.message);
    const msg = unsupported ? "Not a supported image or PDF" : err.message;
    send(res, err.status || (unsupported ? 400 : 500), { error: msg });
  }
});

server.listen(PORT, "127.0.0.1", () => {
  const link = `http://localhost:${PORT}`;
  console.log(`Signature extractor running at ${link}  (Ctrl+C to stop)`);
  if (!process.env.NO_OPEN) {
    const cmd = process.platform === "win32" ? `start "" "${link}"` : process.platform === "darwin" ? `open ${link}` : `xdg-open ${link}`;
    exec(cmd, () => {});
  }
});
