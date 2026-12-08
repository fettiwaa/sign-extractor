#!/usr/bin/env node
// Drag-and-drop web UI for the signature extractor.
//   node server.js            -> http://localhost:4321
//   PORT=8080 node server.js  -> custom port
// Listens on this computer only (127.0.0.1); files never leave it except the
// page images sent to Claude when AI detection is on.

import http from "node:http";
import fs from "node:fs/promises";
import path from "node:path";
import { exec } from "node:child_process";
import { fileURLToPath } from "node:url";
import { extractFromFile } from "./extract.js";

const PORT = Number(process.env.PORT) || 4321;
const MAX_UPLOAD = 50 * 1024 * 1024;
const here = path.dirname(fileURLToPath(import.meta.url));

function send(res, status, body, type = "application/json") {
  res.writeHead(status, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(type === "application/json" ? JSON.stringify(body) : body);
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
  const url = new URL(req.url, `http://${req.headers.host}`);
  try {
    if (req.method === "GET" && url.pathname === "/") {
      return send(res, 200, await fs.readFile(path.join(here, "public", "index.html")), "text/html; charset=utf-8");
    }

    if (req.method === "POST" && url.pathname === "/api/extract") {
      const filename = decodeURIComponent(req.headers["x-filename"] || "upload");
      const data = await readBody(req);
      if (!data.length) return send(res, 400, { error: "Empty file" });

      const q = url.searchParams;
      const options = {
        ai: q.get("ai") !== "0",
        color: q.get("color") || "original",
        threshold: q.get("threshold") ? Number(q.get("threshold")) : null,
        padding: q.get("padding") ? Number(q.get("padding")) : 10,
      };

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
    const msg = /unsupported image format|Input buffer/i.test(err.message) ? "Not a supported image or PDF" : err.message;
    send(res, err.status || 500, { error: msg });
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
