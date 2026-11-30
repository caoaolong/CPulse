/**
 * Minimal static + API server for profile-viz.
 * Serves UI from ./public and reads JSONL under <repo>/profiles.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(__dirname, "../..");
const PROFILES = path.join(REPO, "profiles");
const PUBLIC = path.join(__dirname, "public");
const PORT = Number(process.env.PORT || 5177);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

function send(res, status, body, headers = {}) {
  const data = typeof body === "string" || Buffer.isBuffer(body)
    ? body
    : JSON.stringify(body);
  res.writeHead(status, {
    "Cache-Control": "no-store",
    ...headers,
  });
  res.end(data);
}

function safeName(name) {
  if (!name || name.includes("..") || name.includes("/") || name.includes("\\")) {
    return null;
  }
  if (!name.endsWith(".jsonl")) return null;
  return name;
}

function listProfiles() {
  if (!fs.existsSync(PROFILES)) return [];
  return fs
    .readdirSync(PROFILES)
    .filter((f) => f.endsWith("-verbose.jsonl") || f.endsWith(".jsonl"))
    .map((name) => {
      const full = path.join(PROFILES, name);
      const st = fs.statSync(full);
      return {
        name,
        bytes: st.size,
        mtime: st.mtime.toISOString(),
      };
    })
    .sort((a, b) => (a.mtime < b.mtime ? 1 : -1));
}

function serveStatic(reqPath, res) {
  let rel = reqPath === "/" ? "/index.html" : reqPath;
  rel = decodeURIComponent(rel.split("?")[0]);
  const file = path.normalize(path.join(PUBLIC, rel));
  if (!file.startsWith(PUBLIC)) {
    send(res, 403, "forbidden");
    return;
  }
  if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    send(res, 404, "not found");
    return;
  }
  const ext = path.extname(file);
  send(res, 200, fs.readFileSync(file), {
    "Content-Type": MIME[ext] || "application/octet-stream",
  });
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host}`);

  if (url.pathname === "/api/profiles") {
    send(res, 200, { dir: PROFILES, files: listProfiles() }, {
      "Content-Type": "application/json; charset=utf-8",
    });
    return;
  }

  if (url.pathname.startsWith("/api/profiles/")) {
    const name = safeName(url.pathname.slice("/api/profiles/".length));
    if (!name) {
      send(res, 400, { error: "bad name" }, {
        "Content-Type": "application/json; charset=utf-8",
      });
      return;
    }
    const full = path.join(PROFILES, name);
    if (!fs.existsSync(full)) {
      send(res, 404, { error: "not found" }, {
        "Content-Type": "application/json; charset=utf-8",
      });
      return;
    }
    send(res, 200, fs.readFileSync(full, "utf8"), {
      "Content-Type": "text/plain; charset=utf-8",
    });
    return;
  }

  serveStatic(url.pathname, res);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`profile-viz  http://127.0.0.1:${PORT}`);
  console.log(`profiles dir ${PROFILES}`);
});
