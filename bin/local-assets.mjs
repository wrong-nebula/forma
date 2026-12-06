import { existsSync, realpathSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

export const MAX_IMPORT_BYTES = 32 * 1024 * 1024;

export function isInsideRoot(canonRoot, targetPath) {
  const rel = relative(canonRoot, targetPath);
  return rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel);
}

export function resolveWithDeepestAncestor(targetPath) {
  let cur = resolve(targetPath);
  const tail = [];
  while (!existsSync(cur)) {
    const parent = dirname(cur);
    if (parent === cur) break;
    tail.unshift(basename(cur));
    cur = parent;
  }
  return join(realpathSync(cur), ...tail);
}

function stripPipeComments(code) {
  let out = "";
  let quote = null;
  let escaped = false;
  let inComment = false;
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (inComment) {
      if (ch === "\n") {
        inComment = false;
        out += ch;
      }
      continue;
    }
    if (quote) {
      out += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      out += ch;
    } else if (ch === "#") {
      inComment = true;
    } else {
      out += ch;
    }
  }
  return out;
}

export async function preloadLocalAssets(session, code, opts = {}) {
  if (typeof code !== "string" || !code) return;
  const allowImport = opts.allowImport !== false;
  const importDir = opts.importDir || null;
  let canonImportRoot = null;
  if (allowImport && importDir) {
    try {
      canonImportRoot = realpathSync(importDir);
    } catch (err) {
      throw new Error(`invalid filesystem import root '${importDir}': ${err.message}`);
    }
  }
  const stripped = stripPipeComments(code);
  const re = /\b(?:load|import|load_scene|load_solid)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g;
  const seen = new Set();
  for (const m of stripped.matchAll(re)) {
    const key = m[1].trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    if (!allowImport) {
      throw new Error(`filesystem import disabled in sandboxed mode; cannot load '${key}'`);
    }
    let realTarget = null;
    if (canonImportRoot) {
      try {
        realTarget = resolveWithDeepestAncestor(key);
      } catch (err) {
        throw new Error(`cannot resolve import path '${key}': ${err.message}`);
      }
      if (!isInsideRoot(canonImportRoot, realTarget)) {
        throw new Error(
          `filesystem import path '${key}' escapes allowed directory '${importDir}'`
        );
      }
    }
    const diskPath = canonImportRoot ? realTarget : key;
    let st;
    try {
      st = await stat(diskPath);
    } catch {
      // Let Forma's own load() report missing/invalid files cleanly
      continue;
    }
    if (!st.isFile()) continue;
    if (st.size > MAX_IMPORT_BYTES) {
      throw new Error(`asset '${key}' exceeds max size (${MAX_IMPORT_BYTES} bytes)`);
    }
    let bytes;
    try {
      bytes = await readFile(diskPath);
    } catch {
      continue;
    }
    if (bytes.byteLength > MAX_IMPORT_BYTES) {
      throw new Error(`asset '${key}' exceeds max size (${MAX_IMPORT_BYTES} bytes)`);
    }
    session.insertAsset(key, bytes);
  }
}
