/**
 * forma-3d — Zero-dependency pure-WASM JavaScript/Node.js API for Forma
 * (a 1.2 MB pure-Rust rewrite of headless Blender built for AI agents).
 */

import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_WASM_PATH = join(__dirname, "..", "wasm", "forma.wasm");

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

let cachedEnginePromise = null;

class FormaEngine {
  constructor(instance) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
  }

  _withUtf8(str, fn) {
    const bytes = encoder.encode(str ?? "");
    const ptr = this.exports.forma_alloc(bytes.length);
    try {
      if (bytes.length > 0) {
        new Uint8Array(this.memory.buffer, ptr, bytes.length).set(bytes);
      }
      return fn(ptr, bytes.length);
    } finally {
      this.exports.forma_dealloc(ptr, bytes.length);
    }
  }

  _readResultBytes() {
    const ptr = this.exports.forma_result_ptr();
    const len = this.exports.forma_result_len();
    const isErr = this.exports.forma_result_is_err() !== 0;
    const copy = new Uint8Array(this.memory.buffer, ptr, len).slice();
    if (isErr) {
      throw new Error(decoder.decode(copy));
    }
    return copy;
  }

  _readResultString() {
    return decoder.decode(this._readResultBytes());
  }

  /** Return the compact language reference (~355 tokens) or formal GBNF grammar. */
  spec({ dialect = "pipe", gbnf = false } = {}) {
    const d = dialect === "compact" ? 1 : 0;
    this.exports.forma_spec(d, gbnf ? 1 : 0);
    return this._readResultString();
  }

  /** Return progressive on-demand domain spec (`deform|curves|uv|remesh|scene`). */
  specTopic(topic) {
    return this._withUtf8(topic, (ptr, len) => {
      this.exports.forma_spec_topic(ptr, len);
      return this._readResultString();
    });
  }

  /** Create a stateful transactional 3D modeling session. */
  createSession() {
    const id = this.exports.forma_session_new();
    return new FormaSession(this, id);
  }
}

export class FormaSession {
  constructor(engine, id) {
    this._engine = engine;
    this._id = id;
    this._freed = false;
  }

  _checkOpen() {
    if (this._freed) {
      throw new Error("FormaSession has been freed");
    }
  }

  /** Evaluate Forma-Pipe (or compact) code transactionally; returns parsed Observation. */
  eval(code, { dialect = "pipe", strict = true } = {}) {
    this._checkOpen();
    const d = dialect === "compact" ? 1 : 0;
    this._engine._withUtf8(code, (ptr, len) => {
      this._engine.exports.forma_session_eval(this._id, ptr, len, d, strict ? 1 : 0);
    });
    return JSON.parse(this._engine._readResultString());
  }

  /** Inspect current scene state without mutating it. */
  inspect() {
    this._checkOpen();
    this._engine.exports.forma_session_inspect(this._id);
    return JSON.parse(this._engine._readResultString());
  }

  /** Copy-on-write state control: checkpoint | rollback | undo | reset. */
  tx(action, tag = "default") {
    this._checkOpen();
    return this._engine._withUtf8(action, (ap, al) =>
      this._engine._withUtf8(tag, (tp, tl) => {
        this._engine.exports.forma_session_tx(this._id, ap, al, tp, tl);
        return this._engine._readResultString();
      })
    );
  }

  /** Export bytes for .glb, .step, .3mf, .stl, .obj, .svg, or 4-view .png. */
  exportBytes(format, { part = "", size = 512 } = {}) {
    this._checkOpen();
    return this._engine._withUtf8(format, (ep, el) =>
      this._engine._withUtf8(part || "", (pp, pl) => {
        this._engine.exports.forma_session_export(this._id, ep, el, pp, pl, size >>> 0);
        return this._engine._readResultBytes();
      })
    );
  }

  /** Export all named scene parts as a multi-node glTF 2.0 (.glb) scene graph. */
  exportSceneBytes() {
    this._checkOpen();
    this._engine.exports.forma_session_export_scene(this._id);
    return this._engine._readResultBytes();
  }

  /** Compute MeshInvariants JSON for the current or named part. */
  invariants(part = "") {
    this._checkOpen();
    this._engine._withUtf8(part || "", (pp, pl) => {
      this._engine.exports.forma_session_invariants(this._id, pp, pl);
    });
    return JSON.parse(this._engine._readResultString());
  }

  /** Free session memory in the WASM heap. */
  free() {
    if (!this._freed) {
      this._freed = true;
      this._engine.exports.forma_session_free(this._id);
    }
  }
}

/** Load and instantiate the Forma WASM engine (cached after first call). */
export async function loadForma(wasmSource = DEFAULT_WASM_PATH) {
  if (wasmSource === DEFAULT_WASM_PATH && cachedEnginePromise) {
    return cachedEnginePromise;
  }
  const loader = (async () => {
    const bytes =
      wasmSource instanceof Uint8Array || wasmSource instanceof ArrayBuffer
        ? wasmSource
        : await readFile(wasmSource);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new FormaEngine(instance);
  })();
  if (wasmSource === DEFAULT_WASM_PATH) {
    cachedEnginePromise = loader.catch((error) => {
      cachedEnginePromise = null;
      throw error;
    });
    return cachedEnginePromise;
  }
  return loader;
}

/** One-shot helper: evaluate Forma-Pipe script and return Observation. */
export async function evalPipe(code, opts = {}) {
  const engine = await loadForma();
  const s = engine.createSession();
  try {
    return s.eval(code, opts);
  } finally {
    s.free();
  }
}

/** One-shot helper: evaluate script and export binary bytes (.glb/.step/.3mf/.stl/.obj/.svg/.png). */
export async function exportMesh(code, format = "glb", opts = {}) {
  const engine = await loadForma();
  const s = engine.createSession();
  try {
    s.eval(code, opts);
    return s.exportBytes(format, opts);
  } finally {
    s.free();
  }
}

/** One-shot helper: evaluate script and render a 4-view studio PNG (Uint8Array). */
export async function renderPng(code, size = 512, opts = {}) {
  return exportMesh(code, "png", { ...opts, size });
}

/** One-shot helper: evaluate script and render a 1200x900 engineering SVG blueprint string. */
export async function drawSvg(code, opts = {}) {
  const bytes = await exportMesh(code, "svg", opts);
  return decoder.decode(bytes);
}

/** Return the compact language reference or formal GBNF grammar. */
export async function getSpec(opts = {}) {
  const engine = await loadForma();
  return engine.spec(opts);
}

/** Return progressive on-demand domain spec (`deform|curves|uv|remesh|scene`). */
export async function getSpecTopic(topic) {
  const engine = await loadForma();
  return engine.specTopic(topic);
}
