import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { readFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { McpProcess, type McpToolReply } from "./mcp_client";

const BIN = resolve(import.meta.dir, "../../target/debug/sculta-mcp");

type Act =
  | { op: "eval"; code: string }
  | { op: "export"; ext: "glb" | "step" | "3mf" | "stl" | "obj" | "svg" | "png"; scene: boolean }
  | { op: "roundtrip"; ext: "glb" | "stl" | "obj" }
  | { op: "roundtrip_scene_glb" }
  | { op: "lint" }
  | { op: "inspect_part"; part: string };

interface PartMetrics {
  vol: number;
  size: [number, number, number];
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  raw: string;
}

interface Snap {
  parts: string[];
  partLines: Record<string, string>;
  metrics: Record<string, PartMetrics>;
  hasInstances: boolean;
  unit: string;
}

function parsePartMetrics(line: string): PartMetrics | null {
  const vm = line.match(/vol=([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/i);
  const bm = line.match(
    /bbox=\[([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\.\.\[([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]/,
  );
  const sm = line.match(/size=\[([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]/);
  if (!vm || !bm || !sm) return null;
  return {
    vol: Number(vm[1]),
    bboxMin: [Number(bm[1]), Number(bm[2]), Number(bm[3])],
    bboxMax: [Number(bm[4]), Number(bm[5]), Number(bm[6])],
    size: [Number(sm[1]), Number(sm[2]), Number(sm[3])],
    raw: line,
  };
}

function parseInspect(text: string): Snap {
  const parts: string[] = [];
  const partLines: Record<string, string> = {};
  const metrics: Record<string, PartMetrics> = {};
  let unit = "m";
  const unitMatch = text.match(/\bunit=([a-z]+)/);
  if (unitMatch) unit = unitMatch[1];
  for (const line of text.split("\n")) {
    const m = line.match(/^- ([a-zA-Z0-9_]+): (.+)$/);
    if (m) {
      parts.push(m[1]);
      partLines[m[1]] = m[2];
      const pm = parsePartMetrics(m[2]);
      if (pm) metrics[m[1]] = pm;
    }
  }
  parts.sort();
  return {
    parts,
    partLines,
    metrics,
    hasInstances: /\binsts=[1-9]/.test(text),
    unit,
  };
}

interface ExportCheckReply {
  reply: McpToolReply;
  bytesLen?: number;
  validFormat?: boolean;
  formatError?: string;
  srcPart?: string;
  srcMetrics?: PartMetrics | null;
  rtMetrics?: PartMetrics | null;
}

function validateFile(path: string, ext: string): { bytesLen: number; validFormat: boolean; formatError?: string } {
  const buf = readFileSync(path);
  const bytesLen = buf.length;
  if (bytesLen === 0) return { bytesLen, validFormat: false, formatError: "empty file" };

  if (ext === "glb") {
    if (buf.length < 20 || buf.subarray(0, 4).toString("ascii") !== "glTF") {
      return { bytesLen, validFormat: false, formatError: "bad glTF magic" };
    }
    const jsonLen = buf.readUInt32LE(12);
    const jsonText = buf.subarray(20, 20 + jsonLen).toString("utf8");
    if (/\bNaN\b|\bInfinity\b/i.test(jsonText)) {
      return { bytesLen, validFormat: false, formatError: "NaN/Infinity in glTF JSON" };
    }
    try {
      const doc = JSON.parse(jsonText);
      if (!Array.isArray(doc.meshes) || doc.meshes.length === 0) {
        return { bytesLen, validFormat: false, formatError: "glTF has no meshes" };
      }
      for (const acc of doc.accessors ?? []) {
        for (const arr of [acc.min, acc.max]) {
          if (Array.isArray(arr) && arr.some((n: any) => typeof n !== "number" || !Number.isFinite(n))) {
            return { bytesLen, validFormat: false, formatError: `non-finite accessor bounds: ${JSON.stringify(arr)}` };
          }
        }
      }
    } catch (e) {
      return { bytesLen, validFormat: false, formatError: `invalid glTF JSON: ${e}` };
    }
  } else if (ext === "step") {
    const txt = buf.toString("utf8");
    if (!txt.startsWith("ISO-10303-21;") || !txt.includes("END-ISO-10303-21;")) {
      return { bytesLen, validFormat: false, formatError: "missing ISO-10303-21 envelope" };
    }
    if (/\bNaN\b|\binf\b/i.test(txt)) {
      return { bytesLen, validFormat: false, formatError: "NaN/inf in STEP text" };
    }
    if (!txt.includes("CLOSED_SHELL") && !txt.includes("MANIFOLD_SOLID_BREP")) {
      return { bytesLen, validFormat: false, formatError: "STEP missing CLOSED_SHELL/MANIFOLD_SOLID_BREP" };
    }
  } else if (ext === "3mf") {
    if (buf.length < 4 || buf[0] !== 0x50 || buf[1] !== 0x4b || buf[2] !== 0x03 || buf[3] !== 0x04) {
      return { bytesLen, validFormat: false, formatError: "3MF missing ZIP signature" };
    }
  } else if (ext === "stl") {
    if (buf.length < 84) return { bytesLen, validFormat: false, formatError: "STL shorter than 84-byte header" };
    const tris = buf.readUInt32LE(80);
    if (tris === 0 || buf.length !== 84 + tris * 50) {
      return { bytesLen, validFormat: false, formatError: `STL length mismatch: tris=${tris}, len=${buf.length}` };
    }
  } else if (ext === "obj") {
    const txt = buf.toString("utf8");
    if (/\bNaN\b|\binf\b/i.test(txt)) {
      return { bytesLen, validFormat: false, formatError: "NaN/inf in OBJ" };
    }
    if (!/^v /m.test(txt) || !/^f /m.test(txt)) {
      return { bytesLen, validFormat: false, formatError: "OBJ missing vertices or faces" };
    }
  } else if (ext === "svg") {
    const txt = buf.toString("utf8");
    if (!txt.includes("<svg") || !txt.includes("</svg>")) {
      return { bytesLen, validFormat: false, formatError: "invalid SVG" };
    }
    if (/\bNaN\b|\binf\b/i.test(txt)) {
      return { bytesLen, validFormat: false, formatError: "NaN/inf in SVG" };
    }
  } else if (ext === "png") {
    if (buf.length < 24 || buf[0] !== 0x89 || buf[1] !== 0x50 || buf[2] !== 0x4e || buf[3] !== 0x47) {
      return { bytesLen, validFormat: false, formatError: "bad PNG magic" };
    }
  }

  return { bytesLen, validFormat: true };
}

interface App {
  proc: McpProcess;
  dir: string;
}

const geo = host<App, Act, ExportCheckReply, Snap>({
  async open(ctx) {
    const proc = new McpProcess(BIN);
    await proc.initialize();
    return { proc, dir: ctx.dataDir };
  },
  async act(app, a) {
    switch (a.op) {
      case "eval": {
        const reply = await app.proc.callTool("eval", { code: a.code, strict: true });
        return { reply };
      }
      case "export": {
        const outPath = join(app.dir, `out_${a.scene ? "scene" : "part"}.${a.ext}`);
        const args: Record<string, unknown> = { path: outPath, scene: a.scene };
        if (a.ext === "png") {
          args.size = 128;
          args.view = "iso";
        }
        const reply = await app.proc.callTool("export", args);
        if (reply.isError) return { reply };
        return { reply, ...validateFile(outPath, a.ext) };
      }
      case "roundtrip": {
        const outPath = join(app.dir, `rt.${a.ext}`);
        const before = parseInspect((await app.proc.callTool("inspect", {})).text);
        const srcPart = before.parts.includes("p") ? "p" : before.parts[0];
        const srcMetrics = srcPart ? before.metrics[srcPart] ?? null : null;
        const exp = await app.proc.callTool("export", { path: outPath, part: srcPart, scene: false });
        if (exp.isError) return { reply: exp, srcPart, srcMetrics };
        const check = validateFile(outPath, a.ext);
        if (!check.validFormat) return { reply: exp, ...check, srcPart, srcMetrics };
        const imp = await app.proc.callTool("eval", {
          code: `rt = load("${outPath}")`,
          strict: true,
        });
        const after = parseInspect((await app.proc.callTool("inspect", {})).text);
        return {
          reply: imp,
          ...check,
          srcPart,
          srcMetrics,
          rtMetrics: after.metrics["rt"] ?? null,
        };
      }
      case "roundtrip_scene_glb": {
        const outPath = join(app.dir, "rt_scene.glb");
        const before = parseInspect((await app.proc.callTool("inspect", {})).text);
        const srcPart = before.parts.includes("p") ? "p" : before.parts[0];
        const srcMetrics = srcPart ? before.metrics[srcPart] ?? null : null;
        const exp = await app.proc.callTool("export", { path: outPath, scene: true });
        if (exp.isError) return { reply: exp, srcPart, srcMetrics };
        const check = validateFile(outPath, "glb");
        if (!check.validFormat) return { reply: exp, ...check, srcPart, srcMetrics };
        // Load into a clean reset check? Or load_scene right into this scene!
        const imp = await app.proc.callTool("eval", {
          code: `load_scene("${outPath}")`,
          strict: true,
        });
        const after = parseInspect((await app.proc.callTool("inspect", {})).text);
        return {
          reply: imp,
          ...check,
          srcPart,
          srcMetrics,
          rtMetrics: srcPart ? after.metrics[srcPart] ?? null : null,
        };
      }
      case "lint": {
        const reply = await app.proc.callTool("inspect", { lint: true });
        return { reply };
      }
      case "inspect_part": {
        const reply = await app.proc.callTool("inspect", { part: a.part });
        return { reply };
      }
    }
  },
  async observe(app) {
    const res = await app.proc.callTool("inspect", {});
    return parseInspect(res.text);
  },
  async close(app) {
    await app.proc.close();
    rmSync(app.dir, { recursive: true, force: true });
  },
});

export default test<Act, Record<string, never>, { geo: typeof geo }>({
  id: "geometry-ops",
  maxSteps: 10,
  hosts: { geo },
  state: () => ({}),
  choices(w): Choice<Act>[] {
    const snap = w.snapshots.geo;
    const out: Choice<Act>[] = [
      // Varied primitives including curves, extrude2d, loft, revolve, pipe, thread, gear, text3d
      choice<Act>({ op: "eval", code: "p = box(2, 1.5, 1)" }, 2),
      choice<Act>({ op: "eval", code: "p = cyl(0.8, 2)" }, 2),
      choice<Act>({ op: "eval", code: "p = sphere(1)" }),
      choice<Act>({ op: "eval", code: "p = frustum(1.0, 0.5, 1.8)" }),
      choice<Act>({ op: "eval", code: "p = torus(1.2, 0.35)" }),
      choice<Act>({ op: "eval", code: "p = hollow_cyl(1.0, 0.6, 2.0)" }),
      choice<Act>({ op: "eval", code: "p = gear(12, module=0.2, h=0.4, bore=0.4)" }),
      choice<Act>({ op: "eval", code: 'p = text3d("B", height=1.0, depth=0.3)' }),
      choice<Act>({ op: "eval", code: "p = extrude2d([(0,0),(2,0),(2,1),(1,1),(1,2),(0,2)], 0.8)" }),
      choice<Act>({ op: "eval", code: "p = revolve([(0.4,0),(1.0,0),(0.8,1.2),(0.4,1.2)], segs=24)" }),
      choice<Act>({ op: "eval", code: "p = pipe([(0,0,0),(1,0,0),(1,1,0.5)], r=0.2)" }),
      choice<Act>({ op: "eval", code: "p = thread(0.6, pitch=0.2, len=1.0)" }),
      choice<Act>({ op: "eval", code: 'q = box(1, 1, 1, at=(3, 0, 0)) | mat("steel", metallic=0.9, roughness=0.2)' }),
      // Units & export settings
      choice<Act>({ op: "eval", code: 'units("mm")' }),
      choice<Act>({ op: "eval", code: 'units("m")' }),
      choice<Act>({ op: "eval", code: 'pivot("bottom")' }, 2),
      choice<Act>({ op: "eval", code: 'pivot("center")' }),
      choice<Act>({ op: "eval", code: 'pivot("origin")' }),
      choice<Act>({ op: "eval", code: '_proto = box(0.4, 0.4, 0.4)\ninst(_proto, at=[(5,0,0),(6,0,0)], name="pin")' }),
    ];

    if (snap.parts.includes("p")) {
      out.push(
        choice<Act>({ op: "eval", code: "p = p | cut(cyl(0.3, 4))" }, 2),
        choice<Act>({ op: "eval", code: "p = p | cut(box(1, 1, 1, at=(0.5, 0, 0)))" }),
        // Coplanar / grazing boolean cuts!
        choice<Act>({ op: "eval", code: "p = p | cut(box(1, 1, 1, at=(1.0, 0, 0)))" }),
        choice<Act>({ op: "eval", code: "p = p | add(box(0.8, 0.8, 1.5, at=(0.6, 0, 0)))" }, 2),
        choice<Act>({ op: "eval", code: "p = p | intersect(box(1.6, 1.6, 1.6))" }),
        choice<Act>({ op: "eval", code: "p = p | bevel(all, 0.08)" }),
        choice<Act>({ op: "eval", code: "p = p | shell(0.12, open=top)" }),
        choice<Act>({ op: "eval", code: "p = p | solidify(0.15)" }),
        choice<Act>({ op: "eval", code: "p = p | extrude(top, 0.4)" }),
        choice<Act>({ op: "eval", code: "p = p | mirror(x)" }),
        choice<Act>({ op: "eval", code: "p = p | scale(-1, 1, 1)" }),
        choice<Act>({ op: "eval", code: "p = p | scale(1.2, 0.9, 1.1)" }),
        choice<Act>({ op: "eval", code: "p = p | rot(0, 0, 30) | move(1, 2, 0.5)" }),
        choice<Act>({ op: "eval", code: "p = p | bisect(z=0, keep=pos)" }),
        choice<Act>({ op: "eval", code: "p = p | deform(twist, axis=z, angle=25)" }),
        choice<Act>({ op: "eval", code: "p = p | deform(bend, axis=z, angle=30)" }),
        choice<Act>({ op: "eval", code: "p = p | deform(taper, axis=z, factor=0.2)" }),
        choice<Act>({ op: "eval", code: "p = p | decimate(0.6)" }),
        choice<Act>({ op: "eval", code: "p = p | remesh(0.35)" }),
        choice<Act>({ op: "eval", code: "p = p | pattern_linear((2.5, 0, 0), 2)" }),
        choice<Act>({ op: "eval", code: "p = p | pattern_radial(3, axis=z)" }),
        choice<Act>({ op: "eval", code: "p = p | unwrap()" }),
        choice<Act>({ op: "inspect_part", part: "p" }),
      );
    }

    if (snap.parts.length > 0 || snap.hasInstances) {
      out.push(
        choice<Act>({ op: "export", ext: "glb", scene: true }, 2),
        choice<Act>({ op: "export", ext: "step", scene: true }, 2),
        choice<Act>({ op: "export", ext: "3mf", scene: true }),
        choice<Act>({ op: "export", ext: "stl", scene: true }),
        choice<Act>({ op: "export", ext: "obj", scene: true }),
        choice<Act>({ op: "export", ext: "svg", scene: true }),
        choice<Act>({ op: "export", ext: "png", scene: true }),
        choice<Act>({ op: "roundtrip_scene_glb" }),
        choice<Act>({ op: "lint" }),
      );
    }

    if (snap.parts.length > 0) {
      out.push(
        choice<Act>({ op: "roundtrip", ext: "glb" }, 3),
        choice<Act>({ op: "roundtrip", ext: "stl" }, 2),
        choice<Act>({ op: "roundtrip", ext: "obj" }, 2),
      );
    }

    return out;
  },
  act(w, a) {
    w.hosts.geo.send(a);
  },
  reply(w, sent, rawReply) {
    const a = sent.action as Act;
    const res = rawReply as ExportCheckReply;
    const r = res.reply;

    assert(!r.rawError, "no-jsonrpc-error", `JSON-RPC error: ${JSON.stringify(r.rawError)}`);

    if (a.op === "export") {
      assert(!r.isError, `export-${a.ext}-succeeds`, `export ${a.ext} (scene=${a.scene}) failed: ${r.text}`);
      assert(res.validFormat === true, `export-${a.ext}-valid`, `invalid ${a.ext}: ${res.formatError}`);
    }

    if (a.op === "roundtrip") {
      assert(!r.isError, `roundtrip-${a.ext}-watertight`, `${a.ext} round-trip failed strict load: ${r.text}`);
      if (res.srcMetrics && res.rtMetrics) {
        const volRel = Math.abs(res.rtMetrics.vol - res.srcMetrics.vol) / Math.max(res.srcMetrics.vol, 1e-6);
        assert(
          volRel < 0.02,
          `roundtrip-${a.ext}-preserves-volume`,
          `${a.ext} round-trip volume mismatch: src=${res.srcMetrics.vol} rt=${res.rtMetrics.vol} (rel=${volRel.toFixed(4)})`,
        );
        for (let i = 0; i < 3; i++) {
          const sizeDiff = Math.abs(res.rtMetrics.size[i] - res.srcMetrics.size[i]);
          const tol = Math.max(res.srcMetrics.size[i] * 0.02, 0.02);
          assert(
            sizeDiff <= tol,
            `roundtrip-${a.ext}-preserves-size`,
            `${a.ext} round-trip size[${i}] mismatch: src=${res.srcMetrics.size} rt=${res.rtMetrics.size}`,
          );
        }
        // World position (bboxMin) should also match unless single-part pivot explicitly re-centered it
      }
    }

    if (a.op === "roundtrip_scene_glb") {
      assert(!r.isError, "roundtrip-scene-glb-ok", `load_scene(rt_scene.glb) failed: ${r.text}`);
      if (res.srcMetrics && res.rtMetrics) {
        for (let i = 0; i < 3; i++) {
          const minDiff = Math.abs(res.rtMetrics.bboxMin[i] - res.srcMetrics.bboxMin[i]);
          const tol = Math.max(res.srcMetrics.size[i] * 0.02, 0.03);
          assert(
            minDiff <= tol,
            "roundtrip-scene-glb-preserves-world-pos",
            `load_scene shifted ${res.srcPart} bboxMin[${i}]: src=${res.srcMetrics.bboxMin} rt=${res.rtMetrics.bboxMin}`,
          );
        }
      }
    }

    if (a.op === "lint") {
      expect(r.isError, "lint-succeeds").toEqual(false);
    }

    if (a.op === "inspect_part") {
      expect(r.isError, "inspect-part-succeeds").toEqual(false);
      assert(!/\bNaN\b|\binf\b/i.test(r.text), "inspect-part-no-nan", `NaN/inf in inspect(part): ${r.text}`);
    }
  },
  check(w) {
    const snap = w.snapshots.geo;
    for (const [name, line] of Object.entries(snap.partLines)) {
      assert(line.includes("WT=ok"), "part-watertight", `${name} not watertight: ${line}`);
      assert(line.includes("NM=0"), "part-manifold", `${name} non-manifold: ${line}`);
      assert(line.includes("B=0"), "part-closed", `${name} has boundary edges: ${line}`);
      assert(!/\bNaN\b|\binf\b/i.test(line), "part-finite", `${name} has NaN/inf: ${line}`);
    }
  },
});
