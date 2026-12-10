import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { McpProcess, type McpToolReply } from "./mcp_client";

const MCP_BIN = resolve(import.meta.dir, "../../target/debug/sculta-mcp");
const CAD_BIN = resolve(import.meta.dir, "../../target/debug/sculta-cad");
const PRINT_BIN = resolve(import.meta.dir, "../../target/debug/sculta-print");

interface Sample {
  name: string;
  code: string;
  unit: "m" | "mm";
  probePoint: [number, number, number];
}

const SAMPLES: Sample[] = [
  {
    name: "flange_mm",
    unit: "mm",
    code: 'units("mm")\nflange = box(40, 20, 8) | cut(cyl(5, 16))',
    probePoint: [20, 0, 0],
  },
  {
    name: "cyl_boss_mm",
    unit: "mm",
    code: 'units("mm")\npart = cyl(12, 20) | cut(cyl(4, 30))',
    probePoint: [12, 0, 0],
  },
  {
    name: "sphere_mm",
    unit: "mm",
    code: 'units("mm")\nball = sphere(15)',
    probePoint: [15, 0, 0],
  },
  {
    name: "torus_mm",
    unit: "mm",
    code: 'units("mm")\nring = torus(18, 5)',
    probePoint: [23, 0, 0],
  },
  {
    name: "frustum_mm",
    unit: "mm",
    code: 'units("mm")\ncone = frustum(15, 8, 20)',
    probePoint: [0, 0, 10],
  },
  {
    name: "bevel_box_m",
    unit: "m",
    code: "part = box(0.04, 0.03, 0.02) | bevel(vertical, 0.004, segs=2)",
    probePoint: [0.02, 0, 0],
  },
  {
    name: "multi_part_mm",
    unit: "mm",
    code: 'units("mm")\nbase = box(30, 30, 6, z0=0)\nboss = cyl(6, 12, z0=6)',
    probePoint: [0, 0, 0],
  },
  {
    name: "gear_mm",
    unit: "mm",
    code: 'units("mm")\ng = gear(12, module=2.0, h=6.0, bore=6.0)',
    probePoint: [0, 0, 3],
  },
  {
    name: "sphere_hole_mm",
    unit: "mm",
    code: 'units("mm")\ns = sphere(15) | cut(cyl(5, 40))',
    probePoint: [15, 0, 0],
  },
  {
    name: "hollow_cyl_mm",
    unit: "mm",
    code: 'units("mm")\nhc = hollow_cyl(15, 9, 20)',
    probePoint: [15, 0, 0],
  },
  {
    name: "rot_flange_mm",
    unit: "mm",
    code: 'units("mm")\nrf = box(30, 20, 8) | cut(cyl(4, 20)) | rot(15, 25, 0)',
    probePoint: [0, 0, 0],
  },
  {
    name: "bevel_all_mm",
    unit: "mm",
    code: 'units("mm")\nb = box(24, 18, 12) | bevel(all, 2, segs=2)',
    probePoint: [12, 0, 0],
  },
  {
    name: "two_holes_mm",
    unit: "mm",
    code: 'units("mm")\np = box(40, 20, 8) | cut(cyl(4, 20), at=[(-10,0,0),(10,0,0)])',
    probePoint: [20, 0, 0],
  },
];

type Act =
  | { op: "step_roundtrip"; sampleIdx: number; scene: boolean }
  | { op: "cad_cnc"; sampleIdx: number; via: "inline" | "step" | "glb"; machine: "3axis" | "5axis" | "lathe" }
  | { op: "cad_probe"; sampleIdx: number; via: "inline" | "step" }
  | { op: "cad_params"; w: number; h: number; enforce: boolean }
  | { op: "cad_iso_fit"; nominal: number; hole: string; shaft: string }
  | { op: "print_check"; sampleIdx: number; via: "inline" | "glb" | "stl"; unit: "auto" | "mm" | "m" }
  | { op: "print_prep"; sampleIdx: number; via: "inline" | "stl" }
  | { op: "print_export"; sampleIdx: number; ext: "3mf" | "step" | "stl" | "glb"; orient: boolean };

interface PipeReply {
  ok: boolean;
  isError: boolean;
  text: string;
  json?: any;
  extra?: Record<string, unknown>;
}

interface App {
  mcp: McpProcess;
  cad: McpProcess;
  print: McpProcess;
  dir: string;
  seq: number;
}

function tryJson(text: string): any {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

async function exportFromMcp(app: App, sample: Sample, ext: string, scene: boolean): Promise<{ path: string; mcpVol?: number; mcpSize?: [number, number, number]; error?: string }> {
  await app.mcp.callTool("tx", { action: "reset" });
  const ev = await app.mcp.callTool("eval", { code: sample.code, strict: true });
  if (ev.isError) return { path: "", error: `mcp eval failed: ${ev.text}` };
  const path = join(app.dir, `${sample.name}_${app.seq++}.${ext}`);
  const exp = await app.mcp.callTool("export", { path, scene });
  if (exp.isError) return { path: "", error: `mcp export ${ext} failed: ${exp.text}` };
  // Match the LAST part's vol/size when scene=false, or skip vol compare on multi-part scene=true
  const partMatches = [...ev.text.matchAll(/^- ([a-zA-Z0-9_]+): .*?vol=([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?).*?size=\[([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]/gm)];
  const lastMatch = partMatches.length === 1 ? partMatches[0] : (!scene && partMatches.length > 0 ? partMatches[partMatches.length - 1] : null);
  return {
    path,
    mcpVol: lastMatch ? Number(lastMatch[2]) : undefined,
    mcpSize: lastMatch ? [Number(lastMatch[3]), Number(lastMatch[4]), Number(lastMatch[5])] : undefined,
  };
}

const pipe = host<App, Act, PipeReply, Record<string, never>>({
  async open(ctx) {
    mkdirSync(ctx.dataDir, { recursive: true });
    const mcp = new McpProcess(MCP_BIN);
    const cad = new McpProcess(CAD_BIN, ["--mcp"]);
    const print = new McpProcess(PRINT_BIN, ["--mcp"]);
    await Promise.all([mcp.initialize(), cad.initialize(), print.initialize()]);
    return { mcp, cad, print, dir: ctx.dataDir, seq: 0 };
  },
  async act(app, a) {
    switch (a.op) {
      case "step_roundtrip": {
        const sample = SAMPLES[a.sampleIdx];
        const exp = await exportFromMcp(app, sample, "step", a.scene);
        if (exp.error) return { ok: false, isError: true, text: exp.error };
        const insp = await app.cad.callTool("cad_inspect_step", { input: exp.path });
        if (insp.isError) return { ok: false, isError: true, text: `cad_inspect_step: ${insp.text}` };
        const outGlb = join(app.dir, `re_${app.seq++}.glb`);
        const imp = await app.cad.callTool("cad_import_step", { input: exp.path, out: outGlb });
        if (imp.isError) {
          return { ok: false, isError: true, text: imp.text, json: tryJson(imp.text) };
        }
        // Reload the STEP-imported GLB into sculta-mcp under strict=true to verify watertightness, volume & size!
        await app.mcp.callTool("tx", { action: "reset" });
        const reloadCode =
          sample.unit === "mm"
            ? `units("mm")\nload_scene("${outGlb}")`
            : `load_scene("${outGlb}")`;
        const reload = await app.mcp.callTool("eval", { code: reloadCode, strict: true });
        const vm = reload.text.match(/vol=([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/i);
        const sm = reload.text.match(/size=\[([+-]?\d+\.\d+),([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]/);
        return {
          ok: !imp.isError,
          isError: imp.isError,
          text: imp.text,
          json: tryJson(imp.text),
          extra: {
            inspectJson: tryJson(insp.text),
            outExists: existsSync(outGlb) ? statSync(outGlb).size : 0,
            mcpVol: exp.mcpVol,
            mcpSize: exp.mcpSize,
            reloadOk: !reload.isError,
            reloadText: reload.text.slice(0, 400),
            reloadVol: vm ? Number(vm[1]) : undefined,
            reloadSize: sm ? [Number(sm[1]), Number(sm[2]), Number(sm[3])] : undefined,
            unit: sample.unit,
          },
        };
      }
      case "cad_cnc": {
        const sample = SAMPLES[a.sampleIdx];
        let input = sample.code;
        if (a.via !== "inline") {
          const exp = await exportFromMcp(app, sample, a.via, true);
          if (exp.error) return { ok: false, isError: true, text: exp.error };
          input = exp.path;
        }
        const res = await app.cad.callTool("cad_cnc_check", {
          input,
          machine: a.machine,
          material: "alu6061",
        });
        return { ok: !res.isError, isError: res.isError, text: res.text, json: tryJson(res.text) };
      }
      case "cad_probe": {
        const sample = SAMPLES[a.sampleIdx];
        let input = sample.code;
        if (a.via === "step") {
          const exp = await exportFromMcp(app, sample, "step", true);
          if (exp.error) return { ok: false, isError: true, text: exp.error };
          input = exp.path;
        }
        const res = await app.cad.callTool("cad_probe", {
          input,
          point: sample.probePoint,
        });
        return { ok: !res.isError, isError: res.isError, text: res.text, json: tryJson(res.text) };
      }
      case "cad_params": {
        const scriptPath = join(app.dir, `param_${app.seq++}.sculta`);
        const script = [
          'units("mm")',
          "w = 20  # [10..50, step=1] mm: Width",
          "h = 10  # [5..30, step=1] mm: Height",
          "plate = box(w, 20, h)",
        ].join("\n");
        writeFileSync(scriptPath, script, "utf8");
        const outPath = join(app.dir, `param_${app.seq++}.glb`);
        const res = await app.cad.callTool("cad_params", {
          input: scriptPath,
          overrides: { w: a.w, h: a.h },
          enforce_bounds: a.enforce,
          out: outPath,
        });
        return {
          ok: !res.isError,
          isError: res.isError,
          text: res.text,
          json: tryJson(res.text),
          extra: { outExists: existsSync(outPath) },
        };
      }
      case "cad_iso_fit": {
        const res = await app.cad.callTool("cad_iso_fit", {
          nominal_mm: a.nominal,
          hole: a.hole,
          shaft: a.shaft,
        });
        return { ok: !res.isError, isError: res.isError, text: res.text, json: tryJson(res.text) };
      }
      case "print_check": {
        const sample = SAMPLES[a.sampleIdx];
        let input = sample.code;
        if (a.via !== "inline") {
          const exp = await exportFromMcp(app, sample, a.via, true);
          if (exp.error) return { ok: false, isError: true, text: exp.error };
          input = exp.path;
        }
        const res = await app.print.callTool("print_check", { input, unit: a.unit });
        return { ok: !res.isError, isError: res.isError, text: res.text, json: tryJson(res.text) };
      }
      case "print_prep": {
        const sample = SAMPLES[a.sampleIdx];
        let input = sample.code;
        if (a.via !== "inline") {
          const exp = await exportFromMcp(app, sample, a.via, true);
          if (exp.error) return { ok: false, isError: true, text: exp.error };
          input = exp.path;
        }
        const outPath = join(app.dir, `prep_${app.seq++}.stl`);
        const res = await app.print.callTool("print_prep", { input, out: outPath });
        return {
          ok: !res.isError,
          isError: res.isError,
          text: res.text,
          json: tryJson(res.text),
          extra: { outSize: existsSync(outPath) ? statSync(outPath).size : 0 },
        };
      }
      case "print_export": {
        const sample = SAMPLES[a.sampleIdx];
        const outPath = join(app.dir, `pexp_${app.seq++}.${a.ext}`);
        const res = await app.print.callTool("print_export", {
          input: sample.code,
          out: outPath,
          orient: a.orient,
        });
        const outSize = existsSync(outPath) ? statSync(outPath).size : 0;
        const head = outSize >= 4 ? readFileSync(outPath).subarray(0, 4).toString("hex") : "";
        return {
          ok: !res.isError,
          isError: res.isError,
          text: res.text,
          json: tryJson(res.text),
          extra: { outSize, head },
        };
      }
    }
  },
  observe() {
    return {};
  },
  async close(app) {
    await Promise.all([app.mcp.close(), app.cad.close(), app.print.close()]);
    rmSync(app.dir, { recursive: true, force: true });
  },
});

export default test<Act, Record<string, never>, { pipe: typeof pipe }>({
  id: "cad-print-pipeline",
  maxSteps: 6,
  hosts: { pipe },
  state: () => ({}),
  choices(): Choice<Act>[] {
    const out: Choice<Act>[] = [];
    for (let i = 0; i < SAMPLES.length; i++) {
      out.push(choice<Act>({ op: "step_roundtrip", sampleIdx: i, scene: true }, 2));
      out.push(choice<Act>({ op: "step_roundtrip", sampleIdx: i, scene: false }));
      out.push(choice<Act>({ op: "cad_cnc", sampleIdx: i, via: "step", machine: "3axis" }));
      out.push(choice<Act>({ op: "cad_cnc", sampleIdx: i, via: "inline", machine: "5axis" }));
      out.push(choice<Act>({ op: "cad_probe", sampleIdx: i, via: "step" }));
      out.push(choice<Act>({ op: "cad_probe", sampleIdx: i, via: "inline" }));
      out.push(choice<Act>({ op: "print_check", sampleIdx: i, via: "inline", unit: "auto" }));
      out.push(choice<Act>({ op: "print_check", sampleIdx: i, via: "glb", unit: "auto" }));
      out.push(choice<Act>({ op: "print_prep", sampleIdx: i, via: "inline" }));
      out.push(choice<Act>({ op: "print_export", sampleIdx: i, ext: "3mf", orient: true }));
      out.push(choice<Act>({ op: "print_export", sampleIdx: i, ext: "step", orient: false }));
    }
    out.push(
      choice<Act>({ op: "cad_params", w: 30, h: 15, enforce: true }),
      choice<Act>({ op: "cad_params", w: 999, h: 15, enforce: true }),
      choice<Act>({ op: "cad_params", w: 5, h: 15, enforce: false }),
      choice<Act>({ op: "cad_iso_fit", nominal: 20, hole: "H7", shaft: "g6" }),
      choice<Act>({ op: "cad_iso_fit", nominal: 10, hole: "H7", shaft: "p6" }),
    );
    return out;
  },
  act(w, a) {
    w.hosts.pipe.send(a);
  },
  reply(_w, sent, rawReply) {
    const a = sent.action as Act;
    const r = rawReply as PipeReply;

    assert(!/\bNaN\b|\bInfinity\b/i.test(r.text), "no-nan-in-reply", `NaN/Infinity in ${a.op}: ${r.text.slice(0, 300)}`);

    if (a.op === "step_roundtrip") {
      const sample = SAMPLES[a.sampleIdx];
      assert(
        !r.isError,
        `step-roundtrip-${sample.name}-succeeds`,
        `STEP round-trip failed for ${sample.name} (scene=${a.scene}): ${r.text}`,
      );
      assert(
        (r.extra?.outExists as number) > 100,
        "step-roundtrip-writes-glb",
        `re-exported GLB missing or tiny: ${JSON.stringify(r.extra)}`,
      );
      assert(
        r.extra?.reloadOk === true,
        `step-roundtrip-${sample.name}-reload-watertight`,
        `STEP->cad_import_step->GLB failed strict reload on ${sample.name} (scene=${a.scene}): ${r.extra?.reloadText}`,
      );
      if (typeof r.extra?.mcpVol === "number" && typeof r.extra?.reloadVol === "number") {
        const rel = Math.abs(r.extra.reloadVol - r.extra.mcpVol) / Math.max(r.extra.mcpVol, 1e-6);
        assert(
          rel < 0.05,
          `step-roundtrip-${sample.name}-preserves-volume`,
          `STEP round-trip volume mismatch on ${sample.name} (scene=${a.scene}): src=${r.extra.mcpVol} imported=${r.extra.reloadVol} (rel=${rel.toFixed(4)})`,
        );
      }
      const j = r.json;
      if (j && typeof j.watertight === "boolean") {
        assert(
          j.watertight === true,
          `step-roundtrip-${sample.name}-watertight`,
          `STEP round-trip lost watertightness on ${sample.name}: ${r.text}`,
        );
      }
      if (j && Array.isArray(j.parts)) {
        for (const p of j.parts) {
          if (typeof p.watertight === "boolean") {
            assert(
              p.watertight === true,
              `step-roundtrip-${sample.name}-part-watertight`,
              `STEP round-trip part '${p.name}' not watertight on ${sample.name}: ${JSON.stringify(p)}`,
            );
          }
        }
      }
    }

    if (a.op === "cad_cnc") {
      const sample = SAMPLES[a.sampleIdx];
      assert(!r.isError, `cad-cnc-${a.via}-succeeds`, `cad_cnc_check failed on ${sample.name} via ${a.via}: ${r.text}`);
    }

    if (a.op === "cad_probe") {
      const sample = SAMPLES[a.sampleIdx];
      assert(!r.isError, `cad-probe-${a.via}-succeeds`, `cad_probe failed on ${sample.name} via ${a.via}: ${r.text}`);
    }

    if (a.op === "cad_params") {
      if (a.enforce && (a.w < 10 || a.w > 50 || a.h < 5 || a.h > 30)) {
        expect(r.isError, "cad-params-rejects-out-of-bounds").toEqual(true);
      } else {
        assert(!r.isError, "cad-params-succeeds", `cad_params failed: ${r.text}`);
        expect(r.extra?.outExists, "cad-params-writes-out").toEqual(true);
      }
    }

    if (a.op === "cad_iso_fit") {
      assert(!r.isError, "cad-iso-fit-succeeds", `cad_iso_fit failed: ${r.text}`);
      const j = r.json;
      if (j && typeof j.min_clearance_um === "number" && typeof j.max_clearance_um === "number") {
        assert(
          j.min_clearance_um <= j.max_clearance_um,
          "iso-fit-clearance-ordered",
          `min > max clearance: ${r.text}`,
        );
      }
    }

    if (a.op === "print_check") {
      const sample = SAMPLES[a.sampleIdx];
      assert(!r.isError, `print-check-${a.via}-succeeds`, `print_check failed on ${sample.name} via ${a.via}: ${r.text}`);
      if (r.json?.checks?.watertight) {
        const wt = r.json.checks.watertight;
        assert(
          wt === "Pass" || wt === "pass" || wt === "ok",
          `print-check-${sample.name}-watertight`,
          `print_check flagged watertight failure on strict solid ${sample.name} via ${a.via}: ${JSON.stringify(r.json.checks)}`,
        );
      }
    }

    if (a.op === "print_prep") {
      const sample = SAMPLES[a.sampleIdx];
      assert(!r.isError, `print-prep-${a.via}-succeeds`, `print_prep failed on ${sample.name}: ${r.text}`);
      assert((r.extra?.outSize as number) > 84, "print-prep-writes-stl", `print_prep output missing/empty`);
    }

    if (a.op === "print_export") {
      const sample = SAMPLES[a.sampleIdx];
      assert(!r.isError, `print-export-${a.ext}-succeeds`, `print_export ${a.ext} failed on ${sample.name}: ${r.text}`);
      assert((r.extra?.outSize as number) > 100, `print-export-${a.ext}-nonempty`, `print_export wrote tiny file`);
    }
  },
});
