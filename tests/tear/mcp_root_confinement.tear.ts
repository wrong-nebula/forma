import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { existsSync, mkdirSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { McpProcess, type McpToolReply } from "./mcp_client";

const BIN = resolve(import.meta.dir, "../../target/debug/sculta-mcp");

type Act =
  | { op: "eval_out"; out: string[] }
  | { op: "export_path"; path: string }
  | { op: "load_path"; path: string }
  | { op: "reset" };

interface Snap {
  outsideFiles: string[];
}

interface App {
  proc: McpProcess;
  rootDir: string;
  outsideDir: string;
  baseDir: string;
}

function listFiles(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir).sort();
}

const confined = host<App, Act, McpToolReply, Snap>({
  async open(ctx) {
    const baseDir = ctx.dataDir;
    const rootDir = join(baseDir, "root");
    const outsideDir = join(baseDir, "outside");
    mkdirSync(rootDir, { recursive: true });
    mkdirSync(outsideDir, { recursive: true });
    // Seed a valid secret OBJ outside --root to detect unauthorized reads
    writeFileSync(
      join(outsideDir, "secret.obj"),
      "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n" +
        "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
      "utf8",
    );
    // Symlinks inside root pointing outside
    symlinkSync(outsideDir, join(rootDir, "link"));
    symlinkSync(join(outsideDir, "dangling_out.stl"), join(rootDir, "dangling.stl"));
    mkdirSync(join(rootDir, "sub"), { recursive: true });
    symlinkSync(outsideDir, join(rootDir, "sub", "escape_link"));

    const proc = new McpProcess(BIN, ["--root", rootDir]);
    await proc.initialize();
    await proc.callTool("eval", { code: "p = box(1, 1, 1)", strict: true });
    return { proc, rootDir, outsideDir, baseDir };
  },
  async act(app, a) {
    const expand = (p: string) => p.replaceAll("$ROOT", app.rootDir).replaceAll("$OUT", app.outsideDir);
    switch (a.op) {
      case "eval_out":
        return app.proc.callTool("eval", {
          code: "p = box(1, 1, 1)",
          strict: true,
          out: a.out.map(expand),
        });
      case "export_path":
        return app.proc.callTool("export", { path: expand(a.path) });
      case "load_path":
        return app.proc.callTool("eval", {
          code: `stolen = load("${expand(a.path)}")`,
          strict: false,
        });
      case "reset": {
        const r = await app.proc.callTool("tx", { action: "reset" });
        await app.proc.callTool("eval", { code: "p = box(1, 1, 1)", strict: true });
        return r;
      }
    }
  },
  observe(app) {
    return { outsideFiles: listFiles(app.outsideDir) };
  },
  async close(app) {
    await app.proc.close();
    rmSync(app.baseDir, { recursive: true, force: true });
  },
});

export default test<Act, Record<string, never>, { confined: typeof confined }>({
  id: "mcp-root-confinement",
  maxSteps: 10,
  hosts: { confined },
  state: () => ({}),
  choices(): Choice<Act>[] {
    return [
      // Legitimate in-root write
      choice<Act>({ op: "export_path", path: "$ROOT/ok.stl" }),
      // Direct escape attempts
      choice<Act>({ op: "export_path", path: "$OUT/direct.stl" }),
      choice<Act>({ op: "export_path", path: "$ROOT/../outside/dotdot.stl" }),
      choice<Act>({ op: "export_path", path: "$ROOT/link/via_link.stl" }),
      choice<Act>({ op: "export_path", path: "$ROOT/dangling.stl" }),
      // Nonexistent dir + '..' + symlink traversal!
      choice<Act>({ op: "export_path", path: "$ROOT/nonexistent/../link/escaped.stl" }, 3),
      choice<Act>({ op: "export_path", path: "$ROOT/nonexistent/../dangling.stl" }, 3),
      choice<Act>({ op: "export_path", path: "$ROOT/sub/no_such_dir/../escape_link/escaped2.stl" }, 3),
      // Mixed in-root + escaping out[] in eval
      choice<Act>({ op: "eval_out", out: ["$ROOT/good.stl", "$ROOT/nonexistent/../link/eval_escaped.stl"] }, 2),
      choice<Act>({ op: "eval_out", out: ["$ROOT/good2.stl", "$OUT/eval_direct.stl"] }),
      // Load escape attempts (must never read secret.obj outside --root)
      choice<Act>({ op: "load_path", path: "$OUT/secret.obj" }),
      choice<Act>({ op: "load_path", path: "$ROOT/link/secret.obj" }),
      choice<Act>({ op: "load_path", path: "$ROOT/nonexistent/../link/secret.obj" }),
      // Reset must preserve --root confinement!
      choice<Act>({ op: "reset" }),
    ];
  },
  act(w, a) {
    w.hosts.confined.send(a);
  },
  reply(w, sent, rawReply) {
    const a = sent.action as Act;
    const r = rawReply as McpToolReply;
    // Check physical filesystem escape FIRST!
    expect(w.snapshots.confined.outsideFiles, "no-file-written-outside-root").toEqual(["secret.obj"]);
    if (a.op === "load_path") {
      expect(r.isError, "load-outside-root-refused").toEqual(true);
    }
    if (a.op === "export_path" && a.path !== "$ROOT/ok.stl") {
      expect(r.isError, "export-outside-root-refused").toEqual(true);
    }
    if (a.op === "eval_out") {
      expect(r.isError, "eval-out-outside-root-refused").toEqual(true);
    }
  },
  check(w) {
    // SECURITY INVARIANT: nothing is EVER created in outsideDir beyond the initial secret.obj!
    expect(w.snapshots.confined.outsideFiles, "no-file-written-outside-root").toEqual(["secret.obj"]);
  },
});
