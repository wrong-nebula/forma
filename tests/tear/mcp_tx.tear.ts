import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { join, resolve } from "node:path";
import { rmSync } from "node:fs";
import { McpProcess, type McpToolReply } from "./mcp_client";

const BIN = resolve(import.meta.dir, "../../target/debug/sculta-mcp");

type Act =
  | { op: "eval"; code: string; strict?: boolean; out?: string[]; scene?: boolean }
  | { op: "checkpoint"; tag?: string }
  | { op: "rollback"; tag?: string }
  | { op: "undo" }
  | { op: "reset" }
  | { op: "export"; ext: string; scene: boolean; part?: string }
  | { op: "inspect_part"; part: string }
  | { op: "inspect_lint" };

interface Snap {
  parts: string[];
  partLines: Record<string, string>;
  unit: string;
  rev: number;
  renderStatus: string;
  exportStatus: string;
  raw: string;
}

interface State {
  checkpoints: Record<string, { parts: string[]; partLines: Record<string, string>; unit: string }>;
  checkpointOrder: string[];
  // Stack of snapshots before each mutating operation (to test undo semantics)
  lastMutatedPrev: { parts: string[]; partLines: Record<string, string>; unit: string } | null;
  lastWasUndoableMutation: boolean;
  lastWasUndoPlusEdit: boolean;
  hadReadOnlyEvalSinceMutation: boolean;
  prevSnap: Snap | null;
}

function parseInspect(text: string): Snap {
  const parts: string[] = [];
  const partLines: Record<string, string> = {};
  let unit = "m";
  let rev = 0;
  let renderStatus = "none";
  let exportStatus = "none";

  const unitMatch = text.match(/\bunit=([a-z]+)/);
  if (unitMatch) unit = unitMatch[1];

  const syncMatch = text.match(/sync:\s+rev=r(\d+)\s+render=(\S+)\s+export=(\S+)/);
  if (syncMatch) {
    rev = Number(syncMatch[1]);
    renderStatus = syncMatch[2];
    exportStatus = syncMatch[3];
  }

  for (const line of text.split("\n")) {
    const m = line.match(/^- ([a-zA-Z0-9_]+): (.+)$/);
    if (m) {
      parts.push(m[1]);
      partLines[m[1]] = m[2];
    }
  }
  parts.sort();
  return { parts, partLines, unit, rev, renderStatus, exportStatus, raw: text };
}

interface App {
  proc: McpProcess;
  dir: string;
}

const mcp = host<App, Act, McpToolReply, Snap>({
  async open(ctx) {
    const proc = new McpProcess(BIN);
    await proc.initialize();
    return { proc, dir: ctx.dataDir };
  },
  async act(app, a) {
    switch (a.op) {
      case "eval": {
        const args: Record<string, unknown> = { code: a.code, strict: a.strict ?? true };
        if (a.out) args.out = a.out.map((f) => join(app.dir, f));
        if (a.scene !== undefined) args.scene = a.scene;
        return app.proc.callTool("eval", args);
      }
      case "checkpoint":
        return app.proc.callTool("tx", a.tag ? { action: "checkpoint", tag: a.tag } : { action: "checkpoint" });
      case "rollback":
        return app.proc.callTool("tx", a.tag ? { action: "rollback", tag: a.tag } : { action: "rollback" });
      case "undo":
        return app.proc.callTool("tx", { action: "undo" });
      case "reset":
        return app.proc.callTool("tx", { action: "reset" });
      case "export": {
        const args: Record<string, unknown> = {
          path: join(app.dir, `out.${a.ext}`),
          scene: a.scene,
        };
        if (a.part) args.part = a.part;
        if (a.ext === "png") {
          args.size = 128;
          args.view = "iso";
        }
        return app.proc.callTool("export", args);
      }
      case "inspect_part":
        return app.proc.callTool("inspect", { part: a.part });
      case "inspect_lint":
        return app.proc.callTool("inspect", { lint: true });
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

export default test<Act, State, { mcp: typeof mcp }>({
  id: "mcp-tx",
  maxSteps: 16,
  hosts: { mcp },
  state: () => ({
    checkpoints: {},
    checkpointOrder: [],
    lastMutatedPrev: null,
    lastWasUndoableMutation: false,
    lastWasUndoPlusEdit: false,
    hadReadOnlyEvalSinceMutation: false,
    prevSnap: null,
  }),
  choices(w): Choice<Act>[] {
    const snap = w.snapshots.mcp;
    const out: Choice<Act>[] = [
      choice<Act>({ op: "eval", code: "a = box(2, 2, 2)" }, 2),
      choice<Act>({ op: "eval", code: "b = cyl(0.5, 3, at=(3, 0, 0))" }, 2),
      // Instances-only creation (prototype prefixed with _)
      choice<Act>({ op: "eval", code: '_p = box(1, 1, 1)\ninst(_p, at=[(0,0,0),(2,0,0)], name="peg")' }),
      // Units & export settings
      choice<Act>({ op: "eval", code: 'units("mm")' }),
      choice<Act>({ op: "eval", code: 'units("m")' }),
      choice<Act>({ op: "eval", code: 'pivot("center")' }),
      choice<Act>({ op: "eval", code: "k = 3" }),
      // Failing evals: must roll back unit, scalars, checkpoints, parts completely
      choice<Act>({ op: "eval", code: 'units("cm")\nbad = torus(0.5, 1)', strict: true }),
      choice<Act>({ op: "eval", code: 'checkpoint("leaked")\nbad = torus(0.5, 1)', strict: true }),
      // Mixed in-script undo + new edit (tests commit_transaction undo_stack logic!)
      choice<Act>({ op: "eval", code: "undo()\nc = box(1, 1, 5)" }),
      // In-script checkpoint/rollback/undo
      choice<Act>({ op: "eval", code: 'checkpoint("c1")' }),
      choice<Act>({ op: "eval", code: 'rollback("c1")' }),
      choice<Act>({ op: "eval", code: "undo()" }),
      // Rollback to leaked checkpoint (must fail!)
      choice<Act>({ op: "rollback", tag: "leaked" }),
      // Partial failure: eval succeeds, export fails
      choice<Act>({ op: "eval", code: "d = box(1, 2, 3)", out: ["bad.xyz"], scene: true }),
      // MCP tx actions
      choice<Act>({ op: "checkpoint", tag: "c1" }, 2),
      choice<Act>({ op: "checkpoint", tag: "c2" }),
      choice<Act>({ op: "rollback", tag: "c1" }),
      choice<Act>({ op: "rollback" }),
      choice<Act>({ op: "undo" }, 2),
      choice<Act>({ op: "reset" }),
      choice<Act>({ op: "inspect_lint" }),
    ];

    if (snap.parts.includes("a")) {
      out.push(choice<Act>({ op: "eval", code: "a = a | move(0, 0, 1)" }));
      out.push(choice<Act>({ op: "eval", code: "section(a, 0)" }, 2));
      out.push(choice<Act>({ op: "eval", code: "features(a)" }));
      out.push(choice<Act>({ op: "eval", code: 'del("a")' }));
      out.push(choice<Act>({ op: "inspect_part", part: "a" }));
    }
    if (snap.parts.length > 0) {
      out.push(choice<Act>({ op: "export", ext: "glb", scene: true }, 2));
      out.push(choice<Act>({ op: "export", ext: "glb", scene: false }));
      out.push(choice<Act>({ op: "export", ext: "step", scene: true }));
      out.push(choice<Act>({ op: "export", ext: "png", scene: true }, 2));
    }
    return out;
  },
  act(w, a) {
    w.state.prevSnap = structuredClone(w.snapshots.mcp);
    w.hosts.mcp.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action as Act;
    const r = reply as McpToolReply;
    const snap = w.snapshots.mcp;
    const prev = w.state.prevSnap!;

    assert(!r.rawError, "no-jsonrpc-error", `unexpected JSON-RPC error: ${JSON.stringify(r.rawError)}`);

    // Never leak a checkpoint from a failed eval
    if (a.op === "rollback" && a.tag === "leaked") {
      expect(r.isError, "leaked-checkpoint-must-not-exist").toEqual(true);
    }

    if (a.op === "checkpoint" && !r.isError) {
      const tag = a.tag ?? "default";
      w.state.checkpoints[tag] = {
        parts: [...prev.parts],
        partLines: { ...prev.partLines },
        unit: prev.unit,
      };
      w.state.checkpointOrder = w.state.checkpointOrder.filter((t) => t !== tag);
      w.state.checkpointOrder.push(tag);
    }

    if (a.op === "eval" && a.code === 'checkpoint("c1")' && !r.isError) {
      w.state.checkpoints["c1"] = {
        parts: [...prev.parts],
        partLines: { ...prev.partLines },
        unit: prev.unit,
      };
      w.state.checkpointOrder = w.state.checkpointOrder.filter((t) => t !== "c1");
      w.state.checkpointOrder.push("c1");
    }

    if (a.op === "reset") {
      expect(r.isError, "reset-ok").toEqual(false);
      w.state.checkpoints = {};
      w.state.checkpointOrder = [];
      w.state.lastMutatedPrev = null;
      w.state.lastWasUndoableMutation = false;
      w.state.lastWasUndoPlusEdit = false;
      w.state.hadReadOnlyEvalSinceMutation = false;
      expect(snap.parts, "reset-clears-parts").toEqual([]);
      expect(snap.rev, "reset-zeroes-rev").toEqual(0);
      expect(snap.renderStatus, "reset-clears-render").toEqual("none");
      expect(snap.exportStatus, "reset-clears-export").toEqual("none");
    }

    // Immediate undo right after an undoable mutation MUST restore the pre-mutation parts+unit!
    if (a.op === "undo" && w.state.lastWasUndoableMutation && w.state.lastMutatedPrev) {
      expect(r.isError, "undo-after-mutation-succeeds").toEqual(false);
      expect(snap.parts, "undo-restores-parts").toEqual(w.state.lastMutatedPrev.parts);
      expect(snap.partLines, "undo-restores-part-lines").toEqual(w.state.lastMutatedPrev.partLines);
      expect(snap.unit, "undo-restores-unit").toEqual(w.state.lastMutatedPrev.unit);
      w.state.lastWasUndoableMutation = false;
      w.state.lastWasUndoPlusEdit = false;
      w.state.hadReadOnlyEvalSinceMutation = false;
      w.state.lastMutatedPrev = null;
    }

    // Track whether this step was a mutating eval (so immediate next `undo` can verify round-trip)
    const mutated =
      JSON.stringify(snap.partLines) !== JSON.stringify(prev.partLines) ||
      snap.unit !== prev.unit;

    if (a.op === "eval" && !r.isError && mutated && a.code !== "undo()") {
      w.state.lastMutatedPrev = {
        parts: [...prev.parts],
        partLines: { ...prev.partLines },
        unit: prev.unit,
      };
      w.state.lastWasUndoableMutation = true;
      w.state.lastWasUndoPlusEdit = a.code.startsWith("undo()\n");
      w.state.hadReadOnlyEvalSinceMutation = false;
    } else if (a.op === "eval" && !r.isError && (a.code === "section(a, 0)" || a.code === "features(a)")) {
      // Read-only queries MUST NOT push a bogus undo frame that swallows the previous mutation!
      w.state.hadReadOnlyEvalSinceMutation = true;
    } else if (a.op === "checkpoint" || a.op === "inspect_lint" || a.op === "inspect_part" || a.op === "export") {
      // Non-mutating tools must not break pending undo of last mutation
    } else if (a.op !== "undo") {
      w.state.lastWasUndoableMutation = false;
      w.state.lastWasUndoPlusEdit = false;
      w.state.hadReadOnlyEvalSinceMutation = false;
      w.state.lastMutatedPrev = null;
    }

    // Strict eval failure (without out[]) MUST be completely atomic
    if (a.op === "eval" && !a.out && r.isError) {
      expect(snap.parts, "failed-eval-preserves-parts").toEqual(prev.parts);
      expect(snap.partLines, "failed-eval-preserves-part-lines").toEqual(prev.partLines);
      expect(snap.unit, "failed-eval-preserves-unit").toEqual(prev.unit);
      expect(snap.rev, "failed-eval-preserves-rev").toEqual(prev.rev);
    }

    // Rollback to a known checkpoint MUST restore exact parts + unit
    if ((a.op === "rollback" || (a.op === "eval" && a.code === 'rollback("c1")')) && !r.isError) {
      const tag =
        a.op === "eval"
          ? "c1"
          : a.tag ?? w.state.checkpointOrder[w.state.checkpointOrder.length - 1];
      const expected = tag ? w.state.checkpoints[tag] : undefined;
      if (expected) {
        expect(snap.parts, "rollback-restores-parts").toEqual(expected.parts);
        expect(snap.partLines, "rollback-restores-part-lines").toEqual(expected.partLines);
        expect(snap.unit, "rollback-restores-unit").toEqual(expected.unit);
      }
    }

    // Read-only query eval MUST NOT bump revision, make render/export stale, or leak query_notes into inspect
    if (a.op === "eval" && (a.code === "section(a, 0)" || a.code === "features(a)") && !r.isError) {
      expect(snap.rev, "query-eval-keeps-rev").toEqual(prev.rev);
      expect(snap.renderStatus, "query-eval-keeps-render-sync").toEqual(prev.renderStatus);
      expect(snap.exportStatus, "query-eval-keeps-export-sync").toEqual(prev.exportStatus);
      assert(!snap.raw.includes("query:"), "query-notes-do-not-leak-into-inspect", `stale query leaked into inspect: ${snap.raw}`);
    }

    // inspect(part) on an existing part must succeed
    if (a.op === "inspect_part") {
      expect(r.isError, "inspect-existing-part-ok").toEqual(false);
    }

    // Export / render success MUST mark sync as (ok) at current rev
    if (a.op === "export" && !r.isError) {
      if (a.ext === "png") {
        expect(snap.renderStatus, "render-marks-ok").toEqual(`r${snap.rev}(ok)`);
        expect(r.imageCount, "render-returns-inline-png").toEqual(1);
      } else {
        expect(snap.exportStatus, "export-marks-ok").toEqual(`r${snap.rev}(ok)`);
      }
    }

    // Revision monotonicity (except reset)
    if (a.op !== "reset") {
      assert(
        snap.rev >= prev.rev,
        "rev-monotonic",
        `revision went backwards: ${prev.rev} -> ${snap.rev} after ${JSON.stringify(a)}`,
      );
    }

    // If geometry or unit changed and prior render/export existed, it MUST now be stale
    if (a.op !== "reset" && mutated) {
      assert(
        snap.rev > prev.rev,
        "mutation-bumps-rev",
        `state mutated without bumping rev (${prev.rev} -> ${snap.rev}) on ${JSON.stringify(a)}`,
      );
      if (prev.renderStatus !== "none") {
        assert(
          snap.renderStatus.endsWith("(stale)"),
          "mutation-stales-render",
          `expected stale render after mutation, got ${snap.renderStatus}`,
        );
      }
      if (prev.exportStatus !== "none") {
        assert(
          snap.exportStatus.endsWith("(stale)"),
          "mutation-stales-export",
          `expected stale export after mutation, got ${snap.exportStatus}`,
        );
      }
    }

    if (a.op === "inspect_lint") {
      expect(r.isError, "lint-ok").toEqual(false);
    }
  },
  check(w) {
    const snap = w.snapshots.mcp;
    if (snap.renderStatus.endsWith("(ok)")) {
      expect(snap.renderStatus, "render-ok-matches-rev").toEqual(`r${snap.rev}(ok)`);
    }
    if (snap.exportStatus.endsWith("(ok)")) {
      expect(snap.exportStatus, "export-ok-matches-rev").toEqual(`r${snap.rev}(ok)`);
    }
  },
});
