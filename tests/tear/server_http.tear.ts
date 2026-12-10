import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createServer, connect } from "node:net";
import { resolve } from "node:path";

const SERVER_BIN = resolve(import.meta.dir, "../../target/debug/sculta-server");

function pickFreePort(): Promise<number> {
  return new Promise((resolvePort, reject) => {
    const srv = createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("failed to get ephemeral port")));
        return;
      }
      const port = addr.port;
      srv.close(() => resolvePort(port));
    });
  });
}

async function waitHealthy(baseUrl: string): Promise<void> {
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.status === 200) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error(`sculta-server did not become healthy at ${baseUrl}`);
}

function sendRawHttp(port: number, raw: string): Promise<{ status: number; body: string }> {
  return new Promise((resolveResp, reject) => {
    const sock = connect(port, "127.0.0.1", () => {
      sock.write(raw);
    });
    let data = "";
    sock.setTimeout(3000, () => {
      sock.destroy(new Error("raw HTTP timeout"));
    });
    sock.on("data", (c) => (data += c.toString("utf8")));
    sock.on("error", reject);
    sock.on("end", () => {
      const firstLine = data.split("\r\n")[0] ?? "";
      const m = firstLine.match(/^HTTP\/1\.\d\s+(\d+)/);
      const status = m ? Number(m[1]) : 0;
      const bodyIdx = data.indexOf("\r\n\r\n");
      const body = bodyIdx >= 0 ? data.slice(bodyIdx + 4) : data;
      resolveResp({ status, body });
    });
  });
}

// Build a tiny valid binary STL cube once from /v1/eval during open()
type Act =
  | { op: "health" }
  | { op: "spec"; query: string }
  | { op: "eval"; body: Record<string, unknown> }
  | { op: "eval_fs_escape" }
  | { op: "eval_with_asset" }
  | { op: "process"; body: Record<string, unknown>; useGlb?: boolean }
  | { op: "raw_dup_cl" }
  | { op: "raw_chunked" }
  | { op: "raw_oversize_cl" }
  | { op: "raw_bad_reqline" };

interface HttpReply {
  status: number;
  contentType: string;
  bodyLen: number;
  textPreview: string;
  headers: Record<string, string>;
}

interface App {
  child: ChildProcessWithoutNullStreams;
  port: number;
  baseUrl: string;
  sampleGlbB64: string;
  sampleStlB64: string;
}

const srv = host<App, Act, HttpReply, Record<string, never>>({
  async open() {
    const port = await pickFreePort();
    const bind = `127.0.0.1:${port}`;
    const child = spawn(SERVER_BIN, ["--bind", bind, "--workers", "4"], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    const baseUrl = `http://${bind}`;
    await waitHealthy(baseUrl);

    // Fetch a real GLB and binary STL sample from the server itself
    const glbRes = await fetch(`${baseUrl}/v1/eval`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: "p = box(2, 2, 2)", format: "glb" }),
    });
    const sampleGlbB64 = Buffer.from(await glbRes.arrayBuffer()).toString("base64");

    const stlRes = await fetch(`${baseUrl}/v1/eval`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: "p = box(2, 2, 2)", format: "stl" }),
    });
    const sampleStlB64 = Buffer.from(await stlRes.arrayBuffer()).toString("base64");

    return { child, port, baseUrl, sampleGlbB64, sampleStlB64 };
  },
  async act(app, a) {
    const doFetch = async (path: string, init?: RequestInit): Promise<HttpReply> => {
      const res = await fetch(`${app.baseUrl}${path}`, init);
      const buf = Buffer.from(await res.arrayBuffer());
      const contentType = res.headers.get("content-type") ?? "";
      const headers: Record<string, string> = {};
      for (const k of ["x-sculta-watertight", "x-sculta-nonmanifold", "x-sculta-verts", "x-sculta-faces"]) {
        const v = res.headers.get(k);
        if (v !== null) headers[k] = v;
      }
      const isText = contentType.includes("json") || contentType.includes("text") || contentType.includes("svg");
      const textPreview = isText
        ? buf.toString("utf8").slice(0, 400).replace(/"elapsed_ms":\d+(?:\.\d+)?/g, '"elapsed_ms":0').replace(/\[\d+\.\d+ms\]/g, "[<ms>]")
        : `<bin:${buf.length}:${buf.subarray(0, 4).toString("hex")}>`;
      return { status: res.status, contentType, bodyLen: buf.length, textPreview, headers };
    };

    switch (a.op) {
      case "health":
        return doFetch("/health");
      case "spec":
        return doFetch(`/spec${a.query}`);
      case "eval":
        return doFetch("/v1/eval", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(a.body),
        });
      case "eval_fs_escape":
        return doFetch("/v1/eval", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ code: 'p = load("Cargo.toml")', format: "json" }),
        });
      case "eval_with_asset":
        return doFetch("/v1/eval", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            code: 'p = load("cube.stl") | cut(cyl(0.3, 4))',
            assets: { "cube.stl": app.sampleStlB64 },
            format: "json",
          }),
        });
      case "process": {
        const res = await fetch(`${app.baseUrl}/v1/process`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            asset_base64: a.useGlb ? app.sampleGlbB64 : app.sampleStlB64,
            input_format: a.useGlb ? "glb" : "stl",
            ...a.body,
          }),
        });
        const buf = Buffer.from(await res.arrayBuffer());
        const contentType = res.headers.get("content-type") ?? "";
        const headers: Record<string, string> = {};
        for (const k of ["x-sculta-watertight", "x-sculta-nonmanifold", "x-sculta-verts", "x-sculta-faces"]) {
          const v = res.headers.get(k);
          if (v !== null) headers[k] = v;
        }
        // If negative-scale STL succeeded, feed it back to /v1/eval to check signed_volume > 0!
        if (
          res.status === 200 &&
          Array.isArray(a.body.scale) &&
          (a.body.scale as number[])[0] < 0 &&
          a.body.output_format === "stl"
        ) {
          const checkRes = await fetch(`${app.baseUrl}/v1/eval`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              code: 'p = load("neg.stl")',
              assets: { "neg.stl": buf.toString("base64") },
              strict: false,
              format: "json",
            }),
          });
          const checkJson: any = await checkRes.json();
          const sv = checkJson?.parts?.p?.signed_volume;
          headers["x-check-signed-vol"] = String(sv);
        }
        const isText = contentType.includes("json") || contentType.includes("text") || contentType.includes("svg");
        const textPreview = isText
          ? buf.toString("utf8").slice(0, 400).replace(/"elapsed_ms":\d+(?:\.\d+)?/g, '"elapsed_ms":0')
          : `<bin:${buf.length}:${buf.subarray(0, 4).toString("hex")}>`;
        return { status: res.status, contentType, bodyLen: buf.length, textPreview, headers };
      }
      case "raw_dup_cl": {
        const r = await sendRawHttp(
          app.port,
          'POST /v1/eval HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 28\r\n\r\n{"code":"a = box(1,1,1)"}   ',
        );
        return {
          status: r.status,
          contentType: "raw",
          bodyLen: r.body.length,
          textPreview: r.body.slice(0, 200).replace(/"elapsed_ms":\d+(?:\.\d+)?/g, '"elapsed_ms":0'),
          headers: {},
        };
      }
      case "raw_chunked": {
        const r = await sendRawHttp(
          app.port,
          "POST /v1/eval HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        return { status: r.status, contentType: "raw", bodyLen: r.body.length, textPreview: r.body.slice(0, 200), headers: {} };
      }
      case "raw_oversize_cl": {
        const r = await sendRawHttp(
          app.port,
          "POST /v1/eval HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999\r\n\r\n",
        );
        return { status: r.status, contentType: "raw", bodyLen: r.body.length, textPreview: r.body.slice(0, 200), headers: {} };
      }
      case "raw_bad_reqline": {
        const r = await sendRawHttp(app.port, "GARBAGE\r\n\r\n");
        return { status: r.status, contentType: "raw", bodyLen: r.body.length, textPreview: r.body.slice(0, 200), headers: {} };
      }
    }
  },
  round(app, actions, ctx) {
    return Promise.all(actions.map((a) => srv.act(app, a, ctx)));
  },
  observe() {
    return {};
  },
  async close(app) {
    if (!app.child.killed && app.child.exitCode === null) {
      app.child.kill("SIGTERM");
    }
  },
});

export default test<Act, Record<string, never>, { srv: typeof srv }>({
  id: "server-http",
  maxSteps: 10,
  concurrency: 3,
  hosts: { srv },
  state: () => ({}),
  choices(): Choice<Act>[] {
    return [
      choice<Act>({ op: "health" }),
      choice<Act>({ op: "spec", query: "" }),
      choice<Act>({ op: "spec", query: "?topic=deform" }),
      choice<Act>({ op: "spec", query: "?gbnf=1" }),
      choice<Act>({ op: "spec", query: "?topic=bogus" }),
      choice<Act>({ op: "eval", body: { code: "p = box(2,2,2) | cut(cyl(0.4, 4))", format: "json" } }, 2),
      choice<Act>({ op: "eval", body: { code: "p = box(2,2,2)", format: "glb", unit: "mm" } }, 2),
      choice<Act>({ op: "eval", body: { code: "p = box(2,2,2)", format: "step", unit: "mm" } }),
      choice<Act>({ op: "eval", body: { code: "p = box(2,2,2)", format: "png", size: 0 } }),
      choice<Act>({ op: "eval", body: { code: "p = box(2,2,2)", format: "svg", unit: "mm" } }),
      choice<Act>({ op: "eval", body: { code: "p = torus(0.5, 1)", strict: true, format: "json" } }),
      choice<Act>({ op: "eval_fs_escape" }, 2),
      choice<Act>({ op: "eval_with_asset" }, 2),
      choice<Act>({ op: "process", body: { output_format: "glb", scale: 2, center_z0: true }, useGlb: true }, 2),
      // Negative scale! (tests winding/watertightness preservation)
      choice<Act>({ op: "process", body: { output_format: "stl", scale: [-1, 1, 1] }, useGlb: false }, 2),
      // Boundary decimation & target_faces
      choice<Act>({ op: "process", body: { output_format: "glb", decimate: 0.5 }, useGlb: true }),
      choice<Act>({ op: "process", body: { output_format: "glb", decimate: 0.0 }, useGlb: true }),
      choice<Act>({ op: "process", body: { output_format: "glb", decimate: -0.5 }, useGlb: true }),
      choice<Act>({ op: "process", body: { output_format: "glb", target_faces: 0 }, useGlb: true }),
      choice<Act>({ op: "process", body: { output_format: "png", size: 0 }, useGlb: true }),
      choice<Act>({ op: "process", body: { output_format: "glb", scale: [0, 1, 1] }, useGlb: true }),
      // Raw HTTP edge cases
      choice<Act>({ op: "raw_dup_cl" }, 2),
      choice<Act>({ op: "raw_chunked" }),
      choice<Act>({ op: "raw_oversize_cl" }),
      choice<Act>({ op: "raw_bad_reqline" }),
    ];
  },
  act(w, a) {
    w.hosts.srv.send(a);
  },
  reply(_w, sent, rawReply) {
    const a = sent.action as Act;
    const r = rawReply as HttpReply;

    // Server must NEVER panic (500) or drop connection (0)
    assert(r.status !== 500, "no-server-panic", `500 panic on ${JSON.stringify(a)}: ${r.textPreview}`);
    assert(r.status > 0, "valid-http-status", `connection dropped on ${JSON.stringify(a)}`);

    if (a.op === "health") {
      expect(r.status, "health-200").toEqual(200);
    }
    if (a.op === "eval_fs_escape") {
      expect(r.status, "fs-escape-blocked").toEqual(422);
    }
    if (a.op === "eval_with_asset") {
      expect(r.status, "eval-with-asset-200").toEqual(200);
    }
    if (a.op === "raw_dup_cl") {
      // RFC 9112 §6.3: conflicting Content-Length headers MUST be rejected with 400!
      expect(r.status, "reject-conflicting-content-length").toEqual(400);
    }
    if (a.op === "raw_chunked") {
      expect(r.status, "reject-chunked-501").toEqual(501);
    }
    if (a.op === "raw_oversize_cl") {
      expect(r.status, "reject-oversize-413").toEqual(413);
    }
    if (a.op === "raw_bad_reqline") {
      expect(r.status, "reject-bad-reqline-400").toEqual(400);
    }
    if (a.op === "process" && Array.isArray(a.body.scale) && a.body.scale[0] === -1) {
      if (r.status === 200) {
        expect(r.headers["x-sculta-watertight"], "neg-scale-preserves-watertight").toEqual("true");
        expect(r.headers["x-sculta-nonmanifold"], "neg-scale-preserves-manifold").toEqual("0");
        const sv = Number(r.headers["x-check-signed-vol"]);
        assert(
          Number.isFinite(sv) && sv > 0,
          "neg-scale-preserves-outward-winding",
          `negative scale [-1,1,1] inverted mesh inside-out: signed_volume=${sv}`,
        );
      }
    }
    if (a.op === "process" && (a.body.decimate === 0 || a.body.decimate === -0.5 || a.body.target_faces === 0)) {
      // Should either return 400/422 cleanly OR return a valid watertight mesh (never empty/broken 200!)
      if (r.status === 200) {
        assert(Number(r.headers["x-sculta-faces"]) >= 4, "process-decimate-nonempty", `empty mesh returned: ${JSON.stringify(r.headers)}`);
        expect(r.headers["x-sculta-watertight"], "process-decimate-watertight").toEqual("true");
      }
    }
  },
});
