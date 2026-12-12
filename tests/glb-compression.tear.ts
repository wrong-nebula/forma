import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

const extensions = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"];
type Action = { op: "load" | "load_scene"; ext: string; required: boolean };

// Keep the box bytes fixed and vary only the declared decoder requirement.
function declareExtension(bytes: Uint8Array, { ext, required }: Action) {
  const glb = Buffer.from(bytes);
  const end = 20 + glb.readUInt32LE(12);
  const doc = JSON.parse(glb.toString("utf8", 20, end));
  doc.extensionsUsed = [ext];
  if (required) doc.extensionsRequired = [ext];
  const json = Buffer.from(JSON.stringify(doc));
  const padded = Buffer.alloc(Math.ceil(json.length / 4) * 4, 0x20);
  json.copy(padded);
  const result = Buffer.concat([glb.subarray(0, 20), padded, glb.subarray(end)]);
  result.writeUInt32LE(result.length, 8);
  result.writeUInt32LE(padded.length, 12);
  return result;
}

const importer = host<ScultaSession, Action, string>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, a) {
    s.eval("p = box(1,2,3)");
    s.insertAsset("box.glb", declareExtension(s.exportSceneBytes("glb"), a));
    s.eval('del("p")');
    try {
      const src = a.op === "load" ? 'p = load("box.glb")' : 'load_scene("box.glb")';
      const p = s.eval(src, { strict: true }).parts.p;
      return p?.watertight && Math.abs(p.volume - 6) < 1e-6 ? "box" : "wrong geometry";
    } catch (error) {
      const msg = String(error);
      return msg.includes(a.ext) && msg.includes("uncompressed") ? "needs decoder" : msg;
    }
  },
  close: s => s.free(),
});

export default test<Action, undefined, { importer: typeof importer }>({
  id: "glb-compression",
  hosts: { importer },
  maxSteps: 1,
  choices: () => (["load", "load_scene"] as const).flatMap(op =>
    extensions.flatMap(ext => [false, true].map(required => choice<Action>({ op, ext, required })))),
  act(w, a) { w.hosts.importer.send(a); },
  reply(_w, { action }, result) {
    expect(result, "glb-decoder-" + action.ext).toEqual(action.required ? "needs decoder" : "box");
  },
});
