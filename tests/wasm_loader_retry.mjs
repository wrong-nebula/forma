import assert from "node:assert/strict";
import { copyFile, cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const root = await mkdtemp(join(tmpdir(), "sculta-loader-retry-"));
try {
  await cp(new URL("../lib/", import.meta.url), join(root, "lib"), { recursive: true });
  const { loadSculta } = await import(pathToFileURL(join(root, "lib", "index.mjs")));
  // A valid WebAssembly module is not necessarily a compatible Sculta engine.
  const emptyModule = await WebAssembly.compile(Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0));
  for (const source of [emptyModule, new WebAssembly.Instance(emptyModule)]) {
    await assert.rejects(loadSculta(source), /missing Sculta engine exports/);
  }
  await assert.rejects(loadSculta(), { code: "ENOENT" });
  await mkdir(join(root, "wasm"));
  await copyFile(new URL("../wasm/sculta.wasm", import.meta.url), join(root, "wasm", "sculta.wasm"));
  const [first, second] = await Promise.all([loadSculta(), loadSculta()]);
  assert.equal(first, second);
  assert.match(first.spec(), /Sculta-Pipe/);
} finally {
  await rm(root, { recursive: true, force: true });
}
