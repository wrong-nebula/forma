import assert from "node:assert/strict";
import { copyFile, cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const root = await mkdtemp(join(tmpdir(), "forma-loader-retry-"));
try {
  await cp(new URL("../lib/", import.meta.url), join(root, "lib"), { recursive: true });
  const { loadForma } = await import(pathToFileURL(join(root, "lib", "index.mjs")));
  await assert.rejects(loadForma(), { code: "ENOENT" });
  await mkdir(join(root, "wasm"));
  await copyFile(new URL("../wasm/forma.wasm", import.meta.url), join(root, "wasm", "forma.wasm"));
  const [first, second] = await Promise.all([loadForma(), loadForma()]);
  assert.equal(first, second);
  assert.match(first.spec(), /Forma-Pipe/);
} finally {
  await rm(root, { recursive: true, force: true });
}
