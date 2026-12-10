/**
 * Node.js Blender CLI bridge for exporting `.blend` files from Sculta polygon mesh bytes.
 * Used only by CLI/MCP entrypoints in `bin/`; never imported by edge/browser bundles in `lib/`.
 */

import { execFile } from "node:child_process";
import { mkdir, realpath, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

const execFileAsync = promisify(execFile);
const script = fileURLToPath(new URL("./blend-import.py", import.meta.url));
let seq = 0;

/** Convert Sculta polygon mesh bytes into a `.blend` file using a local Blender executable. */
export async function writeBlendFromSourceBytes(sourceBytes, outPath) {
  // Resolve the folder on disk, as the --root check does: path.resolve would collapse a ".."
  // after a symlinked folder on paper and save somewhere else.
  await mkdir(dirname(outPath), { recursive: true });
  const absOut = join(await realpath(dirname(outPath)), basename(outPath));

  const tmpSource = join(tmpdir(), `sculta_blend_bridge_${process.pid}_${++seq}.json`);
  await writeFile(tmpSource, sourceBytes);

  const envBin = process.env.BLENDER_BIN?.trim();
  const candidates = envBin
    ? [envBin]
    : process.platform === "darwin"
      ? ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
      : ["blender"];

  const timeoutMs = Math.min(
    600_000,
    Math.max(5_000, Number(process.env.BLENDER_TIMEOUT_SECS || 60) * 1000 || 60_000)
  );
  try {
    let lastErr = null;
    for (const bin of candidates) {
      try {
        await execFileAsync(bin, [
          "--background", "--factory-startup", "--python-exit-code", "1",
          "--python", script, "--", tmpSource, absOut,
        ], {
          timeout: timeoutMs,
        });
        return;
      } catch (err) {
        if (err && err.code === "ENOENT") {
          lastErr = err;
          continue;
        }
        if (err && err.killed) {
          throw new Error(`Blender .blend export timed out after ${Math.round(timeoutMs / 1000)}s (${bin})`);
        }
        const detail = (err?.stderr || err?.stdout || err?.message || String(err)).trim();
        throw new Error(`Blender .blend export failed (${bin}): ${detail}`);
      }
    }
    throw new Error(
      `Blender executable not found for .blend export (tried: ${candidates.join(", ")}; ` +
        `install Blender or set BLENDER_BIN=/path/to/blender)`
    );
  } finally {
    await unlink(tmpSource).catch(() => {});
  }
}
