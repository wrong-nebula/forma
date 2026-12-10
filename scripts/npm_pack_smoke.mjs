import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const npm = process.env.npm_execpath;
if (!npm) throw new Error("Run this check with npm run test:pack");
const temporary = mkdtempSync(join(tmpdir(), "sculta-pack-smoke-"));
try {
  const [artifact] = JSON.parse(execFileSync(process.execPath, [
    npm, "pack", "--json", "--pack-destination", temporary,
  ], { encoding: "utf8" }));
  execFileSync(process.execPath, [
    npm, "install", "--offline", "--no-audit", "--no-fund", "--ignore-scripts",
    join(temporary, artifact.filename),
  ], { cwd: temporary, stdio: "inherit" });
  execFileSync(process.execPath, ["--input-type=module", "-e", `
    import assert from "node:assert/strict";
    import { evalPipe } from "sculta-3d";
    const observation = await evalPipe("part = box(1, 1, 1)");
    assert.equal(observation.ok, true);
    assert.equal(observation.parts.part.watertight, true);
  `], { cwd: temporary, stdio: "inherit" });
  const version = execFileSync(process.execPath, [
    join(temporary, "node_modules", artifact.name, "bin", "sculta.mjs"), "--version",
  ], { encoding: "utf8" }).trim();
  if (version !== `sculta ${artifact.version}`) throw new Error(`Unexpected packaged CLI version: ${version}`);
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
