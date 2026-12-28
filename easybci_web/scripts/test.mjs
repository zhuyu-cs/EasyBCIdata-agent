// Run: node scripts/test.mjs   (esbuild bundles each *.test.ts, node --test runs it)
import { build } from "esbuild";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));

function findTests(dir) {
  const found = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) found.push(...findTests(full));
    else if (entry.name.endsWith(".test.ts")) found.push(relative(root, full));
  }
  return found;
}

const tests = findTests(join(root, "src")).sort();
if (tests.length === 0) {
  console.error("No *.test.ts files found under src/");
  process.exit(1);
}

const outDir = mkdtempSync(join(tmpdir(), "easybci-web-test-"));
let failed = false;
try {
  await build({
    entryPoints: tests.map((t) => resolve(root, t)),
    outdir: outDir,
    outbase: root,
    bundle: true,
    // Mirrors vite.config.ts so a test can import through `@/…` like the app.
    alias: { "@": join(root, "src") },
    platform: "node",
    format: "esm",
    target: "node20",
    external: ["node:*"],
    logLevel: "warning",
  });
  const r = spawnSync(
    process.execPath,
    ["--test", ...tests.map((t) => join(outDir, t.replace(/\.ts$/, ".js")))],
    { stdio: "inherit", cwd: root },
  );
  failed = r.status !== 0;
} finally {
  rmSync(outDir, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
