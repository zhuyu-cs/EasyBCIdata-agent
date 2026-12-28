import assert from "node:assert/strict";
import esbuild from "esbuild";
import { writeFileSync, unlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");

// Bundle formatters.ts to a temp ESM file so tests run directly on Node 20 without tsx overhead
const tmpBundle = join(tmpdir(), `easybci-tui-test-${process.pid}.mjs`);
await esbuild.build({
  entryPoints: [resolve(root, "src/formatters.ts")],
  outfile: tmpBundle,
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node20",
});

try {
  const mod = await import(pathToFileURL(tmpBundle).href);

  // 1. formatDuration
  assert.equal(mod.formatDuration(0), "0s");
  assert.equal(mod.formatDuration(42), "42s");
  assert.equal(mod.formatDuration(132), "2m 12s");
  assert.equal(mod.formatDuration(3660), "1h 1m");

  // 2. formatStepsSummary groups repeated tools and counts failures
  const summary = mod.formatStepsSummary([
    { id: "1", tool: "skill_view", preview: "pipeline", status: "done", durationSec: 0.02 },
    { id: "2", tool: "list_data", preview: "/d", status: "done", durationSec: 0.01 },
    { id: "3", tool: "read_file", preview: "a.py", status: "done", durationSec: 0.8 },
    { id: "4", tool: "read_file", preview: "b.py", status: "done", durationSec: 0.7 },
    { id: "5", tool: "inspect_data", preview: "/d", status: "done", durationSec: 0.2 },
    { id: "6", tool: "terminal", preview: "mkdir", status: "error", durationSec: 0.1 },
  ]);
  assert.equal(summary.countLabel, "6 steps");
  assert.equal(summary.toolsLabel, "skill_view, list_data, read_file ×2, inspect_data, +1 more");
  assert.equal(summary.durationLabel, "1.8s");
  assert.equal(summary.errorCount, 1);

  // 3. filterSlashCommands excludes ⚡ internal skills
  const cmds = [
    ...mod.BUILTIN_TUI_COMMANDS,
    { name: "edf", command: "/edf", description: "⚡ European Data Format loader", category: "skills" },
    { name: "brainvision", command: "/brainvision", description: "⚡ BrainVision loader", category: "skills" },
  ];
  const filtered = mod.filterSlashCommands("/", cmds);
  assert.ok(filtered.some((c) => c.command === "/help"));
  assert.ok(filtered.some((c) => c.command === "/quit"));
  assert.ok(!filtered.some((c) => c.command === "/edf"));
  assert.ok(!filtered.some((c) => c.description.startsWith("⚡")));

  // 4. parseSseChunk handles split chunks and ui_card payloads
  const raw1 = 'event: tool.completed\ndata: {"event":"tool.completed","tool":"scan_dataset","ui_card":{"kind":"governance_audit","title":"Stage-0","status":"ok","metrics":[{"label":"dups","value":"0"}],"warnings":[]}}\n\nevent: message.del';
  const r1 = mod.parseSseChunk("", raw1);
  assert.equal(r1.events.length, 1);
  assert.equal(r1.events[0].data.tool, "scan_dataset");
  assert.ok(r1.rest.includes("message.del"));

  const r2 = mod.parseSseChunk(r1.rest, 'ta\ndata: {"event":"message.delta","delta":"hello"}\n\n');
  assert.equal(r2.events.length, 1);
  assert.equal(r2.events[0].data.delta, "hello");
  assert.equal(r2.rest, "");

  // 5. formatUiCardDigest
  const digest = mod.formatUiCardDigest({
    kind: "baseline_ladder",
    title: "Research Baseline Ladder",
    status: "warn",
    metrics: [{ label: "goal", value: "generic" }, { label: "beats_passthrough", value: "False" }],
    warnings: ["did not beat passthrough"],
  });
  assert.ok(digest.includes("Research Baseline Ladder"));
  assert.ok(digest.includes("beats_passthrough=False"));
  assert.ok(digest.includes("⚠ did not beat passthrough"));

  // 6. Persistent FileHistory parsing, writing & ghost autosuggest
  const tmpHistBundle = join(tmpdir(), `easybci-tui-hist-test-${process.pid}.mjs`);
  const tmpHistFile = join(tmpdir(), `easybci-history-${process.pid}.txt`);
  await esbuild.build({
    entryPoints: [resolve(root, "src/history.ts")],
    outfile: tmpHistBundle,
    bundle: true,
    platform: "node",
    format: "esm",
    target: "node20",
  });
  try {
    const hmod = await import(pathToFileURL(tmpHistBundle).href);
    const sample = "\n# 2026-12-28 14:42:14.201248\n+预处理EEG数据\n+\n\n# 2026-12-28 15:42:42.879997\n+1. y 2. pooled 3. full\n";
    const parsed = hmod.parseFileHistory(sample);
    assert.deepEqual(parsed, ["预处理EEG数据", "1. y 2. pooled 3. full"]);

    hmod.appendPersistentHistory("line1\nline2", tmpHistFile);
    hmod.appendPersistentHistory("inspect /data/sub01.edf", tmpHistFile);
    const reloaded = hmod.loadPersistentHistory(tmpHistFile);
    assert.deepEqual(reloaded, ["line1\nline2", "inspect /data/sub01.edf"]);
    assert.equal(hmod.findHistorySuggestion("inspect ", reloaded), "/data/sub01.edf");
  } finally {
    for (const f of [tmpHistBundle, tmpHistFile]) {
      try { unlinkSync(f); } catch {}
    }
  }

  // 7. Generic display-width, ANSI sanitization, truncation & box-table invariants
  const tmpTableBundle = join(tmpdir(), `easybci-tui-table-test-${process.pid}.mjs`);
  await esbuild.build({
    entryPoints: [resolve(root, "src/table.ts")],
    outfile: tmpTableBundle,
    bundle: true,
    platform: "node",
    format: "esm",
    target: "node20",
  });
  try {
    const tmod = await import(pathToFileURL(tmpTableBundle).href);

    // 7a. Width invariants across ASCII, CJK, fullwidth punctuation, scientific glyphs, ANSI & tabs
    assert.equal(tmod.displayWidth("abc"), 3);
    assert.equal(tmod.displayWidth("中文（测试）"), 12);
    assert.equal(tmod.displayWidth("\x1b[36mcolored\x1b[0m"), 7);
    assert.equal(tmod.displayWidth("a\tb"), 4);

    // 7b. Display-width-aware truncation never exceeds column budget on CJK or ANSI strings
    const truncCjk = tmod.truncateDisplay("这是一段很长的中文状态描述用于验证终端列宽截断规则", 16);
    assert.ok(tmod.displayWidth(truncCjk) <= 16, `Truncated CJK exceeded 16 cols: ${tmod.displayWidth(truncCjk)}`);
    assert.ok(truncCjk.endsWith("…"));
    const truncAnsi = tmod.truncateDisplay("\x1b[31mError:\x1b[0m long diagnostic message here", 14);
    assert.ok(tmod.displayWidth(truncAnsi) <= 14);
    assert.ok(!truncAnsi.includes("\x1b"));

    // 7c. Table alignment & zero-truncation invariants across multiple terminal widths (60, 84, 110)
    const mixedTable = [
      "|  | Metric A（mean ± std） | Metric B | Delta |",
      "|---|---|---:|---:|",
      "| Baseline（对照组 A–B） | 0.812 ±0.015 [ref](https://example.com) | 0.801 | +0.000 |",
      "| Candidate（实验组） | 0.865 ±0.011 **best** `v2` | 0.859 | +0.058 |",
      "| Empty-tail row | 0.500 | | |",
    ];
    for (const widthBudget of [60, 84, 110]) {
      const rendered = tmod.renderMarkdownTable(mixedTable, widthBudget);
      assert.ok(rendered.length >= 7);
      const lineWidths = new Set(rendered.map((r) => tmod.displayWidth(r.text)));
      assert.equal(lineWidths.size, 1, `Mismatched widths at budget=${widthBudget}: ${[...lineWidths]}`);
      assert.ok([...lineWidths][0] <= widthBudget, `Table exceeded budget=${widthBudget}: ${[...lineWidths][0]}`);
      const barPositions = rendered
        .filter((r) => r.kind !== "border")
        .map((r) => {
          const cols = [];
          let w = 0;
          for (const ch of r.text) {
            if (ch === "│") cols.push(w);
            w += tmod.charDisplayWidth(ch);
          }
          return cols.join(",");
        });
      assert.equal(new Set(barPositions).size, 1, `Misaligned │ at budget=${widthBudget}: ${barPositions.join(" | ")}`);
    }

    // 7d. Long multi-script cell wraps completely without "…" data loss
    const longTable = tmod.renderMarkdownTable(
      [
        "| Field | Value |",
        "|---|---|",
        "| Summary | Alpha（参数 1.5×10⁶ µV²，阈值 > 20 kΩ）→ keep intact without ellipsis tail_token_999 |",
      ],
      68,
    );
    const joined = longTable.map((l) => l.text).join("\n");
    assert.ok(joined.includes("tail_token_999"), "Long cell content was truncated instead of wrapped!");
    assert.ok(!joined.includes("…"), "Table cell should wrap instead of inserting ellipsis!");
    assert.equal(new Set(longTable.map((r) => tmod.displayWidth(r.text))).size, 1);

    // 7e. Borderless GFM table, alignments (:--- / :---: / ---:), escaped pipes, and link/strike stripping
    const aligned = tmod.renderMarkdownTable(
      [
        "Name | Score | Gain",
        ":--- | :---: | ---:",
        "item `a\\|b` | ~~old~~ *new* | +0.000",
        "item_2 | [doc](https://example.org) | +0.125",
      ],
      72,
    );
    assert.equal(new Set(aligned.map((r) => tmod.displayWidth(r.text))).size, 1);
    const row1 = aligned.find((r) => r.text.includes("item a|b"));
    assert.ok(row1 && row1.cells, "Escaped pipe should unescape cleanly");
    const row2 = aligned.find((r) => r.text.includes("+0.125"));
    assert.ok(row2 && row2.cells && row2.cells[2].endsWith("+0.125"), "Right-aligned column should end with value");
    assert.ok(row2 && row2.cells && row2.cells[1].includes("doc") && !row2.cells[1].includes("https://"), "Link URL should strip in compact table cell");
  } finally {
    try { unlinkSync(tmpTableBundle); } catch {}
  }

  console.log("All 7 easybci_tui unit test groups passed!");
} finally {
  try {
    unlinkSync(tmpBundle);
  } catch {
    // ignore
  }
}
