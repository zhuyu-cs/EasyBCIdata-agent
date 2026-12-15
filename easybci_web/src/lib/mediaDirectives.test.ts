import { test } from "node:test";
import assert from "node:assert/strict";

import { renderMediaDirectives } from "./mediaDirectives";

const FIG = "/home/u/run_preprocess_work_dir/preprocessed_output/figures/sub-1/ses-2/psd.png";

test("an image MEDIA: directive becomes a Markdown image", () => {
  assert.equal(renderMediaDirectives(`MEDIA:${FIG}`), `![psd.png](${FIG})`);
});

test("the directive is rewritten wherever it appears in the text", () => {
  const out = renderMediaDirectives(`先看图：\n\nMEDIA:${FIG}\n\n## 之后\n\n结论如上。`);
  assert.ok(out.includes(`![psd.png](${FIG})`));
  assert.ok(!out.includes("MEDIA:"));
  assert.ok(out.includes("## 之后"));
});

test("a remote image URL keeps its scheme and becomes an image", () => {
  assert.equal(
    renderMediaDirectives("MEDIA:https://example.com/a/b.png"),
    "![b.png](https://example.com/a/b.png)",
  );
});

test("a non-image file becomes a link, not an image", () => {
  assert.equal(renderMediaDirectives("MEDIA:/data/report.pdf"), "[report.pdf](/data/report.pdf)");
  assert.equal(renderMediaDirectives("MEDIA:/data/notes.txt"), "[notes.txt](/data/notes.txt)");
});

test("quoted and backticked paths are unwrapped", () => {
  assert.equal(renderMediaDirectives(`MEDIA:"${FIG}"`), `![psd.png](${FIG})`);
  assert.equal(renderMediaDirectives("MEDIA:`" + FIG + "`"), `![psd.png](${FIG})`);
});

test("whitespace after the colon is tolerated", () => {
  assert.equal(renderMediaDirectives(`MEDIA:   ${FIG}`), `![psd.png](${FIG})`);
});

test("parentheses stay in the link target, which uses the angle-bracket form", () => {
  assert.equal(renderMediaDirectives("MEDIA:/data/a(1).png"), "![a(1).png](</data/a(1).png>)");
});

test("a bare path ends at whitespace; quotes carry the rest", () => {
  // MEDIA: has no terminator, so an unquoted path with a space stops there.
  assert.equal(renderMediaDirectives("MEDIA:/data/a (1).png"), "[a](/data/a) (1).png");
  assert.equal(
    renderMediaDirectives('MEDIA:"/data/a (1).png"'),
    "![a (1).png](</data/a (1).png>)",
  );
});

test("text with no directive is untouched", () => {
  const body = "普通文本 /data/x.png 不是指令";
  assert.equal(renderMediaDirectives(body), body);
});
