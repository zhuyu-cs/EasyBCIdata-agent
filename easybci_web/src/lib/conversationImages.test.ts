import { test } from "node:test";
import assert from "node:assert/strict";

import { extractImagePaths, isImagePath, isPreviewablePath } from "./conversationImages";
import type { Turn, TurnItem } from "./turns";

function turn(items: TurnItem[]): Turn {
  return { id: "t", user: null, items, status: "completed" };
}

const text = (s: string): TurnItem => ({ kind: "text", text: s });
const step = (tool: string, preview: string | undefined): TurnItem => ({
  kind: "step",
  step: { id: `${tool}:${preview}`, tool, preview, status: "done" },
});

const FIG = "/home/u/run_preprocess_work_dir/preprocessed_output/figures/sub-1/ses-2/psd.png";

// ── the trigger: a tool *pattern* is not a path ─────────────────────────

test("a glob preview never becomes an image", () => {
  // search_files(pattern="*.png") is the real-world trigger.
  assert.deepEqual(extractImagePaths([turn([step("search_files", "*.png")])]), []);
  assert.equal(isImagePath("*.png"), false);
  assert.equal(isImagePath("figures/**/*.png"), false);
  assert.equal(isImagePath("/data/*.png"), false);
});

test("a relative or extension-less preview never becomes an image", () => {
  assert.equal(isImagePath("psd.png"), false);
  assert.equal(isImagePath("/data/run"), false);
  assert.equal(isImagePath("/data/dir.png/file"), false);
  assert.equal(isImagePath(""), false);
  assert.equal(isImagePath(undefined), false);
});

test("a literal image preview still becomes an image", () => {
  assert.deepEqual(extractImagePaths([turn([step("vision_analyze", FIG)])]), [FIG]);
  assert.equal(isImagePath(FIG), true);
  assert.equal(isImagePath("/data/a.PNG"), true); // extension case is insignificant
});

// ── prose paths ────────────────────────────────────────────────────────

test("an image path written in prose becomes an image", () => {
  assert.deepEqual(extractImagePaths([turn([text(`看图 ${FIG} 的结果`)])]), [FIG]);
});

test("non-image paths in prose stay text", () => {
  assert.deepEqual(extractImagePaths([turn([text("见 /data/run.json 与 /data/x.pkl")])]), []);
});

// ── MEDIA: directives ──────────────────────────────────────────────────

test("MEDIA: paths do not become gallery tiles", () => {
  // The directive renders in place; a gallery copy would be a duplicate.
  assert.deepEqual(extractImagePaths([turn([text(`MEDIA:${FIG}`)])]), []);
});

test("a MEDIA: line does not hide a real prose path after it", () => {
  const body = `MEDIA:/data/one.png\n\n另外 ${FIG} 也值得看`;
  assert.deepEqual(extractImagePaths([turn([text(body)])]), [FIG]);
});

// ── dedupe and ordering ────────────────────────────────────────────────

test("repeated mentions collapse, order of first mention wins", () => {
  const other = "/data/two.png";
  const turns = [
    turn([text(`${FIG} and ${other}`)]),
    turn([step("vision_analyze", FIG), text(other)]),
  ];
  assert.deepEqual(extractImagePaths(turns), [FIG, other]);
});

// ── previewable (non-image) files ──────────────────────────────────────

test("previewable files are recognized but not counted as images", () => {
  assert.equal(isPreviewablePath("/data/report.pdf"), true);
  assert.equal(isImagePath("/data/report.pdf"), false);
  assert.equal(isPreviewablePath("*.csv"), false);
});
