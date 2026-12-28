import { test } from "node:test";
import assert from "node:assert/strict";

import { splitMarkdownBlocks } from "./markdownBlocks";

test("a fenced block is marked fenced, a paragraph is not", () => {
  const blocks = splitMarkdownBlocks("intro\n\n```py\nprint(1)\n```\n\noutro", true);
  assert.deepEqual(
    blocks.map((b) => ({ text: b.text, fenced: b.fenced, fenceLang: b.fenceLang })),
    [
      { text: "intro", fenced: false, fenceLang: "" },
      { text: "```py\nprint(1)\n```", fenced: true, fenceLang: "py" },
      { text: "outro", fenced: false, fenceLang: "" },
    ],
  );
});

test("a fence with no language is still fenced", () => {
  // The empty info string must not read as "not a fence".
  const [block] = splitMarkdownBlocks("```\nMEDIA:/data/x.png\n```", true);
  assert.equal(block.fenced, true);
  assert.equal(block.fenceLang, "");
});

test("indented text is not a fence", () => {
  const blocks = splitMarkdownBlocks("    indented MEDIA:/data/x.png", true);
  assert.equal(blocks.every((b) => !b.fenced), true);
});
