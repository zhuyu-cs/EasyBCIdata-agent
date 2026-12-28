/**
 * CJK-accurate display-width helpers and Unicode box-drawing Markdown table renderer.
 *
 * Ensures Chinese / English / scientific-symbol tables align to the exact
 * terminal column without truncation or jagged borders.
 */

function isFullWidthCodePoint(cp: number): boolean {
  if (cp < 0x1100) return false;
  return (
    (cp >= 0x1100 && cp <= 0x115f) ||
    cp === 0x231a ||
    cp === 0x231b ||
    cp === 0x2329 ||
    cp === 0x232a ||
    (cp >= 0x23e9 && cp <= 0x23f3) ||
    cp === 0x25fd ||
    cp === 0x25fe ||
    cp === 0x2614 ||
    cp === 0x2615 ||
    (cp >= 0x2648 && cp <= 0x2653) ||
    cp === 0x267f ||
    cp === 0x2693 ||
    cp === 0x26a1 ||
    cp === 0x26aa ||
    cp === 0x26ab ||
    cp === 0x26bd ||
    cp === 0x26be ||
    cp === 0x26c4 ||
    cp === 0x26c5 ||
    cp === 0x26ce ||
    cp === 0x26d4 ||
    cp === 0x26ea ||
    cp === 0x26f2 ||
    cp === 0x26f3 ||
    cp === 0x26f5 ||
    cp === 0x26fa ||
    cp === 0x26fd ||
    cp === 0x2705 ||
    cp === 0x270a ||
    cp === 0x270b ||
    cp === 0x2728 ||
    cp === 0x274c ||
    cp === 0x274e ||
    (cp >= 0x2753 && cp <= 0x2755) ||
    cp === 0x2757 ||
    (cp >= 0x2795 && cp <= 0x2797) ||
    cp === 0x27b0 ||
    cp === 0x27bf ||
    cp === 0x2b1b ||
    cp === 0x2b1c ||
    cp === 0x2b50 ||
    cp === 0x2b55 ||
    (cp >= 0x2e80 && cp <= 0x303e) || // CJK Radicals, Ideographic, CJK Symbols & Punctuation
    (cp >= 0x3040 && cp <= 0x33ff) || // Hiragana, Katakana, Bopomofo, CJK Compat
    (cp >= 0x3400 && cp <= 0x4dbf) || // CJK Unified Ideographs Ext A
    (cp >= 0x4e00 && cp <= 0xa4cf) || // CJK Unified Ideographs + Yi
    (cp >= 0xa960 && cp <= 0xa97f) || // Hangul Jamo Ext A
    (cp >= 0xac00 && cp <= 0xd7a3) || // Hangul Syllables
    (cp >= 0xf900 && cp <= 0xfaff) || // CJK Compatibility Ideographs
    (cp >= 0xfe10 && cp <= 0xfe19) || // Vertical forms
    (cp >= 0xfe30 && cp <= 0xfe6f) || // CJK Compatibility Forms
    (cp >= 0xff01 && cp <= 0xff60) || // Fullwidth ASCII / Punctuation （），：！？
    (cp >= 0xffe0 && cp <= 0xffe6) || // Fullwidth signs
    (cp >= 0x1f300 && cp <= 0x1faff) || // Emoji blocks
    (cp >= 0x20000 && cp <= 0x3fffd) // CJK Ext B..G
  );
}

function isZeroWidthCodePoint(cp: number): boolean {
  return (
    cp === 0x200b ||
    cp === 0x200c ||
    cp === 0x200d ||
    cp === 0xfe0e ||
    cp === 0xfe0f ||
    (cp >= 0x0300 && cp <= 0x036f) ||
    (cp >= 0x1ab0 && cp <= 0x1aff) ||
    (cp >= 0x1dc0 && cp <= 0x1dff) ||
    (cp >= 0x20d0 && cp <= 0x20ff) ||
    (cp >= 0xfe20 && cp <= 0xfe2f)
  );
}

const ANSI_RE = /\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07/g;

export function stripAnsi(str: string): string {
  return String(str || "").replace(ANSI_RE, "");
}

export function charDisplayWidth(ch: string): number {
  const cp = ch.codePointAt(0);
  if (cp === undefined || cp < 0x20 || (cp >= 0x7f && cp < 0xa0)) return 0;
  if (isZeroWidthCodePoint(cp)) return 0;
  return isFullWidthCodePoint(cp) ? 2 : 1;
}

export function displayWidth(str: string): number {
  const clean = stripAnsi(str).replace(/\t/g, "  ");
  let w = 0;
  for (const ch of clean) {
    w += charDisplayWidth(ch);
  }
  return w;
}

/**
 * Truncate any string (ASCII, CJK, symbols, ANSI-containing) to fit strictly
 * within `maxCols` terminal display columns.
 */
export function truncateDisplay(str: string, maxCols: number): string {
  const single = stripAnsi(str).replace(/\s+/g, " ").trim();
  const limit = Math.max(1, maxCols);
  if (displayWidth(single) <= limit) return single;
  if (limit <= 3) return ".".repeat(limit);
  const target = limit - 1; // reserve 1 col for "…"
  let out = "";
  let w = 0;
  for (const ch of single) {
    const cw = charDisplayWidth(ch);
    if (w + cw > target) break;
    out += ch;
    w += cw;
  }
  return out.trimEnd() + "…";
}

export type TableAlign = "left" | "center" | "right";

export function padDisplayEnd(str: string, targetWidth: number): string {
  const w = displayWidth(str);
  if (w >= targetWidth) return str;
  return str + " ".repeat(targetWidth - w);
}

export function padDisplayAligned(
  str: string,
  targetWidth: number,
  align: TableAlign = "left",
): string {
  const w = displayWidth(str);
  if (w >= targetWidth) return str;
  const pad = targetWidth - w;
  if (align === "right") return " ".repeat(pad) + str;
  if (align === "center") {
    const left = Math.floor(pad / 2);
    return " ".repeat(left) + str + " ".repeat(pad - left);
  }
  return str + " ".repeat(pad);
}

export function wrapDisplayLine(str: string, maxWidth: number): string[] {
  const clean = str.replace(/\s+/g, " ").trim();
  if (!clean) return [""];
  const limit = Math.max(2, maxWidth);
  if (displayWidth(clean) <= limit) return [clean];

  const lines: string[] = [];
  let cur = "";
  let curW = 0;
  const chars = Array.from(clean);

  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    const cw = charDisplayWidth(ch);
    if (curW + cw > limit && cur.length > 0) {
      // Prefer breaking cleanly at a nearby ASCII space when the tail + ch fits in limit
      const lastSpace = cur.lastIndexOf(" ");
      if (lastSpace > Math.floor(cur.length * 0.45)) {
        const tail = cur.slice(lastSpace + 1);
        if (displayWidth(tail) + cw <= limit) {
          lines.push(cur.slice(0, lastSpace).trimEnd());
          cur = tail + ch;
          curW = displayWidth(cur);
          continue;
        }
      }
      lines.push(cur.trimEnd());
      cur = ch === " " ? "" : ch;
      curW = ch === " " ? 0 : cw;
    } else {
      if (cur.length === 0 && ch === " ") continue;
      cur += ch;
      curW += cw;
    }
  }
  if (cur.length > 0) lines.push(cur.trimEnd());
  return lines.length > 0 ? lines : [""];
}

export function stripInlineMarkdown(s: string): string {
  return stripAnsi(s)
    .replace(/\t/g, "  ")
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/~~([^~]+)~~/g, "$1")
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;!?]|$)/g, "$1$2")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\\\|/g, "|")
    .trim();
}

export function isTableRow(line: string): boolean {
  const t = line.trim();
  return t.startsWith("|") && t.endsWith("|") && t.length >= 3;
}

export function isLooseTableRow(line: string): boolean {
  const t = line.trim();
  return t.includes("|") && t.length >= 3;
}

export function isTableDivider(line: string): boolean {
  const t = line.trim();
  if (!t.includes("-")) return false;
  if (/^\|[\s:|-]+\|$/.test(t)) return true;
  // Borderless GFM divider: e.g. "--- | :---: | ---: "
  return t.includes("|") && /^[\s:|-]+$/.test(t);
}

function splitRawCells(line: string): string[] {
  let inner = line.trim();
  if (inner.startsWith("|")) inner = inner.slice(1);
  if (inner.endsWith("|") && !inner.endsWith("\\|")) inner = inner.slice(0, -1);
  // Split on unescaped pipe characters
  const cells: string[] = [];
  let cur = "";
  for (let i = 0; i < inner.length; i++) {
    if (inner[i] === "\\" && inner[i + 1] === "|") {
      cur += "\\|";
      i += 1;
    } else if (inner[i] === "|") {
      cells.push(cur);
      cur = "";
    } else {
      cur += inner[i];
    }
  }
  cells.push(cur);
  return cells;
}

function splitTableCells(line: string): string[] {
  return splitRawCells(line).map((c) => stripInlineMarkdown(c));
}

function parseAlignments(rawTableLines: string[]): TableAlign[] {
  const div = rawTableLines.find((ln) => isTableDivider(ln));
  if (!div) return [];
  return splitRawCells(div).map((raw) => {
    const t = raw.trim();
    const left = t.startsWith(":");
    const right = t.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    return "left";
  });
}

export interface RenderedTableLine {
  kind: "border" | "header" | "row";
  text: string;
  /** Padded cell strings (present for header/row lines so renderers can color borders separately) */
  cells?: string[];
}

/**
 * Render Markdown pipe-table rows into pixel-aligned rounded Unicode box-drawing lines
 * with exact CJK display widths, column alignments, and automatic multi-line cell wrapping.
 */
export function renderMarkdownTable(
  rawTableLines: string[],
  maxTotalWidth: number,
): RenderedTableLine[] {
  const alignments = parseAlignments(rawTableLines);
  const parsedRows = rawTableLines
    .filter((ln) => !isTableDivider(ln))
    .map(splitTableCells);
  if (parsedRows.length === 0) return [];

  const colCount = Math.max(1, ...parsedRows.map((r) => r.length));
  const normalized = parsedRows.map((r) =>
    Array.from({ length: colCount }, (_, i) => r[i] ?? ""),
  );

  // Natural display width of each column
  const natural = Array.from({ length: colCount }, (_, c) =>
    Math.max(2, ...normalized.map((row) => displayWidth(row[c]))),
  );

  // Border chrome: "│ " + (colCount-1)*" │ " + " │" = 3*colCount + 1
  const chrome = 3 * colCount + 1;
  const availContent = Math.max(colCount * 4, maxTotalWidth - chrome);
  const widths = [...natural];
  let sumW = widths.reduce((a, b) => a + b, 0);

  // Proportionally shrink only the widest columns when natural width exceeds terminal width
  const minColW = Math.max(4, Math.min(8, Math.floor(availContent / colCount)));
  while (sumW > availContent) {
    let widestIdx = -1;
    let widestVal = minColW;
    for (let c = 0; c < colCount; c++) {
      if (widths[c] > widestVal) {
        widestVal = widths[c];
        widestIdx = c;
      }
    }
    if (widestIdx === -1) break;
    widths[widestIdx] -= 1;
    sumW -= 1;
  }

  const hRule = (left: string, mid: string, right: string) =>
    left + widths.map((w) => "─".repeat(w + 2)).join(mid) + right;

  const out: RenderedTableLine[] = [];
  out.push({ kind: "border", text: hRule("╭", "┬", "╮") });

  normalized.forEach((row, rIdx) => {
    const wrappedCols = row.map((cell, cIdx) => wrapDisplayLine(cell, widths[cIdx]));
    const rowHeight = Math.max(1, ...wrappedCols.map((lines) => lines.length));
    for (let lineIdx = 0; lineIdx < rowHeight; lineIdx++) {
      const cells = wrappedCols.map((colLines, cIdx) =>
        padDisplayAligned(colLines[lineIdx] ?? "", widths[cIdx], alignments[cIdx] ?? "left"),
      );
      out.push({
        kind: rIdx === 0 ? "header" : "row",
        text: `│ ${cells.join(" │ ")} │`,
        cells,
      });
    }
    if (rIdx === 0 && normalized.length > 1) {
      out.push({ kind: "border", text: hRule("├", "┼", "┤") });
    }
  });

  out.push({ kind: "border", text: hRule("╰", "┴", "╯") });
  return out;
}
