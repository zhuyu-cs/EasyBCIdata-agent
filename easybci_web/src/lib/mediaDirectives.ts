/**
 * `MEDIA:<path>` is the agent's inline-media directive (prompt_builder
 * PLATFORM_HINTS["webui"]). The browser gets the reply text verbatim, so
 * without this the tag shows up as a raw path in the answer. Rewriting it into
 * Markdown lets the existing renderers do the work: `![](path)` goes through
 * MarkdownImage (which resolves local paths and degrades to a chip when the
 * file can't be served), `[name](path)` through the link override.
 */

import { IMAGE_EXTS } from "./conversationImages";

/** `MEDIA:` then a token, optionally wrapped in `quotes` or backticks. */
const MEDIA_RE = /MEDIA:\s*(`([^`\n]+)`|"([^"\n]+)"|'([^'\n]+)'|(\S+))/g;

function fileName(path: string): string {
  const clean = path.split(/[?#]/)[0];
  return clean.split("/").pop() || clean;
}

/** Markdown link/image targets break on parentheses; the `<...>` destination
 *  form carries them (and spaces) through unchanged. */
function linkTarget(path: string): string {
  return /[()\s]/.test(path) ? `<${path}>` : path;
}

/** Unlike prose scanning, a media directive names exactly one file, so a
 *  quoted path may contain spaces and need not be a literal glob check. */
function isMediaImage(path: string): boolean {
  const clean = path.split(/[?#]/)[0];
  const dot = clean.lastIndexOf(".");
  if (dot <= clean.lastIndexOf("/")) return false;
  return IMAGE_EXTS.has(clean.slice(dot + 1).toLowerCase());
}

export function renderMediaDirectives(text: string): string {
  if (!text.includes("MEDIA:")) return text;
  return text.replace(MEDIA_RE, (_m, _token, bt, dq, sq, bare) => {
    const raw = (bt ?? dq ?? sq ?? bare ?? "").trim();
    if (!raw) return "";
    const name = fileName(raw);
    const target = linkTarget(raw);
    return `${isMediaImage(raw) ? "!" : ""}[${name}](${target})`;
  });
}
