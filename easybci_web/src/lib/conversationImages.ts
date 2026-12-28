import type { Turn } from "./turns";

/**
 * Which absolute paths in a conversation are files the dashboard can serve.
 * One rule set, shared by the gallery, the run summary and `MEDIA:` handling,
 * so a path that is not a real file never becomes an <img>.
 *
 * A tool argument is often a *pattern*, not a path: `search_files("*.png")`
 * carries `*.png` as its preview, which ends in a known image extension but
 * addresses nothing. Globs, whitespace and relative paths are all rejected.
 */

export const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "gif", "svg", "webp"]);
export const PREVIEWABLE_EXTS = new Set(["pdf", "csv", "txt", "json", "md", "yaml", "yml", "html", "tsv"]);

const GLOB_CHARS = /[*?[\]{}]/;

/** Absolute, literal, extension-bearing path of a known kind. */
function isLiteralPath(raw: string, exts: Set<string>): boolean {
  const p = raw.trim();
  if (!p.startsWith("/") && !p.startsWith("~/")) return false;
  if (GLOB_CHARS.test(p) || /\s/.test(p)) return false;
  const dot = p.lastIndexOf(".");
  if (dot <= p.lastIndexOf("/")) return false; // no extension
  return exts.has(p.slice(dot + 1).toLowerCase());
}

export function isImagePath(raw: string | undefined): raw is string {
  return !!raw && isLiteralPath(raw, IMAGE_EXTS);
}

export function isPreviewablePath(raw: string | undefined): raw is string {
  return !!raw && isLiteralPath(raw, PREVIEWABLE_EXTS);
}

// Absolute paths written in prose. Restricted to image extensions so ordinary
// sentences ("see /data/run.json") don't become pictures.
const TEXT_IMAGE_RE = /(?:^|\s)(\/(?:[^\s/]+\/)*[^\s/]+\.(?:png|jpg|jpeg|gif|svg|webp))(?=\s|$|[,.);\]}])/gi;

/** `MEDIA:<path>` is an inline media directive — its file renders where it was
 *  written, so it must not also become a gallery tile. */
const MEDIA_TOKEN_RE = /MEDIA:\s*\S+/gi;

/** Image files a conversation refers to, in order of first mention.
 *
 *  Steps contribute their preview only when it is a literal image path — a
 *  tool argument like `*.png` names no file.
 *
 *  The file behind a path can still be missing (deleted, another machine, a
 *  stale run): callers render optimistically and drop what fails to load. */
export function extractImagePaths(turns: Turn[]): string[] {
  const seen = new Set<string>();
  const paths: string[] = [];
  const add = (p: string) => {
    if (!isImagePath(p) || seen.has(p)) return;
    seen.add(p);
    paths.push(p);
  };

  for (const turn of turns) {
    for (const item of turn.items) {
      if (item.kind === "text") {
        const prose = item.text.replace(MEDIA_TOKEN_RE, " ");
        const re = new RegExp(TEXT_IMAGE_RE.source, TEXT_IMAGE_RE.flags);
        let match: RegExpExecArray | null;
        while ((match = re.exec(prose)) !== null) add(match[1]);
      } else if (item.kind === "step") {
        if (item.step.preview) add(item.step.preview);
      }
    }
  }
  return paths;
}
