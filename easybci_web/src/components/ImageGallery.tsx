import { useState, useMemo, lazy, Suspense, memo } from "react";
import type { Turn } from "@/lib/turns";
import { fileServeUrl } from "@/lib/api";
import { extractImagePaths } from "@/lib/conversationImages";
import { t } from "@/lib/i18n";

const FilePreview = lazy(() =>
  import("@/components/FilePreview").then((m) => ({ default: m.FilePreview })),
);

/** A path the server could not hand back — the file is gone, was never written,
 *  or sits outside the served roots. Dropped from the gallery rather than left
 *  as a broken tile. */
type LoadState = "loading" | "ok" | "failed";

function Thumbnail({
  path,
  onClick,
  onFail,
}: {
  path: string;
  onClick: () => void;
  onFail: () => void;
}) {
  const fileName = path.split("/").pop() ?? path;
  const src = fileServeUrl(path);
  const [state, setState] = useState<LoadState>("loading");

  if (state === "failed") return null;

  return (
    <button
      onClick={onClick}
      className="group relative aspect-square rounded-md overflow-hidden border border-[var(--border-primary)] hover:border-[var(--accent-blue)] transition-all duration-150 hover:shadow-md"
      title={fileName}
    >
      <img
        src={src}
        alt={fileName}
        className="w-full h-full object-cover"
        loading="lazy"
        onError={() => {
          setState("failed");
          onFail();
        }}
        onLoad={() => setState("ok")}
      />
      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/20 transition-colors duration-150 flex items-center justify-center">
        <svg
          width="20"
          height="20"
          viewBox="0 0 20 20"
          fill="none"
          className="text-white opacity-0 group-hover:opacity-100 transition-opacity duration-150 drop-shadow-lg"
        >
          <path
            d="M3 10s3-5 7-5 7 5 7 5-3 5-7 5-7-5-7-5z"
            stroke="currentColor"
            strokeWidth="1.5"
            fill="none"
          />
          <circle cx="10" cy="10" r="2.5" stroke="currentColor" strokeWidth="1.5" fill="none" />
        </svg>
      </div>
      <div className="absolute bottom-0 inset-x-0 px-1.5 py-1 bg-gradient-to-t from-black/50 to-transparent">
        <span className="text-[11px] text-white/90 truncate block font-mono">
          {fileName}
        </span>
      </div>
    </button>
  );
}

function DownloadButton({ path }: { path: string }) {
  const src = fileServeUrl(path);
  const fileName = path.split("/").pop() ?? "image";

  return (
    <a
      href={src}
      download={fileName}
      className="w-6 h-6 flex items-center justify-center rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] transition-colors"
      title={t("Download")}
    >
      <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
        <path d="M6 1v8M6 9L3 6M6 9l3-3M2 11h8" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </a>
  );
}

interface Props {
  turns: Turn[];
  /** Skip the trailing turn — it is still streaming, and its paths may be
   *  half-written. */
  excludeLast?: boolean;
}

function ImageGalleryImpl({ turns, excludeLast = false }: Props) {
  const images = useMemo(
    () => extractImagePaths(excludeLast ? turns.slice(0, -1) : turns),
    [turns, excludeLast],
  );
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  // Paths the browser could not load. Kept here, above the thumbnails, so a
  // tile that fails is gone for good instead of reappearing on the next render.
  const [failed, setFailed] = useState<ReadonlySet<string>>(() => new Set());
  const shown = images.filter((p) => !failed.has(p));

  const onFail = (path: string) =>
    setFailed((prev) => (prev.has(path) ? prev : new Set(prev).add(path)));

  if (shown.length === 0) return null;

  return (
    <>
      <div className="rounded-lg border border-[var(--border-primary)] overflow-hidden animate-fade-in">
        <div className="px-3 py-1.5 bg-[var(--bg-tertiary)] border-b border-[var(--border-primary)] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" className="text-[var(--text-muted)]">
              <rect x="1.5" y="2.5" width="11" height="9" rx="1" stroke="currentColor" strokeWidth="1.1" />
              <circle cx="4.5" cy="5.5" r="1" stroke="currentColor" strokeWidth="0.8" />
              <path d="M1.5 9.5l3-3 2 2 3-3 3 3" stroke="currentColor" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span className="text-[11px] font-medium text-[var(--text-muted)]">
              {t("Images in Conversation")}
            </span>
            <span className="text-[11px] text-[var(--text-faint)]">
              {shown.length}
            </span>
          </div>
          {shown.length === 1 && <DownloadButton path={shown[0]} />}
        </div>

        <div
          className="p-2 grid gap-2"
          style={{
            gridTemplateColumns: `repeat(${Math.min(shown.length, 4)}, 1fr)`,
          }}
        >
          {shown.map((path) => (
            <Thumbnail
              key={path}
              path={path}
              onClick={() => setPreviewPath(path)}
              onFail={() => onFail(path)}
            />
          ))}
        </div>

        {shown.length > 1 && (
          <div className="px-3 py-1.5 border-t border-[var(--border-primary)] flex items-center gap-1">
            {shown.map((path) => (
              <DownloadButton key={path} path={path} />
            ))}
          </div>
        )}
      </div>

      {previewPath && (
        <Suspense fallback={null}>
          <FilePreview
            filePath={previewPath}
            siblings={shown}
            onNavigate={setPreviewPath}
            onClose={() => setPreviewPath(null)}
          />
        </Suspense>
      )}
    </>
  );
}

// Streaming replaces the turns array on every flush, but only its last element
// changes; the gallery re-renders only when a settled turn does.
function settledEqual(a: Props, b: Props): boolean {
  if (a.excludeLast !== b.excludeLast) return false;
  const n = a.excludeLast ? a.turns.length - 1 : a.turns.length;
  const m = b.excludeLast ? b.turns.length - 1 : b.turns.length;
  if (n !== m) return false;
  for (let i = 0; i < n; i++) if (a.turns[i] !== b.turns[i]) return false;
  return true;
}

export const ImageGallery = memo(ImageGalleryImpl, settledEqual);
