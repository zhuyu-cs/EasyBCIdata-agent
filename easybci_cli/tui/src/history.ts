/**
 * Persistent input history compatible with prompt_toolkit's FileHistory format
 * (`~/.easybci/.easybci_history`: `# YYYY-MM-DD HH:MM:SS.ffffff` + `+line` lines).
 *
 * Ensures seamless history sharing between the TypeScript + Ink TUI and the
 * Python CLI (`--legacy-cli`).
 */
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

export function getHistoryFilePath(): string {
  const home = process.env.EASYBCI_HOME || join(homedir(), ".easybci");
  return join(home, ".easybci_history");
}

export function parseFileHistory(raw: string): string[] {
  const entries: string[] = [];
  let current: string[] = [];

  const flush = () => {
    while (current.length > 0 && current[current.length - 1] === "") {
      current.pop();
    }
    if (current.length > 0) {
      const joined = current.join("\n").trim();
      if (joined) entries.push(joined);
    }
    current = [];
  };

  for (const line of raw.replace(/\r\n/g, "\n").split("\n")) {
    if (line.startsWith("+")) {
      current.push(line.slice(1));
    } else if (line.startsWith("#")) {
      flush();
    } else if (line === "") {
      flush();
    }
  }
  flush();
  return entries;
}

export function loadPersistentHistory(filePath = getHistoryFilePath(), maxEntries = 500): string[] {
  try {
    const raw = readFileSync(filePath, "utf-8");
    const parsed = parseFileHistory(raw);
    return parsed.slice(-maxEntries);
  } catch {
    return [];
  }
}

export function appendPersistentHistory(entry: string, filePath = getHistoryFilePath()): void {
  const trimmed = String(entry || "").trim();
  if (!trimmed) return;
  try {
    mkdirSync(dirname(filePath), { recursive: true });
    const d = new Date();
    const pad = (n: number, w = 2) => String(n).padStart(w, "0");
    const ts = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}000`;
    const body = trimmed
      .replace(/\r\n/g, "\n")
      .split("\n")
      .map((ln) => `+${ln}`)
      .join("\n");
    appendFileSync(filePath, `\n# ${ts}\n${body}\n`, "utf-8");
  } catch {
    // Never fail input submission if history file is read-only
  }
}

export function findHistorySuggestion(prefix: string, history: string[]): string {
  if (!prefix || prefix.includes("\n")) return "";
  for (let i = history.length - 1; i >= 0; i--) {
    const item = history[i];
    if (item && !item.includes("\n") && item.length > prefix.length && item.startsWith(prefix)) {
      return item.slice(prefix.length);
    }
  }
  return "";
}
