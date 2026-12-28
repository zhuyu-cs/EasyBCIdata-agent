import type { SlashCommandDef, ToolStep, UiCard } from "./types.js";
import { truncateDisplay } from "./table.js";

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return `${h}h ${remM}m`;
}

export function shortModelName(model: string): string {
  const raw = (model || "model").trim();
  const tail = raw.includes("/") ? raw.split("/").pop() || raw : raw;
  return truncateDisplay(tail, 36);
}

export function truncateLine(text: string, maxLen: number): string {
  return truncateDisplay(text, maxLen);
}

/**
 * Format a compact single-line summary for collapsed tool steps (Gemini CLI style).
 * Example: "10 steps (skill_view, list_data, read_file ×4, inspect_data, +2 more) · 4.2s"
 */
export function formatStepsSummary(steps: ToolStep[]): {
  countLabel: string;
  toolsLabel: string;
  durationLabel: string;
  errorCount: number;
} {
  const realSteps = steps.filter((s) => s.kind !== "note");
  const counts = new Map<string, number>();
  const order: string[] = [];
  let totalDur = 0;
  let errorCount = 0;
  for (const st of realSteps) {
    if (!counts.has(st.tool)) {
      counts.set(st.tool, 0);
      order.push(st.tool);
    }
    counts.set(st.tool, (counts.get(st.tool) || 0) + 1);
    totalDur += st.durationSec || 0;
    if (st.status === "error") errorCount += 1;
  }
  const maxShown = 4;
  const shown = order.slice(0, maxShown).map((name) => {
    const n = counts.get(name) || 1;
    return n > 1 ? `${name} ×${n}` : name;
  });
  if (order.length > maxShown) {
    shown.push(`+${order.length - maxShown} more`);
  }
  const stepWord = realSteps.length === 1 ? "step" : "steps";
  return {
    countLabel: `${realSteps.length} ${stepWord}`,
    toolsLabel: shown.join(", "),
    durationLabel: totalDur >= 0.05 ? `${totalDur.toFixed(1)}s` : "",
    errorCount,
  };
}

export function formatUiCardDigest(card: UiCard): string {
  const metrics = (card.metrics || [])
    .slice(0, 3)
    .map((m) => `${m.label}=${m.value}`)
    .join(" · ");
  const warn = card.warnings && card.warnings.length > 0 ? `  ⚠ ${card.warnings[0]}` : "";
  return `${card.title}${metrics ? ` · ${metrics}` : ""}${warn}`;
}

/**
 * Built-in local commands always available in the TUI even before Gateway connects.
 * Explicitly excludes internal ⚡ BCI loader skills from `/` completion noise.
 */
export const BUILTIN_TUI_COMMANDS: SlashCommandDef[] = [
  { name: "help", command: "/help", description: "Show available commands and shortcuts", category: "General" },
  { name: "new", command: "/new", description: "Start a fresh conversation session", category: "Session", aliases: ["/reset"] },
  { name: "clear", command: "/clear", description: "Clear the visible screen history", category: "Display", aliases: ["/redraw"] },
  { name: "expand", command: "/expand", description: "Toggle Ctrl+O tool details drawer (or /expand all)", category: "Display", aliases: ["/details"] },
  { name: "model", command: "/model", description: "View or switch active model", category: "Model", args_hint: "[model_name]" },
  { name: "sessions", command: "/sessions", description: "List recent saved sessions", category: "Session" },
  { name: "resume", command: "/resume", description: "Resume a previous session by ID", category: "Session", args_hint: "<session_id>" },
  { name: "status", command: "/status", description: "Show runtime model, tools, and session status", category: "General" },
  { name: "history", command: "/history", description: "Show recent input history", category: "Session", args_hint: "[N]" },
  { name: "copy", command: "/copy", description: "Copy last assistant response to clipboard", category: "General" },
  { name: "quit", command: "/quit", description: "Exit EasyBCI", category: "General", aliases: ["/exit", "/q"] },
  { name: "retry", command: "/retry", description: "Resend the last user message", category: "Session" },
  { name: "undo", command: "/undo", description: "Remove the last exchange from view", category: "Session" },
  { name: "save", command: "/save", description: "Export current transcript to a Markdown file", category: "Session", args_hint: "[path]" },
  { name: "usage", command: "/usage", description: "Show token usage for this session", category: "Info" },
  { name: "config", command: "/config", description: "Show active runtime configuration", category: "Configuration" },
  { name: "tools", command: "/tools", description: "List available toolsets", category: "Tools" },
  { name: "skills", command: "/skills", description: "List installed skill categories", category: "Skills" },
  { name: "queue", command: "/queue", description: "Queue a follow-up message while agent is busy", category: "Session", args_hint: "<message>" },
  { name: "cwd", command: "/cwd", description: "Show current working directory", category: "General" },
  { name: "version", command: "/version", description: "Show EasyBCI version and runtime info", category: "Info" },
];

export function filterSlashCommands(
  query: string,
  commands: SlashCommandDef[],
): SlashCommandDef[] {
  const trimmed = query.trim();
  if (!trimmed.startsWith("/")) return [];
  const token = trimmed.split(/\s+/)[0].toLowerCase();
  return commands
    .filter((cmd) => {
      // Never surface internal ⚡ skill-tool entries in slash completion
      if (cmd.description.startsWith("⚡")) return false;
      return (
        cmd.command.toLowerCase().startsWith(token) ||
        (cmd.aliases || []).some((a) => a.toLowerCase().startsWith(token))
      );
    })
    .slice(0, 12);
}

/**
 * Parse raw SSE chunk text into structured RunEvent objects + remaining incomplete buffer.
 */
export function parseSseChunk(
  buffer: string,
  chunk: string,
): { events: Array<{ eventName: string; data: Record<string, unknown> }>; rest: string } {
  const combined = buffer + chunk.replace(/\r\n/g, "\n");
  const blocks = combined.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events: Array<{ eventName: string; data: Record<string, unknown> }> = [];

  for (const block of blocks) {
    if (!block.trim()) continue;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) continue;
    const rawJson = dataLines.join("\n");
    try {
      const parsed = JSON.parse(rawJson);
      if (parsed && typeof parsed === "object") {
        events.push({ eventName, data: parsed as Record<string, unknown> });
      }
    } catch {
      // Ignore malformed/keepalive lines
    }
  }
  return { events, rest };
}
