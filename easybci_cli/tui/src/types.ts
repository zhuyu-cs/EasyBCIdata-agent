/**
 * Shared protocol types between EasyBCI Gateway HTTP/SSE, WebUI, and Ink TUI.
 */

export interface UiCardMetric {
  label: string;
  value: string;
}

export interface UiCard {
  kind: string;
  tool?: string;
  title: string;
  status: "ok" | "warn" | "error";
  metrics: UiCardMetric[];
  warnings: string[];
}

export interface RunEvent {
  event: string;
  run_id?: string;
  timestamp?: number;
  delta?: string;
  tool?: string;
  preview?: string;
  args?: Record<string, unknown>;
  text?: string;
  duration?: number;
  error?: boolean | string;
  tool_call_id?: string;
  result_preview?: string;
  result_chars?: number;
  ui_card?: UiCard;
  output?: string;
  usage?: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  };
  command?: string;
  description?: string;
  question?: string;
  choices?: string[];
  timeout?: number;
  metadata?: Record<string, unknown>;
}

export interface ToolStep {
  id: string;
  kind?: "tool" | "note";
  tool: string;
  preview: string;
  status: "running" | "done" | "error";
  durationSec?: number;
  resultPreview?: string;
  uiCard?: UiCard;
}

export interface TurnItem {
  id: string;
  kind: "user" | "assistant" | "assistant_header" | "stream_chunk" | "step_summary" | "system";
  text: string;
  inCode?: boolean;
  steps?: ToolStep[];
  cards?: UiCard[];
  error?: string;
  timestamp: number;
}

export interface SlashCommandDef {
  name: string;
  command: string;
  description: string;
  category: string;
  aliases?: string[];
  args_hint?: string;
  cli_only?: boolean;
}

export interface BannerCacheData {
  toolsets: Record<string, string[]>;
  skills: Record<string, string[]>;
  total_tools: number;
}

export interface GatewayStatus {
  version: string;
  model: string;
  provider: string;
  cwd: string;
  easybci_home: string;
  tool_count: number;
  skill_count: number;
  active_runs: number;
  toolsets?: Record<string, string[]>;
  skills?: Record<string, string[]>;
}

export interface SessionSummary {
  id: string;
  title: string;
  preview: string;
  model: string;
  source: string;
  message_count: number;
  started_at?: string;
  last_active?: string;
}

export interface ApprovalModalState {
  kind: "approval";
  runId: string;
  command: string;
  description: string;
  choices: string[];
}

export interface ClarifyModalState {
  kind: "clarify";
  runId: string;
  question: string;
  choices: string[];
}

export type ActiveModalState = ApprovalModalState | ClarifyModalState | null;

export interface TuiLaunchConfig {
  gatewayUrl: string;
  apiKey: string;
  model: string;
  provider: string;
  cwd: string;
  sessionId: string;
  resumeSessionId?: string;
  activeSessionFile?: string;
  initialQuery?: string;
  bannerCache?: BannerCacheData | null;
}
