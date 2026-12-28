import { parseSseChunk } from "./formatters.js";
import type {
  GatewayStatus,
  RunEvent,
  SessionSummary,
  SlashCommandDef,
} from "./types.js";

export class GatewayClient {
  readonly baseUrl: string;
  private readonly apiKey: string;

  constructor(baseUrl: string, apiKey: string = "") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
  }

  private headers(extra?: Record<string, string>): Record<string, string> {
    const h: Record<string, string> = { ...(extra || {}) };
    if (this.apiKey) {
      h.Authorization = `Bearer ${this.apiKey}`;
    }
    return h;
  }

  async checkHealth(timeoutMs = 1500): Promise<boolean> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const res = await fetch(`${this.baseUrl}/health`, {
        signal: ctrl.signal,
        headers: this.headers(),
      });
      return res.ok;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  async waitUntilReady(timeoutMs = 25000): Promise<boolean> {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (await this.checkHealth(1000)) return true;
      await new Promise((r) => setTimeout(r, 150));
    }
    return false;
  }

  async getStatus(): Promise<GatewayStatus | null> {
    try {
      const res = await fetch(`${this.baseUrl}/v1/status`, {
        headers: this.headers(),
      });
      if (!res.ok) return null;
      return (await res.json()) as GatewayStatus;
    } catch {
      return null;
    }
  }

  async getCommands(): Promise<SlashCommandDef[]> {
    try {
      const res = await fetch(`${this.baseUrl}/v1/commands`, {
        headers: this.headers(),
      });
      if (!res.ok) return [];
      const body = (await res.json()) as { data?: SlashCommandDef[] };
      return Array.isArray(body.data) ? body.data : [];
    } catch {
      return [];
    }
  }

  async getSessions(limit = 20): Promise<SessionSummary[]> {
    try {
      const res = await fetch(`${this.baseUrl}/v1/sessions?limit=${limit}`, {
        headers: this.headers(),
      });
      if (!res.ok) return [];
      const body = (await res.json()) as { data?: SessionSummary[] };
      return Array.isArray(body.data) ? body.data : [];
    } catch {
      return [];
    }
  }

  async getSessionMessages(
    sessionId: string,
  ): Promise<{ sessionId: string; messages: Array<{ role: string; content: string; tool_name?: string }> }> {
    const res = await fetch(
      `${this.baseUrl}/v1/sessions/${encodeURIComponent(sessionId)}/messages`,
      { headers: this.headers() },
    );
    if (!res.ok) {
      throw new Error(`Failed to load session ${sessionId}: HTTP ${res.status}`);
    }
    const body = (await res.json()) as {
      session_id?: string;
      data?: Array<{ role: string; content: string; tool_name?: string }>;
    };
    return {
      sessionId: body.session_id || sessionId,
      messages: Array.isArray(body.data) ? body.data : [],
    };
  }

  async startRun(input: string, sessionId: string, model?: string): Promise<string> {
    const payload: Record<string, unknown> = {
      input,
      session_id: sessionId,
      interactive_clarify: true,
    };
    if (model) payload.model = model;
    const res = await fetch(`${this.baseUrl}/v1/runs`, {
      method: "POST",
      headers: this.headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => res.statusText);
      throw new Error(`Gateway error (${res.status}): ${detail}`);
    }
    const data = (await res.json()) as { run_id: string };
    return data.run_id;
  }

  async streamRunEvents(
    runId: string,
    onEvent: (ev: RunEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const res = await fetch(`${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/events`, {
      headers: this.headers({ Accept: "text/event-stream" }),
      signal,
    });
    if (!res.ok || !res.body) {
      throw new Error(`SSE stream error (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        const text = decoder.decode(value, { stream: true });
        const { events, rest } = parseSseChunk(buffer, text);
        buffer = rest;
        for (const item of events) {
          const ev = item.data as unknown as RunEvent;
          if (!ev.event) ev.event = item.eventName;
          onEvent(ev);
          if (
            ev.event === "run.completed" ||
            ev.event === "run.failed" ||
            ev.event === "run.cancelled"
          ) {
            void reader.cancel().catch(() => {});
            return;
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  async sendApproval(runId: string, choice: string): Promise<void> {
    await fetch(`${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/approval`, {
      method: "POST",
      headers: this.headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ choice }),
    });
  }

  async sendClarify(runId: string, answer: string): Promise<void> {
    await fetch(`${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/clarify`, {
      method: "POST",
      headers: this.headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ answer }),
    });
  }

  async stopRun(runId: string): Promise<void> {
    try {
      await fetch(`${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/stop`, {
        method: "POST",
        headers: this.headers(),
      });
    } catch {
      // Best-effort cancellation
    }
  }
}
