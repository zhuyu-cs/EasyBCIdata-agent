import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Box, Static, Text, useApp, useStdout } from "ink";
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import { resolve } from "node:path";
import { GatewayClient } from "./client.js";
import { BUILTIN_TUI_COMMANDS, formatUiCardDigest } from "./formatters.js";
import { appendPersistentHistory, loadPersistentHistory } from "./history.js";
import { Banner } from "./components/Banner.js";
import { TurnView } from "./components/MessageList.js";
import { ToolDrawer } from "./components/ToolDrawer.js";
import { InteractiveModal } from "./components/InteractiveModal.js";
import { Composer } from "./components/Composer.js";
import { StatusBar } from "./components/StatusBar.js";
import { THEME } from "./theme.js";
import type {
  ActiveModalState,
  GatewayStatus,
  RunEvent,
  SlashCommandDef,
  ToolStep,
  TuiLaunchConfig,
  TurnItem,
  UiCard,
} from "./types.js";

interface AppProps {
  config: TuiLaunchConfig;
}

type StaticEntry =
  | { kind: "banner"; id: string }
  | { kind: "turn"; id: string; turn: TurnItem };

export const App: React.FC<AppProps> = ({ config }) => {
  const { exit } = useApp();
  const { stdout } = useStdout();
  const columns = stdout?.columns || 100;

  const client = useMemo(
    () => new GatewayClient(config.gatewayUrl, config.apiKey),
    [config.gatewayUrl, config.apiKey],
  );

  const [sessionId, setSessionId] = useState(config.sessionId);
  const [model, setModel] = useState(config.model);
  const [gatewayReady, setGatewayReady] = useState(false);
  const [status, setStatus] = useState<GatewayStatus | null>(null);
  const [commands, setCommands] = useState<SlashCommandDef[]>(BUILTIN_TUI_COMMANDS);

  const [committedTurns, setCommittedTurns] = useState<TurnItem[]>([]);
  // Load cross-session persistent history from ~/.easybci/.easybci_history on Frame 0!
  const [inputHistory, setInputHistory] = useState<string[]>(() => loadPersistentHistory());
  const [bannerEpoch, setBannerEpoch] = useState(0);
  const lastAssistantTextRef = useRef("");
  const lastUserPromptRef = useRef("");
  const usageRef = useRef<{ input: number; output: number; total: number; turns: number }>({
    input: 0,
    output: 0,
    total: 0,
    turns: 0,
  });
  const pendingQueueRef = useRef<string[]>([]);

  // Live active turn state — only the single current incomplete line lives in
  // the dynamic Ink tree; completed lines flush progressively into <Static> so
  // Ink's dynamic region stays <= 6 rows tall and NEVER clears/shakes the screen!
  const [isBusy, setIsBusy] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [livePartialLine, setLivePartialLine] = useState("");
  const [liveSteps, setLiveSteps] = useState<ToolStep[]>([]);
  const [lastTurnSteps, setLastTurnSteps] = useState<ToolStep[]>([]);
  const [spinnerText, setSpinnerText] = useState("");
  const [modal, setModal] = useState<ActiveModalState>(null);

  // True declarative Ctrl+O drawer state
  const [expanded, setExpanded] = useState(false);

  // Cumulative agent working timer: ticks ONLY while actively computing
  // (paused when idle or waiting for user confirmation/clarification).
  const activeWorkMsRef = useRef(0);
  const activeSpanStartRef = useRef<number | null>(null);
  const [workSeconds, setWorkSeconds] = useState(0);
  const [spinnerTick, setSpinnerTick] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const initialQuerySentRef = useRef(false);

  const persistActiveSession = useCallback(
    (sid: string) => {
      if (!config.activeSessionFile) return;
      try {
        writeFileSync(
          config.activeSessionFile,
          JSON.stringify({ session_id: sid, model }),
          "utf-8",
        );
      } catch {
        // Best-effort exit summary handoff
      }
    },
    [config.activeSessionFile, model],
  );

  useEffect(() => {
    persistActiveSession(sessionId);
  }, [sessionId, persistActiveSession]);

  const isWaitingForUser = Boolean(modal);
  const isActivelyWorking = isBusy && !isWaitingForUser;

  // Animate spinner & accumulate agent working time ONLY while actively computing
  useEffect(() => {
    if (!isActivelyWorking) return;
    activeSpanStartRef.current = Date.now();
    const anim = setInterval(() => {
      setSpinnerTick((t) => (t + 1) % 10000);
      const spanStart = activeSpanStartRef.current;
      const elapsed = spanStart !== null ? Date.now() - spanStart : 0;
      setWorkSeconds(Math.floor((activeWorkMsRef.current + elapsed) / 1000));
    }, 120);
    return () => {
      clearInterval(anim);
      if (activeSpanStartRef.current !== null) {
        activeWorkMsRef.current += Date.now() - activeSpanStartRef.current;
        activeSpanStartRef.current = null;
      }
      setWorkSeconds(Math.floor(activeWorkMsRef.current / 1000));
    };
  }, [isActivelyWorking]);

  const appendTurn = useCallback((turn: Omit<TurnItem, "id" | "timestamp">) => {
    setCommittedTurns((prev) => [
      ...prev,
      { ...turn, id: `t-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`, timestamp: Date.now() },
    ]);
  }, []);

  // Background Gateway connection & metadata sync (does NOT block first paint!)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const ok = await client.waitUntilReady(30000);
      if (cancelled || !ok) return;
      setGatewayReady(true);

      const [st, remoteCmds] = await Promise.all([
        client.getStatus(),
        client.getCommands(),
      ]);
      if (cancelled) return;
      if (st) {
        setStatus(st);
        if (!config.model && st.model) setModel(st.model);
      }
      if (remoteCmds.length > 0) {
        const merged = new Map<string, SlashCommandDef>();
        for (const c of BUILTIN_TUI_COMMANDS) merged.set(c.command, c);
        for (const c of remoteCmds) {
          if (!c.description.startsWith("⚡") && !merged.has(c.command)) {
            merged.set(c.command, c);
          }
        }
        setCommands(Array.from(merged.values()));
      }

      // Resume prior session transcript if requested
      if (config.resumeSessionId) {
        try {
          const loaded = await client.getSessionMessages(config.resumeSessionId);
          if (cancelled) return;
          setSessionId(loaded.sessionId);
          const restored: TurnItem[] = [];
          for (const m of loaded.messages) {
            if (m.role === "user" && m.content) {
              restored.push({
                id: `res-${restored.length}`,
                kind: "user",
                text: m.content,
                timestamp: Date.now(),
              });
            } else if (m.role === "assistant" && m.content) {
              restored.push({
                id: `res-${restored.length}`,
                kind: "assistant",
                text: m.content,
                timestamp: Date.now(),
              });
            }
          }
          if (restored.length > 0) {
            setCommittedTurns(restored);
          }
        } catch (err) {
          appendTurn({ kind: "system", text: "", error: String(err) });
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [client, config.model, config.resumeSessionId, appendTurn]);

  const handleCancelRun = useCallback(() => {
    if (activeRunId) {
      void client.stopRun(activeRunId);
    }
    abortRef.current?.abort();
  }, [activeRunId, client]);

  const runUserPrompt = useCallback(
    async (text: string) => {
      const recordHistory = (entry: string) => {
        appendPersistentHistory(entry);
        setInputHistory((prev) => {
          if (prev.length > 0 && prev[prev.length - 1] === entry) return prev;
          return [...prev.slice(-499), entry];
        });
      };

      appendTurn({ kind: "user", text });
      lastUserPromptRef.current = text;
      recordHistory(text);

      setIsBusy(true);
      setLivePartialLine("");
      setLiveSteps([]);
      setModal(null);

      const accSteps: ToolStep[] = [];
      const accCards: UiCard[] = [];
      let terminalError: string | undefined;
      let anyTextReceived = false;
      let fullAssistantAcc = "";

      // Progressive <Static> stream buffer with intermediate-narration suppression:
      // Short pre-tool narrations ("Let me check...", "I've read...") stay buffered
      // in iterHoldBuf; if tool.started / turn.boundary follows, they move cleanly
      // into the Ctrl+O drawer instead of cluttering the main conversation!
      // Once a substantive final answer streams (>= 360 chars or >= 5 lines, or on
      // run.completed), we emit ONE complete step summary + "∿ EasyBCI" header and
      // progressively commit completed lines/tables to <Static> (zero flicker).
      let headerEmitted = false;
      let summaryEmitted = false;
      let inCodeBlock = false;
      let lastCommittedBlank = false;
      let lineBuf = "";
      let pendingLines: string[] = [];
      let tableBuf: string[] = [];
      let iterHoldBuf = "";
      let iterStreamingToStatic = false;

      const ensureHeader = () => {
        const realToolSteps = accSteps.filter((s) => s.kind !== "note");
        if (!summaryEmitted && (realToolSteps.length > 0 || accCards.length > 0)) {
          summaryEmitted = true;
          appendTurn({
            kind: "step_summary",
            text: "",
            steps: [...accSteps],
            cards: [...accCards],
          });
        }
        if (!headerEmitted) {
          headerEmitted = true;
          appendTurn({ kind: "assistant_header", text: "" });
        }
      };

      const isTableLike = (ln: string) => {
        const stripped = ln.replace(/^\s*>\s?/, "").trim();
        return stripped.startsWith("|") && stripped.endsWith("|") && stripped.length >= 3;
      };

      const isDividerLike = (ln: string) => {
        const stripped = ln.replace(/^\s*>\s?/, "").trim();
        return stripped.includes("-") && stripped.includes("|") && /^[\s:|-]+$/.test(stripped);
      };

      const flushCompletedToStatic = (forceAll: boolean) => {
        if (forceAll && lineBuf.length > 0) {
          pendingLines.push(lineBuf);
          lineBuf = "";
        }
        if (pendingLines.length === 0 && (!forceAll || tableBuf.length === 0)) {
          setLivePartialLine(forceAll ? "" : lineBuf);
          return;
        }
        ensureHeader();

        const chunksToCommit: Array<{ text: string; inCode: boolean }> = [];
        let batch: string[] = [];
        let batchInCode = inCodeBlock;

        const pushBatch = () => {
          if (batch.length > 0) {
            chunksToCommit.push({ text: batch.join("\n"), inCode: batchInCode });
            batch = [];
          }
        };

        for (const ln of pendingLines) {
          const stripped = ln.replace(/^\s*>\s?/, "").trim();
          if (stripped.startsWith("```")) {
            if (tableBuf.length > 0) {
              pushBatch();
              chunksToCommit.push({ text: tableBuf.join("\n"), inCode: false });
              tableBuf = [];
            }
            pushBatch();
            batchInCode = inCodeBlock;
            batch.push(ln);
            pushBatch();
            inCodeBlock = !inCodeBlock;
            batchInCode = inCodeBlock;
            continue;
          }
          if (!inCodeBlock && isTableLike(ln)) {
            pushBatch();
            tableBuf.push(ln);
            continue;
          }
          if (
            !inCodeBlock &&
            tableBuf.length === 0 &&
            isDividerLike(ln) &&
            batch.length > 0 &&
            batch[batch.length - 1].includes("|")
          ) {
            const headerLine = batch.pop()!;
            pushBatch();
            tableBuf.push(headerLine, ln);
            continue;
          }
          if (!inCodeBlock && tableBuf.length > 0 && stripped.includes("|")) {
            tableBuf.push(ln);
            continue;
          }
          if (tableBuf.length > 0) {
            chunksToCommit.push({ text: tableBuf.join("\n"), inCode: false });
            tableBuf = [];
            batchInCode = inCodeBlock;
            lastCommittedBlank = false;
          }
          const isBlank = !inCodeBlock && stripped.length === 0;
          if (isBlank && lastCommittedBlank) {
            continue;
          }
          lastCommittedBlank = isBlank;
          batch.push(ln);
        }
        pendingLines = [];
        pushBatch();

        if (forceAll && tableBuf.length > 0) {
          chunksToCommit.push({ text: tableBuf.join("\n"), inCode: false });
          tableBuf = [];
        }

        for (const ch of chunksToCommit) {
          appendTurn({ kind: "stream_chunk", text: ch.text, inCode: ch.inCode });
        }
        setLivePartialLine(forceAll ? "" : lineBuf);
      };

      const feedVisibleText = (chunk: string) => {
        if (!chunk) return;
        const normalized = chunk.replace(/\r\n/g, "\n");
        const parts = (lineBuf + normalized).split("\n");
        lineBuf = parts.pop() ?? "";
        for (const completed of parts) {
          pendingLines.push(completed);
        }
      };

      const promoteHeldToVisible = () => {
        if (iterStreamingToStatic) return;
        iterStreamingToStatic = true;
        if (iterHoldBuf) {
          fullAssistantAcc += iterHoldBuf;
          feedVisibleText(iterHoldBuf);
          iterHoldBuf = "";
        }
      };

      const stashHeldAsIntermediateNote = () => {
        const noteText = iterHoldBuf.trim();
        if (noteText) {
          accSteps.push({
            id: `note-${accSteps.length + 1}`,
            kind: "note",
            tool: "note",
            preview: noteText,
            status: "done",
          });
          setLiveSteps([...accSteps]);
          setLastTurnSteps([...accSteps]);
        }
        iterHoldBuf = "";
        iterStreamingToStatic = false;
      };

      const ingestDelta = (delta: string) => {
        if (!delta) return;
        anyTextReceived = true;
        if (iterStreamingToStatic) {
          fullAssistantAcc += delta;
          feedVisibleText(delta);
          return;
        }
        iterHoldBuf += delta;
        const nonEmptyLines = iterHoldBuf.split("\n").filter((l) => l.trim().length > 0).length;
        // Short narration stays in spinner until we know whether tools follow;
        // substantive multi-line responses promote to live <Static> streaming.
        if (iterHoldBuf.length >= 360 || nonEmptyLines >= 5) {
          promoteHeldToVisible();
        } else {
          const preview = iterHoldBuf.replace(/\s+/g, " ").trim();
          if (preview) {
            setSpinnerText(preview);
          }
        }
      };

      const flushTimer = setInterval(() => {
        if (iterStreamingToStatic && (pendingLines.length > 0 || lineBuf.length > 0)) {
          flushCompletedToStatic(false);
        }
      }, 90);

      try {
        if (!gatewayReady) {
          setSpinnerText("Starting EasyBCI runtime...");
          const ready = await client.waitUntilReady(30000);
          if (!ready) {
            throw new Error("EasyBCI runtime did not start within 30s. Run `easybci doctor` to inspect logs.");
          }
          setGatewayReady(true);
        }

        setSpinnerText("Thinking...");
        const runId = await client.startRun(text, sessionId, model || undefined);
        setActiveRunId(runId);

        const ctrl = new AbortController();
        abortRef.current = ctrl;

        await client.streamRunEvents(
          runId,
          (ev: RunEvent) => {
            if (ev.event === "message.delta" && ev.delta) {
              ingestDelta(ev.delta);
              return;
            }
            if (ev.event === "turn.boundary") {
              if (!iterStreamingToStatic) {
                stashHeldAsIntermediateNote();
              } else {
                flushCompletedToStatic(true);
                iterStreamingToStatic = false;
              }
              return;
            }
            if (ev.event === "tool.started") {
              if (!iterStreamingToStatic) {
                stashHeldAsIntermediateNote();
              } else if (pendingLines.length > 0 || lineBuf.length > 0) {
                flushCompletedToStatic(true);
                iterStreamingToStatic = false;
              }
              const stepNum = accSteps.filter((s) => s.kind !== "note").length + 1;
              const step: ToolStep = {
                id: ev.tool_call_id || `step-${stepNum}`,
                kind: "tool",
                tool: ev.tool || "tool",
                preview: ev.preview || "",
                status: "running",
              };
              accSteps.push(step);
              setLiveSteps([...accSteps]);
              setLastTurnSteps([...accSteps]);
              setSpinnerText(`[${stepNum}] ${step.tool}${step.preview ? ` ${step.preview}` : ""}`);
              return;
            }
            if (ev.event === "tool.completed") {
              const target =
                accSteps.find((s) => s.kind !== "note" && ev.tool_call_id && s.id === ev.tool_call_id) ||
                [...accSteps].reverse().find((s) => s.kind !== "note" && s.tool === ev.tool && s.status === "running");
              const isErr = Boolean(ev.error);
              if (target) {
                target.status = isErr ? "error" : "done";
                target.durationSec = ev.duration;
                target.resultPreview = ev.result_preview;
                target.uiCard = ev.ui_card;
              } else if (ev.tool) {
                accSteps.push({
                  id: ev.tool_call_id || `step-${accSteps.length + 1}`,
                  kind: "tool",
                  tool: ev.tool,
                  preview: ev.preview || "",
                  status: isErr ? "error" : "done",
                  durationSec: ev.duration,
                  resultPreview: ev.result_preview,
                  uiCard: ev.ui_card,
                });
              }
              if (ev.ui_card) {
                accCards.push(ev.ui_card);
              }
              setLiveSteps([...accSteps]);
              setLastTurnSteps([...accSteps]);
              const doneCount = accSteps.filter((s) => s.kind !== "note").length;
              setSpinnerText(`[${doneCount}] ${ev.tool || "step"} · thinking...`);
              return;
            }
            if (ev.event === "approval.request") {
              if (iterHoldBuf.trim()) {
                promoteHeldToVisible();
              }
              flushCompletedToStatic(true);
              setModal({
                kind: "approval",
                runId,
                command: ev.command || "",
                description: ev.description || "",
                choices: ev.choices || ["once", "session", "always", "deny"],
              });
              return;
            }
            if (ev.event === "clarify.request") {
              if (iterHoldBuf.trim()) {
                promoteHeldToVisible();
              }
              flushCompletedToStatic(true);
              setModal({
                kind: "clarify",
                runId,
                question: ev.question || "Please choose an option:",
                choices: ev.choices || [],
              });
              return;
            }
            if (ev.event === "run.completed") {
              if (ev.usage) {
                usageRef.current.input += Number(ev.usage.input_tokens || 0);
                usageRef.current.output += Number(ev.usage.output_tokens || 0);
                usageRef.current.total += Number(ev.usage.total_tokens || 0);
                usageRef.current.turns += 1;
              }
              if (iterHoldBuf.trim()) {
                promoteHeldToVisible();
              } else if (!headerEmitted && ev.output) {
                iterHoldBuf = ev.output;
                promoteHeldToVisible();
              }
              return;
            }
            if (ev.event === "run.failed") {
              terminalError = typeof ev.error === "string" ? ev.error : "Run failed";
              return;
            }
            if (ev.event === "run.cancelled") {
              if (!anyTextReceived) terminalError = "Cancelled.";
            }
          },
          ctrl.signal,
        );
      } catch (err) {
        if ((err as Error)?.name === "AbortError") {
          terminalError = anyTextReceived ? undefined : "Interrupted.";
        } else {
          terminalError = err instanceof Error ? err.message : String(err);
        }
      } finally {
        clearInterval(flushTimer);
        if (iterHoldBuf.trim() && !terminalError) {
          promoteHeldToVisible();
        }
        flushCompletedToStatic(true);
        const realToolSteps = accSteps.filter((s) => s.kind !== "note");
        if (!summaryEmitted && (realToolSteps.length > 0 || accCards.length > 0)) {
          summaryEmitted = true;
          appendTurn({
            kind: "step_summary",
            text: "",
            steps: [...accSteps],
            cards: [...accCards],
          });
        }
        if (terminalError) {
          ensureHeader();
          appendTurn({ kind: "stream_chunk", text: "", error: terminalError });
        }
        setIsBusy(false);
        setActiveRunId(null);
        setModal(null);
        setSpinnerText("");
        setLivePartialLine("");
        setLiveSteps([]);
        abortRef.current = null;
        if (fullAssistantAcc.trim()) {
          lastAssistantTextRef.current = fullAssistantAcc.trim();
        }
        setLastTurnSteps([...accSteps]);
        // Drain next queued / interrupting user prompt cleanly if present
        const nextQueued = pendingQueueRef.current.shift();
        if (nextQueued) {
          setTimeout(() => {
            void runUserPrompt(nextQueued);
          }, 20);
        }
      }
    },
    [appendTurn, client, gatewayReady, model, sessionId],
  );

  // Execute initial -q query if passed
  useEffect(() => {
    if (config.initialQuery && !initialQuerySentRef.current && gatewayReady) {
      initialQuerySentRef.current = true;
      void runUserPrompt(config.initialQuery);
    }
  }, [config.initialQuery, gatewayReady, runUserPrompt]);

  const handleSlashCommand = useCallback(
    async (raw: string) => {
      const parts = raw.trim().split(/\s+/);
      let base = parts[0].toLowerCase();
      const arg = parts.slice(1).join(" ").trim();

      // Unique prefix resolution matching Python CLI (e.g. /st -> /status, /mo -> /model)
      const knownCmds = new Set<string>([
        ...commands.map((c) => c.command.toLowerCase()),
        ...commands.flatMap((c) => (c.aliases || []).map((a) => a.toLowerCase())),
      ]);
      if (!knownCmds.has(base)) {
        const matches = Array.from(knownCmds).filter((c) => c.startsWith(base));
        if (matches.length === 1) {
          base = matches[0];
        }
      }

      if (base === "/quit" || base === "/exit" || base === "/q") {
        exit();
        return;
      }
      if (base === "/clear" || base === "/redraw") {
        setCommittedTurns([]);
        setBannerEpoch((e) => e + 1);
        return;
      }
      if (base === "/new" || base === "/reset") {
        const d = new Date();
        const pad = (n: number) => String(n).padStart(2, "0");
        const fresh = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}_${randomBytes(3).toString("hex")}`;
        setSessionId(fresh);
        setCommittedTurns([]);
        setLastTurnSteps([]);
        activeWorkMsRef.current = 0;
        if (activeSpanStartRef.current !== null) {
          activeSpanStartRef.current = Date.now();
        }
        setWorkSeconds(0);
        setBannerEpoch((e) => e + 1);
        appendTurn({ kind: "system", text: `Started new session ${fresh}` });
        return;
      }
      if (base === "/expand" || base === "/details") {
        if (arg.toLowerCase() === "all") {
          const allSteps = liveSteps.length > 0 ? liveSteps : lastTurnSteps;
          if (allSteps.length === 0) {
            appendTurn({ kind: "system", text: "No tool steps recorded yet." });
          } else {
            const lines = allSteps.map((s, i) => {
              if (s.kind === "note") {
                return `  · ${s.preview}`;
              }
              const g = s.status === "error" ? "✗" : "✓";
              const dur = s.durationSec ? ` (${s.durationSec.toFixed(2)}s)` : "";
              const card = s.uiCard ? ` — ${formatUiCardDigest(s.uiCard)}` : "";
              return `[${i + 1}/${allSteps.length}] ${g} ${s.tool} ${s.preview}${dur}${card}`;
            });
            appendTurn({ kind: "system", text: lines.join("\n") });
          }
        } else {
          setExpanded((v) => !v);
        }
        return;
      }
      if (base === "/model") {
        if (!arg) {
          appendTurn({
            kind: "system",
            text: `Current model: ${model || status?.model || "default"}  (use /model <model_id> to switch for this session)`,
          });
        } else {
          setModel(arg);
          appendTurn({ kind: "system", text: `Switched active model to ${arg}` });
        }
        return;
      }
      if (base === "/tools") {
        const map = status?.toolsets || config.bannerCache?.toolsets || {};
        const names = Object.keys(map).sort();
        if (names.length === 0) {
          appendTurn({ kind: "system", text: "Tools still loading — try again in a moment." });
        } else {
          const lines = names.map((k) => `${k.padEnd(18)} ${(map[k] || []).join(", ")}`);
          appendTurn({ kind: "system", text: `Available toolsets (${names.length}):\n${lines.join("\n")}` });
        }
        return;
      }
      if (base === "/skills") {
        const map = status?.skills || config.bannerCache?.skills || {};
        const cats = Object.keys(map).sort();
        if (cats.length === 0) {
          appendTurn({ kind: "system", text: "No skills cached yet." });
        } else {
          const lines = cats.map((k) => `${k.padEnd(18)} (${(map[k] || []).length}) ${(map[k] || []).slice(0, 8).join(", ")}`);
          appendTurn({ kind: "system", text: `Installed skill categories:\n${lines.join("\n")}` });
        }
        return;
      }
      if (base === "/history") {
        const n = Math.max(1, Math.min(50, Number(arg) || 15));
        const recent = inputHistory.slice(-n);
        if (recent.length === 0) {
          appendTurn({ kind: "system", text: "No input history recorded yet." });
        } else {
          const lines = recent.map((h, i) => `${String(inputHistory.length - recent.length + i + 1).padStart(3)}. ${h.replace(/\n/g, " ⏎ ")}`);
          appendTurn({ kind: "system", text: `Recent input history (↑/↓ to recall):\n${lines.join("\n")}` });
        }
        return;
      }
      if (base === "/copy") {
        const txt = lastAssistantTextRef.current;
        if (!txt) {
          appendTurn({ kind: "system", text: "No assistant response to copy yet." });
          return;
        }
        let copied = false;
        for (const [cmd, args] of [
          ["wl-copy", []],
          ["xclip", ["-selection", "clipboard"]],
          ["xsel", ["--clipboard", "--input"]],
          ["pbcopy", []],
        ] as Array<[string, string[]]>) {
          try {
            execFileSync(cmd, args, { input: txt, stdio: ["pipe", "ignore", "ignore"] });
            copied = true;
            break;
          } catch {
            // try next clipboard utility
          }
        }
        if (!copied) {
          // OSC 52 fallback for SSH / modern terminals
          const b64 = Buffer.from(txt, "utf-8").toString("base64");
          process.stdout.write(`\x1b]52;c;${b64}\x07`);
        }
        appendTurn({ kind: "system", text: `Copied last response (${txt.length} chars) to clipboard.` });
        return;
      }
      if (base === "/queue") {
        if (!arg) {
          appendTurn({ kind: "system", text: "Usage: /queue <message> — queues a follow-up prompt." });
          return;
        }
        if (isBusy) {
          pendingQueueRef.current.push(arg);
          appendTurn({ kind: "system", text: `Queued follow-up (#${pendingQueueRef.current.length}): ${arg.slice(0, 80)}` });
        } else {
          void runUserPrompt(arg);
        }
        return;
      }
      if (base === "/retry") {
        const last = lastUserPromptRef.current;
        if (!last) {
          appendTurn({ kind: "system", text: "No previous user message to retry." });
          return;
        }
        if (isBusy) {
          appendTurn({ kind: "system", text: "Wait for the current run to finish (or press Esc to cancel) before /retry." });
          return;
        }
        void runUserPrompt(last);
        return;
      }
      if (base === "/undo") {
        let removed = false;
        setCommittedTurns((prev) => {
          for (let idx = prev.length - 1; idx >= 0; idx--) {
            if (prev[idx].kind === "user") {
              removed = true;
              return prev.slice(0, idx);
            }
          }
          return prev;
        });
        setBannerEpoch((e) => e + 1);
        appendTurn({
          kind: "system",
          text: removed ? "Removed the last exchange from view." : "No exchange to undo.",
        });
        return;
      }
      if (base === "/save") {
        const target = resolve(config.cwd, arg || `easybci_${sessionId}.md`);
        const mdLines: string[] = [`# EasyBCI Session ${sessionId}`, ""];
        for (const t of committedTurns) {
          if (t.kind === "user") {
            mdLines.push(`## User\n\n${t.text}\n`);
          } else if (t.kind === "assistant_header") {
            mdLines.push("## EasyBCI\n");
          } else if (t.kind === "stream_chunk" || t.kind === "assistant") {
            mdLines.push(t.text);
          }
        }
        try {
          writeFileSync(target, mdLines.join("\n") + "\n", "utf-8");
          appendTurn({ kind: "system", text: `Saved transcript to ${target}` });
        } catch (err) {
          appendTurn({ kind: "system", text: "", error: `Failed to save transcript: ${String(err)}` });
        }
        return;
      }
      if (base === "/usage") {
        const u = usageRef.current;
        appendTurn({
          kind: "system",
          text:
            u.turns > 0
              ? `Session usage (${u.turns} ${u.turns === 1 ? "turn" : "turns"}): input=${u.input.toLocaleString()} · output=${u.output.toLocaleString()} · total=${u.total.toLocaleString()} tokens`
              : "No completed turns recorded in this session yet.",
        });
        return;
      }
      if (base === "/config") {
        const cur = status;
        appendTurn({
          kind: "system",
          text: [
            `Model:    ${model || cur?.model || "default"}`,
            `Provider: ${cur?.provider || config.provider || "auto"}`,
            `Home:     ${cur?.easybci_home || "~/.easybci"}`,
            `CWD:      ${cur?.cwd || config.cwd}`,
            `Gateway:  ${config.gatewayUrl}`,
            `Session:  ${sessionId}`,
          ].join("\n"),
        });
        return;
      }
      if (base === "/version") {
        appendTurn({
          kind: "system",
          text: `EasyBCI ${status?.version || "0.1"} · Node ${process.version} · Runtime ${gatewayReady ? "connected" : "starting"}`,
        });
        return;
      }
      if (base === "/cwd") {
        appendTurn({ kind: "system", text: `Working directory: ${config.cwd}` });
        return;
      }
      if (base === "/help") {
        const lines = commands
          .filter((c) => !c.description.startsWith("⚡"))
          .slice(0, 18)
          .map((c) => `${c.command.padEnd(16)} ${c.description}`);
        lines.push("Shortcuts:       ↑/↓ history · →/Tab autosuggest · Alt+Enter/Ctrl+J newline · Ctrl+O details · Ctrl+W del word · Ctrl+L clear · Esc cancel · Ctrl+C exit");
        appendTurn({ kind: "system", text: lines.join("\n") });
        return;
      }
      if (base === "/status") {
        const st = await client.getStatus();
        if (st) setStatus(st);
        const cur = st || status;
        appendTurn({
          kind: "system",
          text: cur
            ? `Model: ${cur.model} · Tools: ${cur.tool_count} · Skills: ${cur.skill_count} · Session: ${sessionId} · CWD: ${cur.cwd}`
            : `Model: ${model} · Session: ${sessionId} · Runtime: ${gatewayReady ? "connected" : "starting"}`,
        });
        return;
      }
      if (base === "/sessions") {
        const list = await client.getSessions(10);
        if (list.length === 0) {
          appendTurn({ kind: "system", text: "No saved sessions found." });
        } else {
          const lines = list.map(
            (s) => `${s.id}  (${s.message_count} msgs)  ${s.title || s.preview || "(untitled)"}`,
          );
          appendTurn({ kind: "system", text: `Recent sessions:\n${lines.join("\n")}` });
        }
        return;
      }
      if (base === "/resume") {
        if (!arg) {
          appendTurn({ kind: "system", text: "Usage: /resume <session_id>  (run /sessions to list IDs)" });
          return;
        }
        try {
          const loaded = await client.getSessionMessages(arg);
          setSessionId(loaded.sessionId);
          const restored: TurnItem[] = [];
          for (const m of loaded.messages) {
            if ((m.role === "user" || m.role === "assistant") && m.content) {
              restored.push({
                id: `res-${Date.now()}-${restored.length}`,
                kind: m.role as "user" | "assistant",
                text: m.content,
                timestamp: Date.now(),
              });
            }
          }
          setCommittedTurns(restored);
          appendTurn({ kind: "system", text: `Resumed session ${loaded.sessionId} (${restored.length} messages)` });
        } catch (err) {
          appendTurn({ kind: "system", text: "", error: String(err) });
        }
        return;
      }

      appendTurn({
        kind: "system",
        text: `Unknown command ${base}. Type /help for available commands.`,
      });
    },
    [appendTurn, client, commands, committedTurns, config.bannerCache, config.cwd, config.gatewayUrl, config.provider, exit, gatewayReady, inputHistory, isBusy, lastTurnSteps, liveSteps, model, runUserPrompt, sessionId, status],
  );

  const handleSubmit = useCallback(
    (value: string) => {
      const isSlash = value.startsWith("/") && !value.split(/\s+/)[0].slice(1).includes("/");
      if (isSlash) {
        appendPersistentHistory(value);
        setInputHistory((prev) => (prev[prev.length - 1] === value ? prev : [...prev.slice(-499), value]));
        void handleSlashCommand(value);
        return;
      }
      if (isBusy) {
        // Match Python CLI behavior: typing a new message while busy interrupts & runs it next
        pendingQueueRef.current.push(value);
        appendTurn({ kind: "system", text: "New message received — interrupting current run..." });
        handleCancelRun();
        return;
      }
      void runUserPrompt(value);
    },
    [appendTurn, handleCancelRun, handleSlashCommand, isBusy, runUserPrompt],
  );

  const handleResolveApproval = useCallback(
    (runId: string, choice: string) => {
      setModal(null);
      setSpinnerText("Resuming...");
      void client.sendApproval(runId, choice);
    },
    [client],
  );

  const handleResolveClarify = useCallback(
    (runId: string, answer: string) => {
      setModal(null);
      setSpinnerText("Resuming...");
      void client.sendClarify(runId, answer);
    },
    [client],
  );

  const staticItems: StaticEntry[] = useMemo(
    () => [
      { kind: "banner", id: `banner-${bannerEpoch}` },
      ...committedTurns.map((t) => ({ kind: "turn" as const, id: t.id, turn: t })),
    ],
    [bannerEpoch, committedTurns],
  );

  const drawerSteps = liveSteps.length > 0 ? liveSteps : lastTurnSteps;

  return (
    <Box flexDirection="column">
      <Static items={staticItems}>
        {(entry) =>
          entry.kind === "banner" ? (
            <Banner
              key={entry.id}
              model={model}
              cwd={config.cwd}
              sessionId={sessionId}
              gatewayReady={gatewayReady}
              status={status}
              bannerCache={config.bannerCache}
              columns={columns}
            />
          ) : (
            <TurnView key={entry.id} item={entry.turn} columns={columns} />
          )
        }
      </Static>

      {/* Only the single incomplete line being streamed right now (<= 2 rows) — zero full-screen flicker! */}
      {isBusy && livePartialLine.length > 0 && (
        <Box paddingLeft={2} marginBottom={0}>
          <Text wrap="wrap">{livePartialLine}</Text>
        </Box>
      )}

      {/* Declarative Ctrl+O tool details drawer — mounts/unmounts cleanly in-place */}
      {expanded && (
        <ToolDrawer
          steps={drawerSteps}
          spinnerTick={spinnerTick}
          columns={columns}
        />
      )}

      {/* Interactive approval or clarify prompt */}
      {modal && (
        <InteractiveModal
          modal={modal}
          onResolveApproval={handleResolveApproval}
          onResolveClarify={handleResolveClarify}
        />
      )}

      {/* Live spinner + clean left-brand / right-timer status bar */}
      <StatusBar
        model={status?.model || model}
        workSeconds={workSeconds}
        isBusy={isBusy}
        waitingForUser={isWaitingForUser}
        spinnerText={spinnerText}
        spinnerTick={spinnerTick}
        expanded={expanded}
        columns={columns}
      />

      {/* Open-sided full-width ruled composer with persistent history, autosuggest & slash completion */}
      <Composer
        disabled={Boolean(modal)}
        isBusy={isBusy}
        commands={commands}
        history={inputHistory}
        columns={columns}
        onSubmit={handleSubmit}
        onToggleExpand={() => setExpanded((v) => !v)}
        onCancelRun={handleCancelRun}
        onClearScreen={() => {
          setCommittedTurns([]);
          setBannerEpoch((e) => e + 1);
        }}
        onExit={exit}
      />
    </Box>
  );
};
