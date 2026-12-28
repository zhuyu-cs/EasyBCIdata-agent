import React from "react";
import { render } from "ink";
import { randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { App } from "./App.js";
import type { BannerCacheData, TuiLaunchConfig } from "./types.js";

function generateNativeSessionId(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  const hex = randomBytes(3).toString("hex");
  return `${stamp}_${hex}`;
}

function loadBannerCacheSync(): BannerCacheData | null {
  try {
    const home = process.env.EASYBCI_HOME || join(homedir(), ".easybci");
    const raw = readFileSync(join(home, ".banner_cache.json"), "utf-8");
    const data = JSON.parse(raw) as Partial<BannerCacheData>;
    if (data && typeof data === "object" && data.toolsets && data.skills) {
      return {
        toolsets: data.toolsets,
        skills: data.skills,
        total_tools: Number(data.total_tools || 0),
      };
    }
  } catch {
    // Missing or unreadable cache — fall back to live Gateway /v1/status
  }
  return null;
}

function loadLaunchConfig(): TuiLaunchConfig {
  const resume = process.env.EASYBCI_TUI_RESUME || undefined;
  return {
    gatewayUrl: process.env.EASYBCI_GATEWAY_URL || "http://127.0.0.1:8642",
    apiKey: process.env.EASYBCI_GATEWAY_KEY || process.env.API_SERVER_KEY || "",
    model: process.env.EASYBCI_MODEL || process.env.EASYBCI_INFERENCE_MODEL || "EasyBCI",
    provider: process.env.EASYBCI_TUI_PROVIDER || "",
    cwd: process.env.EASYBCI_CWD || process.cwd(),
    sessionId: resume || process.env.EASYBCI_SESSION_ID || generateNativeSessionId(),
    resumeSessionId: resume,
    activeSessionFile: process.env.EASYBCI_TUI_ACTIVE_SESSION_FILE || undefined,
    initialQuery: process.env.EASYBCI_TUI_QUERY || undefined,
    bannerCache: loadBannerCacheSync(),
  };
}

// Fast smoke-check mode for CI/test harnesses without needing a live TTY
if (process.argv.includes("--self-test")) {
  const cfg = loadLaunchConfig();
  console.log(JSON.stringify({ ok: true, entry: "easybci-tui", gatewayUrl: cfg.gatewayUrl, sessionId: cfg.sessionId }));
  process.exit(0);
}

const config = loadLaunchConfig();
const instance = render(<App config={config} />, {
  exitOnCtrlC: false,
});

await instance.waitUntilExit();
process.exit(0);
