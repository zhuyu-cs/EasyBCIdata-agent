import React from "react";
import { Box, Text } from "ink";
import { SPINNER_FRAMES, THEME } from "../theme.js";
import { formatUiCardDigest, truncateLine } from "../formatters.js";
import type { ToolStep } from "../types.js";

interface ToolDrawerProps {
  steps: ToolStep[];
  spinnerTick: number;
  columns: number;
}

/**
 * True declarative Ink collapsible drawer toggled via Ctrl+O.
 * Mounts in-place above the composer when expanded and unmounts cleanly on
 * collapse — zero scrollback pollution, zero duplicate boxes.
 */
export const ToolDrawer: React.FC<ToolDrawerProps> = ({
  steps,
  spinnerTick,
  columns,
}) => {
  const maxWidth = Math.max(40, Math.min(columns - 6, 108));
  const maxVisible = 10;
  const toolCount = steps.filter((s) => s.kind !== "note").length;
  const hiddenCount = Math.max(0, steps.length - maxVisible);
  const visible = steps.slice(-maxVisible);
  const latest = [...steps].reverse().find((s) => s.kind !== "note") || null;
  const spin = SPINNER_FRAMES[spinnerTick % SPINNER_FRAMES.length];

  return (
    <Box
      flexDirection="column"
      borderStyle="round"
      borderColor={THEME.border}
      paddingX={1}
      marginBottom={0}
    >
      <Box justifyContent="space-between">
        <Text bold color={THEME.accent}>
          Execution Details ({toolCount} {toolCount === 1 ? "step" : "steps"})
        </Text>
        <Text color={THEME.textMuted}>ctrl+o collapse · /expand all</Text>
      </Box>

      {steps.length === 0 ? (
        <Text color={THEME.textMuted}>
          No execution steps recorded yet — tool calls and intermediate notes appear here live.
        </Text>
      ) : (
        <Box flexDirection="column" marginTop={0}>
          {hiddenCount > 0 && (
            <Text color={THEME.textMuted}>
              … +{hiddenCount} earlier item(s) (run /expand all to print full log)
            </Text>
          )}
          {visible.map((st) => {
            if (st.kind === "note") {
              return (
                <Box key={st.id}>
                  <Text color={THEME.textMuted} italic>
                    {"· "}
                    {truncateLine(st.preview, Math.max(20, maxWidth - 4))}
                  </Text>
                </Box>
              );
            }
            const glyph =
              st.status === "running"
                ? spin
                : st.status === "error"
                  ? "✗"
                  : "✓";
            const glyphColor =
              st.status === "running"
                ? THEME.accentCyan
                : st.status === "error"
                  ? THEME.error
                  : THEME.success;
            const dur =
              st.durationSec !== undefined && st.durationSec > 0
                ? ` (${st.durationSec.toFixed(2)}s)`
                : "";
            const previewBudget = Math.max(12, maxWidth - st.tool.length - dur.length - 8);
            const prev = st.preview ? `  ${truncateLine(st.preview, previewBudget)}` : "";

            return (
              <Box key={st.id}>
                <Text color={glyphColor}>{glyph} </Text>
                <Text color={THEME.textPrimary}>{st.tool}</Text>
                {prev && <Text color={THEME.textMuted}>{prev}</Text>}
                {dur && <Text color={THEME.textMuted}>{dur}</Text>}
              </Box>
            );
          })}

          {latest && (latest.uiCard || latest.resultPreview) && (
            <Box flexDirection="column" marginTop={0}>
              <Text color={THEME.textMuted}>
                ── latest: {latest.tool} ──
              </Text>
              {latest.uiCard ? (
                <Text color={THEME.accentCyan} wrap="wrap">
                  {formatUiCardDigest(latest.uiCard)}
                </Text>
              ) : (
                <Text color={THEME.textSecondary} wrap="wrap">
                  {truncateLine(latest.resultPreview || "", Math.min(260, maxWidth * 2))}
                </Text>
              )}
            </Box>
          )}
        </Box>
      )}
    </Box>
  );
};
