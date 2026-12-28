import React from "react";
import { Box, Text } from "ink";
import { SPINNER_FRAMES, THEME } from "../theme.js";
import { formatDuration, shortModelName, truncateLine } from "../formatters.js";

interface StatusBarProps {
  model: string;
  sessionSeconds: number;
  turnSeconds: number;
  isBusy: boolean;
  waitingForUser?: boolean;
  spinnerText: string;
  spinnerTick: number;
  expanded: boolean;
  columns: number;
}

/**
 * Clean minimal status bar matching user spec:
 * - Above (only while actively computing; hidden when waiting for user input):
 *   braille spinner + contextual ctrl+o hint
 * - Footer row: left "EasyBCI │ <model>", right elapsed timer (zero ctx/cwd clutter)
 */
export const StatusBar: React.FC<StatusBarProps> = ({
  model,
  sessionSeconds,
  turnSeconds,
  isBusy,
  waitingForUser = false,
  spinnerText,
  spinnerTick,
  expanded,
  columns,
}) => {
  const spin = SPINNER_FRAMES[spinnerTick % SPINNER_FRAMES.length];
  const displayModel = shortModelName(model);
  const sessionLbl = formatDuration(sessionSeconds);
  const rightTimer =
    isBusy && !waitingForUser && turnSeconds > 0
      ? `${formatDuration(turnSeconds)} · ${sessionLbl}`
      : sessionLbl;
  const toggleHint = expanded ? "ctrl+o hide details" : "ctrl+o show details";
  const maxSpinner = Math.max(20, columns - 40);

  return (
    <Box flexDirection="column">
      {isBusy && !waitingForUser && spinnerText ? (
        <Box paddingX={1} marginBottom={0}>
          <Text color={THEME.accentCyan}>{spin} </Text>
          <Text color={THEME.textPrimary} italic>
            {truncateLine(spinnerText, maxSpinner)}
          </Text>
          <Text color={THEME.textMuted}>
            {"  "}(esc cancel · {toggleHint})
          </Text>
        </Box>
      ) : null}

      <Box justifyContent="space-between" paddingX={1}>
        <Box>
          <Text bold color={THEME.accent}>EasyBCI</Text>
          <Text color={THEME.textMuted}> │ </Text>
          <Text color={THEME.textSecondary}>{displayModel}</Text>
        </Box>
        <Text color={THEME.textMuted}>{rightTimer}</Text>
      </Box>
    </Box>
  );
};
