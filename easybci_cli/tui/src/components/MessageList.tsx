import React from "react";
import { Box, Text } from "ink";
import { THEME } from "../theme.js";
import { formatStepsSummary, formatUiCardDigest } from "../formatters.js";
import { MarkdownText } from "./MarkdownText.js";
import type { ToolStep, TurnItem, UiCard } from "../types.js";

interface TurnViewProps {
  item: TurnItem;
  columns?: number;
}

export const StepSummaryRow: React.FC<{ steps: ToolStep[] }> = ({ steps }) => {
  if (!steps.length) return null;
  const sum = formatStepsSummary(steps);
  return (
    <Box marginBottom={0}>
      <Text color={sum.errorCount > 0 ? THEME.error : THEME.success}>
        {sum.errorCount > 0 ? "✗ " : "✓ "}
      </Text>
      <Text color={THEME.textSecondary}>{sum.countLabel}</Text>
      {sum.errorCount > 0 && (
        <Text color={THEME.error}> ({sum.errorCount} failed)</Text>
      )}
      <Text color={THEME.textMuted}>
        {" "}({sum.toolsLabel})
        {sum.durationLabel ? ` · ${sum.durationLabel}` : ""}
        {"  ·  ctrl+o for details"}
      </Text>
    </Box>
  );
};

export const CardDigestList: React.FC<{ cards: UiCard[] }> = ({ cards }) => {
  if (!cards.length) return null;
  return (
    <Box flexDirection="column" marginBottom={0}>
      {cards.map((card, idx) => (
        <Box key={`${card.kind}-${idx}`}>
          <Text color={THEME.textMuted}>│ </Text>
          <Text
            color={
              card.status === "error"
                ? THEME.error
                : card.status === "warn"
                  ? THEME.warning
                  : THEME.accent
            }
          >
            {formatUiCardDigest(card)}
          </Text>
        </Box>
      ))}
    </Box>
  );
};

export const TurnView: React.FC<TurnViewProps> = ({ item, columns = 100 }) => {
  if (item.kind === "user") {
    return (
      <Box marginTop={1} marginBottom={1}>
        <Text bold color={THEME.accent}>{"> "}</Text>
        <Text bold wrap="wrap">{item.text}</Text>
      </Box>
    );
  }

  if (item.kind === "step_summary") {
    return (
      <Box flexDirection="column" marginTop={0} marginBottom={0}>
        {item.steps && item.steps.length > 0 && <StepSummaryRow steps={item.steps} />}
        {item.cards && item.cards.length > 0 && <CardDigestList cards={item.cards} />}
      </Box>
    );
  }

  if (item.kind === "assistant_header") {
    return (
      <Box marginTop={1} marginBottom={0}>
        <Text bold color={THEME.accentCyan}>∿ </Text>
        <Text bold>EasyBCI</Text>
      </Box>
    );
  }

  if (item.kind === "stream_chunk") {
    return (
      <Box paddingLeft={2} flexDirection="column">
        {item.error ? (
          <Text color={THEME.error} wrap="wrap">
            {item.error}
          </Text>
        ) : (
          <MarkdownText text={item.text} initialInCode={Boolean(item.inCode)} columns={columns} />
        )}
      </Box>
    );
  }

  if (item.kind === "system") {
    return (
      <Box marginTop={0} marginBottom={0} paddingLeft={2}>
        <Text color={item.error ? THEME.error : THEME.textMuted} wrap="wrap">
          {item.error ? `✗ ${item.error}` : `· ${item.text}`}
        </Text>
      </Box>
    );
  }

  return (
    <Box flexDirection="column" marginTop={0} marginBottom={1}>
      {item.steps && item.steps.length > 0 && <StepSummaryRow steps={item.steps} />}
      {item.cards && item.cards.length > 0 && <CardDigestList cards={item.cards} />}
      {(item.text || item.error) && (
        <Box flexDirection="column" marginTop={item.steps?.length ? 1 : 0}>
          <Box>
            <Text bold color={THEME.accentCyan}>∿ </Text>
            <Text bold>EasyBCI</Text>
          </Box>
          <Box paddingLeft={2} flexDirection="column">
            {item.error ? (
              <Text color={THEME.error} wrap="wrap">
                {item.error}
              </Text>
            ) : (
              <MarkdownText text={item.text} columns={columns} />
            )}
          </Box>
        </Box>
      )}
    </Box>
  );
};
