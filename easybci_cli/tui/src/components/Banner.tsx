import React from "react";
import { Box, Text } from "ink";
import { EASYBCI_CADUCEUS_LINES, EASYBCI_LOGO_LINES, THEME } from "../theme.js";
import { shortModelName } from "../formatters.js";
import type { BannerCacheData, GatewayStatus } from "../types.js";

interface BannerProps {
  model: string;
  cwd: string;
  sessionId: string;
  gatewayReady: boolean;
  status: GatewayStatus | null;
  bannerCache?: BannerCacheData | null;
  columns: number;
}

function formatToolList(names: string[], maxChars = 45): string {
  const sorted = [...names].sort();
  const full = sorted.join(", ");
  if (full.length <= maxChars) return full;
  const kept: string[] = [];
  let len = 0;
  for (const name of sorted) {
    if (len + name.length + 2 > maxChars - 3) {
      kept.push("...");
      break;
    }
    kept.push(name);
    len += name.length + 2;
  }
  return kept.join(", ");
}

function formatSkillList(names: string[], maxChars = 50): string {
  const sorted = [...names].sort();
  let joined =
    sorted.length > 8
      ? `${sorted.slice(0, 8).join(", ")} +${sorted.length - 8} more`
      : sorted.join(", ");
  if (joined.length > maxChars) {
    joined = joined.slice(0, maxChars - 3) + "...";
  }
  return joined;
}

export const Banner: React.FC<BannerProps> = ({
  model,
  cwd,
  sessionId,
  gatewayReady,
  status,
  bannerCache,
  columns,
}) => {
  const showFullLogo = columns >= 95;
  const showSideBySide = columns >= 84;
  const displayModel = shortModelName(status?.model || model || "EasyBCI");

  const toolsetsMap = status?.toolsets || bannerCache?.toolsets || {};
  const skillsMap = status?.skills || bannerCache?.skills || {};
  const sortedToolsets = Object.keys(toolsetsMap).sort();
  const visibleToolsets = sortedToolsets.slice(0, 8);
  const remainingToolsets = Math.max(0, sortedToolsets.length - 8);

  const sortedSkillCats = Object.keys(skillsMap).sort();
  const totalTools =
    status?.tool_count ??
    bannerCache?.total_tools ??
    sortedToolsets.reduce((acc, k) => acc + (toolsetsMap[k]?.length || 0), 0);
  const totalSkills =
    status?.skill_count ??
    sortedSkillCats.reduce((acc, k) => acc + (skillsMap[k]?.length || 0), 0);

  const summaryParts: string[] = [];
  if (totalTools > 0) summaryParts.push(`${totalTools} tools`);
  if (totalSkills > 0) summaryParts.push(`${totalSkills} skills`);
  summaryParts.push("/help for commands");
  const summaryLine = summaryParts.join(" · ");

  if (!showSideBySide) {
    return (
      <Box flexDirection="column" marginBottom={1}>
        <Box>
          <Text bold color={THEME.accent}>EasyBCI</Text>
          <Text color={THEME.textMuted}> · </Text>
          <Text color={THEME.textSecondary}>{displayModel}</Text>
          <Text color={THEME.textMuted}> │ /help</Text>
        </Box>
        <Text color={THEME.textMuted}>{cwd} · {sessionId}</Text>
      </Box>
    );
  }

  // Match the full-width grandeur of the original Rich Panel(title="EasyBCI Agent")
  const panelWidth = Math.max(84, Math.min(columns, 114));
  const titleText = " EasyBCI Agent ";
  const topInner = Math.max(4, panelWidth - 2 - titleText.length);
  const leftRule = Math.floor(topInner / 2);
  const rightRule = topInner - leftRule;
  const leftColWidth = 38;

  return (
    <Box flexDirection="column" marginBottom={1}>
      {showFullLogo && (
        <Box flexDirection="column" marginTop={1} marginBottom={1}>
          {EASYBCI_LOGO_LINES.map((line, i) => (
            <Text key={i} bold={i < 2} color={line.color}>
              {line.text}
            </Text>
          ))}
        </Box>
      )}

      {/* Titled top border matching original Rich Panel */}
      <Box width={panelWidth}>
        <Text color={THEME.border}>╭{"─".repeat(leftRule)}</Text>
        <Text bold color={THEME.accentCyan}>{titleText}</Text>
        <Text color={THEME.border}>{"─".repeat(rightRule)}╮</Text>
      </Box>

      {/* Panel body with left/right rounded-panel walls */}
      <Box
        width={panelWidth}
        borderStyle="single"
        borderTop={false}
        borderBottom={false}
        borderColor={THEME.border}
        paddingX={2}
        flexDirection="column"
      >
        {/* Top section: full 15-line Caduceus (left) + Available Tools & Skills (right) */}
        <Box flexDirection="row" gap={3}>
          <Box
            width={leftColWidth}
            flexDirection="column"
            alignItems="center"
            justifyContent="center"
          >
            {EASYBCI_CADUCEUS_LINES.map((line, i) => (
              <Text key={i} color={line.color}>
                {line.text}
              </Text>
            ))}
          </Box>

          <Box flexDirection="column" flexGrow={1}>
            <Text bold color={THEME.accent}>Available Tools</Text>
            {visibleToolsets.length > 0 ? (
              visibleToolsets.map((ts) => (
                <Box key={ts}>
                  <Text color={THEME.textMuted}>{ts}: </Text>
                  <Text color={THEME.textPrimary}>
                    {formatToolList(toolsetsMap[ts] || [])}
                  </Text>
                </Box>
              ))
            ) : (
              <Text color={THEME.textMuted}>
                {gatewayReady ? `${totalTools} tools ready` : "Loading tools in background..."}
              </Text>
            )}
            {remainingToolsets > 0 && (
              <Text color={THEME.textMuted}>
                (and {remainingToolsets} more toolsets...)
              </Text>
            )}

            <Box marginTop={1} flexDirection="column">
              <Text bold color={THEME.accent}>Available Skills</Text>
              {sortedSkillCats.length > 0 ? (
                sortedSkillCats.slice(0, 6).map((cat) => (
                  <Box key={cat}>
                    <Text color={THEME.textMuted}>{cat}: </Text>
                    <Text color={THEME.textPrimary}>
                      {formatSkillList(skillsMap[cat] || [])}
                    </Text>
                  </Box>
                ))
              ) : (
                <Text color={THEME.textMuted}>
                  {gatewayReady ? `${totalSkills} skills installed` : "Loading skills in background..."}
                </Text>
              )}
            </Box>

            <Box marginTop={1}>
              <Text color={THEME.textMuted}>{summaryLine}</Text>
            </Box>
          </Box>
        </Box>

        {/* Bottom footer row: Session aligns with EasyBCI · BCI Team and Available Skills */}
        <Box flexDirection="row" gap={3} marginTop={1}>
          <Box width={leftColWidth} flexDirection="column" alignItems="center">
            <Box>
              <Text color={THEME.accent}>EasyBCI</Text>
              <Text color={THEME.textMuted}> · BCI Team</Text>
            </Box>
            <Text color={THEME.textMuted}>{cwd}</Text>
          </Box>

          <Box flexDirection="column" flexGrow={1}>
            <Text bold color={THEME.accent}>Session</Text>
            <Text color={THEME.textSecondary}>{sessionId}</Text>
          </Box>
        </Box>
      </Box>

      {/* Rounded bottom border */}
      <Box width={panelWidth}>
        <Text color={THEME.border}>╰{"─".repeat(Math.max(2, panelWidth - 2))}╯</Text>
      </Box>
    </Box>
  );
};
