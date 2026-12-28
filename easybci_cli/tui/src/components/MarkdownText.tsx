import React from "react";
import { Box, Text } from "ink";
import { THEME } from "../theme.js";
import {
  isLooseTableRow,
  isTableDivider,
  isTableRow,
  renderMarkdownTable,
} from "../table.js";

interface MarkdownTextProps {
  text: string;
  initialInCode?: boolean;
  columns?: number;
}

function renderInline(raw: string, keyPrefix: string): React.ReactNode[] {
  const parts = raw.split(
    /(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|~~[^~]+~~|\*[^*\s][^*]*[^*\s]\*|\*[^*\s]\*)/g,
  );
  return parts.map((part, idx) => {
    if (!part) return null;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <Text key={`${keyPrefix}-${idx}`} color={THEME.accentCyan}>
          {part.slice(1, -1)}
        </Text>
      );
    }
    const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part);
    if (linkMatch) {
      const [, label, url] = linkMatch;
      const showUrl = url && url !== label && !url.startsWith("file://");
      return (
        <Text key={`${keyPrefix}-${idx}`}>
          <Text color={THEME.accentCyan} underline>
            {label}
          </Text>
          {showUrl ? <Text color={THEME.textMuted}> ({url})</Text> : null}
        </Text>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <Text key={`${keyPrefix}-${idx}`} bold>
          {part.slice(2, -2)}
        </Text>
      );
    }
    if (part.startsWith("~~") && part.endsWith("~~") && part.length >= 4) {
      return (
        <Text key={`${keyPrefix}-${idx}`} strikethrough color={THEME.textMuted}>
          {part.slice(2, -2)}
        </Text>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length >= 3) {
      return (
        <Text key={`${keyPrefix}-${idx}`} italic>
          {part.slice(1, -1)}
        </Text>
      );
    }
    return <Text key={`${keyPrefix}-${idx}`}>{part}</Text>;
  });
}

/**
 * General-purpose terminal Markdown renderer enforcing clean visual invariants:
 * - Supports headings (#..######), ordered & unordered lists, blockquotes,
 *   fenced code blocks, links, bold/italic/strikethrough/code, and CJK-aligned
 *   rounded box tables with multi-line cell wrapping.
 * - Collapses consecutive blank lines to prevent excessive vertical whitespace.
 */
export const MarkdownText: React.FC<MarkdownTextProps> = ({
  text,
  initialInCode = false,
  columns = 100,
}) => {
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  const nodes: React.ReactNode[] = [];
  let inCode = initialInCode;
  let lastWasBlank = false;
  const hrRule = "─".repeat(Math.min(48, Math.max(20, columns - 12)));

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const quoteMatch = /^\s*>\s?(.*)$/.exec(rawLine);
    const isQuote = Boolean(quoteMatch) && !inCode;
    const line = isQuote ? quoteMatch![1] : rawLine;
    const trimmed = line.trim();
    const quotePrefix = isQuote ? <Text color={THEME.border}>│ </Text> : null;

    if (trimmed.startsWith("```")) {
      lastWasBlank = false;
      if (!inCode) {
        inCode = true;
        const lang = trimmed.slice(3).trim();
        if (lang) {
          nodes.push(
            <Box key={`cl-${i}`}>
              {quotePrefix}
              <Text color={THEME.textMuted}>│ {lang}</Text>
            </Box>,
          );
        }
      } else {
        inCode = false;
      }
      continue;
    }

    if (inCode) {
      lastWasBlank = false;
      nodes.push(
        <Box key={`c-${i}`}>
          <Text color={THEME.border}>│ </Text>
          <Text color={THEME.accentCyan} wrap="wrap">
            {rawLine}
          </Text>
        </Box>,
      );
      continue;
    }

    // Collect contiguous markdown table lines (both |a|b| and borderless GFM a | b + ---|---)
    const nextRawLookahead = i + 1 < lines.length ? lines[i + 1] : "";
    const nextQLookahead = /^\s*>\s?(.*)$/.exec(nextRawLookahead);
    const nextContentLookahead = (isQuote && nextQLookahead ? nextQLookahead[1] : nextRawLookahead).trim();
    const startsBorderlessTable =
      isLooseTableRow(trimmed) && isTableDivider(nextContentLookahead);

    if (isTableRow(trimmed) || startsBorderlessTable) {
      lastWasBlank = false;
      const tableLines: string[] = [trimmed];
      const matchRow = startsBorderlessTable ? isLooseTableRow : isTableRow;
      while (i + 1 < lines.length) {
        const nextRaw = lines[i + 1];
        const nextQ = /^\s*>\s?(.*)$/.exec(nextRaw);
        const nextContent = (isQuote && nextQ ? nextQ[1] : nextRaw).trim();
        if (nextContent && (matchRow(nextContent) || isTableDivider(nextContent))) {
          tableLines.push(nextContent);
          i += 1;
        } else {
          break;
        }
      }
      const maxTableW = Math.max(40, columns - (isQuote ? 6 : 4));
      const rendered = renderMarkdownTable(tableLines, maxTableW);
      rendered.forEach((rLine, rIdx) => {
        if (rLine.kind === "border" || !rLine.cells) {
          nodes.push(
            <Box key={`tbl-${i}-${rIdx}`}>
              {quotePrefix}
              <Text color={THEME.border} wrap="truncate">
                {rLine.text}
              </Text>
            </Box>,
          );
          return;
        }
        const cellColor =
          rLine.kind === "header" ? THEME.accentCyan : THEME.textPrimary;
        const cellBold = rLine.kind === "header";
        nodes.push(
          <Box key={`tbl-${i}-${rIdx}`}>
            {quotePrefix}
            <Text wrap="truncate">
              <Text color={THEME.border}>│ </Text>
              {rLine.cells.map((cell, cIdx) => (
                <React.Fragment key={cIdx}>
                  <Text bold={cellBold} color={cellColor}>
                    {cell}
                  </Text>
                  <Text color={THEME.border}>
                    {cIdx < rLine.cells!.length - 1 ? " │ " : " │"}
                  </Text>
                </React.Fragment>
              ))}
            </Text>
          </Box>,
        );
      });
      continue;
    }

    const headingMatch = /^(#{1,6})\s+(.*)$/.exec(trimmed);
    if (headingMatch) {
      const prevBlank = lastWasBlank;
      lastWasBlank = false;
      const level = headingMatch[1].length;
      nodes.push(
        <Box key={`h-${i}`} marginTop={i > 0 && !prevBlank ? 1 : 0}>
          {quotePrefix}
          <Text bold color={level <= 2 ? THEME.accent : THEME.accentCyan}>
            {renderInline(headingMatch[2], `hi-${i}`)}
          </Text>
        </Box>,
      );
      continue;
    }

    if (/^[-*_]{3,}$/.test(trimmed)) {
      lastWasBlank = false;
      nodes.push(
        <Box key={`hr-${i}`}>
          {quotePrefix}
          <Text color={THEME.border}>{hrRule}</Text>
        </Box>,
      );
      continue;
    }

    const bulletMatch = /^(\s*)[-*•]\s+(.*)$/.exec(line);
    if (bulletMatch) {
      lastWasBlank = false;
      const indent = bulletMatch[1];
      nodes.push(
        <Box key={`b-${i}`}>
          {quotePrefix}
          <Text>{indent}</Text>
          <Text color={THEME.accent}>• </Text>
          <Text wrap="wrap">{renderInline(bulletMatch[2], `bi-${i}`)}</Text>
        </Box>,
      );
      continue;
    }

    const orderedMatch = /^(\s*)(\d+[.)])\s+(.*)$/.exec(line);
    if (orderedMatch) {
      lastWasBlank = false;
      const [, indent, marker, body] = orderedMatch;
      nodes.push(
        <Box key={`ol-${i}`}>
          {quotePrefix}
          <Text>{indent}</Text>
          <Text color={THEME.accent}>{marker} </Text>
          <Text wrap="wrap">{renderInline(body, `oi-${i}`)}</Text>
        </Box>,
      );
      continue;
    }

    if (!trimmed) {
      if (lastWasBlank) continue;
      lastWasBlank = true;
      nodes.push(
        <Box key={`sp-${i}`}>
          {quotePrefix}
          <Text> </Text>
        </Box>,
      );
      continue;
    }

    lastWasBlank = false;
    nodes.push(
      <Box key={`p-${i}`}>
        {quotePrefix}
        <Text wrap="wrap">{renderInline(line, `pi-${i}`)}</Text>
      </Box>,
    );
  }

  return <Box flexDirection="column">{nodes}</Box>;
};
