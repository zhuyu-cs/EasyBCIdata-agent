import React, { useMemo, useRef, useState } from "react";
import { Box, Text, useInput } from "ink";
import { THEME } from "../theme.js";
import { filterSlashCommands, truncateLine } from "../formatters.js";
import { findHistorySuggestion } from "../history.js";
import type { SlashCommandDef } from "../types.js";

interface ComposerProps {
  disabled: boolean;
  isBusy: boolean;
  commands: SlashCommandDef[];
  history: string[];
  columns: number;
  onSubmit: (value: string) => void;
  onToggleExpand: () => void;
  onCancelRun: () => void;
  onClearScreen: () => void;
  onExit: () => void;
}

function prevWordBoundary(text: string, pos: number): number {
  let i = Math.max(0, pos - 1);
  while (i > 0 && /\s/.test(text[i])) i--;
  while (i > 0 && !/\s/.test(text[i - 1])) i--;
  return i;
}

function nextWordBoundary(text: string, pos: number): number {
  let i = Math.min(text.length, pos);
  while (i < text.length && !/\s/.test(text[i])) i++;
  while (i < text.length && /\s/.test(text[i])) i++;
  return i;
}

export const Composer: React.FC<ComposerProps> = ({
  disabled,
  isBusy,
  commands,
  history,
  columns,
  onSubmit,
  onToggleExpand,
  onCancelRun,
  onClearScreen,
  onExit,
}) => {
  const [value, setValue] = useState("");
  const [cursor, setCursor] = useState(0);
  const [histIdx, setHistIdx] = useState(-1);
  const [menuIdx, setMenuIdx] = useState(0);
  const [lastCtrlC, setLastCtrlC] = useState(0);
  const draftRef = useRef("");

  const suggestions = useMemo(
    () => (value.startsWith("/") && !value.includes(" ") && !value.includes("\n") ? filterSlashCommands(value, commands) : []),
    [value, commands],
  );

  const clampedMenuIdx = suggestions.length > 0 ? Math.min(menuIdx, suggestions.length - 1) : 0;

  // Inline dimmed ghost autosuggest from persistent history (when cursor at end of line)
  const ghostSuggestion = useMemo(() => {
    if (suggestions.length > 0 || cursor !== value.length || !value) return "";
    return findHistorySuggestion(value, history);
  }, [suggestions.length, cursor, value, history]);

  useInput(
    (input, key) => {
      // Ctrl+O always toggles the live ToolDrawer in-place
      if (key.ctrl && input.toLowerCase() === "o") {
        onToggleExpand();
        return;
      }

      // Ctrl+L cleanly redraws / clears view
      if (key.ctrl && input.toLowerCase() === "l") {
        onClearScreen();
        return;
      }

      // Ctrl+C: cancel active run (double-press force-exits), clear text, or exit cleanly when empty & idle
      if (key.ctrl && input.toLowerCase() === "c") {
        const now = Date.now();
        if (isBusy) {
          if (now - lastCtrlC < 2000) {
            onCancelRun();
            onExit();
            return;
          }
          setLastCtrlC(now);
          onCancelRun();
          return;
        }
        if (value.length > 0) {
          setValue("");
          setCursor(0);
          setHistIdx(-1);
          draftRef.current = "";
          return;
        }
        onExit();
        return;
      }

      // Ctrl+D: exit cleanly on empty idle input, or forward-delete char at cursor
      if (key.ctrl && input.toLowerCase() === "d") {
        if (value.length === 0 && !isBusy) {
          onExit();
        } else if (cursor < value.length) {
          setValue(value.slice(0, cursor) + value.slice(cursor + 1));
          setMenuIdx(0);
        }
        return;
      }

      // Esc cancels an active run or clears slash autocomplete
      if (key.escape) {
        if (isBusy) {
          onCancelRun();
        } else if (value.startsWith("/")) {
          setValue("");
          setCursor(0);
          setHistIdx(-1);
        }
        return;
      }

      // Tab completes highlighted slash command OR accepts ghost history autosuggest
      if (key.tab) {
        if (suggestions.length > 0) {
          const picked = suggestions[clampedMenuIdx];
          if (picked) {
            const next = picked.args_hint ? `${picked.command} ` : picked.command;
            setValue(next);
            setCursor(next.length);
            setMenuIdx(0);
          }
          return;
        }
        if (ghostSuggestion) {
          const next = value + ghostSuggestion;
          setValue(next);
          setCursor(next.length);
          return;
        }
        return;
      }

      // Ctrl+J inserts a newline (universal terminal multi-line binding)
      if (key.ctrl && input.toLowerCase() === "j") {
        const next = value.slice(0, cursor) + "\n" + value.slice(cursor);
        setValue(next);
        setCursor(cursor + 1);
        return;
      }

      // Enter submits (Shift+Enter / Alt+Enter inserts newline)
      if (key.return) {
        if (key.shift || key.meta) {
          const next = value.slice(0, cursor) + "\n" + value.slice(cursor);
          setValue(next);
          setCursor(cursor + 1);
          return;
        }
        let toSend = value.trim();
        if (
          suggestions.length > 0 &&
          toSend.startsWith("/") &&
          !toSend.includes(" ") &&
          !suggestions.some((c) => c.command === toSend)
        ) {
          const picked = suggestions[clampedMenuIdx];
          if (picked) {
            if (picked.args_hint) {
              const filled = `${picked.command} `;
              setValue(filled);
              setCursor(filled.length);
              return;
            }
            toSend = picked.command;
          }
        }
        if (!toSend) return;
        setValue("");
        setCursor(0);
        setHistIdx(-1);
        setMenuIdx(0);
        draftRef.current = "";
        onSubmit(toSend);
        return;
      }

      // Up arrow: slash menu -> multi-line cursor up -> persistent history recall (with draft save!)
      if (key.upArrow) {
        if (suggestions.length > 0) {
          setMenuIdx((prev) => (prev - 1 + suggestions.length) % suggestions.length);
          return;
        }
        // Inside multi-line text, move up one line if not already on first line
        const prevNl = value.lastIndexOf("\n", Math.max(0, cursor - 1));
        if (prevNl !== -1 && cursor > 0) {
          const col = cursor - (prevNl + 1);
          const prevLineStart = value.lastIndexOf("\n", Math.max(0, prevNl - 1)) + 1;
          const prevLineLen = prevNl - prevLineStart;
          setCursor(prevLineStart + Math.min(col, prevLineLen));
          return;
        }
        if (history.length > 0) {
          if (histIdx < 0) {
            draftRef.current = value;
          }
          const nextIdx = histIdx < 0 ? history.length - 1 : Math.max(0, histIdx - 1);
          setHistIdx(nextIdx);
          const entry = history[nextIdx] || "";
          setValue(entry);
          setCursor(entry.length);
        }
        return;
      }

      // Down arrow: slash menu -> multi-line cursor down -> forward history -> restore draft
      if (key.downArrow) {
        if (suggestions.length > 0) {
          setMenuIdx((prev) => (prev + 1) % suggestions.length);
          return;
        }
        const nextNl = value.indexOf("\n", cursor);
        if (nextNl !== -1) {
          const lineStart = value.lastIndexOf("\n", Math.max(0, cursor - 1)) + 1;
          const col = cursor - lineStart;
          const nextLineStart = nextNl + 1;
          const nextLineEnd = value.indexOf("\n", nextLineStart);
          const nextLineLen = (nextLineEnd === -1 ? value.length : nextLineEnd) - nextLineStart;
          setCursor(nextLineStart + Math.min(col, nextLineLen));
          return;
        }
        if (histIdx >= 0) {
          if (histIdx >= history.length - 1) {
            setHistIdx(-1);
            const restored = draftRef.current;
            setValue(restored);
            setCursor(restored.length);
          } else {
            const nextIdx = histIdx + 1;
            setHistIdx(nextIdx);
            const entry = history[nextIdx] || "";
            setValue(entry);
            setCursor(entry.length);
          }
        }
        return;
      }

      // Left / Right (with Ctrl/Alt word jump, and Right-at-end accepting ghost autosuggest)
      if (key.leftArrow) {
        if (key.ctrl || key.meta) {
          setCursor((c) => prevWordBoundary(value, c));
        } else {
          setCursor((c) => Math.max(0, c - 1));
        }
        return;
      }
      if (key.rightArrow) {
        if (cursor === value.length && ghostSuggestion) {
          const next = value + ghostSuggestion;
          setValue(next);
          setCursor(next.length);
        } else if (key.ctrl || key.meta) {
          setCursor((c) => nextWordBoundary(value, c));
        } else {
          setCursor((c) => Math.min(value.length, c + 1));
        }
        return;
      }

      // Readline word jumps Alt+B / Alt+F
      if (key.meta && input.toLowerCase() === "b") {
        setCursor((c) => prevWordBoundary(value, c));
        return;
      }
      if (key.meta && input.toLowerCase() === "f") {
        setCursor((c) => nextWordBoundary(value, c));
        return;
      }

      // Start / End of current line (Ctrl+A / Ctrl+E / Home / End)
      if ((key.ctrl && input.toLowerCase() === "a") || input === "\x1b[H" || input === "\x1bOH") {
        const lineStart = value.lastIndexOf("\n", Math.max(0, cursor - 1)) + 1;
        setCursor(lineStart);
        return;
      }
      if ((key.ctrl && input.toLowerCase() === "e") || input === "\x1b[F" || input === "\x1bOF") {
        const nextNl = value.indexOf("\n", cursor);
        setCursor(nextNl === -1 ? value.length : nextNl);
        return;
      }

      // Ctrl+W / Alt+Backspace: delete previous word
      if ((key.ctrl && input.toLowerCase() === "w") || (key.meta && (key.backspace || key.delete))) {
        if (cursor > 0) {
          const start = prevWordBoundary(value, cursor);
          setValue(value.slice(0, start) + value.slice(cursor));
          setCursor(start);
          setMenuIdx(0);
        }
        return;
      }

      // Ctrl+U: kill to start of line
      if (key.ctrl && input.toLowerCase() === "u") {
        const lineStart = value.lastIndexOf("\n", Math.max(0, cursor - 1)) + 1;
        setValue(value.slice(0, lineStart) + value.slice(cursor));
        setCursor(lineStart);
        return;
      }

      // Ctrl+K: kill to end of line
      if (key.ctrl && input.toLowerCase() === "k") {
        const nextNl = value.indexOf("\n", cursor);
        const end = nextNl === -1 ? value.length : nextNl;
        setValue(value.slice(0, cursor) + value.slice(end));
        return;
      }

      // Backspace / Delete
      if (key.backspace || key.delete) {
        if (cursor > 0) {
          const next = value.slice(0, cursor - 1) + value.slice(cursor);
          setValue(next);
          setCursor(cursor - 1);
          setMenuIdx(0);
        }
        return;
      }

      // Printable text (including CJK & multi-line clipboard paste)
      if (!key.ctrl && !key.meta && input) {
        const cleaned = input.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
        const next = value.slice(0, cursor) + cleaned + value.slice(cursor);
        setValue(next);
        setCursor(cursor + cleaned.length);
        setHistIdx(-1);
        setMenuIdx(0);
      }
    },
    { isActive: !disabled },
  );

  const placeholder = isBusy
    ? "type message to interrupt · /queue <msg> · esc cancel · ctrl+o details"
    : "Ask EasyBCI anything, or type / for commands (↑/↓ history)";

  const beforeCursor = value.slice(0, cursor);
  const cursorChar = cursor < value.length ? value[cursor] : " ";
  const afterCursor = cursor < value.length ? value.slice(cursor + 1) : "";
  const rule = "─".repeat(Math.max(20, columns));

  return (
    <Box flexDirection="column" width={columns}>
      <Text color={THEME.border} wrap="truncate">
        {rule}
      </Text>
      <Box paddingX={1}>
        <Text bold color={isBusy ? THEME.textMuted : THEME.accent}>
          {"❯ "}
        </Text>
        {value.length === 0 ? (
          <Text color={THEME.textMuted} italic>
            {placeholder}
          </Text>
        ) : (
          <Text wrap="wrap">
            {beforeCursor}
            <Text inverse>{cursorChar}</Text>
            {afterCursor}
            {ghostSuggestion ? <Text color={THEME.textMuted}>{ghostSuggestion}</Text> : null}
          </Text>
        )}
      </Box>
      <Text color={THEME.border} wrap="truncate">
        {rule}
      </Text>

      {suggestions.length > 0 && (
        <Box flexDirection="column" paddingX={2} marginTop={0}>
          {suggestions.map((cmd, idx) => {
            const active = idx === clampedMenuIdx;
            const label = cmd.args_hint ? `${cmd.command} ${cmd.args_hint}` : cmd.command;
            const descBudget = Math.max(16, columns - 28);
            return (
              <Box key={cmd.command}>
                <Text bold={active} color={active ? THEME.accentCyan : THEME.textSecondary}>
                  {active ? "❯ " : "  "}
                  {label.padEnd(22)}
                </Text>
                <Text color={active ? THEME.textPrimary : THEME.textMuted} wrap="truncate">
                  {truncateLine(cmd.description, descBudget)}
                </Text>
              </Box>
            );
          })}
        </Box>
      )}
    </Box>
  );
};
