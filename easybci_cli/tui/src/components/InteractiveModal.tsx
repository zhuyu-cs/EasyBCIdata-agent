import React, { useState } from "react";
import { Box, Text, useInput } from "ink";
import { THEME } from "../theme.js";
import type { ActiveModalState } from "../types.js";

interface InteractiveModalProps {
  modal: NonNullable<ActiveModalState>;
  onResolveApproval: (runId: string, choice: string) => void;
  onResolveClarify: (runId: string, answer: string) => void;
}

const APPROVAL_LABELS: Record<string, string> = {
  once: "Allow once",
  session: "Allow for this session",
  always: "Always allow",
  deny: "Deny",
};

export const InteractiveModal: React.FC<InteractiveModalProps> = ({
  modal,
  onResolveApproval,
  onResolveClarify,
}) => {
  const [selected, setSelected] = useState(0);
  const [freeText, setFreeText] = useState("");
  const [typingOther, setTypingOther] = useState(
    modal.kind === "clarify" && modal.choices.length === 0,
  );

  const options =
    modal.kind === "approval"
      ? modal.choices.length > 0
        ? modal.choices
        : ["once", "session", "always", "deny"]
      : modal.choices.length > 0
        ? [...modal.choices, "Other (type your answer)"]
        : [];

  useInput((input, key) => {
    if (typingOther) {
      if (key.return) {
        const answer = freeText.trim();
        if (answer && modal.kind === "clarify") {
          onResolveClarify(modal.runId, answer);
        }
        return;
      }
      if (key.escape && modal.kind === "clarify") {
        if (modal.choices.length > 0) {
          setTypingOther(false);
        } else {
          onResolveClarify(
            modal.runId,
            "User cancelled — do NOT proceed; wait for further instructions.",
          );
        }
        return;
      }
      if (key.backspace || key.delete) {
        setFreeText((prev) => prev.slice(0, -1));
        return;
      }
      if (!key.ctrl && !key.meta && input) {
        setFreeText((prev) => prev + input);
      }
      return;
    }

    if (key.upArrow) {
      setSelected((prev) => (prev - 1 + options.length) % Math.max(1, options.length));
      return;
    }
    if (key.downArrow) {
      setSelected((prev) => (prev + 1) % Math.max(1, options.length));
      return;
    }
    if (key.escape) {
      if (modal.kind === "approval") {
        onResolveApproval(modal.runId, "deny");
      } else {
        onResolveClarify(
          modal.runId,
          "User cancelled — do NOT proceed; wait for further instructions.",
        );
      }
      return;
    }
    // Quick numeric shortcut 1-9
    if (/^[1-9]$/.test(input)) {
      const idx = Number(input) - 1;
      if (idx < options.length) {
        if (modal.kind === "approval") {
          onResolveApproval(modal.runId, options[idx]);
        } else if (idx === options.length - 1) {
          setTypingOther(true);
        } else {
          onResolveClarify(modal.runId, options[idx]);
        }
      }
      return;
    }
    if (key.return && options.length > 0) {
      if (modal.kind === "approval") {
        onResolveApproval(modal.runId, options[selected]);
      } else if (selected === options.length - 1) {
        setTypingOther(true);
      } else {
        onResolveClarify(modal.runId, options[selected]);
      }
    }
  });

  if (modal.kind === "approval") {
    return (
      <Box
        flexDirection="column"
        borderStyle="round"
        borderColor={THEME.warning}
        paddingX={2}
        paddingY={0}
        marginBottom={0}
      >
        <Text bold color={THEME.warning}>
          Command Approval Required
        </Text>
        {modal.description ? (
          <Text color={THEME.textPrimary}>{modal.description}</Text>
        ) : null}
        <Text color={THEME.accentCyan} wrap="wrap">
          $ {modal.command}
        </Text>
        <Box flexDirection="column" marginTop={1}>
          {options.map((choice, idx) => (
            <Box key={choice}>
              <Text bold={idx === selected} color={idx === selected ? THEME.accentCyan : THEME.textSecondary}>
                {idx === selected ? "❯ " : "  "}
                {idx + 1}. {APPROVAL_LABELS[choice] || choice}
              </Text>
            </Box>
          ))}
        </Box>
        <Text color={THEME.textMuted}>↑/↓ select · Enter confirm · Esc deny</Text>
      </Box>
    );
  }

  return (
    <Box
      flexDirection="column"
      borderStyle="round"
      borderColor={THEME.accent}
      paddingX={2}
      paddingY={0}
      marginBottom={0}
    >
      <Text bold color={THEME.accent}>
        EasyBCI needs your input
      </Text>
      <Text bold wrap="wrap">
        {modal.question}
      </Text>
      {typingOther ? (
        <Box marginTop={1}>
          <Text bold color={THEME.accent}>❯ </Text>
          <Text>{freeText}</Text>
          <Text color={THEME.accent}>█</Text>
        </Box>
      ) : (
        <Box flexDirection="column" marginTop={1}>
          {options.map((choice, idx) => (
            <Box key={`${idx}-${choice}`}>
              <Text bold={idx === selected} color={idx === selected ? THEME.accentCyan : THEME.textSecondary}>
                {idx === selected ? "❯ " : "  "}
                {idx + 1}. {choice}
              </Text>
            </Box>
          ))}
        </Box>
      )}
      <Text color={THEME.textMuted}>
        {typingOther
          ? "Type your answer and press Enter · Esc back"
          : "↑/↓ select · 1-9 quick pick · Enter confirm · Esc cancel"}
      </Text>
    </Box>
  );
};
