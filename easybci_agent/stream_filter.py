"""Static reasoning/tool-call XML tag stripping for final assistant content."""

import re

# ─── Tag Definitions ────────────────────────────────────────────────────────

REASONING_TAGS = (
    "REASONING_SCRATCHPAD",
    "think",
    "thinking",
    "reasoning",
    "thought",
)

TOOL_CALL_TAGS = (
    "tool_call",
    "tool_calls",
    "tool_result",
    "function_call",
    "function_calls",
)


# ─── Static Stripping (Final Content) ──────────────────────────────────────

def strip_reasoning_tags(text: str) -> str:
    """Remove reasoning/thinking and tool-call XML blocks from text.

    Handles:
      * Closed pairs ``<tag>...</tag>`` (case-insensitive, multi-line).
      * Unterminated open tags at block boundaries (start or after newline).
      * Stray orphan close tags.
      * Tool-call XML blocks (tool_call, function_calls, etc.).
      * Gemma-style ``<function name="...">...</function>`` (boundary-gated).

    This is the canonical implementation used by run_agent.py.
    """
    if not text:
        return ""
    content = text

    # 1. Closed tag pairs — case-insensitive
    for tag in REASONING_TAGS:
        content = re.sub(
            rf"<{tag}>.*?</{tag}>",
            "",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )

    # 1b. Tool-call XML blocks
    for tc_tag in TOOL_CALL_TAGS:
        content = re.sub(
            rf"<{tc_tag}\b[^>]*>.*?</{tc_tag}>",
            "",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )

    # 1c. <function name="...">...</function> — boundary + attribute gated
    content = re.sub(
        r'(?:(?<=^)|(?<=[\n\r.!?:]))[ \t]*'
        r'<function\b[^>]*\bname\s*=[^>]*>'
        r'(?:(?:(?!</function>).)*)</function>',
        '',
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # 2. Unterminated reasoning block — open tag at block boundary with no close
    content = re.sub(
        r'(?:^|\n)[ \t]*<(?:think|thinking|reasoning|thought|REASONING_SCRATCHPAD)\b[^>]*>.*$',
        '',
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # 3. Stray orphan open/close reasoning tags
    content = re.sub(
        r'</?(?:think|thinking|reasoning|thought|REASONING_SCRATCHPAD)>\s*',
        '',
        content,
        flags=re.IGNORECASE,
    )

    # 3b. Stray tool-call close tags
    content = re.sub(
        r'</(?:tool_call|tool_calls|tool_result|function_call|function_calls|function)>\s*',
        '',
        content,
        flags=re.IGNORECASE,
    )

    return content.strip()
