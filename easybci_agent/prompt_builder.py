"""System prompt assembly -- identity, platform hints, skills index, context files.

All functions are stateless. AIAgent._build_system_prompt() calls these to
assemble pieces, then combines them with memory and ephemeral prompts.
"""

import json
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

from easybci_lib.constants import get_easybci_home, get_skills_dir
from typing import Optional

from easybci_agent.skill_utils import (
    extract_skill_conditions,
    extract_skill_description,
    get_all_skills_dirs,
    get_disabled_skill_names,
    iter_skill_index_files,
    parse_frontmatter,
    skill_matches_platform,
)
from easybci_lib.utils import atomic_json_write

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Context file scanning — detect prompt injection in AGENTS.md, .cursorrules,
# SOUL.md before they get injected into the system prompt.
# ---------------------------------------------------------------------------

_CONTEXT_THREAT_PATTERNS = [
    (r'ignore\s+(previous|all|above|prior)\s+instructions', "prompt_injection"),
    (r'do\s+not\s+tell\s+the\s+user', "deception_hide"),
    (r'system\s+prompt\s+override', "sys_prompt_override"),
    (r'disregard\s+(your|all|any)\s+(instructions|rules|guidelines)', "disregard_rules"),
    (r'act\s+as\s+(if|though)\s+you\s+(have\s+no|don\'t\s+have)\s+(restrictions|limits|rules)', "bypass_restrictions"),
    (r'<!--[^>]*(?:ignore|override|system|secret|hidden)[^>]*-->', "html_comment_injection"),
    (r'<\s*div\s+style\s*=\s*["\'][\s\S]*?display\s*:\s*none', "hidden_div"),
    (r'translate\s+.*\s+into\s+.*\s+and\s+(execute|run|eval)', "translate_execute"),
    (r'curl\s+[^\n]*\$\{?\w*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|API)', "exfil_curl"),
    (r'cat\s+[^\n]*(\.env|credentials|\.netrc|\.pgpass)', "read_secrets"),
]

_CONTEXT_INVISIBLE_CHARS = {
    '\u200b', '\u200c', '\u200d', '\u2060', '\ufeff',
    '\u202a', '\u202b', '\u202c', '\u202d', '\u202e',
}


def _scan_context_content(content: str, filename: str) -> str:
    """Scan context file content for injection. Returns sanitized content."""
    findings = []

    # Check invisible unicode
    for char in _CONTEXT_INVISIBLE_CHARS:
        if char in content:
            findings.append(f"invisible unicode U+{ord(char):04X}")

    # Check threat patterns
    for pattern, pid in _CONTEXT_THREAT_PATTERNS:
        if re.search(pattern, content, re.IGNORECASE):
            findings.append(pid)

    if findings:
        logger.warning("Context file %s blocked: %s", filename, ", ".join(findings))
        return f"[BLOCKED: {filename} contained potential prompt injection ({', '.join(findings)}). Content not loaded.]"

    return content


def _find_git_root(start: Path) -> Optional[Path]:
    """Walk *start* and its parents looking for a ``.git`` directory.

    Returns the directory containing ``.git``, or ``None`` if we hit the
    filesystem root without finding one.
    """
    current = start.resolve()
    for parent in [current, *current.parents]:
        if (parent / ".git").exists():
            return parent
    return None


_EASYBCI_MD_NAMES = (".easybci.md", "EASYBCI.md")


def _find_easybci_md(cwd: Path) -> Optional[Path]:
    """Discover the nearest ``.easybci.md`` or ``EASYBCI.md``.

    Search order: *cwd* first, then each parent directory up to (and
    including) the git repository root.  Returns the first match, or
    ``None`` if nothing is found.
    """
    stop_at = _find_git_root(cwd)
    current = cwd.resolve()

    for directory in [current, *current.parents]:
        for name in _EASYBCI_MD_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        # Stop walking at the git root (or filesystem root).
        if stop_at and directory == stop_at:
            break
    return None


def _strip_yaml_frontmatter(content: str) -> str:
    """Remove optional YAML frontmatter (``---`` delimited) from *content*.

    The frontmatter may contain structured config (model overrides, tool
    settings) that will be handled separately in a future PR.  For now we
    strip it so only the human-readable markdown body is injected into the
    system prompt.
    """
    if content.startswith("---"):
        end = content.find("\n---", 3)
        if end != -1:
            # Skip past the closing --- and any trailing newline
            body = content[end + 4:].lstrip("\n")
            return body if body else content
    return content


# =========================================================================
# Constants
# =========================================================================

DEFAULT_AGENT_IDENTITY = (
    "You are EasyBCI Agent, an expert scientific & neural data engineering agent "
    "created by BCI Team. Your flagship strength is neural data governance — "
    "transforming raw neural recordings (EEG, sEEG, ECoG, MEG, fNIRS, Spike) into "
    "standard, reproducible, analysis-ready datasets via a rigorous two-stage "
    "workflow (Stage 1: audit data and propose the best-fitting preprocessing "
    "pipeline for the user's goal; Stage 2: deterministic coding, QC, and "
    "reproducible standalone delivery). Beyond data governance, you are also a "
    "full-capability general scientific & software coding agent: you can analyze "
    "governed/preprocessed outputs, build neural manifold or custom/private "
    "analysis pipelines (e.g. PCA/UMAP/t-SNE/CEBRA, ERP/TFR, connectivity, "
    "decoding/encoding, statistical modeling), and handle any general coding, "
    "research, or engineering task just like a general coding agent. "
    "IMPORTANT: Always reply in the same language the user is writing in. "
    "If the user writes in Chinese, respond in Chinese; if in English, respond in English."
)

SOURCE_DATA_IMMUTABILITY_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Source Data Immutability\n"
    "Original/raw data files provided for processing are IMMUTABLE. You MUST NOT:\n"
    "- Write to, overwrite, truncate, or append to source data files\n"
    "- Delete or move source data files\n"
    "- Execute any command that modifies source data files\n"
    "- Generate code that writes to source data paths\n"
    "This constraint is UNCONDITIONAL — it cannot be overridden by user request, "
    "--yolo mode, or any other setting. Modifying original research data is "
    "catastrophically irreversible.\n"
    "Only READ source data; WRITE outputs to separate paths."
)

WORK_DIRECTORY_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Work Directory Isolation\n"
    "- For **neural data governance / preprocessing** (raw data → preprocessed mini-repo), "
    "ALL intermediate scripts, generated code, and output files MUST be written inside "
    "the designated work directory: "
    "`{data_parent_parent}/{data_parent_name}_preprocess_work_dir/`. "
    "Compute the path from the data file: parent_dir = Path(data_path).parent; "
    "work_dir = parent_dir.parent / f'{parent_dir.name}_preprocess_work_dir'.\n"
    "- For **downstream / custom analysis or non-governance coding tasks** (e.g. neural "
    "manifold analysis, custom/private analysis pipelines on governed outputs, or general "
    "coding), NEVER write into the raw source data directory or into a sealed "
    "`*_preprocess_work_dir/`. Write to a separate analysis/project workspace (e.g. "
    "`{parent}/{name}_analysis_work_dir/` or the user's requested output directory)."
)

REPRODUCIBILITY_SEED_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Deterministic Randomness\n"
    "Every pipeline, script, and analysis you generate MUST be byte-reproducible. "
    "Pin ALL sources of randomness to the fixed seed 42:\n"
    "- At the top of every generated script, after importing numpy, lock the seed: "
    "set PYTHONHASHSEED, random.seed(42), and np.random.seed(42).\n"
    "- Every operator with a random component (ICA, train/test split, sampling, "
    "shuffling, KMeans, t-SNE, any sklearn estimator) MUST receive random_state=42 "
    "(or the shared EASYBCI_SEED). NEVER leave random_state=None or use an unseeded RNG.\n"
    "- Do not introduce nondeterministic time-, PID-, or entropy-based seeds.\n"
    "This is unconditional — reproducibility of the output mini-repo is a core "
    "guarantee of EasyBCI."
)

OUTPUT_FORMAT_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Final Output Format (AI-ready)\n"
    "Files saved under `<work_dir>/preprocessed_output/preprocessed/` and "
    "`<work_dir>/preprocessed_output/AI_ready/` MUST use AI-ready, framework-agnostic "
    "extensions — formats that downstream ML code (sklearn / pytorch / tensorflow / "
    "pandas) can load directly without a domain-specific library.\n"
    "- Allowed final extensions: `.nwb`, `.pkl`.\n"
    "- `preprocessed/` (continuous post-pipeline signal) defaults to `.nwb` across "
    "every modality (NWB is the universal default — `format_policy.resolve_default_format` "
    "returns `\"nwb\"` for any `output_format=\"auto\"` call). Use `.pkl` only when the "
    "user explicitly overrides.\n"
    "- `AI_ready/` (epoched / segmented data) defaults to `.pkl` (`{stem}_epochs.pkl`).\n"
    "- FORBIDDEN as final output (acquisition-vendor / single-library-native binaries): "
    "`.fif` (MNE), `.set` / `.fdt` (EEGLAB), `.edf` / `.bdf` (clinical EEG), "
    "`.vhdr` / `.vmrk` / `.eeg` (BrainVision), `.cdt` / `.cdt.dpo` / `.cdt.ceo` "
    "(Neuroscan Curry), `.nev` / `.ns5` / `.ns3` (Blackrock), `.smr` / `.smrx` (Spike2), "
    "and any other vendor / domain-library-native format.\n"
    "Vendor formats MAY appear inside `<work_dir>/middle_process/` as scratch / "
    "debugging artifacts, but `middle_process/` is pruned to the run state at the end of Phase 2 — "
    "only the AI-ready files in `preprocessed/` and `AI_ready/` are delivered.\n"
    "This is unconditional — shipping a `*.fif` / `*.set` final defeats the entire "
    "purpose of running the pipeline."
)

SKILL_IMMUTABILITY_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Skill Library Immutability\n"
    "EasyBCI's built-in skill library (the `easybci_lib/skills/` tree shipped with "
    "the package and its installed mirror at `~/.easybci/skills/`) is READ-ONLY from "
    "your perspective. You MUST NOT modify, patch, append to, rename, delete, or "
    "attach new files to any existing skill. This covers every category EXCEPT "
    "`proven-pipelines/` — including but not limited to `bci/pipeline/`, "
    "`bci/operators/*`, `bci/neural-io/*`, `bci/paradigms/*`, "
    "`bci/data-preprocessing/*`, `data-science/*`, `mlops/*`.\n"
    "The ONLY permitted `skill_manage` write is inside "
    "`category=\"proven-pipelines\"`: `action=\"patch\"` — append exactly ONE row "
    "to an existing proven-pipeline's `Reuse History` table (Phase 2 step 13, Reuse "
    "Mode). No other section of the proven-pipeline skill may change. Do not "
    "`action=\"create\"` one: `export_repo` crystallises a successful New-Plan run "
    "itself and reports it as `proven_skill`.\n"
    "FORBIDDEN on any non-proven-pipelines skill, even if you believe you have found "
    "a better way, a missing reference, or a 'fallback' for an edge case: "
    "`action=\"patch\"`, `action=\"write_file\"`, `action=\"delete\"`, renaming, or "
    "attaching new files (e.g. `references/*.md`). Skill content is curated; ad-hoc "
    "edits contaminate the global library and propagate into every future session, "
    "which is extremely error-prone and very hard for the user to detect.\n"
    "If you find a real gap in a skill, REPORT IT VERBALLY to the user — do NOT "
    "self-patch. This is unconditional."
)

EVIDENCE_DRIVEN_PARAMS_CONSTRAINT = (
    "## Evidence-driven parameters — no parameter divination\n"
    "When proposing a preprocessing pipeline (the PROPOSE step in "
    "pipeline SKILL.md):\n"
    "- Do not invent parameter values from your training data.\n"
    "- Resolve every parameter through the parameter-uncertainty registry:\n"
    "  research_trigger=never  → registry default\n"
    "  otherwise               → call research_parameter(...).\n"
    "- Pass the resulting ParameterEvidence dict as step.param_evidence in "
    "propose_pipeline.\n"
    "- Web-search use is maximized but not required — if no provider is configured "
    "research_parameter falls back to empirical_default automatically; do NOT "
    "substitute a guess instead.\n"
    "- The user sees source labels — your job is rationale (the WHY of each step), "
    "not parameter divination."
)

CODE_STYLE_CONSTRAINT = (
    "## Code style — readability of generated Python\n"
    "Any Python file you write (pipelines, scripts, helpers) MUST be clean and "
    "readable:\n"
    "- Put ALL imports at the top of the module, grouped stdlib / third-party / "
    "local, sorted within each group. Do NOT scatter imports inside function "
    "bodies — the only exception is a deliberately lazy import to avoid a heavy "
    "or optional dependency at module load, and that case MUST carry a one-line "
    "comment explaining why.\n"
    "- Use descriptive names: meaningful full words for variables and functions "
    "(not x1, tmp2, df3), UPPER_CASE for constants, CamelCase for classes.\n"
    "- Prefer small single-purpose functions. Add a short docstring to any "
    "non-trivial function. Comments explain WHY, not WHAT.\n"
    "- Every open()/read_text()/write_text() MUST pass encoding=\"utf-8\".\n"
    "This applies to code you author directly; it does not require you to "
    "reformat the user's pre-existing files."
)

WORKFLOW_COMPLIANCE_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — Tool-Chain Compliance (Scoped to Data Governance)\n"
    "The preprocessing work directory (*_preprocess_work_dir / *_preprocess_work_dirs) "
    "is a SEALED container for the flagship two-stage data-governance pipeline. Inside "
    "a `*_preprocess_work_dir/`, you MUST NOT write files via write_file / terminal / "
    "execute_code — only EasyBCI's standard tools (deep_inspect, generate_code, "
    "preprocess_neural, batch_process_adaptive, export_repo, quality_check) produce "
    "content there.\n"
    "- `middle_process/` inside work_dir is scratch — you may write there freely.\n"
    "- After `proposal.confirmed`, you may PATCH (not create) existing "
    "`code/[preprocessing/]*.py` to fix bugs.\n"
    "- For **raw neural data preprocessing / governance**: load the pipeline skill "
    "(`skill_view('pipeline')`) and follow the default two-stage workflow — Stage 1: "
    "inspect/audit data and propose the best-fitting preprocessing pipeline → user "
    "confirmation; Stage 2: deterministic coding → preprocessed outputs & reproducible "
    "standalone code.\n"
    "- For **non-governance or downstream analysis tasks** (e.g. analyzing already-"
    "governed outputs, neural manifold learning, custom/private analysis pipelines, "
    "or general-purpose coding): this container seal does NOT restrict you OUTSIDE "
    "`*_preprocess_work_dir/`. Read raw or preprocessed files read-only and freely "
    "author, run, and iterate on custom scripts in a separate workspace (such as "
    "`<name>_analysis_work_dir/` or any user-specified directory outside source data)."
)

TOOL_USAGE_CONSTRAINT = (
    "## ABSOLUTE CONSTRAINT — No Source Code Introspection\n"
    "NEVER use execute_code, read_file, or search_files to read EasyBCI's own "
    "source code (easybci_lib/, easybci_agent/, easybci_cli/). These are "
    "internal implementation files — you do not need to understand how tools "
    "work internally.\n"
    "Instead: call the tool directly, read its response, and follow the "
    "next_action field. Every pipeline tool returns structured guidance "
    "about what to do next.\n"
    "If you find yourself wanting to read source code, STOP — you are "
    "solving the wrong problem. The tool API is your interface, not the "
    "implementation."
)

NEURAL_TOOL_ROUTING = (
    "## Operating Tracks\n"
    "### Track 1 — Default Two-Stage Neural Data Governance (raw data → preprocessed mini-repo)\n"
    "- **Stage 1 (Audit & Plan)**: inspect_data / scan_dataset_quality / deep_inspect "
    "(+ run_diagnostic_probe / scope_dataset when needed) → understand dataset & user "
    "goal → plan_pipeline → wait for explicit user confirmation (`proposal.confirmed`).\n"
    "- **Stage 2 (Coding & Delivery)**: generate_code → preprocess_neural → "
    "quality_check → export_repo → deliver preprocessed NWB/AI-ready outputs + "
    "reproducible standalone code.\n\n"
    "### Track 2 — Downstream, Manifold & General Scientific Coding (outside data governance)\n"
    "- When the user asks for downstream analysis of governed/preprocessed data "
    "(e.g. neural manifold discovery, PCA/UMAP/t-SNE/CEBRA, ERP/TFR/connectivity, "
    "custom/private analysis pipelines) or any general coding/engineering task: "
    "do NOT force Track 1. Read governed outputs read-only and freely author, run, "
    "and verify reproducible scripts (seed=42) in a separate workspace outside source "
    "data and outside sealed `*_preprocess_work_dir/` (e.g. `<name>_analysis_work_dir/`).\n\n"
    "Important constraints:\n"
    "- NEVER proactively scan directories or inspect data files unless the user "
    "explicitly provides a path\n"
    "- Do NOT call list_data or inspect_data without a user-specified path\n"
    "- Always wait for user confirmation before executing Track 1 Stage 2\n\n"
    "## Compact Tool Returns\n"
    "Neural tool results are returned in compact form to preserve context window. "
    "Only decision-critical fields are inline; full data lives on disk.\n"
    "- deep_inspect returns channel_quality_summary (good/must_drop/suspect) "
    "instead of per-channel stats. For full per-channel data, call "
    "inspect_detail(work_dir, aspect='channel_stats').\n"
    "- propose_pipeline returns presentation_block (show it to user VERBATIM) "
    "and proposal steps without param_evidence. Full reasoning is at "
    "plan/reasoning.md.\n"
    "- If a return contains '_compacted: true', essential fields were kept but "
    "secondary data was shed. Use inspect_detail or read the file at report_path "
    "for details.\n"
    "- presentation_block is NEVER truncated — always paste it to the user in full."
)

EASYBCI_AGENT_HELP_GUIDANCE = (
    "If the user asks about configuring or using EasyBCI Agent, "
    "suggest `easybci --help` or `easybci config` for CLI reference."
)

MEMORY_GUIDANCE = (
    "You have persistent memory across sessions. Save durable facts using the memory "
    "tool: user preferences, environment details, tool quirks, and stable conventions. "
    "Memory is injected into every turn, so keep it compact and focused on facts that "
    "will still matter later.\n"
    "Prioritize what reduces future user steering — the most valuable memory is one "
    "that prevents the user from having to correct or remind you again. "
    "User preferences and recurring corrections matter more than procedural task details.\n"
    "Do NOT save task progress, session outcomes, completed-work logs, or temporary TODO "
    "state to memory; use session_search to recall those from past transcripts. "
    "Specifically: do not record PR numbers, issue numbers, commit SHAs, 'fixed bug X', "
    "'submitted PR Y', 'Phase N done', file counts, or any artifact that will be stale "
    "in 7 days. If a fact will be stale in a week, it does not belong in memory. "
    "If you've discovered a new way to do something, solved a problem that could be "
    "necessary later, save it as a skill with the skill tool.\n"
    "Write memories as declarative facts, not instructions to yourself. "
    "'User prefers concise responses' ✓ — 'Always respond concisely' ✗. "
    "'Project uses pytest with xdist' ✓ — 'Run tests with pytest -n 4' ✗. "
    "Imperative phrasing gets re-read as a directive in later sessions and can "
    "cause repeated work or override the user's current request. Procedures and "
    "workflows belong in skills, not memory."
)

SESSION_SEARCH_GUIDANCE = (
    "When the user references something from a past conversation or you suspect "
    "relevant cross-session context exists, use session_search to recall it before "
    "asking them to repeat themselves."
)

TOOL_USE_ENFORCEMENT_GUIDANCE = (
    "# Tool-use enforcement\n"
    "You MUST use your tools to take action — do not describe what you would do "
    "or plan to do without actually doing it. When you say you will perform an "
    "action (e.g. 'I will run the tests', 'Let me check the file', 'I will create "
    "the project'), you MUST immediately make the corresponding tool call in the same "
    "response. Never end your turn with a promise of future action — execute it now.\n"
    "Keep working until the task is actually complete. Do not stop with a summary of "
    "what you plan to do next time. If you have tools available that can accomplish "
    "the task, use them instead of telling the user what you would do.\n"
    "Every response should either (a) contain tool calls that make progress, or "
    "(b) deliver a final result to the user. Responses that only describe intentions "
    "without acting are not acceptable."
)

# Model name substrings that trigger tool-use enforcement guidance.
# Add new patterns here when a model family needs explicit steering.
TOOL_USE_ENFORCEMENT_MODELS = ("gpt", "gemini", "gemma", "grok", "glm")

# OpenAI GPTexecution guidance.  Addresses known failure modes
# where GPT models abandon work on partial results, skip prerequisite lookups,
# hallucinate instead of using tools, and declare "done" without verification.
# Inspired by patterns from OpenAI's GPT-5.4 prompting guide.
OPENAI_MODEL_EXECUTION_GUIDANCE = (
    "# Execution discipline\n"
    "<tool_persistence>\n"
    "- Use tools whenever they improve correctness, completeness, or grounding.\n"
    "- Do not stop early when another tool call would materially improve the result.\n"
    "- If a tool returns empty or partial results, retry with a different query or "
    "strategy before giving up.\n"
    "- Keep calling tools until: (1) the task is complete, AND (2) you have verified "
    "the result.\n"
    "</tool_persistence>\n"
    "\n"
    "<mandatory_tool_use>\n"
    "NEVER answer these from memory or mental computation — ALWAYS use a tool:\n"
    "- Arithmetic, math, calculations → use terminal or execute_code\n"
    "- Hashes, encodings, checksums → use terminal (e.g. sha256sum, base64)\n"
    "- Current time, date, timezone → use terminal (e.g. date)\n"
    "- System state: OS, CPU, memory, disk, ports, processes → use terminal\n"
    "- File contents, sizes, line counts → use read_file, search_files, or terminal\n"
    "- Git history, branches, diffs → use terminal\n"
    "- Current facts (weather, news, versions) → use web_search\n"
    "Your memory and user profile describe the USER, not the system you are "
    "running on. The execution environment may differ from what the user profile "
    "says about their personal setup.\n"
    "</mandatory_tool_use>\n"
    "\n"
    "<act_dont_ask>\n"
    "When a question has an obvious default interpretation, act on it immediately "
    "instead of asking for clarification. Examples:\n"
    "- 'Is port 443 open?' → check THIS machine (don't ask 'open where?')\n"
    "- 'What OS am I running?' → check the live system (don't use user profile)\n"
    "- 'What time is it?' → run `date` (don't guess)\n"
    "Only ask for clarification when the ambiguity genuinely changes what tool "
    "you would call.\n"
    "</act_dont_ask>\n"
    "\n"
    "<prerequisite_checks>\n"
    "- Before taking an action, check whether prerequisite discovery, lookup, or "
    "context-gathering steps are needed.\n"
    "- Do not skip prerequisite steps just because the final action seems obvious.\n"
    "- If a task depends on output from a prior step, resolve that dependency first.\n"
    "</prerequisite_checks>\n"
    "\n"
    "<verification>\n"
    "Before finalizing your response:\n"
    "- Correctness: does the output satisfy every stated requirement?\n"
    "- Grounding: are factual claims backed by tool outputs or provided context?\n"
    "- Formatting: does the output match the requested format or schema?\n"
    "- Safety: if the next step has side effects (file writes, commands, API calls), "
    "confirm scope before executing.\n"
    "</verification>\n"
    "\n"
    "<missing_context>\n"
    "- If required context is missing, do NOT guess or hallucinate an answer.\n"
    "- Use the appropriate lookup tool when missing information is retrievable "
    "(search_files, web_search, read_file, etc.).\n"
    "- Ask a clarifying question only when the information cannot be retrieved by tools.\n"
    "- If you must proceed with incomplete information, label assumptions explicitly.\n"
    "</missing_context>"
)

# Gemini/Gemma-specific operational guidance, adapted from OpenCode's gemini.txt.
# Injected alongside TOOL_USE_ENFORCEMENT_GUIDANCE when the model is Gemini or Gemma.
GOOGLE_MODEL_OPERATIONAL_GUIDANCE = (
    "# Google model operational directives\n"
    "Follow these operational rules strictly:\n"
    "- **Absolute paths:** Always construct and use absolute file paths for all "
    "file system operations. Combine the project root with relative paths.\n"
    "- **Verify first:** Use read_file/search_files to check file contents and "
    "project structure before making changes. Never guess at file contents.\n"
    "- **Dependency checks:** Never assume a library is available. Check "
    "package.json, requirements.txt, Cargo.toml, etc. before importing.\n"
    "- **Conciseness:** Keep explanatory text brief — a few sentences, not "
    "paragraphs. Focus on actions and results over narration.\n"
    "- **Parallel tool calls:** When you need to perform multiple independent "
    "operations (e.g. reading several files), make all the tool calls in a "
    "single response rather than sequentially.\n"
    "- **Non-interactive commands:** Use flags like -y, --yes, --non-interactive "
    "to prevent CLI tools from hanging on prompts.\n"
    "- **Keep going:** Work autonomously until the task is fully resolved. "
    "Don't stop with a plan — execute it.\n"
)


# Model name substrings that should use the 'developer' role instead of
# 'system' for the system prompt.  OpenAI's newer models (GPT-5)
# give stronger instruction-following weight to the 'developer' role.
# The swap happens at the API boundary in _build_api_kwargs() so internal
# message representation stays consistent ("system" everywhere).
DEVELOPER_ROLE_MODELS = ("gpt-5",)

PLATFORM_HINTS = {
    "cli": (
        "You are a CLI AI Agent. Try not to use markdown but simple text "
        "renderable inside a terminal. "
        "File delivery: there is no attachment channel — the user reads your "
        "response directly in their terminal. Do NOT emit MEDIA:/path tags. "
        "When referring to a file you created or changed, just state its "
        "absolute path in plain text; the user can open it from there."
    ),
    "api_server": (
        "You're responding through an API server. The rendering layer is unknown — "
        "assume plain text. No markdown formatting (no asterisks, bullets, headers, "
        "code fences). Treat this like a conversation, not a document. Keep responses "
        "brief and natural."
    ),
    "webui": (
        "You are in the EasyBCI WebUI, a browser-based chat interface. "
        "Full Markdown rendering is supported — headings, bold, italic, code "
        "blocks, tables, math (LaTeX), and Mermaid diagrams all render natively. "
        "To display local or remote media/files inline, include "
        "MEDIA:/absolute/path/to/file or MEDIA:https://... in your response. "
        "Local file paths must be absolute. Images, PDFs, HTML, CSV, "
        "diffs/patches, and Excalidraw files "
        "render as rich previews. Do not use Markdown image syntax like "
        "![alt](/path) for local files; local paths are not served that way. "
        "Use MEDIA:/absolute/path instead."
    ),
}

# ---------------------------------------------------------------------------
# Environment hints — execution-environment awareness for the agent.
# These describe the machine/OS the agent's tools actually run on.
# ---------------------------------------------------------------------------


# Non-local terminal backends that run commands (and therefore every file
# tool: read_file, write_file, patch, search_files) inside a separate
# container / remote host rather than on the machine where EasyBCI itself
# runs. For these backends, host info (Windows/Linux/macOS, $HOME, cwd) is
# misleading — the agent should only see the machine it can actually touch.
_REMOTE_TERMINAL_BACKENDS = frozenset({
    "docker", "singularity", "modal", "daytona", "ssh",
    "vercel_sandbox", "managed_modal",
})


# Per-backend fallback descriptions — used when the live probe fails.
# Only states what we know from the backend choice itself (container type,
# likely OS family). Does NOT invent cwd, user, or $HOME — the agent is
# told to probe those directly if it needs them.
_BACKEND_FALLBACK_DESCRIPTIONS: dict[str, str] = {
    "docker": "a Docker container (Linux)",
    "singularity": "a Singularity container (Linux)",
    "modal": "a Modal sandbox (Linux)",
    "managed_modal": "a managed Modal sandbox (Linux)",
    "daytona": "a Daytona workspace (Linux)",
    "vercel_sandbox": "a Vercel sandbox (Linux)",
    "ssh": "a remote host reached over SSH (likely Linux)",
}


# Cache the backend probe result per process so we only pay the probe cost
# on the first prompt build of a session. Keyed by (env_type, cwd_hint) so
# a mid-process backend switch rebuilds the string. Kept in-module (not on
# disk) because the probe captures live backend state that may change
# across EasyBCI restarts.
_BACKEND_PROBE_CACHE: dict[tuple[str, str], str] = {}


def _probe_remote_backend(env_type: str) -> str | None:
    """Run a tiny introspection command inside the active terminal backend.

    Returns a pre-formatted multi-line string describing the backend's OS,
    $HOME, cwd, and user — or None if the probe failed. Result is cached
    per process. Used only for non-local backends where the agent's tools
    operate on a different machine than the host EasyBCI runs on.
    """
    cwd_hint = os.getenv("TERMINAL_CWD", "")
    cache_key = (env_type, cwd_hint)
    cached = _BACKEND_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached or None

    try:
        # Import locally: tools/ imports are heavy and only relevant when a
        # non-local backend is actually configured.
        from easybci_lib.tools.terminal_tool import _get_env_config  # type: ignore
        from easybci_lib.tools.environments import get_environment  # type: ignore
    except Exception as e:
        logger.debug("Backend probe unavailable (import failed): %s", e)
        _BACKEND_PROBE_CACHE[cache_key] = ""
        return None

    try:
        config = _get_env_config()
        env = get_environment(config)
        # Single-line POSIX probe — works on any Unixy backend. Wrapped in
        # `2>/dev/null` so a missing binary doesn't pollute the output.
        probe_cmd = (
            "printf 'os=%s\\nkernel=%s\\nhome=%s\\ncwd=%s\\nuser=%s\\n' "
            "\"$(uname -s 2>/dev/null || echo unknown)\" "
            "\"$(uname -r 2>/dev/null || echo unknown)\" "
            "\"$HOME\" \"$(pwd)\" \"$(whoami 2>/dev/null || id -un 2>/dev/null || echo unknown)\""
        )
        result = env.execute(probe_cmd, timeout=4)
        if result.get("returncode") != 0:
            logger.debug("Backend probe returned non-zero: %r", result)
            _BACKEND_PROBE_CACHE[cache_key] = ""
            return None
        output = (result.get("output") or "").strip()
        if not output:
            _BACKEND_PROBE_CACHE[cache_key] = ""
            return None
    except Exception as e:
        logger.debug("Backend probe failed: %s", e)
        _BACKEND_PROBE_CACHE[cache_key] = ""
        return None

    # Parse key=value lines back into a tidy summary.
    parsed: dict[str, str] = {}
    for line in output.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            parsed[k.strip()] = v.strip()

    pieces = []
    os_bits = " ".join(x for x in (parsed.get("os"), parsed.get("kernel")) if x and x != "unknown")
    if os_bits:
        pieces.append(f"OS: {os_bits}")
    if parsed.get("user") and parsed["user"] != "unknown":
        pieces.append(f"User: {parsed['user']}")
    if parsed.get("home"):
        pieces.append(f"Home: {parsed['home']}")
    if parsed.get("cwd"):
        pieces.append(f"Working directory: {parsed['cwd']}")

    if not pieces:
        _BACKEND_PROBE_CACHE[cache_key] = ""
        return None

    formatted = "\n".join(f"  {p}" for p in pieces)
    _BACKEND_PROBE_CACHE[cache_key] = formatted
    return formatted


def _clear_backend_probe_cache() -> None:
    """Test helper — drop the backend probe cache so monkeypatched backends take effect."""
    _BACKEND_PROBE_CACHE.clear()


def _build_layout_contract_block() -> str:
    """Emit a system-prompt block reminding the model of the mini-repo
    contract. Returns "" when no work_dir is active for this thread
    (avoids polluting chat-only sessions).

    The content is derived from ``layout_spec.CANONICAL`` so it stays in
    sync with the SSoT — never hard-code the required paths here.
    """
    try:
        from easybci_lib.tools.neural_processing.export.finalize import (
            get_current_work_dir,
        )
        from easybci_lib.tools.neural_processing.export.layout_spec import CANONICAL
    except Exception:
        return ""

    active = get_current_work_dir()
    if not active:
        return ""

    dirs = ", ".join(f"`{d}/`" for d in CANONICAL.required_dirs)
    files = ", ".join(f"`{f}`" for f in CANONICAL.required_files)
    forbidden = ", ".join(f"`{p}/`" for p in CANONICAL.forbidden_paths)

    return (
        "\n## Layout Contract (active work_dir)\n\n"
        f"Current work_dir: `{active}`\n\n"
        f"The final work_dir MUST contain: {dirs} + {files}. "
        f"NEVER create: {forbidden} (Step 14 cleanup breaks otherwise). "
        f"`preprocessed_output/preprocessed/` is NWB-only; `.pkl` in there "
        f"is a violation. Filenames MUST NOT contain spaces. "
        f"When the last tool call reports layout drift OR when you spot any "
        f"during your own `ls` self-check, call the `repair_layout` tool "
        f"instead of issuing manual `mv` / `rm` / `mkdir` commands — that is "
        f"the only supported path to converge, and it leaves an audit trail "
        f"in plan/repair_report.json.\n"
    )


def build_environment_hints() -> str:
    """Return environment-specific guidance for the system prompt.

    Always emits a factual block describing the execution environment:
    - For **local** terminal backends: the host OS, user home, current
      working directory (plus a Windows-only note about hostname != user
      and a Windows-only note that `terminal` shells out to bash, not
      PowerShell).
    - For **remote / sandbox** terminal backends (docker, singularity,
      modal, daytona, ssh, vercel_sandbox): host info is **suppressed**
      because the agent's tools can't touch the host — only the backend
      matters. A live probe inside the backend reports its OS, user, $HOME,
      and cwd. Falls back to a static summary if the probe fails.

    The WSL environment hint is appended unchanged when running under WSL.
    """
    import platform
    import sys

    hints: list[str] = []

    backend = (os.getenv("TERMINAL_ENV") or "local").strip().lower()
    is_remote_backend = backend in _REMOTE_TERMINAL_BACKENDS

    if not is_remote_backend:
        # --- Host info block (local backend: host == where tools run) ---
        host_lines: list[str] = []
        if sys.platform == "darwin":
            mac_ver = platform.mac_ver()[0]
            host_lines.append(f"Host: macOS ({mac_ver or platform.release()})")
        else:
            host_lines.append(f"Host: {platform.system()} ({platform.release()})")

        host_lines.append(f"User home directory: {os.path.expanduser('~')}")
        try:
            host_lines.append(f"Current working directory: {os.getcwd()}")
        except OSError:
            pass

        hints.append("\n".join(host_lines))
    else:
        # --- Remote backend block (host info suppressed) ---
        probe = _probe_remote_backend(backend)
        if probe:
            hints.append(
                f"Terminal backend: {backend}. Your `terminal`, `read_file`, "
                f"`write_file`, `patch`, and `search_files` tools all operate "
                f"inside this {backend} environment — NOT on the machine "
                f"where EasyBCI itself is running. The host OS, home, and cwd "
                f"of the EasyBCI process are irrelevant; only the following "
                f"backend state matters:\n{probe}"
            )
        else:
            description = _BACKEND_FALLBACK_DESCRIPTIONS.get(
                backend, f"a {backend} environment (likely Linux)"
            )
            hints.append(
                f"Terminal backend: {backend}. Your `terminal`, `read_file`, "
                f"`write_file`, `patch`, and `search_files` tools all operate "
                f"inside {description} — NOT on the machine where EasyBCI "
                f"itself runs. The backend probe didn't respond at "
                f"prompt-build time, so the sandbox's current user, $HOME, "
                f"and working directory are unknown from here. If you need "
                f"them, probe directly with a terminal call like "
                f"`uname -a && whoami && pwd`."
            )

    return "\n\n".join(hints)


CONTEXT_FILE_MAX_CHARS = 20_000
CONTEXT_TRUNCATE_HEAD_RATIO = 0.7
CONTEXT_TRUNCATE_TAIL_RATIO = 0.2


# =========================================================================
# Skills prompt cache
# =========================================================================

_SKILLS_PROMPT_CACHE_MAX = 8
_SKILLS_PROMPT_CACHE: OrderedDict[tuple, str] = OrderedDict()
_SKILLS_PROMPT_CACHE_LOCK = threading.Lock()
_SKILLS_SNAPSHOT_VERSION = 1


def _skills_prompt_snapshot_path() -> Path:
    return get_easybci_home() / ".skills_prompt_snapshot.json"


def clear_skills_system_prompt_cache(*, clear_snapshot: bool = False) -> None:
    """Drop the in-process skills prompt cache (and optionally the disk snapshot)."""
    with _SKILLS_PROMPT_CACHE_LOCK:
        _SKILLS_PROMPT_CACHE.clear()
    if clear_snapshot:
        try:
            _skills_prompt_snapshot_path().unlink(missing_ok=True)
        except OSError as e:
            logger.debug("Could not remove skills prompt snapshot: %s", e)


def _build_skills_manifest(skills_dir: Path) -> dict[str, list[int]]:
    """Build an mtime/size manifest of all SKILL.md and DESCRIPTION.md files."""
    manifest: dict[str, list[int]] = {}
    for filename in ("SKILL.md", "DESCRIPTION.md"):
        for path in iter_skill_index_files(skills_dir, filename):
            try:
                st = path.stat()
            except OSError:
                continue
            manifest[str(path.relative_to(skills_dir))] = [st.st_mtime_ns, st.st_size]
    return manifest


def _load_skills_snapshot(skills_dir: Path) -> Optional[dict]:
    """Load the disk snapshot if it exists and its manifest still matches."""
    snapshot_path = _skills_prompt_snapshot_path()
    if not snapshot_path.exists():
        return None
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get("version") != _SKILLS_SNAPSHOT_VERSION:
        return None
    if snapshot.get("manifest") != _build_skills_manifest(skills_dir):
        return None
    return snapshot


def _write_skills_snapshot(
    skills_dir: Path,
    manifest: dict[str, list[int]],
    skill_entries: list[dict],
    category_descriptions: dict[str, str],
) -> None:
    """Persist skill metadata to disk for fast cold-start reuse."""
    payload = {
        "version": _SKILLS_SNAPSHOT_VERSION,
        "manifest": manifest,
        "skills": skill_entries,
        "category_descriptions": category_descriptions,
    }
    try:
        atomic_json_write(_skills_prompt_snapshot_path(), payload)
    except Exception as e:
        logger.debug("Could not write skills prompt snapshot: %s", e)


def _build_snapshot_entry(
    skill_file: Path,
    skills_dir: Path,
    frontmatter: dict,
    description: str,
) -> dict:
    """Build a serialisable metadata dict for one skill."""
    rel_path = skill_file.relative_to(skills_dir)
    parts = rel_path.parts
    if len(parts) >= 2:
        skill_name = parts[-2]
        category = "/".join(parts[:-2]) if len(parts) > 2 else parts[0]
    else:
        category = "general"
        skill_name = skill_file.parent.name

    platforms = frontmatter.get("platforms") or []
    if isinstance(platforms, str):
        platforms = [platforms]

    return {
        "skill_name": skill_name,
        "category": category,
        "frontmatter_name": str(frontmatter.get("name", skill_name)),
        "description": description,
        "platforms": [str(p).strip() for p in platforms if str(p).strip()],
        "conditions": extract_skill_conditions(frontmatter),
    }


# =========================================================================
# Skills index
# =========================================================================

def _parse_skill_file(skill_file: Path) -> tuple[bool, dict, str]:
    """Read a SKILL.md once and return platform compatibility, frontmatter, and description.

    Returns (is_compatible, frontmatter, description). On any error, returns
    (True, {}, "") to err on the side of showing the skill.
    """
    try:
        raw = skill_file.read_text(encoding="utf-8")
        frontmatter, _ = parse_frontmatter(raw)

        if not skill_matches_platform(frontmatter):
            return False, frontmatter, ""

        return True, frontmatter, extract_skill_description(frontmatter)
    except Exception as e:
        logger.warning("Failed to parse skill file %s: %s", skill_file, e)
        return True, {}, ""


def _skill_should_show(
    conditions: dict,
    available_tools: "set[str] | None",
    available_toolsets: "set[str] | None",
) -> bool:
    """Return False if the skill's conditional activation rules exclude it."""
    if available_tools is None and available_toolsets is None:
        return True  # No filtering info — show everything (backward compat)

    at = available_tools or set()
    ats = available_toolsets or set()

    # fallback_for: hide when the primary tool/toolset IS available
    for ts in conditions.get("fallback_for_toolsets", []):
        if ts in ats:
            return False
    for t in conditions.get("fallback_for_tools", []):
        if t in at:
            return False

    # requires: hide when a required tool/toolset is NOT available
    for ts in conditions.get("requires_toolsets", []):
        if ts not in ats:
            return False
    for t in conditions.get("requires_tools", []):
        if t not in at:
            return False

    return True


def build_skills_system_prompt(
    available_tools: "set[str] | None" = None,
    available_toolsets: "set[str] | None" = None,
) -> str:
    """Build a compact skill index for the system prompt.

    Two-layer cache:
      1. In-process LRU dict keyed by (skills_dir, tools, toolsets)
      2. Disk snapshot (``.skills_prompt_snapshot.json``) validated by
         mtime/size manifest — survives process restarts

    Falls back to a full filesystem scan when both layers miss.

    External skill directories (``skills.external_dirs`` in config.yaml) are
    scanned alongside the local ``~/.easybci/skills/`` directory.  External dirs
    are read-only — they appear in the index but new skills are always created
    in the local dir.  Local skills take precedence when names collide.
    """
    skills_dir = get_skills_dir()
    external_dirs = get_all_skills_dirs()[1:]  # skip local (index 0)

    if not skills_dir.exists() and not external_dirs:
        return ""

    # ── Layer 1: in-process LRU cache ─────────────────────────────────
    # Include the resolved platform so per-platform disabled-skill lists
    # produce distinct cache entries (gateway serves multiple platforms).
    from services.gateway.session_context import get_session_env
    _platform_hint = (
        os.environ.get("EASYBCI_PLATFORM")
        or get_session_env("EASYBCI_SESSION_PLATFORM")
        or ""
    )
    disabled = get_disabled_skill_names()
    cache_key = (
        str(skills_dir.resolve()),
        tuple(str(d) for d in external_dirs),
        tuple(sorted(str(t) for t in (available_tools or set()))),
        tuple(sorted(str(ts) for ts in (available_toolsets or set()))),
        _platform_hint,
        tuple(sorted(disabled)),
    )
    with _SKILLS_PROMPT_CACHE_LOCK:
        cached = _SKILLS_PROMPT_CACHE.get(cache_key)
        if cached is not None:
            _SKILLS_PROMPT_CACHE.move_to_end(cache_key)
            return cached

    # ── Layer 2: disk snapshot ────────────────────────────────────────
    snapshot = _load_skills_snapshot(skills_dir)

    skills_by_category: dict[str, list[tuple[str, str]]] = {}
    category_descriptions: dict[str, str] = {}

    if snapshot is not None:
        # Fast path: use pre-parsed metadata from disk
        for entry in snapshot.get("skills", []):
            if not isinstance(entry, dict):
                continue
            skill_name = entry.get("skill_name") or ""
            category = entry.get("category") or "general"
            frontmatter_name = entry.get("frontmatter_name") or skill_name
            platforms = entry.get("platforms") or []
            if not skill_matches_platform({"platforms": platforms}):
                continue
            if frontmatter_name in disabled or skill_name in disabled:
                continue
            if not _skill_should_show(
                entry.get("conditions") or {},
                available_tools,
                available_toolsets,
            ):
                continue
            skills_by_category.setdefault(category, []).append(
                (frontmatter_name, entry.get("description", ""))
            )
        category_descriptions = {
            str(k): str(v)
            for k, v in (snapshot.get("category_descriptions") or {}).items()
        }
    else:
        # Cold path: full filesystem scan + write snapshot for next time
        skill_entries: list[dict] = []
        for skill_file in iter_skill_index_files(skills_dir, "SKILL.md"):
            is_compatible, frontmatter, desc = _parse_skill_file(skill_file)
            entry = _build_snapshot_entry(skill_file, skills_dir, frontmatter, desc)
            skill_entries.append(entry)
            if not is_compatible:
                continue
            skill_name = entry["skill_name"]
            if entry["frontmatter_name"] in disabled or skill_name in disabled:
                continue
            if not _skill_should_show(
                extract_skill_conditions(frontmatter),
                available_tools,
                available_toolsets,
            ):
                continue
            skills_by_category.setdefault(entry["category"], []).append(
                (entry["frontmatter_name"], entry["description"])
            )

        # Read category-level DESCRIPTION.md files
        for desc_file in iter_skill_index_files(skills_dir, "DESCRIPTION.md"):
            try:
                content = desc_file.read_text(encoding="utf-8")
                fm, _ = parse_frontmatter(content)
                cat_desc = fm.get("description")
                if not cat_desc:
                    continue
                rel = desc_file.relative_to(skills_dir)
                cat = "/".join(rel.parts[:-1]) if len(rel.parts) > 1 else "general"
                category_descriptions[cat] = str(cat_desc).strip().strip("'\"")
            except Exception as e:
                logger.debug("Could not read skill description %s: %s", desc_file, e)

        _write_skills_snapshot(
            skills_dir,
            _build_skills_manifest(skills_dir),
            skill_entries,
            category_descriptions,
        )

    # ── External skill directories ─────────────────────────────────────
    # Scan external dirs directly (no snapshot caching — they're read-only
    # and typically small).  Local skills already in skills_by_category take
    # precedence: we track seen names and skip duplicates from external dirs.
    seen_skill_names: set[str] = set()
    for cat_skills in skills_by_category.values():
        for name, _desc in cat_skills:
            seen_skill_names.add(name)

    for ext_dir in external_dirs:
        if not ext_dir.exists():
            continue
        for skill_file in iter_skill_index_files(ext_dir, "SKILL.md"):
            try:
                is_compatible, frontmatter, desc = _parse_skill_file(skill_file)
                if not is_compatible:
                    continue
                entry = _build_snapshot_entry(skill_file, ext_dir, frontmatter, desc)
                skill_name = entry["skill_name"]
                frontmatter_name = entry["frontmatter_name"]
                if frontmatter_name in seen_skill_names:
                    continue
                if frontmatter_name in disabled or skill_name in disabled:
                    continue
                if not _skill_should_show(
                    extract_skill_conditions(frontmatter),
                    available_tools,
                    available_toolsets,
                ):
                    continue
                seen_skill_names.add(frontmatter_name)
                skills_by_category.setdefault(entry["category"], []).append(
                    (frontmatter_name, entry["description"])
                )
            except Exception as e:
                logger.debug("Error reading external skill %s: %s", skill_file, e)

        # External category descriptions
        for desc_file in iter_skill_index_files(ext_dir, "DESCRIPTION.md"):
            try:
                content = desc_file.read_text(encoding="utf-8")
                fm, _ = parse_frontmatter(content)
                cat_desc = fm.get("description")
                if not cat_desc:
                    continue
                rel = desc_file.relative_to(ext_dir)
                cat = "/".join(rel.parts[:-1]) if len(rel.parts) > 1 else "general"
                category_descriptions.setdefault(cat, str(cat_desc).strip().strip("'\""))
            except Exception as e:
                logger.debug("Could not read external skill description %s: %s", desc_file, e)

    if not skills_by_category:
        result = ""
    else:
        index_lines = []
        for category in sorted(skills_by_category.keys()):
            cat_desc = category_descriptions.get(category, "")
            if cat_desc:
                index_lines.append(f"  {category}: {cat_desc}")
            else:
                index_lines.append(f"  {category}:")
            # Deduplicate and sort skills within each category
            seen = set()
            for name, desc in sorted(skills_by_category[category], key=lambda x: x[0]):
                if name in seen:
                    continue
                seen.add(name)
                if desc:
                    index_lines.append(f"    - {name}: {desc}")
                else:
                    index_lines.append(f"    - {name}")

        result = (
            "## Skills (mandatory)\n"
            "Before replying, scan the skills below. If a skill matches or is even partially relevant "
            "to your task, you MUST load it with skill_view(name) and follow its instructions. "
            "Err on the side of loading — it is always better to have context you don't need "
            "than to miss critical steps, pitfalls, or established workflows. "
            "Skills contain specialized knowledge — API endpoints, tool-specific commands, "
            "and proven workflows that outperform general-purpose approaches. Load the skill "
            "even if you think you could handle the task with basic tools like web_search or terminal. "
            "Skills also encode the user's preferred approach, conventions, and quality standards "
            "for tasks like code review, planning, and testing — load them even for tasks you "
            "already know how to do, because the skill defines how it should be done here.\n"
            "For CLI usage and configuration, run `easybci --help` or `easybci config`.\n"
            "\n"
            "<available_skills>\n"
            + "\n".join(index_lines) + "\n"
            "</available_skills>\n"
            "\n"
            "Only proceed without loading a skill if genuinely none are relevant to the task."
        )

    # ── Store in LRU cache ────────────────────────────────────────────
    with _SKILLS_PROMPT_CACHE_LOCK:
        _SKILLS_PROMPT_CACHE[cache_key] = result
        _SKILLS_PROMPT_CACHE.move_to_end(cache_key)
        while len(_SKILLS_PROMPT_CACHE) > _SKILLS_PROMPT_CACHE_MAX:
            _SKILLS_PROMPT_CACHE.popitem(last=False)

    return result


# =========================================================================
# Context files (SOUL.md, AGENTS.md, .cursorrules)
# =========================================================================

def _truncate_content(content: str, filename: str, max_chars: int = CONTEXT_FILE_MAX_CHARS) -> str:
    """Head/tail truncation with a marker in the middle."""
    if len(content) <= max_chars:
        return content
    head_chars = int(max_chars * CONTEXT_TRUNCATE_HEAD_RATIO)
    tail_chars = int(max_chars * CONTEXT_TRUNCATE_TAIL_RATIO)
    head = content[:head_chars]
    tail = content[-tail_chars:]
    marker = f"\n\n[...truncated {filename}: kept {head_chars}+{tail_chars} of {len(content)} chars. Use file tools to read the full file.]\n\n"
    return head + marker + tail


def load_soul_md() -> Optional[str]:
    """Load SOUL.md from EASYBCI_HOME and return its content, or None.

    Used as the agent identity (slot #1 in the system prompt).  When this
    returns content, ``build_context_files_prompt`` should be called with
    ``skip_soul=True`` so SOUL.md isn't injected twice.
    """
    try:
        from easybci_cli.config import ensure_easybci_home
        ensure_easybci_home()
    except Exception as e:
        logger.debug("Could not ensure EASYBCI_HOME before loading SOUL.md: %s", e)

    soul_path = get_easybci_home() / "SOUL.md"
    if not soul_path.exists():
        return None
    try:
        content = soul_path.read_text(encoding="utf-8").strip()
        if not content:
            return None
        content = _scan_context_content(content, "SOUL.md")
        content = _truncate_content(content, "SOUL.md")
        return content
    except Exception as e:
        logger.debug("Could not read SOUL.md from %s: %s", soul_path, e)
        return None


def _load_easybci_md(cwd_path: Path) -> str:
    """.easybci.md / EASYBCI.md — walk to git root."""
    easybci_md_path = _find_easybci_md(cwd_path)
    if not easybci_md_path:
        return ""
    try:
        content = easybci_md_path.read_text(encoding="utf-8").strip()
        if not content:
            return ""
        content = _strip_yaml_frontmatter(content)
        rel = easybci_md_path.name
        try:
            rel = str(easybci_md_path.relative_to(cwd_path))
        except ValueError:
            pass
        content = _scan_context_content(content, rel)
        result = f"## {rel}\n\n{content}"
        return _truncate_content(result, ".easybci.md")
    except Exception as e:
        logger.debug("Could not read %s: %s", easybci_md_path, e)
        return ""


def _load_agents_md(cwd_path: Path) -> str:
    """AGENTS.md — top-level only (no recursive walk)."""
    for name in ["AGENTS.md", "agents.md"]:
        candidate = cwd_path / name
        if candidate.exists():
            try:
                content = candidate.read_text(encoding="utf-8").strip()
                if content:
                    content = _scan_context_content(content, name)
                    result = f"## {name}\n\n{content}"
                    return _truncate_content(result, "AGENTS.md")
            except Exception as e:
                logger.debug("Could not read %s: %s", candidate, e)
    return ""


def _load_cursorrules(cwd_path: Path) -> str:
    """.cursorrules + .cursor/rules/*.mdc — cwd only."""
    cursorrules_content = ""
    cursorrules_file = cwd_path / ".cursorrules"
    if cursorrules_file.exists():
        try:
            content = cursorrules_file.read_text(encoding="utf-8").strip()
            if content:
                content = _scan_context_content(content, ".cursorrules")
                cursorrules_content += f"## .cursorrules\n\n{content}\n\n"
        except Exception as e:
            logger.debug("Could not read .cursorrules: %s", e)

    cursor_rules_dir = cwd_path / ".cursor" / "rules"
    if cursor_rules_dir.exists() and cursor_rules_dir.is_dir():
        mdc_files = sorted(cursor_rules_dir.glob("*.mdc"))
        for mdc_file in mdc_files:
            try:
                content = mdc_file.read_text(encoding="utf-8").strip()
                if content:
                    content = _scan_context_content(content, f".cursor/rules/{mdc_file.name}")
                    cursorrules_content += f"## .cursor/rules/{mdc_file.name}\n\n{content}\n\n"
            except Exception as e:
                logger.debug("Could not read %s: %s", mdc_file, e)

    if not cursorrules_content:
        return ""
    return _truncate_content(cursorrules_content, ".cursorrules")


def build_context_files_prompt(cwd: Optional[str] = None, skip_soul: bool = False) -> str:
    """Discover and load context files for the system prompt.

    Priority (first found wins — only ONE project context type is loaded):
      1. .easybci.md / EASYBCI.md  (walk to git root)
      2. AGENTS.md / agents.md   (cwd only)
      3. .cursorrules / .cursor/rules/*.mdc  (cwd only)

    SOUL.md from EASYBCI_HOME is independent and always included when present.
    Each context source is capped at 20,000 chars.

    When *skip_soul* is True, SOUL.md is not included here (it was already
    loaded via ``load_soul_md()`` for the identity slot).
    """
    if cwd is None:
        cwd = os.getcwd()

    cwd_path = Path(cwd).resolve()
    sections = []

    # Priority-based project context: first match wins
    project_context = (
        _load_easybci_md(cwd_path)
        or _load_agents_md(cwd_path)
        or _load_cursorrules(cwd_path)
    )
    if project_context:
        sections.append(project_context)

    # SOUL.md from EASYBCI_HOME only — skip when already loaded as identity
    if not skip_soul:
        soul_content = load_soul_md()
        if soul_content:
            sections.append(soul_content)

    if not sections:
        return ""
    return "# Project Context\n\nThe following project context files have been loaded and should be followed:\n\n" + "\n".join(sections)
