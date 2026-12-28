"""Shared structured UI event & card extractors for CLI, Ink TUI, and WebUI.

Single source of truth for distilling rich EasyBCI tool results into compact,
consistent ``ui_card`` dicts (consumed by Gateway SSE ``tool.completed`` events
and the CLI's ``Ctrl+O`` detail renderer). Fail-open: never raises on malformed
or truncated tool previews.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from easybci_cli.colors import should_use_color

CardExtractor = Callable[[str, Dict[str, Any], bool], Optional[Dict[str, Any]]]


def _parse_json_prefix(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if not raw or not raw.startswith("{"):
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_governance_audit(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    audit = payload.get("governance_audit")
    if not isinstance(audit, dict):
        return None
    dups = audit.get("duplicates") or {}
    exact_n = len(dups.get("exact_duplicates") or []) if isinstance(dups, dict) else 0
    near_n = len(dups.get("near_duplicates") or []) if isinstance(dups, dict) else 0
    trig = audit.get("triggers") or {}
    trig_n = int(trig.get("n_issues", 0)) if isinstance(trig, dict) else 0
    refs = audit.get("online_reference") or {}
    ref_cands = list(refs.get("online_reference_candidates") or []) if isinstance(refs, dict) else []
    align = audit.get("alignment") or {}
    align_warns = list(align.get("warnings") or []) if isinstance(align, dict) else []

    warnings: List[str] = []
    if exact_n:
        warnings.append(f"{exact_n} exact duplicate file(s) blocked")
    if near_n:
        warnings.append(f"{near_n} near-duplicate candidate(s)")
    if trig_n:
        warnings.append(f"{trig_n} trigger anomaly/anomalies")
    if align_warns:
        warnings.append(f"{len(align_warns)} weak evoked alignment warning(s)")

    metrics = [
        {"label": "exact_dups", "value": str(exact_n)},
        {"label": "trigger_issues", "value": str(trig_n)},
        {"label": "online_refs", "value": ", ".join(ref_cands[:4]) or "none"},
    ]
    status = "error" if is_error else ("warn" if warnings else "ok")
    return {
        "kind": "governance_audit",
        "tool": tool_name,
        "title": "Stage-0 Data Forensics",
        "status": status,
        "metrics": metrics,
        "warnings": warnings,
    }


def _extract_baseline_ladder(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    bl = payload.get("baseline_ladder")
    if not isinstance(bl, dict):
        return None
    unanchored = bool(bl.get("unanchored"))
    beats = bl.get("beats_passthrough")
    d_pt = bl.get("delta_vs_passthrough")
    d_tb = bl.get("delta_vs_textbook")
    missed = list(bl.get("expectation_missed") or payload.get("expectation_missed") or [])
    goal = str(bl.get("analysis_goal") or "generic")

    warnings: List[str] = []
    if unanchored:
        warnings.append("unanchored (raw representative unavailable)")
    elif beats is False:
        warnings.append("proposed did not beat passthrough (crystallization blocked)")
    if missed:
        warnings.append(f"{len(missed)} expected_effect missed")

    metrics = [
        {"label": "goal", "value": goal},
        {"label": "beats_passthrough", "value": str(beats) if beats is not None else "n/a"},
    ]
    if d_pt is not None:
        metrics.append({"label": "vs_passthrough", "value": f"{float(d_pt):+.3f}"})
    if d_tb is not None:
        metrics.append({"label": "vs_textbook", "value": f"{float(d_tb):+.3f}"})

    status = "error" if is_error else ("warn" if warnings else "ok")
    return {
        "kind": "baseline_ladder",
        "tool": tool_name,
        "title": "Research Baseline Ladder",
        "status": status,
        "metrics": metrics,
        "warnings": warnings,
    }


def _extract_search_comparison(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    sc = payload.get("search_comparison")
    if not isinstance(sc, dict):
        return None
    metric = str(sc.get("metric") or "score")
    before_s = (sc.get("before") or {}).get("score") if isinstance(sc.get("before"), dict) else None
    after_s = (sc.get("after") or {}).get("score") if isinstance(sc.get("after"), dict) else None
    sig = sc.get("signal") if isinstance(sc.get("signal"), dict) else {}
    no_sig = bool(sig.get("no_signal"))
    optimism = sc.get("optimism")

    metrics: List[Dict[str, str]] = [{"label": "metric", "value": metric}]
    if before_s is not None:
        metrics.append({"label": "before", "value": f"{float(before_s):.4f}"})
    if after_s is not None:
        metrics.append({"label": "after", "value": f"{float(after_s):.4f}"})
    if optimism is not None:
        metrics.append({"label": "optimism", "value": f"{float(optimism):+.4f}"})

    warnings: List[str] = []
    if no_sig:
        warnings.append("decoder detected no signal (crystallization blocked)")
    status = "error" if is_error else ("warn" if warnings else "ok")
    return {
        "kind": "search_comparison",
        "tool": tool_name,
        "title": "Decoder-Guided Search",
        "status": status,
        "metrics": metrics,
        "warnings": warnings,
    }


def _extract_diagnostic_probe(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    pid = payload.get("probe_id")
    if not pid:
        return None
    raw_summary = payload.get("probe_summary")
    summary: Dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else {}
    metrics = [{"label": "probe_id", "value": str(pid)}]
    if payload.get("elapsed_s") is not None:
        metrics.append({"label": "elapsed", "value": f"{float(payload['elapsed_s']):.2f}s"})
    for k, v in list(summary.items())[:3]:
        metrics.append({"label": str(k), "value": str(v)[:48]})
    warnings: List[str] = []
    if payload.get("scrubbed"):
        warnings.append("raw waveform arrays scrubbed from stdout")
    if payload.get("error"):
        warnings.append(str(payload["error"])[:100])
    status = "error" if (is_error or payload.get("success") is False) else "ok"
    return {
        "kind": "diagnostic_probe",
        "tool": tool_name,
        "title": "Diagnostic Probe",
        "status": status,
        "metrics": metrics,
        "warnings": warnings,
    }


def _extract_governance_scope(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    scope = payload.get("governance_scope")
    if not scope:
        return None
    scope_name = scope.get("scope") if isinstance(scope, dict) else str(scope)
    metrics = [{"label": "scope", "value": str(scope_name)}]
    if payload.get("work_dir"):
        metrics.append({"label": "work_dir", "value": str(payload["work_dir"])})
    return {
        "kind": "governance_scope",
        "tool": tool_name,
        "title": "Governance Scope",
        "status": "error" if is_error else "ok",
        "metrics": metrics,
        "warnings": [],
    }


def _extract_reproducibility(
    tool_name: str, payload: Dict[str, Any], is_error: bool
) -> Optional[Dict[str, Any]]:
    verdict = payload.get("verdict") or payload.get("output_verdict")
    if verdict not in ("BIT_EXACT", "NUMERICALLY_EQUIVALENT", "DIVERGED"):
        return None
    metrics = [{"label": "verdict", "value": str(verdict)}]
    if payload.get("n_files_compared") is not None:
        metrics.append({"label": "files", "value": str(payload["n_files_compared"])})
    warnings = ["numerical divergence detected"] if verdict == "DIVERGED" else []
    status = "error" if (is_error or verdict == "DIVERGED") else "ok"
    return {
        "kind": "reproducibility",
        "tool": tool_name,
        "title": "Reproducibility Certificate",
        "status": status,
        "metrics": metrics,
        "warnings": warnings,
    }


_CARD_EXTRACTORS: List[CardExtractor] = [
    _extract_baseline_ladder,
    _extract_search_comparison,
    _extract_governance_audit,
    _extract_diagnostic_probe,
    _extract_governance_scope,
    _extract_reproducibility,
]


def register_ui_card_extractor(fn: CardExtractor) -> None:
    """Register an additional structured UI card extractor."""
    _CARD_EXTRACTORS.append(fn)


def extract_ui_card(
    tool_name: str,
    result_text: str,
    *,
    is_error: bool = False,
) -> Optional[Dict[str, Any]]:
    """Extract a canonical structured UI card from a tool's JSON result text."""
    payload = _parse_json_prefix(result_text)
    if payload is None:
        return None
    for extractor in _CARD_EXTRACTORS:
        try:
            card = extractor(tool_name, payload, is_error)
            if card is not None:
                return card
        except Exception:
            continue
    return None


def format_ui_card_lines(
    card: Dict[str, Any],
    *,
    use_color: Optional[bool] = None,
) -> List[str]:
    """Render a canonical ``ui_card`` dict as concise terminal lines."""
    colored = should_use_color() if use_color is None else bool(use_color)
    dim = "\033[2m" if colored else ""
    rst = "\033[0m" if colored else ""
    warn_col = "\033[38;2;251;191;36m" if colored else ""
    acc_col = "\033[38;2;96;165;250m" if colored else ""

    lines: List[str] = []
    title = str(card.get("title") or card.get("kind") or "Summary")
    metrics = card.get("metrics") or []
    m_parts = [f"{m['label']}={m['value']}" for m in metrics if isinstance(m, dict) and "label" in m]
    if m_parts:
        lines.append(f"{acc_col}{title}:{rst} " + f" {dim}·{rst} ".join(m_parts))
    else:
        lines.append(f"{acc_col}{title}{rst}")
    for w in (card.get("warnings") or [])[:4]:
        lines.append(f"{warn_col}⚠ {w}{rst}")
    return lines
