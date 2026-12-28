"""Extensible registry and unified runner for Stage-0 raw-data forensics."""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from easybci_lib.tools.neural_processing.governance.alignment_check import (
    check_evoked_alignment,
    check_stimulus_completeness,
)
from easybci_lib.tools.neural_processing.governance.dedup_guard import detect_duplicates
from easybci_lib.tools.neural_processing.governance.reference_detector import (
    detect_online_reference,
)
from easybci_lib.tools.neural_processing.governance.trigger_forensics import (
    analyze_triggers,
)

GOVERNANCE_AUDIT_FILENAME = "governance_audit.json"


@dataclass(frozen=True)
class GovernanceRuleSpec:
    name: str
    severity: str  # "blocker" | "warning" | "info"
    fn: Callable[[Dict[str, Any]], Dict[str, Any]]
    description: str = ""


def _rule_dedup(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return detect_duplicates(
        ctx.get("file_records") or [],
        force_include=ctx.get("force_include") or (),
    )


def _rule_triggers(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return analyze_triggers(
        ctx.get("file_events") or [],
        epoch_tmax_s=ctx.get("epoch_tmax_s"),
    )


def _rule_online_ref(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return detect_online_reference(ctx.get("qc_records") or [])


def _rule_alignment(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return check_evoked_alignment(ctx.get("file_evoked_snrs") or [])


def _rule_stimulus_completeness(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return check_stimulus_completeness(
        ctx.get("file_events") or [],
        analysis_goal=str(ctx.get("analysis_goal") or "generic"),
        has_external_table=bool(ctx.get("has_external_table", False)),
    )


GOVERNANCE_RULES: Dict[str, GovernanceRuleSpec] = {
    "dedup_guard": GovernanceRuleSpec(
        name="dedup_guard",
        severity="blocker",
        fn=_rule_dedup,
        description="Three-tier duplicate and cross-subject leakage detection.",
    ),
    "trigger_forensics": GovernanceRuleSpec(
        name="trigger_forensics",
        severity="warning",
        fn=_rule_triggers,
        description="Cross-file hardware trigger forensics (spurious, bit-flip, debounce, truncation).",
    ),
    "online_reference": GovernanceRuleSpec(
        name="online_reference",
        severity="info",
        fn=_rule_online_ref,
        description="Distinguish stable online reference electrodes from sporadic dead channels.",
    ),
    "evoked_alignment": GovernanceRuleSpec(
        name="evoked_alignment",
        severity="warning",
        fn=_rule_alignment,
        description="Label-blind time-locked evoked SNR outlier check.",
    ),
    "stimulus_completeness": GovernanceRuleSpec(
        name="stimulus_completeness",
        severity="warning",
        fn=_rule_stimulus_completeness,
        description="Single-code missing external stimulus table alert under classification.",
    ),
}


def register_governance_rule(spec: GovernanceRuleSpec) -> None:
    """Register an additional Stage-0 governance check without modifying core flow."""
    GOVERNANCE_RULES[spec.name] = spec


def run_governance_audit(
    *,
    file_records: Iterable[Dict[str, Any]] = (),
    qc_records: Iterable[Dict[str, Any]] = (),
    file_events: Iterable[Dict[str, Any]] = (),
    file_evoked_snrs: Iterable[Dict[str, Any]] = (),
    analysis_goal: str = "generic",
    has_external_table: bool = False,
    epoch_tmax_s: Optional[float] = None,
    force_include: Iterable[str] = (),
    dedup_result: Optional[Dict[str, Any]] = None,
    online_ref_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute all registered Stage-0 governance rules and assemble a single audit payload."""
    ctx: Dict[str, Any] = {
        "file_records": list(file_records),
        "qc_records": list(qc_records),
        "file_events": list(file_events),
        "file_evoked_snrs": list(file_evoked_snrs),
        "analysis_goal": analysis_goal,
        "has_external_table": has_external_table,
        "epoch_tmax_s": epoch_tmax_s,
        "force_include": list(force_include),
    }

    results: Dict[str, Any] = {}
    for name, spec in GOVERNANCE_RULES.items():
        if name == "dedup_guard" and dedup_result is not None:
            results[name] = dedup_result
        elif name == "online_reference" and online_ref_result is not None:
            results[name] = online_ref_result
        else:
            results[name] = spec.fn(ctx)

    dedup = results.get("dedup_guard") or {}
    trig = results.get("trigger_forensics") or {}
    oref = results.get("online_reference") or {}
    align = results.get("evoked_alignment") or {}
    stim = results.get("stimulus_completeness") or {}

    n_findings = (
        int(dedup.get("n_duplicate_groups") or 0)
        + int(dedup.get("n_near_duplicates") or 0)
        + int(trig.get("n_issues") or 0)
        + len(oref.get("online_reference_candidates") or [])
        + len(align.get("warnings") or [])
        + len(stim.get("warnings") or [])
    )

    summary = {
        "n_duplicate_groups": int(dedup.get("n_duplicate_groups") or 0),
        "n_blocked_duplicates": int(dedup.get("n_blocked_duplicates") or 0),
        "n_near_duplicates": int(dedup.get("n_near_duplicates") or 0),
        "n_trigger_issues": int(trig.get("n_issues") or 0),
        "trigger_issues_by_kind": trig.get("by_kind") or {},
        "online_reference_candidates": list(oref.get("online_reference_candidates") or []),
        "n_weak_evoked_files": len(align.get("warnings") or []),
        "blocked_blind_classification": bool(stim.get("blocked_blind_classification", False)),
        "must_present": n_findings > 0,
    }

    return {
        "version": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "analysis_goal": analysis_goal,
        "summary": summary,
        "rules": results,
    }


def save_governance_audit(work_dir: str | Path, audit: Dict[str, Any]) -> Path:
    mp = Path(work_dir) / "middle_process"
    mp.mkdir(parents=True, exist_ok=True)
    out = mp / GOVERNANCE_AUDIT_FILENAME
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_governance_audit(work_dir: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(work_dir) / "middle_process" / GOVERNANCE_AUDIT_FILENAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def render_forensics_markdown(audit: Optional[Dict[str, Any]]) -> str:
    """Render ``## Data integrity & forensics`` for ``plan/reasoning.md``."""
    if not audit or not isinstance(audit, dict):
        return ""
    s = audit.get("summary") or {}
    rules = audit.get("rules") or {}
    lines = ["## Data integrity & forensics", ""]
    lines.append(
        f"- Exact duplicate groups: {s.get('n_duplicate_groups', 0)} "
        f"(blocked: {s.get('n_blocked_duplicates', 0)}), "
        f"near-duplicates: {s.get('n_near_duplicates', 0)}"
    )
    for grp in (rules.get("dedup_guard") or {}).get("duplicate_groups") or []:
        prim = grp.get("primary") or {}
        dups = [d.get("data_path") for d in grp.get("duplicates") or []]
        cross = " [CROSS-SUBJECT LEAKAGE GUARD]" if grp.get("cross_subject") else ""
        lines.append(
            f"  - Primary `{prim.get('data_path')}` ← blocked duplicate(s): {', '.join(str(x) for x in dups)}{cross}"
        )
    orefs = s.get("online_reference_candidates") or []
    if orefs:
        lines.append(
            f"- Online reference candidate(s) (excluded from bad-channel fraction): {', '.join(orefs)}"
        )
    n_trig = int(s.get("n_trigger_issues") or 0)
    if n_trig:
        by_kind = ", ".join(
            f"{k}={v}" for k, v in (s.get("trigger_issues_by_kind") or {}).items()
        )
        lines.append(f"- Trigger forensics findings: {n_trig} ({by_kind})")
    weak = (rules.get("evoked_alignment") or {}).get("warnings") or []
    if weak:
        lines.append(
            "- Weak time-locked evoked alignment warnings (warn-only): "
            + ", ".join(
                f"{w.get('subject_id') or w.get('file_id')} (SNR={w.get('evoked_snr')})"
                for w in weak[:8]
            )
        )
    stim_warns = (rules.get("stimulus_completeness") or {}).get("warnings") or []
    for sw in stim_warns:
        lines.append(f"- Stimulus completeness warning: {sw.get('hint')}")
    return "\n".join(lines) + "\n"
