"""Single source of truth for scoped governance modes and mid-flight dataset scoping.

Supports four progressive delivery scopes on the same contract-governed base:
- ``audit_only``: Stage-0 forensics + diagnostic probes -> ``governance_audit.json``
  and ``governance_report.md`` (no preprocessing or NWB export).
- ``curate_only``: deduplication, trigger forensics, subset routing, and clean metadata
  export without running full preprocessing or decoder search.
- ``research_governance``: full preprocessing, physiological QC, and standard
  NWB/BIDS/PROV delivery.
- ``decoder_aligned``: decoder contract binding, leakage-free evaluation, and
  reproducible delivery.
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from easybci_lib.tools.neural_processing.io.routing_table import (
    load_routing_table,
    save_routing_table,
)
from easybci_lib.tools.neural_processing.skill_compliance_guard import proposal_confirmed

GOVERNANCE_SCOPE_FILENAME = "governance_scope.json"
_EXCLUDED_FILENAME = "excluded_inputs.json"


@dataclass(frozen=True)
class GovernanceScopeSpec:
    name: str
    description: str
    requires_preprocessing: bool
    requires_confirm_gate: bool
    deliverables: tuple[str, ...]


GOVERNANCE_SCOPES: Dict[str, GovernanceScopeSpec] = {
    "audit_only": GovernanceScopeSpec(
        name="audit_only",
        description="Read-only Stage-0 data forensics and exploratory diagnostic probes.",
        requires_preprocessing=False,
        requires_confirm_gate=False,
        deliverables=("governance_audit", "governance_report"),
    ),
    "curate_only": GovernanceScopeSpec(
        name="curate_only",
        description="Forensic deduplication, event repair proposals, and clean subset curation.",
        requires_preprocessing=False,
        requires_confirm_gate=True,
        deliverables=("governance_audit", "curated_subset", "inputs_routing"),
    ),
    "research_governance": GovernanceScopeSpec(
        name="research_governance",
        description="Full label-free preprocessing, physiological QC, and NWB/BIDS/PROV delivery.",
        requires_preprocessing=True,
        requires_confirm_gate=True,
        deliverables=("preprocessed",),
    ),
    "decoder_aligned": GovernanceScopeSpec(
        name="decoder_aligned",
        description="Decoder-contract-aligned preprocessing with leakage-free evaluation.",
        requires_preprocessing=True,
        requires_confirm_gate=True,
        deliverables=("preprocessed", "ai_ready"),
    ),
    "open_analysis": GovernanceScopeSpec(
        name="open_analysis",
        description=(
            "Open-ended downstream or general scientific analysis (e.g. neural manifolds, "
            "custom/private analysis pipelines on governed outputs) outside the sealed "
            "preprocessing container."
        ),
        requires_preprocessing=False,
        requires_confirm_gate=False,
        deliverables=("analysis_workspace",),
    ),
}

DEFAULT_GOVERNANCE_SCOPE = "research_governance"


def resolve_governance_scope(
    scope: Optional[str] = None,
    *,
    has_algorithm_profile: bool = False,
) -> GovernanceScopeSpec:
    """Validate and resolve a governance scope specification."""
    if scope is None or not str(scope).strip():
        key = "decoder_aligned" if has_algorithm_profile else DEFAULT_GOVERNANCE_SCOPE
        return GOVERNANCE_SCOPES[key]
    norm = str(scope).strip().lower()
    if norm not in GOVERNANCE_SCOPES:
        raise ValueError(
            f"unknown governance scope {scope!r}; supported: {sorted(GOVERNANCE_SCOPES)}"
        )
    return GOVERNANCE_SCOPES[norm]


def save_governance_scope(
    work_dir: str | Path,
    scope: str,
    *,
    reason: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist the active governance scope under ``middle_process/governance_scope.json``."""
    spec = resolve_governance_scope(scope)
    wd = Path(work_dir)
    mp = wd / "middle_process"
    mp.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "scope": spec.name,
        "description": spec.description,
        "requires_preprocessing": spec.requires_preprocessing,
        "requires_confirm_gate": spec.requires_confirm_gate,
        "deliverables": list(spec.deliverables),
        "reason": reason,
        "updated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    out = mp / GOVERNANCE_SCOPE_FILENAME
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_governance_scope(work_dir: str | Path) -> Optional[Dict[str, Any]]:
    """Read the persisted governance scope if present."""
    p = Path(work_dir) / "middle_process" / GOVERNANCE_SCOPE_FILENAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _matches_any(entry_path: str, file_id: str, patterns: Iterable[str]) -> bool:
    p = Path(entry_path)
    candidates = {entry_path, p.name, p.stem, file_id}
    for raw in patterns:
        pat = str(raw).strip()
        if not pat:
            continue
        if pat in candidates:
            return True
        if any(fnmatch.fnmatch(c, pat) for c in candidates):
            return True
    return False


def scope_dataset(
    work_dir: str | Path,
    *,
    include_files: Optional[Iterable[str]] = None,
    exclude_files: Optional[Iterable[str]] = None,
    include_patterns: Optional[Iterable[str]] = None,
    exclude_patterns: Optional[Iterable[str]] = None,
    governance_scope: Optional[str] = None,
    reason: str = "user_scope_pivot",
) -> Dict[str, Any]:
    """Narrow or pivot the active dataset routing table without aborting the work_dir.

    Refuses silent mutation once ``proposal.confirmed`` exists so the explicit
    commit-gate invariant is preserved.
    """
    wd = Path(work_dir)
    if proposal_confirmed(wd):
        return {
            "success": False,
            "guard": "commit_gate_invariant",
            "error": (
                "Cannot change dataset scope after proposal.confirmed exists. "
                "Use mark_proposal_confirmed(user_decision='abort') to reopen Phase 1."
            ),
            "fix_hint": "Ask the user whether to reopen Phase 1 via abort before rescoping inputs.",
        }

    scope_info = None
    if governance_scope is not None:
        try:
            scope_path = save_governance_scope(wd, governance_scope, reason=reason)
            scope_info = load_governance_scope(wd)
            if scope_info is not None:
                scope_info["path"] = str(scope_path)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

    table = load_routing_table(wd)
    if table is None:
        return {
            "success": True if scope_info else False,
            "work_dir": str(wd),
            "governance_scope": scope_info,
            "n_before": 0,
            "n_kept": 0,
            "n_excluded": 0,
            "warning": "inputs_routing.json not found yet; scope saved without routing changes."
            if scope_info
            else None,
            **({} if scope_info else {"error": "inputs_routing.json not found in work_dir"}),
        }

    inc = [str(x) for x in (include_files or []) if str(x).strip()] + [
        str(x) for x in (include_patterns or []) if str(x).strip()
    ]
    exc = [str(x) for x in (exclude_files or []) if str(x).strip()] + [
        str(x) for x in (exclude_patterns or []) if str(x).strip()
    ]

    kept = []
    newly_excluded = []
    for entry in table.inputs:
        keep = True
        if inc and not _matches_any(entry.data_path, entry.file_id, inc):
            keep = False
        if keep and exc and _matches_any(entry.data_path, entry.file_id, exc):
            keep = False
        if keep:
            kept.append(entry)
        else:
            newly_excluded.append(entry)

    if not kept:
        return {
            "success": False,
            "error": "scope_dataset would exclude every routed file; refusing empty routing table.",
            "n_before": len(table.inputs),
            "n_kept": 0,
            "n_excluded": len(newly_excluded),
        }

    n_before = len(table.inputs)
    table.inputs = kept
    save_routing_table(wd, table)

    excl_path = wd / "middle_process" / _EXCLUDED_FILENAME
    prior: List[Dict[str, Any]] = []
    if excl_path.is_file():
        try:
            loaded = json.loads(excl_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                prior = loaded
        except (OSError, ValueError):
            prior = []

    new_paths = {e.data_path for e in newly_excluded}
    prior = [p for p in prior if p.get("data_path") not in new_paths]
    ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    for e in newly_excluded:
        prior.append(
            {
                "data_path": e.data_path,
                "file_id": e.file_id,
                "subject_id": e.subject_id,
                "session_id": e.session_id,
                "reason": reason,
                "excluded_at": ts,
            }
        )
    excl_path.parent.mkdir(parents=True, exist_ok=True)
    excl_path.write_text(json.dumps(prior, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "success": True,
        "work_dir": str(wd),
        "governance_scope": scope_info or load_governance_scope(wd),
        "n_before": n_before,
        "n_kept": len(kept),
        "n_excluded": len(newly_excluded),
        "kept_file_ids": [e.file_id for e in kept],
        "excluded_paths": [e.data_path for e in newly_excluded],
        "excluded_inputs_path": str(excl_path),
    }
