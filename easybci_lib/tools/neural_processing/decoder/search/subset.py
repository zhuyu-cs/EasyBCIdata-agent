"""The recordings decoder-guided search runs on.

Each subject keeps at most ``per_subject`` of its sessions (all runs of a
kept session): the first and the last in natural order, then evenly spaced
ones, so the searched data spans the recording period. ``cross_session``
scores each subject's last session, so a subject with several sessions keeps
at least two. Identity comes from the routing table, never from file names.
The scores of a subset search cover only these sessions — the report says so.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Tuple

DEFAULT_SESSIONS_PER_SUBJECT = 2


def _natural(s: Any) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def _spread(items: List[str], k: int) -> List[str]:
    """``k`` items spread over ``items``: first and last, then evenly between."""
    if k >= len(items):
        return list(items)
    if k == 1:
        return [items[0]]
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx]


def pick_sessions(routing: Dict[str, Any], scenario: str, per_subject: int) -> Tuple[List[str], Dict[str, Any]]:
    """``(file_ids, info)``; ``file_ids`` is empty when every recording is used.

    ``per_subject <= 0`` keeps everything. ``info`` holds the sessions kept per
    subject and the totals, for the preview, the estimate and the report.
    """
    inputs = [e for e in routing.get("inputs") or [] if e.get("file_id") is not None]
    sessions: Dict[str, Dict[str, List[str]]] = {}
    for e in inputs:
        sub, ses = str(e.get("subject_id") or "01"), str(e.get("session_id") or "1")
        sessions.setdefault(sub, {}).setdefault(ses, []).append(str(e["file_id"]))
    total = sum(len(v) for v in sessions.values())
    k = int(per_subject or 0)
    if k > 0 and scenario == "cross_session":
        k = max(k, 2)
    used: Dict[str, List[str]] = {}
    for sub in sorted(sessions, key=_natural):
        names = sorted(sessions[sub], key=_natural)
        used[sub] = _spread(names, k) if k > 0 else names
    n_used = sum(len(v) for v in used.values())
    info = {"sessions_per_subject": k, "sessions_total": total, "sessions_used": n_used,
            "files_total": len(inputs), "subset": n_used < total,
            "used": {sub: v for sub, v in used.items()}}
    if n_used >= total:
        return [], info
    keep = [fid for sub, ses_list in used.items() for ses in ses_list for fid in sessions[sub][ses]]
    info["files_used"] = len(keep)
    return keep, info


def restrict(routing: Dict[str, Any], file_ids: List[str]) -> Dict[str, Any]:
    """The routing table with only ``file_ids`` (all inputs when empty)."""
    if not file_ids:
        return routing
    keep = set(file_ids)
    out = copy.deepcopy(routing)
    out["inputs"] = [e for e in out.get("inputs") or [] if str(e.get("file_id")) in keep]
    return out
