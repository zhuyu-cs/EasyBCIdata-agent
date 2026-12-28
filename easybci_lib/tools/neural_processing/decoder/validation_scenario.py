"""Validation scenario — how a decoder is validated on this dataset.

``cross_subject`` / ``cross_session`` / ``within_session`` / ``pooled``. Recorded
at plan time and frozen in the confirm marker; the decoder-guided search splits
data by it. When the user did not state it, the default comes from the dataset
structure and the plan asks the user to confirm (``must_present``).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from easybci_lib.tools.neural_processing.io.routing_table import load_routing_table

SCENARIOS = ("cross_subject", "cross_session", "within_session", "pooled")
MEANINGS = {
    "cross_subject": "train on the earlier subjects, test on the last 30% of the subjects (unseen)",
    "cross_session": "train on each subject's earlier sessions, test on its last session",
    "within_session": "one model per session: its earliest 70% of trials train it, its latest 30% are the test",
    "pooled": "one model on all subjects and sessions: the earliest 70% of every session's trials train it, "
              "the latest 30% of every session are the test",
}


def count_units(work_dir: Any) -> Tuple[int, int]:
    """``(n_subjects, max sessions per subject)`` from the routing table; (1, 1) without one."""
    try:
        table = load_routing_table(work_dir)
    except Exception:  # noqa: BLE001 — a malformed table counts as a single recording
        table = None
    if not table or not table.inputs:
        return 1, 1
    sessions: Dict[str, set] = {}
    for e in table.inputs:
        sessions.setdefault(e.subject_id, set()).add(e.session_id)
    return len(sessions), max(len(s) for s in sessions.values())


def _feasible(scenario: str, n_subjects: int, n_sessions: int) -> bool:
    if scenario == "cross_subject":
        return n_subjects >= 2
    if scenario == "cross_session":
        return n_sessions >= 2
    return True


def _default(n_subjects: int, n_sessions: int) -> str:
    # pooled 7:3: one model over every subject and session, tested on the latest trials of each — the
    # setting results are compared on; the plan still asks the user.
    return "pooled"


def decide_validation_scenario(explicit: Any, *, n_subjects: int, n_sessions: int,
                               user_quote: Any = None) -> Dict[str, Any]:
    """Return ``{scenario, source, evidence, options, warnings, must_present}``.

    A choice counts as the user's only with ``user_quote`` (their words); a choice
    the agent made stands but is still asked (``source: agent``, ``must_present``).
    """
    options = [{"scenario": s, "feasible": _feasible(s, n_subjects, n_sessions), "meaning": MEANINGS[s]}
               for s in SCENARIOS]
    warnings = []
    choice = str(explicit or "").strip().lower()
    if choice and choice not in SCENARIOS:
        warnings.append({"code": "unknown_scenario",
                         "message": f"{explicit!r} is not one of {', '.join(SCENARIOS)}"})
        choice = ""
    if choice and not _feasible(choice, n_subjects, n_sessions):
        warnings.append({"code": "scenario_infeasible",
                         "message": f"{choice} is not possible: the dataset has {n_subjects} subject(s) "
                                    f"and at most {n_sessions} session(s) per subject"})
        choice = ""
    if choice:
        quote = str(user_quote or "").strip()
        if quote:
            return {"scenario": choice, "source": "user", "evidence": quote,
                    "options": options, "warnings": warnings, "must_present": False}
        return {"scenario": choice, "source": "agent", "evidence": "chosen by the agent, not stated by the user",
                "options": options, "warnings": warnings, "must_present": True}
    return {"scenario": _default(n_subjects, n_sessions), "source": "data_structure",
            "evidence": f"{n_subjects} subject(s), up to {n_sessions} session(s) per subject",
            "options": options, "warnings": warnings, "must_present": True}
