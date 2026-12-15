"""Fixed scoring set and train / test split for decoder-guided search.

Built once from the baseline candidate's raw trial scan — the loader and event
source every candidate pipeline uses — frozen with a sha256 and only read
afterwards. Trial identity is ``(file_id, trial_index)``, independent of the
epoch window and sampling rate. Hard exclusions are candidate-independent:
raw-data defects, trials outside the window hull of the search, and trials a
fixed step (crop, reject_by_labels) removed from the baseline output.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

EVAL_SET = "eval_set.json"
# The latest share of every session's trials on the timeline (pooled / within_session), or of the
# subjects (cross_subject), is the test set; the rest trains.
TEST_FRACTION = 0.3
MIN_SCORING_TRIALS = 20
PARTS = ("train", "test")


class EvalSetError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _natural(s: Any) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


Layout = Dict[str, List[Tuple[str, str]]]


def _group_rows(files: Dict[str, Dict[str, Any]]) -> Dict[str, List[Tuple[Any, ...]]]:
    """Trials per session (``subject/session``, its runs together), in time order."""
    groups: Dict[str, List[Tuple[Any, ...]]] = {}
    for fid, f in files.items():
        g = f"{f['subject_id']}/{f['session_id']}"
        for pos, t in enumerate(f["trials"]):
            groups.setdefault(g, []).append((f.get("order", 0), float(t["onset_s"]), int(t["trial_index"]),
                                             fid, pos, t))
    return {g: sorted(groups[g], key=lambda r: (r[0], r[1], r[2], _natural(r[3]))) for g in sorted(groups, key=_natural)}


def _time_split(rows: List[Tuple[Any, ...]]) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """Training and test trials of one session: the latest ``TEST_FRACTION`` of its usable trials on
    the timeline is the test (as a decoder meets new data after its training), whatever their class."""
    usable = [r for r in rows if not r[5].get("hard")]
    n_test = int(round(TEST_FRACTION * len(usable))) if len(usable) >= 2 else 0
    return usable[:len(usable) - n_test], usable[len(usable) - n_test:]


def _time_layout(files: Dict[str, Dict[str, Any]], scenario: str) -> Tuple[Layout, List[Dict[str, str]], str]:
    """``pooled``: one model trained on every session's earlier trials, scored on all their latest
    trials. ``within_session``: one model per session (the group), a session without both parts is
    ``excluded``. Hard trials stay in their group as ``train`` and are never used."""
    layout: Layout = {fid: [("train", scenario)] * len(f["trials"]) for fid, f in files.items()}
    warnings: List[Dict[str, str]] = []
    excluded = []
    for g, rows in _group_rows(files).items():
        unit = g if scenario == "within_session" else scenario
        train, test = _time_split(rows)
        for r in rows:
            layout[r[3]][r[4]] = ("train", unit)
        if scenario == "within_session" and not (train and test):
            excluded.append(g)
            for r in rows:
                layout[r[3]][r[4]] = ("excluded", unit)
            warnings.append({"code": "session_too_small", "message": f"session {g}: too few trials; not scored"})
            continue
        for r in test:
            layout[r[3]][r[4]] = ("test", unit)
    pct = round(100 * TEST_FRACTION)
    if scenario == "within_session":
        rule = (f"within_session: one model per session — its earliest {100 - pct}% of trials train it, "
                f"its latest {pct}% are the test" + (f"; not scored: {', '.join(excluded)}" if excluded else ""))
    else:
        rule = (f"pooled: one model on all subjects and sessions — the earliest {100 - pct}% of every "
                f"session's trials train it, the latest {pct}% of every session are the test")
    return layout, warnings, rule


def assign_parts(files: Dict[str, Dict[str, Any]], scenario: str) -> Tuple[Layout, List[Dict[str, str]], str]:
    """``(part, group)`` per trial (in each file's trial order), warnings, and the rule in words.

    ``group`` is what one model is trained and scored on: the session for ``within_session``, the
    whole dataset (named after the scenario) otherwise.
    """
    if scenario in ("pooled", "within_session"):
        return _time_layout(files, scenario)
    warnings: List[Dict[str, str]] = []
    if scenario == "cross_subject":
        subs = sorted({f["subject_id"] for f in files.values()}, key=_natural)
        if len(subs) < 2:
            raise EvalSetError("scenario_infeasible", "cross_subject needs at least 2 subjects")
        k = max(1, int(round(TEST_FRACTION * len(subs))))
        role = {s: ("test" if i >= len(subs) - k else "train") for i, s in enumerate(subs)}
        part_of = {fid: role[f["subject_id"]] for fid, f in files.items()}
        rule = "cross_subject: " + "; ".join(f"{p}: {', '.join(s for s in subs if role[s] == p)}"
                                             for p in PARTS)
    elif scenario == "cross_session":
        by_sub: Dict[str, List[str]] = {}
        for f in files.values():
            by_sub.setdefault(f["subject_id"], [])
            if f["session_id"] not in by_sub[f["subject_id"]]:
                by_sub[f["subject_id"]].append(f["session_id"])
        if max(len(v) for v in by_sub.values()) < 2:
            raise EvalSetError("scenario_infeasible", "cross_session needs a subject with at least 2 sessions")
        ses_role: Dict[Tuple[str, str], str] = {}
        rules = []
        for sub in sorted(by_sub, key=_natural):
            ses = sorted(by_sub[sub], key=_natural)
            for s in ses:
                ses_role[(sub, s)] = "test" if len(ses) > 1 and s == ses[-1] else "train"
            if len(ses) == 1:
                warnings.append({"code": "single_session_subject_train_only",
                                 "message": f"subject {sub} has one session; used for training only"})
            rules.append(f"{sub}: " + ", ".join(f"{s}→{ses_role[(sub, s)]}" for s in ses))
        part_of = {fid: ses_role[(f["subject_id"], f["session_id"])] for fid, f in files.items()}
        rule = "cross_session: " + "; ".join(rules)
    else:
        raise EvalSetError("scenario_infeasible", f"unknown validation scenario {scenario!r}")
    layout: Layout = {fid: [(part_of[fid], scenario)] * len(files[fid]["trials"]) for fid in files}
    return layout, warnings, rule


def apply_parts(files: Dict[str, Dict[str, Any]], scenario: str) -> Tuple[List[Dict[str, str]], str]:
    """Write ``part`` and ``group`` into every trial; returns the warnings and the rule in words."""
    layout, warnings, rule = assign_parts(files, scenario)
    for fid, f in files.items():
        for t, (part, group) in zip(f["trials"], layout[fid]):
            t["part"], t["group"] = part, group
    return warnings, rule


def _sha(doc: Dict[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def eval_set_path(work_dir: Any) -> Path:
    return Path(work_dir) / "middle_process" / "search" / EVAL_SET


def build_eval_set(work_dir: Any, baseline_dir: Any, scenario: str, *, window_hull: List[float],
                   baseline_payloads: Dict[str, Dict[str, Any]], task: str = "classification") -> Dict[str, Any]:
    routing = json.loads((Path(work_dir) / "middle_process" / "inputs_routing.json").read_text(encoding="utf-8"))
    inputs = routing.get("inputs") or []
    ident = {e.get("file_id"): e for e in inputs}
    order = {e.get("file_id"): i for i, e in enumerate(inputs)}
    files: Dict[str, Dict[str, Any]] = {}
    for scan in sorted((Path(baseline_dir) / "middle_process").glob("raw_trials__*.json")):
        d = json.loads(scan.read_text(encoding="utf-8"))
        fid = str(d["file_id"])
        present = {int(t) for t in (baseline_payloads.get(fid) or {}).get("trial_index", [])}
        trials = sorted(d.get("trials") or [], key=lambda t: (float(t["onset_s"]), int(t["trial_index"])))
        for t in trials:
            if not t.get("hard") and int(t["trial_index"]) not in present:
                t["hard"] = "not_in_baseline_output"
        if trials:
            e = ident.get(fid) or {}
            files[fid] = {"subject_id": str(e.get("subject_id") or "01"),
                          "session_id": str(e.get("session_id") or "1"), "order": order.get(fid, 0),
                          "events_source": d.get("events_source"), "trials": trials}
    if not files:
        raise EvalSetError("no_trial_events", "no trial events in any recording — the search scores trials")
    warnings, rule = apply_parts(files, scenario)
    counts: Dict[str, Dict[str, Any]] = {}
    for p in PARTS:
        labels = [str(t["label"]) for f in files.values() for t in f["trials"] if t["part"] == p and not t["hard"]]
        counts[p] = {"n": len(labels), "per_class": dict(sorted(Counter(labels).items()))}
    all_classes = set().union(*(c["per_class"] for c in counts.values()))
    for p in PARTS:
        missing = sorted(all_classes - set(counts[p]["per_class"]))
        if missing and len(all_classes) <= 20 and task != "regression":
            warnings.append({"code": "class_missing", "message": f"{p} has no trials of {missing}"})
    if counts["test"]["n"] < MIN_SCORING_TRIALS:
        warnings.append({"code": "small_scoring_set", "message":
                         f"test has {counts['test']['n']} usable trials (< {MIN_SCORING_TRIALS}); "
                         "one trial moves the score by more than 5%"})
    doc = {"schema": 2, "scenario": scenario, "window_hull": [float(x) for x in window_hull],
           "split_rule": rule, "files": files, "counts": counts, "warnings": warnings}
    doc["sha256"] = _sha(doc)
    path = eval_set_path(work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


def load_eval_set(work_dir: Any) -> Dict[str, Any]:
    path = eval_set_path(work_dir)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise EvalSetError("eval_set_missing", f"{path} is missing — run optimize_pipeline_for_decoder first")
    if doc.get("sha256") != _sha(doc):
        raise EvalSetError("eval_set_changed", "the frozen scoring set was modified")
    return doc
