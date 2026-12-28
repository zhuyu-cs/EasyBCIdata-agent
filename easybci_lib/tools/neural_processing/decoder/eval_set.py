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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from easybci_lib.tools.neural_processing.decoder.eval_protocols import resolve_protocol

EVAL_SET = "eval_set.json"
# The latest share of every session's trials on the timeline (pooled / within_session), or of the
# subjects (cross_subject), is the test set; the rest trains.
TEST_FRACTION = 0.3
VAL_FRACTION = 0.2
LOCKED_TEST_FRACTION = 0.25
MIN_SCORING_TRIALS = 20
PARTS = ("train", "test")
LOCKED_PARTS = ("train", "val", "locked_test")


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


def _time_split_3way(
    rows: List[Tuple[Any, ...]],
) -> Tuple[List[Tuple[Any, ...]], List[Tuple[Any, ...]], List[Tuple[Any, ...]]]:
    """Chronological 3-way split: earliest train, middle val, latest locked_test."""
    usable = [r for r in rows if not r[5].get("hard")]
    n = len(usable)
    if n < 3:
        return usable, [], []
    n_locked = max(1, int(round(LOCKED_TEST_FRACTION * n)))
    n_val = max(1, int(round(VAL_FRACTION * n)))
    if n_locked + n_val >= n:
        n_locked = 1
        n_val = 1
    n_train = n - n_val - n_locked
    return usable[:n_train], usable[n_train : n_train + n_val], usable[n_train + n_val :]


def _time_layout(
    files: Dict[str, Dict[str, Any]],
    scenario: str,
    *,
    protocol: str = "pooled_2way",
) -> Tuple[Layout, List[Dict[str, str]], str]:
    """``pooled``: one model trained on every session's earlier trials, scored on all their latest
    trials. ``within_session``: one model per session (the group), a session without required parts is
    ``excluded``. Hard trials stay in their group as ``train`` and are never used."""
    spec = resolve_protocol(protocol)
    layout: Layout = {fid: [("train", scenario)] * len(f["trials"]) for fid, f in files.items()}
    warnings: List[Dict[str, str]] = []
    excluded = []
    for g, rows in _group_rows(files).items():
        unit = g if scenario == "within_session" else scenario
        for r in rows:
            layout[r[3]][r[4]] = ("train", unit)
        if spec.name == "locked_test":
            train, val, locked = _time_split_3way(rows)
            if scenario == "within_session" and not (train and val and locked):
                excluded.append(g)
                for r in rows:
                    layout[r[3]][r[4]] = ("excluded", unit)
                warnings.append({"code": "session_too_small", "message": f"session {g}: too few trials; not scored"})
                continue
            for r in val:
                layout[r[3]][r[4]] = ("val", unit)
            for r in locked:
                layout[r[3]][r[4]] = ("locked_test", unit)
        else:
            train, test = _time_split(rows)
            if scenario == "within_session" and not (train and test):
                excluded.append(g)
                for r in rows:
                    layout[r[3]][r[4]] = ("excluded", unit)
                warnings.append({"code": "session_too_small", "message": f"session {g}: too few trials; not scored"})
                continue
            for r in test:
                layout[r[3]][r[4]] = ("test", unit)

    if spec.name == "locked_test":
        p_val = round(100 * VAL_FRACTION)
        p_lock = round(100 * LOCKED_TEST_FRACTION)
        p_tr = 100 - p_val - p_lock
        if scenario == "within_session":
            rule = (f"within_session (locked_test): one model per session — earliest {p_tr}% train, "
                    f"middle {p_val}% val, latest {p_lock}% locked_test"
                    + (f"; not scored: {', '.join(excluded)}" if excluded else ""))
        else:
            rule = (f"pooled (locked_test): one model — earliest {p_tr}% train, "
                    f"middle {p_val}% val, latest {p_lock}% locked_test per session")
        return layout, warnings, rule

    pct = round(100 * TEST_FRACTION)
    if scenario == "within_session":
        rule = (f"within_session: one model per session — its earliest {100 - pct}% of trials train it, "
                f"its latest {pct}% are the test" + (f"; not scored: {', '.join(excluded)}" if excluded else ""))
    else:
        rule = (f"pooled: one model on all subjects and sessions — the earliest {100 - pct}% of every "
                f"session's trials train it, the latest {pct}% of every session are the test")
    return layout, warnings, rule


def assign_parts(
    files: Dict[str, Dict[str, Any]],
    scenario: str,
    *,
    protocol: str = "pooled_2way",
    subject_split_mode: Optional[str] = None,
    seed: int = 42,
) -> Tuple[Layout, List[Dict[str, str]], str]:
    """``(part, group)`` per trial (in each file's trial order), warnings, and the rule in words.

    ``group`` is what one model is trained and scored on: the session for ``within_session``, the
    whole dataset (named after the scenario) otherwise.
    """
    spec = resolve_protocol(protocol)
    if scenario in ("pooled", "within_session"):
        return _time_layout(files, scenario, protocol=spec.name)
    warnings: List[Dict[str, str]] = []
    split_mode = subject_split_mode or spec.default_subject_split

    if scenario == "cross_subject":
        subs = sorted({f["subject_id"] for f in files.values()}, key=_natural)
        if len(subs) < 2:
            raise EvalSetError("scenario_infeasible", "cross_subject needs at least 2 subjects")
        ordered = list(subs)
        if split_mode == "seeded":
            rng = np.random.default_rng(int(seed))
            ordered = [subs[int(i)] for i in rng.permutation(len(subs))]

        if spec.name == "locked_test":
            if len(ordered) >= 3:
                k_lock = max(1, int(round(LOCKED_TEST_FRACTION * len(ordered))))
                k_val = max(1, int(round(VAL_FRACTION * len(ordered))))
                if k_lock + k_val >= len(ordered):
                    k_lock, k_val = 1, 1
                lock_subs = set(ordered[:k_lock])
                val_subs = set(ordered[k_lock : k_lock + k_val])
                role = {
                    s: ("locked_test" if s in lock_subs else ("val" if s in val_subs else "train"))
                    for s in subs
                }
                part_of = {fid: role[f["subject_id"]] for fid, f in files.items()}
                layout = {fid: [(part_of[fid], scenario)] * len(files[fid]["trials"]) for fid in files}
                rule = f"cross_subject (locked_test, {split_mode}): " + "; ".join(
                    f"{p}: {', '.join(s for s in subs if role[s] == p)}" for p in LOCKED_PARTS
                )
                return layout, warnings, rule
            # 2 subjects: hold 1 subject out as locked_test and split the remaining subject chronologically into train/val.
            lock_sub = ordered[0]
            layout = {}
            for fid, f in files.items():
                if f["subject_id"] == lock_sub:
                    layout[fid] = [("locked_test", scenario)] * len(f["trials"])
                else:
                    n_tr = len(f["trials"])
                    n_val = max(1, int(round(VAL_FRACTION * n_tr))) if n_tr >= 2 else 0
                    layout[fid] = [("train", scenario)] * (n_tr - n_val) + [("val", scenario)] * n_val
            rule = f"cross_subject (locked_test, 2-subject fallback): locked_test={lock_sub}; remaining split train/val"
            return layout, warnings, rule

        k = max(1, int(round(TEST_FRACTION * len(ordered))))
        test_subs = set(ordered[:k]) if split_mode == "seeded" else set(ordered[-k:])
        role = {s: ("test" if s in test_subs else "train") for s in subs}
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
            if spec.name == "locked_test":
                for i, s in enumerate(ses):
                    if len(ses) >= 3:
                        ses_role[(sub, s)] = (
                            "locked_test" if i == len(ses) - 1 else ("val" if i == len(ses) - 2 else "train")
                        )
                    elif len(ses) == 2:
                        ses_role[(sub, s)] = "locked_test" if i == 1 else "train"
                    else:
                        ses_role[(sub, s)] = "train"
            else:
                for s in ses:
                    ses_role[(sub, s)] = "test" if len(ses) > 1 and s == ses[-1] else "train"
            if len(ses) == 1:
                warnings.append({"code": "single_session_subject_train_only",
                                 "message": f"subject {sub} has one session; used for training only"})
            rules.append(f"{sub}: " + ", ".join(f"{s}→{ses_role[(sub, s)]}" for s in ses))
        if spec.name == "locked_test" and "val" not in set(ses_role.values()):
            # 2-session subjects: carve val chronologically from train sessions so locked_test stays untouched.
            layout = {}
            for fid, f in files.items():
                r_ses = ses_role[(f["subject_id"], f["session_id"])]
                if r_ses == "locked_test":
                    layout[fid] = [("locked_test", scenario)] * len(f["trials"])
                else:
                    n_tr = len(f["trials"])
                    n_val = max(1, int(round(VAL_FRACTION * n_tr))) if n_tr >= 2 else 0
                    layout[fid] = [("train", scenario)] * (n_tr - n_val) + [("val", scenario)] * n_val
            return layout, warnings, "cross_session (locked_test): " + "; ".join(rules)
        part_of = {fid: ses_role[(f["subject_id"], f["session_id"])] for fid, f in files.items()}
        rule = ("cross_session (locked_test): " if spec.name == "locked_test" else "cross_session: ") + "; ".join(rules)
    else:
        raise EvalSetError("scenario_infeasible", f"unknown validation scenario {scenario!r}")
    layout: Layout = {fid: [(part_of[fid], scenario)] * len(files[fid]["trials"]) for fid in files}
    return layout, warnings, rule


def apply_parts(
    files: Dict[str, Dict[str, Any]],
    scenario: str,
    *,
    protocol: str = "pooled_2way",
    subject_split_mode: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], str]:
    """Write ``part`` and ``group`` into every trial; returns the warnings and the rule in words."""
    layout, warnings, rule = assign_parts(
        files, scenario, protocol=protocol, subject_split_mode=subject_split_mode, seed=seed
    )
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
                   baseline_payloads: Dict[str, Dict[str, Any]], task: str = "classification",
                   protocol: str = "pooled_2way", subject_split_mode: Optional[str] = None) -> Dict[str, Any]:
    spec = resolve_protocol(protocol)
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
    warnings, rule = apply_parts(files, scenario, protocol=spec.name, subject_split_mode=subject_split_mode)
    counts: Dict[str, Dict[str, Any]] = {}
    for p in spec.parts:
        labels = [str(t["label"]) for f in files.values() for t in f["trials"] if t["part"] == p and not t["hard"]]
        counts[p] = {"n": len(labels), "per_class": dict(sorted(Counter(labels).items()))}
    # Preserve 'test' alias in counts under locked_test so existing report renderers read cleanly.
    if spec.name == "locked_test" and "test" not in counts:
        counts["test"] = counts["val"]
    all_classes = set().union(*(c["per_class"] for c in counts.values()))
    for p in spec.parts:
        missing = sorted(all_classes - set(counts[p]["per_class"]))
        if missing and len(all_classes) <= 20 and task != "regression":
            warnings.append({"code": "class_missing", "message": f"{p} has no trials of {missing}"})
    scoring_part = spec.selection_part
    if counts[scoring_part]["n"] < MIN_SCORING_TRIALS:
        warnings.append({"code": "small_scoring_set", "message":
                         f"{scoring_part} has {counts[scoring_part]['n']} usable trials (< {MIN_SCORING_TRIALS}); "
                         "one trial moves the score by more than 5%"})
    doc = {"schema": 2, "protocol": spec.name, "scenario": scenario,
           "window_hull": [float(x) for x in window_hull],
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
