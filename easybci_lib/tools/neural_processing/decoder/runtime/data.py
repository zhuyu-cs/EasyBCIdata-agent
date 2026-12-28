"""Train / test arrays of one candidate, read from its AI_ready output.

Training uses the trials this candidate kept (its rejection only acts on the
training split); the test uses the frozen scoring set whatever the candidate
decided. A scoring trial the candidate did not produce makes the
candidate invalid — scores of different candidates must cover the same trials.
"""
from __future__ import annotations

# --- dv_data: begin ---
import math
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PARTS = ("train", "test")


class CandidateDataError(ValueError):
    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details


@dataclass
class Part:
    X: np.ndarray
    y: np.ndarray
    ids: List[Tuple[str, int]]
    sfreq: float
    channels: List[str]
    rank: Optional[int]


def load_payloads(cand_dir: Any) -> Dict[str, Dict[str, Any]]:
    """``file_id`` → AI_ready payload written with ``EASYBCI_EMIT_ALL_TRIALS=1``."""
    out: Dict[str, Dict[str, Any]] = {}
    for pkl in sorted((Path(cand_dir) / "preprocessed_output" / "AI_ready").rglob("*_epochs.pkl")):
        with open(pkl, "rb") as f:
            p = pickle.load(f)
        if not p.get("file_id") or "kept" not in p:
            raise CandidateDataError("not_search_output", f"{pkl.name} has no file_id / kept mask")
        out[str(p["file_id"])] = p
    return out


def part_ids(eval_set: Dict[str, Any], part: str) -> Dict[str, List[int]]:
    """Usable (not hard-excluded) trial indices of one split, per file, sorted by file id."""
    out: Dict[str, List[int]] = {}
    for fid in sorted(eval_set["files"]):
        ids = [int(t["trial_index"]) for t in eval_set["files"][fid]["trials"]
               if t.get("part") == part and not t.get("hard")]
        if ids:
            out[fid] = ids
    return out


STOP_FRACTION = 0.2


def _natural_key(s: Any) -> List[Any]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(s))]


def _select(eval_set: Dict[str, Any], keep) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for fid in sorted(eval_set["files"]):
        ids = [int(t["trial_index"]) for t in eval_set["files"][fid]["trials"] if not t.get("hard") and keep(t)]
        if ids:
            out[fid] = ids
    return out


def _stop_ids(eval_set: Dict[str, Any], train: Dict[str, List[int]], task: str) -> Dict[str, List[int]]:
    """Early-stopping trials for a deep decoder: per class, the latest ``STOP_FRACTION`` of ``train``."""
    rows = []
    for fid, tids in train.items():
        f = eval_set["files"][fid]
        by = {int(t["trial_index"]): t for t in f["trials"]}
        rows += [(f.get("order", 0), float(by[t]["onset_s"]), t, fid,
                  "" if task == "regression" else str(by[t]["label"])) for t in tids]
    strata: Dict[str, List[Any]] = {}
    for r in sorted(rows):
        strata.setdefault(r[4], []).append(r)
    out: Dict[str, List[int]] = {}
    for v in strata.values():
        n = int(round(STOP_FRACTION * len(v))) if len(v) >= 3 else 0
        for r in v[len(v) - n:] if n else []:
            out.setdefault(r[3], []).append(r[2])
    return {fid: sorted(v) for fid, v in sorted(out.items())}


def split_plan(
    eval_set: Dict[str, Any],
    *,
    task: str = "classification",
    score_part: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """One model per group, in group order: ``train`` / ``score`` / ``stop`` ids per file.

    Under ``locked_test`` protocol, defaults ``score_part`` to ``"val"`` so
    candidate search physically cannot touch ``"locked_test"`` unless the caller
    explicitly unlocks ``score_part="locked_test"`` at finalize time.
    """
    target_part = score_part or ("val" if eval_set.get("protocol") == "locked_test" else "test")
    groups = sorted({t.get("group") or "" for f in eval_set["files"].values() for t in f["trials"]},
                    key=_natural_key)
    out = []
    for g in groups:
        train = _select(eval_set, lambda t, g=g: (t.get("group") or "") == g and t.get("part") == "train")
        score = _select(eval_set, lambda t, g=g, p=target_part: (t.get("group") or "") == g and t.get("part") == p)
        if train and score:
            out.append({"group": g, "train": train, "score": score, "score_part": target_part,
                        "stop": _stop_ids(eval_set, train, task)})
    return out


def _without(ids: Dict[str, List[int]], drop: Dict[str, List[int]]) -> Dict[str, List[int]]:
    out = {fid: [t for t in tids if t not in set(drop.get(fid) or [])] for fid, tids in ids.items()}
    return {fid: v for fid, v in out.items() if v}


def fit_plan(payloads: Dict[str, Dict[str, Any]], eval_set: Dict[str, Any], plan: List[Dict[str, Any]], *,
             task: str, fit, early_stop: bool = False, train_fraction: float = 1.0) -> Dict[str, Any]:
    """Fit and predict every entry of ``plan``; ``fit(train, score, stop)`` returns predictions for ``score``.

    ``stop`` is the early-stopping Part (``early_stop``) or None. Returns the concatenated ``ids`` /
    ``y`` / ``pred`` in plan order and one ``{group, y, pred, n_train}`` per entry.
    """
    ids: List[Tuple[str, int]] = []
    ys: List[Any] = []
    preds: List[Any] = []
    parts: List[Dict[str, Any]] = []
    pools, kept = 0, 0
    for e in plan:
        tr_ids = _without(e["train"], e["stop"]) if early_stop and e["stop"] else e["train"]
        train, tinfo = assemble(payloads, eval_set, "train", task=task, ids=tr_ids, train_fraction=train_fraction)
        sc_part = str(e.get("score_part") or "test")
        score, _ = assemble(payloads, eval_set, sc_part, task=task, ids=e["score"])
        stop = None
        if early_stop and e["stop"]:
            stop, _ = assemble(payloads, eval_set, "stop", task=task, ids=e["stop"])
        pred = list(fit(train, score, stop))
        if len(pred) != len(score.ids):
            raise CandidateDataError("prediction_count",
                                     f"{len(pred)} predictions for {len(score.ids)} trials")
        ids += score.ids
        ys += score.y.tolist()
        preds += pred
        pools += tinfo["n_pool"]
        kept += tinfo["n"]
        parts.append({"group": e["group"], "y": score.y.tolist(), "pred": pred, "n_train": tinfo["n"]})
    if not parts:
        raise CandidateDataError("empty_split", "no group has both training and test trials")
    return {"ids": ids, "y": _labels(ys, task), "pred": preds, "parts": parts,
            "n_train": int(round(kept / len(parts))), "n": len(ids),
            "retention": kept / pools if pools else None}


def _labels(values: List[Any], task: str) -> np.ndarray:
    if task != "regression":
        return np.asarray([str(v) for v in values])
    try:
        return np.asarray([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        raise CandidateDataError(
            "non_numeric_regression_labels",
            "regression needs numeric trial labels (put the target value in the events' trial_type)")


def _thin(tids: List[int], fraction: float) -> List[int]:
    """``ceil(fraction · n)`` trials evenly spaced over ``tids`` (first and last kept)."""
    if len(tids) < 2:
        return list(tids)
    k = max(1, math.ceil(fraction * len(tids)))
    idx = sorted({int(round(i)) for i in np.linspace(0, len(tids) - 1, k)})
    return [tids[i] for i in idx]


def assemble(payloads: Dict[str, Dict[str, Any]], eval_set: Dict[str, Any], part: str, *,
             task: str, train_fraction: float = 1.0,
             ids: Optional[Dict[str, List[int]]] = None) -> Tuple[Part, Dict[str, Any]]:
    """Arrays of one split; ``ids`` ({file_id: [trial_index]}) overrides the split's own trials.

    ``part == "train"`` applies the candidate's own trial rejection; any other part scores every
    listed trial whatever the candidate decided.
    """
    wanted = dict(ids) if ids is not None else part_ids(eval_set, part)
    files = list(wanted)
    if part == "train" and train_fraction < 1.0:
        # evenly spaced within every file: each session / subject and class stays in the cheap run
        # (cutting whole files trained on one session and tested on all of them)
        wanted = {f: _thin(wanted[f], train_fraction) for f in files}
    Xs, ys, ids_out, ranks, missing = [], [], [], [], []
    channels: Optional[List[str]] = None
    sfreq: Optional[float] = None
    n_pool = 0
    for fid in files:
        tids = wanted[fid]
        n_pool += len(tids)
        p = payloads.get(fid)
        if p is None:
            if part != "train":
                missing += [(fid, t) for t in tids]
            continue
        if channels is None:
            channels, sfreq = list(p["channels"]), float(p["frequency"])
        elif list(p["channels"]) != channels:
            raise CandidateDataError("channel_mismatch", f"{fid} has a different channel set; plan "
                                     "equalize_channels so every file ends with the same channels")
        elif float(p["frequency"]) != sfreq:
            raise CandidateDataError("sfreq_mismatch", f"{fid} is at {p['frequency']} Hz, others at {sfreq} Hz")
        pos = {int(t): i for i, t in enumerate(np.asarray(p["trial_index"]).tolist())}
        kept = np.asarray(p["kept"], dtype=bool)
        sel = []
        for t in tids:
            i = pos.get(int(t))
            if i is None:
                if part != "train":
                    missing.append((fid, int(t)))
            elif part != "train" or kept[i]:
                sel.append(i)
        if sel:
            Xs.append(np.asarray(p["epochs"])[sel])
            ys.extend(np.asarray(p["labels"])[sel].tolist())
            ids_out += [(fid, int(np.asarray(p["trial_index"])[i])) for i in sel]
        if part == "train" and isinstance(p.get("rank"), (int, np.integer)):
            ranks.append(int(p["rank"]))
    if missing:
        raise CandidateDataError("scoring_set_incomplete",
                                 f"{len(missing)} {part} trial(s) of the frozen scoring set are missing",
                                 n_missing=len(missing), missing=missing[:20])
    if not ids_out or sfreq is None:
        raise CandidateDataError("empty_split", f"no usable {part} trials")
    n_t = min(x.shape[2] for x in Xs)
    X = np.concatenate([x[:, :, :n_t] for x in Xs]).astype(np.float32)
    info = {"n": len(ids_out), "n_pool": n_pool, "retention": len(ids_out) / n_pool if n_pool else None}
    return Part(X, _labels(ys, task), ids_out, float(sfreq), channels or [],
                min(ranks) if ranks else None), info
# --- dv_data: end ---
