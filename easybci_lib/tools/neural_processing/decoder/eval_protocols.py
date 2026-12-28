"""Evaluation protocols and paired statistical significance gates for decoder search.

Single source of truth for leakage-free protocol selection:
- ``pooled_2way``: train / test split (fast interactive default, backward compatible).
- ``locked_test``: strict three-way train / val / locked_test split where search
  and model selection read only train + val, adoption requires a paired statistical
  significance test, and locked_test is unlocked exactly once at finalize() to
  report both final score and selection optimism (val_gain - test_gain).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class EvalProtocolSpec:
    name: str
    parts: tuple[str, ...]
    selection_part: str
    final_part: Optional[str]
    require_significance: bool
    default_subject_split: str  # "tail" | "seeded"
    description: str


EVAL_PROTOCOLS: Dict[str, EvalProtocolSpec] = {
    "pooled_2way": EvalProtocolSpec(
        name="pooled_2way",
        parts=("train", "test"),
        selection_part="test",
        final_part=None,
        require_significance=False,
        default_subject_split="tail",
        description="Two-way chronological train/test split.",
    ),
    "locked_test": EvalProtocolSpec(
        name="locked_test",
        parts=("train", "val", "locked_test"),
        selection_part="val",
        final_part="locked_test",
        require_significance=True,
        default_subject_split="seeded",
        description=(
            "Zero-leakage three-way train/val/locked_test split: search selects on val "
            "with a paired significance gate, and unlocks locked_test once at finalize()."
        ),
    ),
}


def resolve_protocol(name: Optional[str] = None) -> EvalProtocolSpec:
    key = (name or "pooled_2way").strip().lower()
    if key not in EVAL_PROTOCOLS:
        raise ValueError(
            f"unknown evaluation protocol {name!r}; supported: {sorted(EVAL_PROTOCOLS)}"
        )
    return EVAL_PROTOCOLS[key]


def paired_significance_gate(
    base_preds: Sequence[Any],
    best_preds: Sequence[Any],
    y_true: Sequence[Any],
    *,
    task: str = "classification",
    per_group_base: Optional[Dict[str, float]] = None,
    per_group_best: Optional[Dict[str, float]] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """One-sided paired significance test (H1: best > base).

    Uses paired Wilcoxon signed-rank test when >= 5 shared groups (subjects or
    sessions) are available; otherwise uses paired trial bootstrap (stratified by
    class for classification) with a fixed seed.
    """
    y = np.asarray(y_true)
    pb = np.asarray(base_preds)
    pw = np.asarray(best_preds)
    if y.size == 0 or pb.size != y.size or pw.size != y.size:
        return {
            "significant": False,
            "method": "none",
            "p_value": 1.0,
            "ci_95": [0.0, 0.0],
            "delta": 0.0,
            "reason": "retained_baseline_due_to_insignificant_gain",
        }

    from easybci_lib.tools.neural_processing.decoder.runtime.metrics import (
        score as score_fn,
    )

    obs_base = float(score_fn(task, y, pb))
    obs_best = float(score_fn(task, y, pw))
    obs_delta = obs_best - obs_base
    if obs_delta <= 1e-9:
        return {
            "significant": False,
            "method": "none",
            "p_value": 1.0,
            "ci_95": [round(obs_delta, 5), round(obs_delta, 5)],
            "delta": round(obs_delta, 5),
            "reason": "retained_baseline_due_to_insignificant_gain",
        }

    # Prefer group-level paired Wilcoxon when >= 5 shared groups exist.
    if per_group_base and per_group_best:
        shared = sorted(set(per_group_base) & set(per_group_best))
        if len(shared) >= 5:
            diffs = np.asarray(
                [float(per_group_best[g]) - float(per_group_base[g]) for g in shared],
                dtype=np.float64,
            )
            nonzero = diffs[np.abs(diffs) > 1e-12]
            if nonzero.size >= 5:
                try:
                    from scipy.stats import wilcoxon

                    res = wilcoxon(nonzero, alternative="greater")
                    p_val = float(res.pvalue)
                except Exception:
                    p_val = 1.0
                rng = np.random.default_rng(seed)
                b_means = np.asarray(
                    [float(np.mean(rng.choice(diffs, size=diffs.size, replace=True))) for _ in range(n_boot)]
                )
                lo, hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
                sig = (p_val < alpha) and (lo > 0.0)
                return {
                    "significant": bool(sig),
                    "method": "paired_wilcoxon",
                    "n_groups": len(shared),
                    "p_value": round(p_val, 5),
                    "ci_95": [round(lo, 5), round(hi, 5)],
                    "delta": round(obs_delta, 5),
                    "reason": "significant_gain" if sig else "retained_baseline_due_to_insignificant_gain",
                }

    # Trial-level paired bootstrap (stratified by class for classification).
    rng = np.random.default_rng(seed)
    n = y.size
    if task != "regression":
        classes = np.unique(y)
        class_indices = [np.flatnonzero(y == c) for c in classes]
    else:
        class_indices = []

    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        if class_indices:
            idx = np.concatenate(
                [rng.choice(ci, size=ci.size, replace=True) for ci in class_indices]
            )
        else:
            idx = rng.integers(0, n, size=n)
        deltas[i] = float(score_fn(task, y[idx], pw[idx])) - float(score_fn(task, y[idx], pb[idx]))

    p_val = float((1 + np.sum(deltas <= 0.0)) / (1 + n_boot))
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    sig = (p_val < alpha) or (lo > 0.0)
    # Require both positive observed gain and statistical support (one-sided p < alpha).
    sig = bool(p_val < alpha and lo >= 0.0)
    return {
        "significant": sig,
        "method": "paired_trial_bootstrap",
        "n_trials": int(n),
        "p_value": round(p_val, 5),
        "ci_95": [round(lo, 5), round(hi, 5)],
        "delta": round(obs_delta, 5),
        "reason": "significant_gain" if sig else "retained_baseline_due_to_insignificant_gain",
    }
