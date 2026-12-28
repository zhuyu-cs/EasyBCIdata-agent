"""Computable whitelist verifier for step-level ``expected_effect`` declarations.

Turns rationale claims (e.g. ``{"op": "notch", "metric": "psd_peak_drop_db",
"at_hz": 50, "at_least": 6}``) into testable post-execution checks.
Report-only: missed expectations are surfaced in QC and finalize outputs
without blocking execution.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np

from easybci_lib.tools.neural_processing.quality.metrics import (
    _multi_segment_welch_psd,
    compute_qc_metrics,
)

MetricEvaluator = Callable[
    [np.ndarray, np.ndarray, float, float, Dict[str, Any]], Optional[float]
]


def _ensure_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        return a.reshape(1, -1)
    if a.ndim == 3:
        return a.reshape(a.shape[0] * a.shape[1], a.shape[2])
    return a


def _eval_psd_peak_drop_db(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    spec: Dict[str, Any],
) -> Optional[float]:
    at_hz = spec.get("at_hz")
    if at_hz is None:
        return None
    target = float(at_hz)
    bw = min(float(spec.get("bandwidth_hz", 1.5)), max(0.02, 0.25 * target))

    def _peak_prominence(data: np.ndarray, fs: float) -> Optional[float]:
        if target >= 0.49 * fs:
            return None
        freqs, psd = _multi_segment_welch_psd(data, fs)
        if freqs.size < 8:
            return None
        peak_psd = float(np.max(psd))
        if peak_psd <= 0.0:
            return None
        eps = max(1e-35, 1e-12 * peak_psd)
        psd_db = 10.0 * np.log10(psd + eps)
        in_peak = (freqs >= target - bw) & (freqs <= target + bw)
        flank = (
            ((freqs >= target - 5.0 * bw) & (freqs < target - 1.5 * bw))
            | ((freqs > target + 1.5 * bw) & (freqs <= target + 5.0 * bw))
        )
        if not in_peak.any():
            return None
        peak_val = float(np.max(psd_db[in_peak]))
        base_val = float(np.median(psd_db[flank])) if flank.any() else float(np.median(psd_db))
        return peak_val - base_val

    pb = _peak_prominence(before, fs_before)
    pa = _peak_prominence(after, fs_after)
    if pb is None or pa is None:
        return None
    return pb - pa


def _eval_cross_channel_corr_delta(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    spec: Dict[str, Any],
) -> Optional[float]:
    _ = (fs_before, fs_after, spec)

    def _med_abs_corr(x: np.ndarray) -> Optional[float]:
        if x.shape[0] < 2 or x.shape[1] < 8:
            return None
        n_samp = min(x.shape[1], 20000)
        seg = np.where(np.isfinite(x[:, :n_samp]), x[:, :n_samp], 0.0)
        std = np.std(seg, axis=1)
        ok = std > 1e-30
        if ok.sum() < 2:
            return None
        c = np.abs(np.corrcoef(seg[ok]))
        iu = np.triu_indices(c.shape[0], k=1)
        vals = c[iu]
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals)) if vals.size else None

    cb = _med_abs_corr(before)
    ca = _med_abs_corr(after)
    if cb is None or ca is None:
        return None
    return ca - cb


def _eval_variance_retention(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    spec: Dict[str, Any],
) -> Optional[float]:
    _ = spec
    m = compute_qc_metrics(before, after, fs_before, fs_after)
    return float(m.variance_retention)


def _eval_artifact_residual_drop(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    spec: Dict[str, Any],
) -> Optional[float]:
    _ = spec
    m = compute_qc_metrics(before, after, fs_before, fs_after)
    before_ratio = (
        m.artifact_epochs_before / max(1, int(before.shape[1] // max(1, int(fs_before * 0.5))))
    )
    return float(before_ratio - m.artifact_residual_ratio)


EXPECTED_EFFECT_METRICS: Dict[str, MetricEvaluator] = {
    "psd_peak_drop_db": _eval_psd_peak_drop_db,
    "cross_channel_corr_delta": _eval_cross_channel_corr_delta,
    "variance_retention": _eval_variance_retention,
    "artifact_residual_drop": _eval_artifact_residual_drop,
}


def register_expected_effect_metric(name: str, evaluator: MetricEvaluator) -> None:
    """Register an additional computable expected_effect metric."""
    EXPECTED_EFFECT_METRICS[name] = evaluator


def verify_expected_effects(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    expected_effects: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check declared step-level expected effects against computable metrics."""
    b2 = _ensure_2d(before)
    a2 = _ensure_2d(after)
    checked: List[Dict[str, Any]] = []
    missed: List[Dict[str, Any]] = []
    unknown_metrics: List[str] = []

    for item in expected_effects or []:
        if not isinstance(item, dict):
            continue
        metric_name = str(item.get("metric") or "").strip()
        op_name = str(item.get("op") or "")
        if not metric_name:
            continue
        evaluator = EXPECTED_EFFECT_METRICS.get(metric_name)
        if evaluator is None:
            unknown_metrics.append(metric_name)
            entry = {
                "op": op_name,
                "metric": metric_name,
                "status": "unknown_metric",
                "met": False,
                "supported_metrics": sorted(EXPECTED_EFFECT_METRICS),
            }
            checked.append(entry)
            missed.append(entry)
            continue

        measured = evaluator(b2, a2, float(fs_before), float(fs_after), item)
        if measured is None:
            entry = {
                "op": op_name,
                "metric": metric_name,
                "status": "not_computable",
                "measured": None,
                "met": False,
            }
            checked.append(entry)
            missed.append(entry)
            continue

        met = True
        if item.get("at_least") is not None and measured < float(item["at_least"]):
            met = False
        if item.get("at_most") is not None and measured > float(item["at_most"]):
            met = False

        entry = {
            "op": op_name,
            "metric": metric_name,
            "measured": round(float(measured), 4),
            "at_least": item.get("at_least"),
            "at_most": item.get("at_most"),
            "at_hz": item.get("at_hz"),
            "met": met,
            "status": "met" if met else "missed",
        }
        checked.append(entry)
        if not met:
            missed.append(entry)

    return {
        "checked": checked,
        "expectation_missed": missed,
        "unknown_metrics": sorted(set(unknown_metrics)),
        "all_met": len(missed) == 0,
    }
