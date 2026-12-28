"""One primary metric per task — the only score the search ranks by (``METRIC``)."""
from __future__ import annotations

# --- dv_metrics: begin ---
import numpy as np
from numpy.typing import ArrayLike

_SKLEARN_METRICS_CACHE = None


def _sklearn_metrics():
    global _SKLEARN_METRICS_CACHE
    if _SKLEARN_METRICS_CACHE is None:
        try:
            from sklearn.metrics import balanced_accuracy_score as _bacc, r2_score as _r2
            _SKLEARN_METRICS_CACHE = (_bacc, _r2)
        except Exception:  # noqa: BLE001 — scikit-learn is in the neural extra
            _SKLEARN_METRICS_CACHE = (None, None)
    return _SKLEARN_METRICS_CACHE


# Plain accuracy matches how results are compared so far; balanced accuracy is still computed
# (secondary_scores) and becomes the primary metric by setting "balanced_accuracy" here.
METRIC = {"classification": "accuracy", "regression": "r2"}


def score(task: str, y_true: ArrayLike, y_pred: ArrayLike) -> float:
    _bacc, _r2 = _sklearn_metrics()
    if _bacc is None or _r2 is None:
        raise RuntimeError("scikit-learn is required (pip install 'easybcidata-agent[neural]')")
    if task == "regression":
        return float(_r2(np.asarray(y_true, float), np.asarray(y_pred, float)))
    yt, yp = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    if METRIC["classification"] == "balanced_accuracy":
        return float(_bacc(yt, yp))
    return float(np.mean(yt == yp)) if yt.size else float("nan")


def chance_level(task: str, y_true: ArrayLike) -> float:
    """What the primary metric gives without any signal: R² 0; balanced accuracy 1 / classes;
    accuracy the share of the largest class (always guessing it)."""
    if task == "regression":
        return 0.0
    _c, counts = np.unique(np.asarray(y_true).astype(str), return_counts=True)
    if not counts.size:
        return float("nan")
    if METRIC["classification"] == "balanced_accuracy":
        return 1.0 / len(counts)
    return float(counts.max() / counts.sum())


def secondary_scores(task: str, y_true: ArrayLike, y_pred: ArrayLike) -> dict:
    """Context for the primary metric: accuracy and balanced accuracy, what always guessing the majority
    class scores, the chance level of the primary metric, and the share of the most predicted class
    (1.0 = the decoder predicts one class only). Regression: the spread of the predictions."""
    _bacc, _ = _sklearn_metrics()
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if task == "regression":
        return {"prediction_std": float(np.std(yp.astype(float))) if yp.size else None, "chance_level": 0.0}
    yt, yp = yt.astype(str), yp.astype(str)
    classes, counts = np.unique(yt, return_counts=True)
    _pc, pcounts = np.unique(yp, return_counts=True) if yp.size else (None, np.asarray([0]))
    return {"accuracy": float(np.mean(yt == yp)) if yt.size else None,
            "balanced_accuracy": float(_bacc(yt, yp)) if yt.size and _bacc is not None else None,
            "majority_accuracy": float(counts.max() / counts.sum()) if counts.size else None,
            "chance_level": chance_level(task, yt) if len(classes) else None,
            "top_prediction_share": float(pcounts.max() / max(yp.size, 1))}
# --- dv_metrics: end ---
