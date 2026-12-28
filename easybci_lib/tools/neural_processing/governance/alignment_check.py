"""Pre-planning event-to-neural alignment and stimulus completeness checks.

All statistics are label-blind (no class labels used for evoked RMS SNR) and
modality-agnostic (relative windows inferred from event cadence, Top-K channels
selected by data-driven response ratio rather than anatomical channel names).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def compute_evoked_rms_ratio(
    data: Optional[np.ndarray],
    sfreq: float,
    event_onsets_s: Iterable[float],
    *,
    pre_s: Optional[float] = None,
    post_s: Optional[float] = None,
    top_k: Optional[int] = None,
    min_events: int = 5,
) -> Optional[float]:
    """Compute label-blind Top-K channel post-onset / pre-onset evoked RMS ratio."""
    if data is None or sfreq <= 0:
        return None
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 16:
        return None

    onsets = sorted(float(t) for t in event_onsets_s if np.isfinite(t))
    if len(onsets) < min_events:
        return None

    dur_s = arr.shape[1] / float(sfreq)
    # Infer relative pre/post window from median ISI if caller did not specify.
    diffs = np.diff(np.asarray(onsets, dtype=np.float64))
    pos_diffs = diffs[diffs > 0]
    med_isi = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    if pre_s is None:
        pre_s = min(2.0, 0.5 * med_isi, max(0.05, 0.15 * med_isi, 4.0 / sfreq))
    if post_s is None:
        # Scales from fast electrophysiology (~0.45 s on 1 s ISI) up to slow
        # hemodynamic lags (~6-10 s on 15-25 s ISI) without hardcoded modality caps.
        post_s = min(10.0, 0.75 * med_isi, max(0.15, 0.45 * med_isi, 4.0 / sfreq))

    n_pre = max(2, int(round(pre_s * sfreq)))
    n_post = max(2, int(round(post_s * sfreq)))
    n_samples = arr.shape[1]

    epochs = []
    for t in onsets:
        if t < pre_s or (t + post_s) > dur_s:
            continue
        c = int(round(t * sfreq))
        if c - n_pre < 0 or c + n_post > n_samples:
            continue
        seg = arr[:, c - n_pre : c + n_post]
        if not np.isfinite(seg).all():
            continue
        base = np.mean(seg[:, :n_pre], axis=1, keepdims=True)
        epochs.append(seg - base)

    if len(epochs) < min_events:
        return None

    evoked = np.mean(np.stack(epochs, axis=0), axis=0)  # (n_ch, n_pre + n_post)
    # Unbiased baseline RMS (accounts for the 1 DOF removed by baseline mean subtraction)
    # so expected ratio under pure noise stays ~1.0 even at low sampling rates.
    pre_rms = np.sqrt(np.sum(evoked[:, :n_pre] ** 2, axis=1) / max(n_pre - 1, 1))
    post_rms = np.sqrt(np.mean(evoked[:, n_pre:] ** 2, axis=1))
    valid = pre_rms > 1e-30
    if not valid.any():
        return None
    ratios = post_rms[valid] / pre_rms[valid]
    k = top_k if top_k is not None else max(1, min(4, int(np.ceil(0.15 * ratios.size))))
    top_vals = np.sort(ratios)[-k:]
    return round(float(np.mean(top_vals)), 4)


def check_evoked_alignment(
    file_evoked_snrs: Iterable[Dict[str, Any]],
    *,
    min_snr: float = 2.0,
    z_thr: float = 2.0,
) -> Dict[str, Any]:
    """Flag files with anomalously weak time-locked neural response (warning only)."""
    items = [r for r in file_evoked_snrs if r.get("evoked_snr") is not None]
    if not items:
        return {"warnings": [], "median_evoked_snr": None, "n_evaluated": 0}

    vals = np.asarray([float(r["evoked_snr"]) for r in items], dtype=np.float64)
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    warnings: List[Dict[str, Any]] = []

    for r, v in zip(items, vals):
        z = (v - med) / mad if mad > 1e-9 else 0.0
        # Flag when below absolute floor (with cohort confirmation) OR clearly
        # a low-side relative outlier (< 50% of cohort median and robust z <= -z_thr).
        low_abs = (v < min_snr) and (
            (len(items) == 1)
            or (med >= min_snr * 1.25)
            or (z <= -z_thr)
        )
        low_rel = (len(items) >= 3) and (z <= -z_thr) and (v < 0.5 * med)
        low_outlier = low_abs or low_rel
        if low_outlier:
            warnings.append(
                {
                    "kind": "weak_evoked_alignment",
                    "file_id": r.get("file_id"),
                    "data_path": r.get("data_path"),
                    "subject_id": r.get("subject_id"),
                    "evoked_snr": round(float(v), 4),
                    "cohort_median_snr": round(med, 4),
                    "robust_z": round(float(z), 2),
                    "action": "warn_only",
                }
            )

    return {
        "warnings": warnings,
        "median_evoked_snr": round(med, 4),
        "n_evaluated": len(items),
    }


def check_stimulus_completeness(
    file_events: Iterable[Dict[str, Any]],
    *,
    analysis_goal: str,
    has_external_table: bool = False,
) -> Dict[str, Any]:
    """Surface single-code recordings lacking external stimulus tables under classification."""
    items = list(file_events)
    if analysis_goal != "classification" or has_external_table or not items:
        return {"warnings": [], "blocked_blind_classification": False}

    single_code_files: List[Dict[str, Any]] = []
    for item in items:
        codes = [str(c) for c in (item.get("codes") or [])]
        unique = sorted(set(codes))
        if len(codes) >= 2 and len(unique) <= 1:
            single_code_files.append(
                {
                    "file_id": item.get("file_id"),
                    "data_path": item.get("data_path"),
                    "n_events": len(codes),
                    "unique_codes": unique,
                }
            )

    if not single_code_files:
        return {"warnings": [], "blocked_blind_classification": False}

    all_single = len(single_code_files) == len(items)
    return {
        "warnings": [
            {
                "kind": "single_code_missing_stimulus_table",
                "n_affected_files": len(single_code_files),
                "n_total_files": len(items),
                "files": single_code_files[:10],
                "hint": (
                    "Recordings contain only a single trigger code and no external "
                    "stimulus/trial-label table was found. Provide an external trial "
                    "table or switch analysis_goal away from classification."
                ),
            }
        ],
        "blocked_blind_classification": all_single,
    }
