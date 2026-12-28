"""Distinguish stable online reference electrodes from sporadic dead channels.

Pure cross-file statistical rule (zero hardcoded channel names or modality
literals): a channel that is consistently flat/zero-variance (and not globally
NaN) across >= ``flat_file_frac`` of recordings in a multi-file cohort is
flagged as an ``online_reference_candidate`` rather than counting against each
subject's bad-channel exclusion budget.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List


def detect_online_reference(
    records: Iterable[Dict[str, Any]],
    *,
    flat_file_frac: float = 0.70,
    flat_thr: float = 0.50,
    nan_max: float = 0.50,
    min_files: int = 2,
) -> Dict[str, Any]:
    """Identify channels consistently flat across the dataset as online reference candidates."""
    recs = [r for r in records if r.get("metrics") is not None and r.get("channels")]
    if len(recs) < min_files:
        return {
            "online_reference_candidates": [],
            "flat_file_rates": {},
            "n_files_evaluated": len(recs),
        }

    present_counts: Dict[str, int] = {}
    flat_counts: Dict[str, int] = {}

    for rec in recs:
        m = rec["metrics"]
        chans = rec["channels"]
        flat_arr = m.get("flat_frac")
        nan_arr = m.get("nan_frac")
        log_var = m.get("log_var")
        if flat_arr is None or nan_arr is None or log_var is None:
            continue
        # Recording-relative variance floor (6 orders of magnitude below active median)
        # so femtotesla MEG (var ~ 1e-26, log10 = -26) is never misclassified as flat.
        finite_lv = [
            float(log_var[i])
            for i in range(len(chans))
            if float(nan_arr[i]) <= nan_max and float(flat_arr[i]) <= flat_thr
        ]
        if finite_lv:
            sorted_lv = sorted(finite_lv)
            med_lv = sorted_lv[len(sorted_lv) // 2]
            rel_lv_floor = med_lv - 6.0
        else:
            rel_lv_floor = float("-inf")
        for idx, ch in enumerate(chans):
            present_counts[ch] = present_counts.get(ch, 0) + 1
            is_nan = float(nan_arr[idx]) > nan_max
            is_flat = (float(flat_arr[idx]) > flat_thr) or (float(log_var[idx]) <= rel_lv_floor)
            if is_flat and not is_nan:
                flat_counts[ch] = flat_counts.get(ch, 0) + 1

    rates: Dict[str, float] = {}
    candidates: List[str] = []
    for ch, n_present in sorted(present_counts.items()):
        if n_present < min_files:
            continue
        rate = flat_counts.get(ch, 0) / n_present
        if rate > 0:
            rates[ch] = round(rate, 4)
        if rate >= flat_file_frac:
            candidates.append(ch)

    return {
        "online_reference_candidates": candidates,
        "flat_file_rates": rates,
        "n_files_evaluated": len(recs),
        "threshold_file_frac": flat_file_frac,
    }
