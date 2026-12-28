"""Cross-file hardware trigger / event forensics (non-destructive, auditable).

Detects four structural event anomalies without mutating source recordings:
1. ``spurious_isolated_code`` — rare outlier code whose removal restores the
   surrounding inter-stimulus interval (ISI) to the cohort median cadence.
2. ``bit_flip_code`` — rare integer code at binary Hamming distance 1 from a
   primary code whose pre/post ISIs stay on cadence (suggests remap, not drop).
3. ``duplicate_debounce_pulse`` — repeated pulse within ``debounce_s`` or a
   mid-interval repeat whose split segments sum to the normal cadence.
4. ``tail_truncation`` — final event lacks sufficient remaining recording time
   to extract a full epoch or complete stimulus duration.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


def _as_int_code(code: Any) -> Optional[int]:
    if isinstance(code, bool):
        return None
    if isinstance(code, (int, np.integer)):
        return int(code)
    s = str(code).strip()
    if s.isdigit():
        return int(s)
    return None


def _hamming_distance(a: int, b: int) -> int:
    if a < 0 or b < 0:
        return 999
    return (a ^ b).bit_count()


def _cadence_stats(all_isis: List[float]) -> Tuple[Optional[float], float]:
    pos = np.asarray([x for x in all_isis if np.isfinite(x) and x > 0], dtype=np.float64)
    if pos.size < 3:
        return None, 0.0
    med = float(np.median(pos))
    mad = float(1.4826 * np.median(np.abs(pos - med)))
    tol = max(3.0 * mad, 0.15 * med, 0.05)
    return med, tol


def analyze_triggers(
    file_events: Iterable[Dict[str, Any]],
    *,
    epoch_tmax_s: Optional[float] = None,
    debounce_s: float = 0.05,
    rare_frac: float = 0.02,
) -> Dict[str, Any]:
    """Analyze event tables across files and propose auditable repair actions.

    Each item in ``file_events`` provides:
    ``file_id``, ``data_path``, ``duration_s``, ``onsets_s`` (list[float]),
    ``codes`` (list[int | str]).
    """
    items = list(file_events)
    if not items:
        return {"issues": [], "primary_codes": [], "median_isi_s": None, "n_issues": 0}

    # Aggregate global code frequencies & file-presence counts across the cohort.
    code_counts: Counter[str] = Counter()
    code_files: Counter[str] = Counter()
    all_isis: List[float] = []
    total_events = 0

    normalized_items: List[Dict[str, Any]] = []
    for item in items:
        onsets = [float(t) for t in (item.get("onsets_s") or [])]
        codes = [str(c) for c in (item.get("codes") or [])]
        if len(onsets) != len(codes):
            n = min(len(onsets), len(codes))
            onsets, codes = onsets[:n], codes[:n]
        pairs = sorted(zip(onsets, codes), key=lambda p: p[0])
        s_onsets = [p[0] for p in pairs]
        s_codes = [p[1] for p in pairs]
        normalized_items.append({**item, "onsets_s": s_onsets, "codes": s_codes})
        total_events += len(s_codes)
        code_counts.update(s_codes)
        code_files.update(set(s_codes))
        if len(s_onsets) >= 2:
            diffs = np.diff(np.asarray(s_onsets, dtype=np.float64))
            all_isis.extend(float(d) for d in diffs if d > debounce_s)

    if total_events == 0:
        return {"issues": [], "primary_codes": [], "median_isi_s": None, "n_issues": 0}

    n_files = max(1, len(normalized_items))
    # Primary codes: appear with share >= rare_frac OR in at least half the files.
    primary_codes = sorted(
        c
        for c, cnt in code_counts.items()
        if (cnt / total_events) >= rare_frac or (n_files >= 3 and code_files[c] >= 0.5 * n_files)
    )
    primary_set = set(primary_codes)
    primary_ints = {c: v for c in primary_codes if (v := _as_int_code(c)) is not None}
    med_isi, isi_tol = _cadence_stats(all_isis)

    issues: List[Dict[str, Any]] = []
    for item in normalized_items:
        onsets = item["onsets_s"]
        codes = item["codes"]
        fid = str(item.get("file_id") or "")
        path = str(item.get("data_path") or "")
        dur = float(item.get("duration_s") or 0.0)
        if not onsets:
            continue

        # 1 & 2: Rare code inspection (spurious isolated vs bit-flip).
        for idx, (t, c) in enumerate(zip(onsets, codes)):
            if c in primary_set:
                continue
            prev_t = onsets[idx - 1] if idx > 0 else None
            next_t = onsets[idx + 1] if idx + 1 < len(onsets) else None
            dt_prev = (t - prev_t) if prev_t is not None else None
            dt_next = (next_t - t) if next_t is not None else None
            span = (next_t - prev_t) if (prev_t is not None and next_t is not None) else None

            # Check bit-flip first when integer code is Hamming distance 1 from a primary code
            # AND timing sits on normal cadence.
            c_int = _as_int_code(c)
            bit_flip_targets = (
                [
                    pc
                    for pc, pv in primary_ints.items()
                    if _hamming_distance(c_int, pv) == 1
                ]
                if c_int is not None
                else []
            )
            on_cadence = (
                med_isi is not None
                and (dt_prev is None or abs(dt_prev - med_isi) <= isi_tol)
                and (dt_next is None or abs(dt_next - med_isi) <= isi_tol)
            )
            if bit_flip_targets and (on_cadence or med_isi is None):
                # Prefer the highest-frequency primary neighbor.
                target = max(bit_flip_targets, key=lambda pc: code_counts[pc])
                issues.append(
                    {
                        "kind": "bit_flip_code",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": idx,
                        "onset_s": round(t, 4),
                        "raw_code": c,
                        "suggested_action": "remap",
                        "remap_to": target,
                        "hamming_distance": 1,
                    }
                )
                continue

            # Spurious isolated code: removing it restores surrounding span to median ISI.
            span_restores_cadence = (
                med_isi is not None
                and span is not None
                and abs(span - med_isi) <= isi_tol
            )
            if span_restores_cadence or (
                med_isi is not None
                and ((dt_prev is not None and dt_prev < 0.5 * med_isi) or (dt_next is not None and dt_next < 0.5 * med_isi))
            ):
                issues.append(
                    {
                        "kind": "spurious_isolated_code",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": idx,
                        "onset_s": round(t, 4),
                        "raw_code": c,
                        "suggested_action": "drop",
                        "neighbor_span_s": round(span, 4) if span is not None else None,
                        "median_isi_s": round(med_isi, 4) if med_isi is not None else None,
                    }
                )
            else:
                issues.append(
                    {
                        "kind": "unexpected_rare_code",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": idx,
                        "onset_s": round(t, 4),
                        "raw_code": c,
                        "suggested_action": "review",
                    }
                )

        # 3: Duplicate / debounce pulses (same code within debounce_s or split cadence).
        for idx in range(1, len(onsets)):
            dt = onsets[idx] - onsets[idx - 1]
            same_code = codes[idx] == codes[idx - 1]
            if dt < debounce_s and same_code:
                issues.append(
                    {
                        "kind": "duplicate_debounce_pulse",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": idx,
                        "onset_s": round(onsets[idx], 4),
                        "raw_code": codes[idx],
                        "dt_prev_s": round(dt, 5),
                        "suggested_action": "keep_first",
                    }
                )
            elif (
                same_code
                and med_isi is not None
                and idx + 1 < len(onsets)
                and dt < 0.65 * med_isi
                and abs((onsets[idx + 1] - onsets[idx - 1]) - med_isi) <= isi_tol
            ):
                issues.append(
                    {
                        "kind": "duplicate_debounce_pulse",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": idx,
                        "onset_s": round(onsets[idx], 4),
                        "raw_code": codes[idx],
                        "dt_prev_s": round(dt, 4),
                        "suggested_action": "keep_first",
                    }
                )

        # 4: Tail truncation after last event.
        target_tail = (
            float(epoch_tmax_s)
            if epoch_tmax_s is not None and epoch_tmax_s > 0
            else (0.5 * med_isi if med_isi is not None else None)
        )
        if dur > 0 and target_tail is not None:
            remaining = dur - onsets[-1]
            if remaining < target_tail:
                issues.append(
                    {
                        "kind": "tail_truncation",
                        "file_id": fid,
                        "data_path": path,
                        "event_index": len(onsets) - 1,
                        "onset_s": round(onsets[-1], 4),
                        "remaining_s": round(remaining, 4),
                        "required_tail_s": round(target_tail, 4),
                        "suggested_action": "flag_incomplete_last_trial",
                    }
                )

    return {
        "primary_codes": primary_codes,
        "median_isi_s": round(med_isi, 4) if med_isi is not None else None,
        "issues": issues,
        "n_issues": len(issues),
        "by_kind": dict(sorted(Counter(i["kind"] for i in issues).items())),
    }
