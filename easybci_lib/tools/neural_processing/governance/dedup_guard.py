"""Three-tier raw-data deduplication and cross-subject leakage firewall.

Tier 1: Exact byte duplicates (first-1 MiB hash collision escalates to streaming
        full-file SHA256; O(1) memory).
Tier 2: Header acquisition timestamp collisions across distinct files.
Tier 3: Near-duplicates (re-headered / truncated copies) via compact 100-point
        normalized low-frequency waveform fingerprint cosine similarity.
"""
from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

_CHUNK_BYTES = 1024 * 1024
_DEFAULT_EPOCH_YEARS = {1970, 1900, 1}


def _natural_key(s: Any) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def compute_full_sha256(path: str | Path) -> str:
    """Streaming full-file SHA256 (O(1) RAM)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_waveform_fingerprint(
    data: Optional[np.ndarray],
    sfreq: float,
    *,
    window_s: float = 10.0,
    n_points: int = 100,
) -> Optional[List[float]]:
    """Compact unit-norm 100-point cross-channel RMS envelope from a fixed relative slice.

    Modality-agnostic: depends only on relative sample count and sampling rate,
    never on channel names, physical units, or modality labels.
    """
    if data is None or sfreq <= 0 or n_points < 8:
        return None
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < n_points:
        return None

    win = min(arr.shape[1], max(n_points, int(round(window_s * sfreq))))
    seg = arr[:, :win]
    finite = np.isfinite(seg)
    if not finite.any():
        return None
    seg = np.where(finite, seg, 0.0)
    # Remove per-channel DC offset so re-referenced/offset shifts keep shape.
    seg = seg - np.mean(seg, axis=1, keepdims=True)
    # Cross-channel RMS envelope gives a compact 1-D signature insensitive to channel order.
    env = np.sqrt(np.mean(seg ** 2, axis=0) + 1e-30)
    edges = np.linspace(0, env.size, n_points + 1, dtype=int)
    binned = np.array(
        [float(np.mean(env[edges[i] : max(edges[i] + 1, edges[i + 1])])) for i in range(n_points)],
        dtype=np.float64,
    )
    binned = binned - np.mean(binned)
    norm = float(np.linalg.norm(binned))
    if norm <= 1e-12:
        return None
    vec = binned / norm
    return [round(float(v), 6) for v in vec]


def _parse_timestamp_epoch(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if val > 86400 else None
    if isinstance(val, datetime):
        if val.year in _DEFAULT_EPOCH_YEARS:
            return None
        return val.timestamp()
    if isinstance(val, str) and val.strip():
        try:
            dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            if dt.year in _DEFAULT_EPOCH_YEARS:
                return None
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _file_timestamp(rec: Dict[str, Any]) -> Optional[float]:
    ts = _parse_timestamp_epoch(rec.get("meas_date"))
    if ts is not None:
        return ts
    p = rec.get("data_path")
    if p:
        try:
            return float(os.path.getmtime(p))
        except OSError:
            return None
    return None


def _pick_primary(
    group: List[Dict[str, Any]],
    subject_medians: Dict[str, float],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Choose the primary owner of a duplicate group using subject-timeline cohesion."""

    def _score(rec: Dict[str, Any]) -> Tuple[int, float, List[Any]]:
        sub = str(rec.get("subject_id") or "")
        ts = _file_timestamp(rec)
        med = subject_medians.get(sub)
        if ts is not None and med is not None:
            return (0, abs(ts - med), _natural_key(rec.get("data_path", "")))
        return (1, 0.0, _natural_key(rec.get("data_path", "")))

    ordered = sorted(group, key=_score)
    return ordered[0], ordered[1:]


def detect_duplicates(
    file_records: Iterable[Dict[str, Any]],
    *,
    cosine_threshold: float = 0.98,
    force_include: Iterable[str] = (),
) -> Dict[str, Any]:
    """Detect exact, timestamp-colliding, and near-duplicate recordings.

    Each item in ``file_records`` should provide:
    ``data_path``, ``sha256_1mb``, ``subject_id``, ``session_id`` and optionally
    ``sha256_full``, ``meas_date``, ``waveform_fingerprint``, ``file_id``.
    """
    records = list(file_records)
    forced = {str(x) for x in (force_include or ())}

    # Subject median timestamps from all records (used for primary attribution).
    sub_times: Dict[str, List[float]] = {}
    for rec in records:
        ts = _file_timestamp(rec)
        if ts is not None:
            sub_times.setdefault(str(rec.get("subject_id") or ""), []).append(ts)
    subject_medians = {
        sub: float(np.median(vals)) for sub, vals in sub_times.items() if vals
    }

    # Tier 1: Exact byte duplicates (escalate sha256_1mb collisions to full SHA256).
    by_1mb: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("sha256_1mb") or "")
        if key:
            by_1mb.setdefault(key, []).append(rec)

    by_full: Dict[str, List[Dict[str, Any]]] = {}
    for key, bucket in by_1mb.items():
        if len(bucket) < 2:
            continue
        for rec in bucket:
            full = rec.get("sha256_full")
            if not full:
                p = rec.get("data_path")
                if p and Path(p).is_file():
                    try:
                        full = compute_full_sha256(p)
                    except OSError:
                        full = key
                else:
                    full = key
            rec["sha256_full"] = full
            by_full.setdefault(str(full), []).append(rec)

    duplicate_groups: List[Dict[str, Any]] = []
    recommended_exclusions: List[Dict[str, Any]] = []
    exact_dup_pairs: set[Tuple[str, str]] = set()
    blocked_paths: set[str] = set()

    for full_hash, group in sorted(by_full.items(), key=lambda kv: kv[0]):
        if len(group) < 2:
            continue
        primary, dups = _pick_primary(group, subject_medians)
        cross_subject = len({str(r.get("subject_id") or "") for r in group}) > 1
        dup_entries = []
        for d in dups:
            dp = str(d.get("data_path") or "")
            fid = str(d.get("file_id") or "")
            overridden = dp in forced or fid in forced
            p_str = str(primary.get("data_path") or "")
            exact_dup_pairs.add((p_str, dp) if p_str <= dp else (dp, p_str))
            dup_entries.append(
                {
                    "data_path": dp,
                    "subject_id": d.get("subject_id"),
                    "session_id": d.get("session_id"),
                    "overridden": overridden,
                }
            )
            if not overridden:
                blocked_paths.add(dp)
                recommended_exclusions.append(
                    {
                        "data_path": dp,
                        "subject_id": d.get("subject_id"),
                        "session_id": d.get("session_id"),
                        "reason": "duplicate_leakage_guard",
                        "primary_path": str(primary.get("data_path") or ""),
                        "sha256_full": full_hash,
                        "cross_subject": cross_subject,
                    }
                )
        duplicate_groups.append(
            {
                "sha256_full": full_hash,
                "cross_subject": cross_subject,
                "primary": {
                    "data_path": str(primary.get("data_path") or ""),
                    "subject_id": primary.get("subject_id"),
                    "session_id": primary.get("session_id"),
                },
                "duplicates": dup_entries,
            }
        )

    # Tier 2: Acquisition timestamp collisions (distinct non-exact-duplicate files).
    by_meas: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        ts = _parse_timestamp_epoch(rec.get("meas_date"))
        if ts is not None:
            by_meas.setdefault(f"{ts:.3f}", []).append(rec)

    timestamp_collisions: List[Dict[str, Any]] = []
    for ts_key, bucket in sorted(by_meas.items()):
        if len(bucket) < 2:
            continue
        unique_hashes = {r.get("sha256_full") or r.get("sha256_1mb") for r in bucket}
        if len(unique_hashes) <= 1:
            continue
        timestamp_collisions.append(
            {
                "timestamp_epoch": float(ts_key),
                "files": [
                    {
                        "data_path": str(r.get("data_path") or ""),
                        "subject_id": r.get("subject_id"),
                        "session_id": r.get("session_id"),
                    }
                    for r in bucket
                ],
            }
        )

    # Tier 3: Waveform near-duplicates (cosine > cosine_threshold).
    fp_recs = [
        (r, np.asarray(r["waveform_fingerprint"], dtype=np.float64))
        for r in records
        if isinstance(r.get("waveform_fingerprint"), list) and len(r["waveform_fingerprint"]) >= 8
    ]
    near_duplicates: List[Dict[str, Any]] = []
    if len(fp_recs) >= 2:
        # Group by fingerprint length so matrix multiply is safe.
        by_len: Dict[int, List[Tuple[Dict[str, Any], np.ndarray]]] = {}
        for rec, vec in fp_recs:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                by_len.setdefault(vec.size, []).append((rec, vec / norm))
        for _dim, items in by_len.items():
            if len(items) < 2:
                continue
            mat = np.stack([v for _, v in items], axis=0)
            sim = mat @ mat.T
            n_items = len(items)
            for i in range(n_items):
                for j in range(i + 1, n_items):
                    r_val = float(sim[i, j])
                    if r_val <= cosine_threshold:
                        continue
                    ri, rj = items[i][0], items[j][0]
                    pi, pj = str(ri.get("data_path") or ""), str(rj.get("data_path") or "")
                    pair_key = tuple(sorted((pi, pj)))
                    if pair_key in exact_dup_pairs:
                        continue
                    if (
                        ri.get("sha256_full")
                        and ri.get("sha256_full") == rj.get("sha256_full")
                    ):
                        continue
                    near_duplicates.append(
                        {
                            "file_a": pi,
                            "file_b": pj,
                            "subject_a": ri.get("subject_id"),
                            "subject_b": rj.get("subject_id"),
                            "cross_subject": ri.get("subject_id") != rj.get("subject_id"),
                            "cosine_similarity": round(r_val, 5),
                            "kind": "near_duplicate",
                        }
                    )

    return {
        "duplicate_groups": duplicate_groups,
        "recommended_exclusions": recommended_exclusions,
        "blocked_paths": sorted(blocked_paths),
        "timestamp_collisions": timestamp_collisions,
        "near_duplicates": near_duplicates,
        "n_duplicate_groups": len(duplicate_groups),
        "n_blocked_duplicates": len(blocked_paths),
        "n_near_duplicates": len(near_duplicates),
    }
