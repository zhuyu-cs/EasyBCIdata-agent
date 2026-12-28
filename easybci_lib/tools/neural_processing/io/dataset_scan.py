"""Dataset scan: one sampled pass over every input file, judged across the dataset.

Reads a few evenly spaced excerpts per file (MNE formats lazily; others through
``load_neural``), computes ``quality/dataset_qc`` metrics, writes the routing
entries with per-file bad channels, unroutes excluded files and persists
``middle_process/dataset_qc.json``. No LLM, no full inspection report — the
representative file still gets a full ``deep_inspect`` afterwards.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from easybci_lib.tools.neural_processing.governance.alignment_check import (
    compute_evoked_rms_ratio,
)
from easybci_lib.tools.neural_processing.governance.dedup_guard import (
    compute_waveform_fingerprint,
    detect_duplicates,
)
from easybci_lib.tools.neural_processing.governance.reference_detector import (
    detect_online_reference,
)
from easybci_lib.tools.neural_processing.governance.rules_registry import (
    run_governance_audit,
    save_governance_audit,
)
from easybci_lib.tools.neural_processing.io.inspection_report import compute_file_id
from easybci_lib.tools.neural_processing.io.routing_table import (
    RoutingConflictError,
    RoutingEntry,
    RoutingTable,
    load_routing_table,
    routing_table_path,
    save_routing_table,
    stem_safe,
)
from easybci_lib.tools.neural_processing.preprocess.eog_reference import resolve_eog_reference
from easybci_lib.tools.neural_processing.preprocess.ops.channel import nondata_reasons
from easybci_lib.tools.neural_processing.profile.identity_resolver import resolve_identity
from easybci_lib.tools.neural_processing.quality import dataset_qc

logger = logging.getLogger(__name__)

DATASET_QC_FILENAME = "dataset_qc.json"
_EXCLUDED_FILENAME = "excluded_inputs.json"
_MNE_SUFFIXES = (".fif", ".fif.gz", ".edf", ".bdf", ".gdf", ".vhdr", ".set", ".cnt",
                 ".mff", ".con", ".sqd", ".ds", ".cdt", ".dat")


def _windows(n_samples: int, sfreq: float, n: int, excerpt_s: float) -> List[tuple]:
    """``n`` evenly spaced ``[start, stop)`` windows; the whole file when short."""
    win = int(round(excerpt_s * sfreq))
    if n_samples <= n * win:
        return [(0, n_samples)]
    starts = np.linspace(0, n_samples - win, n).astype(int)
    return [(int(s), int(s) + win) for s in starts]


def _standard_names() -> set:
    try:
        import mne
        return {c.lower() for c in mne.channels.make_standard_montage("standard_1005").ch_names}
    except Exception:  # noqa: BLE001
        return set()


def read_excerpts(path: str, n: int = 6, excerpt_s: float = 30.0) -> Dict[str, Any]:
    """Excerpt data + header facts of one file (no full inspection)."""
    lower = str(path).lower()
    if lower.endswith(_MNE_SUFFIXES):
        try:
            import mne
            raw = mne.io.read_raw(path, preload=False, verbose="error")
            sfreq = float(raw.info["sfreq"])
            wins = _windows(raw.n_times, sfreq, n, excerpt_s)
            data = np.concatenate([raw.get_data(start=a, stop=b) for a, b in wins], axis=1)
            has_pos = [bool(np.isfinite(ch["loc"][:3]).all() and np.any(ch["loc"][:3] != 0))
                       for ch in raw.info["chs"]]
            meas_date = raw.info.get("meas_date")
            onsets_s = [float(x) for x in getattr(raw.annotations, "onset", [])]
            codes = [str(x) for x in getattr(raw.annotations, "description", [])]
            return {"data": data, "channels": list(raw.ch_names), "sfreq": sfreq,
                    "duration_s": raw.n_times / sfreq, "n_events": len(raw.annotations),
                    "meas_date": meas_date, "event_onsets_s": onsets_s, "event_codes": codes,
                    "ch_types": raw.get_channel_types(), "native_positions": has_pos,
                    "declared_bads": {c: "declared_by_recording" for c in raw.info["bads"]}}
        except Exception as exc:  # noqa: BLE001
            logger.info("lazy MNE read failed for %s (%s); full load", path, exc)
    from easybci_lib.tools.neural_processing.io.loader import load_neural

    full = load_neural(path, modality="auto")
    meta = full.get("meta") or {}
    sfreq = float(full.get("frequency") or 0.0)
    data = full["data"]
    ann = meta.get("annotations") or {}
    onsets_s = [float(x) for x in (ann.get("onset") or [])] if isinstance(ann, dict) else []
    codes = [str(x) for x in (ann.get("description") or [])] if isinstance(ann, dict) else []
    n_events = len(onsets_s)
    reasons = meta.get("bad_channel_reasons") or {}
    out = {"channels": list(full.get("channels") or []), "sfreq": sfreq,
           "n_events": n_events, "meas_date": meta.get("meas_date"),
           "event_onsets_s": onsets_s, "event_codes": codes,
           "ch_types": meta.get("ch_types"), "native_positions": [False] * len(full.get("channels") or []),
           "declared_bads": {str(c): str(reasons.get(c, "declared_by_recording"))
                             for c in meta.get("bad_channels") or []}}
    if isinstance(data, list) or getattr(data, "ndim", 0) != 2 or not sfreq:
        # Spike trains / unknown layout: no channel metrics, header facts only.
        out.update(data=None, duration_s=float(full.get("duration") or 0.0))
        return out
    n_samples = data.shape[1]
    wins = _windows(n_samples, sfreq, n, excerpt_s)
    out.update(data=np.concatenate([np.asarray(data[:, a:b]) for a, b in wins], axis=1),
               duration_s=n_samples / sfreq)
    return out


# Loader formats that are companions, tables or our own outputs — never a recording
# on their own; tables count only when a dataset has no real recording format.
_COMPANIONS = {".vmrk", ".fdt", ".pkl", ".pickle"}
_TABLES = {".csv", ".tsv", ".parquet", ".npz", ".npy"}
_SKIP_DIRS = {"derivatives", "stimuli", "code", "sourcedata"}  # BIDS non-raw folders
_SIDECAR_RE = re.compile(r"(event|marker|trigger|annotation|manifest|participants|"
                         r"channels|electrodes|scans|behav|log)", re.I)


def discover_recordings(root: str | Path) -> List[str]:
    """Recording files under ``root``: formats the loader reads, minus companions,
    processed copies, sidecar tables and our own work dirs."""
    from easybci_lib.tools.neural_processing.io.dataset_survey import is_derived_signal
    from easybci_lib.tools.neural_processing.io.loader import _FORMAT_MAP

    found = []
    for f in sorted(Path(root).rglob("*")):
        rel = f.relative_to(root).parts
        if any(p.startswith(".") or "preprocess_work_dir" in p or p.lower() in _SKIP_DIRS
               for p in rel[:-1]):
            continue
        ext = f.suffix.lower()
        if ext not in _FORMAT_MAP or ext in _COMPANIONS or is_derived_signal(f.name):
            continue
        if ext == ".slp" and not f.is_dir():
            continue
        if f.is_dir() and ext != ".slp":
            continue
        if ext == ".eeg" and f.with_suffix(".vhdr").exists():
            continue
        if ext in _TABLES and _SIDECAR_RE.search(f.stem):
            continue
        found.append(f)
    primary = [f for f in found if f.suffix.lower() not in _TABLES]
    return [str(f) for f in (primary or found)]


def _positions(scans: List[Dict[str, Any]]) -> Optional[str]:
    if scans and all(s.get("native_positions") for s in scans):
        return "native"
    std = _standard_names()
    names = {c.lower() for s in scans for c in s["channels"]}
    if std and names and names <= std:
        return "standard_names"
    return None


def _excluded_path(work_dir: Path) -> Path:
    return work_dir / "middle_process" / _EXCLUDED_FILENAME


def _record_exclusions(work_dir: Path, excluded: List[Dict[str, Any]]) -> None:
    """Unroute excluded files and append them to ``excluded_inputs.json``."""
    p = _excluded_path(work_dir)
    prior = []
    if p.is_file():
        try:
            prior = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            prior = []
    paths = {e["data_path"] for e in excluded}
    prior = [
        e for e in prior
        if not (e.get("reason") in ("dataset_qc", "duplicate_leakage_guard") or e.get("data_path") in paths)
    ]
    p.write_text(json.dumps(prior + excluded, indent=2, ensure_ascii=False), encoding="utf-8")
    table = load_routing_table(work_dir)
    if table is not None:
        table.inputs = [e for e in table.inputs if e.data_path not in paths]
        save_routing_table(work_dir, table)


def scan_dataset(paths: Iterable[str], work_dir: str | Path, *, modality: str,
                 analysis_goal: str, thresholds: Optional[Dict[str, float]] = None,
                 force_include: Iterable[str] = (), force_exclude: Iterable[str] = (),
                 extra_bad_channels: Optional[Dict[str, List[str]]] = None,
                 n_excerpts: int = 6, excerpt_s: float = 30.0) -> Dict[str, Any]:
    """Scan every file, judge the dataset, update routing and persist the result."""
    work_dir = Path(work_dir)
    (work_dir / "middle_process").mkdir(parents=True, exist_ok=True)
    records, scans, entries, failed = [], [], {}, []
    file_records_for_dedup, file_events, file_evoked_snrs = [], [], []
    for path in sorted({str(p) for p in paths}):
        try:
            s = read_excerpts(path, n=n_excerpts, excerpt_s=excerpt_s)
            ident = resolve_identity(Path(path))
        except Exception as exc:  # noqa: BLE001
            failed.append({"data_path": path, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        raw_1mb = compute_file_id(path)
        fid = raw_1mb
        if not fid or fid in entries:
            # Distinct routing key when first-1 MiB hash collides; dedup_guard
            # escalates collisions to full-file SHA256 and blocks true duplicates.
            fid = hashlib.md5(path.encode("utf-8")).hexdigest()[:8]
        data = s.pop("data", None)  # excerpts are dropped here: memory stays O(1) in files
        # Only data channels are judged and can enter the final set: the
        # pipeline drops the rest (drop_nondata_channels:data_only) first.
        keep = [i for i, why in enumerate(nondata_reasons(s["channels"], s.get("ch_types")))
                if not why]
        s["nondata_channels"] = [c for i, c in enumerate(s["channels"]) if i not in keep]
        s["channels"] = [s["channels"][i] for i in keep]
        s["native_positions"] = bool(keep) and all(s["native_positions"][i] for i in keep)
        if isinstance(s.get("ch_types"), list) and len(s["ch_types"]) > max(keep, default=-1):
            s["ch_types"] = [s["ch_types"][i] for i in keep]
        s["declared_bads"] = {c: r for c, r in s["declared_bads"].items() if c in s["channels"]}
        kept_arr = np.asarray(data)[keep] if data is not None and keep else None
        metrics = (dataset_qc.channel_metrics(kept_arr, s["sfreq"])
                   if kept_arr is not None else None)
        wf_fp = (compute_waveform_fingerprint(kept_arr, s["sfreq"])
                 if kept_arr is not None else None)
        evoked_snr = (
            compute_evoked_rms_ratio(kept_arr, s["sfreq"], s.get("event_onsets_s") or [])
            if kept_arr is not None and s.get("event_onsets_s")
            else None
        )
        del data, kept_arr
        file_records_for_dedup.append({
            "file_id": fid, "data_path": path, "sha256_1mb": raw_1mb or fid,
            "subject_id": ident.subject_id, "session_id": ident.session_id,
            "meas_date": s.get("meas_date"), "waveform_fingerprint": wf_fp,
        })
        if s.get("event_onsets_s"):
            file_events.append({
                "file_id": fid, "data_path": path, "duration_s": s["duration_s"],
                "onsets_s": s.get("event_onsets_s") or [],
                "codes": s.get("event_codes") or [],
            })
        if evoked_snr is not None:
            file_evoked_snrs.append({
                "file_id": fid, "data_path": path, "subject_id": ident.subject_id,
                "evoked_snr": evoked_snr,
            })
        records.append({"file_id": fid, "data_path": path, "subject_id": ident.subject_id,
                        "session_id": ident.session_id, "channels": s["channels"],
                        "sfreq": s["sfreq"], "duration_s": s["duration_s"],
                        "n_events": s["n_events"], "metrics": metrics,
                        "declared_bads": s["declared_bads"]})
        scans.append(s)
        entries[fid] = RoutingEntry(
            data_path=path, stem_safe=stem_safe(path), sha256_1mb=raw_1mb or fid, file_id=fid,
            subject_id=ident.subject_id, session_id=ident.session_id,
            identity_source=ident.source, identity_confidence=ident.confidence,
            inspection_report_path="")

    dedup = detect_duplicates(file_records_for_dedup, force_include=force_include)
    blocked_dup_paths = set(dedup.get("blocked_paths") or [])
    active_records = [r for r in records if r["data_path"] not in blocked_dup_paths]
    active_scans = [s for r, s in zip(records, scans) if r["data_path"] not in blocked_dup_paths]

    online_ref = detect_online_reference(active_records)
    online_ref_channels = online_ref.get("online_reference_candidates") or []

    eye: set = set()
    for s in active_scans:
        ref = resolve_eog_reference(s["channels"], s.get("ch_types"))
        eye.update(ref.get("names") or [])
    judgment = dataset_qc.judge_dataset(
        active_records, modality=modality, analysis_goal=analysis_goal, eye_channels=sorted(eye),
        positions=_positions(active_scans), thresholds=thresholds, force_include=force_include,
        force_exclude=force_exclude, extra_bad_channels=extra_bad_channels,
        online_reference_channels=online_ref_channels)

    audit = run_governance_audit(
        file_records=file_records_for_dedup,
        qc_records=active_records,
        file_events=file_events,
        file_evoked_snrs=file_evoked_snrs,
        analysis_goal=analysis_goal,
        force_include=force_include,
        dedup_result=dedup,
        online_ref_result=online_ref,
    )
    save_governance_audit(work_dir, audit)

    excluded = list(dedup.get("recommended_exclusions") or [])
    table = load_routing_table(work_dir) or RoutingTable()
    for f in judgment["files"]:
        entry = entries[f["file_id"]]
        if f["excluded"]:
            excluded.append({"data_path": entry.data_path, "reason": "dataset_qc",
                             "reasons": f["exclude_reasons"]})
            continue
        old = table.find_by_file_id(entry.file_id)
        if old is not None:  # keep deep_inspect's report path / events / memory estimate
            entry.inspection_report_path = old.inspection_report_path
            entry.events_path, entry.peak_mb = old.events_path, old.peak_mb
            entry.peak_native_mb = old.peak_native_mb
        entry.bad_channels = list(f["bad_channels"])
        entry.bad_channel_reasons = dict(f["bad_channel_reasons"])
        table.inputs = [e for e in table.inputs if e.file_id != entry.file_id] + [entry]
    triples = [(e.subject_id, e.session_id, e.stem_safe) for e in table.inputs]
    if len(set(triples)) != len(triples):
        raise RoutingConflictError(
            "two input files resolve to the same sub/ses/stem; give them distinct "
            "subject or session identities before scanning")
    save_routing_table(work_dir, table)
    _record_exclusions(work_dir, excluded)

    kept = [(f, r) for f, r in zip(judgment["files"], active_records) if not f["excluded"]]
    representative = None
    if kept:
        med = float(np.median([r["duration_s"] for _, r in kept]))
        f, r = min(kept, key=lambda fr: (len(fr[0]["bad_channels"]),
                                         abs(fr[1]["duration_s"] - med)))
        representative = entries[f["file_id"]].data_path
    payload = {
        "version": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "modality": modality, "analysis_goal": analysis_goal,
        "n_excerpts": n_excerpts, "excerpt_s": excerpt_s,
        "judgment": judgment, "representative": representative, "failed": failed,
        "governance_audit_summary": audit["summary"],
        "metrics": {r["file_id"]: ({k: np.round(v, 6).tolist() for k, v in r["metrics"].items()}
                                   if r["metrics"] else None) for r in active_records},
        "channels": {r["file_id"]: r["channels"] for r in active_records},
    }
    (work_dir / "middle_process" / DATASET_QC_FILENAME).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"judgment": judgment, "representative": representative, "failed": failed,
            "routing_path": str(routing_table_path(work_dir)),
            "governance_audit": audit["summary"]}


def load_dataset_qc(work_dir: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(work_dir) / "middle_process" / DATASET_QC_FILENAME
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def final_channels_for(work_dir: str | Path) -> Optional[List[str]]:
    """Dataset channel set: the confirmed marker wins, else the scan result."""
    marker = Path(work_dir) / "middle_process" / "proposal.confirmed"
    if marker.is_file():
        try:
            dq = json.loads(marker.read_text(encoding="utf-8")).get("dataset_quality")
            if isinstance(dq, dict):
                return dq.get("final_channels")
        except Exception:  # noqa: BLE001
            pass
    qc = load_dataset_qc(work_dir)
    if qc and qc.get("judgment", {}).get("n_kept", 0) >= 2:
        return qc["judgment"].get("final_channels")
    return None
