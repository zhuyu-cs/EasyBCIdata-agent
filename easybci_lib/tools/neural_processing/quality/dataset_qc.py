"""Dataset-level channel / subject quality: metrics per file, judged across the dataset.

Pure functions — no file I/O. ``io/dataset_scan.py`` reads the excerpts and
persists the result; plan handlers render it; the generated pipeline applies
the per-file bad channels and the final channel set.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np

DEFAULTS: Dict[str, float] = {
    "z_thr": 5.0,             # robust |z| for a statistical bad channel
    "nan_max": 0.5,           # hard rule: NaN fraction
    "flat_max": 0.5,          # hard rule: flat fraction
    "dataset_bad_frac": 0.5,  # bad in more than this share of kept files → dropped everywhere
    "subject_bad_frac": 0.3,  # a file is excluded above this bad-channel share
    "min_duration_s": 60.0,
}
_INVASIVE = {"ecog", "seeg", "ieeg", "spike", "lfp", "dbs"}
_EVENT_GOALS = {"classification"}
# metric → which side of the distribution is bad
_SIDES = {"log_var": "both", "corr": "low", "line_ratio": "high", "hf_ratio": "high"}
# Minimum distance from the median, so a tiny MAD (few files, clean data) cannot
# turn estimation noise into an outlier: 3x variance or power share (log10),
# 0.2 correlation.
_MIN_EFFECT = {"log_var": 0.5, "corr": 0.2, "line_ratio": 0.5, "hf_ratio": 0.5}


def channel_metrics(data: np.ndarray, sfreq: float) -> Dict[str, np.ndarray]:
    """Per-channel metrics of one (n_channels, n_samples) excerpt array.

    Power shares are log10; ``corr`` is the 90th-percentile |correlation| with
    the other channels on 1-40 Hz data (drift and shared reference noise would
    otherwise dominate it)."""
    from scipy.signal import butter, sosfiltfilt, welch

    x = np.asarray(data, dtype=np.float64)
    n_ch = x.shape[0]
    fin = np.isfinite(x)
    nan_frac = 1.0 - fin.mean(axis=1)
    med = np.array([np.median(r[f]) if f.any() else 0.0 for r, f in zip(x, fin)])
    x = np.where(fin, x, med[:, None])
    if x.shape[1] > 1:
        flat_frac = (np.diff(x, axis=1) == 0).mean(axis=1)
    else:
        flat_frac = np.ones(n_ch)
    var = x.var(axis=1)
    nper = int(min(x.shape[1], max(8, 2 * sfreq)))
    f, p = welch(x, fs=sfreq, nperseg=nper, axis=1)
    nyq = sfreq / 2.0
    band = (f >= 1.0) & (f <= min(100.0, nyq))
    total = p[:, band].sum(axis=1) + 1e-30
    line = np.zeros(n_ch)
    for lo in (48.0, 58.0):
        if lo + 4.0 < nyq:
            cand = p[:, (f >= lo) & (f <= lo + 4.0)].sum(axis=1)
            if cand.sum() > line.sum():
                line = cand
    hf = p[:, (f > 40.0) & band].sum(axis=1) if nyq > 40.0 else np.zeros(n_ch)
    corr = np.zeros(n_ch)
    ok = var > 0
    if ok.sum() >= 2:
        y = x[ok]
        if x.shape[1] > 30 * 2 and nyq > 2.0:
            sos = butter(4, [1.0, min(40.0, 0.9 * nyq)], btype="band", fs=sfreq, output="sos")
            y = sosfiltfilt(sos, y, axis=1)
        c = np.abs(np.corrcoef(y))
        np.fill_diagonal(c, np.nan)
        corr[ok] = np.nanpercentile(c, 90, axis=1)
    return {"log_var": np.log10(var + 1e-20), "flat_frac": flat_frac, "nan_frac": nan_frac,
            "line_ratio": np.log10(line / total + 1e-6), "hf_ratio": np.log10(hf / total + 1e-6),
            "corr": corr}


def robust_z(values: np.ndarray) -> np.ndarray:
    """(v - median) / (1.4826 * MAD); a zero MAD gives z = 0."""
    v = np.asarray(values, dtype=np.float64)
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    if mad <= 0:
        return np.zeros_like(v)
    return (v - med) / mad


def _deviation(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return v - np.median(v)


def _is_outlier(z: float, dev: float, metric: str, thr: float) -> bool:
    if abs(dev) < _MIN_EFFECT[metric]:
        return False
    side = _SIDES[metric]
    if side == "low":
        return z < -thr
    if side == "high":
        return z > thr
    return abs(z) > thr


def _hard_reason(m: Dict[str, np.ndarray], i: int, thr: Dict[str, float]) -> Optional[str]:
    if m["nan_frac"][i] > thr["nan_max"]:
        return "nan_{:.0%}".format(m["nan_frac"][i])
    if m["flat_frac"][i] > thr["flat_max"]:
        return "flat_{:.0%}".format(m["flat_frac"][i])
    if m["log_var"][i] <= -19:
        return "zero_variance"
    return None


def judge_dataset(records: List[Dict[str, Any]], *, modality: str, analysis_goal: str,
                  eye_channels: Iterable[str], positions: Optional[str],
                  thresholds: Optional[Dict[str, float]] = None,
                  force_include: Iterable[str] = (), force_exclude: Iterable[str] = (),
                  extra_bad_channels: Optional[Dict[str, List[str]]] = None,
                  online_reference_channels: Iterable[str] = ()) -> Dict[str, Any]:
    """Judge every file's channels, and the file itself, against the whole dataset.

    ``records``: ``{file_id, subject_id, session_id, channels, sfreq, duration_s,
    n_events, metrics, declared_bads}``; ``metrics`` is None for data without a
    channel x sample layout (spike trains) — only declared bads apply there. A channel is bad on a hard rule, as a
    robust-z outlier among its own file's channels, or as an outlier among the
    same-name channel of every file. Eye-reference channels skip the within-file
    test: their blink amplitude is not an electrode fault.
    """
    thr = {**DEFAULTS, **(thresholds or {})}
    eye = {c.lower() for c in eye_channels}
    online_refs = set(online_reference_channels or ())
    extra = extra_bad_channels or {}
    include, exclude = set(force_include), set(force_exclude)

    # Same-name channel values across files → dataset-reference z per (file, channel).
    by_name: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in records:
        if r.get("metrics") is None:
            continue
        for i, ch in enumerate(r["channels"]):
            slot = by_name.setdefault(ch, {k: {} for k in _SIDES})
            for k in _SIDES:
                slot[k][r["file_id"]] = float(r["metrics"][k][i])
    dataset_z: Dict[str, Dict[str, Dict[str, tuple]]] = {}
    for ch, slot in by_name.items():
        for k, vals in slot.items():
            if len(vals) >= 3:
                arr = np.array(list(vals.values()))
                for fid, zv, dv in zip(vals, robust_z(arr), _deviation(arr)):
                    dataset_z.setdefault(fid, {}).setdefault(ch, {})[k] = (float(zv), float(dv))

    files: List[Dict[str, Any]] = []
    for r in records:
        m, chans, fid = r["metrics"], r["channels"], r["file_id"]
        bad: Dict[str, str] = dict(r.get("declared_bads") or {})
        for i, ch in enumerate(chans if m is not None else []):
            if ch in online_refs:
                continue
            reason = _hard_reason(m, i, thr)
            if reason:
                bad.setdefault(ch, reason)
        # Within-file reference uses the channels that passed the hard rules.
        alive = [i for i, ch in enumerate(chans) if ch not in bad and ch not in online_refs]
        within: Dict[str, Dict[int, tuple]] = {k: {} for k in _SIDES}
        if m is not None and len(alive) >= 4:
            for k in _SIDES:
                arr = m[k][alive]
                for i, zv, dv in zip(alive, robust_z(arr), _deviation(arr)):
                    within[k][i] = (float(zv), float(dv))
        for i, ch in enumerate(chans if m is not None else []):
            if ch in bad or ch in online_refs:
                continue
            for k in _SIDES:
                zd = dataset_z.get(fid, {}).get(ch, {}).get(k)
                if zd is not None and _is_outlier(zd[0], zd[1], k, thr["z_thr"]):
                    bad[ch] = "dataset_z={:.1f}({})".format(zd[0], k)
                    break
                zw = within[k].get(i)
                if (zw is not None and ch.lower() not in eye
                        and _is_outlier(zw[0], zw[1], k, thr["z_thr"])):
                    bad[ch] = "file_z={:.1f}({})".format(zw[0], k)
                    break
        for ch in extra.get(fid, []):
            if ch in chans:
                bad.setdefault(ch, "requested")
        reasons: List[str] = []
        denom_ch = max(len([c for c in chans if c not in online_refs]), 1)
        frac = len(bad) / denom_ch
        if frac > thr["subject_bad_frac"]:
            reasons.append("bad_frac={:.2f}>{:.2f}".format(frac, thr["subject_bad_frac"]))
        if r["duration_s"] < thr["min_duration_s"]:
            reasons.append("duration={:.0f}s<{:.0f}s".format(r["duration_s"], thr["min_duration_s"]))
        if analysis_goal in _EVENT_GOALS and not r.get("n_events"):
            reasons.append("no_events_for_{}".format(analysis_goal))
        if fid in exclude:
            reasons.append("requested")
        if fid in include:
            reasons = []
        files.append({"file_id": fid, "subject_id": r["subject_id"], "session_id": r["session_id"],
                      "bad_channels": sorted(bad), "bad_channel_reasons": bad,
                      "excluded": bool(reasons), "exclude_reasons": reasons})

    kept = [(f, r) for f, r in zip(files, records) if not f["excluded"]]
    counts: Dict[str, int] = {}
    for f, _ in kept:
        for ch in f["bad_channels"]:
            counts[ch] = counts.get(ch, 0) + 1
    dataset_bad = sorted(ch for ch, n in counts.items() if n / len(kept) > thr["dataset_bad_frac"])
    if modality.lower() in _INVASIVE or not kept:
        handling, final = "per_subject_drop", None
    else:
        common = [c for c in kept[0][1]["channels"] if all(c in r["channels"] for _, r in kept)]
        if positions:
            handling, drop = "interpolate", set(dataset_bad)
        else:
            handling, drop = "drop", set(counts)
        final = [c for c in common if c not in drop]
    by_subject: Dict[str, List[bool]] = {}
    for f in files:
        by_subject.setdefault(f["subject_id"], []).append(f["excluded"])
    return {"files": files, "dataset_bad_channels": dataset_bad, "handling": handling,
            "final_channels": final, "positions": positions, "thresholds": thr,
            "online_reference_candidates": sorted(online_refs),
            "excluded_subjects": sorted(s for s, ex in by_subject.items() if all(ex)),
            "n_files": len(files), "n_kept": len(kept)}


_HANDLING_TEXT = {
    "interpolate": "bad channels are interpolated per file; dataset-wide bad channels are removed",
    "drop": "no electrode positions — every channel bad in any kept file is removed from all files",
    "per_subject_drop": "invasive recording — each file drops its own bad channels, channel sets differ",
}


def render_reasoning_section(block: Dict[str, Any]) -> str:
    """Markdown ``## Dataset quality`` section for reasoning.md / the proposal."""
    lines = ["## Dataset quality", "",
             "- Files kept: {} / {}".format(block.get("n_kept"), block.get("n_files"))]
    excluded = [f for f in block.get("files") or [] if f.get("excluded")]
    if block.get("excluded_subjects"):
        lines.append("- Excluded subjects: {}".format(", ".join(block["excluded_subjects"])))
    for f in excluded:
        lines.append("- Excluded `sub-{}/ses-{}` ({}): {}".format(
            f["subject_id"], f["session_id"], f["file_id"], "; ".join(f["exclude_reasons"])))
    rows = [f for f in block.get("files") or []
            if f.get("bad_channel_reasons") and not f.get("excluded")]
    if rows:
        lines += ["", "| file | subject / session | bad channels |", "|---|---|---|"]
        for f in rows:
            bads = ", ".join("{} ({})".format(c, r) for c, r in f["bad_channel_reasons"].items())
            lines.append("| {} | {} / {} | {} |".format(f["file_id"], f["subject_id"],
                                                      f["session_id"], bads))
        lines.append("")
    if block.get("files_omitted"):
        lines.append("- {} more file(s) with findings: see middle_process/dataset_qc.json".format(
            block["files_omitted"]))
    if block.get("dataset_bad_channels"):
        lines.append("- Dataset-wide bad channels: {}".format(", ".join(block["dataset_bad_channels"])))
    lines.append("- Handling: {}".format(_HANDLING_TEXT.get(block.get("handling"), block.get("handling"))))
    if block.get("step_warning"):
        lines.append("- **Warning**: {}".format(block["step_warning"]))
    final = block.get("final_channels")
    lines.append("- Final channel set ({}): {}".format(len(final), ", ".join(final))
                 if final is not None else "- Final channel set: per file")
    return "\n".join(lines) + "\n\n"
