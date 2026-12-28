"""Time-resolved class separability of the kept trials.

Splits the epoch window into short segments and asks, per segment, whether any
channel's log-variance differs between classes more than under shuffled
labels. A long run of uninformative segments at the start or end of the window
usually means the window covers phases that are identical for every class
(fixation, cue, rest) — worth checking against the experiment's timeline.
Report-only: it never changes the window or the grade, and must not be used to
pick a window (that would leak labels into later cross-validation).

numpy only. The generated ``qc.py`` inlines the block between the
``# --- time_separability:`` markers; the agent imports the same code.
"""
# --- time_separability: begin ---
import numpy as _ts_np

TS_DEFAULTS = {
    "seg_s": None, "n_perm": 200, "seed": 42,
    "min_per_class": 8, "min_segments": 4, "min_window_s": 0.2,
    "p_null": 0.1, "p_sig": 0.05,
    "min_span_s": 0.5, "min_span_frac": 0.25, "min_sig_segments": 2,
}


def _ts_segment_features(data, kept, fs, seg_s, mode):
    """(n_trials, n_seg, n_ch) feature array per segment, plus labels.

    ``mode == "logvar"`` computes induced oscillatory log-variance.
    ``mode == "mean"`` computes phase-locked evoked mean amplitude.
    """
    n_seg_len = max(2, int(round(seg_s * fs)))
    feats, labels = [], []
    for k in kept:
        s, e = int(k["start"]), int(k["stop"])
        n_seg = (e - s) // n_seg_len
        if n_seg < 1:
            continue
        x = _ts_np.asarray(data[:, s:s + n_seg * n_seg_len], dtype=_ts_np.float64)
        if not _ts_np.isfinite(x).all():
            continue
        x = x.reshape(x.shape[0], n_seg, n_seg_len)
        if mode == "mean":
            feats.append(x.mean(axis=2).T)
        else:
            feats.append(_ts_np.log(x.var(axis=2).T + 1e-20))
        labels.append(str(k.get("label")))
    if not feats:
        return None, []
    n_seg = min(f.shape[0] for f in feats)
    return _ts_np.stack([f[:n_seg] for f in feats]), labels


def _ts_segment_logvar(data, kept, fs, seg_s):
    """Backward-compatible helper for induced log-variance features."""
    return _ts_segment_features(data, kept, fs, seg_s, "logvar")


def _ts_max_f(feats, onehot):
    """Max-over-channels one-way F per segment. feats (n, n_seg, n_ch)."""
    n, k = onehot.shape
    flat = feats.reshape(n, -1)
    counts = onehot.sum(0)
    means = (onehot.T @ flat) / counts[:, None]
    grand = flat.mean(0)
    ssb = (counts[:, None] * (means - grand) ** 2).sum(0)
    sst = ((flat - grand) ** 2).sum(0)
    f = (ssb / (k - 1)) / (_ts_np.maximum(sst - ssb, 1e-20) / (n - k))
    return f.reshape(feats.shape[1], feats.shape[2]).max(axis=1)


def _ts_run_engine(data, fs, kept, tmin, seg_s, mode, cfg):
    feats, labels = _ts_segment_features(data, kept, float(fs), seg_s, mode)
    classes, counts = _ts_np.unique(_ts_np.asarray(labels), return_counts=True)
    if feats is None or feats.shape[1] < int(cfg["min_segments"]) or len(classes) < 2 or counts.min() < cfg["min_per_class"]:
        return {
            "status": "SKIPPED",
            "mode": mode,
            "seg_s": round(float(seg_s), 4),
            "segments": [],
            "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
        }
    y = _ts_np.searchsorted(classes, _ts_np.asarray(labels))
    onehot = _ts_np.eye(len(classes))[y]
    obs = _ts_max_f(feats, onehot)
    obs_max = float(obs.max()) if obs.size else 0.0
    rng = _ts_np.random.default_rng(int(cfg["seed"]))
    ge = _ts_np.zeros_like(obs)
    global_ge = 0
    for _ in range(int(cfg["n_perm"])):
        perm_f = _ts_max_f(feats, onehot[rng.permutation(len(y))])
        ge += perm_f >= obs
        if perm_f.size and float(perm_f.max()) >= obs_max:
            global_ge += 1
    p = (1.0 + ge) / (1.0 + cfg["n_perm"])
    p_global = float((1.0 + global_ge) / (1.0 + cfg["n_perm"]))
    segments = [
        {"start_s": round(tmin + i * seg_s, 3), "end_s": round(tmin + (i + 1) * seg_s, 3),
         "max_f": round(float(o), 3), "p": round(float(q), 4)}
        for i, (o, q) in enumerate(zip(obs, p))
    ]
    n_sig = int((p < cfg["p_sig"]).sum())
    # Family-wise permutation check prevents false positives when a long window
    # is sliced into many segments (e.g. 70 short segments on pure noise).
    has_signal = (n_sig >= int(cfg["min_sig_segments"])) and (p_global < float(cfg["p_sig"]))
    return {
        "status": "OK",
        "mode": mode,
        "seg_s": round(float(seg_s), 4),
        "segments": segments,
        "p_values": p,
        "p_global": round(p_global, 4),
        "n_sig": n_sig,
        "has_signal": has_signal,
        "max_f_peak": obs_max,
        "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
    }


def assess_time_separability(data, fs, kept, window, **kw):
    """Dual-engine per-segment permutation p-values + window flags.

    Runs both a phase-locked evoked mean-difference engine (short relative
    segments) and an induced oscillatory log-variance engine, adapting window
    resolution to the epoch duration instead of skipping short ERP/VEP windows.
    Report-only: never modifies windows or grades.
    """
    cfg = dict(TS_DEFAULTS, **kw)
    tmin, tmax = float(window[0]), float(window[1])
    dur = tmax - tmin
    explicit_seg = cfg.get("seg_s")
    induced_seg = float(explicit_seg) if explicit_seg is not None else min(0.5, max(0.05, dur / 4.0))
    # Cap segment count on long windows to keep multiple-comparison burden bounded.
    evoked_seg = max(0.05, min(0.1, dur / 12.0)) if dur <= 2.0 else max(0.1, dur / 16.0)
    rep = {"status": "SKIPPED", "epoch_window": [tmin, tmax], "seg_s": round(induced_seg, 4),
           "segments": [], "flags": [], "engines": {}}

    min_window_s = float(cfg.get("min_window_s") or 0.2)
    min_segments = int(cfg.get("min_segments") or 4)
    min_span_cfg = float(cfg.get("min_span_s") or 0.5)
    min_span_frac = float(cfg.get("min_span_frac") or 0.25)
    min_sig_segs = int(cfg.get("min_sig_segments") or 2)
    min_dur = max(min_window_s, float(min_segments) * (2.0 / max(float(fs), 1.0)))
    if dur < min_dur:
        rep["reason"] = "window shorter than {:.2f} s ({} segments required)".format(
            min_dur, min_segments
        )
        return rep

    evoked_res = _ts_run_engine(data, fs, kept, tmin, evoked_seg, "mean", cfg)
    induced_res = _ts_run_engine(data, fs, kept, tmin, induced_seg, "logvar", cfg)

    rep["engines"] = {
        "evoked_mean": {k: v for k, v in evoked_res.items() if k != "p_values"},
        "induced_logvar": {k: v for k, v in induced_res.items() if k != "p_values"},
    }

    candidates = [r for r in (induced_res, evoked_res) if r.get("status") == "OK"]
    if not candidates:
        rep["reason"] = "needs >= 2 classes with >= {} kept trials each".format(cfg["min_per_class"])
        rep["class_counts"] = induced_res.get("class_counts") or evoked_res.get("class_counts") or {}
        return rep

    # Prefer the engine with family-wise significant segments (induced wins ties on >= 2s windows
    # for backward compatibility; evoked wins when short-window / phase-locked signal dominates).
    if induced_res.get("status") == "OK" and evoked_res.get("status") == "OK":
        ind_sig = bool(induced_res.get("has_signal"))
        ev_sig = bool(evoked_res.get("has_signal"))
        if ev_sig and not ind_sig:
            chosen = evoked_res
            chosen_name = "evoked_mean"
        elif ind_sig and not ev_sig:
            chosen = induced_res
            chosen_name = "induced_logvar"
        elif ev_sig and ind_sig and dur < 2.0:
            chosen = evoked_res
            chosen_name = "evoked_mean"
        elif induced_res["max_f_peak"] >= evoked_res["max_f_peak"] and dur >= 2.0:
            chosen = induced_res
            chosen_name = "induced_logvar"
        else:
            chosen = evoked_res if evoked_res["max_f_peak"] > induced_res["max_f_peak"] else induced_res
            chosen_name = "evoked_mean" if chosen is evoked_res else "induced_logvar"
    else:
        chosen = candidates[0]
        chosen_name = "induced_logvar" if chosen is induced_res else "evoked_mean"

    p = chosen["p_values"]
    seg = chosen["seg_s"]
    rep["primary_engine"] = chosen_name
    rep["seg_s"] = seg
    rep["segments"] = chosen["segments"]
    rep["class_counts"] = chosen["class_counts"]
    rep["p_global"] = chosen.get("p_global")
    sig = p < cfg["p_sig"]
    if not chosen.get("has_signal"):
        rep["status"] = "INFO"
        rep["flags"].append({"kind": "no_time_resolved_separability"})
        return rep
    null = p >= float(cfg.get("p_null") or 0.1)
    span_total = len(p) * seg
    min_span = min(min_span_cfg, 0.35 * span_total)
    for edge, run in (("start", _ts_run(null)), ("end", _ts_run(null[::-1]))):
        span = run * seg
        others = sig[run:] if edge == "start" else sig[:len(sig) - run]
        if span >= min_span and span / span_total >= min_span_frac \
                and int(others.sum()) >= min_sig_segs:
            a = tmin if edge == "start" else round(tmax - span, 3)
            rep["flags"].append({"kind": "uninformative_window_span", "edge": edge,
                                 "span_s": round(span, 3), "from_s": a, "to_s": round(a + span, 3),
                                 "fraction": round(span / span_total, 3)})
    rep["status"] = "WARN" if rep["flags"] else "PASS"
    if rep["flags"]:
        rep["hint"] = ("Part of the epoch window shows no class difference. Check the window "
                       "against the experiment's trial timeline / dataset documentation; do not "
                       "pick the window from this result (that leaks labels into evaluation).")
    return rep


def _ts_run(mask):
    n = 0
    for v in mask:
        if not v:
            break
        n += 1
    return n


def separability_markdown(rep):
    lines = ["## Time-resolved separability", "", "- Status: **{}**".format(rep.get("status"))]
    if rep.get("status") == "SKIPPED":
        lines.append("- Reason: {}".format(rep.get("reason")))
        return "\n".join(lines) + "\n"
    strip = "".join("█" if s["p"] < 0.05 else ("▒" if s["p"] < 0.1 else "·") for s in rep["segments"])
    eng = rep.get("primary_engine") or "induced_logvar"
    lines.append("- Engine `{}`, window {} s, {} s segments: `{}` (█ p<0.05, ▒ p<0.1, · n.s.)".format(
        eng, rep["epoch_window"], rep["seg_s"], strip))
    for f in rep.get("flags") or []:
        if f["kind"] == "uninformative_window_span":
            lines.append("- WARN: {from_s}–{to_s} s ({span_s} s, {fraction:.0%} of the window) "
                         "shows no class difference".format(**f))
        else:
            lines.append("- INFO: no segment separates the classes (low SNR or few trials)")
    if rep.get("hint"):
        lines.append("- " + rep["hint"])
    return "\n".join(lines) + "\n"
# --- time_separability: end ---


def inline_source() -> str:
    """Module source between the inline markers (for codegen embedding)."""
    import inspect
    import sys

    src = inspect.getsource(sys.modules[__name__])
    begin = src.index("# --- time_separability: begin ---")
    end = src.index("# --- time_separability: end ---") + len("# --- time_separability: end ---")
    return src[begin:end] + "\n"


def summarize_work_dir(work_dir) -> dict | None:
    """Tool-return block from ``middle_process/time_separability__*.json``."""
    import json
    from pathlib import Path

    mp = Path(work_dir) / "middle_process"
    per_file = []
    for p in sorted(mp.glob("time_separability__*.json")) if mp.is_dir() else []:
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        per_file.append({
            "file_id": p.stem.split("__", 1)[1], "subject_id": rep.get("subject_id"),
            "session_id": rep.get("session_id"), "status": rep.get("status"),
            "epoch_window": rep.get("epoch_window"), "flags": rep.get("flags") or [],
            "strip": "".join("█" if s["p"] < 0.05 else ("▒" if s["p"] < 0.1 else "·")
                             for s in rep.get("segments") or []),
        })
    if not per_file:
        return None
    statuses = {f["status"] for f in per_file}
    overall = next((s for s in ("WARN", "INFO", "PASS") if s in statuses), "SKIPPED")
    out = {"status": overall, "per_file": per_file, "must_present": overall == "WARN"}
    if overall == "WARN":
        out["hint"] = ("Part of the epoch window shows no class difference in some sessions. Tell "
                       "the user which span, and that it should be checked against the dataset's "
                       "trial timeline (documentation / metadata). If the window includes fixation "
                       "or cue phases, offer revise_proposal(epoch_window=...) with the timeline as "
                       "basis. Never choose the window from these p-values.")
    return out
