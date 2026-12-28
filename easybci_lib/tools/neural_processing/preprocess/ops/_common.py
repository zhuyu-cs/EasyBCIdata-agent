"""Shared helpers for the inlined operator executors (data-dict <-> MNE,
warnings, parameter parsing, status records)."""
# --- ops_common: begin ---
import sys

import numpy as np

_REGRESS_TARGET_TYPES = {"eeg", "mag", "grad", "seeg", "ecog"}


def _warn_meta(meta, msg):
    """Record a warning that pipeline_status / the QC report surface."""
    meta["pipeline_warnings"] = list(meta.get("pipeline_warnings") or []) + [msg]
    print("WARN " + msg, file=sys.stderr)


def _to_mne_raw(d):
    """Build an in-memory mne.io.RawArray from a data_dict."""
    import mne
    info = d.get("_mne_info")
    ch_names = list(d["channels"])
    if info is not None and list(info["ch_names"]) != ch_names:
        # A non-MNE step dropped / reordered channels: subset the info when
        # it still covers them, otherwise rebuild it from the data dict.
        if set(ch_names) <= set(info["ch_names"]):
            info = mne.pick_info(info, [info["ch_names"].index(c) for c in ch_names])
        else:
            info = None
    if info is None:
        _meta_types = (d.get("meta") or {}).get("ch_types")
        if isinstance(_meta_types, list) and len(_meta_types) == len(ch_names):
            ch_types = _meta_types
        else:
            ch_types = "eeg"
        info = mne.create_info(ch_names=ch_names, sfreq=float(d["frequency"]), ch_types=ch_types)
    raw = mne.io.RawArray(np.asarray(d["data"], dtype=np.float64), info, verbose="ERROR")
    return raw


def _from_mne_raw(raw, prev_meta):
    meta = dict(prev_meta)
    # Refresh ch_types from the raw so it always matches raw.ch_names — an MNE
    # op that drops/reorders channels would otherwise leave a stale ch_types
    # and trip the NWB writer's length check.
    try:
        meta["ch_types"] = list(raw.get_channel_types())
    except Exception:
        meta.pop("ch_types", None)
    return {
        "data": raw.get_data().astype(np.float32),
        "frequency": float(raw.info["sfreq"]),
        "channels": list(raw.ch_names),
        "meta": meta,
        "_mne_info": raw.info,
    }


def _detect_powerline_hz(data, fs):
    """Detect mains frequency + harmonics from this file's PSD.

    Mirrors easybci deep_inspect._psd_summary: 48-62 Hz band, peak must be
    >6 dB above the median floor; harmonics ×2/3/4 under Nyquist. Returns a
    list of notch frequencies (base + harmonics) or [] when none detected.
    """
    from scipy.signal import welch
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or fs <= 0 or arr.shape[1] < int(fs * 4):
        return []
    nperseg = max(64, int(fs / 0.5))
    avg = arr.mean(axis=0)
    freqs, pxx = welch(avg, fs=fs, nperseg=min(nperseg, len(avg)))
    pxx_db = 10 * np.log10(pxx + 1e-20)
    median_db = float(np.median(pxx_db))
    band = (freqs >= 48) & (freqs <= 62)
    if not band.any():
        return []
    idx = int(np.argmax(pxx_db[band]))
    peak_hz = float(freqs[band][idx])
    if float(pxx_db[band][idx] - median_db) <= 6.0:
        return []
    out = [peak_hz]
    for k in (2, 3, 4):
        h = peak_hz * k
        if h >= freqs[-1]:
            break
        i = int(np.argmin(np.abs(freqs - h)))
        if pxx_db[i] - median_db > 6.0:
            out.append(round(float(freqs[i]), 1))
    return out


def _to_original_seconds(t, prior):
    """Map a time on the current (excised) timeline back to the original one."""
    for a, b in prior:
        if a <= t:
            t += b - a
        else:
            break
    return t


def _excise_spans(out, data, spans, fs):
    """Cut sample spans ``[[a, b), ...]`` out of the continuous signal.

    The cut is recorded in ``meta["rejected_intervals"]`` (original-timeline
    seconds, merged with earlier cuts); annotations stay on the original
    timeline and are remapped downstream from those intervals.
    """
    meta = out["meta"]
    n = data.shape[1]
    prior = sorted((float(a), float(b)) for a, b in (meta.get("rejected_intervals") or []))
    n_bad = int(sum(b - a for a, b in spans))
    keep = np.ones(n, dtype=bool)
    for a, b in spans:
        keep[a:b] = False
    new_ivs = [[round(_to_original_seconds(a / fs, prior), 6),
                round(_to_original_seconds(b / fs, prior), 6)] for a, b in spans]
    merged = []
    for a, b in sorted([list(iv) for iv in prior] + new_ivs):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out["data"] = data[:, keep]
    meta["rejected_intervals"] = merged
    meta["rejected_samples"] = int(meta.get("rejected_samples") or 0) + n_bad
    meta["rejected_seconds"] = round(float(meta.get("rejected_seconds") or 0.0) + n_bad / fs, 3)
    return out


def _parse_kv(param, positional, defaults, meta, op):
    """``"a,b,key=v"`` -> dict. Bare tokens fill ``positional`` names in order;
    keys outside ``defaults`` and surplus bare tokens are warned, not applied.
    Values stay strings (callers convert); missing keys keep their default."""
    cfg = dict(defaults)
    bare = list(positional)
    unknown = []
    for tok in [t.strip() for t in str(param or "").split(",") if t.strip()]:
        if "=" in tok:
            k, v = (s.strip() for s in tok.split("=", 1))
            if k in defaults:
                cfg[k] = v
            else:
                unknown.append(k)
        elif bare:
            cfg[bare.pop(0)] = tok
        else:
            unknown.append(tok)
    if unknown:
        _warn_meta(meta, "[{}] ignored unknown parameter(s): {}".format(op, ", ".join(unknown)))
    return cfg


def _copy_d(d):
    out = dict(d)
    out["meta"] = dict(d.get("meta") or {})
    return out


def _record(meta, op, rec):
    """Store a decision under ``meta[op]`` and in ``meta["op_decisions"]``
    (the latter is what pipeline status and the QC report surface)."""
    meta[op] = rec
    meta["op_decisions"] = dict(meta.get("op_decisions") or {}, **{op: rec})


def _not_applied(d, op, reason, fix_hint):
    """Leave the data unchanged, record why, and warn loudly."""
    out = _copy_d(d)
    _record(out["meta"], op, {"status": "not_applied", "reason": reason, "fix_hint": fix_hint})
    _warn_meta(out["meta"], "[{}] not applied: {} — {}".format(op, reason, fix_hint))
    return out


def _applied(out, op, **fields):
    _record(out["meta"], op, dict({"status": "applied"}, **fields))
    return out


def _mne_apply(d, op, fn):
    """Run ``fn(raw)`` on a fresh RawArray and record its status fields.

    ``fn`` returns either the status dict (it modified ``raw`` in place) or
    ``(new_raw, status)`` when the MNE call returns a new object."""
    raw = _to_mne_raw(d)
    res = fn(raw)
    if isinstance(res, tuple):
        raw, fields = res
    else:
        fields = res
    out = _from_mne_raw(raw, d.get("meta") or {})
    return _applied(out, op, **(fields or {}))


def _data_rows(d):
    """Indices of signal channels (eeg / meg / seeg / ecog); all when untyped."""
    types = (d.get("meta") or {}).get("ch_types")
    n = len(d["channels"])
    if isinstance(types, list) and len(types) == n:
        rows = [i for i, t in enumerate(types) if str(t).lower() in _REGRESS_TARGET_TYPES]
        return rows or list(range(n))
    return list(range(n))


def _ch_types(d):
    """Per-channel types from meta, ``"eeg"`` when missing or stale."""
    types = (d.get("meta") or {}).get("ch_types")
    n = len(d["channels"])
    if isinstance(types, list) and len(types) == n:
        return [str(t).lower() for t in types]
    return ["eeg"] * n


def _subset_channels(d, keep):
    """New data dict restricted to row indices ``keep``; ch_types and the MNE
    info (electrode positions included) follow the selection."""
    out = _copy_d(d)
    names = [d["channels"][i] for i in keep]
    out["data"] = np.asarray(d["data"])[list(keep)]
    out["channels"] = names
    ct = out["meta"].get("ch_types")
    if isinstance(ct, list) and len(ct) == len(d["channels"]):
        out["meta"]["ch_types"] = [ct[i] for i in keep]
    return _carry_info(d, out)


def _carry_info(src, out):
    """Give ``out`` the MNE info of ``src`` restricted to ``out["channels"]``,
    so electrode positions survive channel drops (dropped when it can't)."""
    info = src.get("_mne_info")
    out.pop("_mne_info", None)
    if info is not None:
        try:
            import mne
            out["_mne_info"] = mne.pick_info(
                info, [info["ch_names"].index(c) for c in out["channels"]])
        except Exception:
            out.pop("_mne_info", None)
    return out


def _has_position(info, name):
    """True when ``name`` has a finite, non-zero sensor location in ``info``."""
    if info is None or name not in info["ch_names"]:
        return False
    loc = np.asarray(info["chs"][info["ch_names"].index(name)]["loc"][:3], dtype=float)
    return bool(np.all(np.isfinite(loc)) and np.any(loc != 0))
# --- ops_common: end ---
