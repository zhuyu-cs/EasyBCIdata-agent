"""Channel-level executors: bad-channel detection / marking / interpolation,
montage assignment, channel selection and per-channel min-max scaling."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _ch_types,
    _copy_d,
    _data_rows,
    _from_mne_raw,
    _has_position,
    _mne_apply,
    _not_applied,
    _parse_kv,
    _subset_channels,
    _to_mne_raw,
    _warn_meta,
)
from easybci_lib.tools.neural_processing.preprocess.eog_reference import (  # noqa: F401
    _er_e_numbered,
    electrode_label,
    is_eog_channel,
)
from easybci_lib.tools.neural_processing.quality.data_rank import note_rank_reducer  # noqa: F401

# --- ops_channel: begin ---
import os as _ch_os
import re as _ch_re

import numpy as np

_INVASIVE_TYPES = {"seeg", "ecog", "dbs"}
_AUTO_MONTAGES = (
    "standard_1005", "standard_1020", "biosemi16", "biosemi32", "biosemi64",
    "biosemi128", "biosemi256", "GSN-HydroCel-32", "GSN-HydroCel-64_1.0",
    "GSN-HydroCel-128", "GSN-HydroCel-256",
)


_MARKER_PAT = _ch_re.compile(
    r"^(trig|trigger|marker|markers|status|stim|stimulus|event|events)$", _ch_re.IGNORECASE)
_PHYSIO_PAT = _ch_re.compile(
    r"^(eog|veog|heog|ecg|ekg|emg|emg\d*|gsr|edr|temp|temperature|resp|respiration|pulse|spo2)\b",
    _ch_re.IGNORECASE)


def nondata_reasons(channels, ch_types=None, mode="data_only"):
    """Why ``drop_nondata_channels:<mode>`` drops each channel (None = kept).

    Single rule shared by the executor and the dataset scan: marker names
    always; with ``data_only`` also physio names, the shared EOG resolver and
    the loader's eog / ecg / emg / stim / resp types."""
    chans = list(channels)
    types = ([str(t).lower() for t in ch_types]
             if isinstance(ch_types, (list, tuple)) and len(ch_types) == len(chans)
             else [None] * len(chans))
    e_num = _er_e_numbered([electrode_label(c) for c in chans])
    out = []
    for ch, t in zip(chans, types):
        if _MARKER_PAT.match(ch):
            out.append("marker_channel")
        elif mode != "data_only":
            out.append(None)
        elif _PHYSIO_PAT.match(ch):
            out.append("physio_name")
        elif is_eog_channel(ch, t, e_num):
            out.append("eog_channel")
        elif t in ("eog", "ecg", "emg", "stim", "resp"):
            out.append("channel_type:" + t)
        else:
            out.append(None)
    return out


def _find_bad_channels(data, channels, ch_types, declared, hi=10.0, lo=0.1, stats=True):
    """Statistical bad-channel detector shared by drop_bads and detect_bads.

    ``data`` is float64 ``(n_ch, n_samples)``; ``ch_types`` a per-channel list
    or None (one global group); ``declared`` maps already-known bad channels to
    their reason. A channel is bad when it is declared, >50% NaN / non-finite /
    flat, or its std is outside ``[lo, hi] x`` the median std of its type group
    (declared channels excluded from the reference). ``stats=False`` keeps only
    the declared / hard rules — used when the dataset scan already judged the
    channels against the whole dataset. Returns
    ``(keep_indices, bad_names, reasons)`` in channel order.
    """
    std = np.nanstd(data, axis=1)
    nan_frac = np.isnan(data).mean(axis=1)
    reasons = {}
    _ok_ref = [i for i, c in enumerate(channels) if c not in declared]
    if ch_types is not None:
        groups = {}
        for i in _ok_ref:
            groups.setdefault(ch_types[i], []).append(i)
        group_median = {}
        for ct, indices in groups.items():
            finite = [std[i] for i in indices if np.isfinite(std[i]) and std[i] > 0]
            group_median[ct] = float(np.median(finite)) if finite else 0.0
    else:
        group_median = None
    _ref_std = std[_ok_ref] if _ok_ref else std
    _ref_std = _ref_std[np.isfinite(_ref_std) & (_ref_std > 0)]
    _global_med = float(np.median(_ref_std)) if _ref_std.size else 0.0

    keep = []
    dropped = []
    for i, ch in enumerate(channels):
        if ch in declared:
            dropped.append(ch)
            reasons[ch] = declared[ch]
            continue
        if nan_frac[i] > 0.5 or not np.isfinite(std[i]) or std[i] == 0:
            dropped.append(ch)
            reasons[ch] = "nan_or_flat"
            continue
        if group_median is not None:
            med = group_median.get(ch_types[i], 0.0)
        else:
            med = _global_med
        if stats and med > 0 and (std[i] < med * lo or std[i] > med * hi):
            dropped.append(ch)
            reasons[ch] = "variance_outlier:{:.1f}x_median".format(std[i] / med)
            continue
        keep.append(i)
    return keep, dropped, reasons


def _match_names(channels, wanted):
    """``(matched_in_channel_order, unmatched)`` for case-insensitive names."""
    lower = {c.strip().lower(): c for c in channels}
    hits, unmatched = set(), []
    for w in wanted:
        c = lower.get(w.strip().lower())
        if c is None:
            unmatched.append(w)
        else:
            hits.add(c)
    return [c for c in channels if c in hits], unmatched


def _add_bads(out, names, reason_of):
    meta = out["meta"]
    bads = list(meta.get("bad_channels") or [])
    reasons = dict(meta.get("bad_channel_reasons") or {})
    for n in names:
        if n not in bads:
            bads.append(n)
        reasons.setdefault(n, reason_of(n))
    meta["bad_channels"] = bads
    meta["bad_channel_reasons"] = reasons


def op_detect_bads(d, param):
    """Detect bad channels with the drop_bads statistics and only mark them.

    param: ``auto`` | ``k=<x>`` (std outside ``[1/k, k] x`` the type-group
    median; default 10). Detected channels join ``meta["bad_channels"]`` so a
    later ``interpolate_bads`` repairs them (or ``drop_bads`` drops them).
    """
    meta_in = d.get("meta") or {}
    out = _copy_d(d)
    p = "" if str(param or "").strip().lower() == "auto" else param
    cfg = _parse_kv(p, (), {"k": "10"}, out["meta"], "detect_bads")
    data = np.asarray(d["data"], dtype=np.float64)
    channels = list(d["channels"])
    if data.ndim != 2 or data.shape[0] == 0:
        return _not_applied(d, "detect_bads", "bad_shape", "needs (n_channels, n_samples) data")
    k = float(cfg["k"])
    ch_types = meta_in.get("ch_types")
    if not isinstance(ch_types, list) or len(ch_types) != len(channels):
        ch_types = None
    declared = {c: "declared_by_recording" for c in meta_in.get("bad_channels") or []}
    _, bad, reasons = _find_bad_channels(data, channels, ch_types, declared, hi=k, lo=1.0 / k)
    signal = {channels[i] for i in _data_rows(d)}
    detected = [c for c in bad if c not in declared and c in signal]
    _add_bads(out, detected, lambda n: reasons[n])
    print("[detect_bads] marked {}".format(", ".join(
        "{}({})".format(c, reasons[c]) for c in detected) or "none"))
    return _applied(out, "detect_bads", detected=detected, k=k)


def op_mark_bads(d, param):
    """Mark named channels as bad (``mark_bads:Cz,Fz``) without dropping them."""
    wanted = [t.strip() for t in str(param or "").split(",") if t.strip()]
    if not wanted:
        return _not_applied(d, "mark_bads", "no_channels", "name channels: mark_bads:<ch1>,<ch2>")
    marked, unmatched = _match_names(list(d["channels"]), wanted)
    if not marked:
        return _not_applied(d, "mark_bads", "no_matching_channels",
                            "none of {} is in the recording".format(unmatched))
    out = _copy_d(d)
    _add_bads(out, marked, lambda n: "requested_in_step")
    if unmatched:
        _warn_meta(out["meta"], "[mark_bads] channel(s) not present: {}".format(unmatched))
    return _applied(out, "mark_bads", marked=marked, unmatched=unmatched)


def _eeg_names(raw):
    types = raw.get_channel_types()
    return [c for c, t in zip(raw.ch_names, types) if t == "eeg"]


def op_set_montage(d, param):
    """Attach electrode positions.

    param: ``auto`` (best-matching standard montage by EEG channel names) |
    ``<standard montage name>`` | ``file=<path>`` (custom montage; a relative
    path is resolved against the recording's directory). EEG channels left
    without a position are surfaced as ``unmatched``.
    """
    import mne
    p = str(param or "auto").strip() or "auto"
    raw0 = _to_mne_raw(d)
    eeg = [c.lower() for c in _eeg_names(raw0)]
    if not eeg:
        return _not_applied(d, "set_montage", "no_eeg_channels", "montages apply to EEG channels")
    if p.lower().startswith("file="):
        path = p[5:].strip()
        src = (d.get("meta") or {}).get("source_file")
        if not _ch_os.path.isabs(path) and src:
            path = _ch_os.path.join(_ch_os.path.dirname(str(src)), path)
        try:
            mont, name = mne.channels.read_custom_montage(path), "file:" + _ch_os.path.basename(path)
        except Exception as exc:
            return _not_applied(d, "set_montage", "unreadable_montage_file",
                                "{} ({})".format(path, exc))
    elif p.lower() == "auto":
        best, best_n = None, 0
        for name in _AUTO_MONTAGES:
            m = mne.channels.make_standard_montage(name)
            n = len(set(c.lower() for c in m.ch_names) & set(eeg))
            if n > best_n:
                best, best_n = (m, name), n
        if best is None:
            return _not_applied(d, "set_montage", "no_matching_montage",
                                "pass set_montage:file=<path> or a standard montage name")
        mont, name = best
    else:
        try:
            mont, name = mne.channels.make_standard_montage(p), p
        except Exception:
            return _not_applied(d, "set_montage", "unknown_montage",
                                "{!r} is not a standard montage; use auto or file=<path>".format(p))

    def fn(raw):
        raw.set_montage(mont, match_case=False, on_missing="ignore")
        names = _eeg_names(raw)
        unmatched = [c for c in names if not _has_position(raw.info, c)]
        return {"montage": name, "matched": len(names) - len(unmatched), "unmatched": unmatched}

    out = _mne_apply(d, "set_montage", fn)
    if out["meta"]["set_montage"]["unmatched"]:
        _warn_meta(out["meta"], "[set_montage] no position for EEG channel(s): {}".format(
            out["meta"]["set_montage"]["unmatched"]))
    return out


def op_interpolate_bads(d, param):
    """Repair ``meta["bad_channels"]`` by interpolation.

    EEG / MEG channels with sensor positions are interpolated by MNE
    (spherical spline / field mapping) and stay in the data. Channels that
    cannot be interpolated (no position, or invasive contacts) are dropped
    instead and the fallback is reported loudly (``interpolate_fallback_drop``).
    """
    meta = d.get("meta") or {}
    channels = list(d["channels"])
    bads = [c for c in (meta.get("bad_channels") or []) if c in channels]
    if not bads:
        return _not_applied(d, "interpolate_bads", "no_bad_channels",
                            "mark them first: detect_bads:auto or mark_bads:<ch>")
    types = _ch_types(d)
    raw = _to_mne_raw(d)
    to_drop = [b for b in bads
               if types[channels.index(b)] in _INVASIVE_TYPES or not _has_position(raw.info, b)]
    to_interp = [b for b in bads if b not in to_drop]
    if to_interp:
        # Good channels without a position cannot serve as interpolation basis.
        unplaced = [c for c, t in zip(channels, types)
                    if c not in bads and t in ("eeg", "mag", "grad") and not _has_position(raw.info, c)]
        raw.info["bads"] = list(to_interp)
        raw.interpolate_bads(reset_bads=True, exclude=unplaced, verbose="ERROR")
        out = _from_mne_raw(raw, meta)
    else:
        out = _copy_d(d)
    out["meta"]["bad_channels"] = []
    if to_drop:
        keep = [i for i, c in enumerate(out["channels"]) if c not in to_drop]
        out = _subset_channels(out, keep)
        out["meta"]["dropped_channels"] = list(out["meta"].get("dropped_channels") or []) + to_drop
        reasons = dict(out["meta"].get("dropped_channels_reasons") or {})
        reasons.update({c: "interpolate_fallback_drop" for c in to_drop})
        out["meta"]["dropped_channels_reasons"] = reasons
        _warn_meta(out["meta"], "[interpolate_bads] interpolate_fallback_drop: {} dropped — no "
                   "sensor position (add set_montage:auto) or invasive contacts".format(to_drop))
    if to_interp:
        itypes = {types[channels.index(b)] for b in to_interp}
        group = [c for c, t in zip(out["channels"], _ch_types(out)) if t in itypes]
        note_rank_reducer(out, "interpolate_bads", len(to_interp), channels=group)
    method = "spline" if not to_drop else ("drop" if not to_interp else "spline+drop")
    print("[interpolate_bads] interpolated {}, dropped {}".format(to_interp, to_drop))
    return _applied(out, "interpolate_bads", method=method, fallback=bool(to_drop),
                    interpolated=to_interp, dropped=to_drop)


def op_pick_channels(d, param):
    """Keep only the selected channels (original order).

    param: ``<ch1>,<ch2>`` | ``type=<t1>,<t2>`` | ``regex=<pattern>``.
    """
    p = str(param or "").strip()
    channels = list(d["channels"])
    types = _ch_types(d)
    unmatched = []
    if p.lower().startswith("type="):
        wanted = {t.strip().lower() for t in p[5:].split(",") if t.strip()}
        keep = [i for i, t in enumerate(types) if t in wanted]
        unmatched = sorted(wanted - set(types))
    elif p.lower().startswith("regex="):
        try:
            pat = _ch_re.compile(p[6:])
        except _ch_re.error as exc:
            return _not_applied(d, "pick_channels", "bad_regex", str(exc))
        keep = [i for i, c in enumerate(channels) if pat.search(c)]
    else:
        names, unmatched = _match_names(channels, [t for t in p.split(",") if t.strip()])
        keep = [channels.index(c) for c in names]
    if not keep:
        return _not_applied(d, "pick_channels", "no_matching_channels",
                            "nothing matched {!r}; channels are {}".format(p, channels[:10]))
    out = _subset_channels(d, keep)
    if unmatched:
        _warn_meta(out["meta"], "[pick_channels] not present: {}".format(unmatched))
    return _applied(out, "pick_channels", kept=out["channels"], unmatched=unmatched)


def op_equalize_channels(d, param):
    """Select and order channels to the dataset set (``equalize_channels:C3,C4,...``).

    The set comes from scan_dataset_quality. A missing channel is an error, not a
    zero-filled row: the file dropped a channel the dataset plan keeps."""
    want = [c.strip() for c in str(param or "").split(",") if c.strip()]
    if not want:
        return _not_applied(d, "equalize_channels", "no_channel_list",
                            "pass the dataset channel set: equalize_channels:C3,C4,...")
    have = {c.lower(): i for i, c in enumerate(d["channels"])}
    missing = [c for c in want if c.lower() not in have]
    if missing:
        raise ValueError(
            "[equalize_channels] missing {} - plan interpolate_bads before it, or re-run "
            "scan_dataset_quality so these channels leave the dataset set".format(missing))
    wanted = {c.lower() for c in want}
    dropped = [c for c in d["channels"] if c.lower() not in wanted]
    out = _subset_channels(d, [have[c.lower()] for c in want])
    return _applied(out, "equalize_channels", n_channels=len(want), dropped=dropped)


def op_minmax_scale(d, param):
    """Scale each signal channel to ``[lo, hi]`` (``minmax_scale:-1,1``; default 0,1)."""
    out = _copy_d(d)
    cfg = _parse_kv(param, ("lo", "hi"), {"lo": "0", "hi": "1"}, out["meta"], "minmax_scale")
    lo, hi = float(cfg["lo"]), float(cfg["hi"])
    data = np.array(d["data"], dtype=np.float64, copy=True)
    constant = []
    for r in _data_rows(d):
        mn, mx = np.nanmin(data[r]), np.nanmax(data[r])
        if not np.isfinite(mx - mn) or mx == mn:
            data[r] = lo
            constant.append(d["channels"][r])
        else:
            data[r] = lo + (data[r] - mn) * (hi - lo) / (mx - mn)
    out["data"] = data.astype(np.float32)
    return _applied(out, "minmax_scale", lo=lo, hi=hi, constant_channels=constant)
# --- ops_channel: end ---
