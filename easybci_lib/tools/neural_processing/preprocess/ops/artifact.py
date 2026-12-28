"""Artifact executors: span detection / interpolation, Artifact Subspace
Reconstruction, SSP ocular / cardiac projection and overlapping-response
(rERP) regression."""
from easybci_lib.tools.neural_processing.preprocess.eog_reference import (  # noqa: F401
    resolve_eog_reference,
)
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _ch_types,
    _copy_d,
    _data_rows,
    _mne_apply,
    _not_applied,
    _parse_kv,
    _to_original_seconds,
    _warn_meta,
)
from easybci_lib.tools.neural_processing.quality.data_rank import note_rank_reducer  # noqa: F401
from easybci_lib.tools.neural_processing.quality.trial_reject import (  # noqa: F401
    spans_to_current,
)

# --- ops_artifact: begin ---
import numpy as np

_SPAN_METHODS = ("amplitude_iqr", "muscle_zscore", "eog_events", "emg_envelope")


def _mask_to_spans(mask, pad):
    """Sample spans ``[(a, b), ...]`` of a boolean mask, each grown by ``pad``."""
    n = mask.size
    if not mask.any():
        return []
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int32), [0]])))
    spans = []
    for a, b in zip(idx[::2], idx[1::2]):
        a, b = max(0, int(a) - pad), min(n, int(b) + pad)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans


def _robust_z(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / (mad if mad > 0 else (np.std(x) or 1.0))


def _muscle_score(x, fs, lo, hi):
    """MNE ``annotate_muscle_zscore`` score: each channel's ``[lo, hi]`` Hz
    Hilbert envelope z-scored (mean / std), summed over channels / sqrt(n_ch),
    low-passed at 4 Hz. Its default threshold 4 applies to this score."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x, axis=1), axis=1))
    sd = env.std(axis=1, keepdims=True)
    z = (env - env.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
    score = z.sum(axis=0) / np.sqrt(max(1, x.shape[0]))
    if fs > 8.0:
        score = sosfiltfilt(butter(4, 4.0, btype="lowpass", fs=fs, output="sos"), score)
    return score


def _parse_band(text, default):
    try:
        lo, hi = (float(v) for v in str(text).split("~"))
        return lo, hi
    except ValueError:
        return default


def op_detect_artifact_spans(d, param):
    """Mark artifact spans without changing the data.

    param: ``method,band,threshold`` (+ ``window_s``). Methods:
    ``amplitude_iqr`` (|x - median| / IQR on any signal channel, default 6),
    ``muscle_zscore`` (MNE annotate_muscle_zscore score of the 110~140 Hz
    envelope, default 4),
    ``eog_events`` (blink peaks on the ocular reference, 1~10 Hz, default 3),
    ``emg_envelope`` (envelope of EMG-typed channels, default 4).
    Spans join ``meta["bad_spans"]`` (original-timeline seconds), like
    ``reject_bad_segments:action=mark``: overlapping trials are rejected and
    the spans land in the NWB ``invalid_times`` table.
    """
    op = "detect_artifact_spans"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("method", "band", "threshold"),
                    {"method": "amplitude_iqr", "band": "", "threshold": "", "window_s": "0.2"},
                    out["meta"], op)
    method = cfg["method"]
    if method not in _SPAN_METHODS:
        return _not_applied(d, op, "unknown_method", "method is one of {}".format(_SPAN_METHODS))
    data = np.asarray(d["data"], dtype=np.float64)
    fs = float(d.get("frequency") or 0.0)
    if data.ndim != 2 or fs <= 0:
        return _not_applied(d, op, "bad_shape", "needs (n_channels, n_samples) data and a rate")
    channels = list(d["channels"])
    types = _ch_types(d)
    try:
        win_s = float(cfg.get("window_s") or 0.2)
    except (TypeError, ValueError):
        win_s = 0.2
    pad = max(0, int(round(0.5 * win_s * fs)))
    if method == "amplitude_iqr":
        thr = float(cfg["threshold"] or 6.0)
        x = data[_data_rows(d)]
        med = np.median(x, axis=1, keepdims=True)
        q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
        iqr = np.where(q75 - q25 > 0, q75 - q25, 1.0)
        mask = (np.abs(x - med) / iqr > thr).any(axis=0)
    elif method in ("muscle_zscore", "emg_envelope"):
        thr = float(cfg["threshold"] or 4.0)
        lo, hi = _parse_band(cfg["band"] or "110~140", (110.0, 140.0))
        hi = min(hi, 0.45 * fs)
        if hi <= lo:
            return _not_applied(d, op, "band_above_nyquist",
                                "sampling rate {} Hz is too low for a {}-Hz band".format(fs, lo))
        if method == "emg_envelope":
            rows = [i for i, t in enumerate(types) if t == "emg"]
            if not rows:
                return _not_applied(d, op, "no_emg_channel", "use muscle_zscore on the signal channels")
        else:
            rows = _data_rows(d)
        mask = _muscle_score(data[rows], fs, lo, hi) > thr
    else:
        thr = float(cfg["threshold"] or 3.0)
        ref = resolve_eog_reference(channels, types)
        idx = list(ref.get("blink_indices") or ref.get("indices") or [])
        if ref.get("source") is None or not idx:
            return _not_applied(d, op, "no_ocular_reference",
                                "no EOG or frontal-pole channel; use amplitude_iqr instead")
        from scipy.signal import butter, find_peaks, sosfiltfilt
        lo, hi = _parse_band(cfg["band"] or "1~10", (1.0, 10.0))
        sos = butter(4, [lo, min(hi, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
        z = _robust_z(sosfiltfilt(sos, data[idx].mean(axis=0)))
        sign = 1.0 if z[int(np.argmax(np.abs(z)))] >= 0 else -1.0
        peaks, _ = find_peaks(sign * z, height=thr, distance=max(1, int(0.3 * fs)))
        mask = np.zeros(data.shape[1], dtype=bool)
        half = int(0.25 * fs)
        for p in peaks:
            mask[max(0, p - half):p + half] = True
        pad = 0
    spans = _mask_to_spans(mask, pad)
    prior = sorted((float(a), float(b)) for a, b in (out["meta"].get("rejected_intervals") or []))
    out["meta"]["bad_spans"] = list(out["meta"].get("bad_spans") or []) + [
        [round(_to_original_seconds(a / fs, prior), 6), round(_to_original_seconds(b / fs, prior), 6)]
        for a, b in spans]
    total = sum(b - a for a, b in spans) / fs
    print("[detect_artifact_spans] {}: {} span(s), {:.1f} s".format(method, len(spans), total))
    frac = total * fs / max(1, data.shape[1])
    if frac > 0.10:
        _warn_meta(out["meta"], "[detect_artifact_spans] {} marked {:.0%} of the recording - trials "
                   "overlapping these spans are rejected; raise threshold (now {}) if that is "
                   "too many".format(method, frac, thr))
    return _applied(out, op, method=method, threshold=thr, n_spans=len(spans), total_s=round(total, 3))


def _event_segments(meta, label, window_ms, fs, n):
    ann = meta.get("annotations") or {}
    a_ms, b_ms = _parse_band(window_ms, (-5.0, 10.0))
    segs = []
    for onset, desc in zip(ann.get("onset") or [], ann.get("description") or []):
        if str(desc) == label:
            segs.append([int(round((float(onset) + a_ms / 1000.0) * fs)),
                         int(round((float(onset) + b_ms / 1000.0) * fs))])
    return segs


def op_interpolate_artifact(d, param):
    """Replace marked spans (``bad_spans``) or windows around an event label by
    per-channel interpolation between the neighbouring clean samples.

    param: ``bad_spans`` | ``<event_label>``, ``window_ms=a~b`` (event mode,
    default -5~10), ``method=linear|pchip``, ``channels=<a>|<b>`` (default:
    signal channels).
    """
    op = "interpolate_artifact"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("spans",), {"spans": "bad_spans", "window_ms": "-5~10",
                                        "method": "linear", "channels": ""}, out["meta"], op)
    data = np.array(d["data"], dtype=np.float64, copy=True)
    fs = float(d.get("frequency") or 0.0)
    n = data.shape[1]
    if cfg["spans"] == "bad_spans":
        cur = spans_to_current(out["meta"].get("bad_spans"), out["meta"].get("rejected_intervals"))
        segs = [[int(round(a * fs)), int(round(b * fs))] for a, b in cur]
    else:
        segs = _event_segments(out["meta"], cfg["spans"], cfg["window_ms"], fs, n)
    segs = [[max(1, a), min(n - 1, b)] for a, b in segs]
    segs = [s for s in segs if s[1] > s[0]]
    if not segs:
        return _not_applied(d, op, "no_segments",
                            "no bad_spans / no '{}' events to interpolate".format(cfg["spans"]))
    if cfg["channels"]:
        wanted = {c.strip().lower() for c in cfg["channels"].split("|")}
        rows = [i for i, c in enumerate(d["channels"]) if c.lower() in wanted]
    else:
        rows = _data_rows(d)
    method = (cfg["method"] or "linear").strip().lower()
    if method not in ("linear", "pchip"):
        _warn_meta(out["meta"], "[interpolate_artifact] unknown method {!r}; falling back to 'linear'".format(method))
        method = "linear"
    for a, b in segs:
        t = np.arange(a, b)
        if method == "pchip":
            from scipy.interpolate import PchipInterpolator
            xs = np.concatenate([np.arange(max(0, a - 5), a), np.arange(b, min(n, b + 5))])
            for r in rows:
                data[r, a:b] = PchipInterpolator(xs, data[r, xs])(t)
        else:
            for r in rows:
                data[r, a:b] = np.interp(t, [a - 1, b], [data[r, a - 1], data[r, b]])
    out["data"] = data.astype(np.float32)
    total = sum(b - a for a, b in segs) / fs
    return _applied(out, op, n_segments=len(segs), total_s=round(total, 3), method=method)


def _asr_calibrate(x, fs, k, win, calib_s):
    """Mixing matrix ``M`` and threshold operator ``T`` from the cleanest 1-s
    windows of ``x`` (n_ch, n), or None when too little clean data exists."""
    w = int(fs)
    nw = x.shape[1] // w
    rms = np.sqrt(np.mean(x[:, :nw * w].reshape(x.shape[0], nw, w) ** 2, axis=2))
    z = np.stack([_robust_z(r) for r in rms])
    clean = np.flatnonzero(((z > -3.5) & (z < 5.0)).all(axis=0))[:int(calib_s)]
    if clean.size < 15:
        return None
    calib = np.concatenate([x[:, j * w:(j + 1) * w] for j in clean], axis=1)
    cov = calib @ calib.T / calib.shape[1]
    evals, evecs = np.linalg.eigh(cov)
    m = evecs @ np.diag(np.sqrt(np.clip(evals, 0, None))) @ evecs.T
    y = evecs.T @ calib
    nwin = y.shape[1] // win
    comp_rms = np.sqrt(np.mean(y[:, :nwin * win].reshape(y.shape[0], nwin, win) ** 2, axis=2))
    mu = np.median(comp_rms, axis=1)
    sd = 1.4826 * np.median(np.abs(comp_rms - mu[:, None]), axis=1)
    t = np.diag(mu + k * sd) @ evecs.T
    return m, t, clean.size


def op_asr(d, param):
    """Artifact Subspace Reconstruction (Mullen et al. 2015).

    param: ``k=20,window_s=0.5,calib_s=60``. Calibrates on the cleanest
    1-s windows (per-channel RMS robust z within [-3.5, 5]); in each sliding
    window, principal components whose variance exceeds the calibrated
    threshold are reconstructed from the remaining ones. Windows are blended
    with a Hann overlap-add; untouched windows are returned bit-for-bit.
    """
    op = "asr"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("k",), {"k": "20", "window_s": "0.5", "calib_s": "60"},
                    out["meta"], op)
    k, win_s, calib_s = float(cfg["k"]), float(cfg["window_s"]), float(cfg["calib_s"])
    fs = float(d.get("frequency") or 0.0)
    data = np.asarray(d["data"], dtype=np.float64)
    if data.ndim != 2 or fs <= 0:
        return _not_applied(d, op, "bad_shape", "needs (n_channels, n_samples) data and a rate")
    n = data.shape[1]
    if n / fs < max(calib_s, 30.0):
        return _not_applied(d, op, "recording_too_short",
                            "ASR calibrates on >= {:.0f} s; use reject_bad_segments or clip".format(
                                max(calib_s, 30.0)))
    rows = _data_rows(d)
    x = data[rows]
    center = np.median(x, axis=1, keepdims=True)
    xc = x - center
    win = max(4, int(round(win_s * fs)))
    cal = _asr_calibrate(xc, fs, k, win, calib_s)
    if cal is None:
        return _not_applied(d, op, "no_clean_calibration_data",
                            "fewer than 15 clean seconds; check the recording or raise k")
    m, t, n_calib = cal
    n_ch = xc.shape[0]
    max_drop = int(0.66 * n_ch)
    hop = max(1, win // 2)
    xp = np.pad(xc, ((0, 0), (win, win)), mode="reflect")
    hann = np.hanning(win + 2)[1:-1]
    acc = np.zeros_like(xp)
    wsum = np.zeros(xp.shape[1])
    n_win = n_fix = 0
    for s in range(0, xp.shape[1] - win + 1, hop):
        seg = xp[:, s:s + win]
        dw, vw = np.linalg.eigh(seg @ seg.T / win)
        keep = dw < np.sum((t @ vw) ** 2, axis=0)
        keep[:n_ch - max_drop] = True
        n_win += 1
        if not keep.all():
            n_fix += 1
            r = m @ np.linalg.pinv(keep[:, None] * (vw.T @ m)) @ vw.T
            seg = r @ seg
        acc[:, s:s + win] += seg * hann
        wsum[s:s + win] += hann
    cleaned = acc[:, win:win + n] / np.where(wsum[win:win + n] > 0, wsum[win:win + n], 1.0)
    new = np.array(data, copy=True)
    new[rows] = cleaned + center
    out["data"] = new.astype(np.float32)
    frac = n_fix / max(1, n_win)
    print("[asr] k={} repaired {:.1%} of windows (calibration {} s)".format(k, frac, n_calib))
    return _applied(out, op, k=k, calib_s_used=int(n_calib), repaired_frac=round(frac, 4))


def _ssp(d, op, kind, param):
    import mne
    out0 = _copy_d(d)
    cfg = _parse_kv(param, ("n_eeg",), {"n_eeg": "1", "n_grad": "1", "n_mag": "1"}, out0["meta"], op)
    channels = list(d["channels"])
    types = _ch_types(d)
    if kind == "eog":
        ref = resolve_eog_reference(channels, types)
        idx = list(ref.get("blink_indices") or ref.get("indices") or [])
        if ref.get("source") is None or not idx:
            return _not_applied(d, op, "no_ocular_reference",
                                "no EOG or frontal-pole channel to find blinks on")
        ch_name, reference = channels[idx[0]], [channels[i] for i in idx]
    else:
        ecg = [c for c, t in zip(channels, types) if t == "ecg"]
        if ecg:
            ch_name, reference = ecg[0], ecg[:1]
        elif {"mag", "grad"} & set(types):
            ch_name, reference = None, ["synthetic_from_meg"]
        else:
            return _not_applied(d, op, "no_ecg_channel",
                                "EEG without an ECG channel cannot locate heartbeats")
    compute = (mne.preprocessing.compute_proj_eog if kind == "eog"
               else mne.preprocessing.compute_proj_ecg)

    def fn(raw):
        projs, _events = compute(raw, ch_name=ch_name, n_eeg=int(cfg["n_eeg"]),
                                 n_grad=int(cfg["n_grad"]), n_mag=int(cfg["n_mag"]),
                                 reject=None, no_proj=True, average=True, verbose="ERROR")
        if not projs:
            raise RuntimeError("no projector computed")
        raw.add_proj(projs)
        raw.apply_proj(verbose="ERROR")
        cols = sorted({c for p in projs for c in p["data"]["col_names"]})
        return {"n_proj": len(projs), "reference": reference, "_cols": cols}

    try:
        out = _mne_apply(out0, op, fn)
    except Exception as exc:
        return _not_applied(d, op, "projection_failed",
                            "{} (too few {} events?)".format(exc, "blink" if kind == "eog" else "QRS"))
    rec = out["meta"][op]
    cols = rec.pop("_cols")
    out["meta"]["op_decisions"][op] = rec
    note_rank_reducer(out, op, rec["n_proj"], channels=[c for c in out["channels"] if c in cols])
    print("[{}] {} projector(s) from {}".format(op, rec["n_proj"], reference))
    return out


def op_ssp_eog(d, param):
    """Remove ocular artifacts with SSP projectors built from blink epochs
    (``ssp_eog:n_eeg=1``). The blink reference comes from the shared
    ocular-reference resolver (EOG channel, else frontal pole)."""
    return _ssp(d, "ssp_eog", "eog", param)


def op_ssp_ecg(d, param):
    """Remove cardiac artifacts with SSP projectors built from QRS epochs
    (``ssp_ecg:n_eeg=1``). Needs an ECG channel, or MEG to synthesise one."""
    return _ssp(d, "ssp_ecg", "ecg", param)


def op_overlap_regression(d, param):
    """Overlapping-response regression (rERP deconvolution).

    param: ``regressors=<a>|<b>,subtract=<a>,window=a~b`` (seconds, default
    -0.1~0.6). One FIR regressor per event type and lag is fitted to every
    signal channel by least squares; the modelled responses of the
    ``subtract`` types (default: all regressors) are removed.
    """
    op = "overlap_regression"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("regressors",), {"regressors": "", "subtract": "",
                                             "window": "-0.1~0.6"}, out["meta"], op)
    regs = [r for r in cfg["regressors"].split("|") if r]
    if not regs:
        return _not_applied(d, op, "no_regressors", "name event types: regressors=<a>|<b>")
    sub = [r for r in (cfg["subtract"].split("|") if cfg["subtract"] else regs) if r]
    fs = float(d.get("frequency") or 0.0)
    data = np.asarray(d["data"], dtype=np.float64)
    n = data.shape[1]
    a, b = _parse_band(cfg["window"], (-0.1, 0.6))
    lags = np.arange(int(round(a * fs)), int(round(b * fs)) + 1)
    ann = out["meta"].get("annotations") or {}
    onsets = {r: [int(round(float(o) * fs)) for o, desc in
                  zip(ann.get("onset") or [], ann.get("description") or []) if str(desc) == r]
              for r in regs}
    n_events = sum(len(v) for v in onsets.values())
    if n_events == 0:
        return _not_applied(d, op, "no_events", "none of {} occurs in the annotations".format(regs))
    from scipy.sparse import coo_matrix
    rr, cc = [], []
    for ri, r in enumerate(regs):
        for o in onsets[r]:
            for li, lag in enumerate(lags):
                t = o + lag
                if 0 <= t < n:
                    rr.append(t)
                    cc.append(ri * lags.size + li)
    x = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, len(regs) * lags.size)).tocsr()
    rows = _data_rows(d)
    xtx = (x.T @ x).toarray()
    xty = x.T @ data[rows].T
    beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    cols = np.concatenate([np.arange(ri * lags.size, (ri + 1) * lags.size)
                           for ri, r in enumerate(regs) if r in sub])
    new = np.array(data, copy=True)
    new[rows] = data[rows] - (x[:, cols] @ beta[cols]).T
    out["data"] = new.astype(np.float32)
    return _applied(out, op, regressors=regs, subtract=sub, n_events=n_events,
                    window_s=[a, b])
# --- ops_artifact: end ---
