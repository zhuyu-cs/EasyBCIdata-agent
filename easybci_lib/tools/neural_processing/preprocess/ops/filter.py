"""Filter executors: ZapLine line-noise removal, harmonic comb notch,
detrending and kernel smoothing (zero-phase or causal)."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _copy_d,
    _data_rows,
    _detect_powerline_hz,
    _not_applied,
    _parse_kv,
    _warn_meta,
)

# --- ops_filter: begin ---
import numpy as np


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _line_power_db(x, fs, f):
    spec = np.abs(np.fft.rfft(x.mean(axis=0))) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    sel = np.abs(freqs - f) <= 0.5
    return 10 * np.log10(spec[sel].mean() + 1e-30)


def _peak_above_floor_db(x, fs, f):
    """Channel-averaged Welch peak at ``f`` over the median of the 2~6 Hz flanks
    (dB); ~0 means the line is gone."""
    from scipy.signal import welch
    fr, p = welch(x, fs=fs, nperseg=int(min(x.shape[1], 4 * fs)), axis=1)
    p = p.mean(axis=0)
    peak = p[np.abs(fr - f) <= 0.5]
    flank = p[(np.abs(fr - f) > 2.0) & (np.abs(fr - f) <= 6.0)]
    if not peak.size or not flank.size:
        return None
    return float(10 * np.log10(peak.max() / max(np.median(flank), 1e-30)))


def _zapline_n_outliers(scores, max_k):
    """Leading DSS scores that stand out: iteratively, the top score counts when it
    exceeds mean + 3 sd of the scores after it (at least 1, at most ``max_k``)."""
    k = 0
    while k < max_k and len(scores) - k > 2:
        rest = scores[k + 1:]
        if scores[k] > rest.mean() + 3.0 * rest.std():
            k += 1
        else:
            break
    return max(1, k)


def op_zapline(d, param):
    """ZapLine (de Cheveigné 2020): remove power-line noise and harmonics with
    a spatial filter instead of a notch.

    param: ``f_line=auto|<hz>,n_remove=auto|<k>,n_harmonics=0`` (0 = every
    harmonic below Nyquist). The data are split by a period-length moving
    average into a line-free smooth part and a residual; the residual is
    PCA-whitened, a DSS biased to the line frequency and its harmonics finds
    the line components, and the top ``n_remove`` are regressed out of the
    residual. ``auto`` (ZapLine-plus) removes every component whose DSS score
    is an outlier (> mean + 3 sd of the remaining scores), at most n_ch / 5.
    """
    op = "zapline"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("f_line", "n_remove"), {"f_line": "auto", "n_remove": "auto", "n_harmonics": "0"},
                    out["meta"], op)
    fs = float(d.get("frequency") or 0.0)
    data = np.asarray(d["data"], dtype=np.float64)
    if data.ndim != 2 or fs <= 0:
        return _not_applied(d, op, "bad_shape", "needs (n_channels, n_samples) data and a rate")
    if cfg["f_line"] == "auto":
        found = _detect_powerline_hz(data, fs)
        if not found:
            return _not_applied(d, op, "no_line_noise_detected",
                                "no mains peak in 48-62 Hz; pass f_line=<hz> explicitly")
        f_line = float(found[0])
    else:
        f_line = float(cfg["f_line"])
    if f_line >= fs / 2:
        return _not_applied(d, op, "line_above_nyquist", "f_line must be below fs/2")
    rows = _data_rows(d)
    x = data[rows]
    n = x.shape[1]
    period = fs / f_line
    k = int(np.floor(period))
    kernel = np.ones(k + 1)
    kernel[-1] = period - k
    kernel /= kernel.sum()
    from scipy.ndimage import convolve1d
    smooth = convolve1d(x, kernel, axis=1, mode="nearest")
    resid = x - smooth
    c0 = resid @ resid.T / n
    ev, evec = np.linalg.eigh(c0)
    keep = ev > ev.max() * 1e-12
    w = evec[:, keep] / np.sqrt(ev[keep])
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    n_h = int(cfg["n_harmonics"]) or int((fs / 2) // f_line)
    mask = np.zeros(freqs.size, dtype=bool)
    for h in range(1, n_h + 1):
        mask |= np.abs(freqs - h * f_line) <= 1.0
    white = w.T @ resid
    biased = np.fft.irfft(np.fft.rfft(white, axis=1) * mask, n=n, axis=1)
    ev1, evec1 = np.linalg.eigh(biased @ biased.T / n)
    if str(cfg["n_remove"]).strip().lower() == "auto":
        n_remove = _zapline_n_outliers(ev1[::-1], max(1, len(rows) // 5))
    else:
        n_remove = max(1, int(cfg["n_remove"]))
    q = evec1[:, ::-1][:, :n_remove]
    z = q.T @ white
    a = resid @ z.T @ np.linalg.pinv(z @ z.T)
    cleaned = smooth + resid - a @ z
    before = _line_power_db(x, fs, f_line)
    after = _line_power_db(cleaned, fs, f_line)
    new = np.array(data, copy=True)
    new[rows] = cleaned
    out["data"] = new.astype(np.float32)
    residual = _peak_above_floor_db(cleaned, fs, f_line)
    print("[zapline] {} Hz, removed {} component(s), line power -{:.1f} dB, residual peak "
          "{} dB above floor".format(f_line, n_remove, before - after,
                                     "?" if residual is None else round(residual, 1)))
    if residual is not None and residual > 3.0:
        _warn_meta(out["meta"], "[zapline] line peak still {:.1f} dB above the floor after removing "
                   "{} component(s) - raise n_remove".format(residual, n_remove))
    return _applied(out, op, f_line=f_line, n_remove=n_remove,
                    power_removed_db=round(float(before - after), 2),
                    residual_peak_db=None if residual is None else round(residual, 2))


def op_comb_filter(d, param):
    """Cascade of IIR notches at ``f0`` and its harmonics.

    param: ``f0,n_harmonics`` (+ ``q=30``, ``causal=0|1``); harmonics at or
    above 0.95 x Nyquist are skipped. ``causal=1`` filters forward only.
    """
    op = "comb_filter"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("f0", "n_harmonics"),
                    {"f0": "50", "n_harmonics": "3", "q": "30", "causal": "0"}, out["meta"], op)
    from scipy.signal import iirnotch, sosfilt, sosfiltfilt, tf2sos
    fs = float(d.get("frequency") or 0.0)
    f0, n_h, q = float(cfg["f0"]), int(cfg["n_harmonics"]), float(cfg["q"])
    harmonics = [h * f0 for h in range(1, n_h + 1) if h * f0 < 0.95 * fs / 2]
    if not harmonics:
        return _not_applied(d, op, "above_nyquist", "f0 must be below 0.95 x fs/2")
    sos = np.vstack([tf2sos(*iirnotch(f, q, fs)) for f in harmonics])
    causal = _truthy(cfg["causal"])
    rows = _data_rows(d)
    new = np.array(d["data"], dtype=np.float64, copy=True)
    new[rows] = (sosfilt if causal else sosfiltfilt)(sos, new[rows], axis=1)
    out["data"] = new.astype(np.float32)
    return _applied(out, op, f0=f0, harmonics=harmonics, causal=causal)


def op_detrend(d, param):
    """Remove a per-channel trend: ``linear`` (default) | ``constant`` | ``poly=<order>``."""
    op = "detrend"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("mode",), {"mode": "linear", "poly": ""}, out["meta"], op)
    rows = _data_rows(d)
    new = np.array(d["data"], dtype=np.float64, copy=True)
    if cfg["poly"]:
        order = int(cfg["poly"])
        t = np.linspace(-1.0, 1.0, new.shape[1])
        coef = np.polynomial.polynomial.polyfit(t, new[rows].T, order)
        new[rows] -= np.polynomial.polynomial.polyval(t, coef)
        mode = "poly{}".format(order)
    else:
        mode = cfg["mode"]
        if mode not in ("linear", "constant"):
            return _not_applied(d, op, "unknown_mode", "use linear, constant or poly=<order>")
        from scipy.signal import detrend
        new[rows] = detrend(new[rows], axis=1, type=mode)
    out["data"] = new.astype(np.float32)
    return _applied(out, op, mode=mode)


def op_smooth(d, param):
    """Kernel smoothing of each signal channel.

    param: ``method=boxcar|gauss|savgol,win_ms=50,causal=0|1``. Zero-phase by
    default (centred kernel); ``causal=1`` uses only current and past samples
    (boxcar / gauss) for online use. Savitzky-Golay has no causal form.
    """
    op = "smooth"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("method",), {"method": "boxcar", "win_ms": "50", "causal": "0"},
                    out["meta"], op)
    fs = float(d.get("frequency") or 0.0)
    method, causal = cfg["method"], _truthy(cfg["causal"])
    w = max(3, int(round(float(cfg["win_ms"]) * fs / 1000.0)))
    w += 1 - w % 2
    if method == "savgol" and causal:
        return _not_applied(d, op, "savgol_not_causal", "use method=boxcar or gauss with causal=1")
    if method not in ("boxcar", "gauss", "savgol"):
        return _not_applied(d, op, "unknown_method", "method is boxcar, gauss or savgol")
    rows = _data_rows(d)
    new = np.array(d["data"], dtype=np.float64, copy=True)
    if method == "savgol":
        from scipy.signal import savgol_filter
        new[rows] = savgol_filter(new[rows], w, 2, axis=1)
    else:
        if method == "boxcar":
            kernel = np.ones(w)
        else:
            t = np.arange(w) - (w - 1) / 2.0
            kernel = np.exp(-0.5 * (t / (w / 6.0)) ** 2)
        kernel /= kernel.sum()
        if causal:
            from scipy.signal import lfilter
            new[rows] = lfilter(kernel, [1.0], new[rows], axis=1)
        else:
            from scipy.ndimage import convolve1d
            new[rows] = convolve1d(new[rows], kernel, axis=1, mode="nearest")
    out["data"] = new.astype(np.float32)
    return _applied(out, op, method=method, win_ms=float(cfg["win_ms"]), causal=causal)
# --- ops_filter: end ---
