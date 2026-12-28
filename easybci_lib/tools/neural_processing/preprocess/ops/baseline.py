"""Epoch baseline correction for the AI_ready epochs (trial stage).

Pure numpy. The generated ``build_ai_ready.py`` inlines the source between
the ``# --- ops_baseline:`` markers; the plan-time step parser imports the
same functions.
"""
# --- ops_baseline: begin ---
import numpy as _bl_np

BASELINE_MODES = ("mean", "median", "zscore", "ratio", "percent")


def parse_baseline_param(param):
    """``mode,tmin,tmax`` -> ``{"mode", "tmin", "tmax"}`` (``null`` / empty
    tmin = epoch start). Defaults ``mean,None,0``; an unknown mode raises."""
    toks = [t.strip() for t in str(param or "").split(",")]
    toks += [""] * (3 - len(toks))
    mode = toks[0] or "mean"
    if mode not in BASELINE_MODES:
        raise ValueError("baseline_correct mode {!r}; expected one of {}".format(mode, BASELINE_MODES))

    def _t(v, default):
        if v.lower() in ("", "null", "none"):
            return default
        return float(v)

    return {"mode": mode, "tmin": _t(toks[1], None), "tmax": _t(toks[2], 0.0)}


def apply_baseline(epochs, fs, epoch_tmin, cfg):
    """Baseline-correct ``(n_trials, n_ch, n_times)`` epochs starting at
    ``epoch_tmin`` seconds relative to the event. Returns ``(new, status)``;
    the input is never modified."""
    ep = _bl_np.asarray(epochs)
    n_t = ep.shape[-1]
    t_lo = float(epoch_tmin) if cfg.get("tmin") is None else float(cfg["tmin"])
    t_hi = float(cfg.get("tmax") if cfg.get("tmax") is not None else 0.0)
    a = max(0, int(round((t_lo - float(epoch_tmin)) * fs)))
    b = min(n_t, int(round((t_hi - float(epoch_tmin)) * fs)))
    window = [round(t_lo, 6), round(t_hi, 6)]
    if b <= a:
        return ep, {"status": "not_applied", "reason": "baseline_outside_epoch", "window_s": window}
    x = ep.astype(_bl_np.float64)
    base = x[..., a:b]
    mode = cfg.get("mode", "mean")
    if mode == "median":
        out = x - _bl_np.median(base, axis=-1, keepdims=True)
    else:
        mu = base.mean(axis=-1, keepdims=True)
        if mode == "mean":
            out = x - mu
        elif mode == "zscore":
            sd = base.std(axis=-1, keepdims=True)
            out = (x - mu) / _bl_np.where(sd > 0, sd, 1.0)
        else:
            safe = _bl_np.where(mu != 0, mu, 1.0)
            out = x / safe if mode == "ratio" else (x - mu) / safe * 100.0
    return out.astype(_bl_np.float32), {"status": "applied", "mode": mode, "window_s": window}
# --- ops_baseline: end ---


def inline_source() -> str:
    """Module source between the inline markers (for codegen embedding)."""
    import inspect
    import sys

    src = inspect.getsource(sys.modules[__name__])
    begin = src.index("# --- ops_baseline: begin ---")
    end = src.index("# --- ops_baseline: end ---") + len("# --- ops_baseline: end ---")
    return src[begin:end] + "\n"
