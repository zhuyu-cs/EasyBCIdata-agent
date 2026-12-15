"""Time-axis executor: crop the continuous recording to a time range."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _copy_d,
    _excise_spans,
    _not_applied,
    _parse_kv,
)

# --- ops_timeaxis: begin ---
import numpy as np


def _current_seconds(t, prior):
    """Map an original-timeline time onto the current (excised) timeline;
    None when it falls inside an excised interval."""
    shift = 0.0
    for a, b in prior:
        if b <= t:
            shift += b - a
        elif a <= t:
            return None
    return t - shift


def op_crop(d, param):
    """Keep only ``[tmin, tmax]`` seconds of the continuous recording.

    param: ``tmin,tmax`` (+ ``anchor=recording_start|first_event|last_event``;
    times are relative to the anchor). The removed head and tail are recorded
    as excisions, so events and bad spans are remapped like after
    ``reject_bad_segments:action=drop``. Cropping epochs is not a step — the
    epoch window is a plan decision (``revise_proposal(epoch_window=...)``).
    """
    op = "crop"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("tmin", "tmax"), {"tmin": "0", "tmax": "", "anchor": "recording_start",
                                              "level": "raw"}, out["meta"], op)
    if cfg["level"] != "raw":
        return _not_applied(d, op, "epoch_level_crop",
                            "the epoch window is a plan decision — change it with "
                            "revise_proposal(epoch_window=...)")
    fs = float(d.get("frequency") or 0.0)
    data = np.asarray(d["data"])
    n = data.shape[1]
    prior = sorted((float(a), float(b)) for a, b in (out["meta"].get("rejected_intervals") or []))
    anchor = cfg["anchor"]
    if anchor == "recording_start":
        t0 = 0.0
    elif anchor in ("first_event", "last_event"):
        ann = out["meta"].get("annotations") or {}
        cur = [c for c in (_current_seconds(float(o), prior) for o in ann.get("onset") or [])
               if c is not None]
        if not cur:
            return _not_applied(d, op, "no_events", "anchor={} needs events in the recording".format(anchor))
        t0 = min(cur) if anchor == "first_event" else max(cur)
    else:
        return _not_applied(d, op, "unknown_anchor",
                            "anchor is recording_start, first_event or last_event")
    a = max(0.0, t0 + float(cfg["tmin"]))
    b = min(n / fs, t0 + float(cfg["tmax"])) if cfg["tmax"] else n / fs
    ia, ib = int(round(a * fs)), int(round(b * fs))
    if ib <= ia:
        return _not_applied(d, op, "empty_range",
                            "[{}, {}] s is outside the {:.1f}-s recording".format(
                                cfg["tmin"], cfg["tmax"], n / fs))
    spans = [s for s in ([0, ia], [ib, n]) if s[1] > s[0]]
    if spans:
        _excise_spans(out, data, spans, fs)
    print("[crop] kept {:.3f}-{:.3f} s ({})".format(a, b, anchor))
    return _applied(out, op, kept_s=[round(a, 6), round(b, 6)], anchor=anchor)
# --- ops_timeaxis: end ---
