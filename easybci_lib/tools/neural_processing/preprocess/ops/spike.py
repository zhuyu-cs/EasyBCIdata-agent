"""Post-sort extracellular unit quality control executors."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _copy_d,
    _not_applied,
    _parse_kv,
    _warn_meta,
)

# --- ops_spike: begin ---
import numpy as np


def _estimate_amplitude_cutoff(amps):
    """Estimate fraction of spikes missed below detection threshold via tail symmetry.

    Returns a float in [0.0, 0.5], or None when amplitudes are absent/insufficient.
    """
    arr = np.asarray(amps, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return None
    # Work with positive spike magnitudes so negative-going deflections behave identically.
    if float(np.median(arr)) < 0.0:
        arr = -arr
    n_bins = min(500, max(10, int(arr.size // 5)))
    hist, edges = np.histogram(arr, bins=n_bins)
    if hist.sum() == 0:
        return None
    peak_idx = int(np.argmax(hist))
    # Lower tail height at cutoff bin vs upper tail at symmetric height from peak.
    # If the mode itself sits at bin 0 (peak_idx == 0), the distribution is cut
    # at/past its peak so at least half the spikes are missed (cutoff = 0.5).
    if peak_idx <= 0:
        return 0.5
    edge_val = float(hist[0])
    upper = hist[peak_idx:]
    below = np.where(upper <= edge_val)[0]
    if below.size == 0:
        return 0.5
    sym_idx = peak_idx + int(below[0])
    tail_frac = float(hist[sym_idx:].sum()) / float(hist.sum())
    return float(min(0.5, max(0.0, tail_frac)))


def op_unit_qc(d, param):
    """Post-sort unit QC: ISI violation rate, presence ratio, amplitude cutoff.

    Operates on sorted ``spike_times`` (``d["spike_times"]`` or
    ``d["meta"]["spike_times"]``) and optional ``spike_amplitudes``. Never
    replaces an external spike sorter; when ``spike_times`` is missing, returns
    ``status: not_applied`` with an explicit hint.

    param keys:
        refractory_ms (float, default 1.5)
        max_isi_viol (float, default 0.05)
        min_presence (float, default 0.5)
        n_bins (int, default 100)
        max_amp_cutoff (float, default 0.1)
        action (``mark`` | ``filter``, default ``mark``)
    """
    out = _copy_d(d)
    cfg = _parse_kv(
        param,
        (),
        {
            "refractory_ms": "1.5",
            "max_isi_viol": "0.05",
            "min_presence": "0.5",
            "n_bins": "100",
            "max_amp_cutoff": "0.1",
            "action": "mark",
        },
        out["meta"],
        "unit_qc",
    )

    spike_times = d.get("spike_times")
    if spike_times is None:
        spike_times = (d.get("meta") or {}).get("spike_times")
    if not isinstance(spike_times, (list, tuple)) or len(spike_times) == 0:
        return _not_applied(
            d,
            "unit_qc",
            "no_spike_times",
            "unit_qc requires sorted spike_times from an external sorter (e.g. Kilosort/SpikeInterface)",
        )

    spike_amps = d.get("spike_amplitudes")
    if spike_amps is None:
        spike_amps = (d.get("meta") or {}).get("spike_amplitudes")

    refractory_s = max(1e-6, float(cfg["refractory_ms"]) / 1000.0)
    max_isi_viol = float(cfg["max_isi_viol"])
    min_presence = float(cfg["min_presence"])
    n_bins = max(2, int(float(cfg["n_bins"])))
    max_amp_cutoff = float(cfg["max_amp_cutoff"])
    action = (cfg["action"] or "mark").strip().lower()
    if action not in ("mark", "filter"):
        _warn_meta(out["meta"], "[unit_qc] unknown action {!r}; falling back to 'mark'".format(action))
        action = "mark"

    # Determine recording duration from continuous array if present, else spike span.
    sfreq = float(d.get("frequency") or d.get("sfreq") or (d.get("meta") or {}).get("sfreq") or 0.0)
    data_arr = d.get("data")
    t_start = 0.0
    t_end = 0.0
    if data_arr is not None and getattr(data_arr, "ndim", 0) == 2 and sfreq > 0:
        t_end = float(data_arr.shape[1]) / sfreq
    all_max = 0.0
    all_min = float("inf")
    for st in spike_times:
        arr = np.asarray(st, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            all_max = max(all_max, float(arr.max()))
            all_min = min(all_min, float(arr.min()))
    if all_max > t_end:
        t_end = all_max
    if t_end <= t_start:
        t_start = all_min if np.isfinite(all_min) else 0.0
        t_end = max(t_start + 1.0, all_max)

    bin_edges = np.linspace(t_start, t_end, n_bins + 1)
    unit_rows = []
    kept_indices = []
    any_amp = False

    for idx, st_raw in enumerate(spike_times):
        st = np.sort(np.asarray(st_raw, dtype=np.float64))
        st = st[np.isfinite(st)]
        n_spikes = int(st.size)

        if n_spikes >= 2:
            isis = np.diff(st)
            isi_viol = float(np.mean(isis < refractory_s))
        else:
            isi_viol = 0.0

        if n_spikes > 0:
            counts, _ = np.histogram(st, bins=bin_edges)
            presence = float(np.mean(counts > 0))
        else:
            presence = 0.0

        amp_cutoff = None
        if isinstance(spike_amps, (list, tuple)) and idx < len(spike_amps) and spike_amps[idx] is not None:
            amp_cutoff = _estimate_amplitude_cutoff(spike_amps[idx])
            if amp_cutoff is not None:
                any_amp = True

        fail_reasons = []
        if n_spikes < 2:
            fail_reasons.append("insufficient_spikes")
        if isi_viol > max_isi_viol:
            fail_reasons.append("isi_violation")
        if presence < min_presence:
            fail_reasons.append("low_presence")
        if amp_cutoff is not None and amp_cutoff > max_amp_cutoff:
            fail_reasons.append("high_amplitude_cutoff")

        label = "good" if not fail_reasons else "noise"
        if label == "good":
            kept_indices.append(idx)

        unit_rows.append({
            "unit_id": idx,
            "n_spikes": n_spikes,
            "isi_violation_rate": round(isi_viol, 6),
            "presence_ratio": round(presence, 6),
            "amplitude_cutoff": round(amp_cutoff, 6) if amp_cutoff is not None else None,
            "qc_label": label,
            "fail_reasons": fail_reasons,
        })

    skipped_metrics = [] if any_amp else ["amplitude_cutoff"]
    if action == "filter":
        filtered_st = [spike_times[i] for i in kept_indices]
        out["spike_times"] = filtered_st
        if "spike_times" in out["meta"]:
            out["meta"]["spike_times"] = filtered_st
        if isinstance(spike_amps, (list, tuple)):
            filtered_amps = [spike_amps[i] for i in kept_indices if i < len(spike_amps)]
            out["spike_amplitudes"] = filtered_amps
            if "spike_amplitudes" in out["meta"]:
                out["meta"]["spike_amplitudes"] = filtered_amps
        exported_rows = [unit_rows[i] for i in kept_indices]
    else:
        exported_rows = unit_rows

    thresholds = {
        "refractory_ms": float(cfg["refractory_ms"]),
        "max_isi_viol": max_isi_viol,
        "min_presence": min_presence,
        "max_amp_cutoff": max_amp_cutoff,
    }
    return _applied(
        out,
        "unit_qc",
        action=action,
        n_units_total=len(unit_rows),
        n_units_good=len(kept_indices),
        n_units_noise=len(unit_rows) - len(kept_indices),
        thresholds=thresholds,
        skipped_metrics=skipped_metrics,
        units=exported_rows,
    )
# --- ops_spike: end ---
