"""Neurophysiological fidelity and over-cleaning detection.

Quantifies whether preprocessing preserved genuine neural structure rather than
destroying it through aggressive narrowband filtering, non-zero-phase lag, or
excessive component removal:
- Event-locked recordings: Top-K data-driven channel selection (no hardcoded
  channel or brain-region names) -> evoked SNR gain, peak latency shift (ms),
  and multiclass waveform separation retention.
- Continuous recordings: 1/f aperiodic spectral slope stability, spectral peak
  preservation, and broadband in-band power retention.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from easybci_lib.tools.neural_processing.quality.fidelity_registry import (
    FidelityMetricSpec,
    register_fidelity_metric,
)
from easybci_lib.tools.neural_processing.quality.metrics import (
    _line_noise_notch_mask,
    _multi_segment_welch_psd,
)


def _extract_evoked_epochs(
    data: np.ndarray,
    fs: float,
    events: List[Dict[str, Any]],
    tmin: float,
    tmax: float,
) -> Tuple[Optional[np.ndarray], List[str], int]:
    """Extract baseline-corrected epochs (n_trials, n_ch, n_t) and labels."""
    n_pre = max(2, int(round(max(0.0, -tmin) * fs)))
    n_post = max(2, int(round(max(0.05, tmax) * fs)))
    n_samp = data.shape[1]
    epochs, labels = [], []
    for ev in events:
        t = float(ev.get("onset_s", ev.get("onset", -1.0)))
        c = int(round(t * fs))
        s, e = c - n_pre, c + n_post
        if s < 0 or e > n_samp:
            continue
        seg = np.asarray(data[:, s:e], dtype=np.float64)
        if not np.isfinite(seg).all():
            continue
        seg = seg - np.mean(seg[:, :n_pre], axis=1, keepdims=True)
        epochs.append(seg)
        labels.append(str(ev.get("label", ev.get("code", "0"))))
    if len(epochs) < 4:
        return None, [], n_pre
    return np.stack(epochs, axis=0), labels, n_pre


def compute_evoked_fidelity(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    events: Iterable[Dict[str, Any]],
    epoch_window: Tuple[float, float] = (-0.2, 0.8),
) -> Dict[str, Any]:
    """Compare event-locked evoked SNR, peak latency shift, and class separation."""
    ev_list = list(events or [])
    if len(ev_list) < 4:
        return {"applicable": False, "reason": "fewer than 4 events"}

    tmin, tmax = float(epoch_window[0]), float(epoch_window[1])
    if tmin >= 0:
        tmin = -max(0.1, 0.2 * (tmax - tmin))
    ep_b, lab_b, n_pre_b = _extract_evoked_epochs(before, fs_before, ev_list, tmin, tmax)
    ep_a, lab_a, n_pre_a = _extract_evoked_epochs(after, fs_after, ev_list, tmin, tmax)
    if ep_b is None or ep_a is None:
        return {"applicable": False, "reason": "insufficient valid epochs"}

    n_ch = min(ep_b.shape[1], ep_a.shape[1])
    ev_b = np.mean(ep_b[:, :n_ch, :], axis=0)
    ev_a = np.mean(ep_a[:, :n_ch, :], axis=0)

    def _ch_snr(ev: np.ndarray, n_pre: int) -> np.ndarray:
        pre_rms = np.sqrt(np.sum(ev[:, :n_pre] ** 2, axis=1) / max(n_pre - 1, 1))
        post_rms = np.sqrt(np.mean(ev[:, n_pre:] ** 2, axis=1))
        return np.where(pre_rms > 1e-30, post_rms / pre_rms, 0.0)

    snr_ch_b = _ch_snr(ev_b, n_pre_b)
    snr_ch_a = _ch_snr(ev_a, n_pre_a)
    k = max(1, min(4, int(np.ceil(0.2 * n_ch))))
    # Select Top-K responsive channels from the raw baseline response (no anatomical hardcoding).
    top_idx = np.argsort(snr_ch_b)[-k:]
    evoked_snr_b = float(np.mean(snr_ch_b[top_idx]))
    evoked_snr_a = float(np.mean(snr_ch_a[top_idx]))
    snr_gain = evoked_snr_a - evoked_snr_b

    # Peak latency shift (ms) on the Top-K RMS envelope post-onset.
    env_b = np.sqrt(np.mean(ev_b[top_idx, n_pre_b:] ** 2, axis=0))
    env_a = np.sqrt(np.mean(ev_a[top_idx, n_pre_a:] ** 2, axis=0))
    peak_ms_b = (float(np.argmax(env_b)) / float(fs_before)) * 1000.0
    peak_ms_a = (float(np.argmax(env_a)) / float(fs_after)) * 1000.0
    latency_shift_ms = abs(peak_ms_a - peak_ms_b)

    # Waveform correlation of Top-K evoked envelopes (resampled to shared length).
    n_grid = min(env_b.size, env_a.size, 200)
    gb = np.interp(np.linspace(0, 1, n_grid), np.linspace(0, 1, env_b.size), env_b)
    ga = np.interp(np.linspace(0, 1, n_grid), np.linspace(0, 1, env_a.size), env_a)
    gb_c = gb - np.mean(gb)
    ga_c = ga - np.mean(ga)
    denom = float(np.linalg.norm(gb_c) * np.linalg.norm(ga_c))
    evoked_corr = float(max(0.0, np.dot(gb_c, ga_c) / denom)) if denom > 1e-30 else 1.0

    # Multiclass evoked separation retention (relative pairwise Euclidean distance).
    classes = sorted(set(lab_b) & set(lab_a))
    sep_retention: Optional[float] = None
    if len(classes) >= 2:
        def _mean_pair_dist(ep: np.ndarray, labs: List[str], n_pre: int) -> float:
            arr_labs = np.asarray(labs)
            protos = []
            for c in classes:
                m = arr_labs == c
                if m.any():
                    protos.append(np.mean(ep[m][:, top_idx, n_pre:], axis=0))
            if len(protos) < 2:
                return 0.0
            scale = float(np.sqrt(np.mean(ep[:, top_idx, :n_pre] ** 2))) + 1e-30
            dists = []
            for i in range(len(protos)):
                for j in range(i + 1, len(protos)):
                    dists.append(float(np.sqrt(np.mean((protos[i] - protos[j]) ** 2))) / scale)
            return float(np.mean(dists)) if dists else 0.0

        d_b = _mean_pair_dist(ep_b, lab_b, n_pre_b)
        d_a = _mean_pair_dist(ep_a, lab_a, n_pre_a)
        if d_b > 1e-12:
            sep_retention = float(np.clip(d_a / d_b, 0.0, 2.0))

    flags: List[str] = []
    # Latency tolerance scales with epoch duration and sampling interval so fast
    # electrophysiology (~12-16 ms on 0.8 s window) and slow hemodynamics (~200 ms
    # on 10 s window) are evaluated on their native timescale.
    post_dur_ms = max(tmax, 0.05) * 1000.0
    lat_tol_ms = max(2000.0 / max(float(fs_after), 1.0), min(500.0, max(12.0, 0.02 * post_dur_ms)))
    lat_span_ms = max(80.0, 0.15 * post_dur_ms)
    if latency_shift_ms > lat_tol_ms:
        flags.append("latency_shift_detected")
    if evoked_snr_b > 1.5 and evoked_snr_a < 0.55 * evoked_snr_b:
        flags.append("evoked_attenuated")
    if sep_retention is not None and sep_retention < 0.50:
        flags.append("class_separation_collapsed")

    # Composite evoked fidelity score in [0, 1]
    lat_score = float(np.clip(1.0 - max(0.0, latency_shift_ms - lat_tol_ms) / lat_span_ms, 0.0, 1.0))
    snr_ratio = float(np.clip(evoked_snr_a / max(evoked_snr_b, 1e-6), 0.0, 1.25)) / 1.25
    sep_score = float(np.clip(sep_retention, 0.0, 1.0)) if sep_retention is not None else evoked_corr
    score = float(np.clip(0.35 * lat_score + 0.30 * evoked_corr + 0.20 * snr_ratio + 0.15 * sep_score, 0.0, 1.0))

    return {
        "applicable": True,
        "evoked_snr_before": round(evoked_snr_b, 4),
        "evoked_snr_after": round(evoked_snr_a, 4),
        "evoked_snr_gain": round(snr_gain, 4),
        "peak_latency_before_ms": round(peak_ms_b, 2),
        "peak_latency_after_ms": round(peak_ms_a, 2),
        "peak_latency_shift_ms": round(latency_shift_ms, 2),
        "evoked_envelope_corr": round(evoked_corr, 4),
        "class_separation_retention": round(sep_retention, 4) if sep_retention is not None else None,
        "flags": flags,
        "score": round(score, 4),
    }


def compute_spectral_fidelity(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    *,
    freq_band: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Compare broadband 1/f aperiodic slope, spectral peak, and passband retention.

    Uses ``freq_band`` when supplied by modality knowledge; otherwise derives a
    Nyquist-relative broadband analysis span ``[max(df, 0.004*f_nyq), 0.35*f_nyq]``
    so optical/hemodynamic (~10 Hz), surface (~256 Hz), intracranial (~1 kHz),
    and action-potential (~30 kHz) recordings are evaluated on their own scale.
    """
    fb, pb = _multi_segment_welch_psd(before, fs_before)
    fa, pa = _multi_segment_welch_psd(after, fs_after)
    if fb.size < 8 or fa.size < 8:
        return {"applicable": False, "reason": "insufficient frequency resolution"}

    f_nyq = min(float(fb[-1]), float(fa[-1]))
    df = max(float(fb[1]), float(fa[1]))
    if freq_band is not None and len(freq_band) == 2:
        f_lo = max(df, float(freq_band[0]))
        f_hi = min(f_nyq, float(freq_band[1]))
    else:
        f_lo = max(df, 0.004 * f_nyq)
        f_hi = 0.35 * f_nyq
    if f_hi <= f_lo * 1.5:
        return {"applicable": False, "reason": "frequency span too narrow"}

    mask_b = (fb >= f_lo) & (fb <= f_hi) & _line_noise_notch_mask(fb) & (pb > 0)
    mask_a = (fa >= f_lo) & (fa <= f_hi) & _line_noise_notch_mask(fa) & (pa > 0)
    if mask_b.sum() < 4 or mask_a.sum() < 4:
        return {"applicable": False, "reason": "insufficient valid spectral bins"}

    eps_b = max(1e-35, 1e-12 * float(np.max(pb[mask_b])))
    eps_a = max(1e-35, 1e-12 * float(np.max(pa[mask_a])))
    slope_b = float(np.polyfit(np.log10(fb[mask_b]), np.log10(pb[mask_b] + eps_b), 1)[0])
    slope_a = float(np.polyfit(np.log10(fa[mask_a]), np.log10(pa[mask_a] + eps_a), 1)[0])
    slope_delta = abs(slope_a - slope_b)

    # Effective bandwidth retention: fraction of bins retaining >= 10% of their original power
    # relative to the passband (90th-percentile ratio), so global gain scaling does not look
    # like collapse while narrowband destruction is caught reliably.
    grid = np.linspace(f_lo, f_hi, 64)
    pb_g = np.interp(grid, fb, pb)
    pa_g = np.interp(grid, fa, pa)
    ratios = pa_g / (pb_g + eps_b)
    ref_ratio = float(np.percentile(ratios, 90)) + 1e-35
    rel_ratios = ratios / ref_ratio
    bandwidth_retention = float(np.mean(rel_ratios >= 0.10))

    # Spectral peak preservation (detrended log-PSD peak)
    log_pb_det = np.log10(pb_g + eps_b) - np.polyval(np.polyfit(np.log10(grid), np.log10(pb_g + eps_b), 1), np.log10(grid))
    log_pa_det = np.log10(pa_g + eps_a) - np.polyval(np.polyfit(np.log10(grid), np.log10(pa_g + eps_a), 1), np.log10(grid))
    peak_b = float(grid[int(np.argmax(log_pb_det))])
    peak_a = float(grid[int(np.argmax(log_pa_det))])
    peak_shift_hz = abs(peak_a - peak_b)

    flags: List[str] = []
    if bandwidth_retention < 0.50:
        flags.append("spectral_collapse")
    if slope_delta > 1.5:
        flags.append("aperiodic_slope_distorted")

    slope_score = float(np.clip(1.0 - slope_delta / 3.0, 0.0, 1.0))
    score = float(np.clip(0.55 * bandwidth_retention + 0.45 * slope_score, 0.0, 1.0))

    return {
        "applicable": True,
        "aperiodic_slope_before": round(slope_b, 4),
        "aperiodic_slope_after": round(slope_a, 4),
        "aperiodic_slope_delta": round(slope_delta, 4),
        "bandwidth_retention": round(bandwidth_retention, 4),
        "peak_freq_before_hz": round(peak_b, 2),
        "peak_freq_after_hz": round(peak_a, 2),
        "peak_freq_shift_hz": round(peak_shift_hz, 2),
        "flags": flags,
        "score": round(score, 4),
    }


register_fidelity_metric(
    FidelityMetricSpec(
        name="evoked_fidelity",
        scope="evoked",
        fn=lambda ctx: compute_evoked_fidelity(
            ctx["before"], ctx["after"], ctx["fs_before"], ctx["fs_after"],
            ctx.get("events") or (), ctx.get("epoch_window") or (-0.2, 0.8),
        ),
        description="Event-locked evoked SNR gain, peak latency shift, and class separation retention.",
    )
)
register_fidelity_metric(
    FidelityMetricSpec(
        name="spectral_fidelity",
        scope="spectral",
        fn=lambda ctx: compute_spectral_fidelity(
            ctx["before"], ctx["after"], ctx["fs_before"], ctx["fs_after"],
        ),
        description="Broadband 1/f aperiodic slope stability and bandwidth preservation.",
    )
)


def assess_physiological_fidelity(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    *,
    events: Optional[Iterable[Dict[str, Any]]] = None,
    epoch_window: Tuple[float, float] = (-0.2, 0.8),
) -> Dict[str, Any]:
    """Run applicable physiological fidelity checks and flag over-cleaning."""
    b2 = np.asarray(before, dtype=np.float64)
    a2 = np.asarray(after, dtype=np.float64)
    if b2.ndim == 1:
        b2 = b2.reshape(1, -1)
    if a2.ndim == 1:
        a2 = a2.reshape(1, -1)

    spec = compute_spectral_fidelity(b2, a2, fs_before, fs_after)
    ev = compute_evoked_fidelity(b2, a2, fs_before, fs_after, events or (), epoch_window)

    flags: List[str] = []
    scores: List[float] = []
    if spec.get("applicable"):
        flags.extend(spec.get("flags") or [])
        scores.append(float(spec["score"]))
    if ev.get("applicable"):
        flags.extend(ev.get("flags") or [])
        scores.append(float(ev["score"]))

    overall = round(float(np.mean(scores)), 4) if scores else 1.0
    return {
        "fidelity_score": overall,
        "over_cleaning_flags": sorted(set(flags)),
        "over_cleaned": bool(flags),
        "evoked": ev,
        "spectral": spec,
    }
