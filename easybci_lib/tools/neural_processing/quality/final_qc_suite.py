"""Comprehensive 7-modality quantitative & qualitative final QC engine.

Designed around the EasyBCI inline-module pattern: everything between the
``# --- final_qc_suite: begin ---`` and ``# --- final_qc_suite: end ---``
markers uses only NumPy / SciPy / Python stdlib and is embedded directly into
generated standalone ``code/qc.py`` scripts (zero ``easybci_lib`` runtime
dependency).

All core metrics are scale-invariant (working uniformly from 1e-13 T MEG to
microvolt EEG/sEEG/ECoG/PSG, optical-density fNIRS, and 30 kHz Spike data)
and Nyquist-relative. Modality-specific scientific bands and domain checks live
in the extensible ``MODALITY_QC_PROFILES`` registry with an automatic
Nyquist-relative fallback for unseen modalities.
"""
from __future__ import annotations

from pathlib import Path

# --- final_qc_suite: begin ---
import math as _qc_math
import re as _qc_re

import numpy as _qc_np


# Extensible modality QC profile registry.
# Adding a new modality is one table entry — no branching inside core metrics.
MODALITY_QC_PROFILES = {
    "eeg": {
        "label": "EEG (Scalp Electroencephalography)",
        "bands": {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 80.0),
        },
        "drift_hz": 0.5,
        "primary_band": (1.0, 45.0),
        "line_harmonics": 2,
        "domain_mode": "scalp_electrophys",
    },
    "meg": {
        "label": "MEG (Magnetoencephalography)",
        "bands": {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 80.0),
        },
        "drift_hz": 0.5,
        "primary_band": (1.0, 45.0),
        "line_harmonics": 2,
        "domain_mode": "meg_sensors",
    },
    "seeg": {
        "label": "sEEG (Stereoelectroencephalography)",
        "bands": {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "low_gamma": (30.0, 70.0),
            "high_gamma": (70.0, 150.0),
        },
        "drift_hz": 0.5,
        "primary_band": (1.0, 150.0),
        "line_harmonics": 3,
        "domain_mode": "invasive_macro",
    },
    "ecog": {
        "label": "ECoG (Electrocorticography)",
        "bands": {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "low_gamma": (30.0, 70.0),
            "high_gamma": (70.0, 150.0),
        },
        "drift_hz": 0.5,
        "primary_band": (1.0, 150.0),
        "line_harmonics": 3,
        "domain_mode": "invasive_macro",
    },
    "fnirs": {
        "label": "fNIRS (Functional Near-Infrared Spectroscopy)",
        "bands": {
            "very_low_drift": (0.002, 0.01),
            "hemodynamic": (0.01, 0.10),
            "mayer": (0.08, 0.15),
            "respiration": (0.15, 0.40),
            "cardiac": (0.80, 2.00),
        },
        "drift_hz": 0.01,
        "primary_band": (0.01, 0.20),
        "line_harmonics": 0,
        "domain_mode": "optical_hemo",
    },
    "spike": {
        "label": "Spike / Extracellular Microelectrode",
        "bands": {
            "lfp_low": (1.0, 40.0),
            "lfp_high": (40.0, 300.0),
            "spike_band": (300.0, 3000.0),
            "high_freq": (3000.0, 6000.0),
        },
        "drift_hz": 1.0,
        "primary_band": (300.0, 3000.0),
        "line_harmonics": 2,
        "domain_mode": "extracellular_spike",
    },
    "psg": {
        "label": "PSG (Polysomnography)",
        "bands": {
            "slow_wave": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 12.0),
            "sigma_spindle": (12.0, 16.0),
            "beta": (16.0, 35.0),
            "emg_band": (10.0, 100.0),
        },
        "drift_hz": 0.3,
        "primary_band": (0.5, 35.0),
        "line_harmonics": 2,
        "domain_mode": "polysomnography",
    },
}

_MODALITY_ALIASES = {
    "nirs": "fnirs",
    "optical": "fnirs",
    "ieeg": "seeg",
    "dbs": "seeg",
    "spikes": "spike",
    "unit": "spike",
    "units": "spike",
    "neuropixel": "spike",
    "neuropixels": "spike",
    "lfp": "spike",
    "sleep": "psg",
}

_PSG_TYPE_PATTERNS = (
    ("EOG", _qc_re.compile(r"(?:^|[\s_-])(?:eog|veo|heo|loc|roc|e[12])(?:$|[\s_-]|\d)", _qc_re.I), (0.3, 10.0)),
    ("EMG", _qc_re.compile(r"(?:^|[\s_-])(?:emg|chin|leg|tib|subm)", _qc_re.I), (10.0, 100.0)),
    ("ECG", _qc_re.compile(r"(?:^|[\s_-])(?:ecg|ekg)", _qc_re.I), (0.5, 40.0)),
    ("EEG", _qc_re.compile(r"(?:^|[\s_-])(?:eeg|fp|af|fz|cz|pz|oz|f[0-9]|c[0-9]|p[0-9]|o[0-9]|t[0-9]|m[12]|a[12])", _qc_re.I), (0.5, 35.0)),
)


def _resolve_modality_profile(modality, fs):
    """Resolve modality profile from registry or construct a Nyquist-relative fallback."""
    key = str(modality or "").strip().lower()
    key = _MODALITY_ALIASES.get(key, key)
    if key in MODALITY_QC_PROFILES:
        prof = dict(MODALITY_QC_PROFILES[key])
        prof["modality_key"] = key
        return prof

    nyq = max(float(fs or 1.0) / 2.0, 0.5)
    return {
        "modality_key": key or "generic",
        "label": "Neural Signal (Nyquist-adaptive)",
        "bands": {
            "low": (max(0.002, 0.005 * nyq), 0.08 * nyq),
            "mid": (0.08 * nyq, 0.25 * nyq),
            "high": (0.25 * nyq, 0.60 * nyq),
        },
        "drift_hz": max(0.002, 0.004 * nyq),
        "primary_band": (max(0.002, 0.005 * nyq), 0.45 * nyq),
        "line_harmonics": 2 if nyq > 65.0 else 0,
        "domain_mode": "generic_adaptive",
    }


def _bounded_strided_block(arr, fs, max_seconds=120.0):
    """Extract a memory-safe float64 (n_ch, n_t) block sampled across start/mid/end."""
    a = _qc_np.asarray(arr)
    if a.ndim == 1:
        a = a[None, :]
    elif a.ndim > 2:
        a = a.reshape(a.shape[0], -1)
    n_ch, n_samp = int(a.shape[0]), int(a.shape[1])
    if n_ch == 0 or n_samp == 0:
        return _qc_np.zeros((n_ch, 0), dtype=_qc_np.float64)

    max_samp = max(16, int(round(max(float(fs or 1.0), 1.0) * float(max_seconds))))
    if n_samp <= max_samp:
        blk = _qc_np.asarray(a, dtype=_qc_np.float64)
    else:
        # Take 3 equal contiguous slices (start, middle, end) so late-recording
        # artifacts and drift are represented without materializing a multi-GB array.
        seg = max(8, max_samp // 3)
        mid = max(0, (n_samp - seg) // 2)
        end = max(0, n_samp - seg)
        blk = _qc_np.concatenate(
            [
                _qc_np.asarray(a[:, :seg], dtype=_qc_np.float64),
                _qc_np.asarray(a[:, mid:mid + seg], dtype=_qc_np.float64),
                _qc_np.asarray(a[:, end:end + seg], dtype=_qc_np.float64),
            ],
            axis=1,
        )
    if not _qc_np.isfinite(blk).all():
        blk = _qc_np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
    return blk


def _adaptive_welch(block, fs, target_band=None):
    """Scale- and frequency-band-adaptive Welch PSD returning (freqs, psd_ch)."""
    n_t = int(block.shape[-1])
    fs_f = max(float(fs or 1.0), 1e-3)
    if n_t < 8:
        return _qc_np.array([0.0]), _qc_np.zeros((block.shape[0], 1), dtype=_qc_np.float64)

    # Ensure enough frequency resolution to place >=4 bins inside target_band
    # (critical for high-rate optical/fNIRS recordings with sub-0.2 Hz bands).
    target_sec = 40.0 if fs_f < 25.0 else (4.0 if fs_f < 100.0 else 2.0)
    if target_band is not None:
        bw = max(float(target_band[1]) - float(target_band[0]), 0.02)
        target_sec = max(target_sec, min(60.0, 5.0 / bw))
    nperseg = int(min(n_t, max(16, min(16384, round(fs_f * target_sec)))))
    try:
        from scipy.signal import welch as _sp_welch
        freqs, psd = _sp_welch(block, fs=fs_f, nperseg=nperseg, axis=-1)
    except Exception:
        win = _qc_np.hanning(n_t)
        spec = _qc_np.fft.rfft((block - _qc_np.mean(block, axis=-1, keepdims=True)) * win, axis=-1)
        denom = max(fs_f * float(_qc_np.sum(win ** 2)), 1e-30)
        psd = (_qc_np.abs(spec) ** 2) / denom
        freqs = _qc_np.fft.rfftfreq(n_t, 1.0 / fs_f)
    return _qc_np.asarray(freqs, dtype=_qc_np.float64), _qc_np.maximum(_qc_np.asarray(psd, dtype=_qc_np.float64), 0.0)


def _line_noise_metrics(freqs, psd_mean, fs, n_harmonics=2):
    """Measure 50/60 Hz line-noise prominence (dB above local flank) if below Nyquist."""
    nyq = float(fs or 1.0) / 2.0
    if n_harmonics <= 0 or nyq <= 55.0 or freqs.size < 6:
        return {"applicable": False, "line_hz": None, "ratio_db": None, "harmonic_ratios_db": {}}

    best_f0 = None
    best_db = -999.0
    cand_results = {}
    for f0 in (50.0, 60.0):
        if f0 >= 0.94 * nyq:
            continue
        harm_dbs = {}
        for h in range(1, n_harmonics + 1):
            fh = f0 * h
            if fh >= 0.94 * nyq:
                break
            pk_m = (freqs >= fh - 1.5) & (freqs <= fh + 1.5)
            fl_m = ((freqs >= fh - 5.0) & (freqs < fh - 2.0)) | ((freqs > fh + 2.0) & (freqs <= fh + 5.0))
            if not pk_m.any() or not fl_m.any():
                continue
            pk = float(_qc_np.max(psd_mean[pk_m]))
            fl = float(_qc_np.median(psd_mean[fl_m]))
            floor = max(1e-35, 1e-12 * float(_qc_np.max(psd_mean)))
            db = 10.0 * _qc_math.log10((pk + floor) / (fl + floor))
            harm_dbs[str(int(fh)) + "Hz"] = round(db, 2)
        if harm_dbs:
            main_db = harm_dbs.get(str(int(f0)) + "Hz", max(harm_dbs.values()))
            cand_results[f0] = (main_db, harm_dbs)
            if main_db > best_db:
                best_db = main_db
                best_f0 = f0

    if best_f0 is None:
        return {"applicable": False, "line_hz": None, "ratio_db": None, "harmonic_ratios_db": {}}
    main_db, harm_dbs = cand_results[best_f0]
    return {
        "applicable": True,
        "line_hz": float(best_f0),
        "ratio_db": round(float(main_db), 2),
        "harmonic_ratios_db": harm_dbs,
    }


def _band_powers(freqs, psd_mean, bands, fs):
    """Compute fractional power within each Nyquist-valid scientific band."""
    nyq = float(fs or 1.0) / 2.0
    total = float(_qc_np.sum(psd_mean[freqs > 0])) if (freqs > 0).any() else 0.0
    if total <= 1e-35:
        return {}
    out = {}
    for name, (lo, hi) in bands.items():
        if lo >= 0.95 * nyq:
            continue
        eff_hi = min(hi, 0.98 * nyq)
        if eff_hi <= lo:
            continue
        m = (freqs >= lo) & (freqs <= eff_hi)
        if m.any():
            out[name] = round(float(_qc_np.sum(psd_mean[m]) / total), 4)
    return out


def _inband_snr_db(freqs, psd_mean, primary_band, fs, line_hz=None):
    """Scale-invariant in-band vs out-of-band / noise-floor SNR in dB."""
    nyq = float(fs or 1.0) / 2.0
    lo, hi = primary_band
    eff_hi = min(hi, 0.95 * nyq)
    eff_lo = min(lo, max(0.001, 0.25 * eff_hi))
    in_m = (freqs >= eff_lo) & (freqs <= eff_hi)
    if line_hz:
        for h in (1, 2, 3):
            in_m = in_m & ~((freqs >= line_hz * h - 2.0) & (freqs <= line_hz * h + 2.0))
    if not in_m.any():
        return 0.0
    sig_p = float(_qc_np.mean(psd_mean[in_m]))
    # High-frequency / out-of-band noise floor
    out_m = (freqs > min(eff_hi, 0.70 * nyq)) & (freqs <= 0.96 * nyq)
    if line_hz:
        for h in (1, 2, 3):
            out_m = out_m & ~((freqs >= line_hz * h - 2.0) & (freqs <= line_hz * h + 2.0))
    if out_m.any():
        noise_p = float(_qc_np.median(psd_mean[out_m]))
    else:
        noise_p = float(_qc_np.percentile(psd_mean[in_m], 15))
    floor = max(1e-35, 1e-12 * float(_qc_np.max(psd_mean)))
    return round(10.0 * _qc_math.log10((sig_p + floor) / (noise_p + floor)), 2)


def _channel_health_audit(block, fs, channels, line_hz=None):
    """Audit per-channel health via robust MAD log-variance, flatline, kurtosis & line noise."""
    n_ch, n_t = block.shape
    ch_names = list(channels) if channels and len(channels) == n_ch else [f"ch_{i}" for i in range(n_ch)]
    if n_ch == 0 or n_t == 0:
        return {
            "n_channels": n_ch,
            "healthy_fraction": 0.0,
            "flat_channels": [],
            "noisy_channels": [],
            "high_kurtosis_channels": [],
            "high_line_noise_channels": [],
            "log_var_z": {},
        }

    stds = _qc_np.std(block, axis=1)
    pos_stds = stds[stds > 0]
    med_std = float(_qc_np.median(pos_stds)) if pos_stds.size else 0.0
    flat_thr = max(1e-30, 1e-6 * med_std)

    log_vars = _qc_np.log10(_qc_np.maximum(stds ** 2, 1e-35))
    med_lv = float(_qc_np.median(log_vars))
    mad_lv = float(_qc_np.median(_qc_np.abs(log_vars - med_lv))) * 1.4826
    if mad_lv < 1e-6:
        z_scores = _qc_np.zeros(n_ch, dtype=_qc_np.float64)
    else:
        z_scores = (log_vars - med_lv) / mad_lv

    # Excess kurtosis per channel (detects residual pop/spike bursts)
    centered = block - _qc_np.mean(block, axis=1, keepdims=True)
    m2 = _qc_np.mean(centered ** 2, axis=1)
    m4 = _qc_np.mean(centered ** 4, axis=1)
    kurt = _qc_np.where(m2 > 1e-35, m4 / _qc_np.maximum(m2 ** 2, 1e-35) - 3.0, 0.0)

    # Optional per-channel residual line-noise ratio
    line_dbs = _qc_np.zeros(n_ch, dtype=_qc_np.float64)
    if line_hz and float(fs or 1.0) / 2.0 > line_hz + 5.0:
        freqs, psd_ch = _adaptive_welch(block, fs)
        pk_m = (freqs >= line_hz - 1.5) & (freqs <= line_hz + 1.5)
        fl_m = ((freqs >= line_hz - 5.0) & (freqs < line_hz - 2.0)) | ((freqs > line_hz + 2.0) & (freqs <= line_hz + 5.0))
        if pk_m.any() and fl_m.any():
            pk_c = _qc_np.max(psd_ch[:, pk_m], axis=1)
            fl_c = _qc_np.median(psd_ch[:, fl_m], axis=1)
            floor = max(1e-35, 1e-12 * float(_qc_np.max(psd_ch)))
            line_dbs = 10.0 * _qc_np.log10((pk_c + floor) / (fl_c + floor))

    flat_chs, noisy_chs, kurt_chs, line_chs = [], [], [], []
    flagged = set()
    log_var_z_map = {}
    for i, name in enumerate(ch_names):
        zv = float(z_scores[i])
        log_var_z_map[name] = round(zv, 2)
        if stds[i] <= flat_thr:
            flat_chs.append(name)
            flagged.add(name)
        elif abs(zv) > 3.5:
            noisy_chs.append(name)
            flagged.add(name)
        if float(kurt[i]) > 15.0 and stds[i] > flat_thr:
            kurt_chs.append(name)
        if float(line_dbs[i]) > 12.0:
            line_chs.append(name)

    healthy_frac = max(0.0, float(n_ch - len(flagged)) / float(n_ch))
    return {
        "n_channels": n_ch,
        "n_flagged": len(flagged),
        "healthy_fraction": round(healthy_frac, 4),
        "flat_channels": flat_chs,
        "noisy_channels": noisy_chs,
        "high_kurtosis_channels": kurt_chs[:16],
        "high_line_noise_channels": line_chs[:16],
        "median_kurtosis": round(float(_qc_np.median(kurt)), 2),
        "log_var_z": log_var_z_map if n_ch <= 128 else dict(list(log_var_z_map.items())[:128]),
    }


def _artifact_residual_audit(block_b, fs_b, block_a, fs_a):
    """Per-channel robust MAD window artifact residual rate (before vs after) & stationarity."""
    def _window_rate(blk, fs):
        n_ch, n_t = blk.shape
        win = max(8, int(round(max(float(fs or 1.0), 1.0) * (5.0 if fs < 25.0 else 1.0))))
        n_win = n_t // win
        if n_win < 2 or n_ch == 0:
            return 0.0, 0.0
        trimmed = blk[:, : n_win * win].reshape(n_ch, n_win, win)
        win_rms = _qc_np.sqrt(_qc_np.mean(trimmed ** 2, axis=2))
        med = _qc_np.median(win_rms, axis=1, keepdims=True)
        mad = _qc_np.median(_qc_np.abs(win_rms - med), axis=1, keepdims=True) * 1.4826
        scale = _qc_np.maximum(mad, _qc_np.maximum(1e-30, 0.05 * med))
        is_bad = _qc_np.any(win_rms > med + 5.0 * scale, axis=0)
        rate = float(_qc_np.mean(is_bad))
        # Stationarity: IQR / median of cross-channel mean RMS across windows
        w_global = _qc_np.median(win_rms, axis=0)
        g_med = float(_qc_np.median(w_global))
        g_iqr = float(_qc_np.percentile(w_global, 75) - _qc_np.percentile(w_global, 25))
        stat_ratio = (g_iqr / g_med) if g_med > 1e-30 else 0.0
        return rate, stat_ratio

    rate_b, stat_b = _window_rate(block_b, fs_b)
    rate_a, stat_a = _window_rate(block_a, fs_a)
    return {
        "window_artifact_rate_before": round(rate_b, 4),
        "window_artifact_rate_after": round(rate_a, 4),
        "artifact_reduction": round(rate_b - rate_a, 4),
        "stationarity_iqr_before": round(stat_b, 4),
        "stationarity_iqr_after": round(stat_a, 4),
    }


def _physiological_fidelity_audit(
    block_b, fs_b, block_a, fs_a, freqs_b, psd_b, freqs_a, psd_a,
    profile, line_hz=None, trials=None,
):
    """Continuous spectral/1-over-f fidelity + event-locked evoked fidelity."""
    nyq = min(float(fs_b or 1.0), float(fs_a or 1.0)) / 2.0
    lo, hi = profile["primary_band"]
    eff_hi = min(hi, 0.90 * nyq)
    eff_lo = min(lo, max(0.002, 0.25 * eff_hi))

    # Common frequency grid inside passband (excluding notch bands)
    n_grid = 80
    if eff_hi > eff_lo and freqs_b.size >= 4 and freqs_a.size >= 4:
        grid = _qc_np.linspace(eff_lo, eff_hi, n_grid)
        keep = _qc_np.ones(n_grid, dtype=bool)
        if line_hz:
            for h in (1, 2, 3):
                keep &= ~((grid >= line_hz * h - 2.0) & (grid <= line_hz * h + 2.0))
        grid = grid[keep]
    else:
        grid = _qc_np.array([])

    spec_corr = 1.0
    power_ret = 1.0
    slope_b, slope_a, slope_delta = None, None, None
    flags = []

    if grid.size >= 6:
        pb = _qc_np.interp(grid, freqs_b, psd_b)
        pa = _qc_np.interp(grid, freqs_a, psd_a)
        floor_b = max(1e-35, 1e-12 * float(_qc_np.max(psd_b)))
        floor_a = max(1e-35, 1e-12 * float(_qc_np.max(psd_a)))
        lb = _qc_np.log10(pb + floor_b)
        la = _qc_np.log10(pa + floor_a)
        lb_c = lb - _qc_np.mean(lb)
        la_c = la - _qc_np.mean(la)
        denom = float(_qc_np.linalg.norm(lb_c) * _qc_np.linalg.norm(la_c))
        spec_corr = float(_qc_np.clip(_qc_np.dot(lb_c, la_c) / denom, -1.0, 1.0)) if denom > 1e-30 else 1.0

        sum_b = float(_qc_np.sum(pb))
        sum_a = float(_qc_np.sum(pa))
        power_ret = float(sum_a / sum_b) if sum_b > 1e-35 else 1.0
        if sum_b > 1e-30 and power_ret < 0.02:
            flags.append("spectral_collapse")

        # 1/f aperiodic spectral slope in log-log space
        pos_g = grid > 0
        if int(_qc_np.sum(pos_g)) >= 6:
            lx = _qc_np.log10(grid[pos_g])
            lx_c = lx - _qc_np.mean(lx)
            vx = float(_qc_np.sum(lx_c ** 2))
            if vx > 1e-12:
                sb = float(_qc_np.sum(lx_c * (lb[pos_g] - _qc_np.mean(lb[pos_g]))) / vx)
                sa = float(_qc_np.sum(lx_c * (la[pos_g] - _qc_np.mean(la[pos_g]))) / vx)
                slope_b = round(sb, 3)
                slope_a = round(sa, 3)
                slope_delta = round(abs(sa - sb), 3)
                if slope_delta > 1.5:
                    flags.append("aperiodic_slope_shifted")

    if spec_corr < 0.45:
        flags.append("low_spectral_fidelity")

    evoked_info = {"applicable": False, "reason": "no_trials"}
    if isinstance(trials, dict) and trials.get("kept") and trials.get("epoch_window"):
        kept = list(trials.get("kept") or [])
        win = trials.get("epoch_window")
        if len(kept) >= 4 and isinstance(win, (list, tuple)) and len(win) == 2:
            tmin, tmax = float(win[0]), float(win[1])
            if tmin >= 0:
                tmin = -max(0.1, 0.2 * max(tmax - tmin, 0.5))

            def _evoked_stats(blk, fs):
                n_pre = max(2, int(round(max(0.0, -tmin) * fs)))
                n_post = max(2, int(round(max(0.05, tmax) * fs)))
                n_s = blk.shape[1]
                eps = []
                for ev in kept:
                    if not isinstance(ev, dict):
                        continue
                    onset = ev.get("onset_s")
                    if onset is None and ev.get("start") is not None:
                        # start is sample index at proc fs; convert via fs_a
                        onset = float(ev["start"]) / max(float(fs_a), 1.0) - tmin
                    if onset is None:
                        continue
                    c = int(round(float(onset) * fs))
                    s0, s1 = c - n_pre, c + n_post
                    if s0 < 0 or s1 > n_s:
                        continue
                    seg = blk[:, s0:s1]
                    seg = seg - _qc_np.mean(seg[:, :n_pre], axis=1, keepdims=True)
                    eps.append(seg)
                if len(eps) < 4:
                    return None, n_pre
                return _qc_np.stack(eps, axis=0), n_pre

            ep_b, np_b = _evoked_stats(block_b, fs_b)
            ep_a, np_a = _evoked_stats(block_a, fs_a)
            if ep_b is not None and ep_a is not None:
                n_ch = min(ep_b.shape[1], ep_a.shape[1])
                ev_b = _qc_np.mean(ep_b[:, :n_ch, :], axis=0)
                ev_a = _qc_np.mean(ep_a[:, :n_ch, :], axis=0)

                def _snr(ev, n_pre):
                    pre = _qc_np.sqrt(_qc_np.mean(ev[:, :n_pre] ** 2, axis=1))
                    post = _qc_np.sqrt(_qc_np.mean(ev[:, n_pre:] ** 2, axis=1))
                    return _qc_np.where(pre > 1e-30, post / pre, 0.0)

                sb_ch = _snr(ev_b, np_b)
                sa_ch = _snr(ev_a, np_a)
                k = max(1, min(4, int(_qc_math.ceil(0.2 * n_ch))))
                top = _qc_np.argsort(sb_ch)[-k:]
                es_b = float(_qc_np.mean(sb_ch[top]))
                es_a = float(_qc_np.mean(sa_ch[top]))
                env_b = _qc_np.sqrt(_qc_np.mean(ev_b[top, np_b:] ** 2, axis=0))
                env_a = _qc_np.sqrt(_qc_np.mean(ev_a[top, np_a:] ** 2, axis=0))
                pk_b = (float(_qc_np.argmax(env_b)) / max(float(fs_b), 1.0)) * 1000.0
                pk_a = (float(_qc_np.argmax(env_a)) / max(float(fs_a), 1.0)) * 1000.0
                lat_ms = abs(pk_a - pk_b)
                post_ms = max(tmax, 0.05) * 1000.0
                lat_tol = max(2000.0 / max(float(fs_a), 1.0), min(500.0, max(12.0, 0.02 * post_ms)))
                ng = min(env_b.size, env_a.size, 200)
                gb = _qc_np.interp(_qc_np.linspace(0, 1, ng), _qc_np.linspace(0, 1, env_b.size), env_b)
                ga = _qc_np.interp(_qc_np.linspace(0, 1, ng), _qc_np.linspace(0, 1, env_a.size), env_a)
                gb_c, ga_c = gb - _qc_np.mean(gb), ga - _qc_np.mean(ga)
                dn = float(_qc_np.linalg.norm(gb_c) * _qc_np.linalg.norm(ga_c))
                ecorr = float(max(0.0, _qc_np.dot(gb_c, ga_c) / dn)) if dn > 1e-30 else 1.0
                if lat_ms > lat_tol:
                    flags.append("latency_shift_detected")
                if es_b > 1.5 and es_a < 0.55 * es_b:
                    flags.append("evoked_attenuated")
                evoked_info = {
                    "applicable": True,
                    "n_epochs_compared": int(min(ep_b.shape[0], ep_a.shape[0])),
                    "evoked_snr_before": round(es_b, 3),
                    "evoked_snr_after": round(es_a, 3),
                    "evoked_snr_gain": round(es_a - es_b, 3),
                    "latency_shift_ms": round(lat_ms, 2),
                    "latency_tolerance_ms": round(lat_tol, 2),
                    "evoked_waveform_corr": round(ecorr, 4),
                }

    return {
        "spectral_correlation": round(spec_corr, 4),
        "broadband_power_retention": round(power_ret, 4),
        "aperiodic_slope_before": slope_b,
        "aperiodic_slope_after": slope_a,
        "aperiodic_slope_delta": slope_delta,
        "evoked": evoked_info,
        "flags": flags,
    }


def _modality_domain_checks(profile, block_a, fs_a, channels_a, freqs_a, psd_a_mean, bands_b, bands_a, line_after):
    """Run modality-adapted domain checks driven by MODALITY_QC_PROFILES['domain_mode']."""
    mode = profile.get("domain_mode", "generic_adaptive")
    nyq = float(fs_a or 1.0) / 2.0
    checks = {}
    notes = []

    if mode == "scalp_electrophys":
        alpha_a = float(bands_a.get("alpha", 0.0))
        delta_b = float(bands_b.get("delta", 0.0))
        delta_a = float(bands_a.get("delta", 0.0))
        checks["alpha_power_fraction"] = round(alpha_a, 4)
        checks["low_freq_delta_change"] = round(delta_a - delta_b, 4)
        if delta_a > 0.70:
            notes.append("Residual low-frequency (<4 Hz) power dominates (>70%) — inspect drift or ocular artifacts.")

    elif mode == "meg_sensors":
        stds = _qc_np.std(block_a, axis=1)
        pos = stds[stds > 0]
        cv = float(_qc_np.std(_qc_np.log10(pos)) / max(abs(float(_qc_np.median(_qc_np.log10(pos)))), 1e-6)) if pos.size > 1 else 0.0
        checks["sensor_logstd_dispersion"] = round(cv, 4)
        checks["gamma_power_fraction"] = round(float(bands_a.get("gamma", 0.0)), 4)

    elif mode == "invasive_macro":
        hg_a = bands_a.get("high_gamma")
        checks["high_gamma_accessible"] = bool(nyq > 150.0)
        if hg_a is not None:
            checks["high_gamma_power_fraction"] = round(float(hg_a), 4)
        if line_after.get("applicable"):
            checks["harmonic_ratios_db"] = line_after.get("harmonic_ratios_db", {})

    elif mode == "optical_hemo":
        hemo_a = float(bands_a.get("hemodynamic", 0.0))
        drift_b = float(bands_b.get("very_low_drift", 0.0))
        drift_a = float(bands_a.get("very_low_drift", 0.0))
        checks["hemodynamic_power_fraction"] = round(hemo_a, 4)
        checks["ultra_low_drift_before"] = round(drift_b, 4)
        checks["ultra_low_drift_after"] = round(drift_a, 4)
        if nyq > 2.2:
            # Cardiac pulsation (~0.8-2.0 Hz) prominence proxy for scalp-optode coupling
            card_m = (freqs_a >= 0.8) & (freqs_a <= 2.0)
            ref_m = (freqs_a >= 0.25) & (freqs_a <= 0.65)
            if card_m.any() and ref_m.any():
                floor = max(1e-35, 1e-12 * float(_qc_np.max(psd_a_mean)))
                c_db = 10.0 * _qc_math.log10((float(_qc_np.max(psd_a_mean[card_m])) + floor) / (float(_qc_np.median(psd_a_mean[ref_m])) + floor))
                checks["cardiac_coupling_peak_db"] = round(c_db, 2)
        if hemo_a < 0.05 and bands_a:
            notes.append("Hemodynamic band (0.01-0.10 Hz) holds <5% power — check filter cutoffs.")

    elif mode == "extracellular_spike":
        # Quiroga sigma_MAD noise floor and high-frequency threshold crossing rate
        med_abs = _qc_np.median(_qc_np.abs(block_a - _qc_np.median(block_a, axis=1, keepdims=True)), axis=1)
        sigma_mad = _qc_np.maximum(med_abs / 0.6745, 1e-30)
        centered = _qc_np.abs(block_a - _qc_np.median(block_a, axis=1, keepdims=True))
        dur_s = max(float(block_a.shape[1]) / max(float(fs_a), 1.0), 1e-3)
        crossings = _qc_np.sum(centered > (4.5 * sigma_mad[:, None]), axis=1)
        rate_hz = float(_qc_np.median(crossings) / dur_s)
        peak_snr = float(_qc_np.median(_qc_np.percentile(centered, 99.9, axis=1) / sigma_mad))
        checks["sigma_mad_median"] = float(_qc_np.median(sigma_mad))
        checks["median_crossing_rate_hz"] = round(rate_hz, 2)
        checks["peak_to_mad_snr"] = round(peak_snr, 2)
        if "spike_band" in bands_a:
            checks["spike_band_power_fraction"] = round(float(bands_a["spike_band"]), 4)

    elif mode == "polysomnography":
        ch_list = list(channels_a or [])
        groups = {}
        for idx, ch in enumerate(ch_list):
            matched = "OTHER"
            band_ref = (0.5, 35.0)
            for gname, pat, bnd in _PSG_TYPE_PATTERNS:
                if pat.search(str(ch)):
                    matched = gname
                    band_ref = bnd
                    break
            groups.setdefault(matched, {"idx": [], "band": band_ref})["idx"].append(idx)
        per_group = {}
        for gname, ginfo in sorted(groups.items()):
            idxs = ginfo["idx"]
            sub_blk = block_a[idxs, :]
            gf, gpsd = _adaptive_welch(sub_blk, fs_a)
            gmean = _qc_np.mean(gpsd, axis=0)
            gsnr = _inband_snr_db(gf, gmean, ginfo["band"], fs_a)
            gstd = _qc_np.std(sub_blk, axis=1)
            n_flat = int(_qc_np.sum(gstd <= 1e-30))
            per_group[gname] = {
                "n_channels": len(idxs),
                "target_band_hz": list(ginfo["band"]),
                "inband_snr_db": gsnr,
                "n_flat": n_flat,
            }
            if n_flat == len(idxs):
                notes.append(f"PSG {gname} channel group is flatlined ({len(idxs)} ch).")
        checks["psg_channel_groups"] = per_group

    else:
        checks["nyquist_hz"] = round(nyq, 2)
        checks["band_count"] = len(bands_a)

    return {
        "modality": profile["modality_key"],
        "profile_label": profile["label"],
        "metrics": checks,
        "notes": notes,
    }


def compute_comprehensive_qc(
    raw_d,
    proc,
    *,
    modality="eeg",
    scenario="research",
    thresholds=None,
    trials=None,
    steps=None,
    chunked_stats_fn=None,
    finite_fraction_fn=None,
):
    """Compute comprehensive multi-dimensional quantitative + qualitative QC metrics.

    Backward-compatible with legacy ``qc_report.json`` schema (``before``,
    ``after``, ``overall.grade``, ``overall.warnings``, ``overall.snr_change_db``)
    while adding ``dimensions``, ``channel_health``, ``domain_checks``,
    ``physiological_fidelity``, ``checks``, ``score``, ``letter_grade``, and
    ``qualitative_verdict``.
    """
    thr = dict(thresholds or {"finite_floor": 0.95, "snr_warn_drop_db": -6.0})
    rb = raw_d["data"]
    ra = proc["data"]
    fs_b = float(raw_d.get("frequency") or 1.0)
    fs_a = float(proc.get("frequency") or 1.0)
    ch_b = list(raw_d.get("channels") or [])
    ch_a = list(proc.get("channels") or [])
    profile = _resolve_modality_profile(modality, fs_a)

    def _fallback_stats(arr):
        a = _qc_np.asarray(arr, dtype=_qc_np.float64)
        if a.size == 0:
            return {"mean": None, "std": None, "min": None, "max": None, "nan_frac": 1.0}
        fin = _qc_np.isfinite(a)
        if not fin.any():
            return {"mean": None, "std": None, "min": None, "max": None, "nan_frac": 1.0}
        v = a[fin]
        return {
            "mean": float(_qc_np.mean(v)),
            "std": float(_qc_np.std(v)),
            "min": float(_qc_np.min(v)),
            "max": float(_qc_np.max(v)),
            "nan_frac": float(1.0 - _qc_np.mean(fin)),
        }

    stats_b = chunked_stats_fn(rb) if chunked_stats_fn else _fallback_stats(rb)
    stats_a = chunked_stats_fn(ra) if chunked_stats_fn else _fallback_stats(ra)
    ra_finite = float(finite_fraction_fn(ra)) if finite_fraction_fn else float(1.0 - (stats_a.get("nan_frac") or 0.0))

    n_ch_b = int(rb.shape[0]) if getattr(rb, "ndim", 0) >= 2 else (1 if getattr(rb, "ndim", 0) == 1 else 0)
    n_s_b = int(rb.shape[-1]) if getattr(rb, "ndim", 0) else 0
    n_ch_a = int(ra.shape[0]) if getattr(ra, "ndim", 0) >= 2 else (1 if getattr(ra, "ndim", 0) == 1 else 0)
    n_s_a = int(ra.shape[-1]) if getattr(ra, "ndim", 0) else 0

    block_b = _bounded_strided_block(rb, fs_b)
    block_a = _bounded_strided_block(ra, fs_a)

    # 1. Integrity checks (finite, non-empty, non-flat, saturation)
    finite_ok = ra_finite > float(thr.get("finite_floor", 0.95))
    shape_ok = getattr(ra, "ndim", 0) >= 2 and n_ch_a > 0 and n_s_a > 0
    std_a = stats_a.get("std")
    flat_recording = bool(not shape_ok or std_a is None or float(std_a) <= 1e-30)

    sat_frac = 0.0
    if block_a.size > 0 and not flat_recording:
        cmin = _qc_np.min(block_a, axis=1, keepdims=True)
        cmax = _qc_np.max(block_a, axis=1, keepdims=True)
        span = cmax - cmin
        valid_ch = span[:, 0] > 1e-30
        if valid_ch.any():
            at_rail = (block_a[valid_ch] <= cmin[valid_ch] + 1e-9 * span[valid_ch]) | (
                block_a[valid_ch] >= cmax[valid_ch] - 1e-9 * span[valid_ch]
            )
            sat_frac = float(_qc_np.mean(at_rail))

    integrity = {
        "finite_fraction": round(ra_finite, 6),
        "shape_ok": shape_ok,
        "flat_recording": flat_recording,
        "saturation_fraction": round(sat_frac, 5),
        "channel_retention_ratio": round(float(n_ch_a) / max(float(n_ch_b), 1.0), 4),
        "duration_s_before": round(float(n_s_b) / max(fs_b, 1e-3), 2),
        "duration_s_after": round(float(n_s_a) / max(fs_a, 1e-3), 2),
    }

    # 2. Spectral & line-noise checks
    freqs_b, psd_b_ch = _adaptive_welch(block_b, fs_b, target_band=profile["primary_band"])
    freqs_a, psd_a_ch = _adaptive_welch(block_a, fs_a, target_band=profile["primary_band"])
    psd_b_mean = _qc_np.mean(psd_b_ch, axis=0) if psd_b_ch.size else _qc_np.zeros(1)
    psd_a_mean = _qc_np.mean(psd_a_ch, axis=0) if psd_a_ch.size else _qc_np.zeros(1)

    n_harm = int(profile.get("line_harmonics", 2))
    line_b = _line_noise_metrics(freqs_b, psd_b_mean, fs_b, n_harmonics=n_harm)
    line_a = _line_noise_metrics(freqs_a, psd_a_mean, fs_a, n_harmonics=n_harm)
    line_hz = line_b.get("line_hz") or line_a.get("line_hz")
    line_supp_db = (
        round(float(line_b["ratio_db"]) - float(line_a["ratio_db"]), 2)
        if line_b.get("applicable") and line_a.get("applicable")
        and line_b["ratio_db"] is not None and line_a["ratio_db"] is not None
        else None
    )

    bands_b = _band_powers(freqs_b, psd_b_mean, profile["bands"], fs_b)
    bands_a = _band_powers(freqs_a, psd_a_mean, profile["bands"], fs_a)
    snr_b = _inband_snr_db(freqs_b, psd_b_mean, profile["primary_band"], fs_b, line_hz=line_hz)
    snr_a = _inband_snr_db(freqs_a, psd_a_mean, profile["primary_band"], fs_a, line_hz=line_hz)
    snr_change = round(snr_a - snr_b, 2)

    drift_cut = float(profile.get("drift_hz", 0.5))
    def _drift_frac(fr, pm):
        tot = float(_qc_np.sum(pm[fr > 0])) if (fr > 0).any() else 0.0
        dm = (fr > 0) & (fr < drift_cut)
        return round(float(_qc_np.sum(pm[dm]) / tot), 4) if tot > 1e-35 and dm.any() else 0.0

    drift_b = _drift_frac(freqs_b, psd_b_mean)
    drift_a = _drift_frac(freqs_a, psd_a_mean)

    spectral = {
        "inband_snr_before_db": snr_b,
        "inband_snr_after_db": snr_a,
        "inband_snr_gain_db": snr_change,
        "line_noise_hz": line_hz,
        "line_noise_before_db": line_b.get("ratio_db"),
        "line_noise_after_db": line_a.get("ratio_db"),
        "line_noise_suppression_db": line_supp_db,
        "slow_drift_fraction_before": drift_b,
        "slow_drift_fraction_after": drift_a,
        "band_power_before": bands_b,
        "band_power_after": bands_a,
    }

    # 3. Channel health
    channel_health = _channel_health_audit(block_a, fs_a, ch_a, line_hz=line_hz)

    # 4. Artifact residual & stationarity
    artifact_residual = _artifact_residual_audit(block_b, fs_b, block_a, fs_a)

    # 5. Physiological fidelity & over-cleaning guard
    fidelity = _physiological_fidelity_audit(
        block_b, fs_b, block_a, fs_a, freqs_b, psd_b_mean, freqs_a, psd_a_mean,
        profile, line_hz=line_hz, trials=trials,
    )

    # 6. Modality-adapted domain checks
    domain_checks = _modality_domain_checks(
        profile, block_a, fs_a, ch_a, freqs_a, psd_a_mean, bands_b, bands_a, line_a
    )

    # 7. Multi-dimensional traffic-light checklist & composite score
    checks = []
    warnings = []
    penalties = 0.0

    # Check A: Data Integrity
    if not finite_ok or not shape_ok or flat_recording:
        status_int = "FAIL"
        penalties += 50.0
        detail_int = (
            "Recording is empty or flatlined (zero variance)"
            if flat_recording
            else f"Finite fraction {ra_finite:.4f} below {scenario} floor {thr.get('finite_floor')}"
        )
        warnings.append(detail_int)
    elif sat_frac > 0.02:
        status_int = "WARN"
        penalties += 10.0
        detail_int = f"Saturation/clipping rail hit on {sat_frac:.2%} of samples"
        warnings.append(detail_int)
    else:
        status_int = "PASS"
        detail_int = f"Finite {ra_finite:.2%}, {n_ch_a}/{n_ch_b} ch retained, saturation {sat_frac:.2%}"
    checks.append({"dimension": "integrity", "label": "Data Integrity", "status": status_int, "value": f"{ra_finite:.2%}", "detail": detail_int})

    # Check B: Spectral & Line Noise
    snr_drop_thr = float(thr.get("snr_warn_drop_db", -6.0))
    line_after_db = line_a.get("ratio_db")
    if snr_change < snr_drop_thr:
        status_spec = "WARN"
        penalties += 15.0
        detail_spec = f"In-band SNR dropped {snr_change:+.1f} dB (threshold {snr_drop_thr:.1f} dB)"
        warnings.append(detail_spec)
    elif line_after_db is not None and line_after_db > 12.0:
        status_spec = "WARN"
        penalties += 12.0
        detail_spec = f"Residual {int(line_hz or 50)} Hz line noise remains elevated ({line_after_db:.1f} dB)"
        warnings.append(detail_spec)
    else:
        status_spec = "PASS"
        ln_txt = (
            f", {int(line_hz)} Hz {line_b['ratio_db']:.1f}→{line_after_db:.1f} dB"
            if line_supp_db is not None
            else ""
        )
        detail_spec = f"In-band SNR {snr_b:.1f}→{snr_a:.1f} dB ({snr_change:+.1f} dB){ln_txt}"
    checks.append({"dimension": "spectral", "label": "Spectral & Line Noise", "status": status_spec, "value": f"{snr_change:+.1f} dB", "detail": detail_spec})

    # Check C: Channel Health
    hf = float(channel_health.get("healthy_fraction", 0.0))
    n_flat = len(channel_health.get("flat_channels") or [])
    n_noisy = len(channel_health.get("noisy_channels") or [])
    if hf < 0.70 or (n_ch_a > 0 and n_flat == n_ch_a):
        status_ch = "FAIL" if n_flat == n_ch_a else "WARN"
        penalties += 25.0 if status_ch == "FAIL" else 15.0
        detail_ch = f"Healthy {hf:.0%} ({n_flat} flat, {n_noisy} outlier channels)"
        warnings.append(detail_ch)
    elif n_flat > 0 or n_noisy > max(1, int(0.1 * n_ch_a)):
        status_ch = "WARN"
        penalties += 8.0
        detail_ch = f"Healthy {hf:.0%} ({n_flat} flat, {n_noisy} outlier channels)"
        warnings.append(detail_ch)
    else:
        status_ch = "PASS"
        detail_ch = f"Healthy {hf:.0%} ({n_ch_a - channel_health.get('n_flagged', 0)}/{n_ch_a} ch within robust MAD bounds)"
    checks.append({"dimension": "channel_health", "label": "Channel Health", "status": status_ch, "value": f"{hf:.0%}", "detail": detail_ch})

    # Check D: Artifact Residual
    ar_b = float(artifact_residual["window_artifact_rate_before"])
    ar_a = float(artifact_residual["window_artifact_rate_after"])
    if ar_a > 0.25:
        status_art = "WARN"
        penalties += 12.0
        detail_art = f"Elevated residual burst windows: {ar_a:.1%} (before: {ar_b:.1%})"
        warnings.append(detail_art)
    else:
        status_art = "PASS"
        detail_art = f"Burst windows {ar_b:.1%}→{ar_a:.1%}, stationarity IQR/med {artifact_residual['stationarity_iqr_after']:.2f}"
    checks.append({"dimension": "artifact_residual", "label": "Artifact Residual", "status": status_art, "value": f"{ar_a:.1%}", "detail": detail_art})

    # Check E: Physiological Fidelity
    fid_flags = list(fidelity.get("flags") or [])
    if "spectral_collapse" in fid_flags:
        status_fid = "FAIL"
        penalties += 45.0
        detail_fid = f"Spectral collapse detected (power retention {fidelity['broadband_power_retention']:.3f})"
        warnings.append(detail_fid)
    elif fid_flags:
        status_fid = "WARN"
        penalties += 12.0
        detail_fid = f"Flags: {', '.join(fid_flags)} (spec corr={fidelity['spectral_correlation']:.2f})"
        warnings.append(detail_fid)
    else:
        status_fid = "PASS"
        ev_d = fidelity.get("evoked") or {}
        ev_txt = (
            f", evoked latency Δ={ev_d['latency_shift_ms']:.1f}ms"
            if ev_d.get("applicable")
            else ""
        )
        detail_fid = f"Spectral corr {fidelity['spectral_correlation']:.2f}, power retention {fidelity['broadband_power_retention']:.2f}{ev_txt}"
    checks.append({"dimension": "physiological_fidelity", "label": "Physiological Fidelity", "status": status_fid, "value": f"r={fidelity['spectral_correlation']:.2f}", "detail": detail_fid})

    # Check F: Modality Domain Checks
    dom_notes = list(domain_checks.get("notes") or [])
    if dom_notes:
        status_dom = "WARN"
        penalties += 8.0
        detail_dom = "; ".join(dom_notes)
        warnings.extend(dom_notes)
    else:
        status_dom = "PASS"
        detail_dom = f"{profile['label']} domain checks nominal"
    checks.append({"dimension": "domain_checks", "label": f"Domain ({profile['modality_key'].upper()})", "status": status_dom, "value": status_dom, "detail": detail_dom})

    score = max(0.0, min(100.0, round(100.0 - penalties, 1)))
    if score >= 85.0:
        letter_grade = "A"
    elif score >= 70.0:
        letter_grade = "B"
    elif score >= 55.0:
        letter_grade = "C"
    elif score >= 40.0:
        letter_grade = "D"
    else:
        letter_grade = "F"

    hard_fail = (not finite_ok) or (not shape_ok) or flat_recording or ("spectral_collapse" in fid_flags)
    overall_grade = "Fail" if hard_fail else "Pass"

    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    if n_fail > 0:
        verdict = (
            f"UNRELIABLE ({letter_grade}, {score:.0f}/100): {n_fail} critical QC failure(s) detected. "
            "Do not use downstream without revising the preprocessing pipeline."
        )
    elif n_warn > 0:
        verdict = (
            f"USABLE WITH CAVEATS ({letter_grade}, {score:.0f}/100): passed hard integrity gates with "
            f"{n_warn} advisory warning(s). Review flagged dimensions and the QC dashboard before analysis."
        )
    else:
        verdict = (
            f"RELIABLE ({letter_grade}, {score:.0f}/100): all {len(checks)} quantitative and "
            f"{profile['modality_key'].upper()} domain checks passed cleanly."
        )

    return {
        "before": {
            "n_channels": n_ch_b,
            "n_samples": n_s_b,
            "frequency_hz": fs_b,
            "stats": stats_b,
            "psd_snr_estimate": snr_b,
        },
        "after": {
            "n_channels": n_ch_a,
            "n_samples": n_s_a,
            "frequency_hz": fs_a,
            "stats": stats_a,
            "psd_snr_estimate": snr_a,
        },
        "dimensions": {
            "integrity": integrity,
            "spectral": spectral,
            "channel_health": channel_health,
            "artifact_residual": artifact_residual,
            "physiological_fidelity": fidelity,
            "domain_checks": domain_checks,
        },
        "overall": {
            "grade": overall_grade,
            "letter_grade": letter_grade,
            "score": score,
            "scenario": scenario,
            "modality": profile["modality_key"],
            "checks": checks,
            "warnings": warnings,
            "snr_change_db": snr_change,
            "qualitative_verdict": verdict,
        },
    }


def format_comprehensive_qc_markdown(metrics):
    """Render an executive traffic-light QC summary & detailed diagnostics in Markdown."""
    overall = metrics.get("overall") or {}
    dims = metrics.get("dimensions") or {}
    lines = [
        "## Executive QC Scorecard",
        "",
        f"- **Overall Verdict:** **{overall.get('grade', 'N/A')}** "
        f"(Grade **{overall.get('letter_grade', 'N/A')}**, Score **{overall.get('score', 'N/A')}/100**)",
        f"- **Modality Profile:** `{overall.get('modality', 'generic')}` · Scenario: `{overall.get('scenario', 'research')}`",
        f"- **Reliability Assessment:** {overall.get('qualitative_verdict', '')}",
        "",
        "| Dimension | Status | Key Value | Findings |",
        "|-----------|--------|-----------|----------|",
    ]
    icon_map = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}
    for chk in overall.get("checks") or []:
        st = icon_map.get(chk.get("status"), str(chk.get("status")))
        lines.append(
            f"| {chk.get('label')} | **{st}** | `{chk.get('value')}` | {chk.get('detail')} |"
        )
    lines.append("")

    spec = dims.get("spectral") or {}
    if spec:
        lines += [
            "## Spectral & Line-Noise Summary",
            "",
            "| Metric | Before | After | Delta |",
            "|--------|--------|-------|-------|",
            f"| In-band SNR (dB) | {spec.get('inband_snr_before_db')} | {spec.get('inband_snr_after_db')} | {spec.get('inband_snr_gain_db'):+.2f} dB |"
            if isinstance(spec.get("inband_snr_gain_db"), (int, float))
            else f"| In-band SNR (dB) | {spec.get('inband_snr_before_db')} | {spec.get('inband_snr_after_db')} | — |",
            f"| Slow-drift power fraction | {spec.get('slow_drift_fraction_before')} | {spec.get('slow_drift_fraction_after')} | — |",
        ]
        if spec.get("line_noise_hz"):
            lines.append(
                f"| Line noise ({int(spec['line_noise_hz'])} Hz, dB) | {spec.get('line_noise_before_db')} | "
                f"{spec.get('line_noise_after_db')} | -{spec.get('line_noise_suppression_db')} dB |"
                if spec.get("line_noise_suppression_db") is not None
                else f"| Line noise ({int(spec['line_noise_hz'])} Hz, dB) | {spec.get('line_noise_before_db')} | {spec.get('line_noise_after_db')} | — |"
            )
        lines.append("")
        bb = spec.get("band_power_before") or {}
        ba = spec.get("band_power_after") or {}
        if bb or ba:
            lines += ["### Relative Band Power", "", "| Band | Before | After |", "|------|--------|-------|"]
            for bname in sorted(set(bb) | set(ba)):
                lines.append(f"| `{bname}` | {bb.get(bname, '—')} | {ba.get(bname, '—')} |")
            lines.append("")

    ch = dims.get("channel_health") or {}
    if ch:
        lines += [
            "## Channel Health Audit",
            "",
            f"- Healthy channels: **{ch.get('healthy_fraction', 0.0):.0%}** "
            f"({ch.get('n_channels', 0) - ch.get('n_flagged', 0)}/{ch.get('n_channels', 0)})",
            f"- Median excess kurtosis: `{ch.get('median_kurtosis')}`",
        ]
        if ch.get("flat_channels"):
            lines.append(f"- Flat / dead channels: `{ch['flat_channels']}`")
        if ch.get("noisy_channels"):
            lines.append(f"- Robust-MAD variance outlier channels: `{ch['noisy_channels']}`")
        if ch.get("high_line_noise_channels"):
            lines.append(f"- Channels with residual line noise (>12 dB): `{ch['high_line_noise_channels']}`")
        lines.append("")

    fid = dims.get("physiological_fidelity") or {}
    if fid:
        lines += [
            "## Physiological Fidelity & Over-Cleaning Check",
            "",
            f"- Spectral shape correlation (in-band): `{fid.get('spectral_correlation')}`",
            f"- Broadband power retention: `{fid.get('broadband_power_retention')}`",
        ]
        if fid.get("aperiodic_slope_delta") is not None:
            lines.append(
                f"- 1/f aperiodic slope: `{fid.get('aperiodic_slope_before')}` → "
                f"`{fid.get('aperiodic_slope_after')}` (|Δ| = `{fid.get('aperiodic_slope_delta')}`)"
            )
        ev = fid.get("evoked") or {}
        if ev.get("applicable"):
            lines.append(
                f"- Evoked response ({ev.get('n_epochs_compared')} epochs): SNR `{ev.get('evoked_snr_before')}` → "
                f"`{ev.get('evoked_snr_after')}`, latency shift `{ev.get('latency_shift_ms')} ms` "
                f"(tol `{ev.get('latency_tolerance_ms')} ms`), waveform r=`{ev.get('evoked_waveform_corr')}`"
            )
        if fid.get("flags"):
            lines.append(f"- **Over-cleaning flags:** `{fid['flags']}`")
        lines.append("")

    dom = dims.get("domain_checks") or {}
    if dom and dom.get("metrics"):
        lines += [f"## Modality Domain Checks ({dom.get('profile_label', dom.get('modality', ''))})", ""]
        for k, v in dom["metrics"].items():
            lines.append(f"- `{k}`: `{v}`")
        for n in dom.get("notes") or []:
            lines.append(f"- **Note:** {n}")
        lines.append("")

    return "\n".join(lines)
# --- final_qc_suite: end ---


# --- qc_dashboard_plot: begin ---
def _plot_qc_dashboard(proc_data, proc_fs, proc_channels, out_path, *, raw_d=None, qc_report=None, modality="eeg"):
    """Render a 4-panel executive QC dashboard ({stem}_qc_dashboard.png)."""
    import matplotlib.pyplot as _plt
    import numpy as _np

    fig, axes = _plt.subplots(2, 2, figsize=(13.5, 8.6))
    ax_psd, ax_ch, ax_wave, ax_score = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Bounded float64 slices for fast, memory-safe plotting
    max_s_a = min(proc_data.shape[1], max(16, int(proc_fs * 120.0)))
    blk_a = _np.nan_to_num(_np.asarray(proc_data[:, :max_s_a], dtype=_np.float64))

    def _welch_mean(blk, fs):
        nt = blk.shape[-1]
        t_sec = 40.0 if fs < 25.0 else (4.0 if fs < 100.0 else 2.0)
        nperseg = int(min(nt, max(16, min(8192, round(fs * t_sec)))))
        try:
            from scipy.signal import welch as _w
            f, p = _w(blk, fs=fs, nperseg=nperseg, axis=-1)
        except Exception:
            win = _np.hanning(nt)
            sp = _np.fft.rfft((blk - _np.mean(blk, axis=-1, keepdims=True)) * win, axis=-1)
            p = (_np.abs(sp) ** 2) / max(fs * float(_np.sum(win ** 2)), 1e-30)
            f = _np.fft.rfftfreq(nt, 1.0 / fs)
        return f, _np.maximum(_np.mean(p, axis=0), 1e-35)

    # Panel 1: Before vs After PSD overlay
    fa, pa = _welch_mean(blk_a, proc_fs)
    fmax_plot = min(proc_fs / 2.0, 200.0 if proc_fs >= 400.0 else proc_fs / 2.0)
    if proc_fs < 25.0:
        fmax_plot = proc_fs / 2.0
    ma = (fa > 0) & (fa <= fmax_plot)
    if raw_d is not None and raw_d.get("data") is not None:
        rb = raw_d["data"]
        rfs = float(raw_d.get("frequency") or proc_fs)
        max_s_b = min(rb.shape[-1], max(16, int(rfs * 120.0)))
        blk_b = _np.nan_to_num(_np.asarray(rb[..., :max_s_b], dtype=_np.float64))
        if blk_b.ndim == 1:
            blk_b = blk_b[None, :]
        fb, pb = _welch_mean(blk_b, rfs)
        mb = (fb > 0) & (fb <= fmax_plot)
        if mb.any():
            ax_psd.plot(fb[mb], 10.0 * _np.log10(pb[mb]), color="#94a3b8", lw=1.2, alpha=0.85, label="Before (raw)")
    if ma.any():
        ax_psd.plot(fa[ma], 10.0 * _np.log10(pa[ma]), color="#2563eb", lw=1.6, label="After (processed)")
    for lhz in (50.0, 60.0):
        if lhz < fmax_plot:
            ax_psd.axvline(lhz, color="#ef4444", ls="--", lw=0.7, alpha=0.45)
    ax_psd.set_title("1. Power Spectral Density (Before vs After)", fontweight="bold", fontsize=10)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Power (dB)")
    ax_psd.legend(fontsize=8, frameon=False)
    ax_psd.grid(True, alpha=0.25)

    # Panel 2: Per-channel robust MAD log-variance z-score
    stds = _np.std(blk_a, axis=1)
    lv = _np.log10(_np.maximum(stds ** 2, 1e-35))
    med = float(_np.median(lv))
    mad = float(_np.median(_np.abs(lv - med))) * 1.4826
    z = (lv - med) / mad if mad > 1e-6 else _np.zeros_like(lv)
    n_ch = len(z)
    idx = _np.arange(n_ch)
    colors = ["#ef4444" if (stds[i] <= 1e-30 or abs(z[i]) > 3.5) else "#3b82f6" for i in range(n_ch)]
    ax_ch.bar(idx, z, color=colors, width=0.8, alpha=0.85)
    ax_ch.axhline(3.5, color="#ef4444", ls="--", lw=0.8, alpha=0.6)
    ax_ch.axhline(-3.5, color="#ef4444", ls="--", lw=0.8, alpha=0.6)
    ax_ch.axhline(0.0, color="#64748b", lw=0.6, alpha=0.6)
    if n_ch <= 24 and proc_channels and len(proc_channels) == n_ch:
        ax_ch.set_xticks(idx)
        ax_ch.set_xticklabels(proc_channels, rotation=60, fontsize=7)
    else:
        ax_ch.set_xlabel("Channel index")
    ax_ch.set_ylabel("Robust MAD z-score (log-var)")
    ax_ch.set_title("2. Channel Health (Red: |z|>3.5 or Flat)", fontweight="bold", fontsize=10)
    ax_ch.grid(True, axis="y", alpha=0.25)

    # Panel 3: Window RMS stationarity envelope (across recording timeline)
    win = max(8, int(round(max(proc_fs, 1.0) * (5.0 if proc_fs < 25.0 else 1.0))))
    n_win = blk_a.shape[1] // win
    if n_win >= 2:
        tr = blk_a[:, : n_win * win].reshape(blk_a.shape[0], n_win, win)
        w_rms = _np.sqrt(_np.mean(tr ** 2, axis=2))
        w_med = _np.median(w_rms, axis=0)
        w_p90 = _np.percentile(w_rms, 90, axis=0)
        t_axis = (_np.arange(n_win) + 0.5) * (win / max(proc_fs, 1e-3))
        ax_wave.fill_between(t_axis, w_med, w_p90, color="#93c5fd", alpha=0.45, label="Median–90th pct")
        ax_wave.plot(t_axis, w_med, color="#1d4ed8", lw=1.4, label="Channel-median RMS")
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Window RMS")
        ax_wave.legend(fontsize=8, frameon=False)
    else:
        ax_wave.text(0.5, 0.5, "Recording too short for windowed stationarity", ha="center", va="center", color="#64748b")
    ax_wave.set_title("3. Temporal Amplitude Stationarity", fontweight="bold", fontsize=10)
    ax_wave.grid(True, alpha=0.25)

    # Panel 4: Quantitative QC Scorecard from qc_report.json
    ax_score.axis("off")
    ax_score.set_title("4. Executive QC Scorecard", fontweight="bold", fontsize=10)
    overall = ((qc_report or {}).get("metrics") or {}).get("overall") or {}
    checks = overall.get("checks") or []
    grade_str = overall.get("letter_grade") or overall.get("grade") or "N/A"
    score_val = overall.get("score")
    header_txt = (
        f"Grade: {grade_str} ({score_val:.0f}/100)  ·  Modality: {str(modality).upper()}"
        if isinstance(score_val, (int, float))
        else f"Status: {grade_str}  ·  Modality: {str(modality).upper()}"
    )
    ax_score.text(0.02, 0.94, header_txt, fontsize=11, fontweight="bold", color="#0f172a", transform=ax_score.transAxes, va="top")
    color_map = {"PASS": "#059669", "WARN": "#d97706", "FAIL": "#dc2626"}
    y = 0.80
    if checks:
        for chk in checks[:6]:
            st = str(chk.get("status") or "PASS")
            col = color_map.get(st, "#334155")
            lbl = str(chk.get("label") or chk.get("dimension") or "")
            val = str(chk.get("value") or "")
            det = str(chk.get("detail") or "")
            if len(det) > 64:
                det = det[:61] + "..."
            ax_score.text(0.02, y, f"[{st}]", fontsize=8.5, fontweight="bold", color=col, transform=ax_score.transAxes, va="top", family="monospace")
            ax_score.text(0.16, y, f"{lbl}: {val}", fontsize=8.5, fontweight="bold", color="#1e293b", transform=ax_score.transAxes, va="top")
            ax_score.text(0.16, y - 0.055, det, fontsize=7.5, color="#475569", transform=ax_score.transAxes, va="top")
            y -= 0.125
    else:
        ax_score.text(0.02, 0.72, "Run code/qc.py before vis.py to populate scorecard.", fontsize=9, color="#64748b", transform=ax_score.transAxes, va="top")

    fig.suptitle(f"EasyBCI Final QC Dashboard ({str(modality).upper()})", fontweight="bold", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130, facecolor="white", bbox_inches="tight")
    _plt.close(fig)
# --- qc_dashboard_plot: end ---


def _extract_block(begin_marker: str, end_marker: str) -> str:
    src = Path(__file__).read_text(encoding="utf-8")
    b_line = "\n" + begin_marker + "\n"
    e_line = "\n" + end_marker
    i = src.index(b_line)
    j = src.index(e_line, i + len(b_line))
    return src[i + len(b_line):j].strip("\n") + "\n"


def inline_source() -> str:
    """Return the self-contained final QC suite block for generated ``code/qc.py``."""
    return _extract_block("# --- final_qc_suite: begin ---", "# --- final_qc_suite: end ---")


def inline_dashboard_plot_source() -> str:
    """Return the self-contained 4-panel QC dashboard plotter for generated ``code/vis.py``."""
    return _extract_block("# --- qc_dashboard_plot: begin ---", "# --- qc_dashboard_plot: end ---")
