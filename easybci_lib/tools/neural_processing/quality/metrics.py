"""Enhanced QC metrics — quantitative signal quality assessment.

Computes before/after preprocessing metrics to quantify:
- SNR per frequency band (dB improvement)
- Artifact residual rate (% epochs still contaminated)
- Information retention (ERP waveform correlation)
- Cross-channel consistency index (variance distribution change)

All metrics return numeric scores suitable for automated pass/fail decisions
and for inclusion in QC reports.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class QCMetrics:
    """Comprehensive QC metrics comparing pre- and post-processing signals."""

    # --- SNR ---
    snr_before: Dict[str, float] = field(default_factory=dict)
    snr_after: Dict[str, float] = field(default_factory=dict)
    snr_improvement_db: Dict[str, float] = field(default_factory=dict)

    # --- Artifact residual ---
    artifact_residual_ratio: float = 0.0
    artifact_epochs_before: int = 0
    artifact_epochs_after: int = 0
    total_epochs: int = 0

    # --- Information retention ---
    waveform_correlation: float = 1.0
    variance_retention: float = 1.0
    spectral_correlation: float = 1.0

    # --- Cross-channel consistency ---
    consistency_before: float = 0.0
    consistency_after: float = 0.0
    consistency_improvement: float = 0.0

    # --- Overall assessment ---
    overall_score: float = 1.0
    grade: str = "A"
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snr": {
                "before": {k: round(v, 1) for k, v in self.snr_before.items()},
                "after": {k: round(v, 1) for k, v in self.snr_after.items()},
                "improvement_db": {k: round(v, 1) for k, v in self.snr_improvement_db.items()},
            },
            "artifact_residual": {
                "ratio": round(self.artifact_residual_ratio, 4),
                "epochs_before": self.artifact_epochs_before,
                "epochs_after": self.artifact_epochs_after,
                "total_epochs": self.total_epochs,
            },
            "information_retention": {
                "waveform_correlation": round(self.waveform_correlation, 4),
                "variance_retention": round(self.variance_retention, 4),
                "spectral_correlation": round(self.spectral_correlation, 4),
            },
            "channel_consistency": {
                "before": round(self.consistency_before, 4),
                "after": round(self.consistency_after, 4),
                "improvement": round(self.consistency_improvement, 4),
            },
            "overall": {
                "score": round(self.overall_score, 3),
                "grade": self.grade,
                "warnings": self.warnings,
            },
        }


_STANDARD_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 100.0),
}


def compute_qc_metrics(
    before: np.ndarray,
    after: np.ndarray,
    frequency_before: float,
    frequency_after: float,
    channels_before: Optional[List[str]] = None,
    channels_after: Optional[List[str]] = None,
) -> QCMetrics:
    """Compute comprehensive QC metrics comparing before/after preprocessing.

    Parameters
    ----------
    before : ndarray, shape (n_channels, n_samples)
        Raw data before preprocessing.
    after : ndarray, shape (n_channels, n_samples)
        Processed data after preprocessing.
    frequency_before : float
        Sampling rate before processing.
    frequency_after : float
        Sampling rate after processing (may differ if resampled).
    channels_before, channels_after : list of str, optional
        Channel names (for alignment when channels were dropped).

    Returns
    -------
    QCMetrics with all fields populated.
    """
    metrics = QCMetrics()

    before_2d = _ensure_2d(before)
    after_2d = _ensure_2d(after)

    _compute_snr(before_2d, after_2d, frequency_before, frequency_after, metrics)
    _compute_artifact_residual(after_2d, frequency_after, metrics, before_2d, frequency_before)
    _compute_information_retention(before_2d, after_2d, frequency_before, frequency_after, metrics)
    _compute_channel_consistency(before_2d, after_2d, metrics)
    _compute_overall(metrics)

    return metrics


def _ensure_2d(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1:
        return data.reshape(1, -1)
    if data.ndim == 3:
        n_seg, n_ch, n_t = data.shape
        return data.reshape(n_seg * n_ch, n_t)
    return data


def _compute_snr(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    metrics: QCMetrics,
) -> None:
    """Compute per-band SNR before and after processing."""
    metrics.snr_before = _band_snr(before, fs_before)
    metrics.snr_after = _band_snr(after, fs_after)

    for band in metrics.snr_before:
        if band in metrics.snr_after:
            metrics.snr_improvement_db[band] = metrics.snr_after[band] - metrics.snr_before[band]


def _multi_segment_welch_psd(
    data: np.ndarray,
    fs: float,
    *,
    max_segments: int = 10,
    seg_s: float = 60.0,
    win_s: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-recording multi-segment Welch PSD averaged over evenly spaced excerpts.

    Returns ``(freqs, median_psd_across_channels)``. Uses ``scipy.signal.welch``
    when available and falls back to windowed overlapping numpy FFT segments.
    Window duration auto-expands at low sampling rates (e.g. optical/hemodynamic
    recordings) so sub-Hz bands remain spectrally resolved.
    """
    n_channels, n_samples = data.shape
    if n_samples < 32 or fs <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    eff_win_s = float(win_s) if win_s is not None else (
        max(4.0, min(60.0, 128.0 / fs)) if fs < 32.0 else 4.0
    )
    eff_seg_s = max(float(seg_s), eff_win_s * 2.0)
    seg_len = min(n_samples, max(64, int(round(eff_seg_s * fs))))
    if n_samples <= seg_len:
        starts = [0]
    else:
        n_segs = min(max_segments, max(1, n_samples // seg_len))
        starts = [int(s) for s in np.linspace(0, n_samples - seg_len, n_segs)]

    nperseg = min(seg_len, max(32, int(round(eff_win_s * fs))))
    try:
        from scipy.signal import welch
        psd_accum = None
        freqs = np.array([], dtype=np.float64)
        for st in starts:
            seg = np.asarray(data[:, st : st + seg_len], dtype=np.float64)
            seg = np.where(np.isfinite(seg), seg, 0.0)
            f, p = welch(seg, fs=fs, nperseg=min(nperseg, seg.shape[1]), axis=1)
            freqs = f
            psd_accum = p if psd_accum is None else (psd_accum + p)
        if psd_accum is None:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        psd_mean = psd_accum / len(starts)
        return freqs, np.median(psd_mean, axis=0)
    except Exception:
        from numpy.fft import rfft, rfftfreq
        n_fft = min(nperseg, seg_len)
        freqs = rfftfreq(n_fft, 1.0 / fs)
        win = np.hanning(n_fft)
        psd_list = []
        for st in starts:
            seg = np.asarray(data[:, st : st + n_fft], dtype=np.float64)
            seg = np.where(np.isfinite(seg), seg, 0.0)
            fft_mag = np.abs(rfft(seg * win, axis=1)) ** 2
            psd_list.append(fft_mag)
        psd_mean = np.mean(psd_list, axis=0)
        return freqs, np.median(psd_mean, axis=0)


def _line_noise_notch_mask(freqs: np.ndarray) -> np.ndarray:
    """Boolean mask True for frequencies outside 50/60 Hz line-noise notch bands."""
    return ~(((freqs >= 48.0) & (freqs <= 52.0)) | ((freqs >= 58.0) & (freqs <= 62.0)))


def _band_snr(
    data: np.ndarray,
    fs: float,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Estimate SNR per frequency band using full-recording multi-segment Welch PSD.

    Scale-invariant (relative epsilon prevents femtotesla signals from hitting a
    fixed floor) and adapts frequency bands automatically when sampling rate lies
    outside classical electrophysiology ranges (low-rate optical or high-rate AP).
    """
    n_channels, n_samples = data.shape
    nyquist = fs / 2.0
    if n_samples < 64 or fs <= 0:
        return {}

    freqs, psd_median = _multi_segment_welch_psd(data, fs)
    if freqs.size == 0 or psd_median.size == 0:
        return {}
    peak_psd = float(np.max(psd_median))
    if peak_psd <= 0.0:
        return {}
    eps = max(1e-35, 1e-12 * peak_psd)
    psd_db = 10.0 * np.log10(psd_median + eps)

    not_notch = _line_noise_notch_mask(freqs)
    if bands is not None:
        active_bands = dict(bands)
        f_span_lo = min(lo for lo, _ in active_bands.values()) if active_bands else float(freqs[1])
        f_span_hi = max(hi for _, hi in active_bands.values()) if active_bands else nyquist
    elif nyquist < 10.0:
        # Low-rate recordings (e.g. optical/hemodynamic): sub-Nyquist relative bands.
        df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.01
        active_bands = {
            "low": (max(df, 0.002 * nyquist), 0.08 * nyquist),
            "mid": (0.08 * nyquist, 0.30 * nyquist),
            "high": (0.30 * nyquist, 0.85 * nyquist),
        }
        f_span_lo, f_span_hi = max(df, 0.002 * nyquist), 0.90 * nyquist
    else:
        active_bands = dict(_STANDARD_BANDS)
        if nyquist > 2000.0:
            # High-rate recordings (e.g. multi-unit / action potential): include HF band.
            active_bands["high_freq"] = (300.0, min(3000.0, 0.85 * nyquist))
            f_span_lo, f_span_hi = 0.5, min(3500.0, 0.90 * nyquist)
        else:
            f_span_lo, f_span_hi = 0.5, min(100.0, nyquist - 0.5)

    valid_mask = (freqs >= f_span_lo) & (freqs <= f_span_hi) & not_notch
    if not valid_mask.any():
        valid_mask = (freqs > 0.0) & (freqs <= nyquist)
    noise_floor = float(np.percentile(psd_db[valid_mask], 10)) if valid_mask.any() else 0.0

    result = {}
    for band_name, (f_low, f_high) in active_bands.items():
        if f_low >= nyquist:
            continue
        band_mask = (freqs >= f_low) & (freqs <= min(f_high, nyquist)) & not_notch
        if not band_mask.any():
            band_mask = (freqs >= f_low) & (freqs <= min(f_high, nyquist))
        if band_mask.any():
            band_power = float(np.mean(psd_db[band_mask]))
            result[band_name] = band_power - noise_floor
    return result


def _per_channel_artifact_thresholds(abs_data: np.ndarray) -> np.ndarray:
    """Per-channel robust MAD amplitude thresholds so one loose electrode cannot hide others."""
    med = np.median(abs_data, axis=1)
    mad = 1.4826 * np.median(np.abs(abs_data - med[:, None]), axis=1)
    scale = np.maximum(mad, med)
    thr = np.where(scale > 1e-30, med + 8.0 * scale, np.inf)
    return thr[:, None]


def _compute_artifact_residual(
    after: np.ndarray,
    fs_after: float,
    metrics: QCMetrics,
    before: np.ndarray,
    fs_before: float,
) -> None:
    """Compute artifact contamination ratio using per-channel robust MAD thresholds."""
    window_samples = max(4, int(fs_after * 0.5))
    n_channels, n_samples = after.shape
    n_windows = max(1, n_samples // window_samples)

    abs_after = np.abs(np.where(np.isfinite(after), after, 0.0))
    thresholds_after = _per_channel_artifact_thresholds(abs_after)

    artifact_windows_after = 0
    for w in range(n_windows):
        start = w * window_samples
        end = min(start + window_samples, n_samples)
        if np.any(abs_after[:, start:end] > thresholds_after):
            artifact_windows_after += 1

    # Also count before for comparison
    window_samples_b = max(4, int(fs_before * 0.5))
    n_samples_b = before.shape[1]
    n_windows_b = max(1, n_samples_b // window_samples_b)
    abs_before = np.abs(np.where(np.isfinite(before), before, 0.0))
    thresholds_before = _per_channel_artifact_thresholds(abs_before)

    artifact_windows_before = 0
    for w in range(n_windows_b):
        start = w * window_samples_b
        end = min(start + window_samples_b, n_samples_b)
        if np.any(abs_before[:, start:end] > thresholds_before):
            artifact_windows_before += 1

    metrics.artifact_epochs_before = artifact_windows_before
    metrics.artifact_epochs_after = artifact_windows_after
    metrics.total_epochs = n_windows
    metrics.artifact_residual_ratio = artifact_windows_after / n_windows if n_windows > 0 else 0.0


def _compute_information_retention(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    metrics: QCMetrics,
) -> None:
    """Quantify how much useful signal is retained after processing.

    Uses three complementary measures:
    - Waveform correlation (time domain)
    - Variance retention ratio
    - Spectral shape correlation
    """
    n_ch_before = before.shape[0]
    n_ch_after = after.shape[0]
    n_ch = min(n_ch_before, n_ch_after)

    # Align sample counts (if resampled, compare at same effective duration)
    dur_before = before.shape[1] / fs_before if fs_before > 0 else 0
    dur_after = after.shape[1] / fs_after if fs_after > 0 else 0
    common_dur = min(dur_before, dur_after)

    if common_dur <= 0:
        return

    # Resample shorter to match (simple decimation for comparison)
    n_samp_b = min(before.shape[1], int(common_dur * fs_before))
    n_samp_a = min(after.shape[1], int(common_dur * fs_after))

    # Use common time resolution for comparison
    n_compare = min(n_samp_b, n_samp_a, 10000)
    indices_b = np.linspace(0, n_samp_b - 1, n_compare, dtype=int)
    indices_a = np.linspace(0, n_samp_a - 1, n_compare, dtype=int)

    b_aligned = before[:n_ch, :][:, indices_b]
    a_aligned = after[:n_ch, :][:, indices_a]

    # Waveform correlation (per-channel, then median)
    correlations = []
    for ch in range(n_ch):
        b_ch = b_aligned[ch] - np.mean(b_aligned[ch])
        a_ch = a_aligned[ch] - np.mean(a_aligned[ch])
        norm_b = np.linalg.norm(b_ch)
        norm_a = np.linalg.norm(a_ch)
        if norm_b > 1e-30 and norm_a > 1e-30:
            corr = float(np.dot(b_ch, a_ch) / (norm_b * norm_a))
            correlations.append(max(0.0, corr))
    metrics.waveform_correlation = float(np.median(correlations)) if correlations else 1.0

    # Variance retention (scale-invariant floor for femtotesla signals)
    var_before = np.var(b_aligned, axis=1)
    var_after = np.var(a_aligned, axis=1)
    valid = var_before > 1e-35
    if valid.any():
        ratios = var_after[valid] / var_before[valid]
        metrics.variance_retention = float(np.median(np.clip(ratios, 0, 2)))
    else:
        metrics.variance_retention = 1.0

    # Spectral shape correlation
    metrics.spectral_correlation = _spectral_shape_correlation(
        before[:n_ch, :n_samp_b], after[:n_ch, :n_samp_a], fs_before, fs_after
    )


def _spectral_shape_correlation(
    before: np.ndarray, after: np.ndarray, fs_b: float, fs_a: float
) -> float:
    """Correlation of full-recording multi-segment Welch PSD shapes between before and after."""
    freqs_b, psd_b = _multi_segment_welch_psd(before, fs_b)
    freqs_a, psd_a = _multi_segment_welch_psd(after, fs_a)
    if freqs_b.size < 4 or freqs_a.size < 4:
        return 1.0

    # Interpolate to common frequency axis up to the shared Nyquist.
    f_max = min(float(freqs_b[-1]), float(freqs_a[-1]))
    if f_max <= 0:
        return 1.0
    common_f = np.linspace(0.0, f_max, min(len(psd_b), len(psd_a), 100))
    psd_b_interp = np.interp(common_f, freqs_b, psd_b)
    psd_a_interp = np.interp(common_f, freqs_a, psd_a)

    # Normalize and correlate (scale-invariant epsilon for femtotesla signals)
    norm_b = float(np.linalg.norm(psd_b_interp))
    norm_a = float(np.linalg.norm(psd_a_interp))
    if norm_b <= 1e-35 or norm_a <= 1e-35:
        return 1.0
    psd_b_norm = psd_b_interp / norm_b
    psd_a_norm = psd_a_interp / norm_a

    return float(max(0.0, np.dot(psd_b_norm, psd_a_norm)))


def _compute_channel_consistency(
    before: np.ndarray, after: np.ndarray, metrics: QCMetrics
) -> None:
    """Measure cross-channel variance consistency improvement."""
    std_before = np.std(before, axis=1)
    std_after = np.std(after, axis=1)

    median_b = np.median(std_before)
    median_a = np.median(std_after)

    if median_b > 0 and before.shape[0] > 1:
        cv_b = np.std(std_before) / median_b
        metrics.consistency_before = float(max(0.0, 1.0 - min(cv_b, 3.0) / 3.0))
    if median_a > 0 and after.shape[0] > 1:
        cv_a = np.std(std_after) / median_a
        metrics.consistency_after = float(max(0.0, 1.0 - min(cv_a, 3.0) / 3.0))

    metrics.consistency_improvement = metrics.consistency_after - metrics.consistency_before


def _compute_overall(metrics: QCMetrics) -> None:
    """Compute overall score and grade from component metrics."""
    scores = []
    warnings = []

    # SNR improvement (positive is good)
    snr_vals = list(metrics.snr_improvement_db.values())
    if snr_vals:
        avg_snr_improvement = np.mean(snr_vals)
        snr_score = np.clip(0.5 + avg_snr_improvement / 20.0, 0, 1)
        scores.append(snr_score * 0.25)
        if avg_snr_improvement < -3:
            warnings.append(f"SNR decreased by {abs(avg_snr_improvement):.1f} dB on average")

    # Artifact residual (lower is better)
    artifact_score = 1.0 - min(1.0, metrics.artifact_residual_ratio * 5)
    scores.append(artifact_score * 0.25)
    if metrics.artifact_residual_ratio > 0.2:
        warnings.append(f"{metrics.artifact_residual_ratio*100:.0f}% of epochs still contain artifacts")

    # Information retention (higher is better, but some loss is expected)
    retention_score = (
        metrics.waveform_correlation * 0.4
        + min(1.0, metrics.variance_retention) * 0.3
        + metrics.spectral_correlation * 0.3
    )
    scores.append(retention_score * 0.30)
    if metrics.waveform_correlation < 0.5:
        warnings.append(f"Low waveform retention ({metrics.waveform_correlation:.2f}) — signal may be over-filtered")

    # Channel consistency improvement
    consistency_score = max(0, min(1.0, 0.5 + metrics.consistency_improvement))
    scores.append(consistency_score * 0.20)

    metrics.overall_score = sum(scores) if scores else 0.5
    metrics.warnings = warnings

    # Grade assignment
    s = metrics.overall_score
    if s >= 0.85:
        metrics.grade = "A"
    elif s >= 0.70:
        metrics.grade = "B"
    elif s >= 0.55:
        metrics.grade = "C"
    elif s >= 0.40:
        metrics.grade = "D"
    else:
        metrics.grade = "F"
