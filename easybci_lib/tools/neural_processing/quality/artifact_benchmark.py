"""Modality-agnostic synthetic artifact injection and ground-truth recovery benchmark.

Provides an absolute, label-free verification anchor for research-mode data
governance across arbitrary sampling rates, channel counts, and physical units:
- Extensible ``ARTIFACT_INJECTORS`` registry whose parameters scale purely from
  input signal statistics (channel std, sampling rate, duration) — zero modality
  literals or fixed physical unit constants.
- Two-axis ground-truth recovery evaluation against the uncontaminated signal:
  1. ``artifact_removal``: fraction of the injected artifact component eliminated
     (measured via orthogonal projection of residual error onto the injected
     artifact vector).
  2. ``signal_preservation``: fidelity of the cleaned output against ground-truth
     clean signal (intact-channel waveform correlation + spectral fidelity).
- ``pareto_front`` helper for two-objective (removal vs preservation) ranking so
  neither passthrough (zero removal) nor destructive over-filtering (low
  preservation) can outscore balanced governance pipelines.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from easybci_lib.tools.neural_processing.quality.physiological_fidelity import (
    compute_spectral_fidelity,
)

InjectorFn = Callable[
    [np.ndarray, float, np.random.Generator, Dict[str, Any]],
    Tuple[np.ndarray, Dict[str, Any]],
]


def _ensure_2d_f64(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 3:
        return arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
    return arr


def _channel_scales(clean: np.ndarray) -> np.ndarray:
    stds = np.std(clean, axis=1)
    pos = stds[stds > 1e-35]
    fallback = float(np.median(pos)) if pos.size else 1.0
    return np.where(stds > 1e-35, stds, fallback)


def _inject_narrowband_interference(
    clean: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Inject Nyquist-valid sinusoidal narrowband interference across channels."""
    n_ch, n_samp = clean.shape
    t = np.arange(n_samp, dtype=np.float64) / float(fs)
    default_hz = 50.0 if 50.0 < 0.45 * fs else round(0.38 * fs, 4)
    freq_hz = float(params.get("freq_hz", default_hz))
    if freq_hz >= 0.49 * fs:
        freq_hz = round(0.38 * fs, 4)
    amp_ratio = float(params.get("amp_ratio", 2.5))
    scales = _channel_scales(clean)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    gains = rng.uniform(0.8, 1.2, size=(n_ch, 1))
    artifact = (scales[:, None] * amp_ratio * gains) * np.sin(2.0 * np.pi * freq_hz * t + phase)[None, :]
    return artifact, {
        "kind": "narrowband_interference",
        "freq_hz": freq_hz,
        "amp_ratio": amp_ratio,
        "affected_channels": list(range(n_ch)),
    }


def _inject_slow_drift(
    clean: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Inject ultra-low-frequency baseline drift below the signal passband."""
    n_ch, n_samp = clean.shape
    dur_s = n_samp / float(fs)
    t = np.arange(n_samp, dtype=np.float64) / float(fs)
    default_hz = min(0.05, 0.5 / max(dur_s, 1.0), 0.0005 * fs)
    drift_hz = float(params.get("drift_hz", max(1e-4, default_hz)))
    amp_ratio = float(params.get("amp_ratio", 3.0))
    scales = _channel_scales(clean)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_ch, 1))
    artifact = (scales[:, None] * amp_ratio) * np.sin(2.0 * np.pi * drift_hz * t[None, :] + phases)
    return artifact, {
        "kind": "slow_drift",
        "drift_hz": round(drift_hz, 6),
        "amp_ratio": amp_ratio,
        "affected_channels": list(range(n_ch)),
    }


def _inject_transient_burst(
    clean: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Inject localized high-amplitude transient pulses on a subset of channels."""
    n_ch, n_samp = clean.shape
    artifact = np.zeros_like(clean)
    n_aff = max(1, min(n_ch, int(params.get("n_channels", max(1, n_ch // 4)))))
    aff_ch = sorted(int(i) for i in rng.choice(n_ch, size=n_aff, replace=False))
    n_pulses = int(params.get("n_pulses", max(3, min(15, int(n_samp / max(fs * 4.0, 1.0))))))
    width_samp = max(4, int(round(float(params.get("width_s", min(0.25, max(4.0 / fs, 0.02)))) * fs)))
    amp_ratio = float(params.get("amp_ratio", 8.0))
    scales = _channel_scales(clean)
    half_w = max(2, width_samp // 2)
    pulse_env = np.hanning(2 * half_w)

    centers: List[int] = []
    if n_samp > 4 * half_w:
        centers = sorted(int(c) for c in rng.integers(2 * half_w, n_samp - 2 * half_w, size=n_pulses))
    for c in centers:
        sign = float(rng.choice([-1.0, 1.0]))
        for ch in aff_ch:
            artifact[ch, c - half_w : c + half_w] += sign * amp_ratio * scales[ch] * pulse_env

    return artifact, {
        "kind": "transient_burst",
        "n_pulses": len(centers),
        "width_samples": 2 * half_w,
        "amp_ratio": amp_ratio,
        "affected_channels": aff_ch,
    }


def _inject_channel_dropout(
    clean: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Simulate dead/flat channel dropout by cancelling signal on target channels."""
    _ = fs
    n_ch, _ = clean.shape
    n_drop = max(1, min(max(1, n_ch - 1), int(params.get("n_channels", max(1, n_ch // 8)))))
    drop_ch = sorted(int(i) for i in rng.choice(n_ch, size=n_drop, replace=False))
    artifact = np.zeros_like(clean)
    for ch in drop_ch:
        artifact[ch, :] = -clean[ch, :]
    return artifact, {
        "kind": "channel_dropout",
        "affected_channels": drop_ch,
    }


def _inject_amplitude_scale_fault(
    clean: np.ndarray,
    fs: float,
    rng: np.random.Generator,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Inject a gain/unit miscalibration on selected channels."""
    _ = fs
    n_ch, _ = clean.shape
    gain = float(params.get("gain_factor", 10.0))
    n_aff = max(1, min(n_ch, int(params.get("n_channels", max(1, n_ch // 4)))))
    aff_ch = sorted(int(i) for i in rng.choice(n_ch, size=n_aff, replace=False))
    artifact = np.zeros_like(clean)
    for ch in aff_ch:
        artifact[ch, :] = (gain - 1.0) * clean[ch, :]
    return artifact, {
        "kind": "amplitude_scale_fault",
        "gain_factor": gain,
        "affected_channels": aff_ch,
    }


ARTIFACT_INJECTORS: Dict[str, InjectorFn] = {
    "narrowband_interference": _inject_narrowband_interference,
    "slow_drift": _inject_slow_drift,
    "transient_burst": _inject_transient_burst,
    "channel_dropout": _inject_channel_dropout,
    "amplitude_scale_fault": _inject_amplitude_scale_fault,
}


def register_artifact_injector(name: str, fn: InjectorFn) -> None:
    """Register an additional synthetic artifact injector."""
    ARTIFACT_INJECTORS[name] = fn


def inject_artifacts(
    clean: np.ndarray,
    fs: float,
    specs: Iterable[Dict[str, Any]],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Inject one or more data-scaled artifacts onto a clean recording.

    Returns ``{"contaminated", "artifact", "injections", "unknown_injectors"}``.
    Unknown injector names are surfaced explicitly rather than silently dropped.
    """
    c2 = _ensure_2d_f64(clean)
    rng = np.random.default_rng(seed)
    total_artifact = np.zeros_like(c2)
    records: List[Dict[str, Any]] = []
    unknown: List[str] = []

    for spec in specs or []:
        if not isinstance(spec, dict):
            continue
        kind = str(spec.get("kind") or "").strip()
        fn = ARTIFACT_INJECTORS.get(kind)
        if fn is None:
            unknown.append(kind)
            continue
        art, meta = fn(c2, float(fs), rng, spec)
        total_artifact += art
        records.append(meta)

    contaminated = c2 + total_artifact
    return {
        "contaminated": contaminated.astype(clean.dtype if np.issubdtype(clean.dtype, np.floating) else np.float32),
        "artifact": total_artifact,
        "injections": records,
        "unknown_injectors": sorted(set(unknown)),
    }


def evaluate_artifact_recovery(
    clean: np.ndarray,
    contaminated: np.ndarray,
    processed: np.ndarray,
    fs: float,
    *,
    injected_artifact: Optional[np.ndarray] = None,
    freq_band: Optional[Tuple[float, float]] = None,
    fs_processed: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate ground-truth artifact removal vs clean-signal preservation.

    When channels were dropped by the pipeline, evaluation aligns on the leading
    shared channel count (or caller-aligned subset). All quantities are scale-
    invariant and work across arbitrary physical units and sampling rates.
    """
    c2 = _ensure_2d_f64(clean)
    x2 = _ensure_2d_f64(contaminated)
    y2 = _ensure_2d_f64(processed)
    fs_p = float(fs_processed) if fs_processed is not None else float(fs)

    n_ch = min(c2.shape[0], x2.shape[0], y2.shape[0])
    n_t = min(c2.shape[1], x2.shape[1], y2.shape[1])
    c_a = c2[:n_ch, :n_t]
    x_a = x2[:n_ch, :n_t]
    y_a = y2[:n_ch, :n_t]
    art = (
        _ensure_2d_f64(injected_artifact)[:n_ch, :n_t]
        if injected_artifact is not None
        else (x_a - c_a)
    )

    art_norm2 = float(np.sum(art ** 2))
    err_after = y_a - c_a
    err_norm2 = float(np.sum(err_after ** 2))

    # 1. Exact artifact-subspace removal via orthogonal projection onto A:
    #    passthrough (Y = C + A) -> proj = 1.0 -> removal = 0.0
    #    ideal (Y = C)           -> proj = 0.0 -> removal = 1.0
    if art_norm2 > 1e-35:
        proj_after = float(np.sum(err_after * art) / art_norm2)
        artifact_removal = float(np.clip(1.0 - abs(proj_after), 0.0, 1.0))
        snr_gain_db = float(
            10.0 * np.log10((art_norm2 + 1e-35) / (err_norm2 + 1e-35))
        )
    else:
        artifact_removal = 0.0
        snr_gain_db = 0.0

    # 2. Ground-truth clean signal preservation (waveform correlation + spectral fidelity vs CLEAN).
    corrs: List[float] = []
    for ch in range(n_ch):
        sc = c_a[ch] - np.mean(c_a[ch])
        sy = y_a[ch] - np.mean(y_a[ch])
        ns = float(np.linalg.norm(sc))
        ny = float(np.linalg.norm(sy))
        if ns > 1e-30 and ny > 1e-30:
            corrs.append(max(0.0, float(np.dot(sc, sy) / (ns * ny))))
    clean_corr = float(np.median(corrs)) if corrs else 0.0

    spec = compute_spectral_fidelity(c_a, y_a, float(fs), fs_p, freq_band=freq_band)
    spec_score = float(spec["score"]) if spec.get("applicable") else clean_corr
    bw_ret = float(spec["bandwidth_retention"]) if spec.get("applicable") else clean_corr

    signal_preservation = float(np.clip(0.55 * clean_corr + 0.45 * spec_score, 0.0, 1.0))
    # Geometric mean punishes collapsing either axis (passthrough -> 0, over-cleaning -> low).
    pareto_score = float(np.sqrt(max(0.0, artifact_removal) * max(0.0, signal_preservation)))

    return {
        "artifact_removal": round(artifact_removal, 4),
        "signal_preservation": round(signal_preservation, 4),
        "pareto_score": round(pareto_score, 4),
        "clean_waveform_corr": round(clean_corr, 4),
        "clean_spectral_fidelity": round(spec_score, 4),
        "clean_bandwidth_retention": round(bw_ret, 4),
        "snr_recovery_db": round(float(np.clip(snr_gain_db, -40.0, 60.0)), 3),
        "over_cleaning_flags": list(spec.get("flags") or []),
    }


def pareto_front(candidates: Iterable[Dict[str, Any]]) -> List[str]:
    """Return names of Pareto-non-dominated candidates on (artifact_removal, signal_preservation)."""
    items = list(candidates)
    front: List[str] = []
    for a in items:
        ra = float(a.get("artifact_removal", 0.0))
        pa = float(a.get("signal_preservation", 0.0))
        dominated = False
        for b in items:
            if b is a:
                continue
            rb = float(b.get("artifact_removal", 0.0))
            pb = float(b.get("signal_preservation", 0.0))
            if (rb >= ra and pb >= pa) and (rb > ra + 1e-6 or pb > pa + 1e-6):
                dominated = True
                break
        if not dominated:
            front.append(str(a.get("name") or ""))
    return front
