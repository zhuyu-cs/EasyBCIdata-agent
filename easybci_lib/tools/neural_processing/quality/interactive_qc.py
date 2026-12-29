"""Topographic QC visualization — band power spatial distribution."""

import base64
import io
from typing import List, Optional

import numpy as np

_BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 100),
}


def generate_topomap(
    data: np.ndarray,
    frequency: float,
    channels: List[str],
    positions: Optional[np.ndarray] = None,
    band: str = "alpha",
) -> str:
    """Generate a topographic map of band power distribution.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_samples)
    frequency : float
    channels : list of str
    positions : ndarray shape (n_channels, 3) or None — 3D electrode positions
    band : str — one of "delta", "theta", "alpha", "beta", "gamma"

    Returns
    -------
    base64 PNG string of the topomap.
    """
    from scipy.signal import welch

    if band not in _BANDS:
        band = "alpha"
    f_low, f_high = _BANDS[band]

    # Compute band power per channel
    n_channels = data.shape[0]
    nperseg = min(int(frequency * 2), data.shape[1])
    band_power = np.zeros(n_channels)

    for ch_idx in range(n_channels):
        freqs, psd = welch(data[ch_idx], fs=frequency, nperseg=max(nperseg, 4))
        mask = (freqs >= f_low) & (freqs <= f_high)
        if np.any(mask):
            band_power[ch_idx] = np.mean(psd[mask])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    # Try MNE topomap if positions available
    if positions is not None and positions.shape[0] == n_channels:
        try:
            import mne
            info = mne.create_info(channels, frequency, ch_types="eeg")
            montage = mne.channels.make_dig_montage(
                ch_pos=dict(zip(channels, positions)),
                coord_frame="head",
            )
            info.set_montage(montage)
            mne.viz.plot_topomap(band_power, info, axes=ax, show=False)
            ax.set_title(f"{band.capitalize()} Power ({f_low}-{f_high} Hz)")
        except Exception:
            _fallback_bar_plot(ax, band_power, channels, band, f_low, f_high)
    else:
        # Try standard montage lookup
        try:
            import mne
            montage = mne.channels.make_standard_montage("standard_1020")
            montage_ch = montage.ch_names
            matched = [ch for ch in channels if ch in montage_ch]
            if len(matched) >= n_channels * 0.5:
                info = mne.create_info(matched, frequency, ch_types="eeg")
                info.set_montage(montage)
                matched_idx = [channels.index(ch) for ch in matched]
                mne.viz.plot_topomap(band_power[matched_idx], info, axes=ax, show=False)
                ax.set_title(f"{band.capitalize()} Power ({f_low}-{f_high} Hz)")
            else:
                _fallback_bar_plot(ax, band_power, channels, band, f_low, f_high)
        except Exception:
            _fallback_bar_plot(ax, band_power, channels, band, f_low, f_high)

    result = _fig_to_base64(fig)
    plt.close(fig)
    return result


def _fallback_bar_plot(ax, band_power, channels, band, f_low, f_high):
    """Simple bar chart when topomap is not available."""
    n = len(band_power)
    ax.bar(range(n), band_power)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Power")
    ax.set_title(f"{band.capitalize()} Power ({f_low}-{f_high} Hz)")
    if n <= 32:
        ax.set_xticks(range(n))
        ax.set_xticklabels(channels[:n], rotation=45, ha="right", fontsize=6)


def _fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
