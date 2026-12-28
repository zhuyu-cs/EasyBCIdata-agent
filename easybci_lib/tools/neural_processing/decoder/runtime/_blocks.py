"""Custom scikit-learn blocks of classical recipes (FBCSP, MIBIF, time bins)."""
from __future__ import annotations

# --- dv_blocks: begin ---
import numpy as np
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif


def csp_rank(rank):
    # Arrays carry no channel types: MNE's CSP builds its own info for them and sums the
    # dict's values, so one entry holds the data rank whatever the modality.
    return None if rank is None else {"data": int(rank)}


def _bandpass(X, lo, hi, sfreq):
    sos = butter(4, [lo, hi], btype="band", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """One CSP per sub-band (log-variance features), concatenated (Ang et al. 2008)."""

    def __init__(self, bands=(), n_components=4, sfreq=250.0, rank=None):
        self.bands = bands
        self.n_components = n_components
        self.sfreq = sfreq
        self.rank = rank

    def fit(self, X, y):
        self.bands_ = [(lo, hi) for lo, hi in self.bands if hi < 0.45 * self.sfreq]
        if not self.bands_:
            raise ValueError(f"no filter-bank band below Nyquist at {self.sfreq} Hz")
        self.csps_ = [CSP(n_components=self.n_components, log=True, rank=csp_rank(self.rank))
                      .fit(_bandpass(X, lo, hi, self.sfreq), y) for lo, hi in self.bands_]
        return self

    def transform(self, X):
        return np.concatenate([c.transform(_bandpass(X, lo, hi, self.sfreq))
                               for c, (lo, hi) in zip(self.csps_, self.bands_)], axis=1)


class MIBIF(BaseEstimator, TransformerMixin):
    """Keep the k features with the highest mutual information with the label."""

    def __init__(self, k=4, seed=42):
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        mi = mutual_info_classif(X, y, random_state=self.seed)
        self.idx_ = np.argsort(-mi, kind="stable")[:min(self.k, X.shape[1])]
        return self

    def transform(self, X):
        return X[:, self.idx_]


class TimeBins(BaseEstimator, TransformerMixin):
    """Mean over n equal time bins per channel, flattened: (trials, ch * n)."""

    def __init__(self, n=5):
        self.n = n

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        parts = np.array_split(np.asarray(X), min(self.n, X.shape[-1]), axis=-1)
        return np.concatenate([p.mean(axis=-1) for p in parts], axis=1)
# --- dv_blocks: end ---
