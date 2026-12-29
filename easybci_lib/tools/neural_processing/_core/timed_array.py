"""Sampling-frequency abstraction (Hz ↔ sample index conversion)."""

from typing import overload
import numpy as np


class Frequency(float):
    """Sampling rate in Hz. Provides seconds ↔ sample index conversion.

    >>> freq = Frequency(256.0)
    >>> freq.to_ind(1.0)   # 1 second → 256 samples
    256
    >>> freq.to_sec(128)   # 128 samples → 0.5 seconds
    0.5
    """

    @overload
    def to_ind(self, seconds: float) -> int: ...
    @overload
    def to_ind(self, seconds: np.ndarray) -> np.ndarray: ...

    def to_ind(self, seconds):
        if isinstance(seconds, np.ndarray):
            return np.round(seconds * self).astype(int)
        return int(round(seconds * self))

    @overload
    def to_sec(self, index: int) -> float: ...
    @overload
    def to_sec(self, index: np.ndarray) -> np.ndarray: ...

    def to_sec(self, index):
        return index / self
