"""Input-contract vocabulary of an algorithm profile (single source)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from easybci_lib.tools.neural_processing.preprocess.amplitude_units import normalize_unit

CONTRACT_FIELDS = ("sfreq_hz", "n_channels", "n_times", "band_hz", "unit",
                   "requires_full_rank", "causal")
# A deep model fixes its input shape; with the unit these must be known.
SHAPE_FIELDS = ("sfreq_hz", "n_channels", "n_times")
DEEP_REQUIRED = SHAPE_FIELDS + ("unit",)
# Where a field value came from, highest precedence first.
FIELD_SOURCES = ("user", "model_file", "catalog", "web_research")
# Sources the LLM may claim when it passes contract_fields.
LLM_SOURCES = ("user", "model_file", "web_research")
CONFIDENCE = ("high", "medium", "low")
KINDS = ("deep", "classical")
TASKS = ("classification", "regression")


def _positive(value: Any, cast: Callable[[Any], Any]) -> Tuple[Any, Optional[str]]:
    if isinstance(value, bool):
        return None, "must be a positive number"
    try:
        v = cast(value)
        whole = cast is not int or float(value) == v
    except (TypeError, ValueError):
        return None, "must be a positive number"
    if not whole:
        return None, "must be a whole number"
    return (v, None) if v > 0 else (None, "must be a positive number")


def validate_value(field: str, value: Any) -> Tuple[Any, Optional[str]]:
    """``(normalized_value, None)`` or ``(None, error)`` for one contract field."""
    if field == "sfreq_hz":
        return _positive(value, float)
    if field in ("n_channels", "n_times"):
        return _positive(value, int)
    if field == "band_hz":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None, "band_hz must be [low_hz, high_hz]"
        try:
            lo, hi = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None, "band_hz must be two numbers"
        if not 0 <= lo < hi:
            return None, "band_hz needs 0 <= low < high"
        return [lo, hi], None
    if field == "unit":
        u = normalize_unit(value)
        return (u, None) if u else (None, f"unsupported unit {value!r} (use V, mV, uV, nV, T, pT, fT)")
    if field in ("requires_full_rank", "causal"):
        return (value, None) if isinstance(value, bool) else (None, f"{field} must be true or false")
    return None, f"unknown field {field!r}"
