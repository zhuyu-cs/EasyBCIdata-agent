"""Extensible registry of neurophysiological fidelity & over-cleaning metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List

FidelityMetricFn = Callable[[Dict[str, Any]], Dict[str, Any]]


@dataclass(frozen=True)
class FidelityMetricSpec:
    name: str
    scope: str  # "evoked" | "spectral"
    fn: FidelityMetricFn
    description: str = ""


FIDELITY_METRICS: Dict[str, FidelityMetricSpec] = {}


def register_fidelity_metric(spec: FidelityMetricSpec) -> None:
    """Register a physiological fidelity metric into the single source of truth."""
    FIDELITY_METRICS[spec.name] = spec


def goal_fidelity_metrics(analysis_goal: str = "generic") -> List[str]:
    """Return metric names relevant for ``analysis_goal`` without hardcoding modalities."""
    goal = (analysis_goal or "generic").strip().lower()
    if goal in ("classification", "feature_extraction"):
        wanted = ("evoked_fidelity", "spectral_fidelity")
    elif goal in ("connectivity", "phase_amplitude_coupling", "source_localization"):
        wanted = ("spectral_fidelity", "evoked_fidelity")
    else:
        wanted = ("spectral_fidelity", "evoked_fidelity")
    return [m for m in wanted if m in FIDELITY_METRICS]
