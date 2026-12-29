"""Extensible registry of neurophysiological fidelity & over-cleaning metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict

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
