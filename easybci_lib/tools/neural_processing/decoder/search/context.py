"""Everything decoder-guided search reads from a confirmed work dir."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from easybci_lib.tools.neural_processing.decoder.contract import contract_inputs, declared_data_unit
from easybci_lib.tools.neural_processing.decoder.profile import load_profile
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import step_to_string
from easybci_lib.tools.neural_processing.quality.trial_reject import normalize_epoch_window, normalize_trial_labels

SEARCH_DIR = ("middle_process", "search")
_UNKNOWN_MODALITY = ("auto", "unknown", "none", "")


class SearchError(ValueError):
    """A search that cannot proceed; ``code`` selects the tool's fix hint."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details


def _json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


@dataclass
class SearchContext:
    work_dir: Path
    steps: List[str]
    window: List[float]
    goal: str
    modality: str
    segment_duration: float
    stride: float
    profile: Dict[str, Any]
    report: Dict[str, Any]
    declared_unit: Optional[str]
    final_channels: Optional[List[str]]
    scenario: str
    routing: Dict[str, Any]
    trial_labels: Optional[Dict[str, str]] = None

    @property
    def kind(self) -> str:
        return str(self.profile.get("kind"))

    @property
    def task(self) -> str:
        return str(self.profile.get("task") or "classification")

    @property
    def search_dir(self) -> Path:
        return self.work_dir.joinpath(*SEARCH_DIR)

    @property
    def native_sfreq(self) -> float:
        return float((self.report.get("fingerprint") or {}).get("sampling_freq_hz") or 0.0)

    @property
    def n_channels(self) -> int:
        if self.final_channels:
            return len(self.final_channels)
        return int((self.report.get("fingerprint") or {}).get("n_channels") or 0)

    def contract_kwargs(self) -> Dict[str, Any]:
        return contract_inputs(self.report, modality=self.modality, declared_unit=self.declared_unit)

    def data_hash(self) -> str:
        rows = sorted((str(e.get("file_id")), str(e.get("sha256_1mb")), str(e.get("data_path")))
                      for e in self.routing.get("inputs") or [])
        return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()

    @classmethod
    def from_plan(cls, *, work_dir: Any, steps: List[Any], window: List[float], goal: str, modality: str,
                  profile: Dict[str, Any], report: Dict[str, Any], final_channels: Optional[List[str]],
                  scenario: str, routing: Dict[str, Any], trial_labels: Optional[Dict[str, str]] = None,
                  declared_unit: Optional[str] = None) -> "SearchContext":
        """A context from plan arguments, before anything is confirmed (search defaults preview)."""
        return cls(work_dir=Path(work_dir), steps=[s for s in (step_to_string(x) for x in steps) if s],
                   window=[float(window[0]), float(window[1])], goal=goal, modality=modality,
                   segment_duration=2.0, stride=1.0, profile=profile, report=report or {},
                   declared_unit=declared_unit, final_channels=final_channels or None,
                   scenario=scenario or "pooled", routing=routing or {"inputs": []},
                   trial_labels=trial_labels)

    @classmethod
    def load(cls, work_dir: Any) -> "SearchContext":
        wd = Path(work_dir)
        marker = _json(wd / "middle_process" / "proposal.confirmed")
        if marker is None:
            raise SearchError("not_confirmed", "the proposal is not confirmed")
        if "ai_ready" not in (marker.get("deliverables") or []):
            raise SearchError("ai_ready_required", "the confirmed plan does not produce AI_ready output")
        profile = load_profile(wd)
        if not profile or not (wd / "plan" / "algorithm_profile.json").is_file():
            raise SearchError("no_decoder", "no confirmed algorithm profile (plan/algorithm_profile.json)")
        window = normalize_epoch_window(marker.get("epoch_window"))
        if window is None:
            raise SearchError("epoch_window_required", "the confirmed plan has no explicit epoch window")
        routing = _json(wd / "middle_process" / "inputs_routing.json")
        if not routing or not routing.get("inputs"):
            raise SearchError("no_routing", "middle_process/inputs_routing.json is missing or empty")
        proposal = _json(wd / "plan" / "proposal.json") or {}
        steps = [s for s in (step_to_string(x) for x in proposal.get("steps") or []) if s]
        report = _json(wd / "middle_process" / "inspection_report.json") or {}
        scen = (profile.get("validation_scenario") or marker.get("validation_scenario") or {}).get("scenario")
        dq = marker.get("dataset_quality") or {}
        modality = next((str(m).lower() for m in (proposal.get("modality"),
                                                  (report.get("fingerprint") or {}).get("modality"))
                         if m and str(m).lower() not in _UNKNOWN_MODALITY), None)
        if modality is None:
            # which operators apply is read per modality; guessing one would search the wrong space
            raise SearchError("modality_unknown", "neither the proposal nor the inspection report names the "
                                                  "modality")
        return cls(
            work_dir=wd, steps=steps, window=[float(window[0]), float(window[1])],
            goal=str(marker.get("analysis_goal") or proposal.get("analysis_goal") or "generic"),
            modality=modality,
            segment_duration=float(marker.get("segment_duration") or 2.0),
            stride=float(marker.get("stride") or 1.0), profile=profile, report=report,
            declared_unit=declared_data_unit(wd), final_channels=dq.get("final_channels") or None,
            scenario=str(scen or "pooled"), routing=routing,
            trial_labels=normalize_trial_labels(marker.get("trial_labels")))
