"""Proven pipeline evolution — version tracking and success rate statistics.

Extends the proven pipeline system with:
1. Version tracking: when a pipeline is refined, the new version references
   its predecessor, forming an evolution chain (v1 → v2 → v3).
2. Success rate tracking: each time a proven pipeline is reused, record
   whether QC passed. Low pass-rate pipelines are auto-downweighted.

Storage: ~/.easybci/proven_stats.json (persistent across sessions)
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from easybci_lib.constants import get_easybci_home as _get_easybci_home
except Exception:  # noqa: BLE001
    _get_easybci_home = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass
class PipelineStats:
    """Usage statistics for a proven pipeline."""
    pipeline_name: str
    total_uses: int = 0
    qc_passed: int = 0
    qc_failed: int = 0
    last_used: float = 0.0
    pass_rate: float = 1.0
    is_deprecated: bool = False
    deprecation_reason: str = ""
    # Manual flag (administrator override)
    manual_flag: bool = False
    manual_flag_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "total_uses": self.total_uses,
            "qc_passed": self.qc_passed,
            "qc_failed": self.qc_failed,
            "last_used": self.last_used,
            "pass_rate": round(self.pass_rate, 3),
            "is_deprecated": self.is_deprecated,
            "deprecation_reason": self.deprecation_reason,
            "manual_flag": self.manual_flag,
            "manual_flag_reason": self.manual_flag_reason,
        }


class ProvenPipelineTracker:
    """Manages version history and usage statistics for proven pipelines.

    Persistence: all data stored in a single JSON file at
    ~/.easybci/proven_stats.json.
    """

    def __init__(self, store_path: Optional[str] = None):
        if store_path:
            self.store_path = Path(store_path)
        else:
            self.store_path = Path.home() / ".easybci" / "proven_stats.json"
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.store_path.exists():
            try:
                with open(self.store_path, encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {"versions": {}, "stats": {}}

    def _save(self) -> None:
        tmp = self.store_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)
        tmp.rename(self.store_path)

    # --- Success Rate Tracking ---

    def get_stats(self, pipeline_name: str) -> Optional[PipelineStats]:
        """Get usage statistics for a pipeline."""
        entry = self._data.get("stats", {}).get(pipeline_name)
        if entry is None:
            return None
        return PipelineStats(**{k: v for k, v in entry.items() if k != "pass_rate"},
                             pass_rate=entry.get("pass_rate", 1.0))

    def get_similarity_weight(self, pipeline_name: str) -> float:
        """Get a weight factor based on success rate.

        Used by match_proven_pipelines to adjust similarity scores.
        Returns 1.0 for pipelines with no usage data or good pass rates.
        Returns 0.0 for deprecated pipelines.
        Returns proportional value for pipelines with declining pass rates.
        """
        entry = self._data.get("stats", {}).get(pipeline_name)
        if entry is None:
            return 1.0
        if entry.get("is_deprecated"):
            return 0.0
        # Manual flag → near-zero weight (kept in library, ignored in matches)
        if entry.get("manual_flag"):
            return 0.05
        total = entry.get("total_uses", 0)
        if total < 3:
            return 1.0  # Not enough data to penalize
        pass_rate = entry.get("pass_rate", 1.0)
        if pass_rate >= 0.7:
            return 1.0
        return max(0.2, pass_rate / 0.7)

    def flag_pipeline(self, pipeline_name: str, *, reason: str = "") -> None:
        """Manually flag a pipeline as suspicious; near-zero weight in matches."""
        stats = self._data.setdefault("stats", {}).setdefault(pipeline_name, {})
        stats.setdefault("pipeline_name", pipeline_name)
        stats["manual_flag"] = True
        stats["manual_flag_reason"] = reason
        self._save()

    def unflag_pipeline(self, pipeline_name: str) -> bool:
        """Remove manual flag. Returns True if a flag was present, False otherwise."""
        stats_all = self._data.get("stats", {})
        if pipeline_name not in stats_all:
            return False
        if not stats_all[pipeline_name].get("manual_flag"):
            return False
        stats_all[pipeline_name]["manual_flag"] = False
        stats_all[pipeline_name]["manual_flag_reason"] = ""
        self._save()
        return True

    def get_deprecated_pipelines(self) -> List[str]:
        """Get list of auto-deprecated pipeline names."""
        return [
            name for name, entry in self._data.get("stats", {}).items()
            if entry.get("is_deprecated")
        ]
