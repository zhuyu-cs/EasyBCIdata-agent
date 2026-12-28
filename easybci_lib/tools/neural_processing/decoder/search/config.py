"""Settings and progress of one search (``middle_process/search/config.json``)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from easybci_cli.config import load_config
from easybci_lib.tools.neural_processing.decoder.search.subset import DEFAULT_SESSIONS_PER_SUBJECT

CONFIG = "config.json"
MODES = ("fast", "full")
SEED = 42
# A test score is a fraction of the test trials, so the smallest real gain is 1/n_test (≥ 0.01 on
# any scorable set). A smaller difference is float rounding of the same score: a tie keeps the
# baseline, and a tie must not be read as a gain.
TIE_TOLERANCE = 1e-9


def better(delta: Any) -> bool:
    """A test-score gain worth acting on (see ``TIE_TOLERANCE``)."""
    return delta is not None and float(delta) > TIE_TOLERANCE


@dataclass
class SearchConfig:
    mode: str
    budget: int
    dimensions: List[str]
    recipe: Optional[List[str]]
    adapter: Optional[Dict[str, str]]
    seeds: List[int]
    sessions_per_subject: int = 0
    eta: int = 3
    top_k: int = 3
    patience: int = 2
    workers: int = 2
    workers_reason: str = ""
    slice_seconds: int = 1500
    low_max_epochs: int = 10
    low_train_fraction: float = 0.5
    python: str = ""
    deep_timeout: int = 0
    confirmed: bool = False
    ablation_done: bool = False
    truncated: List[str] = field(default_factory=list)
    low_fidelity_uninformative: Dict[str, Any] = field(default_factory=dict)
    base_steps: List[str] = field(default_factory=list)     # the plan the search started from
    base_window: List[float] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)
    subset: Dict[str, Any] = field(default_factory=dict)
    round_no: int = 0
    rounds_without_gain: int = 0
    estimate: Dict[str, Any] = field(default_factory=dict)
    evaluation_protocol: str = "pooled_2way"
    significance_alpha: float = 0.05

    def frozen(self) -> Dict[str, Any]:
        """What the estimate was computed for; changing it needs a new estimate."""
        return {"dimensions": sorted(self.dimensions), "recipe": self.recipe, "adapter": self.adapter,
                "sessions_per_subject": self.sessions_per_subject}


def settings() -> Dict[str, Any]:
    return dict(load_config().get("decoder_search") or {})


def sessions_per_subject(value: Any = None) -> int:
    """Sessions per subject the search runs on: ``value``, else the setting; 0 = every session."""
    raw = value if value is not None else settings().get("sessions_per_subject", DEFAULT_SESSIONS_PER_SUBJECT)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        raise ValueError("sessions_per_subject must be an integer (0 = every session)")
    if n < 0:
        raise ValueError("sessions_per_subject must be >= 0 (0 = every session)")
    return n


def new_config(*, mode: str, budget: int, dimensions: List[str], recipe: Optional[List[str]],
               adapter: Optional[Dict[str, str]], sessions: Any = None,
               evaluation_protocol: Optional[str] = None) -> SearchConfig:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if int(budget) < 2:
        raise ValueError("budget must be at least 2 (the baseline counts as one candidate)")
    s = settings()
    n_seeds = max(2, int(s.get("seeds", 3))) if mode == "full" else 1
    proto = str(evaluation_protocol or s.get("evaluation_protocol") or "pooled_2way")
    return SearchConfig(
        mode=mode, budget=int(budget), dimensions=list(dimensions or []), recipe=recipe, adapter=adapter,
        seeds=[SEED + i for i in range(n_seeds)], sessions_per_subject=sessions_per_subject(sessions),
        eta=int(s.get("eta", 3)), top_k=int(s.get("top_k", 3)),
        patience=int(s.get("patience", 2)), workers=max(1, int(s.get("workers", 2))),
        slice_seconds=int(s.get("slice_seconds", 1500)),
        low_max_epochs=int(s.get("low_fidelity_max_epochs", 10)),
        low_train_fraction=float(s.get("low_fidelity_train_fraction", 0.5)),
        python=str(s.get("python") or ""), deep_timeout=int(s.get("deep_timeout_seconds", 0)),
        evaluation_protocol=proto, significance_alpha=float(s.get("significance_alpha", 0.05)))


def load_state(search_dir: Any) -> Optional[SearchConfig]:
    path = Path(search_dir) / CONFIG
    try:
        return SearchConfig(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def save_state(search_dir: Any, cfg: SearchConfig) -> None:
    path = Path(search_dir) / CONFIG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=1, ensure_ascii=False), encoding="utf-8")
