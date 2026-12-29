"""Central determinism and reproducibility policy configuration.

Single source of truth for non-model determinism settings across the agent,
web search / research pipeline, and execution / export layers.

Config lives under ``determinism:`` in ``config.yaml`` and may be overridden
via environment variables:

- ``EASYBCI_DETERMINISTIC``: ``"1"`` / ``"true"`` enables strict determinism mode
- ``EASYBCI_SEED``: integer RNG / sampling seed (default ``42``)
- ``EASYBCI_WEB_MODE``: ``live`` | ``record`` | ``replay`` | ``frozen`` | ``off``
- ``EASYBCI_WEB_SNAPSHOT``: path to a snapshot JSON file or directory
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42

# Valid web execution policies. Extending with a new strategy is one entry
# here and one dispatch branch in web_snapshot / web_search_registry.
WEB_MODES: FrozenSet[str] = frozenset({
    "live",
    "record",
    "replay",
    "frozen",
    "off",
})

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _parse_bool_env(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    low = raw.strip().lower()
    if low in _TRUTHY:
        return True
    if low in _FALSY:
        return False
    return None


def _load_determinism_cfg() -> Dict[str, Any]:
    try:
        from easybci_cli.config import load_config

        cfg = load_config() or {}
        block = cfg.get("determinism")
        return dict(block) if isinstance(block, dict) else {}
    except Exception:  # noqa: BLE001 — config read must never be fatal
        return {}


@dataclass(frozen=True)
class DeterminismConfig:
    """Resolved runtime determinism policy."""

    enabled: bool = False
    seed: int = DEFAULT_SEED
    freeze_prompt_metadata: bool = False
    llm_temperature: Optional[float] = None
    web_mode: str = "record"
    web_snapshot_path: Optional[str] = None
    disable_background_prewarm: bool = False
    disable_query_planner: bool = False
    consensus_min_domains: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "seed": self.seed,
            "freeze_prompt_metadata": self.freeze_prompt_metadata,
            "llm_temperature": self.llm_temperature,
            "web_mode": self.web_mode,
            "web_snapshot_path": self.web_snapshot_path,
            "disable_background_prewarm": self.disable_background_prewarm,
            "disable_query_planner": self.disable_query_planner,
            "consensus_min_domains": self.consensus_min_domains,
        }


def get_determinism_config() -> DeterminismConfig:
    """Resolve the active :class:`DeterminismConfig` from config + env."""
    cfg = _load_determinism_cfg()

    env_enabled = _parse_bool_env("EASYBCI_DETERMINISTIC")
    if env_enabled is not None:
        enabled = env_enabled
    else:
        enabled = bool(cfg.get("enabled", False))

    seed_raw = os.environ.get("EASYBCI_SEED")
    if seed_raw is None or not seed_raw.strip():
        seed_raw = cfg.get("seed", DEFAULT_SEED)
    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        seed = DEFAULT_SEED

    # Web mode: env > explicit config > default ("record" so repeated runs
    # reuse canonicalized snapshots without drifting on live rankings).
    mode_raw = (os.environ.get("EASYBCI_WEB_MODE") or cfg.get("web_mode") or "record")
    web_mode = str(mode_raw).strip().lower()
    if web_mode not in WEB_MODES:
        logger.warning("Unknown determinism web_mode %r; falling back to 'record'", web_mode)
        web_mode = "record"

    snap_env = os.environ.get("EASYBCI_WEB_SNAPSHOT")
    snap_cfg = cfg.get("web_snapshot_path")
    snap_raw = snap_env if (snap_env and snap_env.strip()) else snap_cfg
    web_snapshot_path = str(snap_raw).strip() if snap_raw else None

    if "freeze_prompt_metadata" in cfg and cfg["freeze_prompt_metadata"] is not None:
        freeze_prompt = bool(cfg["freeze_prompt_metadata"])
    else:
        freeze_prompt = enabled

    if "disable_background_prewarm" in cfg and cfg["disable_background_prewarm"] is not None:
        disable_prewarm = bool(cfg["disable_background_prewarm"])
    else:
        disable_prewarm = enabled or web_mode in ("replay", "frozen", "off")

    if "disable_query_planner" in cfg and cfg["disable_query_planner"] is not None:
        disable_planner = bool(cfg["disable_query_planner"])
    else:
        disable_planner = enabled

    temp_cfg = cfg.get("llm_temperature")
    llm_temperature: Optional[float] = None
    if temp_cfg is not None:
        try:
            llm_temperature = float(temp_cfg)
        except (TypeError, ValueError):
            llm_temperature = 0.0 if enabled else None
    elif enabled:
        llm_temperature = 0.0

    try:
        consensus_min_domains = max(1, int(cfg.get("consensus_min_domains", 2)))
    except (TypeError, ValueError):
        consensus_min_domains = 2

    return DeterminismConfig(
        enabled=enabled,
        seed=seed,
        freeze_prompt_metadata=freeze_prompt,
        llm_temperature=llm_temperature,
        web_mode=web_mode,
        web_snapshot_path=web_snapshot_path,
        disable_background_prewarm=disable_prewarm,
        disable_query_planner=disable_planner,
        consensus_min_domains=consensus_min_domains,
    )


def get_default_web_snapshot_dir() -> Path:
    """Return the default directory for persisted web snapshots."""
    from easybci_lib.constants import get_easybci_home

    return get_easybci_home() / "cache" / "web_snapshots"


def canonical_json_dumps(obj: Any) -> str:
    """Serialize *obj* into a canonical, key-sorted UTF-8 JSON string."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def canonical_digest(obj: Any, *, length: int = 24) -> str:
    """Return a deterministic SHA-256 hex digest of *obj*'s canonical JSON."""
    raw = canonical_json_dumps(obj).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return digest[:length] if length > 0 else digest
