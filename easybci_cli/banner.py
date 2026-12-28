"""Banner cache, skills summary, and update-check helpers for EasyBCI CLI/TUI.

Visual banner rendering lives in ``easybci_cli/tui/src/components/Banner.tsx``;
this module provides only lightweight Python-side metadata/cache helpers used by
the launcher and Gateway ``/v1/status``.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from easybci_lib.constants import get_easybci_home

logger = logging.getLogger(__name__)

_UPDATE_CHECK_CACHE_SECONDS = 6 * 3600
UPDATE_AVAILABLE_NO_COUNT = -1
_UPSTREAM_REPO_URL = "https://github.com/zhuyu-cs/EasyBCI-Data.git"
_RELEASE_URL_BASE = "https://github.com/zhuyu-cs/EasyBCI-Data/releases/tag"
_latest_release_cache: Optional[tuple] = None
_update_result: Optional[int] = None
_update_check_done = threading.Event()


def get_available_skills() -> Dict[str, List[str]]:
    """Return skills grouped by category, filtered by platform and disabled state."""
    excluded = {"easybci-agent", "easybci-agent-dev"}
    try:
        from easybci_lib.tools.skills_tool import _find_all_skills

        all_skills = _find_all_skills()
    except Exception:
        return {}

    skills_by_category: Dict[str, List[str]] = {}
    for skill in all_skills:
        name = skill["name"]
        if name in excluded:
            continue
        category = skill.get("category") or "general"
        skills_by_category.setdefault(category, []).append(name)
    return skills_by_category


def _check_via_rev(local_rev: str) -> Optional[int]:
    try:
        result = subprocess.run(
            ["git", "ls-remote", _UPSTREAM_REPO_URL, "refs/heads/main"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    upstream_rev = result.stdout.split()[0]
    if not upstream_rev:
        return None
    return 0 if upstream_rev == local_rev else UPDATE_AVAILABLE_NO_COUNT


def _check_via_local_git(repo_dir: Path) -> Optional[int]:
    try:
        subprocess.run(
            ["git", "fetch", "origin", "--quiet"],
            capture_output=True,
            timeout=10,
            cwd=str(repo_dir),
        )
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["git", "rev-list", "--count", "HEAD..origin/main"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(repo_dir),
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
    except Exception:
        pass
    return None


def check_for_updates() -> Optional[int]:
    """Check whether an upstream EasyBCI update is available (cached 6h)."""
    easybci_home = get_easybci_home()
    cache_file = easybci_home / ".update_check"
    embedded_rev = os.environ.get("EASYBCI_REVISION") or None
    now = time.time()
    try:
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                now - cached.get("ts", 0) < _UPDATE_CHECK_CACHE_SECONDS
                and cached.get("rev") == embedded_rev
            ):
                return cached.get("behind")
    except Exception:
        pass

    if embedded_rev:
        behind = _check_via_rev(embedded_rev)
    else:
        repo_dir = Path(__file__).parent.parent.resolve()
        if not (repo_dir / ".git").exists():
            repo_dir = easybci_home / "easybci-agent"
        if not (repo_dir / ".git").exists():
            return None
        behind = _check_via_local_git(repo_dir)

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"ts": now, "behind": behind, "rev": embedded_rev}),
            encoding="utf-8",
        )
    except Exception:
        pass
    return behind


def _resolve_repo_dir() -> Optional[Path]:
    repo_dir = Path(__file__).parent.parent.resolve()
    if not (repo_dir / ".git").exists():
        repo_dir = get_easybci_home() / "easybci-agent"
    return repo_dir if (repo_dir / ".git").exists() else None


def get_latest_release_tag(repo_dir: Optional[Path] = None) -> Optional[tuple]:
    global _latest_release_cache
    if _latest_release_cache is not None:
        return _latest_release_cache or None
    repo_dir = repo_dir or _resolve_repo_dir()
    if repo_dir is None:
        _latest_release_cache = ()
        return None
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=str(repo_dir),
        )
    except Exception:
        _latest_release_cache = ()
        return None
    if result.returncode != 0 or not (result.stdout or "").strip():
        _latest_release_cache = ()
        return None
    tag = result.stdout.strip()
    _latest_release_cache = (tag, f"{_RELEASE_URL_BASE}/{tag}")
    return _latest_release_cache


def format_banner_version_label() -> str:
    return "EasyBCI Agent"


def prefetch_update_check() -> None:
    def _run():
        global _update_result
        _update_result = check_for_updates()
        _update_check_done.set()

    threading.Thread(target=_run, daemon=True).start()


def get_update_result(timeout: float = 0.5) -> Optional[int]:
    _update_check_done.wait(timeout=timeout)
    return _update_result


def _display_toolset_name(toolset_name: str) -> str:
    if not toolset_name:
        return "unknown"
    return toolset_name[:-6] if toolset_name.endswith("_tools") else toolset_name


def _banner_cache_path() -> Path:
    return get_easybci_home() / ".banner_cache.json"


def load_banner_cache() -> Optional[dict]:
    """Load cached toolset/skill summary for instant Frame-0 TUI banner rendering."""
    try:
        path = _banner_cache_path()
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_banner_cache(
    *,
    toolsets_dict: Dict[str, List[str]],
    skills_by_category: Dict[str, List[str]],
    total_tools: int,
) -> None:
    """Persist lightweight toolset/skill summary for instant next-launch banner."""
    try:
        path = _banner_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ts": time.time(),
            "toolsets": toolsets_dict,
            "skills": skills_by_category,
            "total_tools": int(total_tools),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
