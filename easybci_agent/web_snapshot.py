"""Provider-agnostic web search & extract canonicalization and snapshot replay.

Provides:
- Canonical URL normalization (strips tracking query parameters, normalizes
  scheme/host casing, sorts remaining query parameters, removes trailing slash).
- Deterministic result canonicalization (deduplicates by canonical URL and
  produces a stable content digest).
- :class:`WebSnapshotStore`: records and replays web search / extract responses
  so repeated runs on the same data produce identical web evidence with zero
  live ranking drift.
- Work-dir snapshot bundle export (`plan/web_evidence_snapshot.json`) so a
  delivered mini-repo carries the exact web responses it relied on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from easybci_agent.determinism import (
    canonical_digest,
    get_default_web_snapshot_dir,
    get_determinism_config,
)

logger = logging.getLogger(__name__)

_SNAPSHOT_SCHEMA_VERSION = 1

# Tracking / session query parameters stripped during URL canonicalization.
_TRACKING_QUERY_PREFIXES = ("utm_", "mc_", "yclid", "fbclid", "gclid", "msclkid", "ref_src")
_TRACKING_QUERY_KEYS = frozenset({
    "ref", "source", "fbclid", "gclid", "msclkid", "dclid", "twclid",
    "igshid", "si", "feature", "spm",
})


def canonicalize_url(url: str) -> str:
    """Normalize *url* for stable deduplication, sorting, and cache keying."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw
    scheme = (parts.scheme or "https").lower()
    netloc = (parts.netloc or "").lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]
    path = parts.path or ""
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    kept_q = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_KEYS
        and not any(k.lower().startswith(p) for p in _TRACKING_QUERY_PREFIXES)
    ]
    kept_q.sort(key=lambda kv: (kv[0], kv[1]))
    query = urlencode(kept_q)
    return urlunsplit((scheme, netloc, path, query, ""))


def url_domain(url: str) -> str:
    """Return normalized registered-like host for independent-source counting."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        host = (urlsplit(raw).hostname or "").lower()
    except ValueError:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host


def canonicalize_query(query: str) -> str:
    """Normalize whitespace and casing for stable search snapshot keys."""
    return " ".join(str(query or "").strip().lower().split())


def canonicalize_search_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """Deduplicate by canonical URL and normalize search result ordering.

    Preserves provider rank order for distinct URLs while stripping tracking
    params from duplicate entries and attaching a deterministic ``result_digest``.
    """
    if not isinstance(response, dict) or not response.get("success"):
        return dict(response) if isinstance(response, dict) else {"success": False}

    data = response.get("data")
    web_items = data.get("web") if isinstance(data, dict) else None
    if not isinstance(web_items, list):
        out = dict(response)
        out["result_digest"] = canonical_digest(out)
        return out

    deduped: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in web_items:
        if not isinstance(item, dict):
            continue
        raw_url = str(item.get("url") or "").strip()
        canon_url = canonicalize_url(raw_url)
        key = canon_url or f"title:{str(item.get('title') or '').strip().lower()}"
        if key in seen:
            continue
        seen.add(key)
        entry = dict(item)
        if canon_url:
            entry["canonical_url"] = canon_url
        entry["position"] = len(deduped) + 1
        deduped.append(entry)

    out = dict(response)
    new_data = dict(data) if isinstance(data, dict) else {}
    new_data["web"] = deduped
    out["data"] = new_data
    out["result_digest"] = canonical_digest({
        "urls": [r.get("canonical_url") or r.get("url") or "" for r in deduped],
        "titles": [r.get("title") or "" for r in deduped],
    })
    return out


def canonicalize_extract_outcome(outcome: Dict[str, Any]) -> Dict[str, Any]:
    """Sort extract documents deterministically by canonical URL."""
    if not isinstance(outcome, dict):
        return {"provider": None, "results": [], "failed_providers": []}
    results = outcome.get("results")
    if not isinstance(results, list):
        return dict(outcome)
    ordered = sorted(
        (dict(r) for r in results if isinstance(r, dict)),
        key=lambda r: canonicalize_url(str(r.get("url") or "")),
    )
    out = dict(outcome)
    out["results"] = ordered
    out["result_digest"] = canonical_digest([
        {"url": canonicalize_url(str(r.get("url") or "")), "len": len(str(r.get("content") or ""))}
        for r in ordered
    ])
    return out


def _search_key(query: str, limit: int) -> str:
    raw = f"v{_SNAPSHOT_SCHEMA_VERSION}|search|{canonicalize_query(query)}|limit={int(limit)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _extract_key(urls: Iterable[str], fmt: Optional[str] = None) -> str:
    canon = sorted(canonicalize_url(u) for u in urls if str(u or "").strip())
    raw = f"v{_SNAPSHOT_SCHEMA_VERSION}|extract|{fmt or ''}|" + "|".join(canon)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class WebSnapshotStore:
    """Disk-backed record/replay store for web search and extract responses.

    Supports two storage layouts transparently:
    - **Directory store** (default ``~/.easybci/cache/web_snapshots/``): one
      JSON file per canonical key, safe for concurrent threads.
    - **Single bundle file** (e.g. ``plan/web_evidence_snapshot.json`` or an
      explicit ``EASYBCI_WEB_SNAPSHOT=/path/to/snap.json``): portable JSON
      containing ``{"schema_version": 1, "searches": {...}, "extracts": {...}}``.
    """

    def __init__(self, location: Optional[Path | str] = None):
        if location is None:
            cfg = get_determinism_config()
            if cfg.web_snapshot_path:
                location = Path(cfg.web_snapshot_path)
            else:
                location = get_default_web_snapshot_dir()
        self._location = Path(location)
        self._is_bundle = self._location.suffix.lower() == ".json"
        self._lock = threading.Lock()

    @property
    def location(self) -> Path:
        return self._location

    def _read_bundle(self) -> Dict[str, Any]:
        if not self._location.is_file():
            return {"schema_version": _SNAPSHOT_SCHEMA_VERSION, "searches": {}, "extracts": {}}
        try:
            data = json.loads(self._location.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("schema_version", _SNAPSHOT_SCHEMA_VERSION)
                data.setdefault("searches", {})
                data.setdefault("extracts", {})
                return data
        except (OSError, ValueError) as exc:
            logger.debug("WebSnapshotStore bundle read failed (%s): %s", self._location, exc)
        return {"schema_version": _SNAPSHOT_SCHEMA_VERSION, "searches": {}, "extracts": {}}

    def _write_bundle(self, bundle: Dict[str, Any]) -> None:
        try:
            self._location.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._location.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self._location)
        except OSError as exc:
            logger.warning("WebSnapshotStore bundle write failed (%s): %s", self._location, exc)

    def _entry_path(self, kind: str, key: str) -> Path:
        return self._location / f"{kind}_{key}.json"

    def get_search(self, query: str, limit: int) -> Optional[Dict[str, Any]]:
        key = _search_key(query, limit)
        with self._lock:
            if self._is_bundle:
                entry = self._read_bundle()["searches"].get(key)
                if isinstance(entry, dict) and isinstance(entry.get("response"), dict):
                    return dict(entry["response"])
                return None
            p = self._entry_path("search", key)
            if not p.is_file():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                resp = data.get("response") if isinstance(data, dict) else None
                return dict(resp) if isinstance(resp, dict) else None
            except (OSError, ValueError):
                return None

    def put_search(self, query: str, limit: int, response: Dict[str, Any]) -> str:
        key = _search_key(query, limit)
        record = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "kind": "search",
            "key": key,
            "canonical_query": canonicalize_query(query),
            "query": query,
            "limit": int(limit),
            "response": response,
        }
        with self._lock:
            if self._is_bundle:
                bundle = self._read_bundle()
                bundle["searches"][key] = record
                self._write_bundle(bundle)
            else:
                try:
                    self._location.mkdir(parents=True, exist_ok=True)
                    p = self._entry_path("search", key)
                    tmp = p.with_suffix(".json.tmp")
                    tmp.write_text(
                        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    tmp.replace(p)
                except OSError as exc:
                    logger.warning("WebSnapshotStore search write failed (%s): %s", key, exc)
        return key

    def get_extract(self, urls: List[str], *, fmt: Optional[str] = None) -> Optional[Dict[str, Any]]:
        key = _extract_key(urls, fmt=fmt)
        with self._lock:
            if self._is_bundle:
                entry = self._read_bundle()["extracts"].get(key)
                if isinstance(entry, dict) and isinstance(entry.get("outcome"), dict):
                    return dict(entry["outcome"])
                return None
            p = self._entry_path("extract", key)
            if not p.is_file():
                return None
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                outcome = data.get("outcome") if isinstance(data, dict) else None
                return dict(outcome) if isinstance(outcome, dict) else None
            except (OSError, ValueError):
                return None

    def put_extract(
        self,
        urls: List[str],
        outcome: Dict[str, Any],
        *,
        fmt: Optional[str] = None,
    ) -> str:
        key = _extract_key(urls, fmt=fmt)
        record = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "kind": "extract",
            "key": key,
            "urls": sorted(canonicalize_url(u) for u in urls if str(u or "").strip()),
            "format": fmt,
            "outcome": outcome,
        }
        with self._lock:
            if self._is_bundle:
                bundle = self._read_bundle()
                bundle["extracts"][key] = record
                self._write_bundle(bundle)
            else:
                try:
                    self._location.mkdir(parents=True, exist_ok=True)
                    p = self._entry_path("extract", key)
                    tmp = p.with_suffix(".json.tmp")
                    tmp.write_text(
                        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    tmp.replace(p)
                except OSError as exc:
                    logger.warning("WebSnapshotStore extract write failed (%s): %s", key, exc)
        return key


# Per-thread / session recorder so a planning run can export the exact subset
# of web snapshots it touched into ``work_dir/plan/web_evidence_snapshot.json``.
_RECORDER_LOCK = threading.Lock()
_RECENT_SEARCHES: Dict[str, Dict[str, Any]] = {}
_RECENT_EXTRACTS: Dict[str, Dict[str, Any]] = {}


def record_touched_search(query: str, limit: int, response: Dict[str, Any]) -> None:
    key = _search_key(query, limit)
    with _RECORDER_LOCK:
        _RECENT_SEARCHES[key] = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "kind": "search",
            "key": key,
            "canonical_query": canonicalize_query(query),
            "query": query,
            "limit": int(limit),
            "response": response,
        }


def record_touched_extract(urls: List[str], outcome: Dict[str, Any], *, fmt: Optional[str] = None) -> None:
    key = _extract_key(urls, fmt=fmt)
    with _RECORDER_LOCK:
        _RECENT_EXTRACTS[key] = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "kind": "extract",
            "key": key,
            "urls": sorted(canonicalize_url(u) for u in urls if str(u or "").strip()),
            "format": fmt,
            "outcome": outcome,
        }


def build_session_snapshot_json() -> Optional[str]:
    """Return canonical JSON text of all recorded session web snapshots, or None."""
    with _RECORDER_LOCK:
        if not _RECENT_SEARCHES and not _RECENT_EXTRACTS:
            return None
        bundle = {
            "schema_version": _SNAPSHOT_SCHEMA_VERSION,
            "searches": dict(sorted(_RECENT_SEARCHES.items())),
            "extracts": dict(sorted(_RECENT_EXTRACTS.items())),
        }
    return json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False)


def clear_session_snapshot_recorder() -> None:
    """Reset the in-memory touched snapshot recorder (primarily for tests)."""
    with _RECORDER_LOCK:
        _RECENT_SEARCHES.clear()
        _RECENT_EXTRACTS.clear()
