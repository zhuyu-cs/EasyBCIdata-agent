"""
Web Search Provider Registry
============================

Central map of registered web providers. Populated by plugins at import-time
via :meth:`PluginContext.register_web_search_provider`; consumed by the
``web_search`` and ``web_extract`` tool wrappers in :mod:`tools.web_tools` to
dispatch each call to the active backend.

Active selection
----------------
The active provider is chosen by configuration with this precedence:

1. ``web.search_backend`` / ``web.extract_backend`` / ``web.crawl_backend``
   (per-capability override).
2. ``web.backend`` (shared fallback).
3. If exactly one capability-eligible provider is registered AND available,
   use it.
4. Legacy preference order — ``firecrawl`` → ``parallel`` → ``tavily`` →
   ``exa`` → ``searxng`` → ``brave-free`` — filtered by
   availability. Matches the historic ``tools.web_tools._get_backend()``
   candidate order so installs that never set a config key keep landing
   on the same provider they did before the plugin migration.
5. Otherwise ``None`` — the tool surfaces a helpful error pointing at
   ``easybci tools``.

The capability filter (``supports_search`` / ``supports_extract`` /
``supports_crawl``) is applied at every step so a search-only provider
(``brave-free``) configured as ``web.extract_backend`` correctly falls
through to an extract-capable backend.

Failover
--------
Tool calls go through :func:`search_with_failover` / :func:`extract_with_failover`,
which try :func:`failover_providers` in order (configured backend, then the
legacy preference, then any other keyed provider) until one succeeds. A
quota / auth failure (HTTP 401/402/403/429/432, "quota", "usage limit",
"invalid api key") moves that provider to the back of the order for
``_COOLDOWN_SECONDS`` in this process; a later success clears it. The
``get_active_*`` resolvers above remain for status displays.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from easybci_agent.determinism import get_determinism_config
from easybci_agent.web_search_provider import WebSearchProvider
from easybci_agent.web_snapshot import (
    WebSnapshotStore,
    canonicalize_extract_outcome,
    canonicalize_search_response,
    record_touched_extract,
    record_touched_search,
)

logger = logging.getLogger(__name__)


class WebSearchActivationError(NamedTuple):
    """Per-provider activation diagnostic.

    Carried in the ``errors`` list returned by
    :func:`diagnose_active_provider`. ``reason`` is the one-line root cause
    (e.g. "TAVILY_API_KEY environment variable not set"); ``fix_hint`` is
    a single actionable command/instruction the user can act on. ``underlying``
    is reserved for the original exception repr when one exists.
    """

    provider: str
    capability: str
    reason: str
    fix_hint: str
    underlying: str = ""


_providers: Dict[str, WebSearchProvider] = {}
_lock = threading.Lock()


def register_provider(provider: WebSearchProvider) -> None:
    """Register a web search/extract provider.

    Re-registration (same ``name``) overwrites the previous entry and logs
    a debug message — makes hot-reload scenarios (tests, dev loops) behave
    predictably.
    """
    if not isinstance(provider, WebSearchProvider):
        raise TypeError(
            f"register_provider() expects a WebSearchProvider instance, "
            f"got {type(provider).__name__}"
        )
    name = provider.name
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Web provider .name must be a non-empty string")
    with _lock:
        existing = _providers.get(name)
        _providers[name] = provider
        _verified_providers.discard(name)
    if existing is not None:
        logger.debug(
            "Web provider '%s' re-registered (was %r)",
            name, type(existing).__name__,
        )
    else:
        logger.debug(
            "Registered web provider '%s' (%s)",
            name, type(provider).__name__,
        )


def list_providers() -> List[WebSearchProvider]:
    """Return all registered providers, sorted by name."""
    with _lock:
        items = list(_providers.values())
    return sorted(items, key=lambda p: p.name)


def get_provider(name: str) -> Optional[WebSearchProvider]:
    """Return the provider registered under *name*, or None."""
    if not isinstance(name, str):
        return None
    with _lock:
        return _providers.get(name.strip())


# ---------------------------------------------------------------------------
# Active-provider resolution
# ---------------------------------------------------------------------------


def _read_config_key(*path: str) -> Optional[str]:
    """Resolve a dotted config key from ``config.yaml``. Returns None on miss."""
    try:
        from easybci_cli.config import load_config

        cfg = load_config()
        cur = cfg
        for segment in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(segment)
        if isinstance(cur, str) and cur.strip():
            return cur.strip()
    except Exception as exc:
        logger.debug("Could not read config %s: %s", ".".join(path), exc)
    return None


# Legacy preference order — preserves behaviour for users who set no
# ``web.backend`` / ``web.<capability>_backend`` config key at all. Matches
# the historic candidate order in :func:`tools.web_tools._get_backend`
# (paid providers first so existing paid setups don't get downgraded to
# a free tier on upgrade). Filtered by ``is_available()`` at walk time so
# we don't surface a provider the user has no credentials for.
_LEGACY_PREFERENCE = (
    "firecrawl",
    "parallel",
    "tavily",
    "exa",
    "searxng",
    "brave-free",
)


def _resolve(
    configured: Optional[str],
    *,
    capability: str,
    strict_available: bool = False,
) -> Optional[WebSearchProvider]:
    """Resolve the active provider for a capability ("search" | "extract" | "crawl").

    Resolution rules (in order):

    1. **Explicit config wins, ignoring availability** (default behavior). If
       ``web.{capability}_backend`` or ``web.backend`` names a registered
       provider that supports *capability*, return it even if its
       :meth:`is_available` returns False — the dispatcher will surface a
       precise "X_API_KEY is not set" error to the user instead of silently
       routing somewhere else. Matches legacy
       :func:`tools.web_tools._get_backend` behavior for configured names.

       When ``strict_available=True`` (used by ``research_preprocessing`` so
       G-2's "available means usable" gate is honored), an explicit-but-
       unavailable provider falls through to the legacy preference walk.
       The legacy walk only returns providers whose ``is_available()`` is
       True, so strict mode never returns a candidate the agent will then
       silently fail on.

    2. **Single-provider shortcut.** When only one registered provider
       supports *capability* AND ``is_available()`` reports True, return it.

    3. **Legacy preference walk, filtered by availability.** Walk the
       :data:`_LEGACY_PREFERENCE` order (firecrawl → parallel → tavily →
       exa → searxng → brave-free) looking for a provider whose
       ``supports_<capability>()`` is True AND whose ``is_available()`` is
       True. Matches the historic ``tools.web_tools._get_backend()``
       candidate order so users with credentials but no explicit config
       key keep landing on the same provider as pre-migration. This is
       the path that fires when no config key is set — pick the
       highest-priority backend the user actually has credentials for.

    Returns None when no provider is configured AND no available provider
    matches the legacy preference; the dispatcher then returns a "set up a
    provider" error to the user.
    """
    with _lock:
        snapshot = dict(_providers)

    def _capable(p: WebSearchProvider) -> bool:
        if capability == "search":
            return bool(p.supports_search())
        if capability == "extract":
            return bool(p.supports_extract())
        if capability == "crawl":
            return bool(p.supports_crawl())
        return False

    def _is_available_safe(p: WebSearchProvider) -> bool:
        """Wrap ``is_available()`` so a buggy provider doesn't kill resolution."""
        try:
            return bool(p.is_available())
        except Exception as exc:  # noqa: BLE001
            logger.debug("provider %s.is_available() raised %s", p.name, exc)
            return False

    # 1. Explicit config wins — return regardless of is_available() so the
    #    user gets a precise downstream error message rather than a silent
    #    backend switch. Matches _get_backend() in web_tools.py.
    #    Exception: strict_available=True means we keep walking when the
    #    explicit pick can't actually serve a request — that's the gate
    #    research_preprocessing relies on.
    if configured:
        provider = snapshot.get(configured)
        if provider is not None and _capable(provider):
            if strict_available and not _is_available_safe(provider):
                logger.debug(
                    "explicit backend '%s' configured but not is_available — "
                    "strict_available=True, falling through to legacy preference walk",
                    configured,
                )
            else:
                return provider
        elif provider is None:
            logger.debug(
                "web backend '%s' configured but not registered; falling back",
                configured,
            )
        else:
            logger.debug(
                "web backend '%s' configured but does not support '%s'; falling back",
                configured, capability,
            )

    # 2. + 3. Fallback path — filter by availability so we don't surface
    #    a provider the user has no credentials for. Without this filter,
    #    a registered-but-unconfigured provider could end up "active" on
    #    a fresh install with no API keys at all.
    eligible = [
        p for p in snapshot.values()
        if _capable(p) and _is_available_safe(p)
    ]
    if len(eligible) == 1:
        return eligible[0]

    for legacy in _LEGACY_PREFERENCE:
        provider = snapshot.get(legacy)
        if (
            provider is not None
            and _capable(provider)
            and _is_available_safe(provider)
        ):
            return provider

    return None


def get_active_search_provider() -> Optional[WebSearchProvider]:
    """Resolve the currently-active web search provider.

    Reads ``web.search_backend`` (preferred) or ``web.backend`` (shared
    fallback) from config.yaml; falls back per the module docstring.
    """
    explicit = _read_config_key("web", "search_backend") or _read_config_key("web", "backend")
    return _resolve(explicit, capability="search")


def get_active_search_provider_strict() -> Optional[WebSearchProvider]:
    """Resolve the active search provider with availability strictly enforced.

    Identical to :func:`get_active_search_provider` except that an explicit
    ``web.search_backend`` / ``web.backend`` whose ``is_available()`` is False
    falls through to the legacy preference walk (which only returns
    available providers). This is the gate ``research_preprocessing`` uses
    so G-2's "available means usable" promise holds.

    The legacy non-strict helper above is preserved for ``web_search`` /
    ``web_extract`` direct tool calls — there, returning the explicitly-
    configured provider lets the dispatcher surface "TAVILY_API_KEY is not
    set" to the user verbatim instead of silently routing somewhere else.
    """
    explicit = _read_config_key("web", "search_backend") or _read_config_key("web", "backend")
    return _resolve(explicit, capability="search", strict_available=True)


def _capability_filter(provider: WebSearchProvider, capability: str) -> bool:
    if capability == "search":
        return bool(provider.supports_search())
    if capability == "extract":
        return bool(provider.supports_extract())
    if capability == "crawl":
        return bool(provider.supports_crawl())
    return False


def _provider_diagnostic(provider: WebSearchProvider, capability: str) -> WebSearchActivationError:
    """Build a :class:`WebSearchActivationError` for one unavailable provider.

    Calls ``provider.availability_diagnostic()`` if the provider implements
    it (the ABC ships a default returning ``("not configured", "")`` so
    third-party providers without the override still produce a reasonable
    record).
    """
    reason, hint = ("not configured", "")
    try:
        if hasattr(provider, "availability_diagnostic"):
            r, h = provider.availability_diagnostic()
            if isinstance(r, str):
                reason = r
            if isinstance(h, str):
                hint = h
    except Exception as exc:  # noqa: BLE001 — diagnostic must never raise upward
        logger.debug("availability_diagnostic for %s raised: %s", provider.name, exc)
    return WebSearchActivationError(
        provider=provider.name,
        capability=capability,
        reason=reason,
        fix_hint=hint,
    )


def diagnose_active_provider(
    capability: str,
) -> Tuple[Optional[WebSearchProvider], List[WebSearchActivationError]]:
    """Return ``(provider, errors)`` for *capability*.

    *provider* is whatever the strict resolver picked (or None when no
    available provider supports *capability*).

    *errors* is a list of per-provider activation diagnostics for every
    registered, capability-supporting provider whose ``is_available()`` is
    False. The list is **always populated for unavailable providers**, even
    when *provider* is non-None — this lets callers narrate "we picked
    Exa but Tavily is also available if you set TAVILY_API_KEY".

    The empty list means "no provider is registered for this capability"
    (or every registered provider is already available). Callers that need
    to distinguish those cases should also check whether *provider* is None.
    """
    cap = capability if capability in ("search", "extract", "crawl") else "search"
    if cap == "search":
        provider = get_active_search_provider_strict()
    elif cap == "extract":
        explicit = _read_config_key("web", "extract_backend") or _read_config_key("web", "backend")
        provider = _resolve(explicit, capability="extract", strict_available=True)
    else:
        explicit = _read_config_key("web", "crawl_backend") or _read_config_key("web", "backend")
        provider = _resolve(explicit, capability="crawl", strict_available=True)

    errors: List[WebSearchActivationError] = []
    with _lock:
        snapshot = list(_providers.values())
    for p in snapshot:
        if not _capability_filter(p, cap):
            continue
        try:
            available = bool(p.is_available())
        except Exception:
            available = False
        if not available:
            errors.append(_provider_diagnostic(p, cap))
    errors.sort(key=lambda e: e.provider)
    return provider, errors


# ---------------------------------------------------------------------------
# Failover dispatch
# ---------------------------------------------------------------------------

# Failures that a retry seconds later will not fix: auth, payment, rate and
# quota limits (Tavily answers 432 when a plan's credits are used up).
_PERSISTENT_FAILURE_RE = re.compile(
    r"\b(?:401|402|403|429|432)\b"
    r"|usage limit|quota|rate limit|invalid api key|insufficient credits",
    re.IGNORECASE,
)
_COOLDOWN_SECONDS = 1800.0
_cooldown_until: Dict[str, float] = {}
_default_cooldown_dict = _cooldown_until
_cooldown_disk_loaded = False
_verified_providers: Set[str] = set()
_probe_locks: Dict[str, threading.Lock] = {}

_NO_PROVIDER_ERROR = (
    "No web {capability} provider configured. Set EXA_API_KEY or "
    "TAVILY_API_KEY (check with `easybci doctor websearch`)."
)


def _cooldown_file_path() -> Optional[Path]:
    """Path to persisted cross-session provider cooldown state."""
    try:
        from easybci_lib.constants import get_easybci_home

        return get_easybci_home() / "web_provider_cooldown.json"
    except Exception:  # noqa: BLE001
        return None


def _ensure_cooldowns_loaded_locked(now: float) -> None:
    """Lazy-load persisted provider cooldowns once into the default dict.

    Skipped when tests monkeypatch ``_cooldown_until`` to an isolated dict.
    """
    global _cooldown_disk_loaded
    if _cooldown_disk_loaded or _cooldown_until is not _default_cooldown_dict:
        return
    _cooldown_disk_loaded = True
    path = _cooldown_file_path()
    if path is None or not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for name, until in data.items():
                if (
                    isinstance(name, str)
                    and isinstance(until, (int, float))
                    and float(until) > now
                ):
                    _cooldown_until[name] = float(until)
    except Exception as exc:  # noqa: BLE001 — unreadable state must never break dispatch
        logger.debug("Could not load web provider cooldowns from %s: %s", path, exc)


def _persist_cooldowns(snapshot: Dict[str, float]) -> None:
    """Best-effort atomic write of active cooldowns to disk."""
    path = _cooldown_file_path()
    if path is None:
        return
    now = time.time()
    active = {k: v for k, v in snapshot.items() if v > now}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not active:
            path.unlink(missing_ok=True)
            return
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(active, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not persist web provider cooldowns to %s: %s", path, exc)


def _get_probe_lock(name: str) -> threading.Lock:
    with _lock:
        lock = _probe_locks.get(name)
        if lock is None:
            lock = threading.Lock()
            _probe_locks[name] = lock
        return lock


def _is_cooled_locked(name: str, now: float) -> bool:
    until = _cooldown_until.get(name, 0.0)
    if until > now:
        return True
    if name in _cooldown_until:
        _cooldown_until.pop(name, None)
    return False


def _has_non_cooled_fallback_locked(
    remaining: List[WebSearchProvider], now: float
) -> bool:
    return any(not _is_cooled_locked(p.name, now) for p in remaining)


def _is_available(provider: WebSearchProvider) -> bool:
    try:
        return bool(provider.is_available())
    except Exception as exc:  # noqa: BLE001 — a buggy provider must not break dispatch
        logger.debug("provider %s.is_available() raised %s", provider.name, exc)
        return False


def failover_providers(capability: str) -> List[WebSearchProvider]:
    """Providers to try for *capability* ("search" | "extract"), in order.

    Only providers that support *capability* and have credentials: the
    configured backend (``web.<capability>_backend`` or ``web.backend``)
    first, then :data:`_LEGACY_PREFERENCE`, then the rest by name. Providers
    on cooldown go last rather than being dropped, so a sole provider is
    still tried. When none has credentials, the configured backend alone is
    returned (if registered) so its precise "key not set" error surfaces.
    """
    configured = (
        _read_config_key("web", f"{capability}_backend")
        or _read_config_key("web", "backend")
    )
    now = time.time()
    with _lock:
        _ensure_cooldowns_loaded_locked(now)
        snapshot = dict(_providers)
        cooling = {name for name, until in _cooldown_until.items() if until > now}
    rank = {name: i for i, name in enumerate(_LEGACY_PREFERENCE)}
    ordered = sorted(
        (p for p in snapshot.values()
         if _capability_filter(p, capability) and _is_available(p)),
        key=lambda p: (p.name != configured, rank.get(p.name, len(rank)), p.name),
    )
    if not ordered:
        explicit = snapshot.get(configured) if configured else None
        if explicit is not None and _capability_filter(explicit, capability):
            return [explicit]
        return []
    return (
        [p for p in ordered if p.name not in cooling]
        + [p for p in ordered if p.name in cooling]
    )


def _record_outcome(name: str, error: Optional[str]) -> None:
    """Clear *name*'s cooldown on success; start one on a persistent failure."""
    now = time.time()
    persist_snapshot: Optional[Dict[str, float]] = None
    newly = False
    with _lock:
        _ensure_cooldowns_loaded_locked(now)
        if error is None:
            _verified_providers.add(name)
            removed = _cooldown_until.pop(name, None) is not None
            if removed and _cooldown_until is _default_cooldown_dict:
                persist_snapshot = dict(_cooldown_until)
        else:
            _verified_providers.discard(name)
            if _PERSISTENT_FAILURE_RE.search(error):
                newly = _cooldown_until.get(name, 0.0) <= now
                _cooldown_until[name] = now + _COOLDOWN_SECONDS
                if _cooldown_until is _default_cooldown_dict:
                    persist_snapshot = dict(_cooldown_until)
    if persist_snapshot is not None:
        _persist_cooldowns(persist_snapshot)
    if newly and error is not None:
        first_line = error.splitlines()[0].strip() if error else error
        logger.info(
            "Web provider %s failed with a quota/auth error; trying it last for "
            "%d min: %s", name, int(_COOLDOWN_SECONDS // 60), first_line[:200],
        )


def search_with_failover(query: str, limit: int = 5) -> Dict[str, Any]:
    """Search with the first provider that succeeds, honoring determinism web_mode.

    Returns the provider's response plus ``provider`` (who answered) and,
    when earlier providers failed, ``failed_providers``. When every provider
    fails: ``{"success": False, "error": "<name>: <error>; ...",
    "failed_providers": [...]}``. Never raises.
    """
    det = get_determinism_config()
    mode = det.web_mode
    if mode in ("frozen", "off"):
        return {
            "success": False,
            "error": f"Web search disabled (web_mode={mode})",
            "web_mode": mode,
        }

    store: Optional[WebSnapshotStore] = None
    if mode in ("record", "replay"):
        store = WebSnapshotStore()
        cached = store.get_search(query, limit)
        if cached is not None:
            out = canonicalize_search_response(cached)
            out["from_snapshot"] = True
            out["web_mode"] = mode
            record_touched_search(query, limit, out)
            return out
        if mode == "replay":
            return {
                "success": False,
                "error": f"Web snapshot miss in replay mode for query: {query[:120]}",
                "snapshot_miss": True,
                "web_mode": mode,
            }

    providers = failover_providers("search")
    if not providers:
        return {"success": False, "error": _NO_PROVIDER_ERROR.format(capability="search")}
    failures: List[Dict[str, str]] = []
    for idx, provider in enumerate(providers):
        remaining = providers[idx + 1:]

        def _invoke_search(p: WebSearchProvider = provider) -> Any:
            try:
                return p.search(query, limit)
            except Exception as exc:  # noqa: BLE001 — move on to the next provider
                return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

        with _lock:
            now = time.time()
            _ensure_cooldowns_loaded_locked(now)
            needs_probe = (
                provider.name not in _verified_providers
                and not _is_cooled_locked(provider.name, now)
                and _has_non_cooled_fallback_locked(remaining, now)
            )

        response: Any = None
        recorded_in_probe = False
        if needs_probe:
            with _get_probe_lock(provider.name):
                with _lock:
                    now = time.time()
                    if (
                        _is_cooled_locked(provider.name, now)
                        and _has_non_cooled_fallback_locked(remaining, now)
                    ):
                        # Another concurrent caller just probed and cooled this provider.
                        continue
                    already_verified = provider.name in _verified_providers
                if not already_verified:
                    response = _invoke_search()
                    if isinstance(response, dict) and response.get("success"):
                        _record_outcome(provider.name, None)
                    else:
                        err = (
                            str(response.get("error") or "unknown error")
                            if isinstance(response, dict)
                            else f"unexpected response {type(response).__name__}"
                        )
                        if err == "Interrupted":
                            return {"success": False, "error": "Interrupted"}
                        _record_outcome(provider.name, err)
                        failures.append({"provider": provider.name, "error": err[:300]})
                        continue
                    recorded_in_probe = True
            if not recorded_in_probe:
                response = _invoke_search()
        else:
            response = _invoke_search()

        if isinstance(response, dict) and response.get("success"):
            if not recorded_in_probe:
                _record_outcome(provider.name, None)
            out = canonicalize_search_response(response)
            out["provider"] = provider.name
            out["web_mode"] = mode
            if failures:
                out["failed_providers"] = failures
            if store is not None and mode == "record":
                store.put_search(query, limit, out)
            record_touched_search(query, limit, out)
            return out
        if isinstance(response, dict):
            error = str(response.get("error") or "unknown error")
        else:
            error = f"unexpected response {type(response).__name__}"
        if error == "Interrupted":
            return {"success": False, "error": "Interrupted"}
        _record_outcome(provider.name, error)
        failures.append({"provider": provider.name, "error": error[:300]})
    joined = "; ".join(f"{f['provider']}: {f['error']}" for f in failures)
    logger.warning("All web search providers failed: %s", joined[:300])
    return {
        "success": False,
        "error": joined,
        "failed_providers": failures,
    }


def _batch_error(results: Any) -> Optional[str]:
    """The error when an extract batch failed as a whole, else None."""
    if not isinstance(results, list):
        return f"unexpected extract response {type(results).__name__}"
    errors = [r.get("error") for r in results if isinstance(r, dict)]
    if results and len(errors) == len(results) and all(errors):
        return str(errors[0])
    return None


def extract_with_failover(urls: List[str], **kwargs: Any) -> Dict[str, Any]:
    """Extract *urls* with the first provider whose batch is not all errors.

    Returns ``{"provider", "results", "failed_providers"}``; ``provider`` is
    None (with ``error``) when no extract provider is configured. When every
    provider fails, ``results`` hold the last provider's per-URL errors.
    Async ``extract()`` implementations run under :func:`asyncio.run`, so
    call this from a thread without a running event loop.
    """
    det = get_determinism_config()
    mode = det.web_mode
    fmt = kwargs.get("format")
    if mode in ("frozen", "off"):
        return {
            "provider": None,
            "results": [],
            "failed_providers": [],
            "error": f"Web extract disabled (web_mode={mode})",
            "web_mode": mode,
        }

    store: Optional[WebSnapshotStore] = None
    if mode in ("record", "replay"):
        store = WebSnapshotStore()
        cached = store.get_extract(urls, fmt=fmt)
        if cached is not None:
            out = canonicalize_extract_outcome(cached)
            out["from_snapshot"] = True
            out["web_mode"] = mode
            record_touched_extract(urls, out, fmt=fmt)
            return out
        if mode == "replay":
            return {
                "provider": None,
                "results": [],
                "failed_providers": [],
                "error": "Web extract snapshot miss in replay mode",
                "snapshot_miss": True,
                "web_mode": mode,
            }

    providers = failover_providers("extract")
    if not providers:
        return {
            "provider": None, "results": [], "failed_providers": [],
            "error": _NO_PROVIDER_ERROR.format(capability="extract"),
        }
    failures: List[Dict[str, str]] = []
    results: Any = []
    for idx, provider in enumerate(providers):
        remaining = providers[idx + 1:]

        def _invoke_extract(p: WebSearchProvider = provider) -> Tuple[Any, Optional[str]]:
            try:
                if inspect.iscoroutinefunction(p.extract):
                    res = asyncio.run(p.extract(urls, **kwargs))
                else:
                    res = p.extract(urls, **kwargs)
                return res, _batch_error(res)
            except Exception as exc:  # noqa: BLE001 — move on to the next provider
                err = f"{type(exc).__name__}: {exc}"
                res = [
                    {"url": u, "title": "", "content": "", "error": f"{p.name}: {err}"}
                    for u in urls
                ]
                return res, err

        with _lock:
            now = time.time()
            _ensure_cooldowns_loaded_locked(now)
            needs_probe = (
                provider.name not in _verified_providers
                and not _is_cooled_locked(provider.name, now)
                and _has_non_cooled_fallback_locked(remaining, now)
            )

        error: Optional[str] = None
        recorded_in_probe = False
        if needs_probe:
            with _get_probe_lock(provider.name):
                with _lock:
                    now = time.time()
                    if (
                        _is_cooled_locked(provider.name, now)
                        and _has_non_cooled_fallback_locked(remaining, now)
                    ):
                        continue
                    already_verified = provider.name in _verified_providers
                if not already_verified:
                    results, error = _invoke_extract()
                    if error == "Interrupted":
                        return {
                            "provider": provider.name,
                            "results": results,
                            "failed_providers": failures,
                        }
                    _record_outcome(provider.name, error)
                    recorded_in_probe = True
            if not recorded_in_probe:
                results, error = _invoke_extract()
        else:
            results, error = _invoke_extract()

        if error == "Interrupted":
            return {"provider": provider.name, "results": results, "failed_providers": failures}
        if not recorded_in_probe:
            _record_outcome(provider.name, error)
        if error is None:
            out = canonicalize_extract_outcome({
                "provider": provider.name,
                "results": results,
                "failed_providers": failures,
                "web_mode": mode,
            })
            if store is not None and mode == "record":
                store.put_extract(urls, out, fmt=fmt)
            record_touched_extract(urls, out, fmt=fmt)
            return out
        failures.append({"provider": provider.name, "error": error[:300]})
    joined = "; ".join(f"{f['provider']}: {f['error']}" for f in failures)
    logger.warning("All web extract providers failed: %s", joined[:300])
    return {"provider": providers[-1].name, "results": results, "failed_providers": failures}


def get_active_extract_provider() -> Optional[WebSearchProvider]:
    """Resolve the currently-active web extract provider.

    Reads ``web.extract_backend`` (preferred) or ``web.backend`` (shared
    fallback) from config.yaml; falls back per the module docstring.
    """
    explicit = _read_config_key("web", "extract_backend") or _read_config_key("web", "backend")
    return _resolve(explicit, capability="extract")


def get_active_crawl_provider() -> Optional[WebSearchProvider]:
    """Resolve the currently-active web crawl provider.

    Reads ``web.crawl_backend`` (preferred) or ``web.backend`` (shared
    fallback) from config.yaml; falls back per the module docstring.

    Crawl is a niche capability — among built-in providers only Tavily and
    Firecrawl implement it. Callers should expect ``None`` and fall back to
    a different strategy (e.g. summarize-via-LLM) when neither is
    configured.
    """
    explicit = _read_config_key("web", "crawl_backend") or _read_config_key("web", "backend")
    return _resolve(explicit, capability="crawl")


def _reset_for_tests() -> None:
    """Clear the registry and provider cooldowns. **Test-only.**"""
    global _cooldown_disk_loaded
    with _lock:
        _providers.clear()
        _cooldown_until.clear()
        _verified_providers.clear()
        _probe_locks.clear()
        _cooldown_disk_loaded = False
