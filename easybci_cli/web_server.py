"""
EasyBCI Agent — Web UI server.

Provides a FastAPI backend serving the Vite/React frontend and REST API
endpoints for managing configuration, environment variables, and sessions.

Usage:
    python -m easybci_cli.main web          # Start on http://127.0.0.1:9119
    python -m easybci_cli.main web --port 8080
"""

import asyncio
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.resolve()

from easybci_lib.tools.neural_processing.export.layout_spec import code_dir as _code_dir
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from easybci_cli import __version__, __release_date__
from easybci_cli.config import (
    OPTIONAL_ENV_VARS,
    get_config_path,
    get_env_path,
    get_easybci_home,
    load_config,
    load_env,
    save_config,
    save_env_value,
    remove_env_value,
    check_config_version,
    redact_key,
)
from services.gateway.status import get_running_pid, read_runtime_status

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
except ImportError:
    # First try lazy-installing the dashboard extras. Only the user actually
    # running `easybci dashboard` needs fastapi+uvicorn; lazy install keeps
    # them out of every other install path. After install, re-import.
    try:
        from easybci_lib.tools.lazy_deps import ensure as _lazy_ensure
        _lazy_ensure("tool.dashboard", prompt=False)
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
        from fastapi.staticfiles import StaticFiles
        from pydantic import BaseModel
    except Exception:
        raise SystemExit(
            "Web UI requires fastapi and uvicorn.\n"
            f"Install with: {sys.executable} -m pip install 'fastapi' 'uvicorn[standard]'"
        )

WEB_DIST = Path(os.environ["EASYBCI_WEB_DIST"]) if "EASYBCI_WEB_DIST" in os.environ else Path(__file__).parent / "web_dist"
_log = logging.getLogger(__name__)

app = FastAPI(title="EasyBCIdata", version=__version__)

# ---------------------------------------------------------------------------
# Session token for protecting sensitive endpoints (reveal).
# Generated fresh on every server start — dies when the process exits.
# Injected into the SPA HTML so only the legitimate web UI can use it.
# ---------------------------------------------------------------------------
_SESSION_TOKEN = secrets.token_urlsafe(32)
_SESSION_HEADER_NAME = "X-EasyBCI-Session-Token"

# In-browser Chat tab (/chat, /api/pty, …).  Off unless ``easybci dashboard --tui``
# or EASYBCI_DASHBOARD_TUI=1.  Set from :func:`start_server`.
_DASHBOARD_EMBEDDED_CHAT_ENABLED = False

# Simple rate limiter for the reveal endpoint
_reveal_timestamps: List[float] = []
_REVEAL_MAX_PER_WINDOW = 5
_REVEAL_WINDOW_SECONDS = 30

# CORS: restrict to localhost origins only.  The web UI is intended to run
# locally; binding to 0.0.0.0 with allow_origins=["*"] would let any website
# read/modify config and secrets.

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Endpoints that do NOT require the session token.  Everything else under
# /api/ is gated by the auth middleware below.  Keep this list minimal —
# only truly non-sensitive, read-only endpoints belong here.
# ---------------------------------------------------------------------------
_PUBLIC_API_PATHS: frozenset = frozenset({
    "/api/status",
    "/api/model/info",
    # Read-only diagnostic — surfaces the same picture as
    # `easybci doctor websearch --json`. No secrets in the response.
    "/api/web-search/status",
})


def _has_valid_session_token(request: Request, allow_query: bool = False) -> bool:
    """True if the request carries a valid dashboard session token.

    The dedicated session header avoids collisions with reverse proxies that
    already use ``Authorization`` (for example Caddy ``basic_auth``). We still
    accept the legacy Bearer path for backward compatibility with older
    dashboard bundles.

    When *allow_query* is set, the token may also arrive as a ``?token=`` query
    parameter — needed for the browser's native loaders (``<img src>``) which
    cannot attach custom headers. The middleware only enables this for the
    binary file-serving route, so tokens aren't routinely placed in URLs (where
    they could leak via logs/referrer).
    """
    session_header = request.headers.get(_SESSION_HEADER_NAME, "")
    if session_header and hmac.compare_digest(
        session_header.encode(),
        _SESSION_TOKEN.encode(),
    ):
        return True

    auth = request.headers.get("authorization", "")
    expected = f"Bearer {_SESSION_TOKEN}"
    if hmac.compare_digest(auth.encode(), expected.encode()):
        return True

    if allow_query:
        query_token = request.query_params.get("token", "")
        if query_token and hmac.compare_digest(
            query_token.encode(),
            _SESSION_TOKEN.encode(),
        ):
            return True

    return False


def _require_token(request: Request) -> None:
    """Validate the ephemeral session token.  Raises 401 on mismatch."""
    if not _has_valid_session_token(request):
        raise HTTPException(status_code=401, detail="Unauthorized")


# Accepted Host header values for loopback binds. DNS rebinding attacks
# point a victim browser at an attacker-controlled hostname (evil.test)
# which resolves to 127.0.0.1 after a TTL flip — bypassing same-origin
# checks because the browser now considers evil.test and our dashboard
# "same origin". Validating the Host header at the app layer rejects any
# request whose Host isn't one we bound for. See GHSA-ppp5-vxwm-4cf7.
_LOOPBACK_HOST_VALUES: frozenset = frozenset({
    "localhost", "127.0.0.1", "::1",
})


def _is_accepted_host(host_header: str, bound_host: str) -> bool:
    """True if the Host header targets the interface we bound to.

    Accepts:
    - Exact bound host (with or without port suffix)
    - Loopback aliases when bound to loopback
    - Any host when bound to 0.0.0.0 (explicit opt-in to non-loopback,
      no protection possible at this layer)
    """
    if not host_header:
        return False
    # Strip port suffix. IPv6 addresses use bracket notation:
    #   [::1]         — no port
    #   [::1]:9119    — with port
    # Plain hosts/v4:
    #   localhost:9119
    #   127.0.0.1:9119
    h = host_header.strip()
    if h.startswith("["):
        # IPv6 bracketed — port (if any) follows "]:"
        close = h.find("]")
        if close != -1:
            host_only = h[1:close]  # strip brackets
        else:
            host_only = h.strip("[]")
    else:
        host_only = h.rsplit(":", 1)[0] if ":" in h else h
    host_only = host_only.lower()

    # 0.0.0.0 bind means operator explicitly opted into all-interfaces
    # (requires --insecure per web_server.start_server). No Host-layer
    # defence can protect that mode; rely on operator network controls.
    if bound_host in {"0.0.0.0", "::"}:
        return True

    # Loopback bind: accept the loopback names
    bound_lc = bound_host.lower()
    if bound_lc in _LOOPBACK_HOST_VALUES:
        return host_only in _LOOPBACK_HOST_VALUES

    # Explicit non-loopback bind: require exact host match
    return host_only == bound_lc


@app.middleware("http")
async def host_header_middleware(request: Request, call_next):
    """Reject requests whose Host header doesn't match the bound interface.

    Defends against DNS rebinding: a victim browser on a localhost
    dashboard is tricked into fetching from an attacker hostname that
    TTL-flips to 127.0.0.1. CORS and same-origin checks don't help —
    the browser now treats the attacker origin as same-origin with the
    dashboard. Host-header validation at the app layer catches it.

    See GHSA-ppp5-vxwm-4cf7.
    """
    # Store the bound host on app.state so this middleware can read it —
    # set by start_server() at listen time.
    bound_host = getattr(app.state, "bound_host", None)
    if bound_host:
        host_header = request.headers.get("host", "")
        if not _is_accepted_host(host_header, bound_host):
            return JSONResponse(
                status_code=400,
                content={
                    "detail": (
                        "Invalid Host header. Dashboard requests must use "
                        "the hostname the server was bound to."
                    ),
                },
            )
    return await call_next(request)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Require the session token on all /api/ routes except the public list."""
    path = request.url.path
    if path.startswith("/api/") and path not in _PUBLIC_API_PATHS:
        # The binary file-serving route is loaded by native <img>/<embed>
        # elements that can't set headers, so accept ?token= there (B3).
        allow_query = path == "/api/files/serve"
        if not _has_valid_session_token(request, allow_query=allow_query):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
            )
    return await call_next(request)


class ConfigUpdate(BaseModel):
    config: dict


class EnvVarUpdate(BaseModel):
    key: str
    value: str


class EnvVarDelete(BaseModel):
    key: str


class EnvVarReveal(BaseModel):
    key: str


class SessionRename(BaseModel):
    title: str


class ModelAssignment(BaseModel):
    """Payload for POST /api/model/set — assign a provider/model to a slot.

    scope="main"        → writes model.provider + model.default
    scope="auxiliary"   → writes auxiliary.<task>.provider + auxiliary.<task>.model
    scope="auxiliary" with task=""  → applied to every auxiliary.* slot
    scope="auxiliary" with task="__reset__"  → resets every slot to provider="auto"
    """
    scope: str
    provider: str
    model: str
    task: str = ""


def _probe_gateway_for_status(port: int, my_home: str):
    """Return the Gateway probe when *port* serves *my_home*, else None.

    Only a same-home answer counts: a Gateway from another profile is not this
    dashboard's backend, and reporting it as "running" would be the mirror of
    the bug this fixes.
    """
    from easybci_cli.gateway import probe_running_gateway

    probe = probe_running_gateway(port, timeout=0.8)
    if probe is None or probe.home is None:
        return None
    if Path(probe.home).resolve() != Path(my_home).resolve():
        return None
    return probe


@app.get("/api/status")
async def get_status():
    current_ver, latest_ver = check_config_version()

    gateway_pid = get_running_pid()
    gateway_running = gateway_pid is not None
    if not gateway_running:
        # The PID file only covers this home, and it can be missing while a
        # healthy Gateway serves the port (started from another home that has
        # since been recreated). Ask the port before calling it stopped.
        probe = await asyncio.to_thread(
            _probe_gateway_for_status,
            int(os.environ.get("EASYBCI_GATEWAY_PORT", "8642")),
            str(get_easybci_home().resolve()),
        )
        if probe is not None:
            gateway_pid = probe.pid
            gateway_running = True

    gateway_state = None
    gateway_platforms: dict = {}
    gateway_exit_reason = None
    gateway_updated_at = None
    configured_gateway_platforms: set[str] | None = None
    try:
        from services.gateway.config import load_gateway_config

        gateway_config = load_gateway_config()
        configured_gateway_platforms = {
            platform.value for platform in gateway_config.get_connected_platforms()
        }
    except Exception:
        configured_gateway_platforms = None

    runtime = read_runtime_status()

    if runtime:
        gateway_state = runtime.get("gateway_state")
        gateway_platforms = runtime.get("platforms") or {}
        if configured_gateway_platforms is not None:
            gateway_platforms = {
                key: value
                for key, value in gateway_platforms.items()
                if key in configured_gateway_platforms
            }
        gateway_exit_reason = runtime.get("exit_reason")
        gateway_updated_at = runtime.get("updated_at")
        if not gateway_running:
            gateway_state = gateway_state if gateway_state in {"stopped", "startup_failed"} else "stopped"
            gateway_platforms = {}

    active_sessions = 0
    try:
        from easybci_lib.state import SessionDB
        db = SessionDB()
        try:
            sessions = db.list_sessions_rich(limit=50)
            now = time.time()
            active_sessions = sum(
                1 for s in sessions
                if s.get("ended_at") is None
                and (now - s.get("last_active", s.get("started_at", 0))) < 300
            )
        finally:
            db.close()
    except Exception:
        pass

    return {
        "version": __version__,
        "release_date": __release_date__,
        "easybci_home": str(get_easybci_home()),
        "config_path": str(get_config_path()),
        "env_path": str(get_env_path()),
        "config_version": current_ver,
        "latest_config_version": latest_ver,
        "gateway_running": gateway_running,
        "gateway_pid": gateway_pid,
        "gateway_state": gateway_state,
        "gateway_platforms": gateway_platforms,
        "gateway_exit_reason": gateway_exit_reason,
        "gateway_updated_at": gateway_updated_at,
        "active_sessions": active_sessions,
    }


@app.get("/api/sessions")
async def get_sessions(limit: int = 20, offset: int = 0):
    try:
        from easybci_lib.state import SessionDB
        db = SessionDB()
        try:
            sessions = db.list_sessions_rich(limit=limit, offset=offset)
            total = db.session_count()
            now = time.time()
            for s in sessions:
                # Title self-heal: sessions that never hit the run-path title
                # writer (legacy rows, reconcile-backfilled rows) have a NULL
                # title and show "Untitled" in the sidebar even though the
                # conversation is intact. Derive one from the first user
                # message on read so restarts show real names. Fail-open.
                if not s.get("title"):
                    try:
                        healed_title = db.backfill_missing_title(s["id"])
                        if healed_title:
                            s["title"] = healed_title
                    except Exception:
                        _log.debug("title backfill skipped for %s", s.get("id"), exc_info=True)
                s["is_active"] = (
                    s.get("ended_at") is None
                    and (now - s.get("last_active", s.get("started_at", 0))) < 300
                )
            return {"sessions": sessions, "total": total, "limit": limit, "offset": offset}
        finally:
            db.close()
    except Exception:
        _log.exception("GET /api/sessions failed")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/sessions/search")
async def search_sessions(q: str = "", limit: int = 20):
    """Full-text search across session message content using FTS5."""
    if not q or not q.strip():
        return {"results": []}
    try:
        from easybci_lib.state import SessionDB
        db = SessionDB()
        try:
            # Auto-add prefix wildcards so partial words match
            # e.g. "nimb" → "nimb*" matches "nimby"
            # Preserve quoted phrases and existing wildcards as-is.
            # CJK tokens are EXCLUDED from the "*" suffix: they route to the
            # trigram index which does native substring matching, and a quoted
            # trigram phrase with a trailing "*" is matched as a literal star
            # char — yielding zero hits for every CJK search.
            import re
            _CJK_RE = re.compile(
                r"[　-〿぀-ヿ㐀-䶿一-鿿"
                r"豈-﫿＀-￯]"
            )
            terms = []
            for token in re.findall(r'"[^"]*"|\S+', q.strip()):
                if token.startswith('"') or token.endswith("*") or _CJK_RE.search(token):
                    terms.append(token)
                else:
                    terms.append(token + "*")
            prefix_query = " ".join(terms)
            matches = db.search_messages(query=prefix_query, limit=limit)
            # Group by session_id — return unique sessions with their best snippet
            seen: dict = {}
            for m in matches:
                sid = m["session_id"]
                if sid not in seen:
                    seen[sid] = {
                        "session_id": sid,
                        "title": m.get("session_title"),
                        "snippet": m.get("snippet", ""),
                        "role": m.get("role"),
                        "source": m.get("source"),
                        "model": m.get("model"),
                        "session_started": m.get("session_started"),
                    }
            return {"results": list(seen.values())}
        finally:
            db.close()
    except Exception:
        _log.exception("GET /api/sessions/search failed")
        raise HTTPException(status_code=500, detail="Search failed")


def _normalize_config_for_web(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize config for the web UI.

    EasyBCI supports ``model`` as either a bare string (``"anthropic/claude-sonnet-4"``)
    or a dict (``{default: ..., provider: ..., base_url: ...}``).  The schema is built
    from DEFAULT_CONFIG where ``model`` is a string, but user configs often have the
    dict form.  Normalize to the string form so the frontend schema matches.

    Also surfaces ``model_context_length`` as a top-level field so the web UI can
    display and edit it.  A value of 0 means "auto-detect".
    """
    config = dict(config)  # shallow copy
    model_val = config.get("model")
    if isinstance(model_val, dict):
        # Extract context_length before flattening the dict
        ctx_len = model_val.get("context_length", 0)
        config["model"] = model_val.get("default", model_val.get("name", ""))
        config["model_context_length"] = ctx_len if isinstance(ctx_len, int) else 0
    else:
        config["model_context_length"] = 0
    return config


@app.get("/api/config")
async def get_config():
    config = _normalize_config_for_web(load_config())
    # Strip internal keys that the frontend shouldn't see or send back
    return {k: v for k, v in config.items() if not k.startswith("_")}


@app.get("/api/schema/goal-enum")
async def get_analysis_goal_enum():
    """Expose the canonical analysis_goal enum to the WebUI.

    Reads the analysis_goals.REGISTRY single source of truth.
    Falls back to PLAN_PIPELINE_SCHEMA for legacy compatibility if REGISTRY
    is unavailable.
    """
    # Prefer the REGISTRY (9 goals incl. connectivity / pac / online_inference)
    try:
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals import REGISTRY
        options = []
        for spec in REGISTRY.values():
            options.append({
                "name": spec.name,
                "display_name_en": spec.display_name.get("en", spec.name),
                "display_name_zh": spec.display_name.get("zh", spec.name),
                "description": spec.description,
                "produces_figures": spec.produces_figures,
            })
        return {
            "options": options,
            "default": "generic",
        }
    except Exception as exc:  # noqa: BLE001
        _log.debug("goal-enum: REGISTRY load failed, falling back to PLAN_PIPELINE_SCHEMA: %s", exc)

    try:
        from easybci_lib.tools.neural_tools import PLAN_PIPELINE_SCHEMA
    except Exception as exc:
        _log.warning("goal-enum: PLAN_PIPELINE_SCHEMA import failed: %s", exc)
        return JSONResponse({"options": [], "error": "schema unavailable"})
    props = (
        (PLAN_PIPELINE_SCHEMA.get("parameters") or {}).get("properties") or {}
    )
    enum = (props.get("analysis_goal") or {}).get("enum") or []
    description = (props.get("analysis_goal") or {}).get("description") or ""
    return {
        "options": list(enum),
        "description": description,
        "default": "generic",
    }


_EMPTY_MODEL_INFO: dict = {
    "model": "",
    "provider": "",
    "auto_context_length": 0,
    "config_context_length": 0,
    "effective_context_length": 0,
    "capabilities": {},
}


@app.get("/api/model/info")
def get_model_info():
    """Return resolved model metadata for the currently configured model.

    Calls the same context-length resolution chain the agent uses, so the
    frontend can display "Auto-detected: 200K" alongside the override field.
    Also returns model capabilities (vision, reasoning, tools) when available.
    """
    try:
        cfg = load_config()
        model_cfg = cfg.get("model", "")

        # Extract model name and provider from the config
        if isinstance(model_cfg, dict):
            model_name = model_cfg.get("default", model_cfg.get("name", ""))
            provider = model_cfg.get("provider", "")
            base_url = model_cfg.get("base_url", "")
            config_ctx = model_cfg.get("context_length")
        else:
            model_name = str(model_cfg) if model_cfg else ""
            provider = ""
            base_url = ""
            config_ctx = None

        if not model_name:
            return dict(_EMPTY_MODEL_INFO, provider=provider)

        # Resolve auto-detected context length (pass config_ctx=None to get
        # purely auto-detected value, then separately report the override)
        try:
            from easybci_agent.model_metadata import get_model_context_length
            auto_ctx = get_model_context_length(
                model=model_name,
                base_url=base_url,
                provider=provider,
                config_context_length=None,  # ignore override — we want auto value
            )
        except Exception:
            auto_ctx = 0

        config_ctx_int = 0
        if isinstance(config_ctx, int) and config_ctx > 0:
            config_ctx_int = config_ctx

        # Effective is what the agent actually uses
        effective_ctx = config_ctx_int if config_ctx_int > 0 else auto_ctx

        # Try to get model capabilities from models.dev
        caps = {}
        try:
            from easybci_agent.models_dev import get_model_capabilities
            mc = get_model_capabilities(provider=provider, model=model_name)
            if mc is not None:
                caps = {
                    "supports_tools": mc.supports_tools,
                    "supports_vision": mc.supports_vision,
                    "supports_reasoning": mc.supports_reasoning,
                    "context_window": mc.context_window,
                    "max_output_tokens": mc.max_output_tokens,
                    "model_family": mc.model_family,
                }
        except Exception:
            pass

        return {
            "model": model_name,
            "provider": provider,
            "auto_context_length": auto_ctx,
            "config_context_length": config_ctx_int,
            "effective_context_length": effective_ctx,
            "capabilities": caps,
        }
    except Exception:
        _log.exception("GET /api/model/info failed")
        return dict(_EMPTY_MODEL_INFO)


# ---------------------------------------------------------------------------

# Canonical auxiliary task slots. Keep in sync with DEFAULT_CONFIG["auxiliary"]
# in easybci_cli/config.py — listed here for deterministic ordering in the UI.
_AUX_TASK_SLOTS: Tuple[str, ...] = (
    "vision",
    "web_extract",
    "compression",
    "session_search",
    "skills_hub",
    "approval",
    "mcp",
    "title_generation",
    "curator",
)


@app.get("/api/model/options")
def get_model_options():
    """Return authenticated providers + their curated model lists.

    REST equivalent of the ``model.options`` JSON-RPC on tui_gateway, so the
    dashboard Models page can render the picker without a live chat session.
    The response shape matches ``model.options`` 1:1 so ``ModelPickerDialog``
    can share the same types.
    """
    try:
        from easybci_cli.inventory import build_models_payload, load_picker_context

        return build_models_payload(load_picker_context(), max_models=50)
    except Exception:
        _log.exception("GET /api/model/options failed")
        raise HTTPException(status_code=500, detail="Failed to list model options")


@app.post("/api/model/set")
async def set_model_assignment(body: ModelAssignment):
    """Assign a model to the main slot or an auxiliary task slot.

    Writes to ``~/.easybci/config.yaml`` — applies to **new** sessions only.
    The currently running chat PTY (if any) is not affected; use the
    ``/model`` slash command inside a chat to hot-swap that specific session.
    """
    scope = (body.scope or "").strip().lower()
    provider = (body.provider or "").strip()
    model = (body.model or "").strip()
    task = (body.task or "").strip().lower()

    if scope not in {"main", "auxiliary"}:
        raise HTTPException(status_code=400, detail="scope must be 'main' or 'auxiliary'")

    try:
        cfg = load_config()

        if scope == "main":
            if not provider or not model:
                raise HTTPException(status_code=400, detail="provider and model required for main")
            model_cfg = cfg.get("model", {})
            if not isinstance(model_cfg, dict):
                model_cfg = {}
            model_cfg["provider"] = provider
            model_cfg["default"] = model
            # Clear stale base_url so the resolver picks the provider's own default.
            if "base_url" in model_cfg and model_cfg.get("base_url"):
                model_cfg["base_url"] = ""
            # Also clear hardcoded context_length override — new model may have
            # a different context window.
            if "context_length" in model_cfg:
                model_cfg.pop("context_length", None)
            cfg["model"] = model_cfg
            save_config(cfg)
            return {"ok": True, "scope": "main", "provider": provider, "model": model}

        # scope == "auxiliary"
        aux = cfg.get("auxiliary")
        if not isinstance(aux, dict):
            aux = {}

        if task == "__reset__":
            # Reset every slot to provider="auto", model="" — keeps other fields intact.
            for slot in _AUX_TASK_SLOTS:
                slot_cfg = aux.get(slot)
                if not isinstance(slot_cfg, dict):
                    slot_cfg = {}
                slot_cfg["provider"] = "auto"
                slot_cfg["model"] = ""
                aux[slot] = slot_cfg
            cfg["auxiliary"] = aux
            save_config(cfg)
            return {"ok": True, "scope": "auxiliary", "reset": True}

        if not provider:
            raise HTTPException(status_code=400, detail="provider required for auxiliary")

        targets = [task] if task else list(_AUX_TASK_SLOTS)
        for slot in targets:
            if slot not in _AUX_TASK_SLOTS:
                raise HTTPException(status_code=400, detail=f"unknown auxiliary task: {slot}")
            slot_cfg = aux.get(slot)
            if not isinstance(slot_cfg, dict):
                slot_cfg = {}
            slot_cfg["provider"] = provider
            slot_cfg["model"] = model
            aux[slot] = slot_cfg

        cfg["auxiliary"] = aux
        save_config(cfg)
        return {
            "ok": True,
            "scope": "auxiliary",
            "tasks": targets,
            "provider": provider,
            "model": model,
        }
    except HTTPException:
        raise
    except Exception:
        _log.exception("POST /api/model/set failed")
        raise HTTPException(status_code=500, detail="Failed to save model assignment")


def _denormalize_config_from_web(config: Dict[str, Any]) -> Dict[str, Any]:
    """Reverse _normalize_config_for_web before saving.

    Reconstructs ``model`` as a dict by reading the current on-disk config
    to recover model subkeys (provider, base_url, api_mode, etc.) that were
    stripped from the GET response.  The frontend only sees model as a flat
    string; the rest is preserved transparently.

    Also handles ``model_context_length`` — writes it back into the model dict
    as ``context_length``.  A value of 0 or absent means "auto-detect" (omitted
    from the dict so get_model_context_length() uses its normal resolution).
    """
    config = dict(config)
    # Remove any _model_meta that might have leaked in (shouldn't happen
    # with the stripped GET response, but be defensive)
    config.pop("_model_meta", None)

    # Extract and remove model_context_length before processing model
    ctx_override = config.pop("model_context_length", 0)
    if not isinstance(ctx_override, int):
        try:
            ctx_override = int(ctx_override)
        except (TypeError, ValueError):
            ctx_override = 0

    model_val = config.get("model")
    if isinstance(model_val, str) and model_val:
        # Read the current disk config to recover model subkeys
        try:
            disk_config = load_config()
            disk_model = disk_config.get("model")
            if isinstance(disk_model, dict):
                # Preserve all subkeys, update default with the new value
                disk_model["default"] = model_val
                # Write context_length into the model dict (0 = remove/auto)
                if ctx_override > 0:
                    disk_model["context_length"] = ctx_override
                else:
                    disk_model.pop("context_length", None)
                config["model"] = disk_model
            elif ctx_override > 0:
                config["model"] = {
                    "default": model_val,
                    "context_length": ctx_override,
                }
        except Exception:
            pass  # can't read disk config — just use the string form
    return config


@app.put("/api/config")
async def update_config(body: ConfigUpdate):
    try:
        # PUT /api/config is a PARTIAL update — the WebUI sends only the keys it
        # changed (e.g. just {web: {...}} from the search-provider picker).
        # save_config() persists exactly the dict it's handed, so writing the
        # partial directly would wipe every other user key (model, auxiliary,
        # terminal, security, …) back to defaults. Merge onto the existing raw
        # user config so unspecified keys survive (round-2 HIGH).
        from easybci_cli.config import read_raw_config, _deep_merge
        incoming = _denormalize_config_from_web(body.config)
        merged = _deep_merge(read_raw_config() or {}, incoming)
        save_config(merged)
        return {"ok": True}
    except Exception:
        _log.exception("PUT /api/config failed")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/env")
async def get_env_vars():
    env_on_disk = load_env()
    result = {}
    for var_name, info in OPTIONAL_ENV_VARS.items():
        value = env_on_disk.get(var_name)
        result[var_name] = {
            "is_set": bool(value),
            "redacted_value": redact_key(value) if value else None,
            "description": info.get("description", ""),
            "url": info.get("url"),
            "category": info.get("category", ""),
            "is_password": info.get("password", False),
            "tools": info.get("tools", []),
            "advanced": info.get("advanced", False),
        }
    return result


@app.put("/api/env")
async def set_env_var(body: EnvVarUpdate):
    try:
        save_env_value(body.key, body.value)
        return {"ok": True, "key": body.key}
    except Exception:
        _log.exception("PUT /api/env failed")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.delete("/api/env")
async def remove_env_var(body: EnvVarDelete):
    try:
        removed = remove_env_value(body.key)
        if not removed:
            raise HTTPException(status_code=404, detail=f"{body.key} not found in .env")
        return {"ok": True, "key": body.key}
    except HTTPException:
        raise
    except Exception:
        _log.exception("DELETE /api/env failed")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/env/reveal")
async def reveal_env_var(body: EnvVarReveal, request: Request):
    """Return the real (unredacted) value of a single env var.

    Protected by:
    - Ephemeral session token (generated per server start, injected into SPA)
    - Rate limiting (max 5 reveals per 30s window)
    - Audit logging
    """
    # --- Token check ---
    _require_token(request)

    # --- Rate limit ---
    now = time.time()
    cutoff = now - _REVEAL_WINDOW_SECONDS
    _reveal_timestamps[:] = [t for t in _reveal_timestamps if t > cutoff]
    if len(_reveal_timestamps) >= _REVEAL_MAX_PER_WINDOW:
        raise HTTPException(status_code=429, detail="Too many reveal requests. Try again shortly.")
    _reveal_timestamps.append(now)

    # --- Reveal ---
    env_on_disk = load_env()
    value = env_on_disk.get(body.key)
    if value is None:
        raise HTTPException(status_code=404, detail=f"{body.key} not found in .env")

    _log.info("env/reveal: %s", body.key)
    return {"key": body.key, "value": value}


# ---------------------------------------------------------------------------
# Web Search activation endpoints — status + ensure (lazy install)
# ---------------------------------------------------------------------------
#
# Closes the WebUI loop for the "use web search when available" mandate. The previous flow let the SettingsPanel write
# ``web.backend: exa`` to ``config.yaml`` and toast success even when the
# package wasn't installed — research_preprocessing then silently failed.
#
# /api/web-search/status — read-only diagnostic (no token gate; safe to
#   poll while the panel is open). Mirrors what
#   ``easybci doctor websearch`` shows on the CLI.
# /api/web-search/ensure — opt-in install trigger; token-gated because it
#   has pip-install side effects and we don't want hostile pages running
#   it cross-origin.


@app.get("/api/web-search/status")
async def get_web_search_status():
    """Report each registered web-search provider's true availability.

    Used by the WebUI Settings panel to render `(why?)` diagnostics and the
    `✓ <name>` / `✗ none usable` activation badge. The shape matches the
    `easybci doctor websearch --json` CLI output so both surfaces stay in
    lock-step.
    """
    try:
        from easybci_cli.plugins import discover_plugins  # noqa: WPS433
        discover_plugins()
    except Exception as exc:
        _log.debug("web-search/status: discover_plugins failed: %s", exc)

    from easybci_agent.web_search_registry import (
        list_providers,
        get_active_search_provider,
        get_active_search_provider_strict,
        get_active_extract_provider,
        get_active_crawl_provider,
        _read_config_key,
    )

    explicit_search = (
        _read_config_key("web", "search_backend")
        or _read_config_key("web", "backend")
    )
    explicit_extract = (
        _read_config_key("web", "extract_backend")
        or _read_config_key("web", "backend")
    )

    providers_info = []
    for p in list_providers():
        try:
            available = bool(p.is_available())
        except Exception:
            available = False
        diag = None
        if not available:
            try:
                reason, hint = p.availability_diagnostic()
                diag = {"reason": reason, "fix_hint": hint}
            except Exception as exc:
                diag = {"reason": f"diagnostic failed: {exc}", "fix_hint": ""}
        try:
            providers_info.append({
                "name": p.name,
                "display_name": p.display_name,
                "registered": True,
                "supports_search": bool(p.supports_search()),
                "supports_extract": bool(p.supports_extract()),
                "supports_crawl": bool(p.supports_crawl()),
                "is_available": available,
                "configured_as_search": explicit_search == p.name,
                "configured_as_extract": explicit_extract == p.name,
                "diagnostic": diag,
            })
        except Exception as exc:
            _log.debug("provider %s metadata serialization failed: %s", p.name, exc)

    def _name_or_none(provider) -> Optional[str]:
        return provider.name if provider is not None else None

    try:
        active_search = _name_or_none(get_active_search_provider())
        active_search_strict = _name_or_none(get_active_search_provider_strict())
        active_extract = _name_or_none(get_active_extract_provider())
        active_crawl = _name_or_none(get_active_crawl_provider())
    except Exception as exc:
        _log.warning("web-search/status active-provider lookup failed: %s", exc)
        active_search = active_search_strict = active_extract = active_crawl = None

    return {
        "providers": providers_info,
        "active_search": active_search,
        "active_search_strict": active_search_strict,
        "active_extract": active_extract,
        "active_crawl": active_crawl,
    }


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, request: Request):
    from easybci_lib.state import SessionDB
    db = SessionDB()
    try:
        sid = db.resolve_session_id(session_id)
        if not sid:
            raise HTTPException(status_code=404, detail="Session not found")
        # Read-side self-heal: the WebUI /v1/runs path persists only to SQLite
        # (agent flush) + the agent's full JSON log — it never writes JSONL. If
        # a flush dropped rows, they survive in the JSON log but not in SQLite,
        # so they vanish on refresh. Backfill the missing tail from the log so
        # the whole conversation shows. Idempotent + fail-open.
        try:
            from easybci_lib.session_reconcile import reconcile_session_from_agent_log
            healed = reconcile_session_from_agent_log(db, sid)
            if healed:
                _log.info("session %s: backfilled %d dropped rows from agent log", sid, healed)
        except Exception:
            _log.debug("session reconcile skipped", exc_info=True)
        # Lineage-aware read: sessions split by compression form
        # a parent→child chain; stitch the whole chain so clicking the root
        # (the sidebar lists roots only) shows the FULL task, not just the
        # first half. Unsplit sessions return as-is.
        messages = db.get_messages_with_lineage(sid)
        # Cheap version stamp — message count + last timestamp + last role.
        # Strong enough to detect external mutations without scanning content.
        last_ts = 0
        last_role = ""
        if messages:
            last = messages[-1]
            last_ts = int(last.get("timestamp") or 0)
            last_role = str(last.get("role") or "")
        etag = f'W/"{len(messages)}-{last_ts}-{last_role}"'
        # Honor If-None-Match for cheap polling.
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return JSONResponse(
            {"session_id": sid, "messages": messages, "version": etag},
            headers={"ETag": etag},
        )
    finally:
        db.close()


_ARTIFACT_FIGURES_MAX = 24


def _resolve_session_work_dir(db, sid: str) -> Optional[str]:
    """Return the mini-repo work_dir for session ``sid`` or None.

    Strategy:
    1. sessions.work_dir column (set by GatewayRunner via finalize hook).
    2. For sessions recorded before (1) existed: a structured ``"work_dir"``
       field in one of this session's tool results. Free-text mentions (user
       prompts, assistant prose, directory listings) are ignored — they name
       paths the session merely talked about, not the one it produced.
    """
    try:
        wd = db.get_session_work_dir(sid)
    except Exception:
        wd = None
    if wd:
        p = Path(wd)
        if p.exists() and p.is_dir():
            return str(p)

    try:
        import re as _re
        messages = db.get_messages(sid)
    except Exception:
        return None
    pattern = _re.compile(r'"work_dir"\s*:\s*"([^"]+_preprocess_work_dir)/?"')
    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or not content:
            continue
        for m in pattern.finditer(content):
            cand_path = Path(m.group(1))
            if cand_path.is_absolute() and (cand_path / "plan").is_dir():
                return str(cand_path)
    return None


def _load_pipeline_record(work_dir: Path) -> Tuple[Optional[Dict[str, Any]], Optional[Path], Optional[str]]:
    """Locate and parse pipeline_record.json.

    Returns (record_dict_or_None, found_path_or_None, parse_error_or_None).
    Checks the contract location (``plan/pipeline_record.json``) first, then
    the legacy root location.
    """
    candidates = [
        work_dir / "plan" / "pipeline_record.json",
        work_dir / "pipeline_record.json",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f), candidate, None
        except (OSError, json.JSONDecodeError) as exc:
            return None, candidate, f"{type(exc).__name__}: {exc}"
    return None, None, None


@app.get("/api/sessions/{session_id}/artifacts")
async def get_session_artifacts(session_id: str, request: Request):
    """Aggregate mini-repo artifacts for a session.

    Never raises 500 — any failure is downgraded to ``available: false`` so
    the WebUI can render a graceful empty state. Contract-first reading:
    ``{work_dir}/plan/pipeline_record.json`` then ``{work_dir}/pipeline_record.json``.
    """
    from easybci_lib.state import SessionDB
    db = SessionDB()
    try:
        try:
            sid = db.resolve_session_id(session_id)
        except Exception as exc:
            _log.warning("artifacts: resolve_session_id failed for %s: %s", session_id, exc)
            return JSONResponse({"session_id": session_id, "available": False})
        if not sid:
            return JSONResponse({"session_id": session_id, "available": False})

        try:
            work_dir = _resolve_session_work_dir(db, sid)
        except Exception as exc:
            _log.warning("artifacts: work_dir resolution failed for %s: %s", sid, exc)
            work_dir = None

        if not work_dir:
            return JSONResponse({"session_id": sid, "available": False})

        wd = Path(work_dir)
        record, record_path, parse_error = _load_pipeline_record(wd)

        # ETag based on pipeline_record.json mtime+size, fall back to work_dir mtime
        try:
            if record_path is not None and record_path.exists():
                st = record_path.stat()
                etag_src = f"{record_path}:{int(st.st_mtime)}:{st.st_size}"
            else:
                st = wd.stat()
                etag_src = f"{wd}:{int(st.st_mtime)}:dir"
            import hashlib as _h
            etag = f'W/"{_h.md5(etag_src.encode()).hexdigest()[:16]}"'
        except Exception:
            etag = None

        if etag and request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})

        payload: Dict[str, Any] = {
            "session_id": sid,
            "work_dir": str(wd),
        }

        # output_dir is canonical: {work_dir}/preprocessed_output
        out_dir = wd / "preprocessed_output"
        if out_dir.exists() and out_dir.is_dir():
            payload["output_dir"] = str(out_dir)

        # Deletable artifact paths for the Workspace context menus.
        # pipeline_yaml_path points at the final pipeline source (code/pipeline.py
        # per the mini-repo contract); qc_dir_path at the whole QC_out directory.
        pipeline_py = _code_dir(wd) / "pipeline.py"
        if pipeline_py.exists():
            payload["pipeline_yaml_path"] = str(pipeline_py)
        qc_dir = out_dir / "QC_out"
        if qc_dir.exists() and qc_dir.is_dir():
            payload["qc_dir_path"] = str(qc_dir)

        if parse_error is not None:
            _log.warning(
                "artifacts: pipeline_record.json parse failed at %s: %s",
                record_path, parse_error,
            )
            payload["available"] = False
            payload["parse_error"] = parse_error
            return JSONResponse(
                payload, headers={"ETag": etag} if etag else {},
            )

        if record is None:
            # No record but work_dir exists — still surface what we know.
            payload["available"] = True
            payload["pipeline_record_path"] = None
            # Try to infer source_dir from inspect_data tool call results
            # (best-effort; missing is fine).
            return JSONResponse(
                payload, headers={"ETag": etag} if etag else {},
            )

        # Contract-compliant: record found
        payload["available"] = True
        payload["pipeline_record_path"] = str(record_path)

        # pipeline_yaml: pipeline_record may have a `pipeline` field as dict
        # (operators list) or a separate plan/config.yaml exists.
        pipeline_yaml = None
        plan_yaml_path = wd / "plan" / "config.yaml"
        if plan_yaml_path.exists():
            try:
                pipeline_yaml = plan_yaml_path.read_text(encoding="utf-8")
            except OSError as exc:
                _log.warning("artifacts: read config.yaml failed: %s", exc)
        if pipeline_yaml is None and isinstance(record.get("pipeline"), str):
            pipeline_yaml = record["pipeline"]
        if pipeline_yaml is not None:
            payload["pipeline_yaml"] = pipeline_yaml

        # Run summary for the Workspace card: copied as recorded, absent when
        # the record doesn't have them.
        for key in ("steps", "qc_grade", "elapsed_s", "status", "deliverables", "epoch_window"):
            if record.get(key) is not None:
                payload[key] = record[key]
        figures_dir = out_dir / "figures"
        if figures_dir.is_dir():
            figures = sorted(str(p) for p in figures_dir.rglob("*.png"))
            if figures:
                payload["figures"] = figures[:_ARTIFACT_FIGURES_MAX]
                payload["figure_count"] = len(figures)

        # qc
        qc = record.get("qc") or record.get("qc_result")
        if isinstance(qc, dict):
            qc_out: Dict[str, Any] = {}
            for k in ("snr", "artifact_ratio", "quality_score"):
                if k in qc:
                    qc_out[k] = qc[k]
            metrics = qc.get("metrics") if isinstance(qc.get("metrics"), dict) else None
            if metrics:
                for k in ("snr", "artifact_ratio", "quality_score"):
                    if k in metrics and k not in qc_out:
                        qc_out[k] = metrics[k]
            if qc_out:
                payload["qc"] = qc_out

        # evidence
        evidence = record.get("evidence")
        if isinstance(evidence, list):
            payload["evidence"] = evidence

        # Surface analysis_goal + web_evidence so the
        # Workspace's Pipeline tab can render the chip group without
        # re-parsing reasoning.md (single source of truth: pipeline_record).
        goal = record.get("analysis_goal")
        if isinstance(goal, str) and goal:
            payload["analysis_goal"] = goal
        else:
            # Best-effort fallback: read plan/goal.json (the side file
            # propose_pipeline writes before pipeline_record exists).
            goal_path = wd / "plan" / "goal.json"
            if goal_path.exists():
                try:
                    g_payload = json.loads(goal_path.read_text(encoding="utf-8"))
                    if isinstance(g_payload, dict) and isinstance(g_payload.get("analysis_goal"), str):
                        payload["analysis_goal"] = g_payload["analysis_goal"]
                except (OSError, json.JSONDecodeError) as exc:
                    _log.warning("artifacts: read goal.json failed: %s", exc)

        web_ev = record.get("web_evidence")
        if isinstance(web_ev, dict) and web_ev:
            payload["web_evidence"] = web_ev
        else:
            ev_path = wd / "plan" / "web_evidence.json"
            if ev_path.exists():
                try:
                    ev_payload = json.loads(ev_path.read_text(encoding="utf-8"))
                    if isinstance(ev_payload, dict):
                        payload["web_evidence"] = ev_payload
                except (OSError, json.JSONDecodeError) as exc:
                    _log.warning("artifacts: read web_evidence.json failed: %s", exc)

        # source_dir from input_ref.json (contract) or record fields
        source_dir = None
        input_ref_path = wd / "plan" / "input_ref.json"
        if input_ref_path.exists():
            try:
                with open(input_ref_path, "r", encoding="utf-8") as f:
                    iref = json.load(f)
                if isinstance(iref, dict):
                    src = iref.get("path") or iref.get("filename")
                    if src:
                        srcp = Path(src)
                        source_dir = str(srcp.parent) if srcp.suffix else str(srcp)
            except (OSError, json.JSONDecodeError) as exc:
                _log.warning("artifacts: read input_ref.json failed: %s", exc)
        if source_dir is None:
            for key in ("data_path", "input_path", "source_dir"):
                v = record.get(key)
                if isinstance(v, str) and v:
                    srcp = Path(v)
                    source_dir = str(srcp.parent) if srcp.suffix else v
                    break
        if source_dir:
            payload["source_dir"] = source_dir

        # layout_repair summary — populated by finalize_work_dir; helps
        # the WebUI surface drift + repair provenance without re-scanning.
        layout_repair = record.get("layout_repair")
        if isinstance(layout_repair, dict):
            summary = dict(layout_repair)
            repair_report_path = wd / "plan" / "repair_report.json"
            if repair_report_path.is_file():
                summary["report_available"] = True
                summary["report_path"] = str(repair_report_path)
            payload["layout_repair"] = summary

        return JSONResponse(payload, headers={"ETag": etag} if etag else {})
    except Exception as exc:
        # Last-resort safety net: never 500.
        _log.warning("artifacts: unexpected failure for %s: %s", session_id, exc, exc_info=True)
        return JSONResponse({"session_id": session_id, "available": False})
    finally:
        try:
            db.close()
        except Exception:
            pass


@app.get("/api/sessions/{session_id}/version")
async def get_session_version(session_id: str, request: Request, response: Response):
    """Cheap polling endpoint — returns just the version stamp without payload.

    Supports conditional requests: the version doubles as a weak ETag, so a
    client that sends ``If-None-Match`` with an unchanged version gets a bare
    304 (no body), letting idle polling stay near-free (B7).
    """
    from easybci_lib.state import SessionDB
    db = SessionDB()
    try:
        sid = db.resolve_session_id(session_id)
        if not sid:
            raise HTTPException(status_code=404, detail="Session not found")
        # Same lineage-stitched read as /messages so both endpoints compute an
        # identical stamp; otherwise a compression-split session never matches
        # and the client reports a phantom external update.
        messages = db.get_messages_with_lineage(sid)
        last_ts = 0
        last_role = ""
        if messages:
            last = messages[-1]
            last_ts = int(last.get("timestamp") or 0)
            last_role = str(last.get("role") or "")
        version = f'W/"{len(messages)}-{last_ts}-{last_role}"'

        # Conditional GET: unchanged → 304 with no payload.
        if request.headers.get("if-none-match") == version:
            return Response(status_code=304, headers={"ETag": version})

        response.headers["ETag"] = version
        return {
            "session_id": sid,
            "version": version,
            "message_count": len(messages),
            "last_timestamp": last_ts,
        }
    finally:
        db.close()


@app.patch("/api/sessions/{session_id}")
async def rename_session_endpoint(session_id: str, body: SessionRename):
    """Rename a session. Empty/whitespace title clears it back to untitled."""
    from easybci_lib.state import SessionDB
    db = SessionDB()
    try:
        sid = db.resolve_session_id(session_id)
        if not sid:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            ok = db.set_session_title(sid, body.title, source='manual')
        except ValueError as exc:
            # Title too long, invalid chars, or already in use by another session.
            raise HTTPException(status_code=409, detail=str(exc))
        if not ok:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"ok": True, "id": sid, "title": db.get_session_title(sid)}
    finally:
        db.close()


@app.delete("/api/sessions/{session_id}")
async def delete_session_endpoint(session_id: str):
    from easybci_lib.state import SessionDB
    db = SessionDB()
    try:
        # Resolve aliases/short ids first, consistent with the detail/messages/
        # version/rename routes — otherwise a non-canonical id that loads fine
        # elsewhere 404s only on delete (P2-2).
        sid = db.resolve_session_id(session_id)
        if not sid:
            raise HTTPException(status_code=404, detail="Session not found")
        if not db.delete_session(sid):
            raise HTTPException(status_code=404, detail="Session not found")
        # Suggest where the client should navigate next: the most recent
        # remaining session, or null when none are left. Lets the frontend
        # clear a now-dangling activeSessionId without a follow-up round-trip
        # (B5).
        next_id = None
        try:
            remaining = db.list_sessions_rich(limit=1, offset=0)
            if remaining:
                next_id = remaining[0].get("id")
        except Exception:
            next_id = None
        return {"ok": True, "next_id": next_id}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# File system endpoints (workspace file browser)
# ---------------------------------------------------------------------------


def _allowed_file_roots() -> List[Path]:
    """Resolved directory roots the file endpoints are permitted to read (B2).

    The dashboard is local-single-user, but exposing ``/api/files/serve`` for
    *any* absolute path lets a stray (or malicious-page) request read e.g.
    ``/etc/passwd``. We constrain reads to directories the researcher actually
    works in:

      - the process working directory (where ``easybci web`` was launched),
      - the user's home directory (data + ``*_preprocess_work_dir`` artifacts),
      - the EasyBCI home (sessions, logs, caches),
      - the system temp dir (sandbox scratch / exported mini-repos),
      - any extra roots in ``EASYBCI_FILE_ROOTS`` (os.pathsep-separated).

    Symlinks are resolved before comparison so ``..`` / link escapes can't
    smuggle a path outside the whitelist.
    """
    import tempfile

    roots: List[Path] = []
    candidates = [
        Path.cwd(),
        Path.home(),
        get_easybci_home(),
        Path(tempfile.gettempdir()),
    ]
    extra = os.environ.get("EASYBCI_FILE_ROOTS", "")
    if extra:
        candidates.extend(Path(p) for p in extra.split(os.pathsep) if p.strip())

    seen: set = set()
    for cand in candidates:
        try:
            r = cand.resolve()
        except (OSError, RuntimeError):
            continue
        key = str(r)
        if key not in seen:
            seen.add(key)
            roots.append(r)
    return roots


def _resolve_within_roots(path: str) -> Path:
    """Resolve *path* and enforce the file-root whitelist, else raise 403 (B2)."""
    try:
        resolved = Path(path).resolve()
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid path")
    for root in _allowed_file_roots():
        if resolved == root or root in resolved.parents:
            return resolved
    raise HTTPException(status_code=403, detail="Path is outside the allowed workspace roots")


@app.get("/api/files/tree")
async def list_file_tree(path: str, max_depth: int = 2):
    """List directory contents as a tree structure for the workspace panel."""
    import stat

    resolved = _resolve_within_roots(path)
    if not resolved.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")

    max_entries = 200
    # Aggregate truncation signals so the UI can tell the user the listing is
    # incomplete instead of silently showing a partial tree (B10).
    trunc = {"count": 0, "depth": False}

    def _scan(dir_path: Path, depth: int) -> list:
        if depth > max_depth:
            return []
        entries = []
        try:
            items = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            return []
        # Filter hidden entries BEFORE applying the cap so dotfiles don't eat
        # into the visible-entry budget.
        visible = [it for it in items if not it.name.startswith(".")]
        dropped = len(visible) - max_entries
        if dropped > 0:
            trunc["count"] += dropped
        for item in visible[:max_entries]:
            try:
                st = item.stat()
            except OSError:
                continue
            node: dict = {
                "name": item.name,
                "path": str(item),
                "type": "folder" if stat.S_ISDIR(st.st_mode) else "file",
            }
            if node["type"] == "file":
                node["size"] = st.st_size
            elif item.is_symlink():
                # A symlinked directory: list it as a leaf folder but do NOT
                # recurse. Following it would re-traverse looped/ancestor or
                # foreign trees and emit phantom nested paths (e.g.
                # .../c/loop/a/b/c) that then 403 on serve/read (round-2 LOW).
                node["symlink"] = True
            elif depth < max_depth:
                node["children"] = _scan(item, depth + 1)
            elif node["type"] == "folder":
                # At the depth limit: don't recurse, but flag that this folder
                # may have unshown contents so the UI can offer "load deeper".
                try:
                    has_kids = any(True for _ in item.iterdir())
                except OSError:
                    has_kids = False
                if has_kids:
                    node["depth_limited"] = True
                    trunc["depth"] = True
            entries.append(node)
        return entries

    files = _scan(resolved, 0)
    return {
        "files": files,
        "path": str(resolved),
        "max_depth": max_depth,
        "truncated_at_count": trunc["count"] if trunc["count"] > 0 else 0,
        "truncated_at_depth": trunc["depth"],
    }


@app.get("/api/files/read")
async def read_file_content(path: str):
    """Read file content for preview (text files < 100KB only)."""
    resolved = _resolve_within_roots(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    size = resolved.stat().st_size
    text_extensions = {
        ".py", ".yaml", ".yml", ".json", ".md", ".txt", ".log",
        ".csv", ".tsv", ".toml", ".cfg", ".ini", ".sh", ".bash",
    }
    is_text = resolved.suffix.lower() in text_extensions

    if not is_text or size > 100 * 1024:
        return {
            "path": str(resolved),
            "size": size,
            "is_text": False,
            "content": None,
        }

    try:
        content = resolved.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return {
            "path": str(resolved),
            "size": size,
            "is_text": False,
            "content": None,
        }

    truncated = len(content) > 50000
    if truncated:
        content = content[:50000]

    return {
        "path": str(resolved),
        "size": size,
        "is_text": True,
        "content": content,
        "truncated": truncated,
    }


@app.get("/api/files/serve")
async def serve_file(path: str):
    """Serve a file directly (for images and binary preview). Max 10MB."""
    resolved = _resolve_within_roots(path)
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    size = resolved.stat().st_size
    if size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (>10MB)")

    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
        ".webp": "image/webp",
        ".pdf": "application/pdf",
    }
    suffix = resolved.suffix.lower()
    media_type = media_types.get(suffix, "application/octet-stream")

    return FileResponse(str(resolved), media_type=media_type)


# ---------------------------------------------------------------------------
# Workspace mutation: DELETE /api/files
# ---------------------------------------------------------------------------

# G1: deletes are only allowed *inside* a ``*_preprocess_work_dir/`` and never
# inside a session's source-data side. The source-data guard
# (``agent/source_data_guard.py``) keeps writes out at the agent layer; this
# HTTP gate enforces the same intent at the dashboard boundary.
_WORKDIR_MARKER = "_preprocess_work_dir"
_MAX_DELETE_DEPTH = 8
_CONFIRM_FILE_THRESHOLD = 100
_CONFIRM_BYTE_THRESHOLD = 100 * 1024 * 1024


def _ensure_inside_work_dir(resolved: Path) -> Path:
    """Walk up *resolved* until we find a ``*_preprocess_work_dir`` ancestor.

    Returns the work_dir root. Raises 403 if no such ancestor exists, and 403
    if *resolved* IS the work_dir root itself (don't let one DELETE wipe the
    whole mini-repo).
    """
    work_root: Optional[Path] = None
    for ancestor in (resolved, *resolved.parents):
        if ancestor.name.endswith(_WORKDIR_MARKER):
            work_root = ancestor
            break
    if work_root is None:
        raise HTTPException(
            status_code=403,
            detail="Refusing to delete: path is outside any *_preprocess_work_dir/",
        )
    if resolved == work_root:
        raise HTTPException(
            status_code=403,
            detail="Refusing to delete the mini-repo root itself",
        )
    return work_root


def _ensure_not_source_side(resolved: Path, work_root: Path) -> None:
    """Reject deletes that target the source-data half of the mini-repo.

    Inside ``*_preprocess_work_dir/`` we consider everything OUTSIDE
    ``preprocessed_output/``, ``code/``, ``plan/``, ``middle_process/``,
    ``logs/`` and the top-level record files (``pipeline_record.json``,
    ``README.md``) as potentially source-derived; deletes there are forbidden.
    """
    writable_subdirs = {
        "preprocessed_output",
        "code",
        "plan",
        "middle_process",
        "logs",
    }
    writable_files = {"pipeline_record.json", "README.md"}

    try:
        rel = resolved.relative_to(work_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path escaped the work_dir")

    parts = rel.parts
    if not parts:  # already guarded by _ensure_inside_work_dir
        raise HTTPException(status_code=403, detail="Refusing to delete work_dir root")

    head = parts[0]
    if head in writable_subdirs:
        return
    if len(parts) == 1 and head in writable_files:
        return
    raise HTTPException(
        status_code=403,
        detail=(
            "Refusing to delete: source-side or unknown top-level entry "
            f"'{head}' — only {sorted(writable_subdirs)} and "
            f"{sorted(writable_files)} are deletable."
        ),
    )


def _dry_run_count(resolved: Path) -> Dict[str, int]:
    """Count files + bytes recursively. Also enforces depth ≤ _MAX_DELETE_DEPTH."""
    if resolved.is_file():
        try:
            return {"files": 1, "bytes": resolved.stat().st_size}
        except OSError:
            return {"files": 1, "bytes": 0}

    files = 0
    total_bytes = 0
    base_depth = len(resolved.parts)
    for root, dirs, names in os.walk(resolved, followlinks=False):
        rp = Path(root)
        depth = len(rp.parts) - base_depth
        if depth > _MAX_DELETE_DEPTH:
            raise HTTPException(
                status_code=413,
                detail=f"Refusing to delete: tree depth > {_MAX_DELETE_DEPTH}",
            )
        for name in names:
            files += 1
            try:
                total_bytes += (rp / name).stat().st_size
            except OSError:
                pass
    return {"files": files, "bytes": total_bytes}


@app.delete("/api/files")
async def delete_file_or_dir(path: str, confirm: bool = False):
    """Delete a file or directory inside a mini-repo work_dir.

    Safety layers:
      1. Path must resolve inside one of the dashboard's allowed roots.
      2. Path must sit inside a ``*_preprocess_work_dir/`` (never the root).
      3. Path must be on the writable / derived side (preprocessed_output,
         code, plan, middle_process, logs, or known record files).
      4. Recursive depth ≤ 8; large deletes (> 100 files OR > 100 MB) require
         ``?confirm=true``.
    """
    import shutil

    resolved = _resolve_within_roots(path)
    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Not found")

    work_root = _ensure_inside_work_dir(resolved)
    _ensure_not_source_side(resolved, work_root)
    stat_summary = _dry_run_count(resolved)

    if not confirm and (
        stat_summary["files"] > _CONFIRM_FILE_THRESHOLD
        or stat_summary["bytes"] > _CONFIRM_BYTE_THRESHOLD
    ):
        # 409 Conflict carries the dry-run counts so the frontend can render an
        # accurate "you're about to delete N files (M MB), continue?" dialog.
        raise HTTPException(
            status_code=409,
            detail={
                "need_confirm": True,
                "files": stat_summary["files"],
                "bytes": stat_summary["bytes"],
                "threshold_files": _CONFIRM_FILE_THRESHOLD,
                "threshold_bytes": _CONFIRM_BYTE_THRESHOLD,
            },
        )

    try:
        if resolved.is_dir():
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Delete failed: {exc}")

    return {
        "ok": True,
        "path": str(resolved),
        "files_deleted": stat_summary["files"],
        "bytes_deleted": stat_summary["bytes"],
    }


@app.get("/api/tools/toolsets")
async def get_toolsets():
    from easybci_cli.tools_config import (
        _get_effective_configurable_toolsets,
        _get_platform_tools,
        _toolset_has_keys,
    )
    from easybci_lib.toolsets import resolve_toolset

    config = load_config()
    enabled_toolsets = _get_platform_tools(
        config,
        "cli",
        include_default_mcp_servers=False,
    )
    result = []
    for name, label, desc in _get_effective_configurable_toolsets():
        try:
            tools = sorted(set(resolve_toolset(name)))
        except Exception:
            tools = []
        is_enabled = name in enabled_toolsets
        result.append({
            "name": name, "label": label, "description": desc,
            "enabled": is_enabled,
            "available": is_enabled,
            "configured": _toolset_has_keys(name, config),
            "tools": tools,
        })
    return result


def _normalise_prefix(raw: Optional[str]) -> str:
    """Normalise an X-Forwarded-Prefix header value.

    Returns a string like ``"/easybci"`` (no trailing slash) or ``""`` when
    no prefix is set / the header is malformed. We deliberately reject
    anything containing ``..`` or non-printable bytes so a hostile proxy
    can't inject HTML via the prefix.
    """
    if not raw:
        return ""
    p = raw.strip()
    if not p:
        return ""
    if not p.startswith("/"):
        p = "/" + p
    p = p.rstrip("/")
    if "//" in p or ".." in p or any(c in p for c in ('"', "'", "<", ">", " ", "\n", "\r", "\t")):
        return ""
    if len(p) > 64:
        return ""
    return p


def mount_spa(application: FastAPI):
    """Mount the built SPA. Falls back to index.html for client-side routing.

    The session token is injected into index.html via a ``<script>`` tag so
    the SPA can authenticate against protected API endpoints without a
    separate (unauthenticated) token-dispensing endpoint.

    When served behind a path-prefix reverse proxy (e.g.
    ``mission-control.tilos.com/easybci/*`` -> local Caddy -> :9119), the
    proxy injects ``X-Forwarded-Prefix: /easybci`` on every request. We
    rewrite the served ``index.html`` so absolute asset URLs (``/assets/...``)
    and the SPA's runtime ``__EASYBCI_BASE_PATH__`` honour that prefix
    without rebuilding the bundle.
    """
    if not WEB_DIST.exists():
        @application.get("/{full_path:path}")
        async def no_frontend(full_path: str):
            return JSONResponse(
                {"error": "Frontend not built. Run: cd web && npm run build"},
                status_code=404,
            )
        return

    _index_path = WEB_DIST / "index.html"

    def _serve_index(prefix: str = ""):
        """Return index.html with the session token + base-path injected.

        ``prefix`` is the normalised ``X-Forwarded-Prefix`` (e.g. ``/easybci``)
        or empty string when served at root.
        """
        html = _index_path.read_text()
        chat_js = "true" if _DASHBOARD_EMBEDDED_CHAT_ENABLED else "false"
        token_script = (
            f'<script>window.__EASYBCI_SESSION_TOKEN__="{_SESSION_TOKEN}";'
            f"window.__EASYBCI_DASHBOARD_EMBEDDED_CHAT__={chat_js};"
            f'window.__EASYBCI_BASE_PATH__="{prefix}";</script>'
        )
        if prefix:
            # Rewrite absolute asset URLs baked into the Vite build so the
            # browser fetches them through the same proxy prefix.
            html = html.replace('href="/assets/', f'href="{prefix}/assets/')
            html = html.replace('src="/assets/', f'src="{prefix}/assets/')
            html = html.replace('href="/favicon.ico"', f'href="{prefix}/favicon.ico"')
            html = html.replace('href="/fonts/', f'href="{prefix}/fonts/')
            html = html.replace('href="/ds-assets/', f'href="{prefix}/ds-assets/')
            html = html.replace('src="/ds-assets/', f'src="{prefix}/ds-assets/')
        html = html.replace("</head>", f"{token_script}</head>", 1)
        return HTMLResponse(
            html,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    # When served behind a path-prefix proxy, the built CSS contains
    # absolute ``url(/fonts/...)`` and ``url(/ds-assets/...)`` references.
    # Browsers resolve those against the document origin, which means
    # under ``/easybci`` they'd hit ``mission-control.tilos.com/fonts/...``
    # (the MC Pages app), not the EasyBCI backend. Intercept CSS asset
    # requests BEFORE the StaticFiles mount and rewrite the absolute paths
    # when a prefix is in play.
    @application.get("/assets/{filename}.css")
    async def serve_css(filename: str, request: Request):
        css_path = WEB_DIST / "assets" / f"{filename}.css"
        if not css_path.is_file() or not css_path.resolve().is_relative_to(
            WEB_DIST.resolve()
        ):
            return JSONResponse({"error": "not found"}, status_code=404)
        prefix = _normalise_prefix(request.headers.get("x-forwarded-prefix"))
        css = css_path.read_text()
        if prefix:
            for asset_dir in ("/fonts/", "/fonts-terminal/", "/ds-assets/", "/assets/"):
                css = css.replace(f"url({asset_dir}", f"url({prefix}{asset_dir}")
                css = css.replace(f"url(\"{asset_dir}", f"url(\"{prefix}{asset_dir}")
                css = css.replace(f"url('{asset_dir}", f"url('{prefix}{asset_dir}")
        return Response(content=css, media_type="text/css")

    application.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @application.get("/{full_path:path}")
    async def serve_spa(full_path: str, request: Request):
        prefix = _normalise_prefix(request.headers.get("x-forwarded-prefix"))
        file_path = WEB_DIST / full_path
        # Prevent path traversal via url-encoded sequences (%2e%2e/)
        if (
            full_path
            and file_path.resolve().is_relative_to(WEB_DIST.resolve())
            and file_path.exists()
            and file_path.is_file()
        ):
            return FileResponse(file_path)
        return _serve_index(prefix)


class ThemeSetBody(BaseModel):
    name: str


@app.put("/api/dashboard/theme")
async def set_dashboard_theme(body: ThemeSetBody):
    """Set the active dashboard theme (persists to config.yaml)."""
    config = load_config()
    if "dashboard" not in config:
        config["dashboard"] = {}
    config["dashboard"]["theme"] = body.name
    save_config(config)
    return {"ok": True, "theme": body.name}


# ── /v1/* reverse-proxy → Gateway ──────────────────────────────────────────
# The built SPA fetches Gateway endpoints with relative URLs like `/v1/runs`,
# `/v1/chat/completions`. In dev mode Vite proxies them to :8642; in
# production the SPA is served by this Dashboard, so we have to proxy ourselves
# or the browser hits :9119/v1/* and gets a 404.
#
# Auth: once API_SERVER_KEY is set the Gateway refuses every /v1 call without a
# matching Authorization header, and the SPA cannot supply it — the bundle reads
# `import.meta.env.VITE_API_SERVER_KEY` at BUILD time, so the shipped web_dist
# carries an empty value and a runtime .env change never reaches the browser.
# The proxy therefore attaches the key server-side; the browser never holds it.
def _gateway_auth_headers() -> dict:
    """Authorization header for the local Gateway, or {} when no key is set."""
    from easybci_cli.config import load_env

    key = (os.environ.get("API_SERVER_KEY") or "").strip()
    if not key:
        key = (load_env().get("API_SERVER_KEY") or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _gateway_proxy_headers(incoming) -> dict:
    """Forward a browser's headers, rewriting auth when this Gateway has a key.

    With a key configured the incoming Authorization is replaced: the proxy
    decides which credential its own Gateway is addressed with, so a stale
    build-time key (or an invented one) cannot reach the server. Without one,
    a caller-supplied Authorization is passed through untouched — that is the
    pre-existing behaviour, and the only way a client can talk to a Gateway
    that expects a credential the proxy doesn't know about.
    """
    headers = {
        k: v for k, v in incoming.items()
        if k.lower() not in ("host", "content-length", "transfer-encoding")
    }
    own_auth = _gateway_auth_headers()
    if own_auth:
        headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
        headers.update(own_auth)
    return headers


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def _proxy_gateway_v1(path: str, request: Request):
    import httpx
    from starlette.requests import ClientDisconnect

    _gw_port = int(os.environ.get("EASYBCI_GATEWAY_PORT", "8642"))
    _gw_host = os.environ.get("EASYBCI_GATEWAY_HOST", "127.0.0.1")
    target = f"http://{_gw_host}:{_gw_port}/v1/{path}"
    if request.url.query:
        target = f"{target}?{request.url.query}"
    try:
        body = await request.body()
    except (ClientDisconnect, asyncio.CancelledError):
        return Response(status_code=499)

    headers = _gateway_proxy_headers(request.headers)
    accept = (request.headers.get("accept") or "").lower()
    if "text/event-stream" in accept:
        from fastapi.responses import StreamingResponse

        # Probe/open upstream stream before committing 200 so a down gateway
        # returns a clean 502 instead of raising mid-stream into uvicorn logs.
        client = httpx.AsyncClient(timeout=None, trust_env=False)
        try:
            stream_cm = client.stream(request.method, target, content=body, headers=headers)
            upstream = await stream_cm.__aenter__()
        except httpx.TimeoutException:
            await client.aclose()
            return JSONResponse({"detail": "Gateway timeout"}, status_code=504)
        except httpx.RequestError as exc:
            await client.aclose()
            _log.debug("Gateway SSE connect failed (%s): %s", target, exc)
            return JSONResponse({"detail": "Gateway unavailable"}, status_code=502)
        except (ClientDisconnect, asyncio.CancelledError):
            await client.aclose()
            return Response(status_code=499)

        if upstream.status_code >= 400:
            try:
                err_body = await upstream.aread()
                ctype = upstream.headers.get("content-type")
                status_code = upstream.status_code
            finally:
                await stream_cm.__aexit__(None, None, None)
                await client.aclose()
            return Response(content=err_body, status_code=status_code, media_type=ctype)

        async def _sse():
            try:
                async for chunk in upstream.aiter_raw():
                    if await request.is_disconnected():
                        break
                    yield chunk
            except (ClientDisconnect, asyncio.CancelledError, httpx.HTTPError, OSError):
                # Normal when browser tab closes or gateway restarts.
                return
            finally:
                try:
                    await stream_cm.__aexit__(None, None, None)
                except Exception:
                    pass
                try:
                    await client.aclose()
                except Exception:
                    pass

        return StreamingResponse(
            _sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            r = await client.request(request.method, target, content=body, headers=headers)
    except httpx.TimeoutException:
        return JSONResponse({"detail": "Gateway timeout"}, status_code=504)
    except httpx.RequestError as exc:
        _log.debug("Gateway proxy request failed (%s): %s", target, exc)
        return JSONResponse({"detail": "Gateway unavailable"}, status_code=502)
    except (ClientDisconnect, asyncio.CancelledError):
        return Response(status_code=499)

    resp_headers = {
        k: v for k, v in r.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")
    }
    return Response(
        content=r.content,
        status_code=r.status_code,
        headers=resp_headers,
        media_type=r.headers.get("content-type"),
    )


mount_spa(app)


def start_server(
    host: str = "127.0.0.1",
    port: int = 9119,
    open_browser: bool = True,
    allow_public: bool = False,
    *,
    embedded_chat: bool = False,
):
    """Start the web UI server."""
    import uvicorn

    global _DASHBOARD_EMBEDDED_CHAT_ENABLED
    _DASHBOARD_EMBEDDED_CHAT_ENABLED = embedded_chat

    _LOCALHOST = ("127.0.0.1", "localhost", "::1")
    if host not in _LOCALHOST and not allow_public:
        raise SystemExit(
            f"Refusing to bind to {host} — the dashboard exposes API keys "
            f"and config without robust authentication.\n"
            f"Use --insecure to override (NOT recommended on untrusted networks)."
        )
    if host not in _LOCALHOST:
        _log.warning(
            "Binding to %s with --insecure — the dashboard has no robust "
            "authentication. Only use on trusted networks.", host,
        )

    # Record the bound host so host_header_middleware can validate incoming
    # Host headers against it. Defends against DNS rebinding (GHSA-ppp5-vxwm-4cf7).
    # bound_port is also stashed so /api/pty can build the back-WS URL the
    # PTY child uses to publish events to the dashboard sidebar.
    app.state.bound_host = host
    app.state.bound_port = port

    if open_browser:
        import webbrowser

        # On headless Linux (no DISPLAY or WAYLAND_DISPLAY) some registered
        # browsers are TUI programs (links, lynx, www-browser) that try to
        # take over the terminal.  That can send SIGHUP to the server process
        # and cause an immediate exit even though uvicorn bound successfully.
        # Skip the auto-open attempt on headless systems and let the user
        # open the URL manually.  macOS and Windows are always considered
        # display-capable.
        _has_display = (
            sys.platform != "linux"
            or bool(os.environ.get("DISPLAY"))
            or bool(os.environ.get("WAYLAND_DISPLAY"))
        )

        if _has_display:
            def _open():
                try:
                    time.sleep(1.0)
                    url = f"http://{host}:{port}"
                    if sys.platform == "linux":
                        import shutil as _shutil
                        import subprocess as _sp
                        xdg = _shutil.which("xdg-open")
                        if xdg:
                            # Detach stdout/stderr so browser GTK/Chromium/DBus
                            # messages on open/close never pollute the terminal.
                            _sp.Popen(
                                [xdg, url],
                                stdin=_sp.DEVNULL,
                                stdout=_sp.DEVNULL,
                                stderr=_sp.DEVNULL,
                                start_new_session=True,
                            )
                            return
                    webbrowser.open(url)
                except Exception:
                    pass

            threading.Thread(target=_open, daemon=True).start()
        else:
            _log.debug(
                "Skipping browser-open: no DISPLAY or WAYLAND_DISPLAY detected "
                "(headless Linux). Pass --no-open to suppress this detection."
            )

    print(f"  EasyBCI Web UI → http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
