"""
Gateway runner — hosts the local HTTP/SSE API server (WebUI & TUI backend).

This module provides:
- start_gateway(): Start the configured API server adapter and manage PID/locks/signals
- GatewayRunner: Manages adapter lifecycle and exposes runtime config loaders
  used by services.gateway.platforms.api_server.

Usage:
    python -m services.gateway.run
"""

import asyncio
import atexit
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from easybci_cli.config import cfg_get

_PLATFORM_CONNECT_TIMEOUT_SECS_DEFAULT = 30.0
_ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT = 5.0


# ---------------------------------------------------------------------------
# SSL certificate auto-detection for NixOS and other non-standard systems.
# Must run BEFORE any HTTP library (aiohttp, etc.) is imported.
# ---------------------------------------------------------------------------
def _ensure_ssl_certs() -> None:
    """Set SSL_CERT_FILE if the system doesn't expose CA certs to Python."""
    if "SSL_CERT_FILE" in os.environ:
        return

    import ssl

    paths = ssl.get_default_verify_paths()
    for candidate in (paths.cafile, paths.openssl_cafile):
        if candidate and os.path.exists(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            return

    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
        return
    except ImportError:
        pass

    for candidate in (
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/etc/ssl/ca-bundle.pem",
        "/etc/ssl/cert.pem",
        "/etc/pki/tls/cert.pem",
        "/usr/local/etc/openssl@1.1/cert.pem",
        "/opt/homebrew/etc/openssl@1.1/cert.pem",
    ):
        if os.path.exists(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            return


# Mark this process as a gateway so config helpers preserve TERMINAL_CWD.
os.environ["_EASYBCI_GATEWAY"] = "1"

_ensure_ssl_certs()

sys.path.insert(0, str(Path(__file__).parent.parent))

from easybci_lib.constants import get_easybci_home  # noqa: E402

_easybci_home = get_easybci_home()

try:
    from dotenv import load_dotenv  # noqa: F401, E402 — backward-compat for tests
except ImportError:
    load_dotenv = None  # type: ignore[assignment]
from easybci_cli.env_loader import load_easybci_dotenv  # noqa: E402

_env_path = _easybci_home / ".env"
load_easybci_dotenv(
    easybci_home=_easybci_home,
    project_env=Path(__file__).resolve().parents[1] / ".env",
)


# Bridge config.yaml values into the environment so os.getenv() picks them up.
# config.yaml is authoritative for terminal and agent budget settings.
_config_path = _easybci_home / "config.yaml"
if _config_path.exists():
    try:
        import yaml as _yaml

        with open(_config_path, encoding="utf-8") as _f:
            _cfg = _yaml.safe_load(_f) or {}
        from easybci_cli.config import _expand_env_vars

        _cfg = _expand_env_vars(_cfg)
        for _key, _val in _cfg.items():
            if isinstance(_val, (str, int, float, bool)) and _key not in os.environ:
                os.environ[_key] = str(_val)

        _terminal_cfg = _cfg.get("terminal", {})
        if _terminal_cfg and isinstance(_terminal_cfg, dict):
            _terminal_env_map = {
                "backend": "TERMINAL_ENV",
                "cwd": "TERMINAL_CWD",
                "timeout": "TERMINAL_TIMEOUT",
                "lifetime_seconds": "TERMINAL_LIFETIME_SECONDS",
                "docker_image": "TERMINAL_DOCKER_IMAGE",
                "docker_forward_env": "TERMINAL_DOCKER_FORWARD_ENV",
                "container_cpu": "TERMINAL_CONTAINER_CPU",
                "container_memory": "TERMINAL_CONTAINER_MEMORY",
                "container_disk": "TERMINAL_CONTAINER_DISK",
                "container_persistent": "TERMINAL_CONTAINER_PERSISTENT",
                "docker_volumes": "TERMINAL_DOCKER_VOLUMES",
                "docker_env": "TERMINAL_DOCKER_ENV",
                "docker_mount_cwd_to_workspace": "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE",
                "docker_run_as_host_user": "TERMINAL_DOCKER_RUN_AS_HOST_USER",
                "sandbox_dir": "TERMINAL_SANDBOX_DIR",
                "persistent_shell": "TERMINAL_PERSISTENT_SHELL",
            }
            for _cfg_key, _env_var in _terminal_env_map.items():
                if _cfg_key in _terminal_cfg:
                    _val = _terminal_cfg[_cfg_key]
                    if _cfg_key == "cwd" and str(_val) in {".", "auto", "cwd"}:
                        continue
                    if _cfg_key == "cwd" and isinstance(_val, str):
                        _val = os.path.expanduser(_val)
                    if isinstance(_val, (list, dict)):
                        os.environ[_env_var] = json.dumps(_val)
                    else:
                        os.environ[_env_var] = str(_val)

        _auxiliary_cfg = _cfg.get("auxiliary", {})
        if _auxiliary_cfg and isinstance(_auxiliary_cfg, dict):
            _aux_task_env = {
                "vision": {
                    "provider": "AUXILIARY_VISION_PROVIDER",
                    "model": "AUXILIARY_VISION_MODEL",
                    "base_url": "AUXILIARY_VISION_BASE_URL",
                    "api_key": "AUXILIARY_VISION_API_KEY",
                },
                "web_extract": {
                    "provider": "AUXILIARY_WEB_EXTRACT_PROVIDER",
                    "model": "AUXILIARY_WEB_EXTRACT_MODEL",
                    "base_url": "AUXILIARY_WEB_EXTRACT_BASE_URL",
                    "api_key": "AUXILIARY_WEB_EXTRACT_API_KEY",
                },
                "approval": {
                    "provider": "AUXILIARY_APPROVAL_PROVIDER",
                    "model": "AUXILIARY_APPROVAL_MODEL",
                    "base_url": "AUXILIARY_APPROVAL_BASE_URL",
                    "api_key": "AUXILIARY_APPROVAL_API_KEY",
                },
            }
            for _task_key, _env_map in _aux_task_env.items():
                _task_cfg = _auxiliary_cfg.get(_task_key, {})
                if not isinstance(_task_cfg, dict):
                    continue
                _prov = str(_task_cfg.get("provider", "")).strip()
                _model = str(_task_cfg.get("model", "")).strip()
                _base_url = str(_task_cfg.get("base_url", "")).strip()
                _api_key = str(_task_cfg.get("api_key", "")).strip()
                if _prov and _prov != "auto":
                    os.environ[_env_map["provider"]] = _prov
                if _model:
                    os.environ[_env_map["model"]] = _model
                if _base_url:
                    os.environ[_env_map["base_url"]] = _base_url
                if _api_key:
                    os.environ[_env_map["api_key"]] = _api_key

        _agent_cfg = _cfg.get("agent", {})
        if _agent_cfg and isinstance(_agent_cfg, dict):
            if "max_turns" in _agent_cfg:
                os.environ["EASYBCI_MAX_ITERATIONS"] = str(_agent_cfg["max_turns"])
            if "gateway_timeout" in _agent_cfg:
                os.environ["EASYBCI_AGENT_TIMEOUT"] = str(_agent_cfg["gateway_timeout"])
            if "gateway_timeout_warning" in _agent_cfg:
                os.environ["EASYBCI_AGENT_TIMEOUT_WARNING"] = str(
                    _agent_cfg["gateway_timeout_warning"]
                )
            if "gateway_notify_interval" in _agent_cfg:
                os.environ["EASYBCI_AGENT_NOTIFY_INTERVAL"] = str(
                    _agent_cfg["gateway_notify_interval"]
                )
            if "restart_drain_timeout" in _agent_cfg:
                os.environ["EASYBCI_RESTART_DRAIN_TIMEOUT"] = str(
                    _agent_cfg["restart_drain_timeout"]
                )

        _tz_cfg = _cfg.get("timezone", "")
        if _tz_cfg and isinstance(_tz_cfg, str):
            os.environ["EASYBCI_TIMEZONE"] = _tz_cfg.strip()

        _security_cfg = _cfg.get("security", {})
        if isinstance(_security_cfg, dict):
            _redact = _security_cfg.get("redact_secrets")
            if _redact is not None:
                os.environ["EASYBCI_REDACT_SECRETS"] = str(_redact).lower()
    except Exception as _bridge_err:
        print(
            f"  Warning: config.yaml → env bridge failed: "
            f"{type(_bridge_err).__name__}: {_bridge_err}",
            file=sys.stderr,
        )

try:
    from easybci_lib.constants import apply_ipv4_preference

    _network_cfg = (_cfg if "_cfg" in dir() else {}).get("network", {})
    if isinstance(_network_cfg, dict) and _network_cfg.get("force_ipv4"):
        apply_ipv4_preference(force=True)
except Exception as _bootstrap_exc:
    print(f"  Warning: IPv4 preference application failed: {_bootstrap_exc}", file=sys.stderr)

try:
    from easybci_cli.config import print_config_warnings

    print_config_warnings()
except Exception as _bootstrap_exc:
    print(f"  Warning: config validation failed: {_bootstrap_exc}", file=sys.stderr)

os.environ["EASYBCI_QUIET"] = "1"
os.environ["EASYBCI_EXEC_ASK"] = "1"

_configured_cwd = os.environ.get("TERMINAL_CWD", "")
if not _configured_cwd or _configured_cwd in {".", "auto", "cwd"}:
    os.environ["TERMINAL_CWD"] = os.getcwd()

from services.gateway.config import (  # noqa: E402
    GatewayConfig,
    Platform,
    PlatformConfig,
    load_gateway_config,
)
from services.gateway.platforms.base import BasePlatformAdapter  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Runtime config helpers (shared with APIServerAdapter)
# ---------------------------------------------------------------------------

def _load_gateway_config() -> dict:
    """Load and parse ~/.easybci/config.yaml, returning {} on any error."""
    config_path = _easybci_home / "config.yaml"
    try:
        from easybci_cli.config import get_config_path, read_raw_config

        if config_path == get_config_path():
            return read_raw_config()
    except Exception:
        pass

    try:
        if config_path.exists():
            import yaml

            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    except Exception:
        logger.debug("Could not load gateway config from %s", config_path)
    return {}


def _resolve_gateway_model(config: dict | None = None) -> str:
    """Read default model from config.yaml — single source of truth."""
    cfg = config if config is not None else _load_gateway_config()
    model_cfg = cfg.get("model", {})
    if isinstance(model_cfg, str):
        return model_cfg
    if isinstance(model_cfg, dict):
        return model_cfg.get("default") or model_cfg.get("model") or ""
    return ""


def _try_resolve_fallback_provider() -> dict | None:
    """Attempt to resolve credentials from fallback_providers/fallback_model."""
    from easybci_cli.runtime_provider import resolve_runtime_provider

    try:
        cfg = _load_gateway_config()
        fb = cfg.get("fallback_providers") or cfg.get("fallback_model")
        if not fb:
            return None
        fb_list = fb if isinstance(fb, list) else [fb]
        for entry in fb_list:
            if not isinstance(entry, dict):
                continue
            try:
                runtime = resolve_runtime_provider(
                    requested=entry.get("provider"),
                    explicit_base_url=entry.get("base_url"),
                    explicit_api_key=entry.get("api_key"),
                )
                logger.info(
                    "Fallback provider resolved: %s model=%s",
                    runtime.get("provider"),
                    entry.get("model"),
                )
                return {
                    "api_key": runtime.get("api_key"),
                    "base_url": runtime.get("base_url"),
                    "provider": runtime.get("provider"),
                    "api_mode": runtime.get("api_mode"),
                    "command": runtime.get("command"),
                    "args": list(runtime.get("args") or []),
                    "credential_pool": runtime.get("credential_pool"),
                    "model": entry.get("model"),
                }
            except Exception as fb_exc:
                logger.debug(
                    "Fallback entry %s failed: %s", entry.get("provider"), fb_exc
                )
                continue
    except Exception:
        pass
    return None


def _resolve_runtime_agent_kwargs() -> dict:
    """Resolve provider credentials for gateway-created AIAgent instances."""
    from easybci_cli.auth import AuthError
    from easybci_cli.runtime_provider import (
        format_runtime_provider_error,
        resolve_runtime_provider,
    )

    try:
        runtime = resolve_runtime_provider(
            requested=os.getenv("EASYBCI_INFERENCE_PROVIDER"),
        )
    except AuthError as auth_exc:
        logger.warning("Primary provider auth failed: %s — trying fallback", auth_exc)
        fb_config = _try_resolve_fallback_provider()
        if fb_config is not None:
            return fb_config
        raise RuntimeError(format_runtime_provider_error(auth_exc)) from auth_exc
    except Exception as exc:
        raise RuntimeError(format_runtime_provider_error(exc)) from exc

    return {
        "api_key": runtime.get("api_key"),
        "base_url": runtime.get("base_url"),
        "provider": runtime.get("provider"),
        "api_mode": runtime.get("api_mode"),
        "command": runtime.get("command"),
        "args": list(runtime.get("args") or []),
        "credential_pool": runtime.get("credential_pool"),
    }


# ---------------------------------------------------------------------------
# GatewayRunner — manages APIServerAdapter lifecycle
# ---------------------------------------------------------------------------

class GatewayRunner:
    """Manages the local API server adapter lifecycle."""

    def __init__(self, config: Optional[GatewayConfig] = None):
        self.config = config or load_gateway_config()
        self.adapters: Dict[Platform, BasePlatformAdapter] = {}
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._restart_requested = False
        self.should_exit_cleanly = False
        self.should_exit_with_failure = False
        self.exit_reason: Optional[str] = None
        self.exit_code: Optional[int] = None

    # ---- Static config loaders used by APIServerAdapter --------------------

    @staticmethod
    def _load_prefill_messages() -> List[Dict[str, Any]]:
        """Load ephemeral prefill messages from env var or config.yaml."""
        file_path = os.getenv("EASYBCI_PREFILL_MESSAGES_FILE", "")
        if not file_path:
            cfg = _load_gateway_config()
            file_path = cfg.get("prefill_messages_file", "") or ""
        if not file_path:
            return []
        path = Path(file_path).expanduser()
        if not path.is_absolute():
            path = _easybci_home / path
        if not path.exists():
            logger.warning("Prefill messages file not found: %s", path)
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                logger.warning("Prefill messages file must contain a JSON array: %s", path)
                return []
            return data
        except Exception as e:
            logger.warning("Failed to load prefill messages from %s: %s", path, e)
            return []

    @staticmethod
    def _load_reasoning_config() -> dict | None:
        """Load reasoning effort from config.yaml (agent.reasoning_effort)."""
        from easybci_lib.constants import parse_reasoning_effort

        cfg = _load_gateway_config()
        effort = str(cfg_get(cfg, "agent", "reasoning_effort", default="") or "").strip()
        result = parse_reasoning_effort(effort)
        if effort and result is None:
            logger.warning("Unknown reasoning_effort '%s', using default (medium)", effort)
        return result

    @staticmethod
    def _load_service_tier() -> str | None:
        """Load priority processing tier from config.yaml (agent.service_tier)."""
        cfg = _load_gateway_config()
        raw = str(cfg_get(cfg, "agent", "service_tier", default="") or "").strip()
        value = raw.lower()
        if not value or value in {"normal", "default", "standard", "off", "none"}:
            return None
        if value in {"fast", "priority", "on"}:
            return "priority"
        logger.warning("Unknown service_tier '%s', ignoring", raw)
        return None

    @staticmethod
    def _load_fallback_model() -> list | dict | None:
        """Load fallback provider chain from config.yaml."""
        cfg = _load_gateway_config()
        fb = cfg.get("fallback_providers") or cfg.get("fallback_model") or None
        return fb if fb else None

    # ---- Lifecycle helpers -------------------------------------------------

    def _update_runtime_status(
        self,
        gateway_state: Optional[str] = None,
        exit_reason: Optional[str] = None,
    ) -> None:
        try:
            from services.gateway.status import write_runtime_status

            write_runtime_status(
                gateway_state=gateway_state,
                exit_reason=exit_reason,
                restart_requested=self._restart_requested,
                active_agents=0,
            )
        except Exception:
            pass

    def _update_platform_runtime_status(
        self,
        platform: str,
        *,
        platform_state: Optional[str] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        try:
            from services.gateway.status import write_runtime_status

            write_runtime_status(
                platform=platform,
                platform_state=platform_state,
                error_code=error_code,
                error_message=error_message,
            )
        except Exception:
            pass

    def _create_adapter(
        self,
        platform: Platform,
        config: PlatformConfig,
    ) -> Optional[BasePlatformAdapter]:
        if platform == Platform.API_SERVER:
            from services.gateway.platforms.api_server import (
                APIServerAdapter,
                check_api_server_requirements,
            )

            if not check_api_server_requirements():
                return None
            return APIServerAdapter(config)
        return None

    async def _connect_adapter_with_timeout(
        self,
        adapter: BasePlatformAdapter,
        platform: Platform,
    ) -> bool:
        timeout = float(
            os.getenv(
                "EASYBCI_PLATFORM_CONNECT_TIMEOUT",
                str(_PLATFORM_CONNECT_TIMEOUT_SECS_DEFAULT),
            )
        )
        try:
            return bool(await asyncio.wait_for(adapter.connect(), timeout=timeout))
        except asyncio.TimeoutError:
            logger.error("Timed out connecting %s after %.1fs", platform.value, timeout)
            return False

    async def _safe_adapter_disconnect(
        self,
        adapter: BasePlatformAdapter,
        platform: Platform,
    ) -> None:
        try:
            await asyncio.wait_for(
                adapter.disconnect(),
                timeout=_ADAPTER_DISCONNECT_TIMEOUT_SECS_DEFAULT,
            )
        except Exception as exc:
            logger.debug("Disconnect cleanup for %s failed: %s", platform.value, exc)

    async def start(self) -> bool:
        """Start the API server adapter."""
        self._update_runtime_status(gateway_state="starting", exit_reason=None)

        try:
            from easybci_cli.plugins import discover_plugins

            discover_plugins()
        except Exception:
            logger.debug("Plugin discovery failed at gateway startup", exc_info=True)

        try:
            from easybci_lib.tools.process_registry import process_registry

            recovered = process_registry.recover_from_checkpoint()
            if recovered:
                logger.info("Recovered %d background process(es) from checkpoint", len(recovered))
        except Exception as e:
            logger.warning("Process checkpoint recovery: %s", e)

        clean_marker = _easybci_home / ".clean_shutdown"
        if clean_marker.exists():
            try:
                clean_marker.unlink()
            except Exception:
                pass

        connected_count = 0
        for platform, platform_config in self.config.platforms.items():
            if not platform_config.enabled:
                continue
            adapter = self._create_adapter(platform, platform_config)
            if not adapter:
                logger.warning("No adapter available for %s", platform.value)
                continue

            logger.info("Connecting to %s...", platform.value)
            self._update_platform_runtime_status(
                platform.value,
                platform_state="connecting",
                error_code=None,
                error_message=None,
            )
            try:
                success = await self._connect_adapter_with_timeout(adapter, platform)
                if success:
                    self.adapters[platform] = adapter
                    connected_count += 1
                    self._update_platform_runtime_status(
                        platform.value,
                        platform_state="connected",
                        error_code=None,
                        error_message=None,
                    )
                    logger.info("✓ %s connected", platform.value)
                else:
                    logger.warning("✗ %s failed to connect", platform.value)
                    await self._safe_adapter_disconnect(adapter, platform)
                    self._update_platform_runtime_status(
                        platform.value,
                        platform_state="fatal",
                        error_code=getattr(adapter, "fatal_error_code", None),
                        error_message=getattr(adapter, "fatal_error_message", None),
                    )
            except Exception as exc:
                logger.error("Error connecting %s: %s", platform.value, exc)
                await self._safe_adapter_disconnect(adapter, platform)
                self._update_platform_runtime_status(
                    platform.value,
                    platform_state="fatal",
                    error_message=str(exc),
                )

        if connected_count == 0:
            logger.error(
                "No platforms connected. Enable API_SERVER_ENABLED=true or configure "
                "platforms.api_server in ~/.easybci/config.yaml."
            )
            self._update_runtime_status(
                gateway_state="stopped",
                exit_reason="no_platforms_connected",
            )
            return False

        self._running = True
        self._update_runtime_status(gateway_state="running", exit_reason=None)
        return True

    async def stop(self) -> None:
        """Stop all connected adapters and signal shutdown."""
        if not self._running and self._shutdown_event.is_set():
            return
        self._running = False
        self._update_runtime_status(gateway_state="stopping")

        for platform, adapter in list(self.adapters.items()):
            await self._safe_adapter_disconnect(adapter, platform)
        self.adapters.clear()

        try:
            (_easybci_home / ".clean_shutdown").write_text("1", encoding="utf-8")
        except Exception:
            pass

        self._update_runtime_status(gateway_state="stopped")
        self._shutdown_event.set()

    async def wait_for_shutdown(self) -> None:
        await self._shutdown_event.wait()

    def request_restart(self, detached: bool = False, via_service: bool = False) -> None:
        self._restart_requested = True
        self.exit_code = 75 if via_service else None
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.stop())
        except RuntimeError:
            self._shutdown_event.set()


# ---------------------------------------------------------------------------
# Background cache maintenance & main entry points
# ---------------------------------------------------------------------------

def _start_background_ticker(
    stop_event: threading.Event,
    adapters=None,
    loop=None,
    interval: int = 60,
) -> None:
    """Prune stale image/document cache files once per hour."""
    from services.gateway.platforms.base import cleanup_document_cache, cleanup_image_cache

    IMAGE_CACHE_EVERY = 60
    tick_count = 0
    while not stop_event.is_set():
        tick_count += 1
        if tick_count % IMAGE_CACHE_EVERY == 0:
            try:
                cleanup_image_cache(max_age_hours=24)
            except Exception as e:
                logger.debug("Image cache cleanup error: %s", e)
            try:
                cleanup_document_cache(max_age_hours=24)
            except Exception as e:
                logger.debug("Document cache cleanup error: %s", e)
        stop_event.wait(timeout=interval)


async def start_gateway(
    config: Optional[GatewayConfig] = None,
    replace: bool = False,
    verbosity: Optional[int] = 0,
) -> bool:
    """Start the gateway and run until interrupted."""
    from services.gateway.status import (
        _pid_exists,
        acquire_gateway_runtime_lock,
        get_process_start_time,
        get_running_pid,
        release_gateway_runtime_lock,
        remove_pid_file,
        terminate_pid,
        write_pid_file,
    )

    existing_pid = get_running_pid()
    if existing_pid is not None and existing_pid != os.getpid():
        if replace:
            existing_start_time = get_process_start_time(existing_pid)
            logger.info("Replacing existing gateway instance (PID %d).", existing_pid)
            try:
                from services.gateway.status import write_takeover_marker

                write_takeover_marker(existing_pid)
            except Exception:
                pass
            try:
                terminate_pid(existing_pid, force=False)
            except ProcessLookupError:
                pass
            except (PermissionError, OSError):
                logger.error("Permission denied killing PID %d. Cannot replace.", existing_pid)
                return False
            for _ in range(20):
                if not _pid_exists(existing_pid):
                    break
                time.sleep(0.5)
            else:
                try:
                    terminate_pid(existing_pid, force=True)
                    time.sleep(0.5)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            remove_pid_file()
            try:
                (get_easybci_home() / "gateway.pid").unlink(missing_ok=True)
            except Exception:
                pass
            try:
                from services.gateway.status import (
                    clear_takeover_marker,
                    release_all_scoped_locks,
                )

                clear_takeover_marker()
                release_all_scoped_locks(
                    owner_pid=existing_pid,
                    owner_start_time=existing_start_time,
                )
            except Exception:
                pass
        else:
            logger.error(
                "Another gateway instance is already running (PID %d, EASYBCI_HOME=%s).",
                existing_pid,
                get_easybci_home(),
            )
            return False

    try:
        from easybci_lib.tools.skills_sync import sync_skills

        sync_skills(quiet=True)
    except Exception:
        pass

    from easybci_lib.logging_setup import setup_logging

    setup_logging(easybci_home=_easybci_home, mode="gateway")

    if verbosity is not None:
        from easybci_agent.redact import RedactingFormatter

        _stderr_level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
        _stderr_handler = logging.StreamHandler()
        _stderr_handler.setLevel(_stderr_level)
        _stderr_handler.setFormatter(RedactingFormatter("%(levelname)s %(name)s: %(message)s"))
        logging.getLogger().addHandler(_stderr_handler)
        if _stderr_level < logging.getLogger().level:
            logging.getLogger().setLevel(_stderr_level)

    runner = GatewayRunner(config)
    _signal_initiated_shutdown = False

    def shutdown_signal_handler(received_signal=None):
        nonlocal _signal_initiated_shutdown
        planned_takeover = False
        try:
            from services.gateway.status import consume_takeover_marker_for_self

            planned_takeover = consume_takeover_marker_for_self()
        except Exception:
            pass
        planned_stop = received_signal == signal.SIGINT
        if not planned_stop and not planned_takeover:
            try:
                from services.gateway.status import consume_planned_stop_marker_for_self

                planned_stop = consume_planned_stop_marker_for_self()
            except Exception:
                pass
        if not planned_takeover and not planned_stop:
            _signal_initiated_shutdown = True
        logger.info("Received shutdown signal — stopping gateway")
        asyncio.create_task(runner.stop())

    def restart_signal_handler():
        runner.request_restart(detached=False, via_service=True)

    loop = asyncio.get_running_loop()
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, shutdown_signal_handler, sig)
            except NotImplementedError:
                pass
        if hasattr(signal, "SIGUSR1"):
            try:
                loop.add_signal_handler(signal.SIGUSR1, restart_signal_handler)
            except NotImplementedError:
                pass

    _current_pid = get_running_pid()
    if _current_pid is not None and _current_pid != os.getpid():
        logger.error("Another gateway instance (PID %d) started concurrently.", _current_pid)
        return False
    if not acquire_gateway_runtime_lock():
        logger.error("Gateway runtime lock is already held by another instance.")
        return False
    try:
        write_pid_file()
    except FileExistsError:
        release_gateway_runtime_lock()
        logger.error("PID file race lost to another gateway instance.")
        return False
    atexit.register(remove_pid_file)
    atexit.register(release_gateway_runtime_lock)

    success = await runner.start()
    if not success:
        return False
    if runner.should_exit_cleanly:
        return True

    bg_stop = threading.Event()
    bg_thread = threading.Thread(
        target=_start_background_ticker,
        args=(bg_stop,),
        kwargs={"adapters": runner.adapters, "loop": asyncio.get_running_loop()},
        daemon=True,
        name="background-ticker",
    )
    bg_thread.start()

    await runner.wait_for_shutdown()

    bg_stop.set()
    bg_thread.join(timeout=5)

    if runner.should_exit_with_failure:
        return False
    if runner.exit_code is not None:
        raise SystemExit(runner.exit_code)
    if _signal_initiated_shutdown and not runner._restart_requested:
        return False
    return True


def main() -> None:
    """CLI entry point for the gateway."""
    import argparse

    parser = argparse.ArgumentParser(description="EasyBCI Gateway - Local API Server")
    parser.add_argument("--config", "-c", help="Path to gateway config file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    config = None
    if args.config:
        import yaml

        with open(args.config, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            config = GatewayConfig.from_dict(data)

    success = asyncio.run(start_gateway(config, verbosity=1 if args.verbose else 0))
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
