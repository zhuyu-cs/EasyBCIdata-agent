"""Gateway CLI helpers — runtime snapshot and process management.

The actual gateway lives in gateway/platforms/api_server.py; this module
provides status introspection for `easybci status` and `easybci doctor`.
"""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

API_SERVER_KEY_ENV = "API_SERVER_KEY"


def _api_key_is_usable(value: Optional[str]) -> bool:
    """True when *value* is a real secret, not empty or a placeholder.

    Delegates to the same predicate the gateway's startup gate uses, so this
    function can never hand back a key the server would refuse to bind with.
    """
    from easybci_cli.auth import has_usable_secret

    return has_usable_secret(value, min_length=8)


def ensure_api_server_key() -> str:
    """Return the Gateway access key, generating and persisting it once.

    The gateway authenticates every ``/v1`` call against ``API_SERVER_KEY``.
    Without one it starts wide open — anyone who can reach the port can read
    sessions and drive the agent — and logs a warning saying so on every
    start. Rather than ask the operator to invent a secret, this generates one
    (``openssl rand -hex 32`` equivalent) into ``~/.easybci/.env``.

    Returns the usable key, or ``""`` when none could be written: managed
    installs own their config (the file would be overwritten regardless), and
    an unwritable ``.env`` must not stop the dashboard from starting.
    """
    from easybci_cli.config import get_env_value, is_managed, save_env_value

    existing = get_env_value(API_SERVER_KEY_ENV)
    if existing and _api_key_is_usable(existing):
        return existing.strip()

    if is_managed():
        # NixOS/Homebrew generate config through the package manager; writing
        # here would be silently reverted on the next activation.
        logger.debug("managed install — not persisting %s", API_SERVER_KEY_ENV)
        return ""

    key = secrets.token_hex(32)
    try:
        save_env_value(API_SERVER_KEY_ENV, key)
    except Exception as exc:  # noqa: BLE001 — a read-only home must not be fatal
        logger.warning("Could not persist %s to .env: %s", API_SERVER_KEY_ENV, exc)
        return ""

    logger.info("Generated a Gateway access key (%s) — stored in .env", API_SERVER_KEY_ENV)
    return key


@dataclass
class GatewayProbe:
    """What a live Gateway on a port told us about itself.

    ``home`` is the EASYBCI_HOME the Gateway reports serving, resolved from two
    independent readings (see :func:`resolve_gateway_home`). ``accepts_key`` is
    ``None`` when it could not be determined — never assume either way.
    """
    port: int
    pid: Optional[int] = None
    home: Optional[str] = None
    accepts_key: Optional[bool] = None


# ── Reuse policy ─────────────────────────────────────────────────────────
#
# A dashboard may share a Gateway only when that Gateway is (a) serving the
# same home and (b) holding the same access key. Getting (b) wrong is silent
# and total: the proxy injects the key from .env, the reused Gateway rejects
# it with 401 on every /v1 call, and the WebUI banner says "Gateway not
# running" while a perfectly healthy Gateway sits on the port. The key lives
# in a shared .env, so a mismatch can only mean one thing — the process
# predates the current key, and no dashboard in this home can talk to it.

REUSE = "reuse"
RESTART = "restart"   # same home, wrong key → stop it and start our own
REJECT = "reject"     # different home → never touch it


def resolve_gateway_home(detailed: dict, pid: Optional[int] = None) -> Optional[str]:
    """Return the home a Gateway serves, from its /health/detailed reply.

    Prefers the home the Gateway states itself. Older Gateways predate that
    field, so fall back to reading /proc/<pid>/environ — but an *unset*
    EASYBCI_HOME there means "the default home", which is indistinguishable
    from a Gateway started with a temporary home that has since been deleted.
    That conflation is what let a Gateway serving a dead temp home pass as a
    default-home instance, so the reported field always wins when present.
    """
    reported = (detailed or {}).get("easybci_home")
    if reported:
        return str(Path(reported).resolve())

    gw_pid = pid or (detailed or {}).get("pid")
    if not gw_pid:
        return None
    try:
        raw = Path(f"/proc/{gw_pid}/environ").read_bytes().split(b"\x00")
    except OSError:
        # Non-Linux, or the process is gone. We cannot tell whose it is, and
        # guessing "mine" is how a foreign Gateway gets adopted.
        return None
    for item in raw:
        if item.startswith(b"EASYBCI_HOME="):
            value = item.split(b"=", 1)[1].decode("utf-8", "ignore").strip()
            if value:
                return str(Path(value).resolve())
            break
    return str(Path.home() / ".easybci")


def decide_gateway_reuse(probe: GatewayProbe, my_home: str, have_key: bool) -> str:
    """Choose between reusing, restarting and leaving a live Gateway alone.

    ``have_key`` is False when this install has no usable key of its own
    (managed installs, unwritable .env). There is then nothing to verify and
    nothing the proxy could inject, so the historical behaviour — share it —
    is kept rather than restarting a Gateway we could not re-authenticate.
    """
    same_home = None
    if probe.home is not None:
        same_home = Path(probe.home).resolve() == Path(my_home).resolve()
        if not same_home:
            return REJECT

    if not have_key or probe.accepts_key is True:
        return REUSE
    if probe.accepts_key is False:
        # A same-home Gateway that refuses our key cannot be shared by any
        # dashboard in this home — replacing it is the only way to a working
        # WebUI. With its home unidentifiable we must not kill it, so fall
        # through to standing up a separate instance instead.
        return RESTART if same_home else REJECT
    # Probe inconclusive (timeout mid-restart, etc.) — don't kill on a flaky
    # reading; sharing is what we would have done before keys existed.
    return REUSE


def probe_running_gateway(port: int, timeout: float = 1.0) -> Optional[GatewayProbe]:
    """Ask the Gateway on *port* about itself; None when nothing answers.

    Exists because the PID file is not a complete liveness signal: it is
    scoped to one home and can be missing while a healthy Gateway serves this
    very port (started elsewhere, home since recreated). Reporting "stopped"
    in that state is wrong — the WebUI shows a dead Gateway next to working
    traffic. Callers compare ``probe.home`` with their own before trusting it.
    """
    import json as _json
    import urllib.request

    probe = GatewayProbe(port=port)
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health/detailed", timeout=timeout
        ) as r:
            payload = _json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    probe.pid = payload.get("pid")
    probe.home = resolve_gateway_home(payload, probe.pid)
    return probe


@dataclass
class GatewaySnapshot:
    running: bool = False
    manager: str = "manual"
    gateway_pids: List[int] = field(default_factory=list)
    service_installed: bool = False
    service_running: bool = False
    has_process_service_mismatch: bool = False


def get_gateway_runtime_snapshot() -> GatewaySnapshot:
    """Build a snapshot of gateway runtime state for status display."""
    from services.gateway.status import get_running_pid, _pid_exists

    snap = GatewaySnapshot()
    pid = get_running_pid()
    if pid is not None and _pid_exists(pid):
        snap.running = True
        snap.gateway_pids = [pid]

    if os.path.exists("/etc/systemd/system/easybci-gateway.service"):
        snap.service_installed = True
        snap.manager = "systemd"
    elif os.path.exists(os.path.expanduser("~/Library/LaunchAgents/com.easybci.gateway.plist")):
        snap.service_installed = True
        snap.manager = "launchd"
    else:
        snap.manager = "manual"

    return snap


def _format_gateway_pids(pids: List[int]) -> str:
    return ", ".join(str(p) for p in pids)


def gateway_command(*args, **kwargs):
    print("Gateway management commands have been removed.")


def get_service_name(*args, **kwargs):
    return "easybci-gateway"


def kill_gateway_processes(*args, **kwargs):
    pass


def find_gateway_pids(*args, **kwargs) -> List[int]:
    snap = get_gateway_runtime_snapshot()
    return snap.gateway_pids
