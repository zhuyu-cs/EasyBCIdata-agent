#!/usr/bin/env python3
"""
EasyBCI CLI - Main entry point.

Usage:
    easybci                     # Interactive chat (default)
    easybci chat                # Interactive chat
    easybci gateway             # Run gateway in foreground
    easybci gateway start       # Start gateway as service
    easybci gateway stop        # Stop gateway service
    easybci gateway status      # Show gateway status
    easybci gateway install     # Install gateway service
    easybci gateway uninstall   # Uninstall gateway service
    easybci setup               # Interactive setup wizard
    easybci logout              # Clear stored authentication
    easybci status              # Show status of all components
    easybci doctor              # Check configuration and dependencies
    easybci version             # Show version
    easybci update              # Update to latest version
    easybci sessions browse     # Interactive session picker with search
"""


import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def _require_tty(command_name: str) -> None:
    """Exit with a clear error if stdin is not a terminal.

    Interactive TUI commands (easybci tools, easybci setup, easybci model) use
    curses or input() prompts that spin at 100% CPU when stdin is a pipe.
    This guard prevents accidental non-interactive invocation.
    """
    if not sys.stdin.isatty():
        print(
            f"Error: 'easybci {command_name}' requires an interactive terminal.\n"
            f"It cannot be run through a pipe or non-interactive subprocess.\n"
            f"Run it directly in your terminal instead.",
            file=sys.stderr,
        )
        sys.exit(1)


# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Profile override — MUST happen before any easybci module import.
#
# Many modules cache EASYBCI_HOME at import time (module-level constants).
# We intercept --profile/-p from sys.argv here and set the env var so that
# every subsequent ``os.getenv("EASYBCI_HOME", ...)`` resolves correctly.
# The flag is stripped from sys.argv so argparse never sees it.
# Falls back to ~/.easybci/active_profile for sticky default.
# ---------------------------------------------------------------------------
def _apply_profile_override() -> None:
    """Pre-parse --profile/-p and set EASYBCI_HOME before module imports."""
    argv = sys.argv[1:]
    profile_name = None
    consume = 0

    # 1. Check for explicit -p / --profile flag
    for i, arg in enumerate(argv):
        if arg in {"--profile", "-p"} and i + 1 < len(argv):
            profile_name = argv[i + 1]
            consume = 2
            break
        elif arg.startswith("--profile="):
            profile_name = arg.split("=", 1)[1]
            consume = 1
            break

    # 1b. Reject values that can't be valid profile names (e.g. pytest's
    # "-p no:xdist" would be misread as profile "no:xdist" otherwise).
    # Mirrors easybci_cli.profiles._PROFILE_ID_RE so we never call
    # resolve_profile_env() with a value it must reject + sys.exit on.
    if profile_name is not None and consume == 2:
        import re as _re

        if not _re.match(r"^[a-z0-9][a-z0-9_-]{0,63}$", profile_name):
            profile_name = None
            consume = 0

    # 1.5 If EASYBCI_HOME is already set and no explicit flag was given, trust it
    # only when it already points to a specific profile directory.  The
    # distinguishing heuristic: a profile path has "profiles" as its immediate
    # parent directory name (e.g. ~/.easybci/profiles/coder or
    # /opt/data/profiles/coder).  If EASYBCI_HOME points to the easybci root
    # instead (e.g. systemd hardcodes EASYBCI_HOME=/root/.easybci), we must
    # still read active_profile — the user may have switched profiles via
    # `easybci profile use` and the gateway should honour that choice.
    easybci_home_env = os.environ.get("EASYBCI_HOME", "")
    if profile_name is None and easybci_home_env:
        if Path(easybci_home_env).parent.name == "profiles":
            return

    # 2. If no flag, check active_profile in the easybci root
    if profile_name is None:
        try:
            from easybci_lib.constants import get_default_easybci_root

            active_path = get_default_easybci_root() / "active_profile"
            if active_path.exists():
                name = active_path.read_text().strip()
                if name and name != "default":
                    profile_name = name
                    consume = 0  # don't strip anything from argv
        except (UnicodeDecodeError, OSError):
            pass  # corrupted file, skip

    # 3. If we found a profile, resolve and set EASYBCI_HOME
    if profile_name is not None:
        try:
            from easybci_cli.profiles import resolve_profile_env

            easybci_home = resolve_profile_env(profile_name)
        except (ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        except Exception as exc:
            # A bug in profiles.py must NEVER prevent easybci from starting
            print(
                f"Warning: profile override failed ({exc}), using default",
                file=sys.stderr,
            )
            return
        os.environ["EASYBCI_HOME"] = easybci_home
        # Strip the flag from argv so argparse doesn't choke
        if consume > 0:
            for i, arg in enumerate(argv):
                if arg in {"--profile", "-p"}:
                    start = i + 1  # +1 because argv is sys.argv[1:]
                    sys.argv = sys.argv[:start] + sys.argv[start + consume :]
                    break
                elif arg.startswith("--profile="):
                    start = i + 1
                    sys.argv = sys.argv[:start] + sys.argv[start + 1 :]
                    break


_apply_profile_override()

# Load .env from ~/.easybci/.env first, then project root as dev fallback.
# User-managed env files should override stale shell exports on restart.
from easybci_cli import systemd_scope
from easybci_cli.config import get_easybci_home
from easybci_cli.env_loader import load_easybci_dotenv


def _lazy_cmd(module_name: str, attr_name: str):
    """Defer subcommand module import until the subcommand is actually invoked."""
    def _wrapper(*args, **kwargs):
        import importlib
        fn = getattr(importlib.import_module(module_name), attr_name)
        return fn(*args, **kwargs)
    _wrapper.__name__ = attr_name
    return _wrapper


run_doctor_goals = _lazy_cmd("easybci_cli.doctor", "run_doctor_goals")
cmd_experience_flag_negative = _lazy_cmd("easybci_cli.experience_commands", "cmd_experience_flag_negative")
cmd_experience_list_negatives = _lazy_cmd("easybci_cli.experience_commands", "cmd_experience_list_negatives")
cmd_experience_normalize_keys = _lazy_cmd("easybci_cli.experience_commands", "cmd_experience_normalize_keys")
cmd_experience_revoke_negative = _lazy_cmd("easybci_cli.experience_commands", "cmd_experience_revoke_negative")
cmd_federation_init = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_init")
cmd_federation_list_sources = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_list_sources")
cmd_federation_pull = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_pull")
cmd_federation_push = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_push")
cmd_federation_status = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_status")
cmd_federation_subscribe = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_subscribe")
cmd_federation_unsubscribe = _lazy_cmd("easybci_cli.federation_commands", "cmd_federation_unsubscribe")
cmd_internalization_show = _lazy_cmd("easybci_cli.internalization_commands", "cmd_internalization_show")
cmd_internalizations_list = _lazy_cmd("easybci_cli.internalization_commands", "cmd_internalizations_list")
cmd_revoke_internalization = _lazy_cmd("easybci_cli.internalization_commands", "cmd_revoke_internalization")
cmd_pipelines_flag = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_flag")
cmd_pipelines_list = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_list")
cmd_pipelines_migrate_layout = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_migrate_layout")
cmd_pipelines_resume = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_resume")
cmd_pipelines_show = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_show")
cmd_pipelines_stats = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_stats")
cmd_pipelines_unflag = _lazy_cmd("easybci_cli.pipelines_commands", "cmd_pipelines_unflag")
cmd_reference_import = _lazy_cmd("easybci_cli.reference_commands", "cmd_reference_import")
cmd_registry_check = _lazy_cmd("easybci_cli.registry_commands", "cmd_registry_check")

load_easybci_dotenv(project_env=PROJECT_ROOT / ".env")

# Bridge security.redact_secrets from config.yaml → EASYBCI_REDACT_SECRETS env
# var BEFORE easybci_logging imports agent.redact (which snapshots the flag at
# module-import time). Without this, config.yaml's toggle is ignored because
# the setup_logging() call below imports agent.redact, which reads the env var
# exactly once. Env var in .env still wins — this is config.yaml fallback only.
try:
    if "EASYBCI_REDACT_SECRETS" not in os.environ:
        import yaml as _yaml_early

        _cfg_path = get_easybci_home() / "config.yaml"
        if _cfg_path.exists():
            with open(_cfg_path, encoding="utf-8") as _f:
                _early_sec_cfg = (_yaml_early.safe_load(_f) or {}).get("security", {})
            if isinstance(_early_sec_cfg, dict):
                _early_redact = _early_sec_cfg.get("redact_secrets")
                if _early_redact is not None:
                    os.environ["EASYBCI_REDACT_SECRETS"] = str(_early_redact).lower()
            del _early_sec_cfg
        del _cfg_path
except Exception:
    pass  # best-effort — redaction stays at default (enabled) on config errors

# Initialize centralized file logging early — all `easybci` subcommands
# (chat, setup, gateway, config, etc.) write to agent.log + errors.log.
try:
    from easybci_lib.logging_setup import setup_logging as _setup_logging

    _setup_logging(mode="cli")
except Exception:
    pass  # best-effort — don't crash the CLI if logging setup fails

# Apply IPv4 preference early, before any HTTP clients are created.
try:
    from easybci_cli.config import load_config as _load_config_early
    from easybci_lib.constants import apply_ipv4_preference as _apply_ipv4

    _early_cfg = _load_config_early()
    _net = _early_cfg.get("network", {})
    if isinstance(_net, dict) and _net.get("force_ipv4"):
        _apply_ipv4(force=True)
    del _early_cfg, _net
except Exception:
    pass  # best-effort — don't crash if config isn't available yet

import logging
import time as _time
from datetime import datetime

from easybci_cli import __version__, __release_date__
from easybci_lib.constants import AI_GATEWAY_BASE_URL, OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)


def _relative_time(ts) -> str:
    """Format a timestamp as relative time (e.g., '2h ago', 'yesterday')."""
    if not ts:
        return "?"
    delta = _time.time() - ts
    if delta < 60:
        return "just now"
    if delta < 3600:
        return f"{int(delta / 60)}m ago"
    if delta < 86400:
        return f"{int(delta / 3600)}h ago"
    if delta < 172800:
        return "yesterday"
    if delta < 604800:
        return f"{int(delta / 86400)}d ago"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _has_any_provider_configured() -> bool:
    """Check if at least one inference provider is usable."""
    from easybci_cli.config import get_env_path, get_easybci_home, load_config
    from easybci_cli.auth import get_auth_status

    # Determine whether EasyBCI itself has been explicitly configured (model
    # in config that isn't the hardcoded default). 
    from easybci_cli.config import DEFAULT_CONFIG

    _DEFAULT_MODEL = DEFAULT_CONFIG.get("model", "")
    cfg = load_config()
    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict):
        _model_name = (model_cfg.get("default") or "").strip()
    elif isinstance(model_cfg, str):
        _model_name = model_cfg.strip()
    else:
        _model_name = ""
    _has_easybci_config = _model_name and _model_name != _DEFAULT_MODEL

    # Check env vars (may be set by .env or shell).
    # OPENAI_BASE_URL alone counts — local models (vLLM, llama.cpp, etc.)
    # often don't require an API key.
    from easybci_cli.auth import PROVIDER_REGISTRY

    # Collect all provider env vars
    provider_env_vars = {
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "OPENAI_BASE_URL",
    }
    for pconfig in PROVIDER_REGISTRY.values():
        if pconfig.auth_type == "api_key":
            provider_env_vars.update(pconfig.api_key_env_vars)
    if any(os.getenv(v) for v in provider_env_vars):
        return True

    # Check .env file for keys
    env_file = get_env_path()
    if env_file.exists():
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                val = val.strip().strip("'\"")
                if key.strip() in provider_env_vars and val:
                    return True
        except Exception:
            pass

    # Check provider-specific auth fallbacks (for example, via gh auth).
    try:
        for provider_id, pconfig in PROVIDER_REGISTRY.items():
            if pconfig.auth_type != "api_key":
                continue
            status = get_auth_status(provider_id)
            if status.get("logged_in"):
                return True
    except Exception:
        pass

    # Check for BCI Team Portal OAuth credentials
    auth_file = get_easybci_home() / "auth.json"
    if auth_file.exists():
        try:
            import json

            auth = json.loads(auth_file.read_text())
            active = auth.get("active_provider")
            if active:
                status = get_auth_status(active)
                if status.get("logged_in"):
                    return True
        except Exception:
            pass

    # Check config.yaml — if model is a dict with an explicit provider set,
    # the user has gone through setup (fresh installs have model as a plain
    # string).  Also covers custom endpoints that store api_key/base_url in
    # config rather than .env.
    if isinstance(model_cfg, dict):
        cfg_provider = (model_cfg.get("provider") or "").strip()
        cfg_base_url = (model_cfg.get("base_url") or "").strip()
        cfg_api_key = (model_cfg.get("api_key") or "").strip()
        if cfg_provider or cfg_base_url or cfg_api_key:
            return True

    if _has_easybci_config:
        try:
            from easybci_agent.anthropic_adapter import (
                read_claude_code_credentials,
                is_claude_code_token_valid,
            )

            creds = read_claude_code_credentials()
            if creds and (
                is_claude_code_token_valid(creds) or creds.get("refreshToken")
            ):
                return True
        except Exception:
            pass

    return False


def _session_browse_picker(sessions: list) -> Optional[str]:
    """Interactive curses-based session browser with live search filtering.

    Returns the selected session ID, or None if cancelled.
    Uses curses (not simple_term_menu) to avoid the ghost-duplication rendering
    bug in tmux/iTerm when arrow keys are used.
    """
    if not sessions:
        print("No sessions found.")
        return None

    # Try curses-based picker first
    try:
        import curses

        result_holder = [None]

        def _format_row(s, max_x):
            """Format a session row for display."""
            title = (s.get("title") or "").strip()
            preview = (s.get("preview") or "").strip()
            source = s.get("source", "")[:6]
            last_active = _relative_time(s.get("last_active"))
            sid = s["id"][:18]

            # Adaptive column widths based on terminal width
            # Layout: [arrow 3] [title/preview flexible] [active 12] [src 6] [id 18]
            fixed_cols = 3 + 12 + 6 + 18 + 6  # arrow + active + src + id + padding
            name_width = max(20, max_x - fixed_cols)

            if title:
                name = title[:name_width]
            elif preview:
                name = preview[:name_width]
            else:
                name = sid

            return f"{name:<{name_width}}  {last_active:<10}  {source:<5} {sid}"

        def _match(s, query):
            """Check if a session matches the search query (case-insensitive)."""
            q = query.lower()
            return (
                q in (s.get("title") or "").lower()
                or q in (s.get("preview") or "").lower()
                or q in s.get("id", "").lower()
                or q in (s.get("source") or "").lower()
            )

        def _curses_browse(stdscr):
            curses.curs_set(0)
            if curses.has_colors():
                curses.start_color()
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_GREEN, -1)  # selected
                curses.init_pair(2, curses.COLOR_YELLOW, -1)  # header
                curses.init_pair(3, curses.COLOR_CYAN, -1)  # search
                curses.init_pair(4, 8, -1)  # dim

            cursor = 0
            scroll_offset = 0
            search_text = ""
            filtered = list(sessions)

            while True:
                stdscr.clear()
                max_y, max_x = stdscr.getmaxyx()
                if max_y < 5 or max_x < 40:
                    # Terminal too small
                    try:
                        stdscr.addstr(0, 0, "Terminal too small")
                    except curses.error:
                        pass
                    stdscr.refresh()
                    stdscr.getch()
                    return

                # Header line
                if search_text:
                    header = f"  Browse sessions — filter: {search_text}█"
                    header_attr = curses.A_BOLD
                    if curses.has_colors():
                        header_attr |= curses.color_pair(3)
                else:
                    header = "  Browse sessions — ↑↓ navigate  Enter select  Type to filter  Esc quit"
                    header_attr = curses.A_BOLD
                    if curses.has_colors():
                        header_attr |= curses.color_pair(2)
                try:
                    stdscr.addnstr(0, 0, header, max_x - 1, header_attr)
                except curses.error:
                    pass

                # Column header line
                fixed_cols = 3 + 12 + 6 + 18 + 6
                name_width = max(20, max_x - fixed_cols)
                col_header = f"   {'Title / Preview':<{name_width}}  {'Active':<10}  {'Src':<5} {'ID'}"
                try:
                    dim_attr = (
                        curses.color_pair(4) if curses.has_colors() else curses.A_DIM
                    )
                    stdscr.addnstr(1, 0, col_header, max_x - 1, dim_attr)
                except curses.error:
                    pass

                # Compute visible area
                visible_rows = max_y - 4  # header + col header + blank + footer
                visible_rows = max(visible_rows, 1)

                # Clamp cursor and scroll
                if not filtered:
                    try:
                        msg = "  No sessions match the filter."
                        stdscr.addnstr(3, 0, msg, max_x - 1, curses.A_DIM)
                    except curses.error:
                        pass
                else:
                    if cursor >= len(filtered):
                        cursor = len(filtered) - 1
                    cursor = max(cursor, 0)
                    if cursor < scroll_offset:
                        scroll_offset = cursor
                    elif cursor >= scroll_offset + visible_rows:
                        scroll_offset = cursor - visible_rows + 1

                    for draw_i, i in enumerate(
                        range(
                            scroll_offset,
                            min(len(filtered), scroll_offset + visible_rows),
                        )
                    ):
                        y = draw_i + 3
                        if y >= max_y - 1:
                            break
                        s = filtered[i]
                        arrow = " → " if i == cursor else "   "
                        row = arrow + _format_row(s, max_x - 3)
                        attr = curses.A_NORMAL
                        if i == cursor:
                            attr = curses.A_BOLD
                            if curses.has_colors():
                                attr |= curses.color_pair(1)
                        try:
                            stdscr.addnstr(y, 0, row, max_x - 1, attr)
                        except curses.error:
                            pass

                # Footer
                footer_y = max_y - 1
                if filtered:
                    footer = f"  {cursor + 1}/{len(filtered)} sessions"
                    if len(filtered) < len(sessions):
                        footer += f" (filtered from {len(sessions)})"
                else:
                    footer = f"  0/{len(sessions)} sessions"
                try:
                    stdscr.addnstr(
                        footer_y,
                        0,
                        footer,
                        max_x - 1,
                        curses.color_pair(4) if curses.has_colors() else curses.A_DIM,
                    )
                except curses.error:
                    pass

                stdscr.refresh()
                key = stdscr.getch()

                if key in {curses.KEY_UP,}:
                    if filtered:
                        cursor = (cursor - 1) % len(filtered)
                elif key in {curses.KEY_DOWN,}:
                    if filtered:
                        cursor = (cursor + 1) % len(filtered)
                elif key in {curses.KEY_ENTER, 10, 13}:
                    if filtered:
                        result_holder[0] = filtered[cursor]["id"]
                    return
                elif key == 27:  # Esc
                    if search_text:
                        # First Esc clears the search
                        search_text = ""
                        filtered = list(sessions)
                        cursor = 0
                        scroll_offset = 0
                    else:
                        # Second Esc exits
                        return
                elif key in {curses.KEY_BACKSPACE, 127, 8}:
                    if search_text:
                        search_text = search_text[:-1]
                        if search_text:
                            filtered = [s for s in sessions if _match(s, search_text)]
                        else:
                            filtered = list(sessions)
                        cursor = 0
                        scroll_offset = 0
                elif key == ord("q") and not search_text:
                    return
                elif 32 <= key <= 126:
                    # Printable character → add to search filter
                    search_text += chr(key)
                    filtered = [s for s in sessions if _match(s, search_text)]
                    cursor = 0
                    scroll_offset = 0

        curses.wrapper(_curses_browse)
        return result_holder[0]

    except Exception:
        pass

    # Fallback: numbered list (Windows without curses, etc.)
    print("\n  Browse sessions  (enter number to resume, q to cancel)\n")
    for i, s in enumerate(sessions):
        title = (s.get("title") or "").strip()
        preview = (s.get("preview") or "").strip()
        label = title or preview or s["id"]
        if len(label) > 50:
            label = label[:47] + "..."
        last_active = _relative_time(s.get("last_active"))
        src = s.get("source", "")[:6]
        print(f"  {i + 1:>3}. {label:<50}  {last_active:<10}  {src}")

    while True:
        try:
            val = input(f"\n  Select [1-{len(sessions)}]: ").strip()
            if not val or val.lower() in {"q", "quit", "exit"}:
                return None
            idx = int(val) - 1
            if 0 <= idx < len(sessions):
                return sessions[idx]["id"]
            print(f"  Invalid selection. Enter 1-{len(sessions)} or q to cancel.")
        except ValueError:
            print("  Invalid input. Enter a number or q to cancel.")
        except (KeyboardInterrupt, EOFError):
            print()
            return None


def _resolve_last_session(source: str = "cli") -> Optional[str]:
    """Look up the most recently-used session ID for a source."""
    db = None
    try:
        from easybci_lib.state import SessionDB

        db = SessionDB()
        sessions = db.search_sessions(source=source, limit=1)
        return sessions[0]["id"] if sessions else None
    except Exception:
        pass
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
    return None


def _probe_container(cmd: list, backend: str, via_sudo: bool = False):
    """Run a container inspect probe, returning the CompletedProcess.

    Catches TimeoutExpired specifically for a human-readable message;
    all other exceptions propagate naturally.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        label = f"sudo {backend}" if via_sudo else backend
        print(
            f"Error: timed out waiting for {label} to respond.\n"
            f"The {backend} daemon may be unresponsive or starting up.",
            file=sys.stderr,
        )
        sys.exit(1)


def _exec_in_container(container_info: dict, cli_args: list):
    """Replace the current process with a command inside the managed container.

    Probes whether sudo is needed (rootful containers), then os.execvp
    into the container. On success the Python process is replaced entirely
    and the container's exit code becomes the process exit code (OS semantics).
    On failure, OSError propagates naturally.

    Args:
        container_info: dict with backend, container_name, exec_user, easybci_bin
        cli_args: the original CLI arguments (everything after 'easybci')
    """

    backend = container_info["backend"]
    container_name = container_info["container_name"]
    exec_user = container_info["exec_user"]
    easybci_bin = container_info["easybci_bin"]

    runtime = shutil.which(backend)
    if not runtime:
        print(
            f"Error: {backend} not found on PATH. Cannot route to container.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Rootful containers (NixOS systemd service) are invisible to unprivileged
    # users — Podman uses per-user namespaces, Docker needs group access.
    # Probe whether the runtime can see the container; if not, try via sudo.
    sudo_path = None
    probe = _probe_container(
        [runtime, "inspect", "--format", "ok", container_name],
        backend,
    )
    if probe.returncode != 0:
        sudo_path = shutil.which("sudo")
        if sudo_path:
            probe2 = _probe_container(
                [sudo_path, "-n", runtime, "inspect", "--format", "ok", container_name],
                backend,
                via_sudo=True,
            )
            if probe2.returncode != 0:
                print(
                    f"Error: container '{container_name}' not found via {backend}.\n"
                    f"\n"
                    f"The container is likely running as root. Your user cannot see it\n"
                    f"because {backend} uses per-user namespaces. Grant passwordless\n"
                    f"sudo for {backend} — the -n (non-interactive) flag is required\n"
                    f"because a password prompt would hang or break piped commands.\n"
                    f"\n"
                    f"On NixOS:\n"
                    f"\n"
                    f"  security.sudo.extraRules = [{{\n"
                    f'    users = [ "{os.getenv("USER", "your-user")}" ];\n'
                    f'    commands = [{{ command = "{runtime}"; options = [ "NOPASSWD" ]; }}];\n'
                    f"  }}];\n"
                    f"\n"
                    f"Or run: sudo easybci {' '.join(cli_args)}",
                    file=sys.stderr,
                )
                sys.exit(1)
        else:
            print(
                f"Error: container '{container_name}' not found via {backend}.\n"
                f"The container may be running under root. Try: sudo easybci {' '.join(cli_args)}",
                file=sys.stderr,
            )
            sys.exit(1)

    is_tty = sys.stdin.isatty()
    tty_flags = ["-it"] if is_tty else ["-i"]

    env_flags = []
    for var in ("TERM", "COLORTERM", "LANG", "LC_ALL"):
        val = os.environ.get(var)
        if val:
            env_flags.extend(["-e", f"{var}={val}"])

    cmd_prefix = [sudo_path, "-n", runtime] if sudo_path else [runtime]
    exec_cmd = (
        cmd_prefix
        + ["exec"]
        + tty_flags
        + ["-u", exec_user]
        + env_flags
        + [container_name, easybci_bin]
        + cli_args
    )

    os.execvp(exec_cmd[0], exec_cmd)


def _resolve_session_by_name_or_id(name_or_id: str) -> Optional[str]:
    """Resolve a session name (title) or ID to a session ID.

    - If it looks like a session ID (contains underscore + hex), try direct lookup first.
    - Otherwise, treat it as a title and use resolve_session_by_title (auto-latest).
    - Falls back to the other method if the first doesn't match.
    - If the resolved session is a compression root, follow the chain forward
      to the latest continuation. Users who remember the old root ID (e.g.
      from an exit summary printed before the bug fix, or from notes) get
      resumed at the live tip instead of a stale parent with no messages.
    """
    try:
        from easybci_lib.state import SessionDB

        db = SessionDB()

        # Try as exact session ID first
        session = db.get_session(name_or_id)
        resolved_id: Optional[str] = None
        if session:
            resolved_id = session["id"]
        else:
            # Try as title (with auto-latest for lineage)
            resolved_id = db.resolve_session_by_title(name_or_id)

        if resolved_id:
            # Project forward through compression chain so resumes land on
            # the live tip instead of a dead compressed parent.
            try:
                resolved_id = db.get_compression_tip(resolved_id) or resolved_id
            except Exception:
                pass

        db.close()
        return resolved_id
    except Exception:
        pass
    return None


def _read_tui_active_session_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        sid = str(data.get("session_id") or "").strip()
        return sid or None
    except Exception:
        return None


def _print_tui_exit_summary(
    session_id: Optional[str], active_session_file: Optional[str] = None
) -> None:
    """Print a shell-visible epilogue after TUI exits."""
    target = (
        _read_tui_active_session_file(active_session_file)
        or session_id
        or _resolve_last_session(source="tui")
    )
    if not target:
        return

    db = None
    try:
        from easybci_lib.state import SessionDB

        db = SessionDB()
        session = db.get_session(target)
        if not session:
            return

        title = db.get_session_title(target)
        message_count = int(session.get("message_count") or 0)
        if message_count == 0:
            return  # No real conversation — don't show resume info
        input_tokens = int(session.get("input_tokens") or 0)
        output_tokens = int(session.get("output_tokens") or 0)
        cache_read_tokens = int(session.get("cache_read_tokens") or 0)
        cache_write_tokens = int(session.get("cache_write_tokens") or 0)
        reasoning_tokens = int(session.get("reasoning_tokens") or 0)
        total_tokens = (
            input_tokens
            + output_tokens
            + cache_read_tokens
            + cache_write_tokens
            + reasoning_tokens
        )
    except Exception:
        return
    finally:
        if db is not None:
            db.close()

    print()
    print("Resume this session with:")
    print(f"  easybci --tui --resume {target}")
    if title:
        print(f'  easybci --tui -c "{title}"')
    print()
    print(f"Session:        {target}")
    if title:
        print(f"Title:          {title}")
    print(f"Messages:       {message_count}")
    print(
        "Tokens:         "
        f"{total_tokens} (in {input_tokens}, out {output_tokens}, "
        f"cache {cache_read_tokens + cache_write_tokens}, reasoning {reasoning_tokens})"
    )


_NPM_LOCK_RUNTIME_KEYS = frozenset({"ideallyInert", "peer"})
"""Lockfile fields npm writes non-deterministically at install time.

``ideallyInert`` is npm's runtime annotation for packages it skipped installing
(per-platform opt-outs).  ``peer`` is dropped from the hidden ``.package-lock.json``
on dev-dependencies that are *also* declared as peers — the canonical
``package-lock.json`` records the dual role, but npm 9's actualized tree strips
it.  Neither key represents a real skew between what was declared and what was
installed, so we exclude them from the comparison in :func:`_tui_need_npm_install`
to avoid false-positive reinstalls on every launch.
"""


def _tui_need_npm_install(root: Path) -> bool:
    """True when @easybci/ink is missing or node_modules is behind package-lock.json.

    Prebuilt bundle mode: when ``dist/entry.js`` exists and there is no
    ``package-lock.json`` (nix install layout only ships ``dist/`` +
    ``package.json``), skip reinstall entirely — the bundle is self-contained
    and there is nothing to install.

    Compares ``package-lock.json`` against ``node_modules/.package-lock.json``
    (npm's hidden lockfile) by **content**, not mtime: git checkouts and npm
    rewrites can bump the root lockfile's timestamp even when installed deps
    already match, which used to trigger a spurious "Installing TUI
    dependencies" on every launch.

    For each entry in the root lock's ``packages`` map:
      - missing from hidden lock → reinstall (unless the entry is marked
        ``optional`` or ``peer``, which npm may intentionally skip per platform)
      - present but with differing fields (excluding npm-written runtime
        annotations like ``ideallyInert``) → reinstall

    Extra entries that exist only in the hidden lock are ignored — stale
    transitives left over from a removed dependency don't break runtime and
    we'd rather not force a reinstall for them. Falls back to mtime
    comparison if either lockfile is unparseable.
    """
    lock = root / "package-lock.json"
    entry = root / "dist" / "entry.js"
    # Prebuilt self-contained bundle (nix / packaged release): no lockfile
    # shipped, dist/entry.js is the single runtime artefact.
    if entry.is_file() and not lock.is_file():
        return False

    ink = root / "node_modules" / "@easybci" / "ink" / "package.json"
    if not ink.is_file():
        return True
    if not lock.is_file():
        return False
    marker = root / "node_modules" / ".package-lock.json"
    if not marker.is_file():
        return True

    # Compare lockfile contents, not mtimes: git checkouts and npm rewrites
    # can bump the root lockfile timestamp even when installed deps already
    # match. Fall back to mtime when either file is unparseable.
    try:
        wanted = json.loads(lock.read_text(encoding="utf-8")).get("packages") or {}
        installed = json.loads(marker.read_text(encoding="utf-8")).get("packages") or {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return lock.stat().st_mtime > marker.stat().st_mtime

    def comparable(pkg: dict) -> dict:
        return {k: v for k, v in pkg.items() if k not in _NPM_LOCK_RUNTIME_KEYS}

    for name, pkg in wanted.items():
        if not name:
            continue

        if not isinstance(pkg, dict):
            continue

        if name not in installed:
            if pkg.get("optional") or pkg.get("peer"):
                continue
            return True

        if isinstance(installed[name], dict) and comparable(pkg) != comparable(
            installed[name]
        ):
            return True

    return False


def _resolve_node_bin(bin_name: str = "node") -> Optional[str]:
    """Resolve ``node`` or ``npm`` binary with portable ``nodejs_wheel`` support.

    Precedence:
    1. Explicit ``EASYBCI_NODE`` env override (for ``node``)
    2. Bundled ``nodejs-wheel-binaries`` inside the active Python ``venv``
       (native binary directly — zero Python wrapper overhead, works without
       any system Node.js installation!)
    3. System ``PATH`` via ``shutil.which``
    """
    if bin_name == "node":
        env_node = os.environ.get("EASYBCI_NODE")
        if env_node and os.path.isfile(env_node) and os.access(env_node, os.X_OK):
            return env_node

    # Portable Node.js wheel bundled via uv / pyproject.toml
    try:
        from nodejs_wheel import executable as _nw_exec

        root_dir = Path(_nw_exec.ROOT_DIR)
        if os.name == "nt":
            cand = root_dir / (f"{bin_name}.exe" if bin_name == "node" else f"{bin_name}.cmd")
        else:
            cand = root_dir / "bin" / bin_name
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    except Exception:
        pass

    return shutil.which(bin_name)


def _resolve_tui_bundle(tui_dir: Path) -> Optional[tuple[Path, Path]]:
    """Locate the prebuilt TUI single-file bundle ``(entry_js, cwd)``.

    Precedence:
    1. External ``EASYBCI_TUI_DIR/dist/entry.js``
    2. Fresh editable checkout ``easybci_cli/tui/dist/entry.js``
    3. Wheel-packaged bundle ``easybci_cli/tui_dist/entry.js``
    """
    ext_dir = os.environ.get("EASYBCI_TUI_DIR")
    if ext_dir:
        p = Path(ext_dir)
        if (p / "dist" / "entry.js").is_file():
            return p / "dist" / "entry.js", p
    if _tui_dist_is_fresh(tui_dir):
        return tui_dir / "dist" / "entry.js", tui_dir
    pkg_entry = Path(__file__).resolve().parent / "tui_dist" / "entry.js"
    if pkg_entry.is_file():
        return pkg_entry, pkg_entry.parent
    return None


def _ensure_tui_node() -> None:
    """Make sure `node` is discoverable (prefers bundled nodejs-wheel-binaries)."""
    if _resolve_node_bin("node"):
        return
    if os.environ.get("EASYBCI_SKIP_NODE_BOOTSTRAP"):
        return

    helper = PROJECT_ROOT / "scripts" / "lib" / "node-bootstrap.sh"
    if not helper.is_file():
        return

    easybci_home = os.environ.get("EASYBCI_HOME") or str(Path.home() / ".easybci")
    try:
        result = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{helper}" >&2 && ensure_node >&2 && command -v node',
            ],
            env={**os.environ, "EASYBCI_HOME": easybci_home},
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return

    parts = os.environ.get("PATH", "").split(os.pathsep)
    extras: list[Path] = []

    resolved = (result.stdout or "").strip()
    if resolved:
        extras.append(Path(resolved).resolve().parent)

    extras.extend([Path(easybci_home) / "node" / "bin", Path.home() / ".local" / "bin"])

    for extra in extras:
        s = str(extra)
        if extra.is_dir() and s not in parts:
            parts.insert(0, s)
    os.environ["PATH"] = os.pathsep.join(parts)


def _tui_dist_is_fresh(tui_dir: Path) -> bool:
    """Return True if prebuilt dist/entry.js exists and is newer than src/ & package.json."""
    dist_entry = tui_dir / "dist" / "entry.js"
    if not dist_entry.is_file():
        return False
    try:
        dist_mtime = dist_entry.stat().st_mtime
    except OSError:
        return False
    src_dir = tui_dir / "src"
    if not src_dir.is_dir():
        return True
    pkg = tui_dir / "package.json"
    if pkg.is_file():
        try:
            if pkg.stat().st_mtime > dist_mtime:
                return False
        except OSError:
            pass
    for p in src_dir.rglob("*"):
        if p.is_file():
            try:
                if p.stat().st_mtime > dist_mtime:
                    return False
            except OSError:
                continue
    return True


def _make_tui_argv(tui_dir: Path, tui_dev: bool) -> tuple[list[str], Path]:
    """TUI: --dev → tsx src; else prebuilt node entry.js (checkout or packaged wheel)."""
    _ensure_tui_node()

    def _node_bin(bin_name: str) -> str:
        path = _resolve_node_bin(bin_name)
        if not path:
            print(f"{bin_name} not found — run `uv sync --locked` or install Node.js >= 20.")
            sys.exit(1)
        return path

    ext_dir = os.environ.get("EASYBCI_TUI_DIR")
    if tui_dev and ext_dir:
        print(
            f"Error: --dev is incompatible with EASYBCI_TUI_DIR={ext_dir}\n"
            f"The prebuilt TUI has no source code to hot-reload.\n"
            f"Unset EASYBCI_TUI_DIR (e.g. `unset EASYBCI_TUI_DIR`) to use --dev from a checkout.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 1. Prebuilt bundle (external EASYBCI_TUI_DIR, fresh easybci_cli/tui/dist/entry.js,
    #    or wheel-bundled easybci_cli/tui_dist/entry.js): instant launch!
    if not tui_dev:
        resolved = _resolve_tui_bundle(tui_dir)
        if resolved is not None:
            entry_js, launch_cwd = resolved
            node = _node_bin("node")
            return [node, str(entry_js)], launch_cwd

    # 2. Stale/missing dist or --dev: install deps if needed, then build or tsx.
    if _tui_need_npm_install(tui_dir):
        npm = _node_bin("npm")
        if not os.environ.get("EASYBCI_QUIET"):
            print("Installing TUI dependencies…")
        result = subprocess.run(
            [npm, "install", "--silent", "--no-fund", "--no-audit", "--progress=false"],
            cwd=str(tui_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "CI": "1"},
        )
        if result.returncode != 0:
            combined = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
            preview = "\n".join(combined.splitlines()[-30:])
            print("npm install failed.")
            if preview:
                print(preview)
            sys.exit(1)

    if tui_dev:
        tsx = tui_dir / "node_modules" / ".bin" / "tsx"
        if tsx.exists():
            return [str(tsx), "src/entry.tsx"], tui_dir
        npm = _node_bin("npm")
        return [npm, "start"], tui_dir

    # Always rebuild — esbuild is fast and this avoids staleness-edge-case bugs.
    npm = _node_bin("npm")
    result = subprocess.run(
        [npm, "run", "build"],
        cwd=str(tui_dir),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        combined = f"{result.stdout or ''}{result.stderr or ''}".strip()
        preview = "\n".join(combined.splitlines()[-30:])
        print("TUI build failed.")
        if preview:
            print(preview)
        sys.exit(1)

    node = _node_bin("node")
    return [node, str(tui_dir / "dist" / "entry.js")], tui_dir


def _normalize_tui_toolsets(toolsets: object) -> list[str]:
    """Normalize argparse/Fire-style toolset input for the TUI subprocess."""
    try:
        from easybci_cli.oneshot import _normalize_toolsets

        return _normalize_toolsets(toolsets) or []
    except (AttributeError, ImportError):
        if not toolsets:
            return []

        raw_items = [toolsets] if isinstance(toolsets, str) else toolsets
        if not isinstance(raw_items, (list, tuple)):
            raw_items = [raw_items]

        normalized: list[str] = []
        for item in raw_items:
            if isinstance(item, str):
                normalized.extend(part.strip() for part in item.split(","))
            else:
                normalized.append(str(item).strip())

        return [item for item in normalized if item]


def _probe_existing_gateway(port: int, expected_home: str) -> bool:
    """Return True if a live Gateway serving *expected_home* is listening on 127.0.0.1:port."""
    import urllib.request

    url = f"http://127.0.0.1:{port}/health/detailed"
    try:
        with urllib.request.urlopen(url, timeout=0.25) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            gw_home = str(data.get("easybci_home") or "")
            return bool(gw_home) and Path(gw_home).resolve() == Path(expected_home).resolve()
    except Exception:
        return False


def _pick_free_loopback_port(preferred: int = 8642) -> int:
    """Find an unused loopback TCP port starting from *preferred*."""
    import socket as _sk

    for offset in range(0, 64):
        cand = preferred + offset
        with _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM) as s:
            s.setsockopt(_sk.SOL_SOCKET, _sk.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", cand))
                return cand
            except OSError:
                continue
    with _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ensure_tui_gateway(cwd: str, base_env: dict) -> tuple[str, str, Optional[subprocess.Popen]]:
    """Reuse an active Gateway for this EASYBCI_HOME or spawn a dedicated background one.

    Returns ``(gateway_url, api_key, spawned_proc_or_None)``. Never blocks TUI first paint.
    """
    explicit_url = base_env.get("EASYBCI_GATEWAY_URL")
    if explicit_url:
        return explicit_url.rstrip("/"), base_env.get("EASYBCI_GATEWAY_KEY") or base_env.get("API_SERVER_KEY") or "", None

    home_path = get_easybci_home()
    try:
        preferred_port = int(base_env.get("API_SERVER_PORT") or "8642")
    except ValueError:
        preferred_port = 8642

    if _probe_existing_gateway(preferred_port, str(home_path)):
        return (
            f"http://127.0.0.1:{preferred_port}",
            base_env.get("API_SERVER_KEY") or "",
            None,
        )

    import secrets as _secrets

    port = _pick_free_loopback_port(preferred_port)
    token = base_env.get("API_SERVER_KEY") or _secrets.token_urlsafe(24)

    gw_env = dict(base_env)
    gw_env["API_SERVER_ENABLED"] = "true"
    gw_env["API_SERVER_HOST"] = "127.0.0.1"
    gw_env["API_SERVER_PORT"] = str(port)
    gw_env["API_SERVER_KEY"] = token
    gw_env["TERMINAL_CWD"] = cwd
    gw_env["EASYBCI_HOME"] = str(home_path)

    log_dir = home_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "tui_gateway.log", "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "services.gateway.run"],
            cwd=str(PROJECT_ROOT),
            env=gw_env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception:
        log_file.close()
        raise
    finally:
        log_file.close()

    return f"http://127.0.0.1:{port}", token, proc


def _should_use_tui(args) -> bool:
    """Decide whether chat runs the interactive TUI (True) or headless oneshot (False)."""
    if getattr(args, "query", None) or getattr(args, "quiet", False) or getattr(args, "image", None):
        return False
    if getattr(args, "tui", False) or os.environ.get("EASYBCI_TUI") == "1":
        return True
    if os.environ.get("EASYBCI_TUI") == "0":
        return False
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    tui_dir = Path(os.environ.get("EASYBCI_TUI_DIR") or (PROJECT_ROOT / "easybci_cli" / "tui"))
    has_bundle = _resolve_tui_bundle(tui_dir) is not None
    has_node = _resolve_node_bin("node") is not None
    return has_bundle and has_node


def _launch_tui(
    resume_session_id: Optional[str] = None,
    tui_dev: bool = False,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    toolsets: object = None,
    skills: object = None,
    verbose: bool = False,
    quiet: bool = False,
    query: Optional[str] = None,
    image: Optional[str] = None,
    worktree: bool = False,
    checkpoints: bool = False,
    pass_session_id: bool = False,
    max_turns: Optional[int] = None,
    accept_hooks: bool = False,
):
    """Launch the unified TypeScript + Ink TUI embedded in easybci_cli."""
    tui_dir = PROJECT_ROOT / "easybci_cli" / "tui"

    import tempfile

    env = os.environ.copy()
    active_session_fd, active_session_file = tempfile.mkstemp(
        prefix="easybci-tui-active-session-", suffix=".json"
    )
    os.close(active_session_fd)
    env["EASYBCI_TUI_ACTIVE_SESSION_FILE"] = active_session_file
    env["EASYBCI_PYTHON_SRC_ROOT"] = os.environ.get(
        "EASYBCI_PYTHON_SRC_ROOT", str(PROJECT_ROOT)
    )
    env.setdefault("EASYBCI_PYTHON", sys.executable)
    env.setdefault("EASYBCI_CWD", os.getcwd())
    env.setdefault("NODE_ENV", "development" if tui_dev else "production")

    if model:
        env["EASYBCI_MODEL"] = model
        env["EASYBCI_INFERENCE_MODEL"] = model
    if provider:
        env["EASYBCI_TUI_PROVIDER"] = provider
        env["EASYBCI_INFERENCE_PROVIDER"] = provider
    tui_toolsets = _normalize_tui_toolsets(toolsets)
    if tui_toolsets:
        env["EASYBCI_TUI_TOOLSETS"] = ",".join(tui_toolsets)
    if skills:
        if isinstance(skills, (list, tuple)):
            flattened = []
            for item in skills:
                flattened.extend(
                    part.strip() for part in str(item).split(",") if part.strip()
                )
            if flattened:
                env["EASYBCI_TUI_SKILLS"] = ",".join(flattened)
        else:
            value = str(skills).strip()
            if value:
                env["EASYBCI_TUI_SKILLS"] = value
    if query:
        env["EASYBCI_TUI_QUERY"] = query
    if image:
        env["EASYBCI_TUI_IMAGE"] = image
    if checkpoints:
        env["EASYBCI_TUI_CHECKPOINTS"] = "1"
    if pass_session_id:
        env["EASYBCI_TUI_PASS_SESSION_ID"] = "1"
    if max_turns is not None:
        env["EASYBCI_TUI_MAX_TURNS"] = str(max_turns)
    if verbose:
        env["EASYBCI_TUI_TOOL_PROGRESS"] = "verbose"
    elif quiet:
        env["EASYBCI_TUI_TOOL_PROGRESS"] = "off"
    if accept_hooks:
        env["EASYBCI_ACCEPT_HOOKS"] = "1"
    # Guarantee an 8GB V8 heap + exposed GC for the TUI. Default node cap is
    # ~1.5–4GB depending on version and can fatal-OOM on long sessions with
    # large transcripts / reasoning blobs. Token-level merge: respect any
    # user-supplied --max-old-space-size (they may have set it higher) and
    # avoid duplicating --expose-gc.
    _tokens = env.get("NODE_OPTIONS", "").split()
    if not any(t.startswith("--max-old-space-size=") for t in _tokens):
        _tokens.append("--max-old-space-size=8192")
    if "--expose-gc" not in _tokens:
        _tokens.append("--expose-gc")
    env["NODE_OPTIONS"] = " ".join(_tokens)
    if resume_session_id:
        env["EASYBCI_TUI_RESUME"] = resume_session_id

    # Populate default model label and ensure banner cache exists so Frame 0
    # renders the full EasyBCI banner (Available Tools + Available Skills) immediately.
    env.setdefault("EASYBCI_HOME", str(get_easybci_home()))
    if not env.get("EASYBCI_MODEL"):
        try:
            from easybci_cli.config import load_config as _load_cfg
            _mcfg = (_load_cfg() or {}).get("model") or {}
            if isinstance(_mcfg, dict) and _mcfg.get("default"):
                env["EASYBCI_MODEL"] = str(_mcfg["default"])
        except Exception:
            pass
    try:
        from easybci_cli.banner import (
            _display_toolset_name,
            get_available_skills,
            load_banner_cache,
            save_banner_cache,
        )
        if load_banner_cache() is None:
            from easybci_lib.toolsets import TOOLSETS
            ts_map: dict[str, list[str]] = {}
            for ts_name, ts_info in TOOLSETS.items():
                if ts_name in ("all", "easybci-cli", "cli"):
                    continue
                ts_tools = list(ts_info.get("tools") or [])
                if ts_tools:
                    ts_map[_display_toolset_name(ts_name)] = ts_tools
            save_banner_cache(
                toolsets_dict=ts_map,
                skills_by_category=get_available_skills(),
                total_tools=sum(len(v) for v in ts_map.values()),
            )
    except Exception:
        pass

    gateway_proc: Optional[subprocess.Popen] = None
    try:
        gw_url, gw_key, gateway_proc = _ensure_tui_gateway(env["EASYBCI_CWD"], env)
        env["EASYBCI_GATEWAY_URL"] = gw_url
        if gw_key:
            env["EASYBCI_GATEWAY_KEY"] = gw_key
    except Exception as exc:
        print(f"✗ Failed to start EasyBCI gateway for TUI: {exc}", file=sys.stderr)
        sys.exit(1)

    import signal as _signal

    argv, cwd = _make_tui_argv(tui_dir, tui_dev)
    code: Optional[int] = None
    # Ignore SIGINT in the Python wrapper while the TUI owns the terminal so
    # Ctrl+C is handled exclusively by the TUI (clear/cancel/double-press exit)
    # and never triggers a Python KeyboardInterrupt traceback during shutdown.
    prev_sigint = None
    try:
        prev_sigint = _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
    except Exception:
        prev_sigint = None
    try:
        try:
            code = subprocess.call(argv, cwd=str(cwd), env=env)
        except BaseException:
            code = 130

        if code in {0, 130}:
            _print_tui_exit_summary(resume_session_id, active_session_file)
    finally:
        if gateway_proc is not None and gateway_proc.poll() is None:
            try:
                gateway_proc.terminate()
                try:
                    gateway_proc.wait(timeout=1.5)
                except BaseException:
                    gateway_proc.kill()
                    try:
                        gateway_proc.wait(timeout=0.5)
                    except BaseException:
                        pass
            except BaseException:
                pass
        if prev_sigint is not None:
            try:
                _signal.signal(_signal.SIGINT, prev_sigint)
            except Exception:
                pass
        try:
            os.unlink(active_session_file)
        except OSError:
            pass

    sys.exit(code)


def cmd_chat(args):
    """Run interactive chat (TypeScript + Ink TUI in TTY; oneshot for -q / non-TTY)."""
    use_tui = _should_use_tui(args)

    # Resolve --continue into --resume with the latest session or by name
    continue_val = getattr(args, "continue_last", None)
    if continue_val and not getattr(args, "resume", None):
        if isinstance(continue_val, str):
            # -c "session name" — resolve by title or ID
            resolved = _resolve_session_by_name_or_id(continue_val)
            if resolved:
                args.resume = resolved
            else:
                print(f"No session found matching '{continue_val}'.")
                print("Use 'easybci sessions list' to see available sessions.")
                sys.exit(1)
        else:
            # -c with no argument — continue the most recent session
            source = "tui" if use_tui else "cli"
            last_id = _resolve_last_session(source=source)
            if not last_id and source == "tui":
                last_id = _resolve_last_session(source="cli")
            if last_id:
                args.resume = last_id
            else:
                kind = "TUI" if use_tui else "CLI"
                print(f"No previous {kind} session found to continue.")
                sys.exit(1)

    # Resolve --resume by title if it's not a direct session ID
    resume_val = getattr(args, "resume", None)
    if resume_val:
        resolved = _resolve_session_by_name_or_id(resume_val)
        if resolved:
            args.resume = resolved
        # If resolution fails, keep the original value — _init_agent will
        # report "Session not found" with the original input

    # First-run guard: check if any provider is configured before launching
    if not _has_any_provider_configured():
        print()
        print(
            "It looks like EasyBCI isn't configured yet -- no API keys or providers found."
        )
        print()
        print("  Run:  easybci setup")
        print()

        from easybci_cli.setup import (
            is_interactive_stdin,
            print_noninteractive_setup_guidance,
        )

        if not is_interactive_stdin():
            print_noninteractive_setup_guidance(
                "No interactive TTY detected for the first-run setup prompt."
            )
            sys.exit(1)

        try:
            reply = input("Run setup now? [Y/n] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            reply = "n"
        if reply in {"", "y", "yes"}:
            cmd_setup(args)
            return
        print()
        print("You can run 'easybci setup' at any time to configure.")
        sys.exit(1)

    # Start update check in background (runs while other init happens)
    try:
        from easybci_cli.banner import prefetch_update_check

        prefetch_update_check()
    except Exception:
        pass

    # Sync bundled skills on every CLI launch (fast -- skips unchanged skills)
    try:
        from easybci_lib.tools.skills_sync import sync_skills

        sync_skills(quiet=True)
    except Exception:
        pass

    # --yolo: bypass all dangerous command approvals
    if getattr(args, "yolo", False):
        os.environ["EASYBCI_YOLO_MODE"] = "1"

    # --ignore-user-config: make load_cli_config() / load_config() skip the
    # user's ~/.easybci/config.yaml and return built-in defaults. Set BEFORE
    # importing cli (which runs `CLI_CONFIG = load_cli_config()` at module
    # import time). Credentials in .env are still loaded — this flag only
    # ignores behavioral/config settings.
    if getattr(args, "ignore_user_config", False):
        os.environ["EASYBCI_IGNORE_USER_CONFIG"] = "1"

    # --ignore-rules: skip auto-injection of AGENTS.md/SOUL.md/.cursorrules
    # (rules), memory entries, and any preloaded skills coming from user config.
    # Maps to AIAgent(skip_context_files=True, skip_memory=True).
    if getattr(args, "ignore_rules", False):
        os.environ["EASYBCI_IGNORE_RULES"] = "1"

    # --source: tag session source for filtering (e.g. 'tool' for third-party integrations)
    if getattr(args, "source", None):
        os.environ["EASYBCI_SESSION_SOURCE"] = args.source

    if use_tui:
        _launch_tui(
            getattr(args, "resume", None),
            tui_dev=getattr(args, "tui_dev", False),
            model=getattr(args, "model", None),
            provider=getattr(args, "provider", None),
            toolsets=getattr(args, "toolsets", None),
            skills=getattr(args, "skills", None),
            verbose=getattr(args, "verbose", False),
            quiet=getattr(args, "quiet", False),
            query=getattr(args, "query", None),
            image=getattr(args, "image", None),
            worktree=getattr(args, "worktree", False),
            checkpoints=getattr(args, "checkpoints", False),
            pass_session_id=getattr(args, "pass_session_id", False),
            max_turns=getattr(args, "max_turns", None),
            accept_hooks=getattr(args, "accept_hooks", False),
        )
        return

    # Single-query / non-TTY headless path delegates to easybci_cli.oneshot
    query_text = getattr(args, "query", None)
    if not query_text and not sys.stdin.isatty():
        try:
            query_text = sys.stdin.read().strip()
        except Exception:
            query_text = None
    if query_text:
        from easybci_cli.oneshot import run_oneshot

        rc = run_oneshot(
            prompt=query_text,
            model=getattr(args, "model", None),
            provider=getattr(args, "provider", None),
            toolsets=getattr(args, "toolsets", None),
        )
        sys.exit(rc)

    print(
        "Error: interactive TUI requires a TTY and Node.js runtime "
        "(run `uv sync --locked` to install bundled nodejs-wheel-binaries, "
        "or pass `-q '<prompt>'` for non-interactive single-query mode).",
        file=sys.stderr,
    )
    sys.exit(1)


def cmd_gateway(args):
    """Gateway management commands."""
    from easybci_cli.gateway import gateway_command

    gateway_command(args)


def cmd_setup(args):
    """Interactive setup wizard."""
    from easybci_cli.setup import run_setup_wizard

    run_setup_wizard(args)


def cmd_model(args):
    """Select default model — starts with provider selection, then model picker."""
    _require_tty("model")
    select_provider_and_model(args=args)


def _is_profile_api_key_provider(provider_id: str) -> bool:
    """Return True when provider_id maps to a profile with auth_type='api_key'.

    Used as a catch-all in select_provider_and_model() so that new providers
    declared in plugins/model-providers/<name>/ automatically dispatch to _model_flow_api_key_provider
    without requiring an explicit elif branch here.
    """
    try:
        from services.providers import get_provider_profile
        _p = get_provider_profile(provider_id)
        return _p is not None and _p.auth_type == "api_key"
    except Exception:
        return False


def select_provider_and_model(args=None, *, for_aux=False):
    """Core provider selection + model picking logic.

    Shared by ``cmd_model`` (``easybci model``), the setup wizard
    (``setup_model_provider`` in setup.py) and the auxiliary-model pickers
    (``for_aux=True``, via ``_aux_pick_routing``).  Handles the full flow:
    provider picker, credential prompting, model selection, and config
    persistence.

    ``for_aux=True`` hides the main-only menu entries (aux config, remove
    custom provider, "currently active" marker) and skips the post-switch
    ``OPENAI_BASE_URL`` cleanup; the caller captures and restores
    ``model.*``.  Returns the selected provider key, or None on cancel.
    """
    from easybci_cli.auth import (
        resolve_provider,
        AuthError,
        format_auth_error,
    )
    from easybci_cli.config import (
        get_compatible_custom_providers,
        load_config,
        get_env_value,
    )
    from easybci_cli.providers import resolve_provider_full

    config = load_config()
    current_model = config.get("model")
    if isinstance(current_model, dict):
        current_model = current_model.get("default", "")
    current_model = current_model or "(not set)"

    # Read effective provider the same way the CLI does at startup:
    # config.yaml model.provider > env var > auto-detect
    config_provider = None
    model_cfg = config.get("model")
    if isinstance(model_cfg, dict):
        config_provider = model_cfg.get("provider")

    effective_provider = (
        config_provider or os.getenv("EASYBCI_INFERENCE_PROVIDER") or "auto"
    )
    compatible_custom_providers = get_compatible_custom_providers(config)
    active = None
    if effective_provider != "auto":
        active_def = resolve_provider_full(
            effective_provider,
            config.get("providers"),
            compatible_custom_providers,
        )
        if active_def is not None:
            active = active_def.id
        else:
            warning = (
                f"Unknown provider '{effective_provider}'. Check 'easybci model' for "
                "available providers, or run 'easybci doctor' to diagnose config "
                "issues."
            )
            print(f"Warning: {warning} Falling back to auto provider detection.")
    if active is None:
        try:
            active = resolve_provider("auto")
        except AuthError as exc:
            if effective_provider == "auto":
                warning = format_auth_error(exc)
                print(f"Warning: {warning} Falling back to auto provider detection.")
            active = None  # no provider yet; default to first in list

    # Detect custom endpoint
    if active == "openrouter" and get_env_value("OPENAI_BASE_URL"):
        active = "custom"

    from easybci_cli.models import CANONICAL_PROVIDERS, _PROVIDER_LABELS

    provider_labels = dict(_PROVIDER_LABELS)  # derive from canonical list
    active_label = provider_labels.get(active, active) if active else "none"

    if not for_aux:
        print()
        print(f"  Current model:    {current_model}")
        print(f"  Active provider:  {active_label}")
        print()

    # Step 1: Provider selection — flat list from CANONICAL_PROVIDERS
    all_providers = [(p.slug, p.tui_desc) for p in CANONICAL_PROVIDERS]

    def _named_custom_provider_map(cfg) -> dict[str, dict[str, str]]:
        from easybci_cli.config import read_raw_config

        # Build a lookup of raw (un-expanded) api_key templates keyed by a
        # stable identity. We intentionally bypass
        # ``get_compatible_custom_providers(read_raw_config())`` here because
        # its ``_normalize_custom_provider_entry`` step calls ``urlparse()``
        # on ``base_url`` and drops any entry whose ``base_url`` is itself an
        # env-ref template (e.g. ``${NEURALWATT_API_BASE}``). Dropping those
        # entries is exactly how env-ref preservation fails for the user
        # config that motivated this fix.
        raw_api_key_refs: dict[tuple, str] = {}
        raw_cfg = read_raw_config()

        def _record_raw(
            name: str,
            provider_key: str,
            model: str,
            api_key: str,
        ) -> None:
            template = str(api_key or "").strip()
            if "${" not in template:
                return
            name = str(name or "").strip()
            provider_key = str(provider_key or "").strip()
            model = str(model or "").strip()
            # Index by every plausible identity the loaded (expanded) config
            # might present: (name), (name, model), (provider_key), and
            # (provider_key, model). Case-insensitive on name/provider_key so
            # the loaded entry matches regardless of display casing.
            if name:
                raw_api_key_refs.setdefault((name.lower(),), template)
                raw_api_key_refs.setdefault((name.lower(), model), template)
            if provider_key:
                raw_api_key_refs.setdefault((provider_key.lower(),), template)
                raw_api_key_refs.setdefault((provider_key.lower(), model), template)

        raw_list = raw_cfg.get("custom_providers")
        if isinstance(raw_list, list):
            for raw_entry in raw_list:
                if not isinstance(raw_entry, dict):
                    continue
                _record_raw(
                    raw_entry.get("name", ""),
                    "",
                    raw_entry.get("model", "") or raw_entry.get("default_model", ""),
                    raw_entry.get("api_key", ""),
                )
        raw_providers = raw_cfg.get("providers")
        if isinstance(raw_providers, dict):
            for raw_key, raw_entry in raw_providers.items():
                if not isinstance(raw_entry, dict):
                    continue
                _record_raw(
                    raw_entry.get("name", "") or raw_key,
                    raw_key,
                    raw_entry.get("model", "") or raw_entry.get("default_model", ""),
                    raw_entry.get("api_key", ""),
                )

        def _lookup_ref(name: str, provider_key: str, model: str) -> str:
            name_lc = str(name or "").strip().lower()
            pkey_lc = str(provider_key or "").strip().lower()
            model = str(model or "").strip()
            for identity in (
                (pkey_lc, model),
                (pkey_lc,),
                (name_lc, model),
                (name_lc,),
            ):
                if identity[0] and identity in raw_api_key_refs:
                    return raw_api_key_refs[identity]
            return ""

        custom_provider_map = {}
        for entry in get_compatible_custom_providers(cfg):
            if not isinstance(entry, dict):
                continue
            name = (entry.get("name") or "").strip()
            base_url = (entry.get("base_url") or "").strip()
            if not name or not base_url:
                continue
            key = "custom:" + name.lower().replace(" ", "-")
            provider_key = (entry.get("provider_key") or "").strip()
            if provider_key:
                try:
                    resolve_provider(provider_key)
                except AuthError:
                    key = provider_key
            custom_provider_map[key] = {
                "name": name,
                "base_url": base_url,
                "api_key": entry.get("api_key", ""),
                "key_env": entry.get("key_env", ""),
                "model": entry.get("model", ""),
                "api_mode": entry.get("api_mode", ""),
                "provider_key": provider_key,
                "api_key_ref": _lookup_ref(name, provider_key, entry.get("model", "")),
            }
        return custom_provider_map

    # Add user-defined custom providers from config.yaml
    _custom_provider_map = _named_custom_provider_map(
        config
    )  # key → {name, base_url, api_key}
    for key, provider_info in _custom_provider_map.items():
        name = provider_info["name"]
        base_url = provider_info["base_url"]
        short_url = base_url.replace("https://", "").replace("http://", "").rstrip("/")
        saved_model = provider_info.get("model", "")
        model_hint = f" — {saved_model}" if saved_model else ""
        all_providers.append((key, f"{name} ({short_url}){model_hint}"))

    # Build the menu
    ordered = []
    default_idx = 0
    for key, label in all_providers:
        if active and key == active and not for_aux:
            ordered.append((key, f"{label}  ← currently active"))
            default_idx = len(ordered) - 1
        else:
            ordered.append((key, label))

    ordered.append(("custom", "Custom endpoint (enter URL manually)"))
    _has_saved_custom_list = isinstance(config.get("custom_providers"), list) and bool(
        config.get("custom_providers")
    )
    if _has_saved_custom_list and not for_aux:
        ordered.append(("remove-custom", "Remove a saved custom provider"))
    if not for_aux:
        ordered.append(("aux-config", "Configure auxiliary models..."))
    ordered.append(("cancel", "Back" if for_aux else "Leave unchanged"))

    provider_idx = _prompt_provider_choice(
        [label for _, label in ordered],
        default=default_idx,
    )
    if provider_idx is None or ordered[provider_idx][0] == "cancel":
        print("No change.")
        return None

    selected_provider = ordered[provider_idx][0]

    if selected_provider == "aux-config":
        _aux_config_menu()
        return None

    # Step 2: Provider-specific setup + model selection
    if selected_provider == "openrouter":
        _model_flow_openrouter(config, current_model)
    elif selected_provider == "ai-gateway":
        _model_flow_ai_gateway(config, current_model)
    elif selected_provider == "qwen-oauth":
        _model_flow_qwen_oauth(config, current_model)
    elif selected_provider == "minimax-oauth":
        _model_flow_minimax_oauth(config, current_model, args=args)
    elif selected_provider == "custom":
        _model_flow_custom(config)
    elif (
        selected_provider.startswith("custom:")
        or selected_provider in _custom_provider_map
    ):
        provider_info = _named_custom_provider_map(load_config()).get(selected_provider)
        if provider_info is None:
            print(
                "Warning: the selected saved custom provider is no longer available. "
                "It may have been removed from config.yaml. No change."
            )
            return None
        _model_flow_named_custom(config, provider_info)
    elif selected_provider == "remove-custom":
        _remove_custom_provider(config)
    elif selected_provider == "anthropic":
        _model_flow_anthropic(config, current_model)
    elif selected_provider == "kimi-coding":
        _model_flow_kimi(config, current_model)
    elif selected_provider == "stepfun":
        _model_flow_stepfun(config, current_model)
    elif selected_provider in {
        "gemini",
        "deepseek",
        "xai",
        "zai",
        "kimi-coding-cn",
        "minimax",
        "minimax-cn",
        "kilocode",
        "opencode-zen",
        "opencode-go",
        "alibaba",
        "huggingface",
        "xiaomi",
        "arcee",
        "gmi",
        "nvidia",
        "tencent-tokenhub",
        "lmstudio",
    } or _is_profile_api_key_provider(selected_provider):
        _model_flow_api_key_provider(config, selected_provider, current_model)

    # ── Post-switch cleanup: clear stale OPENAI_BASE_URL ──────────────
    # When the user switches to a named provider (anything except "custom"),
    # a leftover OPENAI_BASE_URL in ~/.easybci/.env can poison auxiliary
    # clients that use provider:auto. Clear it proactively.
    if for_aux:
        return selected_provider
    if selected_provider not in {
        "custom",
        "cancel",
        "remove-custom",
    } and not selected_provider.startswith("custom:"):
        _clear_stale_openai_base_url()
    return selected_provider


def _clear_stale_openai_base_url():
    """Remove OPENAI_BASE_URL from ~/.easybci/.env if the active provider is not 'custom'.

    After a provider switch, a leftover OPENAI_BASE_URL causes auxiliary
    clients (compression, vision, delegation) with provider:auto to route
    requests to the old custom endpoint instead of the newly selected
    provider.
    """
    from easybci_cli.config import get_env_value, save_env_value, load_config

    cfg = load_config()
    model_cfg = cfg.get("model", {})
    if isinstance(model_cfg, dict):
        provider = (model_cfg.get("provider") or "").strip().lower()
    else:
        provider = ""

    if provider == "custom" or not provider:
        return  # custom provider legitimately uses OPENAI_BASE_URL

    stale_url = get_env_value("OPENAI_BASE_URL")
    if stale_url:
        save_env_value("OPENAI_BASE_URL", "")
        print(
            f"Cleared stale OPENAI_BASE_URL from .env (was: {stale_url[:40]}...)"
            if len(stale_url) > 40
            else f"Cleared stale OPENAI_BASE_URL from .env (was: {stale_url})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Auxiliary model configuration
#
# EasyBCI uses lightweight "auxiliary" models for side tasks (vision analysis,
# context compression, web extraction, session search, etc.). Each task has
# its own provider+model pair in config.yaml under `auxiliary.<task>`.
#
# The UI lives behind "Configure auxiliary models..." at the bottom of the
# `easybci model` provider picker and in the setup wizard. Picking a model
# for an aux task runs the same flow as the main model (`_aux_pick_routing`).
# ─────────────────────────────────────────────────────────────────────────────

# (task_key, display_name, short_description)
_AUX_TASKS: list[tuple[str, str, str]] = [
    ("vision", "Vision", "image/screenshot analysis"),
    ("compression", "Compression", "context summarization"),
    ("web_extract", "Web extract", "web page summarization"),
    ("session_search", "Session search", "past-conversation recall"),
    ("approval", "Approval", "smart command approval"),
    ("mcp", "MCP", "MCP tool reasoning"),
    ("title_generation", "Title generation", "session titles"),
    ("skills_hub", "Skills hub", "skills search/install"),
    ("curator", "Curator", "skill-usage review pass"),
    ("triage_specifier", "Triage specifier", "reserved aux slot (templated to compression)"),
]

# Sanity check: keys must be unique. The list is consulted by per-task
# pickers, the apply-to-all writer, and the setup wizard — a duplicate
# would silently double-write and over-report counts.
assert len({_k for _k, _, _ in _AUX_TASKS}) == len(_AUX_TASKS), (
    "_AUX_TASKS contains duplicate task keys"
)


def _format_aux_current(task_cfg: dict) -> str:
    """Render the current aux config for display in the task menu."""
    if not isinstance(task_cfg, dict):
        return "auto"
    base_url = str(task_cfg.get("base_url") or "").strip()
    provider = str(task_cfg.get("provider") or "auto").strip() or "auto"
    model = str(task_cfg.get("model") or "").strip()
    if base_url:
        short = base_url.replace("https://", "").replace("http://", "").rstrip("/")
        return f"custom ({short})" + (f" · {model}" if model else "")
    if provider == "auto":
        return "auto" + (f" · {model}" if model else "")
    if model:
        return f"{provider} · {model}"
    return provider


def _write_aux_routing(entry: dict, routing: dict) -> None:
    """Write the routing fields of one aux slot; other keys stay untouched."""
    entry["provider"] = routing.get("provider", "auto") or "auto"
    entry["model"] = routing.get("model", "") or ""
    entry["base_url"] = routing.get("base_url", "") or ""
    entry["api_key"] = routing.get("api_key", "") or ""
    if routing.get("api_mode"):
        entry["api_mode"] = routing["api_mode"]
    else:
        entry.pop("api_mode", None)


def _save_aux_choice(
    task: str,
    *,
    provider: str,
    model: str = "",
    base_url: str = "",
    api_key: str = "",
    api_mode: str = "",
) -> None:
    """Persist an auxiliary task's provider/model to config.yaml.

    Only writes the routing fields — timeout, download_timeout, and any
    other task-specific settings are preserved untouched. The main model
    config (``model.default``/``model.provider``) is never modified.
    """
    from easybci_cli.config import load_config, save_config

    cfg = load_config()
    aux = cfg.setdefault("auxiliary", {})
    if not isinstance(aux, dict):
        aux = {}
        cfg["auxiliary"] = aux
    entry = aux.setdefault(task, {})
    if not isinstance(entry, dict):
        entry = {}
        aux[task] = entry
    _write_aux_routing(entry, {
        "provider": provider, "model": model, "base_url": base_url,
        "api_key": api_key, "api_mode": api_mode,
    })
    save_config(cfg)


def _aux_apply_routing_to_all_tasks(
    routing: dict,
    *,
    exclude: list[str] | None = None,
) -> int:
    """Write `routing` to every task in _AUX_TASKS except those in `exclude`.

    Single save_config() call — atomic from the user's POV. Returns the
    number of tasks written. Used by setup wizard's `_setup_aux_general`
    so one provider+model choice fans out to all general aux slots
    (vision is excluded — it has its own picker).
    """
    from easybci_cli.config import load_config, save_config

    exclude_set = set(exclude or [])
    known_keys = {task_key for task_key, _, _ in _AUX_TASKS}
    unknown = exclude_set - known_keys
    if unknown:
        # Typo in caller — log it but proceed (the exclude is a no-op
        # for keys not in _AUX_TASKS, so this is informational only).
        logger.debug(
            "_aux_apply_routing_to_all_tasks: exclude contains unknown task keys: %s",
            sorted(unknown),
        )
    cfg = load_config()
    aux = cfg.setdefault("auxiliary", {})
    if not isinstance(aux, dict):
        aux = {}
        cfg["auxiliary"] = aux
    count = 0
    for task_key, _name, _desc in _AUX_TASKS:
        if task_key in exclude_set:
            continue
        entry = aux.setdefault(task_key, {})
        if not isinstance(entry, dict):
            entry = {}
            aux[task_key] = entry
        _write_aux_routing(entry, routing)
        count += 1
    save_config(cfg)
    return count


def _reset_aux_to_auto() -> int:
    """Reset every known aux task back to auto/empty. Returns number reset."""
    from easybci_cli.config import load_config, save_config

    cfg = load_config()
    aux = cfg.setdefault("auxiliary", {})
    if not isinstance(aux, dict):
        aux = {}
        cfg["auxiliary"] = aux
    count = 0
    for task, _name, _desc in _AUX_TASKS:
        entry = aux.setdefault(task, {})
        if not isinstance(entry, dict):
            entry = {}
            aux[task] = entry
        changed = False
        if entry.get("provider") not in {None, "", "auto"}:
            entry["provider"] = "auto"
            changed = True
        for field in ("model", "base_url", "api_key"):
            if entry.get(field):
                entry[field] = ""
                changed = True
        # Preserve timeout/download_timeout — those are user-tuned, not routing
        if changed:
            count += 1
    save_config(cfg)
    return count


def _aux_config_menu() -> None:
    """Top-level auxiliary-model picker — choose a task to configure.

    Loops until the user picks "Back" so multiple tasks can be configured
    without returning to the main provider menu.
    """
    from easybci_cli.config import load_config

    while True:
        cfg = load_config()
        aux = cfg.get("auxiliary", {}) if isinstance(cfg.get("auxiliary"), dict) else {}

        print()
        print("  Auxiliary models — side-task routing")
        print()
        print("  Side tasks (vision, compression, web extraction, etc.) default")
        print('  to your main chat model.  "auto" means "use my main model" —')
        print("  EasyBCI only falls back to a lightweight backend (OpenRouter,")
        print("  BCI Team Portal) if the main model is unavailable.  Override a")
        print("  task below if you want it pinned to a specific provider/model.")
        print()

        # Build the task menu with current settings inline
        name_col = max(len(name) for _, name, _ in _AUX_TASKS) + 2
        desc_col = max(len(desc) for _, _, desc in _AUX_TASKS) + 4
        entries: list[tuple[str, str]] = []
        for task_key, name, desc in _AUX_TASKS:
            task_cfg = (
                aux.get(task_key, {}) if isinstance(aux.get(task_key), dict) else {}
            )
            current = _format_aux_current(task_cfg)
            label = (
                f"{name.ljust(name_col)}{('(' + desc + ')').ljust(desc_col)}{current}"
            )
            entries.append((task_key, label))
        entries.append(("__reset__", "Reset all to auto"))
        entries.append(("__back__", "Back"))

        idx = _prompt_provider_choice(
            [label for _, label in entries],
            default=0,
        )
        if idx is None:
            return
        key = entries[idx][0]
        if key == "__back__":
            return
        if key == "__reset__":
            n = _reset_aux_to_auto()
            if n:
                print(f"Reset {n} auxiliary task(s) to auto.")
            else:
                print("All auxiliary tasks were already set to auto.")
            print()
            continue
        # Otherwise configure the specific task
        _aux_select_for_task(key)


def _aux_select_for_task(task: str) -> None:
    """Pick a provider + model for a single auxiliary task and persist it.

    `_aux_pick_routing` runs the main-model flow; `_save_aux_choice`
    writes one task slot.
    """
    from easybci_cli.config import load_config

    display_name = next((name for key, name, _ in _AUX_TASKS if key == task), task)
    cfg = load_config()
    aux = cfg.get("auxiliary", {}) if isinstance(cfg.get("auxiliary"), dict) else {}
    task_cfg = aux.get(task, {}) if isinstance(aux.get(task), dict) else {}

    routing = _aux_pick_routing(
        title=f"Configure {display_name} — current: {_format_aux_current(task_cfg)}",
        require_vision_capable=(task == "vision"),
    )
    if routing is None:
        return

    _save_aux_choice(task, **routing)
    print(f"{display_name}: {_format_aux_current(routing)}")


_AUX_RESTORED_ENV = ("OPENAI_BASE_URL", "OPENAI_API_KEY")


def _aux_routing_from_model_section(model_cfg: dict, before: dict) -> dict:
    """Turn the ``model`` section the main flow wrote into an aux routing dict.

    Custom endpoints carry their URL/key/api_mode; named providers keep
    only slug + model so the aux client resolves their credentials the
    same way the main model does.
    """
    provider = str(model_cfg.get("provider") or "").strip() or "auto"
    model = str(model_cfg.get("default") or "").strip()
    base_url = str(model_cfg.get("base_url") or "").strip()
    api_mode = str(model_cfg.get("api_mode") or "").strip()
    if provider == "custom":
        # "Endpoint saved" without a model name leaves the previous main
        # model in ``default`` — don't inherit it for a different endpoint.
        if model == str(before.get("default") or "").strip() and base_url != str(
            before.get("base_url") or ""
        ).strip():
            model = ""
        return {
            "provider": "custom",
            "model": model,
            "base_url": base_url,
            "api_key": str(model_cfg.get("api_key") or "").strip(),
            "api_mode": api_mode,
        }
    return {
        "provider": provider,
        "model": model,
        "base_url": "",
        "api_key": "",
        "api_mode": api_mode,
    }


def _aux_pick_routing(
    *,
    title: str,
    require_vision_capable: bool = False,
) -> dict | None:
    """Run the main-model flow for an auxiliary slot; return its routing.

    Same provider menu, credential prompts, endpoint probing and model
    picker as ``easybci model`` (``select_provider_and_model(for_aux=True)``).
    The flow writes ``model.*`` / auth.json / ``OPENAI_*`` as usual; the
    result is captured and those main-model values are restored — also on
    error or cancel.  Provider credentials and saved ``custom_providers``
    entries are shared per provider and kept.

    Returned dict shape:
      {"provider", "model", "base_url", "api_key", "api_mode"}
    """
    import copy

    from easybci_agent.auxiliary_client import _PROVIDERS_WITHOUT_VISION
    from easybci_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store
    from easybci_cli.cli_output import print_warning
    from easybci_cli.config import (
        get_config_path,
        load_env,
        read_raw_config,
        remove_env_value,
        save_config,
        save_env_value,
    )

    def _config_stamp() -> tuple:
        # Inode too: saves are atomic renames, and mtime alone is coarse.
        try:
            st = get_config_path().stat()
            return (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return ()

    before_model = copy.deepcopy(read_raw_config().get("model"))
    before_stamp = _config_stamp()
    with _auth_store_lock():
        before_active = _load_auth_store().get("active_provider")
    before_env_file = {k: load_env().get(k) for k in _AUX_RESTORED_ENV}
    before_environ = {k: os.environ.get(k) for k in _AUX_RESTORED_ENV}

    print()
    print(f"  {title}")

    selected = None
    after_model = None
    try:
        selected = select_provider_and_model(for_aux=True)
        after_model = copy.deepcopy(read_raw_config().get("model"))
    finally:
        rewritten = _config_stamp() != before_stamp
        if rewritten:
            cfg = read_raw_config()
            if before_model is None:
                cfg.pop("model", None)
            else:
                cfg["model"] = copy.deepcopy(before_model)
            save_config(cfg)
        with _auth_store_lock():
            store = _load_auth_store()
            if store.get("active_provider") != before_active:
                store["active_provider"] = before_active
                _save_auth_store(store)
        for key in _AUX_RESTORED_ENV:
            file_val = before_env_file[key]
            if load_env().get(key) != file_val:
                if file_val is None:
                    remove_env_value(key)
                else:
                    save_env_value(key, file_val)
            environ_val = before_environ[key]
            if environ_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = environ_val

    if selected is None or not rewritten or not isinstance(after_model, dict):
        return None
    before = before_model if isinstance(before_model, dict) else {}
    routing = _aux_routing_from_model_section(after_model, before)
    if require_vision_capable and routing["provider"] in _PROVIDERS_WITHOUT_VISION:
        print_warning(
            f"Provider '{routing['provider']}' does not accept image input — "
            "vision calls will fail. You can change this later via "
            "`easybci model → Configure auxiliary models → Vision`."
        )
    return routing


def _prompt_provider_choice(choices, *, default=0):
    """Show provider selection menu with curses arrow-key navigation.

    Falls back to a numbered list when curses is unavailable (e.g. piped
    stdin, non-TTY environments).  Returns the selected index, or None
    if the user cancels.
    """
    try:
        from easybci_cli.setup import _curses_prompt_choice

        idx = _curses_prompt_choice("Select provider:", choices, default)
        if idx >= 0:
            print()
            return idx
    except Exception:
        pass

    # Fallback: numbered list
    print("Select provider:")
    for i, c in enumerate(choices, 1):
        marker = "→" if i - 1 == default else " "
        print(f"  {marker} {i}. {c}")
    print()
    while True:
        try:
            val = input(f"Choice [1-{len(choices)}] ({default + 1}): ").strip()
            if not val:
                return default
            idx = int(val) - 1
            if 0 <= idx < len(choices):
                return idx
            print(f"Please enter 1-{len(choices)}")
        except ValueError:
            print("Please enter a number")
        except (KeyboardInterrupt, EOFError):
            print()
            return None


def _model_flow_openrouter(config, current_model=""):
    """OpenRouter provider: ensure API key, then pick model."""
    from easybci_cli.auth import (
        ProviderConfig,
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import get_env_value

    # Route through _prompt_api_key so users can replace a stale/broken key
    # in-flow (K/R/C) instead of having to edit ~/.easybci/.env by hand. The
    # previous bypass-when-key-exists branch left no way to recover from a
    # bad paste short of re-running `easybci setup` from scratch. OpenRouter
    # isn't in PROVIDER_REGISTRY so we synthesize a minimal pconfig.
    pconfig = ProviderConfig(
        id="openrouter",
        name="OpenRouter",
        auth_type="api_key",
        api_key_env_vars=("OPENROUTER_API_KEY",),
    )
    existing_key = get_env_value("OPENROUTER_API_KEY") or ""
    if not existing_key:
        print("Get one at: https://openrouter.ai/keys")
        print()
    _resolved, abort = _prompt_api_key(pconfig, existing_key, provider_id="openrouter")
    if abort:
        return

    from easybci_cli.models import model_ids, get_pricing_for_provider

    openrouter_models = model_ids(force_refresh=True)

    # Fetch live pricing (non-blocking — returns empty dict on failure)
    pricing = get_pricing_for_provider("openrouter", force_refresh=True)

    selected = _prompt_model_selection(
        openrouter_models, current_model=current_model, pricing=pricing
    )
    if selected:
        _save_model_choice(selected)

        # Update config provider and deactivate any OAuth provider
        from easybci_cli.config import load_config, save_config

        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = "openrouter"
        model["base_url"] = OPENROUTER_BASE_URL
        model["api_mode"] = "chat_completions"
        save_config(cfg)
        deactivate_provider()
        print(f"Default model set to: {selected} (via OpenRouter)")
    else:
        print("No change.")


def _model_flow_ai_gateway(config, current_model=""):
    """Vercel AI Gateway provider: ensure API key, then pick model with pricing."""
    from easybci_cli.auth import (
        PROVIDER_REGISTRY,
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import get_env_value

    # Route through _prompt_api_key so users can replace a stale/broken key
    # in-flow (K/R/C) instead of having to edit ~/.easybci/.env by hand.
    pconfig = PROVIDER_REGISTRY["ai-gateway"]
    existing_key = get_env_value("AI_GATEWAY_API_KEY") or ""
    if not existing_key:
        print(
            "Create API key here: https://vercel.com/d?to=%2F%5Bteam%5D%2F%7E%2Fai-gateway&title=AI+Gateway"
        )
        print("Add a payment method to get $5 in free credits.")
        print()
    _resolved, abort = _prompt_api_key(pconfig, existing_key, provider_id="ai-gateway")
    if abort:
        return

    from easybci_cli.models import ai_gateway_model_ids, get_pricing_for_provider

    models_list = ai_gateway_model_ids(force_refresh=True)
    pricing = get_pricing_for_provider("ai-gateway", force_refresh=True)

    selected = _prompt_model_selection(
        models_list, current_model=current_model, pricing=pricing
    )
    if selected:
        _save_model_choice(selected)

        from easybci_cli.config import load_config, save_config

        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = "ai-gateway"
        model["base_url"] = AI_GATEWAY_BASE_URL
        model["api_mode"] = "chat_completions"
        save_config(cfg)
        deactivate_provider()
        print(f"Default model set to: {selected} (via Vercel AI Gateway)")
    else:
        print("No change.")


_DEFAULT_QWEN_PORTAL_MODELS = [
    "qwen3-coder-plus",
    "qwen3-coder",
]


def _model_flow_qwen_oauth(_config, current_model=""):
    """Qwen OAuth provider: reuse local Qwen CLI login, then pick model."""
    from easybci_cli.auth import (
        get_qwen_auth_status,
        resolve_qwen_runtime_credentials,
        _prompt_model_selection,
        _save_model_choice,
        _update_config_for_provider,
        DEFAULT_QWEN_BASE_URL,
    )
    from easybci_cli.models import fetch_api_models

    status = get_qwen_auth_status()
    if not status.get("logged_in"):
        print("Not logged into Qwen CLI OAuth.")
        print("Run: qwen auth qwen-oauth")
        auth_file = status.get("auth_file")
        if auth_file:
            print(f"Expected credentials file: {auth_file}")
        if status.get("error"):
            print(f"Error: {status.get('error')}")
        return

    # Try live model discovery, fall back to curated list.
    models = None
    try:
        creds = resolve_qwen_runtime_credentials(refresh_if_expiring=True)
        models = fetch_api_models(creds["api_key"], creds["base_url"])
    except Exception:
        pass
    if not models:
        models = list(_DEFAULT_QWEN_PORTAL_MODELS)

    default = current_model or (models[0] if models else "qwen3-coder-plus")
    selected = _prompt_model_selection(models, current_model=default)
    if selected:
        _save_model_choice(selected)
        _update_config_for_provider("qwen-oauth", DEFAULT_QWEN_BASE_URL)
        print(f"Default model set to: {selected} (via Qwen OAuth)")
    else:
        print("No change.")


def _model_flow_minimax_oauth(config, current_model="", args=None):
    """MiniMax OAuth provider: ensure logged in, then pick model."""
    from easybci_cli.auth import (
        get_provider_auth_state,
        _prompt_model_selection,
        _save_model_choice,
        _update_config_for_provider,
        resolve_minimax_oauth_runtime_credentials,
        AuthError,
        format_auth_error,
        _login_minimax_oauth,
        PROVIDER_REGISTRY,
    )

    state = get_provider_auth_state("minimax-oauth")
    if not state or not state.get("access_token"):
        print("Not logged into MiniMax. Starting OAuth login...")
        print()
        try:
            mock_args = argparse.Namespace(
                region=getattr(args, "region", None) or "global",
                no_browser=bool(getattr(args, "no_browser", False)),
                timeout=getattr(args, "timeout", None) or 15.0,
            )
            _login_minimax_oauth(mock_args, PROVIDER_REGISTRY["minimax-oauth"])
        except SystemExit:
            print("Login cancelled or failed.")
            return
        except Exception as exc:
            print(f"Login failed: {exc}")
            return

    try:
        creds = resolve_minimax_oauth_runtime_credentials()
    except AuthError as exc:
        print(format_auth_error(exc))
        return

    from easybci_cli.models import _PROVIDER_MODELS

    model_ids = _PROVIDER_MODELS.get("minimax-oauth", [])
    selected = _prompt_model_selection(model_ids, current_model)
    if not selected:
        return
    _save_model_choice(selected)
    _update_config_for_provider("minimax-oauth", creds["base_url"])
    print(f"\u2713 Using MiniMax model: {selected}")


def _model_flow_custom(config):
    """Custom endpoint: collect URL, API key, and model name.

    Automatically saves the endpoint to ``custom_providers`` in config.yaml
    so it appears in the provider menu on subsequent runs.
    """
    from easybci_cli.auth import _save_model_choice, deactivate_provider
    from easybci_cli.config import get_env_value, load_config, save_config

    current_url = get_env_value("OPENAI_BASE_URL") or ""
    current_key = get_env_value("OPENAI_API_KEY") or ""

    print("Custom OpenAI-compatible endpoint configuration:")
    if current_url:
        print(f"  Current URL: {current_url}")
    if current_key:
        print(f"  Current key: {current_key[:8]}...")
    print()

    try:
        base_url = input(
            f"API base URL [{current_url or 'e.g. https://api.example.com/v1'}]: "
        ).strip()
        import getpass

        api_key = getpass.getpass(
            f"API key [{current_key[:8] + '...' if current_key else 'optional'}]: "
        ).strip()
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return

    if not base_url and not current_url:
        print("No URL provided. Cancelled.")
        return

    # Validate URL format
    effective_url = base_url or current_url
    if not effective_url.startswith(("http://", "https://")):
        print(f"Invalid URL: {effective_url} (must start with http:// or https://)")
        return

    effective_key = api_key or current_key

    # Hint: most local model servers (Ollama, vLLM, llama.cpp) require /v1
    # in the base URL for OpenAI-compatible chat completions.  Prompt the
    # user if the URL looks like a local server without /v1.
    _url_lower = effective_url.rstrip("/").lower()
    _looks_local = any(
        h in _url_lower
        for h in ("localhost", "127.0.0.1", "0.0.0.0", ":11434", ":8080", ":5000")
    )
    if _looks_local and not _url_lower.endswith("/v1"):
        print()
        print(f"  Hint: Did you mean to add /v1 at the end?")
        print(f"  Most local model servers (Ollama, vLLM, llama.cpp) require it.")
        print(f"  e.g. {effective_url.rstrip('/')}/v1")
        try:
            _add_v1 = input("  Add /v1? [Y/n]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            _add_v1 = "n"
        if _add_v1 in {"", "y", "yes"}:
            effective_url = effective_url.rstrip("/") + "/v1"
            if base_url:
                base_url = effective_url
            print(f"  Updated URL: {effective_url}")
        print()

    from easybci_cli.models import probe_api_models

    probe = probe_api_models(effective_key, effective_url)
    if probe.get("used_fallback") and probe.get("resolved_base_url"):
        print(
            f"Warning: endpoint verification worked at {probe['resolved_base_url']}/models, "
            f"not the exact URL you entered. Saving the working base URL instead."
        )
        effective_url = probe["resolved_base_url"]
        if base_url:
            base_url = effective_url
    elif probe.get("models") is not None:
        print(
            f"Verified endpoint via {probe.get('probed_url')} "
            f"({len(probe.get('models') or [])} model(s) visible)"
        )
    else:
        print(
            f"Warning: could not verify this endpoint via {probe.get('probed_url')}. "
            f"EasyBCI will still save it."
        )
        if probe.get("suggested_base_url"):
            suggested = probe["suggested_base_url"]
            if suggested.endswith("/v1"):
                print(
                    f"  If this server expects /v1 in the path, try base URL: {suggested}"
                )
            else:
                print(f"  If /v1 should not be in the base URL, try: {suggested}")

    # Prompt for API compatibility mode explicitly so Responses-API-compatible
    # custom providers don't silently fall back to chat_completions.
    current_model_cfg = config.get("model")
    current_api_mode = ""
    if isinstance(current_model_cfg, dict):
        current_api_mode = str(current_model_cfg.get("api_mode") or "").strip()
    api_mode = _prompt_custom_api_mode_selection(
        effective_url,
        current_api_mode=current_api_mode,
    )
    if api_mode:
        print(f"  API mode: {api_mode}")
    else:
        print("  API mode: auto-detect")

    # Select model — use probe results when available, fall back to manual input
    model_name = ""
    detected_models = probe.get("models") or []
    try:
        if len(detected_models) == 1:
            print(f"  Detected model: {detected_models[0]}")
            confirm = input("  Use this model? [Y/n]: ").strip().lower()
            if confirm in {"", "y", "yes"}:
                model_name = detected_models[0]
            else:
                model_name = input("Model name (e.g. gpt-4, llama-3-70b): ").strip()
        elif len(detected_models) > 1:
            print("  Available models:")
            for i, m in enumerate(detected_models, 1):
                print(f"    {i}. {m}")
            pick = input(
                f"  Select model [1-{len(detected_models)}] or type name: "
            ).strip()
            if pick.isdigit() and 1 <= int(pick) <= len(detected_models):
                model_name = detected_models[int(pick) - 1]
            elif pick:
                model_name = pick
        else:
            model_name = input("Model name (e.g. gpt-4, llama-3-70b): ").strip()

        context_length_str = input(
            "Context length in tokens [leave blank for auto-detect]: "
        ).strip()

        # Prompt for a display name — shown in the provider menu on future runs
        default_name = _auto_provider_name(effective_url)
        display_name = input(f"Display name [{default_name}]: ").strip() or default_name
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return

    context_length = None
    if context_length_str:
        try:
            context_length = int(
                context_length_str.replace(",", "")
                .replace("k", "000")
                .replace("K", "000")
            )
            if context_length <= 0:
                context_length = None
        except ValueError:
            print(f"Invalid context length: {context_length_str} — will auto-detect.")
            context_length = None

    if model_name:
        _save_model_choice(model_name)

        # Update config and deactivate any OAuth provider
        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = "custom"
        model["base_url"] = effective_url
        if effective_key:
            model["api_key"] = effective_key
        if api_mode:
            model["api_mode"] = api_mode
        else:
            model.pop("api_mode", None)
        save_config(cfg)
        deactivate_provider()

        # Sync the caller's config dict so the setup wizard's final
        # save_config(config) preserves our model settings.  Without
        # this, the wizard overwrites model.provider/base_url with
        # the stale values from its own config dict.
        config["model"] = dict(model)

        print(f"Default model set to: {model_name} (via {effective_url})")
    else:
        if base_url or api_key:
            deactivate_provider()
        # Persist the custom endpoint to disk even without a model name.
        cfg = load_config()
        _disk_model = cfg.get("model")
        if not isinstance(_disk_model, dict):
            _disk_model = {"default": _disk_model} if _disk_model else {}
            cfg["model"] = _disk_model
        _disk_model["provider"] = "custom"
        _disk_model["base_url"] = effective_url
        if effective_key:
            _disk_model["api_key"] = effective_key
        if api_mode:
            _disk_model["api_mode"] = api_mode
        else:
            _disk_model.pop("api_mode", None)
        save_config(cfg)

        # Also sync the caller's config dict so the setup wizard's final
        # save_config(config) doesn't overwrite with stale values.
        config["model"] = dict(_disk_model)
        print("Endpoint saved. Use `/model` in chat or `easybci model` to set a model.")

    # Auto-save to custom_providers so it appears in the menu next time
    _save_custom_provider(
        effective_url,
        effective_key,
        model_name or "",
        context_length=context_length,
        name=display_name,
        api_mode=api_mode,
    )


def _prompt_custom_api_mode_selection(base_url: str, current_api_mode: str = "") -> Optional[str]:
    """Prompt for a custom provider API mode.

    Returns an explicit mode string, or None to keep auto-detect behavior.
    """
    from easybci_cli.runtime_provider import _detect_api_mode_for_url

    detected_mode = _detect_api_mode_for_url(base_url)
    normalized_current = str(current_api_mode or "").strip().lower()
    default_mode = normalized_current or detected_mode or ""

    mode_options = [
        (
            "",
            "Auto-detect",
            "Use EasyBCI URL heuristics; best for standard OpenAI-compatible endpoints.",
        ),
        (
            "chat_completions",
            "Chat Completions",
            "Use /chat/completions for standard OpenAI-compatible servers.",
        ),
        (
            "responses",
            "Responses API",
            "Use /responses for OpenAI Responses API-compatible tool-calling backends.",
        ),
        (
            "anthropic_messages",
            "Anthropic Messages",
            "Use /v1/messages for Anthropic-compatible endpoints.",
        ),
    ]

    print()
    print("Select API compatibility mode:")
    for idx, (value, label, description) in enumerate(mode_options, 1):
        markers = []
        if value == detected_mode:
            markers.append("detected")
        if value == default_mode:
            markers.append("current")
        suffix = f" [{' / '.join(markers)}]" if markers else ""
        print(f"  {idx}. {label}{suffix}")
        print(f"     {description}")

    try:
        raw = input(
            "Choice [1-4, Enter to keep current/detected]: "
        ).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        raise

    if not raw:
        return default_mode or None

    if raw in {"1", "auto", "detect", "auto-detect"}:
        return None
    if raw in {"2", "chat", "chat_completions", "completions"}:
        return "chat_completions"
    if raw in {"3", "responses"}:
        return "responses"
    if raw in {"4", "anthropic", "anthropic_messages", "messages"}:
        return "anthropic_messages"

    print(f"Invalid API mode choice: {raw}. Falling back to auto-detect.")
    return None


def _auto_provider_name(base_url: str) -> str:
    """Generate a display name from a custom endpoint URL.

    Returns a human-friendly label like "Local (localhost:11434)" or
    "RunPod (xyz.runpod.io)".  Used as the default when prompting the
    user for a display name during custom endpoint setup.
    """
    import re

    clean = base_url.replace("https://", "").replace("http://", "").rstrip("/")
    clean = re.sub(r"/v1/?$", "", clean)
    name = clean.split("/")[0]
    if "localhost" in name or "127.0.0.1" in name:
        name = f"Local ({name})"
    elif "runpod" in name.lower():
        name = f"RunPod ({name})"
    else:
        name = name.capitalize()
    return name


def _custom_provider_api_key_config_value(provider_info, resolved_api_key=""):
    """Return the value that should be persisted for a custom provider key."""
    api_key_ref = str(provider_info.get("api_key_ref", "") or "").strip()
    if api_key_ref:
        return api_key_ref

    key_env = str(provider_info.get("key_env", "") or "").strip()
    if key_env and not str(provider_info.get("api_key", "") or "").strip():
        return f"${{{key_env}}}"

    return str(resolved_api_key or "").strip()


def _save_custom_provider(
    base_url, api_key="", model="", context_length=None, name=None, api_mode=None
):
    """Save a custom endpoint to custom_providers in config.yaml.

    Deduplicates by base_url — if the URL already exists, updates the
    model name, context_length, and api_mode but doesn't add a duplicate entry.
    Uses *name* when provided, otherwise auto-generates from the URL.
    """
    from easybci_cli.config import load_config, save_config

    cfg = load_config()
    providers = cfg.get("custom_providers") or []
    if not isinstance(providers, list):
        providers = []

    # Check if this URL is already saved — update model/context_length if so
    for entry in providers:
        if isinstance(entry, dict) and entry.get("base_url", "").rstrip(
            "/"
        ) == base_url.rstrip("/"):
            changed = False
            if model and entry.get("model") != model:
                entry["model"] = model
                changed = True
            if model and context_length:
                models_cfg = entry.get("models", {})
                if not isinstance(models_cfg, dict):
                    models_cfg = {}
                models_cfg[model] = {"context_length": context_length}
                entry["models"] = models_cfg
                changed = True
            if api_mode:
                if entry.get("api_mode") != api_mode:
                    entry["api_mode"] = api_mode
                    changed = True
            elif "api_mode" in entry:
                entry.pop("api_mode", None)
                changed = True
            if changed:
                cfg["custom_providers"] = providers
                save_config(cfg)
            return  # already saved, updated if needed

    # Use provided name or auto-generate from URL
    if not name:
        name = _auto_provider_name(base_url)

    entry = {"name": name, "base_url": base_url}
    if api_key:
        entry["api_key"] = api_key
    if model:
        entry["model"] = model
    if api_mode:
        entry["api_mode"] = api_mode
    if model and context_length:
        entry["models"] = {model: {"context_length": context_length}}

    providers.append(entry)
    cfg["custom_providers"] = providers
    save_config(cfg)
    print(f'  💾 Saved to custom providers as "{name}" (edit in config.yaml)')


def _remove_custom_provider(config):
    """Let the user remove a saved custom provider from config.yaml."""
    from easybci_cli.config import load_config, save_config

    cfg = load_config()
    providers = cfg.get("custom_providers") or []
    if not isinstance(providers, list) or not providers:
        print("No custom providers configured.")
        return

    print("Remove a custom provider:\n")

    choices = []
    for entry in providers:
        if isinstance(entry, dict):
            name = entry.get("name", "unnamed")
            url = entry.get("base_url", "")
            short_url = url.replace("https://", "").replace("http://", "").rstrip("/")
            choices.append(f"{name} ({short_url})")
        else:
            choices.append(str(entry))
    choices.append("Cancel")

    try:
        from simple_term_menu import TerminalMenu

        menu = TerminalMenu(
            [f"  {c}" for c in choices],
            cursor_index=0,
            menu_cursor="-> ",
            menu_cursor_style=("fg_red", "bold"),
            menu_highlight_style=("fg_red",),
            cycle_cursor=True,
            clear_screen=False,
            title="Select provider to remove:",
        )
        idx = menu.show()
        from easybci_cli.curses_ui import flush_stdin

        flush_stdin()
        print()
    except (ImportError, NotImplementedError, OSError, subprocess.SubprocessError):
        for i, c in enumerate(choices, 1):
            print(f"  {i}. {c}")
        print()
        try:
            val = input(f"Choice [1-{len(choices)}]: ").strip()
            idx = int(val) - 1 if val else None
        except (ValueError, KeyboardInterrupt, EOFError):
            idx = None

    if idx is None or idx >= len(providers):
        print("No change.")
        return

    removed = providers.pop(idx)
    cfg["custom_providers"] = providers
    save_config(cfg)
    removed_name = (
        removed.get("name", "unnamed") if isinstance(removed, dict) else str(removed)
    )
    print(f'✅ Removed "{removed_name}" from custom providers.')


def _model_flow_named_custom(config, provider_info):
    """Handle a named custom provider from config.yaml custom_providers list.

    Always probes the endpoint's /models API to let the user pick a model.
    If a model was previously saved, it is pre-selected in the menu.
    Falls back to the saved model if probing fails.
    """
    from easybci_cli.auth import _save_model_choice, deactivate_provider
    from easybci_cli.config import load_config, save_config
    from easybci_cli.models import fetch_api_models

    name = provider_info["name"]
    base_url = provider_info["base_url"]
    api_mode = provider_info.get("api_mode", "")
    api_key = provider_info.get("api_key", "")
    key_env = provider_info.get("key_env", "")
    saved_model = provider_info.get("model", "")
    provider_key = (provider_info.get("provider_key") or "").strip()

    # Resolve key from env var if api_key not set directly
    if not api_key and key_env:
        api_key = os.environ.get(key_env, "")
    config_api_key = _custom_provider_api_key_config_value(provider_info, api_key)

    print(f"  Provider: {name}")
    print(f"  URL:      {base_url}")
    if saved_model:
        print(f"  Current:  {saved_model}")
    print()

    print("Fetching available models...")
    fetch_kwargs = {"timeout": 8.0}
    if api_mode:
        fetch_kwargs["api_mode"] = api_mode
    models = fetch_api_models(api_key, base_url, **fetch_kwargs)

    if models:
        default_idx = 0
        if saved_model and saved_model in models:
            default_idx = models.index(saved_model)

        print(f"Found {len(models)} model(s):\n")
        try:
            from simple_term_menu import TerminalMenu

            menu_items = [
                f"  {m} (current)" if m == saved_model else f"  {m}" for m in models
            ] + ["  Cancel"]
            menu = TerminalMenu(
                menu_items,
                cursor_index=default_idx,
                menu_cursor="-> ",
                menu_cursor_style=("fg_green", "bold"),
                menu_highlight_style=("fg_green",),
                cycle_cursor=True,
                clear_screen=False,
                title=f"Select model from {name}:",
            )
            idx = menu.show()
            from easybci_cli.curses_ui import flush_stdin

            flush_stdin()
            print()
            if idx is None or idx >= len(models):
                print("Cancelled.")
                return
            model_name = models[idx]
        except (ImportError, NotImplementedError, OSError, subprocess.SubprocessError):
            for i, m in enumerate(models, 1):
                suffix = " (current)" if m == saved_model else ""
                print(f"  {i}. {m}{suffix}")
            print(f"  {len(models) + 1}. Cancel")
            print()
            try:
                val = input(f"Choice [1-{len(models) + 1}]: ").strip()
                if not val:
                    print("Cancelled.")
                    return
                idx = int(val) - 1
                if idx < 0 or idx >= len(models):
                    print("Cancelled.")
                    return
                model_name = models[idx]
            except (ValueError, KeyboardInterrupt, EOFError):
                print("\nCancelled.")
                return
    elif saved_model:
        print("Could not fetch models from endpoint.")
        try:
            model_name = input(f"Model name [{saved_model}]: ").strip() or saved_model
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled.")
            return
    else:
        print("Could not fetch models from endpoint. Enter model name manually.")
        try:
            model_name = input("Model name: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled.")
            return
        if not model_name:
            print("No model specified. Cancelled.")
            return

    # Activate and save the model to the custom_providers entry
    _save_model_choice(model_name)

    cfg = load_config()
    model = cfg.get("model")
    if not isinstance(model, dict):
        model = {"default": model} if model else {}
        cfg["model"] = model
    if provider_key:
        model["provider"] = provider_key
        model.pop("base_url", None)
        model.pop("api_key", None)
    else:
        model["provider"] = "custom"
        model["base_url"] = base_url
        if config_api_key:
            model["api_key"] = config_api_key
    # Apply api_mode from custom_providers entry, or clear stale value
    custom_api_mode = provider_info.get("api_mode", "")
    if custom_api_mode:
        model["api_mode"] = custom_api_mode
    else:
        model.pop("api_mode", None)  # let runtime auto-detect from URL
    save_config(cfg)
    deactivate_provider()

    # Persist the selected model back to whichever schema owns this endpoint.
    if provider_key:
        cfg = load_config()
        providers_cfg = cfg.get("providers")
        if isinstance(providers_cfg, dict):
            provider_entry = providers_cfg.get(provider_key)
            if isinstance(provider_entry, dict):
                provider_entry["default_model"] = model_name
                # Only persist an inline api_key when the user originally had
                # one (either a literal secret or a ``${VAR}`` template). When
                # the entry relies on ``key_env``, do not synthesize a
                # ``${key_env}`` api_key — the runtime already resolves the
                # key from ``key_env`` directly, and writing the resolved
                # secret (or even a synthesized template) would silently
                # downgrade credential hygiene on entries that intentionally
                # keep plaintext out of ``config.yaml``.
                original_api_key_ref = str(
                    provider_info.get("api_key_ref", "") or ""
                ).strip()
                original_api_key = str(provider_info.get("api_key", "") or "").strip()
                had_inline_api_key = bool(original_api_key_ref or original_api_key)
                if (
                    had_inline_api_key
                    and config_api_key
                    and not str(provider_entry.get("api_key", "") or "").strip()
                ):
                    provider_entry["api_key"] = config_api_key
                if key_env and not str(provider_entry.get("key_env", "") or "").strip():
                    provider_entry["key_env"] = key_env
                cfg["providers"] = providers_cfg
                save_config(cfg)
    else:
        # Save model name to the custom_providers entry for next time
        _save_custom_provider(base_url, config_api_key, model_name, api_mode=api_mode)

    print(f"\n✅ Model set to: {model_name}")
    print(f"   Provider: {name} ({base_url})")


# Curated model lists for direct API-key providers — single source in models.py
from easybci_cli.models import _PROVIDER_MODELS


def _prompt_api_key(pconfig, existing_key: str, provider_id: str = "") -> tuple:
    """Shared API-key entry point for ``easybci setup`` / ``easybci model``.

    Handles both first-time entry and the already-configured case.  When a key
    is already present, offers [K]eep / [R]eplace / [C]lear so the user can
    recover from a malformed paste without editing ``~/.easybci/.env`` by hand.

    Returns ``(resolved_key, abort)``.  ``abort=True`` means the caller should
    ``return`` immediately — the user cancelled entry, declined to replace, or
    cleared the key and is now unconfigured.
    """
    import getpass

    from easybci_cli.auth import LMSTUDIO_NOAUTH_PLACEHOLDER
    from easybci_cli.config import save_env_value

    key_env = pconfig.api_key_env_vars[0] if pconfig.api_key_env_vars else ""

    def _prompt_new_key(*, allow_lmstudio_default: bool) -> str:
        if provider_id == "lmstudio" and allow_lmstudio_default:
            prompt = f"{key_env} (Enter for no-auth default {LMSTUDIO_NOAUTH_PLACEHOLDER!r}): "
        else:
            prompt = f"{key_env} (or Enter to cancel): "
        try:
            entered = getpass.getpass(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return ""
        if not entered and provider_id == "lmstudio" and allow_lmstudio_default:
            return LMSTUDIO_NOAUTH_PLACEHOLDER
        return entered

    # First-time entry ────────────────────────────────────────────────────
    if not existing_key:
        print(f"No {pconfig.name} API key configured.")
        if not key_env:
            return "", True
        new_key = _prompt_new_key(allow_lmstudio_default=True)
        if not new_key:
            print("Cancelled.")
            return "", True
        save_env_value(key_env, new_key)
        print("API key saved.")
        print()
        return new_key, False

    # Already configured — offer K / R / C ────────────────────────────────
    print(f"  {pconfig.name} API key: {existing_key[:8]}... ✓")
    if not key_env:
        # Nothing we can rewrite; just acknowledge and move on.
        print()
        return existing_key, False
    try:
        choice = input("  [K]eep / [R]eplace / [C]lear (default K): ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print()
        choice = "k"

    if choice.startswith("r"):
        new_key = _prompt_new_key(allow_lmstudio_default=False)
        if not new_key:
            print("  No change.")
            print()
            return existing_key, False
        save_env_value(key_env, new_key)
        print("  API key updated.")
        print()
        return new_key, False

    if choice.startswith("c"):
        save_env_value(key_env, "")
        print(
            f"  API key cleared.  Re-run `easybci setup` to configure {pconfig.name} again."
        )
        return "", True

    # Keep (default, or any other input)
    print()
    return existing_key, False


def _model_flow_kimi(config, current_model=""):
    """Kimi / Moonshot model selection with automatic endpoint routing.

    - sk-kimi-* keys   → api.kimi.com/coding/v1  (Kimi Coding Plan)
    - Other keys        → api.moonshot.ai/v1      (legacy Moonshot)

    No manual base URL prompt — endpoint is determined by key prefix.
    """
    from easybci_cli.auth import (
        PROVIDER_REGISTRY,
        KIMI_CODE_BASE_URL,
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import (
        get_env_value,
        save_env_value,
        load_config,
        save_config,
    )

    provider_id = "kimi-coding"
    pconfig = PROVIDER_REGISTRY[provider_id]
    base_url_env = pconfig.base_url_env_var or ""

    # Step 1: Check / prompt for API key
    existing_key = ""
    for ev in pconfig.api_key_env_vars:
        existing_key = get_env_value(ev) or os.getenv(ev, "")
        if existing_key:
            break

    existing_key, abort = _prompt_api_key(
        pconfig, existing_key, provider_id=provider_id
    )
    if abort:
        return

    # Step 2: Auto-detect endpoint from key prefix
    is_coding_plan = existing_key.startswith("sk-kimi-")
    if is_coding_plan:
        effective_base = KIMI_CODE_BASE_URL
        print(f"  Detected Kimi Coding Plan key → {effective_base}")
    else:
        effective_base = pconfig.inference_base_url
        print(f"  Using Moonshot endpoint → {effective_base}")
    # Clear any manual base URL override so auto-detection works at runtime
    if base_url_env and get_env_value(base_url_env):
        save_env_value(base_url_env, "")
    print()

    # Step 3: Model selection — show appropriate models for the endpoint
    if is_coding_plan:
        # Coding Plan models (kimi-k2.6 first)
        model_list = [
            "kimi-k2.6",
            "kimi-k2.5",
            "kimi-for-coding",
            "kimi-k2-thinking",
            "kimi-k2-thinking-turbo",
        ]
    else:
        # Legacy Moonshot models (excludes Coding Plan-only models)
        model_list = _PROVIDER_MODELS.get("moonshot", [])

    if model_list:
        selected = _prompt_model_selection(model_list, current_model=current_model)
    else:
        try:
            selected = input("Enter model name: ").strip()
        except (KeyboardInterrupt, EOFError):
            selected = None

    if selected:
        _save_model_choice(selected)

        # Update config with provider and base URL
        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = provider_id
        model["base_url"] = effective_base
        model.pop("api_mode", None)  # let runtime auto-detect from URL
        save_config(cfg)
        deactivate_provider()

        endpoint_label = "Kimi Coding" if is_coding_plan else "Moonshot"
        print(f"Default model set to: {selected} (via {endpoint_label})")
    else:
        print("No change.")


def _infer_stepfun_region(base_url: str) -> str:
    """Infer the current StepFun region from the configured endpoint."""
    normalized = (base_url or "").strip().lower()
    if "api.stepfun.com" in normalized:
        return "china"
    return "international"


def _stepfun_base_url_for_region(region: str) -> str:
    from easybci_cli.auth import (
        STEPFUN_STEP_PLAN_CN_BASE_URL,
        STEPFUN_STEP_PLAN_INTL_BASE_URL,
    )

    return (
        STEPFUN_STEP_PLAN_CN_BASE_URL
        if region == "china"
        else STEPFUN_STEP_PLAN_INTL_BASE_URL
    )


def _model_flow_stepfun(config, current_model=""):
    """StepFun Step Plan flow with region-specific endpoints."""
    from easybci_cli.auth import (
        PROVIDER_REGISTRY,
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import (
        get_env_value,
        save_env_value,
        load_config,
        save_config,
    )
    from easybci_cli.models import fetch_api_models

    provider_id = "stepfun"
    pconfig = PROVIDER_REGISTRY[provider_id]
    base_url_env = pconfig.base_url_env_var or ""

    existing_key = ""
    for ev in pconfig.api_key_env_vars:
        existing_key = get_env_value(ev) or os.getenv(ev, "")
        if existing_key:
            break

    existing_key, abort = _prompt_api_key(
        pconfig, existing_key, provider_id=provider_id
    )
    if abort:
        return

    current_base = ""
    if base_url_env:
        current_base = get_env_value(base_url_env) or os.getenv(base_url_env, "")
    if not current_base:
        model_cfg = config.get("model")
        if isinstance(model_cfg, dict):
            current_base = str(model_cfg.get("base_url") or "").strip()
    current_region = _infer_stepfun_region(current_base or pconfig.inference_base_url)

    region_choices = [
        (
            "international",
            f"International ({_stepfun_base_url_for_region('international')})",
        ),
        ("china", f"China ({_stepfun_base_url_for_region('china')})"),
    ]
    ordered_regions = []
    for region_key, label in region_choices:
        if region_key == current_region:
            ordered_regions.insert(0, (region_key, f"{label}  ← currently active"))
        else:
            ordered_regions.append((region_key, label))
    ordered_regions.append(("cancel", "Cancel"))

    region_idx = _prompt_provider_choice([label for _, label in ordered_regions])
    if region_idx is None or ordered_regions[region_idx][0] == "cancel":
        print("No change.")
        return

    selected_region = ordered_regions[region_idx][0]
    effective_base = _stepfun_base_url_for_region(selected_region)
    if base_url_env:
        save_env_value(base_url_env, effective_base)

    live_models = fetch_api_models(existing_key, effective_base)
    if live_models:
        model_list = live_models
        print(f"  Found {len(model_list)} model(s) from {pconfig.name} API")
    else:
        model_list = _PROVIDER_MODELS.get(provider_id, [])
        if model_list:
            print(
                f"  Could not auto-detect models from {pconfig.name} API — "
                "showing Step Plan fallback catalog."
            )

    if model_list:
        selected = _prompt_model_selection(model_list, current_model=current_model)
    else:
        try:
            selected = input("Model name: ").strip()
        except (KeyboardInterrupt, EOFError):
            selected = None

    if selected:
        _save_model_choice(selected)

        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = provider_id
        model["base_url"] = effective_base
        model.pop("api_mode", None)
        save_config(cfg)
        deactivate_provider()

        config["model"] = dict(model)
        print(f"Default model set to: {selected} (via {pconfig.name})")
    else:
        print("No change.")


def _model_flow_api_key_provider(config, provider_id, current_model=""):
    """Generic flow for API-key providers (z.ai, MiniMax, OpenCode, etc.)."""
    from easybci_cli.auth import (
        PROVIDER_REGISTRY,
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import (
        get_env_value,
        save_env_value,
        load_config,
        save_config,
    )
    from easybci_cli.models import (
        fetch_api_models,
        opencode_model_api_mode,
        normalize_opencode_model_id,
    )

    pconfig = PROVIDER_REGISTRY[provider_id]
    key_env = pconfig.api_key_env_vars[0] if pconfig.api_key_env_vars else ""
    base_url_env = pconfig.base_url_env_var or ""

    # Check / prompt for API key
    existing_key = ""
    for ev in pconfig.api_key_env_vars:
        existing_key = get_env_value(ev) or os.getenv(ev, "")
        if existing_key:
            break

    existing_key, abort = _prompt_api_key(
        pconfig, existing_key, provider_id=provider_id
    )
    if abort:
        return

    # Gemini free-tier gate: free-tier daily quotas (<= 250 RPD for Flash)
    # are exhausted in a handful of agent turns, so refuse to wire up the
    # provider with a free-tier key. Probe is best-effort; network or auth
    # errors fall through without blocking.
    if provider_id == "gemini" and existing_key:
        try:
            from easybci_agent.gemini_native_adapter import probe_gemini_tier
        except Exception:
            probe_gemini_tier = None
        if probe_gemini_tier is not None:
            print("  Checking Gemini API tier...")
            probe_base = (
                (get_env_value(base_url_env) if base_url_env else "")
                or os.getenv(base_url_env or "", "")
                or pconfig.inference_base_url
            )
            tier = probe_gemini_tier(existing_key, probe_base)
            if tier == "free":
                print()
                print(
                    "❌ This Google API key is on the free tier "
                    "(<= 250 requests/day for gemini-2.5-flash)."
                )
                print(
                    "   EasyBCI typically makes 3-10 API calls per user turn "
                    "(tool iterations + auxiliary tasks),"
                )
                print(
                    "   so the free tier is exhausted after a handful of "
                    "messages and cannot sustain"
                )
                print("   an agent session.")
                print()
                print(
                    "   To use Gemini with EasyBCI, enable billing on your "
                    "Google Cloud project and regenerate"
                )
                print(
                    "   the key in a billing-enabled project: "
                    "https://aistudio.google.com/apikey"
                )
                print()
                print(
                    "   Alternatives with workable free usage: DeepSeek, "
                    "OpenRouter (free models), Groq, BCI Team."
                )
                print()
                print("Not saving Gemini as the default provider.")
                return
            if tier == "paid":
                print("  Tier check: paid ✓")
            else:
                # "unknown" -- network issue, auth problem, unexpected response.
                # Don't block; the runtime 429 handler will surface free-tier
                # guidance if the key turns out to be free tier.
                print("  Tier check: could not verify (proceeding anyway).")
            print()

    # Optional base URL override.
    # Precedence: env var → config.yaml model.base_url → registry default.
    # Reading config.yaml prevents silently overwriting a saved remote URL
    # (e.g. a remote LM Studio endpoint) with localhost when the user just
    # presses Enter at the prompt below.
    current_base = ""
    if base_url_env:
        current_base = get_env_value(base_url_env) or os.getenv(base_url_env, "")
    if not current_base:
        try:
            _m = load_config().get("model") or {}
            if str(_m.get("provider") or "").strip().lower() == provider_id:
                current_base = str(_m.get("base_url") or "").strip()
        except Exception:
            pass
    effective_base = current_base or pconfig.inference_base_url

    try:
        override = input(f"Base URL [{effective_base}]: ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        override = ""
    if override and base_url_env:
        if not override.startswith(("http://", "https://")):
            print(
                "  Invalid URL — must start with http:// or https://. Keeping current value."
            )
        else:
            save_env_value(base_url_env, override)
            effective_base = override

    # Model selection — resolution order:
    #   1. models.dev registry (cached, filtered for agentic/tool-capable models)
    #   2. Curated static fallback list (offline insurance)
    #   3. Live /models endpoint probe (small providers without models.dev data)
    #
    # LM Studio: live /api/v1/models probe (no models.dev catalog).
    # Ollama Cloud: merged discovery (live API + models.dev + disk cache).
    if provider_id == "lmstudio":
        from easybci_cli.auth import AuthError
        from easybci_cli.models import fetch_lmstudio_models

        api_key_for_probe = existing_key or (get_env_value(key_env) if key_env else "")
        try:
            model_list = fetch_lmstudio_models(
                api_key=api_key_for_probe, base_url=effective_base
            )
        except AuthError as exc:
            print(f"  LM Studio rejected the request: {exc}")
            print("  Set LM_API_KEY (or update it) to match the server's bearer token.")
            model_list = []
        if model_list:
            print(f"  Found {len(model_list)} model(s) from LM Studio")
    elif provider_id == "novita":
        from easybci_cli.models import fetch_api_models

        api_key_for_probe = existing_key or (get_env_value(key_env) if key_env else "")
        curated = _PROVIDER_MODELS.get(provider_id, [])
        live_models = fetch_api_models(api_key_for_probe, effective_base)
        if live_models:
            model_list = live_models
            print(f"  Found {len(model_list)} model(s) from {pconfig.name} API")
        else:
            mdev_models: list = []
            try:
                from easybci_agent.models_dev import list_agentic_models

                mdev_models = list_agentic_models(provider_id)
            except Exception:
                pass
            if mdev_models:
                seen = {m.lower() for m in mdev_models}
                model_list = list(mdev_models)
                for m in curated:
                    if m.lower() not in seen:
                        model_list.append(m)
                        seen.add(m.lower())
                print(f"  Found {len(model_list)} model(s) from models.dev registry")
            else:
                model_list = curated
                if model_list:
                    print(
                        f'  Showing {len(model_list)} curated models — use "Enter custom model name" for others.'
                    )
    else:
        curated = _PROVIDER_MODELS.get(provider_id, [])

        # Try models.dev first — returns tool-capable models, filtered for noise
        mdev_models: list = []
        try:
            from easybci_agent.models_dev import list_agentic_models

            mdev_models = list_agentic_models(provider_id)
        except Exception:
            pass

        if mdev_models:
            # Merge models.dev with curated list so newly added models
            # (not yet in models.dev) still appear in the picker.
            if curated:
                seen = {m.lower() for m in mdev_models}
                merged = list(mdev_models)
                for m in curated:
                    if m.lower() not in seen:
                        merged.append(m)
                        seen.add(m.lower())
                model_list = merged
            else:
                model_list = mdev_models
            print(f"  Found {len(model_list)} model(s) from models.dev registry")
        elif curated and len(curated) >= 8:
            # Curated list is substantial — use it directly, skip live probe
            model_list = curated
            print(
                f'  Showing {len(model_list)} curated models — use "Enter custom model name" for others.'
            )
        else:
            api_key_for_probe = existing_key or (
                get_env_value(key_env) if key_env else ""
            )
            live_models = fetch_api_models(api_key_for_probe, effective_base)
            if live_models and len(live_models) >= len(curated):
                model_list = live_models
                print(f"  Found {len(model_list)} model(s) from {pconfig.name} API")
            else:
                model_list = curated
                if model_list:
                    print(
                        f'  Showing {len(model_list)} curated models — use "Enter custom model name" for others.'
                    )
            # else: no defaults either, will fall through to raw input

    if provider_id in {"opencode-zen", "opencode-go"}:
        model_list = [
            normalize_opencode_model_id(provider_id, mid) for mid in model_list
        ]
        current_model = normalize_opencode_model_id(provider_id, current_model)
        model_list = list(dict.fromkeys(mid for mid in model_list if mid))

    if model_list:
        selected = _prompt_model_selection(model_list, current_model=current_model)
    else:
        try:
            selected = input("Model name: ").strip()
        except (KeyboardInterrupt, EOFError):
            selected = None

    if selected:
        if provider_id in {"opencode-zen", "opencode-go"}:
            selected = normalize_opencode_model_id(provider_id, selected)

        _save_model_choice(selected)

        # Update config with provider, base URL, and provider-specific API mode
        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = provider_id
        model["base_url"] = effective_base
        if provider_id in {"opencode-zen", "opencode-go"}:
            model["api_mode"] = opencode_model_api_mode(provider_id, selected)
        else:
            model.pop("api_mode", None)
        save_config(cfg)
        deactivate_provider()

        print(f"Default model set to: {selected} (via {pconfig.name})")
    else:
        print("No change.")


def _run_anthropic_oauth_flow(save_env_value):
    """Run the Claude OAuth setup-token flow. Returns True if credentials were saved."""
    from easybci_agent.anthropic_adapter import (
        run_oauth_setup_token,
        read_claude_code_credentials,
        is_claude_code_token_valid,
    )
    from easybci_cli.config import (
        save_anthropic_oauth_token,
        use_anthropic_claude_code_credentials,
    )

    def _activate_claude_code_credentials_if_available() -> bool:
        try:
            creds = read_claude_code_credentials()
        except Exception:
            creds = None
        if creds and (
            is_claude_code_token_valid(creds) or bool(creds.get("refreshToken"))
        ):
            use_anthropic_claude_code_credentials(save_fn=save_env_value)
            print("  ✓ Claude Code credentials linked.")
            from easybci_lib.constants import display_easybci_home as _dhh_fn

            print(
                f"    EasyBCI will use Claude's credential store directly instead of copying a setup-token into {_dhh_fn()}/.env."
            )
            return True
        return False

    try:
        print()
        print("  Running 'claude setup-token' — follow the prompts below.")
        print("  A browser window will open for you to authorize access.")
        print()
        token = run_oauth_setup_token()
        if token:
            if _activate_claude_code_credentials_if_available():
                return True
            save_anthropic_oauth_token(token, save_fn=save_env_value)
            print("  ✓ OAuth credentials saved.")
            return True

        # Subprocess completed but no token auto-detected — ask user to paste
        print()
        print("  If the setup-token was displayed above, paste it here:")
        print()
        try:
            import getpass

            manual_token = getpass.getpass(
                "  Paste setup-token (or Enter to cancel): "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return False
        if manual_token:
            save_anthropic_oauth_token(manual_token, save_fn=save_env_value)
            print("  ✓ Setup-token saved.")
            return True

        print("  ⚠ Could not detect saved credentials.")
        return False

    except FileNotFoundError:
        # Claude CLI not installed — guide user through manual setup
        print()
        print("  The 'claude' CLI is required for OAuth login.")
        print()
        print("  To install and authenticate:")
        print()
        print("    1. Install Claude Code:  npm install -g @anthropic-ai/claude-code")
        print("    2. Run:                  claude setup-token")
        print("    3. Follow the browser prompts to authorize")
        print("    4. Re-run:               easybci model")
        print()
        print("  Or paste an existing setup-token now (sk-ant-oat-...):")
        print()
        try:
            import getpass

            token = getpass.getpass("  Setup-token (or Enter to cancel): ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return False
        if token:
            save_anthropic_oauth_token(token, save_fn=save_env_value)
            print("  ✓ Setup-token saved.")
            return True
        print("  Cancelled — install Claude Code and try again.")
        return False


def _model_flow_anthropic(config, current_model=""):
    """Flow for Anthropic provider — OAuth subscription, API key, or Claude Code creds."""
    from easybci_cli.auth import (
        _prompt_model_selection,
        _save_model_choice,
        deactivate_provider,
    )
    from easybci_cli.config import (
        save_env_value,
        load_config,
        save_config,
        save_anthropic_api_key,
    )
    from easybci_cli.models import _PROVIDER_MODELS

    # Check ALL credential sources
    from easybci_cli.auth import get_anthropic_key

    existing_key = get_anthropic_key()
    cc_available = False
    try:
        from easybci_agent.anthropic_adapter import (
            read_claude_code_credentials,
            is_claude_code_token_valid,
            _is_oauth_token,
        )

        cc_creds = read_claude_code_credentials()
        if cc_creds and is_claude_code_token_valid(cc_creds):
            cc_available = True
    except Exception:
        pass

    # Stale-OAuth guard: if the only existing cred is an expired OAuth token
    # (no valid cc_creds to fall back on), treat it as missing so the re-auth
    # path is offered instead of silently accepting a broken token.
    existing_is_stale_oauth = False
    if existing_key and _is_oauth_token(existing_key) and not cc_available:
        existing_is_stale_oauth = True

    has_creds = (bool(existing_key) and not existing_is_stale_oauth) or cc_available
    needs_auth = not has_creds

    if has_creds:
        # Show what we found
        if existing_key:
            print(f"  Anthropic credentials: {existing_key[:12]}... ✓")
        elif cc_available:
            print("  Claude Code credentials: ✓ (auto-detected)")
        print()
        print("    1. Use existing credentials")
        print("    2. Reauthenticate (new OAuth login)")
        print("    3. Cancel")
        print()
        try:
            choice = input("  Choice [1/2/3]: ").strip()
        except (KeyboardInterrupt, EOFError):
            choice = "1"

        if choice == "2":
            needs_auth = True
        elif choice == "3":
            return
        # choice == "1" or default: use existing, proceed to model selection

    if needs_auth:
        # Show auth method choice
        print()
        print("  Choose authentication method:")
        print()
        print("    1. Claude Pro/Max subscription (OAuth login)")
        print("    2. Anthropic API key (pay-per-token)")
        print("    3. Cancel")
        print()
        try:
            choice = input("  Choice [1/2/3]: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return

        if choice == "1":
            if not _run_anthropic_oauth_flow(save_env_value):
                return

        elif choice == "2":
            print()
            print("  Get an API key at: https://platform.claude.com/settings/keys")
            print()
            try:
                import getpass

                api_key = getpass.getpass("  API key (sk-ant-...): ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                return
            if not api_key:
                print("  Cancelled.")
                return
            save_anthropic_api_key(api_key, save_fn=save_env_value)
            print("  ✓ API key saved.")

        else:
            print("  No change.")
            return
    print()

    # Model selection
    model_list = _PROVIDER_MODELS.get("anthropic", [])
    if model_list:
        selected = _prompt_model_selection(model_list, current_model=current_model)
    else:
        try:
            selected = input("Model name (e.g., claude-sonnet-4-20250514): ").strip()
        except (KeyboardInterrupt, EOFError):
            selected = None

    if selected:
        _save_model_choice(selected)

        # Update config with provider — clear base_url since
        # resolve_runtime_provider() always hardcodes Anthropic's URL.
        # Leaving a stale base_url in config can contaminate other
        # providers if the user switches without running 'easybci model'.
        cfg = load_config()
        model = cfg.get("model")
        if not isinstance(model, dict):
            model = {"default": model} if model else {}
            cfg["model"] = model
        model["provider"] = "anthropic"
        model.pop("base_url", None)
        save_config(cfg)
        deactivate_provider()

        print(f"Default model set to: {selected} (via Anthropic)")
    else:
        print("No change.")


def cmd_login(args):
    """Authenticate EasyBCI CLI with a provider."""
    from easybci_cli.auth import login_command

    login_command(args)


def cmd_logout(args):
    """Clear provider authentication."""
    from easybci_cli.auth import logout_command

    logout_command(args)


def cmd_auth(args):
    """Manage pooled credentials."""
    from easybci_cli.auth_commands import auth_command

    auth_command(args)


def cmd_status(args):
    """Show status of all components."""
    from easybci_cli.status import show_status

    show_status(args)


def cmd_doctor(args):
    """Check configuration and dependencies."""
    subject = getattr(args, "subject", None)
    if subject == "websearch":
        from easybci_cli.doctor import run_doctor_websearch
        run_doctor_websearch(args)
        return
    if subject == "goals":
        # Report analysis_goals REGISTRY conflicts
        return run_doctor_goals(args)
    if subject == "layout":
        from easybci_cli.doctor import doctor_layout
        from easybci_cli.cli_output import print_error

        wd = getattr(args, "work_dir", None)
        if not wd:
            print_error("doctor layout: work_dir positional argument required")
            return 2
        dry_run = bool(getattr(args, "dry_run", False))
        apply_ = bool(getattr(args, "apply", False))
        if dry_run == apply_:
            print_error(
                "doctor layout: exactly one of --dry-run / --apply is required"
            )
            return 2
        json_mode = bool(getattr(args, "json", False))
        return doctor_layout(wd, dry_run=dry_run, json_mode=json_mode)
    from easybci_cli.doctor import run_doctor

    run_doctor(args)


def cmd_verify_repro(args):
    """Verify numerical reproducibility across batch chunk sizes for a mini-repo."""
    from easybci_cli.cli_output import print_error, print_success
    from easybci_lib.tools.neural_processing.export.reproducibility import (
        verify_chunk_invariance,
    )

    chunks = tuple(int(c.strip()) for c in str(args.chunks).split(",") if c.strip())
    res = verify_chunk_invariance(
        args.work_dir,
        chunks=chunks or (32, 64, 128),
        interrupt_resume=bool(args.interrupt_resume),
    )
    if getattr(args, "check_nwb", False):
        from easybci_lib.tools.neural_processing.export.validators_registry import (
            run_standard_validators,
        )

        val_res = run_standard_validators(args.work_dir, only=["nwbinspector"])
        nwb_rep = (val_res.get("validators") or {}).get("nwbinspector") or {}
        if nwb_rep.get("passed") is False:
            print_error(
                f"nwbinspector check failed: {nwb_rep.get('n_critical_or_error')} CRITICAL/ERROR "
                f"across {nwb_rep.get('n_files')} file(s) ({nwb_rep.get('report_path')})"
            )
            sys.exit(1)
        elif nwb_rep.get("status") == "unavailable":
            print_error(f"nwbinspector unavailable: {nwb_rep.get('hint')}")
            sys.exit(1)
        else:
            print_success(
                f"nwbinspector passed: 0 CRITICAL/ERROR across {nwb_rep.get('n_files', 0)} file(s)"
            )

    if res.get("verified"):
        print_success(
            f"Reproducibility verified ({res.get('verdict')}): "
            f"chunks={res.get('chunks_tested')} certificate={res.get('certificate_path')}"
        )
    else:
        print_error(
            f"Reproducibility check failed ({res.get('verdict')}): "
            f"{res.get('error') or res.get('certificate_path')}"
        )
        sys.exit(1)


def cmd_finalize(args):
    """Manually run the mini-repo finalize hook on an existing work_dir.

    Used to upgrade a ``status=partial`` work_dir (produced when a run was
    interrupted or failed) to a full ``status=ok`` build with consolidated
    intermediates, or to bring a manually-curated work_dir back into contract
    compliance. Wraps the shared ``finalize_work_dir`` helper so behavior
    matches the auto-finalize hook exactly.
    """
    from pathlib import Path

    from easybci_cli.cli_output import print_error, print_info
    from easybci_lib.tools.neural_processing.export.finalize import finalize_work_dir

    work_dir = Path(args.work_dir).expanduser().resolve()
    if not work_dir.exists() or not work_dir.is_dir():
        print_error(f"work_dir does not exist or is not a directory: {work_dir}")
        return 1

    result = finalize_work_dir(
        str(work_dir),
        status=args.status,
        partial_reason=args.partial_reason,
    )
    if result is None:
        print_error(
            f"finalize failed for {work_dir} — see logs (~/.easybci/logs/) for details"
        )
        return 1

    n_files = result.get("n_files", 0)
    print_info(
        f"Finalized {work_dir} (status={result.get('status', args.status)}, "
        f"{n_files} files in mini-repo)"
    )
    if result.get("cached"):
        print_info("(no changes — work_dir was already finalized as status=ok)")
    pending = result.get("pending_consolidations") or []
    if pending:
        print_info(
            f"Note: {len(pending)} item(s) pending consolidation — re-run with "
            f"--status ok to finish."
        )
    return 0


def cmd_migrate_work_dir(args):
    """Migrate a legacy/violating *_preprocess_work_dir to the contract layout.

    Default is dry-run (just prints the planned actions). Pass --apply to
    actually execute, which writes a tar.gz backup first (use --no-backup
    to skip). With --recursive, treats the path as a parent directory and
    migrates every *_preprocess_work_dir under it.
    """
    from pathlib import Path

    from easybci_cli.cli_output import print_error, print_info, print_warning
    from easybci_lib.tools.neural_processing.migration.migrate_work_dir import (
        apply_migration, find_work_dirs_recursive, is_work_dir,
    )

    target = Path(args.path).expanduser().resolve()
    if not target.exists():
        print_error(f"path does not exist: {target}")
        return 1

    if args.recursive:
        work_dirs = find_work_dirs_recursive(target)
        if not work_dirs:
            print_warning(f"no *_preprocess_work_dir found under {target}")
            return 0
        print_info(f"Found {len(work_dirs)} work_dir(s) under {target}")
    else:
        if not is_work_dir(target):
            print_error(
                f"not a *_preprocess_work_dir: {target}\n"
                f"Pass --recursive to scan a parent directory."
            )
            return 1
        work_dirs = [target]

    failures = 0
    for wd in work_dirs:
        result = apply_migration(
            wd,
            dry_run=not args.apply,
            no_backup=args.no_backup,
            log_fn=print_info,
        )
        if result.skipped_reason and not result.applied:
            print_warning(f"  skipped: {result.skipped_reason}")
            failures += 1

    if not args.apply:
        print_info("\nDry-run complete. Re-run with --apply to execute.")
    elif failures == 0:
        print_info(f"\nAll {len(work_dirs)} work_dir(s) migrated successfully.")
    else:
        print_warning(f"\n{failures}/{len(work_dirs)} work_dir(s) had issues.")
        return 1
    return 0


def cmd_config(args):
    """Configuration management."""
    from easybci_cli.config import config_command

    config_command(args)


def cmd_version(args):
    """Show version."""
    print(f"EasyBCI Agent v{__version__} ({__release_date__})")
    print(f"Project: {PROJECT_ROOT}")

    # Show Python version
    print(f"Python: {sys.version.split()[0]}")

    # Check for key dependencies.  Use importlib.metadata rather than
    # ``import openai`` — the SDK drags in ~800ms of pydantic-backed type
    # modules just to expose ``__version__``.  Metadata lookup is ~2ms.
    try:
        from importlib.metadata import version as _pkg_version, PackageNotFoundError

        try:
            print(f"OpenAI SDK: {_pkg_version('openai')}")
        except PackageNotFoundError:
            print("OpenAI SDK: Not installed")
    except ImportError:
        print("OpenAI SDK: Not installed")

    # Show update status (synchronous — acceptable since user asked for version info)
    try:
        from easybci_cli.banner import check_for_updates
        from easybci_cli.config import recommended_update_command

        behind = check_for_updates()
        if behind and behind > 0:
            commits_word = "commit" if behind == 1 else "commits"
            print(
                f"Update available: {behind} {commits_word} behind — "
                f"run '{recommended_update_command()}'"
            )
        elif behind == 0:
            print("Up to date")
    except Exception:
        pass


def _web_ui_build_needed(web_dir: Path) -> bool:
    """Return True if the web UI dist is missing or stale.

    The Vite build outputs to ``easybci_cli/web_dist/`` (per vite.config.ts
    outDir: "../easybci_cli/web_dist"), NOT to ``web/dist/``.  Uses the Vite
    manifest as the sentinel because it is written last and therefore has the
    newest mtime of any build output.
    """
    dist_dir = web_dir.parent / "easybci_cli" / "web_dist"
    sentinel = dist_dir / ".vite" / "manifest.json"
    if not sentinel.exists():
        sentinel = dist_dir / "index.html"
    if not sentinel.exists():
        return True
    dist_mtime = sentinel.stat().st_mtime
    skip = frozenset({"node_modules", "dist"})
    for dirpath, dirnames, filenames in os.walk(web_dir, topdown=True):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            if fn.endswith((".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".vue")):
                if os.path.getmtime(os.path.join(dirpath, fn)) > dist_mtime:
                    return True
    for meta in (
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "vite.config.ts",
        "vite.config.js",
    ):
        mp = web_dir / meta
        if mp.exists() and mp.stat().st_mtime > dist_mtime:
            return True
    return False


def _run_npm_install_deterministic(
    npm: str,
    cwd: Path,
    *,
    extra_args: tuple[str, ...] = (),
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Run a deterministic npm install that does not mutate ``package-lock.json``.

    Prefers ``npm ci`` (strict, lockfile-preserving) when a lockfile is present;
    falls back to ``npm install`` only if ``npm ci`` fails (e.g. lockfile out of
    sync on a WIP checkout).  Without this, ``npm install`` on npm ≥ 10 silently
    rewrites committed lockfiles (stripping ``"peer": true`` etc.), which leaves
    the working tree dirty and causes the next ``easybci update`` to stash the
    lockfile — repeatedly.
    """
    lockfile = cwd / "package-lock.json"
    if lockfile.exists():
        ci_cmd = [npm, "ci", *extra_args]
        ci_result = subprocess.run(
            ci_cmd,
            cwd=cwd,
            capture_output=capture_output,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if ci_result.returncode == 0:
            return ci_result
        # Fall through to `npm install` — lockfile may be out of sync on a
        # WIP fork/branch, or `npm ci` may not be available on very old npm.
    install_cmd = [npm, "install", *extra_args]
    return subprocess.run(
        install_cmd,
        cwd=cwd,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _build_web_ui(web_dir: Path, *, fatal: bool = False) -> bool:
    """Build the web UI frontend if npm is available.

    Args:
        web_dir: Path to the ``web/`` source directory.
        fatal: If True, print error guidance and return False on failure
               instead of a soft warning (used by ``easybci web``).

    Returns True if the build succeeded or was skipped (no package.json).
    """
    if not (web_dir / "package.json").exists():
        return True

    if not _web_ui_build_needed(web_dir):
        return True

    # Console-encoding-safe print: Windows consoles default to cp1252
    # (or similar) and will raise UnicodeEncodeError on arrow / check
    # glyphs unless PYTHONIOENCODING=utf-8 is set. Routing every print
    # in this function through _say() with errors="replace" keeps the
    # build path usable on a stock `py -m easybci_cli.main web` invocation.
    def _say(text: str) -> None:
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = getattr(sys.stdout, "encoding", None) or "ascii"
            print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))

    npm = shutil.which("npm")
    if not npm:
        if fatal:
            _say("Web UI frontend not built and npm is not available.")
            _say("Install Node.js, then run:  cd web && npm install && npm run build")
        return not fatal
    _say("→ Building web UI...")

    def _relay(result: "subprocess.CompletedProcess") -> None:
        """Print captured npm output so users can see *why* a step failed.

        Windows users hitting `rm -rf` / `cp -r` errors (or any other
        sync-assets / Vite failure) would otherwise see only ``Web UI
        build failed`` with no hint of the underlying cause, because
        the npm calls run with ``capture_output=True``.
        """
        for blob in (result.stdout, result.stderr):
            if not blob:
                continue
            text = blob.decode("utf-8", errors="replace").rstrip() if isinstance(blob, bytes) else blob.rstrip()
            if text:
                _say(text)

    r1 = _run_npm_install_deterministic(npm, web_dir, extra_args=("--silent",))
    if r1.returncode != 0:
        _say(
            f"  {'✗' if fatal else '⚠'} Web UI npm install failed"
            + ("" if fatal else " (easybci web will not be available)")
        )
        _relay(r1)
        if fatal:
            _say("  Run manually:  cd web && npm install && npm run build")
        return False
    # First attempt
    r2 = subprocess.run(
        [npm, "run", "build"],
        cwd=web_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r2.returncode != 0:
        # Retry once after a short delay — covers boot-time races on Windows
        # (antivirus scanning Node.js binaries, npm cache not ready, transient
        # I/O when launched via Scheduled Task at logon).
        _time.sleep(3)
        r2 = subprocess.run(
            [npm, "run", "build"],
            cwd=web_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    if r2.returncode != 0:
        stderr_preview = (r2.stderr or "").strip()
        stderr_tail = "\n  ".join(stderr_preview.splitlines()[-10:]) if stderr_preview else ""
        dist_dir = web_dir.parent / "easybci_cli" / "web_dist"
        dist_index = dist_dir / "index.html"

        # If a stale dist exists, serve it as a fallback instead of failing.
        # A stale UI is far better than no UI for non-interactive callers
        # (Windows Scheduled Tasks, CI).
        if dist_index.exists():
            _say("  ⚠ Web UI build failed — serving stale dist as fallback")
            if stderr_tail:
                _say(f"  Build error:\n  {stderr_tail}")
            return True

        _say(
            f"  {'✗' if fatal else '⚠'} Web UI build failed"
            + ("" if fatal else " (easybci web will not be available)")
        )
        _relay(r2)
        if fatal:
            _say("  Run manually:  cd web && npm install && npm run build")
        return False
    _say("  ✓ Web UI built")
    return True


def _find_stale_dashboard_pids() -> list[int]:
    """Return PIDs of ``easybci dashboard`` processes other than ourselves.

    ``easybci dashboard`` is a long-lived server process commonly started and
    forgotten.  When ``easybci update`` replaces files on disk, the running
    process keeps the old Python backend in memory while the JS bundle on
    disk is updated, causing a silent frontend/backend mismatch (e.g. new
    auth headers the old backend doesn't recognise → every API call 401s).

    The dashboard has no service manager (systemd / launchd), no PID file,
    and we can't know the original launch args — so the only sane action
    after an update is to kill the stale process and let the user restart
    it.  This helper is just the detection step; see
    ``_kill_stale_dashboard_processes`` for the kill.

    Returns an empty list on any scan error (missing ps/wmic, timeout, etc.).
    """
    patterns = [
        "easybci dashboard",
        "easybci_cli.main dashboard",
        "easybci_cli/main.py dashboard",
    ]
    self_pid = os.getpid()
    dashboard_pids: list[int] = []

    try:
        # Scan the process table via ps and match against explicit patterns.
        # Using ps (rather than `pgrep.*easybci.*dashboard"`) keeps us
        # consistent with `easybci_cli.gateway._scan_gateway_pids` and avoids
        # the greedy regex matching unrelated cmdlines that merely contain
        # both words (e.g. a chat session discussing "dashboard").
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,command="],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            for line in getattr(result, "stdout", "").split("\n"):
                stripped = line.strip()
                if not stripped or "grep" in stripped:
                    continue
                parts = stripped.split(None, 1)
                if len(parts) != 2:
                    continue
                try:
                    pid = int(parts[0])
                except ValueError:
                    continue
                command = parts[1]
                if any(p in command for p in patterns) and pid != self_pid:
                    dashboard_pids.append(pid)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []

    return dashboard_pids


def _kill_stale_dashboard_processes(
    reason: str = "the running backend no longer matches the updated frontend",
) -> None:
    """Kill running ``easybci dashboard`` processes.

    Called at the end of ``easybci update`` (default ``reason``) and also
    from ``easybci dashboard --stop`` (which overrides ``reason``).  The
    dashboard has no service manager, so after a code update the running
    process is guaranteed to be serving stale Python against a
    freshly-updated JS bundle.  Leaving it alive produces silent
    frontend/backend mismatches (new auth headers the old backend doesn't
    recognise → every API call 401s).

    POSIX: SIGTERM, wait up to ~3s for graceful exit, SIGKILL any survivors.

    The dashboard isn't auto-restarted because we don't know the original
    launch args (--host, --port, --insecure, --tui, --no-open).  The user
    restarts it manually; a hint is printed.
    """
    pids = _find_stale_dashboard_pids()
    if not pids:
        return

    print()
    print(f"⟲ Stopping {len(pids)} dashboard process(es) ({reason})")

    killed: list[int] = []
    failed: list[tuple[int, str]] = []

    import signal as _signal
    import time as _time

    # SIGTERM first — give each process a chance to shut down cleanly
    # (uvicorn closes its socket, flushes logs, etc.).
    for pid in pids:
        try:
            os.kill(pid, _signal.SIGTERM)
        except ProcessLookupError:
            # Already gone — count as killed.
            killed.append(pid)
        except (PermissionError, OSError) as e:
            failed.append((pid, str(e)))

    # Poll for exit up to ~3s total.
    deadline = _time.monotonic() + 3.0
    pending = [
        p for p in pids if p not in killed and p not in {f[0] for f in failed}
    ]
    while pending and _time.monotonic() < deadline:
        _time.sleep(0.1)
        still_pending = []
        from services.gateway.status import _pid_exists
        for pid in pending:
            if _pid_exists(pid):
                still_pending.append(pid)
            else:
                killed.append(pid)
        pending = still_pending

    # SIGKILL any survivors.
    for pid in pending:
        try:
            os.kill(pid, _signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            killed.append(pid)
        except (PermissionError, OSError) as e:
            failed.append((pid, str(e)))

    for pid in killed:
        print(f"    ✓ stopped PID {pid}")
    for pid, err_msg in failed:
        print(f"    ✗ failed to stop PID {pid}: {err_msg}")

    if killed:
        print("  Restart the dashboard when you're ready:")
        print("    easybci dashboard --port <port>")


# Back-compat alias: some tests and any external callers may import the old
# warn-only name.  The new behaviour (kill stale processes) replaces it.
_warn_stale_dashboard_processes = _kill_stale_dashboard_processes


def _coalesce_session_name_args(argv: list) -> list:
    """Join unquoted multi-word session names after -c/--continue and -r/--resume.

    When a user types ``easybci -c Pokemon Agent Dev`` without quoting the
    session name, argparse sees three separate tokens.  This function merges
    them into a single argument so argparse receives
    ``['-c', 'Pokemon Agent Dev']`` instead.

    Tokens are collected after the flag until we hit another flag (``-*``)
    or a known top-level subcommand.
    """
    _SUBCOMMANDS = {
        "chat",
        "model",
        "gateway",
        "setup",
        "login",
        "logout",
        "auth",
        "status",
        "doctor",
        "config",
        "skills",
        "tools",
        "sessions",
        "version",
        "profile",
        "dashboard",
        "plugins",
        "memory",
        "logs",
    }
    _SESSION_FLAGS = {"-c", "--continue", "-r", "--resume"}

    result = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in _SESSION_FLAGS:
            result.append(token)
            i += 1
            # Collect subsequent non-flag, non-subcommand tokens as one name
            parts: list = []
            while (
                i < len(argv)
                and not argv[i].startswith("-")
                and argv[i] not in _SUBCOMMANDS
            ):
                parts.append(argv[i])
                i += 1
            if parts:
                result.append(" ".join(parts))
        else:
            result.append(token)
            i += 1
    return result


def cmd_profile(args):
    """Profile management — create, delete, list, switch, alias."""
    from easybci_cli.profiles import (
        list_profiles,
        create_profile,
        delete_profile,
        seed_profile_skills,
        set_active_profile,
        get_active_profile_name,
        check_alias_collision,
        create_wrapper_script,
        remove_wrapper_script,
        _is_wrapper_dir_in_path,
        _get_wrapper_dir,
    )
    from easybci_lib.constants import display_easybci_home

    action = getattr(args, "profile_action", None)

    if action is None:
        # Bare `easybci profile` — show current profile status
        profile_name = get_active_profile_name()
        dhh = display_easybci_home()
        print(f"\nActive profile: {profile_name}")
        print(f"Path:           {dhh}")

        profiles = list_profiles()
        for p in profiles:
            if p.name == profile_name or (profile_name == "default" and p.is_default):
                if p.model:
                    print(
                        f"Model:          {p.model}"
                        + (f" ({p.provider})" if p.provider else "")
                    )
                print(
                    f"Gateway:        {'running' if p.gateway_running else 'stopped'}"
                )
                print(f"Skills:         {p.skill_count} installed")
                if p.alias_path:
                    print(f"Alias:          {p.name} → easybci -p {p.name}")
                break
        print()
        return

    if action == "list":
        profiles = list_profiles()
        active = get_active_profile_name()

        if not profiles:
            print("No profiles found.")
            return

        # Header
        print(
            f"\n {'Profile':<16} {'Model':<28} {'Gateway':<12} "
            f"{'Alias':<12} {'Distribution'}"
        )
        print(
            f" {'─' * 15}    {'─' * 27}    {'─' * 11}    "
            f"{'─' * 11}    {'─' * 20}"
        )

        for p in profiles:
            marker = (
                " ◆"
                if (p.name == active or (active == "default" and p.is_default))
                else "  "
            )
            name = p.name
            model = (p.model or "—")[:26]
            gw = "running" if p.gateway_running else "stopped"
            alias = p.name if p.alias_path else "—"
            if p.is_default:
                alias = "—"
            if p.distribution_name:
                dist = f"{p.distribution_name}@{p.distribution_version or '?'}"
                dist = dist[:30]
            else:
                dist = "—"
            print(f"{marker}{name:<15} {model:<28} {gw:<12} {alias:<12} {dist}")
        print()

    elif action == "use":
        name = args.profile_name
        try:
            set_active_profile(name)
            if name == "default":
                print(f"Switched to: default (~/.easybci)")
            else:
                print(f"Switched to: {name}")
        except (ValueError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    elif action == "create":
        name = args.profile_name
        clone = getattr(args, "clone", False)
        clone_all = getattr(args, "clone_all", False)
        no_alias = getattr(args, "no_alias", False)
        no_skills = getattr(args, "no_skills", False)

        try:
            clone_from = getattr(args, "clone_from", None)

            profile_dir = create_profile(
                name=name,
                clone_from=clone_from,
                clone_all=clone_all,
                clone_config=clone,
                no_alias=no_alias,
                no_skills=no_skills,
                share_skills=getattr(args, "share_skills", False),
                share_memories=getattr(args, "share_memories", False),
                share_config=getattr(args, "share_config", False),
            )
            print(f"\nProfile '{name}' created at {profile_dir}")
            if getattr(args, "share_skills", False):
                print(f"  ↳ skills/    → symlinked to ~/.easybci/skills (shared)")
            if getattr(args, "share_memories", False):
                print(f"  ↳ memories/  → symlinked to ~/.easybci/memories (shared)")
            if getattr(args, "share_config", False):
                print(f"  ↳ config.yaml + .env → symlinked to ~/.easybci/ (shared)")

            if clone or clone_all:
                source_label = (
                    getattr(args, "clone_from", None) or get_active_profile_name()
                )
                if clone_all:
                    print(f"Full copy from {source_label}.")
                else:
                    print(
                        f"Cloned config, .env, SOUL.md, and skills from {source_label}."
                    )

            # Seed bundled skills (skip if --clone-all already copied them, or
            # if --no-skills was passed — in which case seed_profile_skills()
            # honors the marker file and returns skipped_opt_out=True).
            if not clone_all:
                result = seed_profile_skills(profile_dir)
                if result and result.get("skipped_opt_out"):
                    print(
                        "No bundled skills seeded (--no-skills). "
                        "Delete .no-bundled-skills in the profile to opt back in."
                    )
                elif result:
                    copied = len(result.get("copied", []))
                    print(f"{copied} bundled skills synced.")
                else:
                    print(
                        "⚠ Skills could not be seeded. Run `{} update` to retry.".format(
                            name
                        )
                    )

            # Create wrapper alias
            if not no_alias:
                collision = check_alias_collision(name)
                if collision:
                    print(f"\n⚠ Cannot create alias '{name}' — {collision}")
                    print(
                        f"  Choose a custom alias:  easybci profile alias {name} --name <custom>"
                    )
                    print(f"  Or access via flag:     easybci -p {name} chat")
                else:
                    wrapper_path = create_wrapper_script(name)
                    if wrapper_path:
                        print(f"Wrapper created: {wrapper_path}")
                        if not _is_wrapper_dir_in_path():
                            print(f"\n⚠ {_get_wrapper_dir()} is not in your PATH.")
                            print(
                                f"  Add to your shell config (~/.bashrc or ~/.zshrc):"
                            )
                            print(f'    export PATH="$HOME/.local/bin:$PATH"')

            # Profile dir for display
            try:
                profile_dir_display = "~/" + str(profile_dir.relative_to(Path.home()))
            except ValueError:
                profile_dir_display = str(profile_dir)

            # Next steps
            print(f"\nNext steps:")
            print(f"  {name} setup              Configure API keys and model")
            print(f"  {name} chat               Start chatting")
            print(f"  {name} gateway start      Start the messaging gateway")
            if clone or clone_all:
                print(f"\n  Edit {profile_dir_display}/.env for different API keys")
                print(f"  Edit {profile_dir_display}/SOUL.md for different personality")
            else:
                print(
                    f"\n  ⚠ This profile has no API keys yet. Run '{name} setup' first,"
                )
                print(f"    or it will inherit keys from your shell environment.")
                print(f"  Edit {profile_dir_display}/SOUL.md to customize personality")
            print()

        except (ValueError, FileExistsError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    elif action == "delete":
        name = args.profile_name
        yes = getattr(args, "yes", False)
        try:
            delete_profile(name, yes=yes)
        except (ValueError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    elif action == "show":
        name = args.profile_name
        from easybci_cli.profiles import (
            get_profile_dir,
            profile_exists,
            _read_config_model,
            _check_gateway_running,
            _count_skills,
            _read_distribution_meta,
        )

        if not profile_exists(name):
            print(f"Error: Profile '{name}' does not exist.")
            sys.exit(1)
        profile_dir = get_profile_dir(name)
        model, provider = _read_config_model(profile_dir)
        gw = _check_gateway_running(profile_dir)
        skills = _count_skills(profile_dir)
        dist_name, dist_version, dist_source = _read_distribution_meta(profile_dir)
        wrapper = _get_wrapper_dir() / name

        print(f"\nProfile: {name}")
        print(f"Path:    {profile_dir}")
        if model:
            print(f"Model:   {model}" + (f" ({provider})" if provider else ""))
        print(f"Gateway: {'running' if gw else 'stopped'}")
        print(f"Skills:  {skills}")
        print(
            f".env:    {'exists' if (profile_dir / '.env').exists() else 'not configured'}"
        )
        print(
            f"SOUL.md: {'exists' if (profile_dir / 'SOUL.md').exists() else 'not configured'}"
        )
        if dist_name:
            print(f"Distribution: {dist_name}@{dist_version or '?'}")
            if dist_source:
                print(f"Installed from: {dist_source}")
            print(f"  (run `easybci profile info {name}` for full manifest)")
        if wrapper.exists():
            print(f"Alias:   {wrapper}")
        print()

    elif action == "alias":
        name = args.profile_name
        remove = getattr(args, "remove", False)
        custom_name = getattr(args, "alias_name", None)

        from easybci_cli.profiles import profile_exists

        if not profile_exists(name):
            print(f"Error: Profile '{name}' does not exist.")
            sys.exit(1)

        alias_name = custom_name or name

        if remove:
            if remove_wrapper_script(alias_name):
                print(f"✓ Removed alias '{alias_name}'")
            else:
                print(f"No alias '{alias_name}' found to remove.")
        else:
            collision = check_alias_collision(alias_name)
            if collision:
                print(f"Error: {collision}")
                sys.exit(1)
            wrapper_path = create_wrapper_script(alias_name)
            if wrapper_path:
                # If custom name, write the profile name into the wrapper
                if custom_name:
                    wrapper_path.write_text(f'#!/bin/sh\nexec easybci -p {name} "$@"\n')
                print(f"✓ Alias created: {wrapper_path}")
                if not _is_wrapper_dir_in_path():
                    print(f"⚠ {_get_wrapper_dir()} is not in your PATH.")

    elif action == "rename":
        from easybci_cli.profiles import rename_profile

        try:
            new_dir = rename_profile(args.old_name, args.new_name)
            print(f"\nProfile renamed: {args.old_name} → {args.new_name}")
            print(f"Path: {new_dir}\n")
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    elif action == "export":
        from easybci_cli.profiles import export_profile

        name = args.profile_name
        output = args.output or f"{name}.tar.gz"
        try:
            result_path = export_profile(name, output)
            print(f"✓ Exported '{name}' to {result_path}")
        except (ValueError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    elif action == "import":
        from easybci_cli.profiles import import_profile

        try:
            profile_dir = import_profile(
                args.archive, name=getattr(args, "import_name", None)
            )
            name = profile_dir.name
            print(f"✓ Imported profile '{name}' at {profile_dir}")

            # Offer to create alias
            collision = check_alias_collision(name)
            if not collision:
                wrapper_path = create_wrapper_script(name)
                if wrapper_path:
                    print(f"  Wrapper created: {wrapper_path}")
            print()
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            print(f"Error: {e}")
            sys.exit(1)


def _report_dashboard_status() -> int:
    """Print ``easybci dashboard`` PIDs and return the count.

    Uses the same detection logic as ``_find_stale_dashboard_pids`` (the
    current process is excluded, but since ``easybci dashboard --status``
    runs in a short-lived CLI process that never matches the pattern,
    the exclusion is irrelevant here).
    """
    pids = _find_stale_dashboard_pids()
    if not pids:
        print("No easybci dashboard processes running.")
        return 0

    print(f"{len(pids)} easybci dashboard process(es) running:")
    for pid in pids:
        # Best-effort: show the full cmdline so users can tell profiles apart.
        cmdline = ""
        try:
            cmdline_path = f"/proc/{pid}/cmdline"
            if os.path.exists(cmdline_path):
                with open(cmdline_path, "rb") as f:
                    cmdline = (
                        f.read()
                        .replace(b"\x00", b" ")
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
        except (OSError, ValueError):
            pass
        if cmdline:
            print(f"    PID {pid}: {cmdline}")
        else:
            print(f"    PID {pid}")
    return len(pids)


def cmd_dashboard(args):
    """Start the web UI server, or (with --stop/--status) manage running ones."""
    # --status: report running dashboards and exit, no deps needed.
    if getattr(args, "status", False):
        count = _report_dashboard_status()
        sys.exit(0 if count == 0 else 0)  # status is informational, always 0

    # --stop: kill any running dashboards and exit, no deps needed.
    if getattr(args, "stop", False):
        pids = _find_stale_dashboard_pids()
        if not pids:
            print("No easybci dashboard processes running.")
            sys.exit(0)
        # Reuse the same SIGTERM-grace-SIGKILL path used after `easybci update`.
        _kill_stale_dashboard_processes(reason="requested via --stop")
        # _kill_stale_dashboard_processes prints outcomes itself.  Exit 0 if
        # we killed at least one, 1 if they were all unkillable.
        remaining = _find_stale_dashboard_pids()
        sys.exit(1 if remaining else 0)

    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as e:
        print("Web UI dependencies not installed (need fastapi + uvicorn).")
        print(
            f"Re-install the package into this interpreter so metadata updates apply:\n"
            f"  cd {PROJECT_ROOT}\n"
            f"  {sys.executable} -m pip install -e .\n"
            "If `pip` is missing in this venv, use:  uv pip install -e ."
        )
        print(f"Import error: {e}")
        sys.exit(1)

    # --- Resolve dashboard + gateway ports (kill stale, slide on conflict) ---
    def _port_owner_pid(port: int) -> Optional[int]:
        """Return PID of process listening on 127.0.0.1:<port>, or None."""
        try:
            import psutil
        except ImportError:
            return None
        try:
            for conn in psutil.net_connections(kind="inet"):
                if (conn.status == psutil.CONN_LISTEN
                        and conn.laddr and conn.laddr.port == port
                        and conn.laddr.ip in ("127.0.0.1", "0.0.0.0", "::", "::1")):
                    return conn.pid
        except (psutil.AccessDenied, OSError):
            pass
        return None

    def _is_easybci_proc(pid: int) -> bool:
        try:
            import psutil
            p = psutil.Process(pid)
            cmdline = " ".join(p.cmdline()).lower()
            return ("easybci" in cmdline) or ("services.gateway.run" in cmdline) or ("run_agent" in cmdline)
        except Exception:
            return False

    def _loopback_urlopen(req_or_url, *, timeout: float = 1.5):
        """Open a loopback URL directly without routing through HTTP_PROXY."""
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req_or_url, timeout=timeout)

    def _is_responsive(port: int, role: str) -> bool:
        """Probe whether a port has a live easybci server (responsive HTTP)."""
        import urllib.error
        url = (f"http://127.0.0.1:{port}/health" if role == "Gateway"
               else f"http://127.0.0.1:{port}/api/status")
        try:
            with _loopback_urlopen(url, timeout=1.5) as r:
                return 200 <= r.status < 500
        except urllib.error.HTTPError as e:
            return 200 <= e.code < 500
        except Exception:
            return False

    def _resolve_port(requested: int, role: str, user_explicit: bool) -> int:
        """Pick a usable port: reclaim stale easybci procs, slide on live conflict.

        - Free port → use it.
        - Easybci process holding it AND responsive to HTTP → live concurrent instance,
          slide to next port (don't kill peers!).
        - Easybci process holding it but UNRESPONSIVE → stale/zombie, terminate & reuse.
        - Foreign process → slide (or error if user pinned --port).
        """
        import socket as _sk, time as _time
        for offset in range(0, 50):
            candidate = requested + offset
            owner = _port_owner_pid(candidate)
            if owner is None:
                with _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM) as s:
                    s.setsockopt(_sk.SOL_SOCKET, _sk.SO_REUSEADDR, 1)
                    try:
                        s.bind(("127.0.0.1", candidate))
                    except OSError:
                        continue
                if offset > 0:
                    print(f"  · {role} port {requested} taken, using {candidate}")
                return candidate
            if _is_easybci_proc(owner):
                if _is_responsive(candidate, role):
                    if user_explicit:
                        raise SystemExit(
                            f"✗ {role} port {candidate} is held by a live easybci instance "
                            f"(PID {owner}). Stop it first or omit --port to use another."
                        )
                    print(f"  · {role} port {candidate} held by live easybci PID {owner}, sliding...")
                    continue
                print(f"  · Found stale easybci {role} (PID {owner}) on :{candidate}, terminating...")
                try:
                    import psutil
                    p = psutil.Process(owner)
                    p.terminate()
                    try:
                        p.wait(timeout=4)
                    except psutil.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=2)
                except Exception as _e:
                    print(f"    ⚠ Could not stop PID {owner}: {_e}")
                _time.sleep(0.4)
                if _port_owner_pid(candidate) is None:
                    return candidate
                continue
            if user_explicit:
                raise SystemExit(
                    f"✗ {role} port {candidate} is in use by foreign PID {owner}. "
                    f"Pick a different --port."
                )
            print(f"  · {role} port {candidate} held by foreign PID {owner}, sliding...")
        raise SystemExit(f"✗ Could not find a free {role} port near {requested}")

    _user_explicit_dash = any(a == "--port" or a.startswith("--port=") for a in sys.argv)
    args.port = _resolve_port(args.port, "Dashboard", _user_explicit_dash)

    # --- Auto-start Gateway if not running (unless --no-gateway) ---
    gateway_proc = None
    if not getattr(args, "no_gateway", False):
        # Check if a live gateway is already running for this EASYBCI_HOME.
        # Gateway enforces single-instance per home via PID file, so multiple
        # dashboard instances must share one gateway (it's stateless / multi-session).
        # BUT — that's only true when the live gateway has the SAME EASYBCI_HOME
        # as us. A profile-scoped dashboard must NOT reuse a gateway tied to a
        # different profile (sessions/logs would land in the wrong home).
        from easybci_lib.constants import get_easybci_home as _get_home_fn
        _my_home = str(_get_home_fn().resolve())

        def _probe_gateway(port: int, key: str) -> "GatewayProbe":
            """Read what the Gateway on *port* says about itself.

            ``accepts_key`` is measured with OUR key, not by asking whether
            auth is required: a Gateway holding a different key also answers
            401 to an unauthenticated probe, and confusing "needs a key" with
            "rejects mine" is what made a key mismatch look like a healthy
            instance.
            """
            from easybci_cli.gateway import GatewayProbe, resolve_gateway_home

            probe = GatewayProbe(port=port)
            try:
                import json as _json
                with _loopback_urlopen(
                    f"http://127.0.0.1:{port}/health/detailed", timeout=1.5
                ) as r:
                    payload = _json.loads(r.read().decode("utf-8"))
            except Exception:
                return probe
            probe.pid = payload.get("pid")
            probe.home = resolve_gateway_home(payload, probe.pid)
            probe.accepts_key = _gateway_accepts_key(port, key)
            return probe

        def _gateway_accepts_key(port: int, key: str) -> Optional[bool]:
            """True when the Gateway serves /v1 with *key*; None if unknown."""
            import urllib.request, urllib.error
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
            if key:
                req.add_header("Authorization", f"Bearer {key}")
            try:
                with _loopback_urlopen(req, timeout=2.0) as r:
                    return 200 <= r.status < 300
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    return False
                return None
            except Exception:
                return None

        def _retire_gateway(port: int, pid: int) -> None:
            """Stop a same-home Gateway holding a stale key, so ours can bind.

            SIGTERM carries a takeover marker first so the target treats this
            as planned (exit 0) instead of a crash. Its PID file and scoped
            locks are ours to clean when it is gone.
            """
            import time as _time
            from services.gateway.status import (
                clear_takeover_marker,
                get_running_pid,
                release_all_scoped_locks,
                remove_pid_file,
                terminate_pid,
                write_takeover_marker,
            )

            print(f"  · Gateway on :{port} (PID {pid}) holds a different access "
                  f"key than .env — replacing it so this dashboard can talk to it")
            try:
                write_takeover_marker(pid)
                terminate_pid(pid, force=False)
            except (ProcessLookupError, PermissionError, OSError) as _e:
                logger.debug("Could not signal gateway PID %s: %s", pid, _e)
            for _ in range(50):
                if _port_owner_pid(port) is None:
                    break
                _time.sleep(0.1)
            else:
                try:
                    terminate_pid(pid, force=True)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                _time.sleep(0.3)
            if get_running_pid() == pid:
                remove_pid_file()
            try:
                clear_takeover_marker()
                release_all_scoped_locks(owner_pid=pid)
            except Exception:
                pass

        # The Gateway authenticates every /v1 call against API_SERVER_KEY, and
        # warns on every start when it has none. Generate and persist one up
        # front so a fresh start is covered, then hand it to the child (its
        # environment is built below) and let the proxy forward it server-side
        # — the WebUI's bundle reads the key at build time, so it cannot.
        from easybci_cli.gateway import RESTART, decide_gateway_reuse as _decide_reuse
        from easybci_cli.gateway import ensure_api_server_key as _ensure_key

        _gateway_key = _ensure_key()
        if _gateway_key:
            # Ensure the in-process dashboard reverse-proxy uses the exact key
            # handed to the Gateway child (even if an empty API_SERVER_KEY=""
            # was present in os.environ).
            os.environ["API_SERVER_KEY"] = _gateway_key

        _existing_gw_port = None
        _probed = None
        for _probe_port in dict.fromkeys(
            (int(os.environ.get("EASYBCI_GATEWAY_PORT", "8642")), 8642)
        ):
            if _is_responsive(_probe_port, "Gateway"):
                _probed = _probe_gateway(_probe_port, _gateway_key)
                break

        if _probed is not None:
            _decision = _decide_reuse(_probed, _my_home, bool(_gateway_key))
            if _decision == RESTART:
                _old_pid = _probed.pid or _port_owner_pid(_probed.port)
                if _old_pid:
                    _retire_gateway(_probed.port, _old_pid)
                else:
                    print(f"  · Gateway on :{_probed.port} rejects this "
                          f"install's key but its PID is unknown; leaving it alone")
            elif _decision == "reuse":
                _existing_gw_port = _probed.port
            else:
                print(f"  · Gateway on :{_probed.port} serves a different "
                      f"EASYBCI_HOME — not reusing it")

        if _existing_gw_port is not None:
            print(f"  · Reusing live Gateway on :{_existing_gw_port} (same EASYBCI_HOME)")
            gateway_port = _existing_gw_port
            os.environ["EASYBCI_GATEWAY_PORT"] = str(gateway_port)
        else:
            _requested_gateway_port = int(os.environ.get("EASYBCI_GATEWAY_PORT", "8642"))
            _user_explicit_gw = "EASYBCI_GATEWAY_PORT" in os.environ
            gateway_port = _resolve_port(_requested_gateway_port, "Gateway", _user_explicit_gw)
            os.environ["EASYBCI_GATEWAY_PORT"] = str(gateway_port)

            print(f"→ Starting Gateway API server on port {gateway_port}...")
            import subprocess
            from easybci_lib.constants import get_easybci_home as _get_home
            _logs_dir = _get_home() / "logs"
            _logs_dir.mkdir(parents=True, exist_ok=True)
            _gw_env = {
                **os.environ,
                "API_SERVER_ENABLED": "true",
                "API_SERVER_PORT": str(gateway_port),
                "API_SERVER_HOST": os.environ.get("EASYBCI_GATEWAY_HOST", "127.0.0.1"),
                "GATEWAY_ALLOW_ALL_USERS": os.environ.get("GATEWAY_ALLOW_ALL_USERS", "true"),
                "API_SERVER_CORS_ORIGINS": os.environ.get(
                    "API_SERVER_CORS_ORIGINS",
                    # Allow all dashboard ports in the slide range (+50) so
                    # multi-instance dashboards can talk to the shared gateway.
                    ",".join(f"http://127.0.0.1:{9119 + i}" for i in range(0, 50))
                    + "," + ",".join(f"http://localhost:{9119 + i}" for i in range(0, 50)),
                ),
            }
            if _gateway_key:
                _gw_env["API_SERVER_KEY"] = _gateway_key
            _gw_stdout = open(_logs_dir / "gateway.stdout.log", "ab")
            _gw_stderr = open(_logs_dir / "gateway.stderr.log", "ab")
            try:
                gateway_proc = subprocess.Popen(
                    [sys.executable, "-m", "services.gateway.run"],
                    cwd=str(PROJECT_ROOT),
                    env=_gw_env,
                    stdout=_gw_stdout,
                    stderr=_gw_stderr,
                )
            finally:
                _gw_stdout.close()
                _gw_stderr.close()

            # Poll /health until the Gateway is genuinely listening (up to 15s)
            # instead of a fixed sleep that can lose the startup race on cold
            # imports and trigger a false "Gateway not running" banner.
            import time as _gw_time
            _deadline = _gw_time.monotonic() + 15.0
            _gw_ready = False
            while _gw_time.monotonic() < _deadline:
                if gateway_proc.poll() is not None:
                    break
                if _is_responsive(gateway_port, "Gateway"):
                    _gw_ready = True
                    break
                _gw_time.sleep(0.2)

            if gateway_proc.poll() is not None:
                print("  ⚠ Gateway failed to start (exit code {}). See {}".format(
                    gateway_proc.returncode, _logs_dir / "gateway.stderr.log"))
                gateway_proc = None
            elif _gw_ready:
                print(f"  ✓ Gateway started (PID {gateway_proc.pid})")
            else:
                print(f"  ⚠ Gateway (PID {gateway_proc.pid}) did not become ready within 15s; continuing")

    if "EASYBCI_WEB_DIST" not in os.environ and not getattr(args, "skip_build", False):
        if not _build_web_ui(PROJECT_ROOT / "web", fatal=True):
            sys.exit(1)
    elif getattr(args, "skip_build", False):
        # --skip-build trusts the caller to have pre-built the web UI.
        # Verify the dist actually exists; otherwise the server will start
        # and serve 404s with no obvious cause.
        _dist_root = (
            Path(os.environ["EASYBCI_WEB_DIST"])
            if "EASYBCI_WEB_DIST" in os.environ
            else PROJECT_ROOT / "easybci_cli" / "web_dist"
        )
        if not (_dist_root / "index.html").exists():
            print(f"✗ --skip-build was passed but no web dist found at: {_dist_root}")
            print("  Pre-build first:  cd web && npm install && npm run build")
            print("  Or drop --skip-build to build automatically.")
            sys.exit(1)
        print(f"→ Skipping web UI build (--skip-build); using dist at {_dist_root}")

    from easybci_cli.web_server import start_server

    embedded_chat = args.tui or os.environ.get("EASYBCI_DASHBOARD_TUI") == "1"
    try:
        start_server(
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            allow_public=getattr(args, "insecure", False),
            embedded_chat=embedded_chat,
        )
    finally:
        if gateway_proc is not None and gateway_proc.poll() is None:
            print("→ Stopping Gateway (PID {})...".format(gateway_proc.pid))
            gateway_proc.terminate()
            try:
                gateway_proc.wait(timeout=5)
            except Exception:
                gateway_proc.kill()


def cmd_logs(args):
    """View and filter EasyBCI log files."""
    from easybci_cli.logs import tail_log, list_logs

    log_name = getattr(args, "log_name", "agent") or "agent"

    if log_name == "list":
        list_logs()
        return

    tail_log(
        log_name,
        num_lines=getattr(args, "lines", 50),
        follow=getattr(args, "follow", False),
        level=getattr(args, "level", None),
        session=getattr(args, "session", None),
        since=getattr(args, "since", None),
        component=getattr(args, "component", None),
    )


_BUILTIN_SUBCOMMANDS = frozenset(
    {
        "auth", "config", "dashboard", "doctor",
        "fallback", "finalize", "gateway",
        "login", "logout", "logs", "memory", "migrate-work-dir",
        "model", "plugins", "profile", "sessions", "setup",
        "skills", "status", "tools", "verify-repro",
        "version", "chat", "pipelines", "registry", "experience", "federation",
        "reference",
        # Help-ish invocations — plugin commands not being listed in
        # top-level --help is an acceptable trade-off for skipping an
        # expensive eager import of every bundled plugin module.
        "help",
    }
)


# Top-level flags that take a value. Needed by ``_first_positional_argv``
# so that in ``easybci -m gpt5 chat``, ``gpt5`` is correctly skipped as a
# flag value rather than misclassified as a subcommand. Kept in sync with
# the top-level flags declared in ``easybci_cli/_parser.py``.
#
# Correctness-safe either way: missing an entry here only makes the
# fast-path bail out too eagerly (we run plugin discovery when we didn't
# need to); extra entries would make us skip a real positional.
_TOP_LEVEL_VALUE_FLAGS = frozenset(
    {
        "-z", "--oneshot",
        "-m", "--model",
        "--provider",
        "-t", "--toolsets",
        "-r", "--resume",
        "-s", "--skills",
        # ``-c / --continue`` is nargs='?' (optional value). Treat it as
        # value-taking: if the next token is a subcommand-looking word
        # the user almost certainly meant it as the session name, and
        # either interpretation keeps us on the safe side.
        "-c", "--continue",
    }
)


def _first_positional_argv() -> str | None:
    """Return the first non-flag, non-flag-value token in ``sys.argv[1:]``.

    Used by ``main()`` to decide whether plugin discovery has to run at
    argparse-setup time. Handles common invocations like
    ``easybci -m gpt5 --provider openai chat "msg"`` by skipping the
    values attached to known top-level flags.

    Does NOT fully simulate argparse — unknown ``--foo=bar`` / ``--foo
    bar`` flags degrade gracefully (``bar`` may be wrongly classified as
    a positional, which at worst forces a one-time plugin discovery).
    """
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            # Everything after ``--`` is positional.
            if i + 1 < len(argv):
                return argv[i + 1]
            return None
        if tok.startswith("-"):
            # ``--flag=value`` carries its value inline — single token.
            if "=" in tok:
                i += 1
                continue
            if tok in _TOP_LEVEL_VALUE_FLAGS and i + 1 < len(argv):
                i += 2
                continue
            i += 1
            continue
        return tok
    return None


def _plugin_cli_discovery_needed() -> bool:
    """True when the CLI might be invoking a plugin-registered subcommand.

    Returning False lets ``main()`` skip plugin discovery entirely during
    argparse setup, saving ~500-650ms per invocation for users whose
    enabled plugins don't contribute any CLI command.
    """
    first = _first_positional_argv()
    if first is None:
        # Bare ``easybci`` or only flags → defaults to ``chat``.
        return False
    if first in _BUILTIN_SUBCOMMANDS:
        return False
    # Unknown token — could be a plugin subcommand, OR a chat prompt
    # starting with a non-flag word. Either way we need discovery: if it
    # IS a plugin command, argparse needs the subparser; if it's a chat
    # prompt, argparse will route it via positional handling and the
    # extra discovery cost is amortized over a full agent run anyway.
    return True


def main():
    """Main entry point for easybci CLI."""

    _maybe_launch_in_scope(sys.argv)

    from easybci_cli._parser import build_top_level_parser

    parser, subparsers, chat_parser = build_top_level_parser()
    chat_parser.set_defaults(func=cmd_chat)

    # =========================================================================
    # model command
    # =========================================================================
    model_parser = subparsers.add_parser(
        "model",
        help="Select default model and provider",
        description="Interactively select your inference provider and default model",
    )
    model_parser.add_argument(
        "--portal-url",
        help="Portal base URL for BCI Team login (default: production portal)",
    )
    model_parser.add_argument(
        "--inference-url",
        help="Inference API base URL for BCI Team login (default: production inference API)",
    )
    model_parser.add_argument(
        "--client-id",
        default=None,
        help="OAuth client id to use for BCI Team login (default: easybci-cli)",
    )
    model_parser.add_argument(
        "--scope", default=None, help="OAuth scope to request for BCI Team login"
    )
    model_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not attempt to open the browser automatically during BCI Team login",
    )
    model_parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds for BCI Team login (default: 15)",
    )
    model_parser.add_argument(
        "--ca-bundle", help="Path to CA bundle PEM file for BCI Team TLS verification"
    )
    model_parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS verification for BCI Team login (testing only)",
    )
    model_parser.set_defaults(func=cmd_model)

    # =========================================================================
    # fallback command — manage the fallback provider chain
    # =========================================================================
    from easybci_cli.fallback_cmd import cmd_fallback

    fallback_parser = subparsers.add_parser(
        "fallback",
        help="Manage fallback providers (tried when the primary model fails)",
        description=(
            "Manage the fallback provider chain.  Fallback providers are tried "
            "in order when the primary model fails with rate-limit, overload, or "
            "connection errors.  See: "
            "https://github.com/zhuyu-cs/EasyBCI-Data"
        ),
    )
    fallback_subparsers = fallback_parser.add_subparsers(dest="fallback_command")
    fallback_subparsers.add_parser(
        "list",
        aliases=["ls"],
        help="Show the current fallback chain (default when no subcommand)",
    )
    fallback_subparsers.add_parser(
        "add",
        help="Pick a provider + model (same picker as `easybci model`) and append to the chain",
    )
    fallback_subparsers.add_parser(
        "remove",
        aliases=["rm"],
        help="Pick an entry to delete from the chain",
    )
    fallback_subparsers.add_parser(
        "clear",
        help="Remove all fallback entries",
    )
    fallback_parser.set_defaults(func=cmd_fallback)

    # =========================================================================
    # gateway command
    # =========================================================================
    gateway_parser = subparsers.add_parser(
        "gateway",
        help="(Removed) Messaging gateway was removed from this build",
    )
    gateway_parser.set_defaults(func=cmd_gateway)

    # =========================================================================
    # proxy command — local OpenAI-compatible proxy that attaches the user's
    # =========================================================================
    # setup command
    # =========================================================================
    setup_parser = subparsers.add_parser(
        "setup",
        help="Interactive setup wizard",
        description="Configure EasyBCI Agent with an interactive wizard. "
        "Run a specific section: easybci setup model|terminal|tools|agent",
    )
    setup_parser.add_argument(
        "section",
        nargs="?",
        choices=["model", "terminal", "tools", "agent"],
        default=None,
        help="Run a specific setup section instead of the full wizard",
    )
    setup_parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Non-interactive mode (use defaults/env vars)",
    )
    setup_parser.add_argument(
        "--reset", action="store_true", help="Reset configuration to defaults"
    )
    setup_parser.add_argument(
        "--reconfigure",
        action="store_true",
        help="(Default on existing installs.) Re-run the full wizard, "
        "showing current values as defaults. Kept for backwards "
        "compatibility — a bare 'easybci setup' now does this.",
    )
    setup_parser.add_argument(
        "--quick",
        action="store_true",
        help="On existing installs: only prompt for items that are missing "
        "or unset, instead of running the full reconfigure wizard.",
    )
    setup_parser.set_defaults(func=cmd_setup)

    # =========================================================================
    # login command
    # =========================================================================
    login_parser = subparsers.add_parser(
        "login",
        help="Authenticate with an inference provider",
        description="Run OAuth device authorization flow for EasyBCI CLI",
    )
    login_parser.add_argument(
        "--provider",
        default=None,
        help="Provider to authenticate with",
    )
    login_parser.add_argument(
        "--portal-url", help="Portal base URL (default: production portal)"
    )
    login_parser.add_argument(
        "--inference-url",
        help="Inference API base URL (default: production inference API)",
    )
    login_parser.add_argument(
        "--client-id", default=None, help="OAuth client id to use (default: easybci-cli)"
    )
    login_parser.add_argument("--scope", default=None, help="OAuth scope to request")
    login_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not attempt to open the browser automatically",
    )
    login_parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds (default: 15)",
    )
    login_parser.add_argument(
        "--ca-bundle", help="Path to CA bundle PEM file for TLS verification"
    )
    login_parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS verification (testing only)",
    )
    login_parser.set_defaults(func=cmd_login)

    # =========================================================================
    # logout command
    # =========================================================================
    logout_parser = subparsers.add_parser(
        "logout",
        help="Clear authentication for an inference provider",
        description="Remove stored credentials and reset provider config",
    )
    logout_parser.add_argument(
        "--provider",
        default=None,
        help="Provider to log out from (default: active provider)",
    )
    logout_parser.set_defaults(func=cmd_logout)

    auth_parser = subparsers.add_parser(
        "auth",
        help="Manage pooled provider credentials",
    )
    auth_subparsers = auth_parser.add_subparsers(dest="auth_action")
    auth_add = auth_subparsers.add_parser("add", help="Add a pooled credential")
    auth_add.add_argument(
        "provider",
        help="Provider id (for example: anthropic, openrouter)",
    )
    auth_add.add_argument(
        "--type",
        dest="auth_type",
        choices=["oauth", "api-key", "api_key"],
        help="Credential type to add",
    )
    auth_add.add_argument("--label", help="Optional display label")
    auth_add.add_argument(
        "--api-key", help="API key value (otherwise prompted securely)"
    )
    auth_add.add_argument("--portal-url", help="BCI Team portal base URL")
    auth_add.add_argument("--inference-url", help="BCI Team inference base URL")
    auth_add.add_argument("--client-id", help="OAuth client id")
    auth_add.add_argument("--scope", help="OAuth scope override")
    auth_add.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open a browser for OAuth login",
    )
    auth_add.add_argument(
        "--timeout", type=float, help="OAuth/network timeout in seconds"
    )
    auth_add.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS verification for OAuth login",
    )
    auth_add.add_argument("--ca-bundle", help="Custom CA bundle for OAuth login")
    auth_list = auth_subparsers.add_parser("list", help="List pooled credentials")
    auth_list.add_argument("provider", nargs="?", help="Optional provider filter")
    auth_remove = auth_subparsers.add_parser(
        "remove", help="Remove a pooled credential by index, id, or label"
    )
    auth_remove.add_argument("provider", help="Provider id")
    auth_remove.add_argument(
        "target", help="Credential index, entry id, or exact label"
    )
    auth_reset = auth_subparsers.add_parser(
        "reset", help="Clear exhaustion status for all credentials for a provider"
    )
    auth_reset.add_argument("provider", help="Provider id")
    auth_status = auth_subparsers.add_parser(
        "status", help="Show auth status for a provider"
    )
    auth_status.add_argument("provider", help="Provider id")
    auth_logout = auth_subparsers.add_parser(
        "logout", help="Log out a provider and clear stored auth state"
    )
    auth_logout.add_argument("provider", help="Provider id")
    auth_parser.set_defaults(func=cmd_auth)

    # =========================================================================
    # status command
    # =========================================================================
    status_parser = subparsers.add_parser(
        "status",
        help="Show status of all components",
        description="Display status of EasyBCI Agent components",
    )
    status_parser.add_argument(
        "--all", action="store_true", help="Show all details (redacted for sharing)"
    )
    status_parser.add_argument(
        "--deep", action="store_true", help="Run deep checks (may take longer)"
    )
    status_parser.set_defaults(func=cmd_status)

    # =========================================================================
    # finalize command — manually run the mini-repo auto-finalize hook
    # =========================================================================
    finalize_parser = subparsers.add_parser(
        "finalize",
        help="Run the mini-repo finalize hook on an existing work_dir",
        description=(
            "Upgrade a partial work_dir to a contract-conformant mini-repo, "
            "or re-run the auto-finalize hook manually. Idempotent: re-running "
            "with status=ok on an already-ok work_dir is a no-op."
        ),
    )
    finalize_parser.add_argument(
        "work_dir",
        help="Path to the *_preprocess_work_dir/ produced by a preprocessing run",
    )
    finalize_parser.add_argument(
        "--status",
        choices=["ok", "partial", "migrated"],
        default="ok",
        help=(
            "Lifecycle status to stamp. 'ok' (default) runs full consolidation; "
            "'partial' preserves debug artifacts; 'migrated' marks a legacy-layout upgrade."
        ),
    )
    finalize_parser.add_argument(
        "--partial-reason",
        default=None,
        help="Free-form reason recorded alongside --status when not 'ok'",
    )
    finalize_parser.set_defaults(func=cmd_finalize)

    # verify-repro command — numerical reproducibility and chunk invariance check
    verify_repro_parser = subparsers.add_parser(
        "verify-repro",
        help="Verify numerical reproducibility and chunk invariance of a mini-repo",
    )
    verify_repro_parser.add_argument(
        "work_dir",
        help="Path to the preprocessed mini-repo work_dir",
    )
    verify_repro_parser.add_argument(
        "--chunks",
        default="32,64,128",
        help="Comma-separated chunk sizes to compare (default: 32,64,128)",
    )
    verify_repro_parser.add_argument(
        "--interrupt-resume",
        action="store_true",
        help="Record interrupt/resume verification flag in certificate",
    )
    verify_repro_parser.add_argument(
        "--check-nwb",
        action="store_true",
        help="Also run nwbinspector compliance check on preprocessed NWB outputs",
    )
    verify_repro_parser.set_defaults(func=cmd_verify_repro)

    # =========================================================================
    # migrate-work-dir command — bring legacy/violating work_dirs into compliance
    # =========================================================================
    migrate_parser = subparsers.add_parser(
        "migrate-work-dir",
        help="Migrate a legacy *_preprocess_work_dir/ to the contract layout",
        description=(
            "Move scatter scripts (pipeline_v3.py at root) into code/ and binary "
            "outputs (*.pkl) into preprocessed_output/. Generates pipeline_record.json "
            "and README.md if missing. Default is dry-run; pass --apply to execute "
            "(writes a tar.gz backup first unless --no-backup is given). Idempotent."
        ),
    )
    migrate_parser.add_argument(
        "path",
        help=(
            "Path to a *_preprocess_work_dir/, or (with --recursive) a parent "
            "directory containing one or more such dirs"
        ),
    )
    migrate_parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually execute the migration (default is dry-run)",
    )
    migrate_parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip the tar.gz backup before --apply (faster, but no easy rollback)",
    )
    migrate_parser.add_argument(
        "--recursive",
        action="store_true",
        help="Treat 'path' as a parent dir and scan for *_preprocess_work_dir/ children",
    )
    migrate_parser.set_defaults(func=cmd_migrate_work_dir)

    # =========================================================================
    # doctor command
    # =========================================================================
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Check configuration and dependencies",
        description="Diagnose issues with EasyBCI Agent setup",
    )
    doctor_parser.add_argument(
        "subject",
        nargs="?",
        default=None,
        help=(
            "Optional sub-target. Use 'websearch' to focus on the web search "
            "backend (tavily / exa); use 'layout <work_dir>' to verify + "
            "repair a preprocess work_dir; omit for the full system check."
        ),
    )
    doctor_parser.add_argument(
        "work_dir",
        nargs="?",
        default=None,
        help=(
            "Path to a *_preprocess_work_dir/ (only used with subject=layout)."
        ),
    )
    doctor_parser.add_argument(
        "--dry-run", action="store_true",
        help="Layout mode: report what would be done without touching disk.",
    )
    doctor_parser.add_argument(
        "--apply", action="store_true",
        help="Layout mode: apply repairs (write to disk).",
    )
    doctor_parser.add_argument(
        "--fix", action="store_true", help="Attempt to fix issues automatically"
    )
    doctor_parser.add_argument(
        "--install",
        metavar="BACKEND",
        default=None,
        help=(
            "Lazy-install the named web search backend (exa). Only "
            "valid with subject=websearch."
        ),
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the colored table.",
    )
    doctor_parser.set_defaults(func=cmd_doctor)

    # =========================================================================
    # config command
    # =========================================================================
    config_parser = subparsers.add_parser(
        "config",
        help="View and edit configuration",
        description="Manage EasyBCI Agent configuration",
    )
    config_subparsers = config_parser.add_subparsers(dest="config_command")

    # config show (default)
    config_subparsers.add_parser("show", help="Show current configuration")

    # config edit
    config_subparsers.add_parser("edit", help="Open config file in editor")

    # config set
    config_set = config_subparsers.add_parser("set", help="Set a configuration value")
    config_set.add_argument(
        "key", nargs="?", help="Configuration key (e.g., model, terminal.backend)"
    )
    config_set.add_argument("value", nargs="?", help="Value to set")

    # config path
    config_subparsers.add_parser("path", help="Print config file path")

    # config env-path
    config_subparsers.add_parser("env-path", help="Print .env file path")

    # config check
    config_subparsers.add_parser("check", help="Check for missing/outdated config")

    # config migrate
    config_subparsers.add_parser("migrate", help="Update config with new options")

    config_parser.set_defaults(func=cmd_config)

    # =========================================================================
    # skills command
    # =========================================================================
    skills_parser = subparsers.add_parser(
        "skills",
        help="Search, install, configure, and manage skills",
        description="Search, install, inspect, audit, configure, and manage skills from skills.sh, well-known agent skill endpoints, GitHub, ClawHub, and other registries.",
    )
    skills_subparsers = skills_parser.add_subparsers(dest="skills_action")

    skills_browse = skills_subparsers.add_parser(
        "browse", help="Browse all available skills (paginated)"
    )
    skills_browse.add_argument(
        "--page", type=int, default=1, help="Page number (default: 1)"
    )
    skills_browse.add_argument(
        "--size", type=int, default=20, help="Results per page (default: 20)"
    )
    skills_browse.add_argument(
        "--source",
        default="all",
        choices=[
            "all",
            "official",
            "skills-sh",
            "well-known",
            "github",
            "clawhub",
            "lobehub",
        ],
        help="Filter by source (default: all)",
    )

    skills_search = skills_subparsers.add_parser(
        "search", help="Search skill registries"
    )
    skills_search.add_argument("query", help="Search query")
    skills_search.add_argument(
        "--source",
        default="all",
        choices=[
            "all",
            "official",
            "skills-sh",
            "well-known",
            "github",
            "clawhub",
            "lobehub",
        ],
    )
    skills_search.add_argument("--limit", type=int, default=10, help="Max results")

    skills_install = skills_subparsers.add_parser("install", help="Install a skill")
    skills_install.add_argument(
        "identifier",
        help="Skill identifier (e.g. openai/skills/skill-creator) or a direct HTTP(S) URL to a SKILL.md file",
    )
    skills_install.add_argument(
        "--category", default="", help="Category folder to install into"
    )
    skills_install.add_argument(
        "--name",
        default="",
        help="Override the skill name (useful when installing from a URL whose SKILL.md has no `name:` frontmatter)",
    )
    skills_install.add_argument(
        "--force", action="store_true", help="Install despite blocked scan verdict"
    )
    skills_install.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt (needed in TUI mode)",
    )

    skills_inspect = skills_subparsers.add_parser(
        "inspect", help="Preview a skill without installing"
    )
    skills_inspect.add_argument("identifier", help="Skill identifier")

    skills_list = skills_subparsers.add_parser("list", help="List installed skills")
    skills_list.add_argument(
        "--source", default="all", choices=["all", "hub", "builtin", "local"]
    )
    skills_list.add_argument(
        "--enabled-only",
        action="store_true",
        help="Hide disabled skills. Use with -p <profile> to see exactly "
        "which skills will load for that profile.",
    )
    _layer_group = skills_list.add_mutually_exclusive_group()
    _layer_group.add_argument(
        "--by-layer",
        action="store_true",
        default=True,
        help="Group BCI skills by L0/L1/L2/L3 layer (default). "
        "Uses SKILLS_INDEX.yaml; falls back to flat listing if unavailable.",
    )
    _layer_group.add_argument(
        "--flat",
        action="store_true",
        help="Force flat listing — same output as pre-T9.",
    )

    skills_check = skills_subparsers.add_parser(
        "check", help="Check installed hub skills for updates"
    )
    skills_check.add_argument(
        "name", nargs="?", help="Specific skill to check (default: all)"
    )

    skills_update = skills_subparsers.add_parser(
        "update", help="Update installed hub skills"
    )
    skills_update.add_argument(
        "name",
        nargs="?",
        help="Specific skill to update (default: all outdated skills)",
    )

    skills_audit = skills_subparsers.add_parser(
        "audit", help="Re-scan installed hub skills"
    )
    skills_audit.add_argument(
        "name", nargs="?", help="Specific skill to audit (default: all)"
    )

    skills_uninstall = skills_subparsers.add_parser(
        "uninstall", help="Remove a hub-installed skill"
    )
    skills_uninstall.add_argument("name", help="Skill name to remove")

    skills_reset = skills_subparsers.add_parser(
        "reset",
        help="Reset a bundled skill — clears 'user-modified' tracking so updates work again",
        description=(
            "Clear a bundled skill's entry from the sync manifest (~/.easybci/skills/.bundled_manifest) "
            "so future 'easybci update' runs stop marking it as user-modified. Pass --restore to also "
            "replace the current copy with the bundled version."
        ),
    )
    skills_reset.add_argument(
        "name", help="Skill name to reset (e.g. google-workspace)"
    )
    skills_reset.add_argument(
        "--restore",
        action="store_true",
        help="Also delete the current copy and re-copy the bundled version",
    )
    skills_reset.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt when using --restore",
    )

    skills_publish = skills_subparsers.add_parser(
        "publish", help="Publish a skill to a registry"
    )
    skills_publish.add_argument("skill_path", help="Path to skill directory")
    skills_publish.add_argument(
        "--to", default="github", choices=["github", "clawhub"], help="Target registry"
    )
    skills_publish.add_argument(
        "--repo", default="", help="Target GitHub repo (e.g. openai/skills)"
    )

    skills_snapshot = skills_subparsers.add_parser(
        "snapshot", help="Export/import skill configurations"
    )
    snapshot_subparsers = skills_snapshot.add_subparsers(dest="snapshot_action")
    snap_export = snapshot_subparsers.add_parser(
        "export", help="Export installed skills to a file"
    )
    snap_export.add_argument("output", help="Output JSON file path (use - for stdout)")
    snap_import = snapshot_subparsers.add_parser(
        "import", help="Import and install skills from a file"
    )
    snap_import.add_argument("input", help="Input JSON file path")
    snap_import.add_argument(
        "--force", action="store_true", help="Force install despite caution verdict"
    )

    skills_tap = skills_subparsers.add_parser("tap", help="Manage skill sources")
    tap_subparsers = skills_tap.add_subparsers(dest="tap_action")
    tap_subparsers.add_parser("list", help="List configured taps")
    tap_add = tap_subparsers.add_parser("add", help="Add a GitHub repo as skill source")
    tap_add.add_argument("repo", help="GitHub repo (e.g. owner/repo)")
    tap_rm = tap_subparsers.add_parser("remove", help="Remove a tap")
    tap_rm.add_argument("name", help="Tap name to remove")

    # config sub-action: interactive enable/disable
    skills_subparsers.add_parser(
        "config",
        help="Interactive skill configuration — enable/disable individual skills",
    )

    # Internalization management subcommands
    skills_inter = skills_subparsers.add_parser(
        "internalizations",
        help="List all internalized knowledge entries",
    )
    skills_inter.add_argument("--json", action="store_true", help="Output JSON")
    skills_inter.set_defaults(func=lambda args: cmd_internalizations_list(args, json_mode=args.json))

    skills_inter_show = skills_subparsers.add_parser(
        "internalization-show",
        help="Show one internalized knowledge entry",
    )
    skills_inter_show.add_argument("id", help="Internalization id (8 hex chars)")
    skills_inter_show.add_argument("--json", action="store_true")
    skills_inter_show.set_defaults(func=cmd_internalization_show)

    skills_revoke = skills_subparsers.add_parser(
        "revoke-internalization",
        help="Revoke an internalized knowledge entry",
    )
    skills_revoke.add_argument("id", help="Internalization id (8 hex chars)")
    skills_revoke.add_argument("--reason", default="", help="Free-text reason")
    skills_revoke.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Force revoke even when marker body was hand-edited",
    )
    skills_revoke.set_defaults(func=cmd_revoke_internalization)

    def cmd_skills(args):
        # Route 'config' action to skills_config module
        if getattr(args, "skills_action", None) == "config":
            _require_tty("skills config")
            from easybci_cli.skills_config import skills_command as skills_config_command

            skills_config_command(args)
        else:
            from easybci_cli.skills_hub import skills_command

            skills_command(args)

    skills_parser.set_defaults(func=cmd_skills)

    # =========================================================================
    # plugins command
    # =========================================================================
    plugins_parser = subparsers.add_parser(
        "plugins",
        help="Manage plugins — install, update, remove, list",
        description="Install plugins from Git repositories, update, remove, or list them.",
    )
    plugins_subparsers = plugins_parser.add_subparsers(dest="plugins_action")

    plugins_install = plugins_subparsers.add_parser(
        "install", help="Install a plugin from a Git URL or owner/repo"
    )
    plugins_install.add_argument(
        "identifier",
        help="Git URL or owner/repo shorthand (e.g. anpicasso/easybci-plugin-chrome-profiles)",
    )
    plugins_install.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Remove existing plugin and reinstall",
    )
    _install_enable_group = plugins_install.add_mutually_exclusive_group()
    _install_enable_group.add_argument(
        "--enable",
        action="store_true",
        help="Auto-enable the plugin after install (skip confirmation prompt)",
    )
    _install_enable_group.add_argument(
        "--no-enable",
        action="store_true",
        help="Install disabled (skip confirmation prompt); enable later with `easybci plugins enable <name>`",
    )

    plugins_update = plugins_subparsers.add_parser(
        "update", help="Pull latest changes for an installed plugin"
    )
    plugins_update.add_argument("name", help="Plugin name to update")

    plugins_remove = plugins_subparsers.add_parser(
        "remove", aliases=["rm", "uninstall"], help="Remove an installed plugin"
    )
    plugins_remove.add_argument("name", help="Plugin directory name to remove")

    plugins_subparsers.add_parser("list", aliases=["ls"], help="List installed plugins")

    plugins_enable = plugins_subparsers.add_parser(
        "enable", help="Enable a disabled plugin"
    )
    plugins_enable.add_argument("name", help="Plugin name to enable")

    plugins_disable = plugins_subparsers.add_parser(
        "disable", help="Disable a plugin without removing it"
    )
    plugins_disable.add_argument("name", help="Plugin name to disable")

    def cmd_plugins(args):
        from easybci_cli.plugins_cmd import plugins_command

        plugins_command(args)

    plugins_parser.set_defaults(func=cmd_plugins)

    # =========================================================================
    # Plugin CLI commands — dynamically registered by memory/general plugins.
    # Plugins provide a register_cli(subparser) function that builds their
    # own argparse tree.  No hardcoded plugin commands in main.py.
    #
    # Skipped when the invocation is already targeting a known built-in
    # subcommand — ``easybci --help``, ``easybci version``, ``easybci logs``,
    # etc.  This avoids eagerly importing every bundled plugin module
    # (google.cloud.pubsub_v1, aiohttp, grpc, PIL …) which costs
    # 500-650ms on typical installs.
    # =========================================================================
    if _plugin_cli_discovery_needed():
        try:
            from services.plugins.memory import discover_plugin_cli_commands
            from easybci_cli.plugins import discover_plugins, get_plugin_manager

            seen_plugin_commands = set()
            for cmd_info in discover_plugin_cli_commands():
                plugin_parser = subparsers.add_parser(
                    cmd_info["name"],
                    help=cmd_info["help"],
                    description=cmd_info.get("description", ""),
                    formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
                )
                cmd_info["setup_fn"](plugin_parser)
                if cmd_info.get("handler_fn") is not None:
                    plugin_parser.set_defaults(func=cmd_info["handler_fn"])
                seen_plugin_commands.add(cmd_info["name"])

            discover_plugins()
            for cmd_info in get_plugin_manager()._cli_commands.values():
                if cmd_info["name"] in seen_plugin_commands:
                    continue
                plugin_parser = subparsers.add_parser(
                    cmd_info["name"],
                    help=cmd_info["help"],
                    description=cmd_info.get("description", ""),
                    formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
                )
                cmd_info["setup_fn"](plugin_parser)
                if cmd_info.get("handler_fn") is not None:
                    plugin_parser.set_defaults(func=cmd_info["handler_fn"])
        except Exception as _exc:
            logging.getLogger(__name__).debug("Plugin CLI discovery failed: %s", _exc)

    # =========================================================================
    # memory command
    # =========================================================================
    memory_parser = subparsers.add_parser(
        "memory",
        help="Manage built-in memory (MEMORY.md / USER.md)",
        description="Inspect or reset built-in local memory files (MEMORY.md and USER.md).",
    )
    memory_sub = memory_parser.add_subparsers(dest="memory_command")
    _reset_parser = memory_sub.add_parser(
        "reset",
        help="Erase all built-in memory (MEMORY.md and USER.md)",
    )
    _reset_parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt",
    )
    _reset_parser.add_argument(
        "--target",
        choices=["all", "memory", "user"],
        default="all",
        help="Which store to reset: 'all' (default), 'memory', or 'user'",
    )

    def cmd_memory(args):
        sub = getattr(args, "memory_command", None)
        if sub == "reset":
            from easybci_lib.constants import get_easybci_home, display_easybci_home

            mem_dir = get_easybci_home() / "memories"
            target = getattr(args, "target", "all")
            files_to_reset = []
            if target in {"all", "memory"}:
                files_to_reset.append(("MEMORY.md", "agent notes"))
            if target in {"all", "user"}:
                files_to_reset.append(("USER.md", "user profile"))

            existing = [
                (f, desc) for f, desc in files_to_reset if (mem_dir / f).exists()
            ]
            if not existing:
                print(
                    f"\n  Nothing to reset — no memory files found in {display_easybci_home()}/memories/\n"
                )
                return

            print("\n  This will permanently erase the following memory files:")
            for f, desc in existing:
                path = mem_dir / f
                size = path.stat().st_size
                print(f"    ◆ {f} ({desc}) — {size:,} bytes")

            if not getattr(args, "yes", False):
                try:
                    answer = input("\n  Type 'yes' to confirm: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\n  Cancelled.\n")
                    return
                if answer != "yes":
                    print("  Cancelled.\n")
                    return

            for f, desc in existing:
                (mem_dir / f).unlink()
                print(f"  ✓ Deleted {f} ({desc})")

            print(
                "\n  Memory reset complete. New sessions will start with a blank slate."
            )
            print(f"  Files were in: {display_easybci_home()}/memories/\n")
        else:
            memory_parser.print_help()

    memory_parser.set_defaults(func=cmd_memory)

    # =========================================================================
    # tools command
    # =========================================================================
    tools_parser = subparsers.add_parser(
        "tools",
        help="Configure which tools are enabled per platform",
        description=(
            "Enable, disable, or list tools for CLI, etc.\n\n"
            "Built-in toolsets use plain names (e.g. web, memory).\n"
            "MCP tools use server:tool notation (e.g. github:create_issue).\n\n"
            "Run 'easybci tools' with no subcommand for the interactive configuration UI."
        ),
    )
    tools_parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a summary of enabled tools per platform and exit",
    )
    tools_sub = tools_parser.add_subparsers(dest="tools_action")

    # easybci tools list [--platform cli]
    tools_list_p = tools_sub.add_parser(
        "list",
        help="Show all tools and their enabled/disabled status",
    )
    tools_list_p.add_argument(
        "--platform",
        default="cli",
        help="Platform to show (default: cli)",
    )

    # easybci tools disable <name...> [--platform cli]
    tools_disable_p = tools_sub.add_parser(
        "disable",
        help="Disable toolsets or MCP tools",
    )
    tools_disable_p.add_argument(
        "names",
        nargs="+",
        metavar="NAME",
        help="Toolset name (e.g. web) or MCP tool in server:tool form",
    )
    tools_disable_p.add_argument(
        "--platform",
        default="cli",
        help="Platform to apply to (default: cli)",
    )

    # easybci tools enable <name...> [--platform cli]
    tools_enable_p = tools_sub.add_parser(
        "enable",
        help="Enable toolsets or MCP tools",
    )
    tools_enable_p.add_argument(
        "names",
        nargs="+",
        metavar="NAME",
        help="Toolset name or MCP tool in server:tool form",
    )
    tools_enable_p.add_argument(
        "--platform",
        default="cli",
        help="Platform to apply to (default: cli)",
    )

    def cmd_tools(args):
        action = getattr(args, "tools_action", None)
        if action in {"list", "disable", "enable"}:
            from easybci_cli.tools_config import tools_disable_enable_command

            tools_disable_enable_command(args)
        else:
            _require_tty("tools")
            from easybci_cli.tools_config import tools_command

            tools_command(args)

    tools_parser.set_defaults(func=cmd_tools)

    # =========================================================================
    # sessions command
    # =========================================================================
    sessions_parser = subparsers.add_parser(
        "sessions",
        help="Manage session history (list, rename, export, prune, delete)",
        description="View and manage the SQLite session store",
    )
    sessions_subparsers = sessions_parser.add_subparsers(dest="sessions_action")

    sessions_list = sessions_subparsers.add_parser("list", help="List recent sessions")
    sessions_list.add_argument(
        "--source", help="Filter by source (cli, api_server)"
    )
    sessions_list.add_argument(
        "--limit", type=int, default=20, help="Max sessions to show"
    )

    sessions_export = sessions_subparsers.add_parser(
        "export", help="Export sessions to a JSONL file"
    )
    sessions_export.add_argument(
        "output", help="Output JSONL file path (use - for stdout)"
    )
    sessions_export.add_argument("--source", help="Filter by source")
    sessions_export.add_argument("--session-id", help="Export a specific session")

    sessions_delete = sessions_subparsers.add_parser(
        "delete", help="Delete a specific session"
    )
    sessions_delete.add_argument("session_id", help="Session ID to delete")
    sessions_delete.add_argument(
        "--yes", "-y", action="store_true", help="Skip confirmation"
    )

    sessions_prune = sessions_subparsers.add_parser("prune", help="Delete old sessions")
    sessions_prune.add_argument(
        "--older-than",
        type=int,
        default=90,
        help="Delete sessions older than N days (default: 90)",
    )
    sessions_prune.add_argument("--source", help="Only prune sessions from this source")
    sessions_prune.add_argument(
        "--yes", "-y", action="store_true", help="Skip confirmation"
    )

    sessions_subparsers.add_parser("stats", help="Show session store statistics")

    sessions_rename = sessions_subparsers.add_parser(
        "rename", help="Set or change a session's title"
    )
    sessions_rename.add_argument("session_id", help="Session ID to rename")
    sessions_rename.add_argument("title", nargs="+", help="New title for the session")

    sessions_browse = sessions_subparsers.add_parser(
        "browse",
        help="Interactive session picker — browse, search, and resume sessions",
    )
    sessions_browse.add_argument(
        "--source", help="Filter by source (cli, api_server)"
    )
    sessions_browse.add_argument(
        "--limit", type=int, default=500, help="Max sessions to load (default: 500)"
    )

    def _confirm_prompt(prompt: str) -> bool:
        """Prompt for y/N confirmation, safe against non-TTY environments."""
        try:
            return input(prompt).strip().lower() in {"y", "yes"}
        except (EOFError, KeyboardInterrupt):
            return False

    def cmd_sessions(args):
        import json as _json

        try:
            from easybci_lib.state import SessionDB

            db = SessionDB()
        except Exception as e:
            print(f"Error: Could not open session database: {e}")
            return

        action = args.sessions_action

        # Hide third-party tool sessions by default, but honour explicit --source
        _source = getattr(args, "source", None)
        _exclude = None if _source else ["tool"]

        if action == "list":
            sessions = db.list_sessions_rich(
                source=args.source, exclude_sources=_exclude, limit=args.limit
            )
            if not sessions:
                print("No sessions found.")
                return
            has_titles = any(s.get("title") for s in sessions)
            if has_titles:
                print(f"{'Title':<32} {'Preview':<40} {'Last Active':<13} {'ID'}")
                print("─" * 110)
            else:
                print(f"{'Preview':<50} {'Last Active':<13} {'Src':<6} {'ID'}")
                print("─" * 95)
            for s in sessions:
                last_active = _relative_time(s.get("last_active"))
                preview = (
                    s.get("preview", "")[:38]
                    if has_titles
                    else s.get("preview", "")[:48]
                )
                if has_titles:
                    title = (s.get("title") or "—")[:30]
                    sid = s["id"]
                    print(f"{title:<32} {preview:<40} {last_active:<13} {sid}")
                else:
                    sid = s["id"]
                    print(f"{preview:<50} {last_active:<13} {s['source']:<6} {sid}")

        elif action == "export":
            if args.session_id:
                resolved_session_id = db.resolve_session_id(args.session_id)
                if not resolved_session_id:
                    print(f"Session '{args.session_id}' not found.")
                    return
                data = db.export_session(resolved_session_id)
                if not data:
                    print(f"Session '{args.session_id}' not found.")
                    return
                line = _json.dumps(data, ensure_ascii=False) + "\n"
                if args.output == "-":

                    sys.stdout.write(line)
                else:
                    with open(args.output, "w", encoding="utf-8") as f:
                        f.write(line)
                    print(f"Exported 1 session to {args.output}")
            else:
                sessions = db.export_all(source=args.source)
                if args.output == "-":

                    for s in sessions:
                        sys.stdout.write(_json.dumps(s, ensure_ascii=False) + "\n")
                else:
                    with open(args.output, "w", encoding="utf-8") as f:
                        for s in sessions:
                            f.write(_json.dumps(s, ensure_ascii=False) + "\n")
                    print(f"Exported {len(sessions)} sessions to {args.output}")

        elif action == "delete":
            resolved_session_id = db.resolve_session_id(args.session_id)
            if not resolved_session_id:
                print(f"Session '{args.session_id}' not found.")
                return
            if not args.yes:
                if not _confirm_prompt(
                    f"Delete session '{resolved_session_id}' and all its messages? [y/N] "
                ):
                    print("Cancelled.")
                    return
            sessions_dir = get_easybci_home() / "sessions"
            if db.delete_session(resolved_session_id, sessions_dir=sessions_dir):
                print(f"Deleted session '{resolved_session_id}'.")
            else:
                print(f"Session '{args.session_id}' not found.")

        elif action == "prune":
            days = args.older_than
            source_msg = f" from '{args.source}'" if args.source else ""
            if not args.yes:
                if not _confirm_prompt(
                    f"Delete all ended sessions older than {days} days{source_msg}? [y/N] "
                ):
                    print("Cancelled.")
                    return
            sessions_dir = get_easybci_home() / "sessions"
            count = db.prune_sessions(
                older_than_days=days, source=args.source, sessions_dir=sessions_dir
            )
            print(f"Pruned {count} session(s).")

        elif action == "rename":
            resolved_session_id = db.resolve_session_id(args.session_id)
            if not resolved_session_id:
                print(f"Session '{args.session_id}' not found.")
                return
            title = " ".join(args.title)
            try:
                if db.set_session_title(resolved_session_id, title):
                    print(f"Session '{resolved_session_id}' renamed to: {title}")
                else:
                    print(f"Session '{args.session_id}' not found.")
            except ValueError as e:
                print(f"Error: {e}")

        elif action == "browse":
            limit = getattr(args, "limit", 500) or 500
            source = getattr(args, "source", None)
            _browse_exclude = None if source else ["tool"]
            sessions = db.list_sessions_rich(
                source=source, exclude_sources=_browse_exclude, limit=limit
            )
            db.close()
            if not sessions:
                print("No sessions found.")
                return

            selected_id = _session_browse_picker(sessions)
            if not selected_id:
                print("Cancelled.")
                return

            # Launch easybci --resume <id> by replacing the current process
            print(f"Resuming session: {selected_id}")
            from easybci_cli.relaunch import relaunch

            relaunch(["--resume", selected_id])
            return  # won't reach here after execvp

        elif action == "stats":
            total = db.session_count()
            msgs = db.message_count()
            print(f"Total sessions: {total}")
            print(f"Total messages: {msgs}")
            for src in ["cli", "api_server"]:
                c = db.session_count(source=src)
                if c > 0:
                    print(f"  {src}: {c} sessions")
            db_path = db.db_path
            if db_path.exists():
                size_mb = os.path.getsize(db_path) / (1024 * 1024)
                print(f"Database size: {size_mb:.1f} MB")

        else:
            sessions_parser.print_help()

        db.close()

    sessions_parser.set_defaults(func=cmd_sessions)

    # =========================================================================
    # version command
    # =========================================================================
    version_parser = subparsers.add_parser("version", help="Show version information")
    version_parser.set_defaults(func=cmd_version)

    # =========================================================================
    # profile command
    # =========================================================================
    profile_parser = subparsers.add_parser(
        "profile",
        help="Manage profiles — multiple isolated EasyBCI instances",
    )
    profile_subparsers = profile_parser.add_subparsers(dest="profile_action")

    profile_subparsers.add_parser("list", help="List all profiles")
    profile_use = profile_subparsers.add_parser(
        "use", help="Set sticky default profile"
    )
    profile_use.add_argument("profile_name", help="Profile name (or 'default')")

    profile_create = profile_subparsers.add_parser(
        "create", help="Create a new profile"
    )
    profile_create.add_argument(
        "profile_name", help="Profile name (lowercase, alphanumeric)"
    )
    profile_create.add_argument(
        "--clone",
        action="store_true",
        help="Copy config.yaml, .env, SOUL.md from active profile",
    )
    profile_create.add_argument(
        "--clone-all",
        action="store_true",
        help="Full copy of active profile (all state)",
    )
    profile_create.add_argument(
        "--clone-from",
        metavar="SOURCE",
        help="Source profile to clone from (default: active)",
    )
    profile_create.add_argument(
        "--no-alias", action="store_true", help="Skip wrapper script creation"
    )
    profile_create.add_argument(
        "--no-skills",
        action="store_true",
        help="Create an empty profile with no bundled skills (opts out of `easybci update` skill sync)",
    )
    profile_create.add_argument(
        "--share-skills",
        action="store_true",
        help=(
            "Symlink this profile's skills/ to the global ~/.easybci/skills/ so "
            "proven-pipeline accumulation (the flywheel) is visible across all "
            "profiles using this flag. Mutually exclusive with --no-skills / --clone / --clone-all."
        ),
    )
    profile_create.add_argument(
        "--share-memories",
        action="store_true",
        help=(
            "Symlink this profile's memories/ to the global ~/.easybci/memories/ so "
            "long-term agent memory is shared. Mutually exclusive with --clone / --clone-all."
        ),
    )
    profile_create.add_argument(
        "--share-config",
        action="store_true",
        help=(
            "Symlink this profile's config.yaml and .env to the global root so model / API-key "
            "configuration is shared across instances. Mutually exclusive with --clone / --clone-all."
        ),
    )

    profile_delete = profile_subparsers.add_parser("delete", help="Delete a profile")
    profile_delete.add_argument("profile_name", help="Profile to delete")
    profile_delete.add_argument(
        "-y", "--yes", action="store_true", help="Skip confirmation prompt"
    )

    profile_show = profile_subparsers.add_parser("show", help="Show profile details")
    profile_show.add_argument("profile_name", help="Profile to show")

    profile_alias = profile_subparsers.add_parser(
        "alias", help="Manage wrapper scripts"
    )
    profile_alias.add_argument("profile_name", help="Profile name")
    profile_alias.add_argument(
        "--remove", action="store_true", help="Remove the wrapper script"
    )
    profile_alias.add_argument(
        "--name",
        dest="alias_name",
        metavar="NAME",
        help="Custom alias name (default: profile name)",
    )

    # Set cohort_tag on a session's data_profile.json
    profile_set_cohort = profile_subparsers.add_parser(
        "set-cohort",
        help="Set cohort_tag for a session's data profile (overrides BIDS participants.tsv)",
    )
    profile_set_cohort.add_argument("session_id", help="Session id from ~/.easybci/sessions/")
    profile_set_cohort.add_argument("tag", help="Cohort tag (e.g. healthy, clinical-stroke)")

    def cmd_profile_set_cohort(args):
        from easybci_lib.constants import get_easybci_home
        import json
        sess_dir = get_easybci_home() / "sessions" / args.session_id
        profile_path = sess_dir / "data_profile.json"
        if not profile_path.exists():
            print(f"[set-cohort] no data_profile.json under {sess_dir}")
            return 1
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[set-cohort] data_profile.json malformed at {profile_path}")
            return 1
        profile["cohort_tag"] = args.tag
        profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[set-cohort] Set cohort_tag={args.tag} for session {args.session_id}")
        return 0

    profile_set_cohort.set_defaults(func=cmd_profile_set_cohort)

    # Pipelines subcommand group: list, show, stats, flag, unflag.
    pipelines_parser = subparsers.add_parser("pipelines", help="Manage proven-pipeline library")
    pipelines_subparsers = pipelines_parser.add_subparsers(dest="pipelines_action")

    # Pipelines list / show / stats / flag / unflag
    p_list = pipelines_subparsers.add_parser("list", help="List proven pipelines + stats")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_pipelines_list)

    p_show = pipelines_subparsers.add_parser("show", help="Show one pipeline's full metadata")
    p_show.add_argument("name")
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=cmd_pipelines_show)

    p_stats = pipelines_subparsers.add_parser("stats", help="Library health summary")
    p_stats.add_argument("--json", action="store_true")
    p_stats.set_defaults(func=cmd_pipelines_stats)

    p_flag = pipelines_subparsers.add_parser("flag", help="Manually flag a pipeline as suspicious")
    p_flag.add_argument("name")
    p_flag.add_argument("--reason", default="", help="Free-text reason")
    p_flag.set_defaults(func=cmd_pipelines_flag)

    p_unflag = pipelines_subparsers.add_parser("unflag", help="Remove manual flag")
    p_unflag.add_argument("name")
    p_unflag.set_defaults(func=cmd_pipelines_unflag)

    p_resume = pipelines_subparsers.add_parser(
        "resume",
        help="Check / resume an incomplete preprocessing run in a work_dir",
    )
    p_resume.add_argument(
        "work_dir",
        help="Path to work_dir (must contain code/pipeline.py and middle_process/inputs_routing.json)",
    )
    p_resume.add_argument(
        "--check-only",
        action="store_true",
        help="Report pending entries without running anything",
    )
    p_resume.add_argument(
        "--force",
        action="store_true",
        help="Set EASYBCI_FORCE_REPROCESS=1 in subprocess env (bypass per-file skip)",
    )
    p_resume.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Wall-clock timeout per stage in seconds (default: 900)",
    )
    p_resume.add_argument("--json", action="store_true", help="Emit raw JSON payload")
    p_resume.set_defaults(func=cmd_pipelines_resume)

    p_migrate = pipelines_subparsers.add_parser(
        "migrate-layout",
        help="Scan a directory tree for *_preprocess_work_dir/ and repair layout drift",
    )
    p_migrate.add_argument("root", type=str)
    mig_mode = p_migrate.add_mutually_exclusive_group(required=True)
    mig_mode.add_argument("--dry-run", action="store_true")
    mig_mode.add_argument("--apply", action="store_true")
    p_migrate.add_argument("--json", action="store_true", dest="json_mode")
    p_migrate.set_defaults(func=cmd_pipelines_migrate_layout)

    # Reference subcommand group: import a gold-standard project.
    reference_parser = subparsers.add_parser("reference", help="Ingest gold-standard reference projects")
    reference_subparsers = reference_parser.add_subparsers(dest="reference_action")
    r_import = reference_subparsers.add_parser("import", help="Ingest a gold-standard project into an enhanced proven-pipeline skill")
    r_import.add_argument("reference_dir", help="Root dir of the gold-standard project")
    r_import.add_argument("--analysis-goal", dest="analysis_goal", default=None)
    r_import.add_argument("--dry-run", dest="dry_run", action="store_true")
    r_import.add_argument("--json", action="store_true")
    r_import.set_defaults(func=cmd_reference_import)

    # registry check (sweep parameter_uncertainty for retracted citations)
    registry_parser = subparsers.add_parser("registry", help="Manage parameter-uncertainty registry")
    registry_subparsers = registry_parser.add_subparsers(dest="registry_action")

    reg_check = registry_subparsers.add_parser("check", help="Sweep registry for retracted citations")
    reg_check.add_argument("--operator", default="", help="Only check one operator's params")
    reg_check.add_argument("--paradigm", default="", help="Only check one paradigm")
    reg_check.add_argument("--json", action="store_true")
    reg_check.set_defaults(func=cmd_registry_check)

    # experience: list-negatives / flag-negative / revoke-negative
    experience_parser = subparsers.add_parser(
        "experience", help="Manage experience store (positive + negative)"
    )
    experience_subparsers = experience_parser.add_subparsers(dest="experience_action")

    exp_list_neg = experience_subparsers.add_parser(
        "list-negatives", help="List recorded negative examples",
    )
    exp_list_neg.add_argument("--json", action="store_true")
    exp_list_neg.set_defaults(func=cmd_experience_list_negatives)

    exp_flag = experience_subparsers.add_parser(
        "flag-negative", help="Manually record a negative example",
    )
    exp_flag.add_argument("--modality", required=True)
    exp_flag.add_argument("--paradigm", required=True)
    exp_flag.add_argument("--analysis-goal", default="classification", dest="analysis_goal")
    exp_flag.add_argument("--cohort", default="")
    exp_flag.add_argument("--failed-step", required=True, dest="failed_step")
    exp_flag.add_argument("--params", default="{}", help="JSON dict of step parameters")
    exp_flag.add_argument("--reason", required=True)
    exp_flag.set_defaults(func=cmd_experience_flag_negative)

    exp_revoke = experience_subparsers.add_parser(
        "revoke-negative", help="Remove a negative example by id",
    )
    exp_revoke.add_argument("id")
    exp_revoke.add_argument("--reason", default="")
    exp_revoke.set_defaults(func=cmd_experience_revoke_negative)

    exp_normalize = experience_subparsers.add_parser(
        "normalize-keys",
        help="One-shot: rewrite legacy failed_step strings through canonical_step",
    )
    exp_normalize.set_defaults(func=cmd_experience_normalize_keys)

    # federation: cross-lab keypair + subscriptions + push/pull
    federation_parser = subparsers.add_parser(
        "federation", help="Cross-lab federation",
    )
    fed_subparsers = federation_parser.add_subparsers(dest="federation_action")

    fed_init = fed_subparsers.add_parser("init")
    fed_init.add_argument("--lab-id", dest="lab_id", default="local")
    fed_init.set_defaults(func=cmd_federation_init)

    fed_sub = fed_subparsers.add_parser("subscribe")
    fed_sub.add_argument("source_id")
    fed_sub.add_argument("url")
    fed_sub.add_argument("--transport", default="git", choices=["git", "http"])
    fed_sub.set_defaults(func=cmd_federation_subscribe)

    fed_unsub = fed_subparsers.add_parser("unsubscribe")
    fed_unsub.add_argument("source_id")
    fed_unsub.set_defaults(func=cmd_federation_unsubscribe)

    fed_list = fed_subparsers.add_parser("list-sources")
    fed_list.add_argument("--json", action="store_true")
    fed_list.set_defaults(func=cmd_federation_list_sources)

    fed_pull = fed_subparsers.add_parser("pull")
    fed_pull.add_argument("--source-id", dest="source_id", default="")
    fed_pull.set_defaults(func=cmd_federation_pull)

    fed_push = fed_subparsers.add_parser("push")
    fed_push.add_argument("--source-id", dest="source_id", required=True)
    fed_push.set_defaults(func=cmd_federation_push)

    fed_status = fed_subparsers.add_parser("status")
    fed_status.set_defaults(func=cmd_federation_status)

    profile_rename = profile_subparsers.add_parser("rename", help="Rename a profile")
    profile_rename.add_argument("old_name", help="Current profile name")
    profile_rename.add_argument("new_name", help="New profile name")

    profile_export = profile_subparsers.add_parser(
        "export", help="Export a profile to archive"
    )
    profile_export.add_argument("profile_name", help="Profile to export")
    profile_export.add_argument(
        "-o", "--output", default=None, help="Output file (default: <name>.tar.gz)"
    )

    profile_import = profile_subparsers.add_parser(
        "import", help="Import a profile from archive"
    )
    profile_import.add_argument("archive", help="Path to .tar.gz archive")
    profile_import.add_argument(
        "--name",
        dest="import_name",
        metavar="NAME",
        help="Profile name (default: inferred from archive)",
    )

    profile_parser.set_defaults(func=cmd_profile)

    # =========================================================================
    # dashboard command
    # =========================================================================
    dashboard_parser = subparsers.add_parser(
        "dashboard",
        help="Start the web UI dashboard",
        description="Launch the EasyBCI Agent web dashboard for managing config, API keys, and sessions",
    )
    dashboard_parser.add_argument(
        "--port", type=int, default=9119, help="Port (default 9119)"
    )
    dashboard_parser.add_argument(
        "--host", default="127.0.0.1", help="Host (default 127.0.0.1)"
    )
    dashboard_parser.add_argument(
        "--no-open", action="store_true", help="Don't open browser automatically"
    )
    dashboard_parser.add_argument(
        "--insecure",
        action="store_true",
        help="Allow binding to non-localhost (DANGEROUS: exposes API keys on the network)",
    )
    dashboard_parser.add_argument(
        "--tui",
        action="store_true",
        help=(
            "Expose the in-browser Chat tab (embedded `easybci --tui` via PTY/WebSocket). "
            "Alternatively set EASYBCI_DASHBOARD_TUI=1."
        ),
    )
    dashboard_parser.add_argument(
        "--skip-build",
        action="store_true",
        help=(
            "Skip the web UI build step and serve the existing dist directly. "
            "Useful for non-interactive contexts (Windows Scheduled Tasks, CI) "
            "where npm may not be available. Pre-build with: cd web && npm run build"
        ),
    )
    # Lifecycle flags — mutually exclusive with each other and with the
    # start-a-server flags above (if both are passed, --stop / --status win
    # because they exit before the server is started).  The dashboard has
    # no service manager and no PID file, so these scan the process table
    # for `easybci dashboard` cmdlines and SIGTERM them directly — the same
    # path `easybci update` uses to clean up stale dashboards.
    dashboard_parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop all running easybci dashboard processes and exit",
    )
    dashboard_parser.add_argument(
        "--status",
        action="store_true",
        help="List running easybci dashboard processes and exit",
    )
    dashboard_parser.add_argument(
        "--no-gateway",
        action="store_true",
        help="Don't auto-start the Gateway API server",
    )
    dashboard_parser.set_defaults(func=cmd_dashboard)

    # =========================================================================
    # logs command
    # =========================================================================
    logs_parser = subparsers.add_parser(
        "logs",
        help="View and filter EasyBCI log files",
        description="View, tail, and filter agent.log / errors.log / gateway.log",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
    easybci logs                    Show last 50 lines of agent.log
    easybci logs -f                 Follow agent.log in real time
    easybci logs errors             Show last 50 lines of errors.log
    easybci logs gateway -n 100     Show last 100 lines of gateway.log
    easybci logs --level WARNING    Only show WARNING and above
    easybci logs --session abc123   Filter by session ID
    easybci logs --component tools  Only show tool-related lines
    easybci logs --since 1h         Lines from the last hour
    easybci logs --since 30m -f     Follow, starting from 30 min ago
    easybci logs list               List available log files with sizes
""",
    )
    logs_parser.add_argument(
        "log_name",
        nargs="?",
        default="agent",
        help="Log to view: agent (default), errors, gateway, or 'list' to show available files",
    )
    logs_parser.add_argument(
        "-n",
        "--lines",
        type=int,
        default=50,
        help="Number of lines to show (default: 50)",
    )
    logs_parser.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Follow the log in real time (like tail -f)",
    )
    logs_parser.add_argument(
        "--level",
        metavar="LEVEL",
        help="Minimum log level to show (DEBUG, INFO, WARNING, ERROR)",
    )
    logs_parser.add_argument(
        "--session",
        metavar="ID",
        help="Filter lines containing this session ID substring",
    )
    logs_parser.add_argument(
        "--since",
        metavar="TIME",
        help="Show lines since TIME ago (e.g. 1h, 30m, 2d)",
    )
    logs_parser.add_argument(
        "--component",
        metavar="NAME",
        help="Filter by component: gateway, agent, tools, cli",
    )
    logs_parser.set_defaults(func=cmd_logs)

    # =========================================================================
    # Parse and execute
    # =========================================================================
    # Pre-process argv so unquoted multi-word session names after -c / -r
    # are merged into a single token before argparse sees them.
    # e.g. ``easybci -c Pokemon Agent Dev`` → ``easybci -c 'Pokemon Agent Dev'``
    # ── Container-aware routing ────────────────────────────────────────
    # When NixOS container mode is active, route ALL subcommands into
    # the managed container.  This MUST run before parse_args() so that
    # --help, unrecognised flags, and every subcommand are forwarded
    # transparently instead of being intercepted by argparse on the host.
    from easybci_cli.config import get_container_exec_info

    container_info = get_container_exec_info()
    if container_info:
        _exec_in_container(container_info, sys.argv[1:])
        # Unreachable: os.execvp never returns on success (process is replaced)
        # and raises OSError on failure (which propagates as a traceback).
        sys.exit(1)

    _processed_argv = _coalesce_session_name_args(sys.argv[1:])

    # ── Defensive subparser routing (bpo-9338 workaround) ───────────
    # On some Python versions (notably <3.11), argparse fails to route
    # subcommand tokens when the parent parser has nargs='?' optional
    # arguments (--continue).  The symptom: "unrecognized arguments: model"
    # even though 'model' is a registered subcommand.
    #
    # Fix: when argv contains a token matching a known subcommand, set
    # subparsers.required=True to force deterministic routing.  If that
    # fails (e.g. 'easybci -c model' where 'model' is consumed as the
    # session name for --continue), fall back to the default behaviour.
    import io as _io

    _known_cmds = (
        set(subparsers.choices.keys()) if hasattr(subparsers, "choices") else set()
    )
    _has_cmd_token = any(
        t in _known_cmds for t in _processed_argv if not t.startswith("-")
    )

    if _has_cmd_token:
        subparsers.required = True
        _saved_stderr = sys.stderr
        try:
            sys.stderr = _io.StringIO()
            args = parser.parse_args(_processed_argv)
            sys.stderr = _saved_stderr
        except SystemExit as exc:
            sys.stderr = _saved_stderr
            # Help/version flags (exit code 0) already printed output —
            # re-raise immediately to avoid a second parse_args printing
            # the same help text again.
            if exc.code == 0:
                raise
            # Subcommand name was consumed as a flag value (e.g. -c model).
            # Fall back to optional subparsers so argparse handles it normally.
            subparsers.required = False
            args = parser.parse_args(_processed_argv)
    else:
        subparsers.required = False
        args = parser.parse_args(_processed_argv)

    # Handle --version flag
    if args.version:
        cmd_version(args)
        return

    # Propagate --no-resume-phase-hint into an env var so both the in-process
    # REPL (easybci_lib/cli.py) and any TUI subprocess it spawns see it.
    if getattr(args, "no_resume_phase_hint", False):
        os.environ["EASYBCI_TUI_RESUME_PHASE_HINT_DISABLE"] = "1"

    # Discover Python plugins and register shell hooks once, before any
    # command that can fire lifecycle hooks.  Both are idempotent; gated
    # so introspection/management commands (easybci hooks list,
    # gateway status, mcp add, ...) don't pay discovery cost or
    # trigger consent prompts for hooks the user is still inspecting.
    # Groups with mixed admin/CRUD vs. agent-running entries narrow via
    # the nested subcommand (dest varies by parser).
    _AGENT_COMMANDS = {None, "chat", "acp", "rl"}
    _AGENT_SUBCOMMANDS = {
        "gateway": ("gateway_command", {"run"}),
        "mcp": ("mcp_action", {"serve"}),
    }
    _sub_attr, _sub_set = _AGENT_SUBCOMMANDS.get(args.command, (None, None))
    if args.command in _AGENT_COMMANDS or (
        _sub_attr and getattr(args, _sub_attr, None) in _sub_set
    ):
        try:
            from easybci_cli.plugins import discover_plugins

            discover_plugins()
        except Exception:
            logger.debug(
                "plugin discovery failed at CLI startup",
                exc_info=True,
            )

    # Handle top-level --oneshot / -z: single-shot mode, stdout = final
    # response only, nothing else. Bypasses cli.py entirely.
    if getattr(args, "oneshot", None):
        from easybci_cli.oneshot import run_oneshot

        sys.exit(
            run_oneshot(
                args.oneshot,
                model=getattr(args, "model", None),
                provider=getattr(args, "provider", None),
                toolsets=getattr(args, "toolsets", None),
            )
        )

    # Handle top-level --resume / --continue as shortcut to chat
    if (args.resume or args.continue_last) and args.command is None:
        args.command = "chat"
        for attr, default in [
            ("query", None),
            ("model", None),
            ("provider", None),
            ("toolsets", None),
            ("verbose", False),
            ("worktree", False),
        ]:
            if not hasattr(args, attr):
                setattr(args, attr, default)
        cmd_chat(args)
        return

    # Default to chat if no command specified
    if args.command is None:
        for attr, default in [
            ("query", None),
            ("model", None),
            ("provider", None),
            ("toolsets", None),
            ("verbose", False),
            ("resume", None),
            ("continue_last", None),
            ("worktree", False),
        ]:
            if not hasattr(args, attr):
                setattr(args, attr, default)
        cmd_chat(args)
        return

    # Execute the command
    if hasattr(args, "func"):
        _rc = args.func(args)
        if isinstance(_rc, int) and _rc != 0:
            sys.exit(_rc)
    else:
        parser.print_help()


def _maybe_launch_in_scope(argv):
    """Decide from CLI flags / env / config whether to re-exec under
    systemd-run --user --scope. Delegates the actual exec to
    :mod:`easybci_cli.systemd_scope`.

    Precedence (highest wins):
      1. --no-systemd-scope on argv    -> explicit off
      2. --systemd-scope on argv       -> explicit on
      3. EASYBCI_SYSTEMD_SCOPE=1 env   -> on
      4. EASYBCI_SYSTEMD_SCOPE=0 env   -> off
      5. config runtime.systemd_scope  -> follow config value
      6. default                       -> False

    The two scope flags are consumed here and removed from ``sys.argv`` so
    argparse (which runs later and doesn't need to know about the launcher)
    never sees them.
    """
    scope_on = "--systemd-scope" in argv
    scope_off = "--no-systemd-scope" in argv
    if scope_on or scope_off:
        for _flag in ("--systemd-scope", "--no-systemd-scope"):
            while _flag in sys.argv:
                sys.argv.remove(_flag)

    if scope_off:
        return
    opt_in = scope_on
    if not opt_in:
        env_val = os.environ.get("EASYBCI_SYSTEMD_SCOPE", "").strip()
        if env_val == "1":
            opt_in = True
        elif env_val == "0":
            return
    if not opt_in:
        try:
            from easybci_cli.config import load_config
            cfg = load_config()
            runtime_cfg = cfg.get("runtime") or {}
            if bool(runtime_cfg.get("systemd_scope", False)):
                opt_in = True
        except Exception:
            pass
    if not opt_in:
        return
    scrubbed = [a for a in argv if a not in ("--systemd-scope", "--no-systemd-scope")]
    systemd_scope.maybe_reexec(scrubbed, opt_in=True)


if __name__ == "__main__":
    main()
