"""
Lazy dependency installer for opt-in EasyBCI Agent backends.

Backends call :func:`ensure` at first import. Missing packages are installed
into the active venv via ``sys.executable`` if ``security.allow_lazy_installs``
is enabled and the feature appears in :data:`LAZY_DEPS` or the persisted
runtime allowlist; otherwise :class:`FeatureUnavailable` is raised.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PATCH_STDOUT_ACTIVE = False


# =============================================================================
# Allowlist of lazy-installable backends.
#
# Keys are dot-separated feature names ("namespace.backend"). Values are
# tuples of pip-installable specs that match the corresponding extra in
# pyproject.toml. The framework enforces that only specs from this map
# can flow into the pip install command.
# =============================================================================


LAZY_DEPS: dict[str, tuple[str, ...]] = {
    # ─── Inference providers ───────────────────────────────────────────────
    # Native Anthropic SDK — needed when provider=anthropic (not via
    # OpenRouter / aggregators which use the openai SDK).
    "provider.anthropic": ("anthropic==0.111.0",),

    # ─── Web search backends ───────────────────────────────────────────────
    "search.exa": ("exa-py==2.14.0",),

    # ─── Neural processing (optional format support) ────────────────────────
    "neural.edflib": ("pyedflib==0.1.42",),
    "neural.pyxdf": ("pyxdf==1.17.5",),
    "neural.pandas": ("pandas==2.3.3",),
    "neural.pynwb": ("pynwb==3.1.3", "hdmf==4.3.1"),
    "neural.nwbinspector": ("nwbinspector==0.7.2",),
    # Neuroscan Curry .cdt — MNE's Curry reader imports curryreader. Also
    # shipped in the base neural extra; this entry is a first-use safety net so
    # a session without the extra can still read .cdt without the raw-binary
    # fallback.
    "neural.curry": ("curryreader==0.1.2",),
    "decoder.deep": ("torch==2.11.0",),
    "decoder.riemann": ("pyriemann==0.12",),
    # MS-Access event DB (Compumedics EVENTS.MDB). pandas-access also needs the
    # system `mdbtools` package (mdb-export) — best-effort; pipeline degrades
    # gracefully when either is absent (see io/psg_annotations.parse_events).
    "neural.mdb": ("pandas-access==0.0.1",),

    # ─── Tools ─────────────────────────────────────────────────────────────
    # Dashboard (`easybci dashboard`)
    "tool.dashboard": (
        "fastapi==0.138.0",
        "uvicorn[standard]==0.49.0",
    ),

    # ─── Cross-lab federation ──────────────────────────────────────────────
    # Ed25519 keys (cryptography) + git-as-transport (gitpython). Lazy-installed
    # on first `easybci federation init / push / pull / status` so a fresh
    # `pip install -e .` works without mandating cryptography for solo users.
    # Mirror entry in `pyproject.toml [project.optional-dependencies].federation`.
    "federation": (
        "cryptography==49.0.0",
        "gitpython==3.1.50",
    ),
}


# =============================================================================


_RUNTIME_DEPS: dict[str, tuple[str, ...]] = {}


def _runtime_deps_path() -> Path:
    from easybci_lib.constants import get_easybci_home
    return get_easybci_home() / "runtime_lazy_deps.json"


def _load_runtime_deps() -> None:
    """Load the persisted runtime allowlist into ``_RUNTIME_DEPS`` (idempotent)."""
    try:
        p = _runtime_deps_path()
    except Exception:  # noqa: BLE001 — home resolution should never hard-fail here
        return
    if not p.exists():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, (list, tuple)):
                    _RUNTIME_DEPS[str(k)] = tuple(str(s) for s in v)
    except Exception:  # noqa: BLE001 — a corrupt file must not break imports
        pass


def _known_feature(feature: str) -> bool:
    """True if the feature is registered in the built-in floor or runtime union."""
    return feature in LAZY_DEPS or feature in _RUNTIME_DEPS


def _specs_for(feature: str) -> tuple[str, ...]:
    """Return specs for a feature. Built-in LAZY_DEPS wins over the runtime union."""
    if feature in LAZY_DEPS:
        return LAZY_DEPS[feature]
    return _RUNTIME_DEPS.get(feature, ())


# Conservative regex for spec validation — package name plus optional
# version range. Reject anything that looks like a URL, file path, or shell
# metacharacter.
_SAFE_SPEC = re.compile(
    r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*"        # package name
    r"(?:\[[A-Za-z0-9_,\-]+\])?"            # optional [extras]
    r"(?:[<>=!~]=?[A-Za-z0-9_.\-+,*<>=!~]+)?"  # optional version specifier
    r"$"
)


class FeatureUnavailable(RuntimeError):
    """A lazily-installable feature is missing and cannot be made available.

    Either the deps were never installed and the user has disabled lazy
    installs, or the install attempt failed.
    """

    def __init__(self, feature: str, missing: tuple[str, ...], reason: str):
        self.feature = feature
        self.missing = missing
        self.reason = reason
        super().__init__(self._format())

    def _format(self) -> str:
        spec_list = " ".join(repr(s) for s in self.missing)
        return (
            f"Feature {self.feature!r} unavailable: {self.reason}. "
            f"To enable manually: uv pip install {spec_list}  "
            f"(or: pip install {spec_list})."
        )


@dataclass(frozen=True)
class _InstallResult:
    success: bool
    stdout: str
    stderr: str


# =============================================================================
# Internals
# =============================================================================


def _allow_lazy_installs() -> bool:
    """Return the ``security.allow_lazy_installs`` config flag.

    Defaults to True. If config is unreadable we fail open (allow), because
    refusing to install would lock people out of their own backends; the
    decision to block is an explicit user opt-in.
    """
    if os.environ.get("EASYBCI_DISABLE_LAZY_INSTALLS") == "1":
        return False
    try:
        from easybci_cli.config import load_config
        cfg = load_config()
    except Exception:
        return True
    sec = cfg.get("security") or {}
    val = sec.get("allow_lazy_installs", True)
    return bool(val)


def _spec_is_safe(spec: str) -> bool:
    """Reject pip specs that contain URLs, paths, or shell metacharacters."""
    if not spec or len(spec) > 200:
        return False
    if any(ch in spec for ch in (";", "|", "&", "`", "$", "\n", "\r", "\t", "\\")):
        return False
    if spec.startswith(("-", "/", ".")) or "://" in spec or "@" in spec:
        return False
    return bool(_SAFE_SPEC.match(spec))


_SAFE_PINNED = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*"
                          r"(?:\[[A-Za-z0-9_,\-]+\])?"   # optional [extras]
                          r"==[A-Za-z0-9_.\-+]+$")


def _spec_is_exact_pinned(spec: str) -> bool:
    """Accept only exact-pinned specs (``==X.Y.Z``); reject ranges/urls/git/shell."""
    return bool(_SAFE_PINNED.match(spec)) and _spec_is_safe(spec)


def _pkg_name_from_spec(spec: str) -> str:
    """Extract the bare package name from a pip spec.

    ``"mautrix[encryption]>=0.20"`` → ``"mautrix"``
    ``"anthropic==0.111.0"`` → ``"anthropic"``
    """
    m = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_.\-]*)", spec)
    return m.group(1) if m else spec


def _specifier_from_spec(spec: str) -> str:
    """Extract just the version-specifier portion of a pip spec.

    ``"honcho-ai==2.1.2"`` → ``"==2.1.2"``
    ``"mautrix[encryption]>=0.20,<1"`` → ``">=0.20,<1"``
    ``"package"`` → ``""`` (no version constraint)
    """
    # Strip the package name + optional [extras] block.
    m = re.match(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*(?:\[[A-Za-z0-9_,\-]+\])?", spec)
    if not m:
        return ""
    return spec[m.end():]


def _is_satisfied(spec: str) -> bool:
    """Is ``spec`` already satisfied in the current env?

    Checks both presence AND version. If the package is installed at a
    version outside the spec's range, returns False so the caller will
    upgrade/downgrade to the pinned version. This is what makes
    ``easybci update`` propagate pin bumps in :data:`LAZY_DEPS` to already-
    installed backends instead of silently leaving stale versions in place.

    If ``packaging`` is unavailable for any reason (it's a transitive of
    pip so this should never happen), we fall back to a presence-only check
    so we err on the side of "don't churn".
    """
    pkg = _pkg_name_from_spec(spec)
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:
        return False
    try:
        installed = version(pkg)
    except PackageNotFoundError:
        return False
    except Exception:
        return False

    spec_tail = _specifier_from_spec(spec)
    if not spec_tail:
        # Bare ``"package"`` — no version constraint, presence is enough.
        return True

    try:
        from packaging.specifiers import InvalidSpecifier, SpecifierSet
        from packaging.version import InvalidVersion, Version
    except ImportError:
        # packaging unavailable — fall back to "installed counts as satisfied".
        return True

    try:
        return Version(installed) in SpecifierSet(spec_tail)
    except (InvalidSpecifier, InvalidVersion, Exception):
        # Malformed spec or installed version we can't parse — don't churn.
        return True


def _venv_pip_install(specs: tuple[str, ...], *, timeout: int = 300) -> _InstallResult:
    """Install ``specs`` into the active venv using uv → pip → ensurepip ladder.

    Mirrors the strategy in ``easybci_cli.tools_config._pip_install`` but
    kept independent here so this module has no CLI dependency.
    """
    if not specs:
        return _InstallResult(True, "", "")

    venv_root = Path(sys.executable).parent.parent
    uv_env = {**os.environ, "VIRTUAL_ENV": str(venv_root)}

    # Tier 1: uv (preferred — fast, doesn't need pip in the venv)
    uv_bin = shutil.which("uv")
    if uv_bin:
        try:
            r = subprocess.run(
                [uv_bin, "pip", "install", *specs],
                capture_output=True, text=True, timeout=timeout, env=uv_env,
            )
            if r.returncode == 0:
                return _InstallResult(True, r.stdout or "", r.stderr or "")
            logger.debug("uv pip install failed: %s", r.stderr)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.debug("uv invocation failed: %s", e)

    # Tier 2: python -m pip (with ensurepip bootstrap if needed)
    pip_cmd = [sys.executable, "-m", "pip"]
    try:
        probe = subprocess.run(
            pip_cmd + ["--version"],
            capture_output=True, text=True, timeout=15,
        )
        if probe.returncode != 0:
            raise FileNotFoundError("pip not in venv")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        try:
            subprocess.run(
                [sys.executable, "-m", "ensurepip", "--upgrade", "--default-pip"],
                capture_output=True, text=True, timeout=120, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            return _InstallResult(False, "",
                                  f"pip not available and ensurepip failed: {e}")

    try:
        r = subprocess.run(
            pip_cmd + ["install", *specs],
            capture_output=True, text=True, timeout=timeout,
        )
        return _InstallResult(r.returncode == 0, r.stdout or "", r.stderr or "")
    except subprocess.TimeoutExpired as e:
        return _InstallResult(False, "", f"pip install timed out: {e}")
    except Exception as e:
        return _InstallResult(False, "", f"pip install failed: {e}")


# =============================================================================
# Public API
# =============================================================================


def feature_specs(feature: str) -> tuple[str, ...]:
    """Return the registered specs for a feature, or raise KeyError.

    Consults the union LAZY_DEPS ∪ _RUNTIME_DEPS (built-in floor wins).
    """
    if not _known_feature(feature):
        raise KeyError(f"Unknown lazy feature: {feature!r}")
    return _specs_for(feature)


def feature_missing(feature: str) -> tuple[str, ...]:
    """Return the subset of specs for ``feature`` not currently installed."""
    return tuple(s for s in feature_specs(feature) if not _is_satisfied(s))


def ensure(feature: str, *, prompt: bool = True) -> None:
    """Make sure all packages for ``feature`` are importable.

    If they're missing, attempts to install them in the active venv. Raises
    :class:`FeatureUnavailable` if the user has disabled lazy installs or
    if the install attempt fails.

    ``prompt``: when True (default) and stdin is a TTY, asks the user to
    confirm before installing. Non-interactive callers (gateway, 
    batch) get prompt=False and skip the confirmation — config flag is
    the gate in that case.
    """
    if not _known_feature(feature):
        raise FeatureUnavailable(
            feature, (),
            f"feature {feature!r} not in the dependency allowlist "
            "(use the request_dependency tool to add an exact-pinned package, "
            "rather than a raw `pip install`)",
        )

    missing = feature_missing(feature)
    if not missing:
        return

    # Validate every spec against the allowlist + safety regex. Belt and
    # braces — the keys-in-LAZY_DEPS check above already constrains this.
    for spec in missing:
        if not _spec_is_safe(spec):
            raise FeatureUnavailable(
                feature, missing,
                f"refusing to install unsafe spec {spec!r}"
            )

    if not _allow_lazy_installs():
        raise FeatureUnavailable(
            feature, missing,
            "lazy installs disabled (security.allow_lazy_installs=false)"
        )

    if _PATCH_STDOUT_ACTIVE:
        logger.info("Auto-installing %s for feature %r (CLI mode, interactive prompt unavailable)",
                    " ".join(missing), feature)
    elif prompt and sys.stdin.isatty() and sys.stdout.isatty():
        spec_list = ", ".join(missing)
        try:
            answer = input(
                f"\nFeature {feature!r} requires: {spec_list}\n"
                f"Install into the active venv now? [Y/n] "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer and answer not in ("y", "yes"):
            raise FeatureUnavailable(
                feature, missing, "user declined install at prompt"
            )

    logger.info("Lazy-installing %s for feature %r", " ".join(missing), feature)
    result = _venv_pip_install(missing)
    if not result.success:
        # Surface the actual pip error so the user can debug PyPI-side
        # issues (404 quarantine, network down, etc.).
        snippet = (result.stderr or result.stdout or "").strip()
        if snippet:
            # Clip to a readable size — pip can dump pages of resolution traces.
            snippet = snippet[-2000:]
        raise FeatureUnavailable(
            feature, missing,
            f"pip install failed: {snippet or 'no error output'}"
        )

    # Verify post-install. importlib.metadata caches per-process, so if we
    # just installed something the cache may not see it without a refresh.
    try:
        import importlib.metadata as _md
        if hasattr(_md, "_cache_clear"):
            _md._cache_clear()  # type: ignore[attr-defined]
    except Exception:
        pass

    still_missing = feature_missing(feature)
    if still_missing:
        raise FeatureUnavailable(
            feature, still_missing,
            "install reported success but packages still not importable "
            "(may require Python restart)"
        )

    logger.info("Lazy install complete for feature %r", feature)


def request(feature: str, specs: tuple[str, ...], *, prompt: bool = False) -> None:
    """Agent-controlled dependency add — the sanctioned alternative to raw pip.

    Stricter than the built-in :data:`LAZY_DEPS`: every spec must be
    exact-pinned (``==X.Y.Z``); ranges / urls / git+ / shell metacharacters are
    rejected (upholds the exact-pinning hard constraint, shared/00-principles §三).

    On accept, the feature is merged into the runtime allowlist union
    (:data:`_RUNTIME_DEPS`) and persisted to ``~/.easybci/runtime_lazy_deps.json``
    so it is recognised on the next process too (the floor grows — a flywheel),
    then :func:`ensure` installs it (the ``security.allow_lazy_installs`` global
    kill-switch still applies via ``ensure``).

    Raises :class:`FeatureUnavailable` on bad input or install failure.
    """
    if not feature or not specs:
        raise FeatureUnavailable(feature, tuple(specs or ()),
                                 "feature and specs are both required")
    for spec in specs:
        if not _spec_is_exact_pinned(spec):
            raise FeatureUnavailable(
                feature, tuple(specs),
                f"spec {spec!r} must be exact-pinned (==X.Y.Z); "
                "no ranges / urls / git+ / shell metacharacters",
            )
    specs = tuple(specs)
    # Register into the process-local union BEFORE ensure(), so the
    # membership/spec lookups inside ensure() see it.
    _RUNTIME_DEPS[feature] = specs
    # Persist so the next process treats it as "built-in" (flywheel). Failure to
    # persist must not block the install — the process-local union still works.
    try:
        p = _runtime_deps_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        cur: dict[str, Any] = {}
        if p.exists():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cur = loaded
        cur[feature] = list(specs)
        p.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        logger.debug("failed to persist runtime dep %r (continuing)", feature)
    ensure(feature, prompt=prompt)


def is_available(feature: str) -> bool:
    """Return True if the feature's deps are already satisfied."""
    if not _known_feature(feature):
        return False
    return not feature_missing(feature)


def feature_install_command(feature: str) -> Optional[str]:
    """Return the ``pip install`` command a user could run manually, or None."""
    if not _known_feature(feature):
        return None
    specs = _specs_for(feature)
    return "uv pip install " + " ".join(repr(s) for s in specs)


# Load the persisted runtime allowlist once at import so agent-requested deps
# from prior sessions are recognised (the floor grows across runs).
_load_runtime_deps()
