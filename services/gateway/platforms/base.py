"""Base platform adapter interface and shared gateway utilities.

EasyBCI's gateway runs the local HTTP/SSE API server adapter (`APIServerAdapter`).
This module provides the minimal `BasePlatformAdapter` ABC, `SendResult`,
loopback/network-bind checks, and media cache cleanup helpers.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket as _socket
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

from easybci_lib.constants import get_easybci_dir
from services.gateway.config import Platform, PlatformConfig

logger = logging.getLogger(__name__)


GATEWAY_SECRET_CAPTURE_UNSUPPORTED_MESSAGE = (
    "Secure secret entry is not supported over messaging. "
    "Load this skill in the local CLI to be prompted, or add the key to ~/.easybci/.env manually."
)


def is_network_accessible(host: str) -> bool:
    """Return True if *host* would expose the server beyond loopback.

    Loopback addresses (127.0.0.1, ::1, IPv4-mapped ::ffff:127.0.0.1)
    are local-only.  Unspecified addresses (0.0.0.0, ::) bind all
    interfaces.  Hostnames are resolved; DNS failure fails closed.
    """
    try:
        addr = ipaddress.ip_address(host)
        if addr.is_loopback:
            return False
        if getattr(addr, "ipv4_mapped", None) and addr.ipv4_mapped.is_loopback:
            return False
        return True
    except ValueError:
        pass

    try:
        resolved = _socket.getaddrinfo(
            host, None, _socket.AF_UNSPEC, _socket.SOCK_STREAM,
        )
        for _family, _type, _proto, _canonname, sockaddr in resolved:
            addr = ipaddress.ip_address(sockaddr[0])
            if not addr.is_loopback:
                return True
        return False
    except (_socket.gaierror, OSError):
        return True


# ---------------------------------------------------------------------------
# Local media cache cleanup utilities
# ---------------------------------------------------------------------------

IMAGE_CACHE_DIR = get_easybci_dir("cache/images", "image_cache")
DOCUMENT_CACHE_DIR = get_easybci_dir("cache/documents", "document_cache")


def get_image_cache_dir() -> Path:
    """Return the image cache directory, creating it if it doesn't exist."""
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return IMAGE_CACHE_DIR


def cleanup_image_cache(max_age_hours: int = 24) -> int:
    """Delete cached images older than *max_age_hours*. Returns count removed."""
    cache_dir = get_image_cache_dir()
    cutoff = time.time() - (max_age_hours * 3600)
    removed = 0
    for f in cache_dir.iterdir():
        if f.is_file() and f.stat().st_mtime < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def get_document_cache_dir() -> Path:
    """Return the document cache directory, creating it if it doesn't exist."""
    DOCUMENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return DOCUMENT_CACHE_DIR


def cleanup_document_cache(max_age_hours: int = 24) -> int:
    """Delete cached documents older than *max_age_hours*. Returns count removed."""
    cache_dir = get_document_cache_dir()
    cutoff = time.time() - (max_age_hours * 3600)
    removed = 0
    for f in cache_dir.iterdir():
        if f.is_file() and f.stat().st_mtime < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
    return removed


@dataclass
class SendResult:
    """Result of sending a message."""

    success: bool
    message_id: Optional[str] = None
    error: Optional[str] = None
    raw_response: Any = None
    retryable: bool = False
    continuation_message_ids: tuple = ()


class BasePlatformAdapter(ABC):
    """Minimal base class for gateway platform adapters."""

    def __init__(self, config: PlatformConfig, platform: Platform):
        self.config = config
        self.platform = platform
        self._running = False
        self._fatal_error_code: Optional[str] = None
        self._fatal_error_message: Optional[str] = None
        self._fatal_error_retryable = True
        self._fatal_error_handler: Optional[
            Callable[["BasePlatformAdapter"], Awaitable[None] | None]
        ] = None
        self._background_tasks: set[asyncio.Task] = set()

    @property
    def name(self) -> str:
        """Human-readable name for this adapter."""
        return self.platform.value.title()

    @property
    def has_fatal_error(self) -> bool:
        return self._fatal_error_message is not None

    @property
    def fatal_error_message(self) -> Optional[str]:
        return self._fatal_error_message

    @property
    def fatal_error_code(self) -> Optional[str]:
        return self._fatal_error_code

    def _mark_connected(self) -> None:
        self._running = True
        self._fatal_error_code = None
        self._fatal_error_message = None
        self._fatal_error_retryable = True
        self._write_runtime_status_safe(
            "connected",
            platform_state="connected",
            error_code=None,
            error_message=None,
        )

    def _mark_disconnected(self) -> None:
        self._running = False
        if self.has_fatal_error:
            return
        self._write_runtime_status_safe(
            "disconnected",
            platform_state="disconnected",
            error_code=None,
            error_message=None,
        )

    def _write_runtime_status_safe(self, context: str, **kwargs: Any) -> None:
        """Write runtime status; log first failure per context at warning, rest at debug."""
        try:
            from services.gateway.status import write_runtime_status

            write_runtime_status(platform=self.platform.value, **kwargs)
        except Exception as exc:
            logged = getattr(self, "_status_write_logged", None)
            if logged is None:
                logged = set()
                try:
                    self._status_write_logged = logged
                except Exception:
                    pass
            key = (self.platform.value, context)
            if key not in logged:
                logger.warning(
                    "Failed to write runtime status (%s) for %s: %s (further failures at debug level)",
                    context,
                    self.platform.value,
                    exc,
                )
                logged.add(key)
            else:
                logger.debug(
                    "Failed to write runtime status (%s) for %s: %s",
                    context,
                    self.platform.value,
                    exc,
                )

    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the platform and start serving."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the platform."""

    @abstractmethod
    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        """Send a message to a chat."""
