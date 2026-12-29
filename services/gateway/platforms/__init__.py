"""
Platform adapters for the EasyBCI gateway.

Only the API server adapter is used (serves WebUI/TUI backend).
"""

from .base import BasePlatformAdapter, SendResult

__all__ = [
    "BasePlatformAdapter",
    "SendResult",
]
