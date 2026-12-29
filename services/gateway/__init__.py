"""
EasyBCI Gateway — WebUI backend (api_server).

Provides configuration and the HTTP/SSE server that the React WebUI and TUI connect to.
"""

from .config import GatewayConfig, PlatformConfig, load_gateway_config

__all__ = [
    "GatewayConfig",
    "PlatformConfig",
    "load_gateway_config",
]
