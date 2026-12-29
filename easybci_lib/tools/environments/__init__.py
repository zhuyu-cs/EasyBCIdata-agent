"""EasyBCI execution environment backends (local and Docker).

Each backend implements :class:`BaseEnvironment` for executing shell commands
while keeping raw neural data on the local host.
"""

from easybci_lib.tools.environments.base import BaseEnvironment

__all__ = ["BaseEnvironment"]
