"""io_loader plugins a generated mini-repo needs in ``code/io_loaders/``.

Registered loaders (``~/.easybci/io_loaders/``) are copied so the repo reads
data the same way on another machine; built-in plugins (struct .mat,
Compumedics, Nihon Kohden) are provisioned when the input needs them.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from easybci_lib.tools.neural_processing.export.repo_builder import (
    _input_is_compumedics,
    _input_is_mat_struct,
    _input_is_nihon_kohden,
)
from easybci_lib.tools.neural_processing.io import compumedics_loader_plugin as _cm
from easybci_lib.tools.neural_processing.io import mat_struct_loader_plugin as _ms
from easybci_lib.tools.neural_processing.io import nk_loader_plugin as _nk
from easybci_lib.tools.neural_processing.io.loader_registry import LOADER_MARKER, io_loaders_dir

logger = logging.getLogger(__name__)


def bundle_io_loaders(code_dir: Path, *, input_path: str, data_info: Dict[str, Any],
                      work_dir: Path) -> List[str]:
    """Provision ``code_dir/io_loaders/``; return the ``io_loaders/<name>.py`` written."""
    written: List[str] = []
    try:
        src_dir = io_loaders_dir()
        if src_dir.is_dir():
            dest_dir = Path(code_dir) / "io_loaders"
            for lf in sorted(src_dir.glob("*.py")):
                src = lf.read_text(encoding="utf-8")
                if LOADER_MARKER not in src:
                    continue
                dest = dest_dir / lf.name
                if not (dest.is_file() and dest.read_text(encoding="utf-8") == src):
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest.write_text(src, encoding="utf-8")
                written.append(f"io_loaders/{lf.name}")
    except Exception as exc:  # noqa: BLE001
        logger.debug("io_loader provisioning skipped: %s", exc)
    try:
        if _input_is_mat_struct(input_path, data_info, Path(work_dir)):
            _ms.ensure_repo_plugin(code_dir)
            written.append(f"io_loaders/{_ms.PLUGIN_FILENAME}")
        if _input_is_compumedics(input_path, data_info, Path(work_dir)):
            _cm.ensure_repo_plugin(code_dir)
            _cm.ensure_global_plugin()
            written.append(f"io_loaders/{_cm.PLUGIN_FILENAME}")
        if _input_is_nihon_kohden(input_path, data_info, Path(work_dir)):
            _nk.ensure_repo_plugin(code_dir)
            _nk.ensure_global_plugin()
            written.append(f"io_loaders/{_nk.PLUGIN_FILENAME}")
    except Exception as exc:  # noqa: BLE001
        logger.debug("built-in loader provisioning skipped: %s", exc)
    return list(dict.fromkeys(written))
