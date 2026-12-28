"""Scoring runtime of decoder-guided search; ``inline_runtime()`` embeds it in code/decoder_validation/validate.py."""
from __future__ import annotations

import importlib
import inspect

_ORDER = (("data", "dv_data"), ("recipe", "dv_recipe"), ("_blocks", "dv_blocks"), ("metrics", "dv_metrics"),
          ("deep", "dv_deep"), ("classical", "dv_classical"))
# Embedded, the blocks live in the same script: classical's _blocks_ns() resolves to its globals.
_SHIM = "def _blocks_ns():\n    from types import SimpleNamespace\n    return SimpleNamespace(**globals())\n\n\n"


def _block(module: str, tag: str) -> str:
    src = inspect.getsource(importlib.import_module(f"{__name__}.{module}"))
    begin, end = f"# --- {tag}: begin ---", f"# --- {tag}: end ---"
    return src[src.index(begin): src.index(end) + len(end)] + "\n"


def inline_runtime() -> str:
    parts = [_block(m, t) for m, t in _ORDER]
    return "\n\n".join(parts[:-1] + [_SHIM + parts[-1]]) + "\nfit_predict = _fit_predict\n"
