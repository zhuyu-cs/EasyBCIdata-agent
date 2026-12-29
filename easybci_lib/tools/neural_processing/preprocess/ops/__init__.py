"""Executors for the continuous-signal operators of the generated pipeline.py.

Each family module keeps its executors between ``# --- ops_<family>: begin ---``
and ``# --- ops_<family>: end ---``; ``inline_all()`` concatenates those blocks
so the generated script embeds them verbatim and never imports easybci_lib.
The region only imports numpy / scipy / mne / stdlib; names it shares with
other inlined modules (``note_rank_reducer``, ``resolve_eog_reference``) are
imported outside the markers so the module also works when imported directly.
"""
from __future__ import annotations

import ast
import importlib
import inspect

OPS_INLINE_MODULES: tuple[str, ...] = ("_common", "channel", "artifact", "filter", "reference", "meg", "fnirs", "timeaxis", "spike")


def _tag(module_name: str) -> str:
    return "ops_" + module_name.lstrip("_")


def module_block(module_name: str) -> str:
    """Source of one family module between its inline markers."""
    mod = importlib.import_module(f"{__name__}.{module_name}")
    src = inspect.getsource(mod)
    begin = f"# --- {_tag(module_name)}: begin ---"
    end = f"# --- {_tag(module_name)}: end ---"
    return src[src.index(begin): src.index(end) + len(end)] + "\n"


def inline_all() -> str:
    """All family blocks, in ``OPS_INLINE_MODULES`` order."""
    return "\n\n".join(module_block(m) for m in OPS_INLINE_MODULES)


def executor_names() -> dict[str, str]:
    """``{operator: family}`` for every top-level ``def op_<operator>`` in the blocks."""
    out: dict[str, str] = {}
    for m in OPS_INLINE_MODULES:
        for node in ast.parse(module_block(m)).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("op_"):
                out[node.name[3:]] = m
    return out
