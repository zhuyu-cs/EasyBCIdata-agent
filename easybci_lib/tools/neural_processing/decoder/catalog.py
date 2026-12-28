"""Built-in decoder catalog: one yaml per algorithm under ``catalog/``.

The catalog is the floor, not the authority — an algorithm missing here is
profiled from the user's model file or from web research (``profile.py``).
Deep entries carry knowledge only (reference preprocessing, sampling rate);
the input shape of a deep model always comes from the user's model file.
"""
from __future__ import annotations

import copy
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from easybci_lib.tools.neural_processing.decoder.runtime.recipe import (
    RecipeError, parse_recipe, recipe_task)
from easybci_lib.tools.neural_processing.decoder.schema import (
    CONFIDENCE, CONTRACT_FIELDS, KINDS, TASKS, validate_value)

CATALOG_DIR = Path(__file__).with_name("catalog")
_REQUIRED = ("name", "kind", "task", "compatible_modalities", "compatible_goals",
             "input_contract", "reference_preprocessing", "citations")


class CatalogError(ValueError):
    """A catalog yaml that violates the schema."""


def norm_name(name: Any) -> str:
    """Lookup key: lower-case alphanumerics only (``EEGNet-8,2`` → ``eegnet82``)."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _validate(entry: Dict[str, Any], path: Path) -> None:
    missing = [k for k in _REQUIRED if k not in entry]
    if missing:
        raise CatalogError(f"{path.name}: missing {missing}")
    if entry["kind"] not in KINDS or entry["task"] not in TASKS:
        raise CatalogError(f"{path.name}: kind must be {KINDS}, task must be {TASKS}")
    for field, spec in (entry["input_contract"] or {}).items():
        if field not in CONTRACT_FIELDS or not isinstance(spec, dict):
            raise CatalogError(f"{path.name}: bad input_contract field {field!r}")
        value, err = validate_value(field, spec.get("value"))
        if err:
            raise CatalogError(f"{path.name}: {field}: {err}")
        spec["value"] = value
        if spec.get("confidence") not in CONFIDENCE:
            raise CatalogError(f"{path.name}: {field}: confidence must be one of {CONFIDENCE}")
    for ref in entry["reference_preprocessing"] or []:
        if not isinstance(ref, dict) or not isinstance(ref.get("step"), str):
            raise CatalogError(f"{path.name}: reference_preprocessing items need a step")
    if "recipe" in entry:
        if entry["kind"] != "classical":
            raise CatalogError(f"{path.name}: only classical decoders carry a recipe")
        try:
            if recipe_task(parse_recipe(entry["recipe"])) != entry["task"]:
                raise CatalogError(f"{path.name}: recipe task differs from task {entry['task']}")
        except RecipeError as exc:
            raise CatalogError(f"{path.name}: recipe: {exc}")


@lru_cache(maxsize=1)
def load_catalog() -> Dict[str, Dict[str, Any]]:
    """``norm_name(name or alias)`` → entry, for every ``catalog/*.yaml``."""
    out: Dict[str, Dict[str, Any]] = {}
    for path in sorted(CATALOG_DIR.glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        _validate(entry, path)
        for key in [entry["name"], *(entry.get("aliases") or [])]:
            k = norm_name(key)
            if k in out and out[k]["name"] != entry["name"]:
                raise CatalogError(f"alias {key!r} claimed by {out[k]['name']} and {entry['name']}")
            out[k] = entry
    return out


def find_entry(name: Any) -> Optional[Dict[str, Any]]:
    """Catalog entry for a name or alias (a copy), or ``None``."""
    entry = load_catalog().get(norm_name(name))
    return copy.deepcopy(entry) if entry else None
