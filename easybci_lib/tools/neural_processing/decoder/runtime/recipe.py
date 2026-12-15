"""Classical decoder recipes: ordered blocks ``name[:key=value,...]``.

``BLOCKS`` is the single source of the block set; ``_blocks.py`` /
``classical.py`` implement them. Parsing has no heavy imports so the catalog
can validate recipes at load time.
"""
from __future__ import annotations

# --- dv_recipe: begin ---
from typing import Any, Dict, List, Optional, Set, Tuple


class RecipeError(ValueError):
    """A recipe that cannot be built."""


def _bands(value: str) -> List[Tuple[float, float]]:
    out = []
    for part in str(value).split("|"):
        lo, hi = part.split("-")
        lo_f, hi_f = float(lo), float(hi)
        if not 0 <= lo_f < hi_f:
            raise ValueError(part)
        out.append((lo_f, hi_f))
    return out


# name: (role, task or None for both, {param: (parser, default)}, lazy_deps feature or None)
BLOCKS: Dict[str, Tuple[str, Optional[str], Dict[str, Tuple[Any, Any]], Optional[str]]] = {
    "csp": ("transform", "classification", {"n": (int, 4)}, None),
    "filter_bank_csp": ("transform", "classification",
                        {"bands": (_bands, "4-8|8-12|12-16|16-20|20-24|24-28|28-32|32-36|36-40"),
                         "n": (int, 4)}, None),
    "xdawn": ("transform", "classification", {"n": (int, 2)}, None),
    "cov": ("transform", None, {"est": (str, "oas")}, "decoder.riemann"),
    "tangent_space": ("transform", None, {}, "decoder.riemann"),
    "mibif": ("transform", "classification", {"k": (int, 4)}, None),
    "vectorize": ("transform", None, {}, None),
    "time_bins": ("transform", None, {"n": (int, 5)}, None),
    "scaler": ("transform", None, {}, None),
    "lda": ("estimator", "classification", {}, None),
    "logreg": ("estimator", "classification", {"c": (float, 1.0)}, None),
    "ridge": ("estimator", "regression", {"alpha": (float, 1.0)}, None),
}

Block = Tuple[str, Dict[str, Any]]


def parse_block(text: str) -> Block:
    name, _, rest = str(text).strip().partition(":")
    name = name.strip().lower()
    if name not in BLOCKS:
        raise RecipeError(f"unknown block {name!r}; blocks: {', '.join(BLOCKS)}")
    spec = BLOCKS[name][2]
    params = {k: (parse(default) if isinstance(default, str) and parse is _bands else default)
              for k, (parse, default) in spec.items()}
    for tok in [t for t in rest.split(",") if t.strip()]:
        key, _, val = tok.partition("=")
        key = key.strip().lower()
        if key not in spec or not val:
            raise RecipeError(f"{name}: unknown or empty parameter {tok!r}")
        try:
            params[key] = spec[key][0](val.strip())
        except (TypeError, ValueError):
            raise RecipeError(f"{name}: bad value {tok!r}")
    return name, params


def parse_recipe(items: Any) -> List[Block]:
    if not isinstance(items, list) or not items:
        raise RecipeError("a recipe is a non-empty list of blocks")
    blocks = [parse_block(x) for x in items]
    roles = [BLOCKS[n][0] for n, _ in blocks]
    if roles[-1] != "estimator" or "estimator" in roles[:-1]:
        raise RecipeError("a recipe ends with exactly one estimator (lda, logreg or ridge)")
    recipe_task(blocks)
    return blocks


def recipe_task(blocks: List[Block]) -> str:
    tasks = {BLOCKS[n][1] for n, _ in blocks} - {None}
    if len(tasks) != 1:
        raise RecipeError(f"blocks mix tasks {sorted(t for t in tasks if t)}")
    return str(tasks.pop())
# --- dv_recipe: end ---


def required_features(blocks: List[Block]) -> Set[str]:
    return {str(BLOCKS[n][3]) for n, _ in blocks if BLOCKS[n][3]}
