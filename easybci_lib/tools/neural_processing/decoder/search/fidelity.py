"""Successive halving: cheap runs for every candidate, full runs for the best."""
from __future__ import annotations

import math
from typing import List, Tuple


def promote(scored: List[Tuple[str, float]], eta: int) -> List[str]:
    """The top ceil(n / eta) candidate ids by score (ties keep their order)."""
    if not scored:
        return []
    k = max(1, math.ceil(len(scored) / max(int(eta), 1)))
    order = sorted(range(len(scored)), key=lambda i: (-scored[i][1], i))
    return [scored[i][0] for i in order[:k]]
