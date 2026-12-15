"""Whether the baseline decodes anything at all.

Candidates are ranked by their plain test score; this check only says when that
ranking compares noise — the decoder at chance or predicting one class on the
confirmed plan — so the report can warn and the run is never crystallized.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from easybci_lib.tools.neural_processing.decoder.runtime.metrics import chance_level, score

COLLAPSE_SHARE = 0.95


def signal_check(y_true: Sequence[Any], preds: Sequence[Sequence[Any]], *, task: str) -> Dict[str, Any]:
    """Whether the baseline decodes anything, from its test predictions (one per seed).

    ``at_chance`` — the seed-mean test score is not above the primary metric's chance level
    (``metrics.chance_level``: accuracy — the largest class's share; balanced accuracy — 1 / classes;
    R² 0); ``collapsed`` — on some seed the decoder predicts one class for at least ``COLLAPSE_SHARE``
    of the trials (regression: constant predictions). Either means the candidates were compared on
    noise: equal scores then say nothing about the preprocessing.
    """
    kind = float if task == "regression" else str
    y = np.asarray(y_true).astype(kind)
    ps = [np.asarray(p).astype(kind) for p in preds]
    if not len(y) or not ps:
        return {"at_chance": None, "collapsed": None, "no_signal": False}
    share: Optional[float] = None
    if task == "regression":
        chance = 0.0
        collapsed = any(float(np.std(p)) == 0.0 for p in ps)
    else:
        chance = chance_level(task, y)
        share = max(float(np.unique(p, return_counts=True)[1].max()) / len(p) for p in ps)
        collapsed = share >= COLLAPSE_SHARE
    point = float(np.mean([score(task, y, p) for p in ps]))
    at_chance = point <= chance + 1e-12
    return {"score": point, "chance_level": chance, "at_chance": bool(at_chance),
            "collapsed": bool(collapsed), "top_prediction_share": share, "n_trials": int(len(y)),
            "no_signal": bool(at_chance or collapsed)}
