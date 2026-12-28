"""Classical decoders: a recipe built as a scikit-learn pipeline, fit on the training split only."""
from __future__ import annotations

from contextlib import nullcontext

from easybci_lib import resource_budget
from easybci_lib.tools.neural_processing.decoder.runtime.data import Part
from easybci_lib.tools.neural_processing.decoder.runtime.recipe import Block

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except Exception:  # noqa: BLE001 — ships with scikit-learn; without it threads are not capped
    _threadpool_limits = None


def _blocks_ns():
    # heavy optional deps (mne / sklearn): loaded when a model is built
    from easybci_lib.tools.neural_processing.decoder.runtime import _blocks
    return _blocks


# --- dv_classical: begin ---
from typing import Any, Dict, List

import numpy as np


def _make(name: str, p: Dict[str, Any], *, sfreq: float, rank, seed: int):
    # scikit-learn / MNE / pyriemann are heavy optional deps: imported when a model is built.
    from mne.decoding import CSP, Vectorizer, XdawnTransformer
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    _B = _blocks_ns()
    if name == "csp":
        return CSP(n_components=p["n"], log=True, rank=_B.csp_rank(rank))
    if name == "filter_bank_csp":
        return _B.FilterBankCSP(bands=p["bands"], n_components=p["n"], sfreq=sfreq, rank=rank)
    if name == "xdawn":
        return XdawnTransformer(n_components=p["n"])
    if name == "cov":
        from pyriemann.estimation import Covariances
        return Covariances(estimator=p["est"])
    if name == "tangent_space":
        from pyriemann.tangentspace import TangentSpace
        return TangentSpace(metric="riemann")
    if name == "mibif":
        return _B.MIBIF(k=p["k"], seed=seed)
    if name == "vectorize":
        return Vectorizer()
    if name == "time_bins":
        return _B.TimeBins(n=p["n"])
    if name == "scaler":
        return StandardScaler()
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "logreg":
        return LogisticRegression(C=p["c"], max_iter=1000, random_state=seed)
    if name == "ridge":
        return Ridge(alpha=p["alpha"])
    raise ValueError(name)


def build_pipeline(blocks: List[Block], *, sfreq: float, rank, seed: int):
    from sklearn.pipeline import make_pipeline  # heavy optional dep, see _make
    return make_pipeline(*[_make(n, p, sfreq=sfreq, rank=rank, seed=seed) for n, p in blocks])


def _fit_predict(blocks: List[Block], train: Part, evals: Dict[str, Part], *, seed: int) -> Dict[str, np.ndarray]:
    """Fit on ``train`` only; predictions for every evaluation split."""
    from mne.utils import use_log_level  # heavy optional dep, see _make
    model = build_pipeline(blocks, sfreq=train.sfreq, rank=train.rank, seed=seed)
    # MNE logs every CSP fit to stdout; keep it quiet.
    with use_log_level("WARNING"):
        model.fit(np.asarray(train.X, dtype=np.float64), train.y)
        return {name: model.predict(np.asarray(part.X, dtype=np.float64)) for name, part in evals.items()}
# --- dv_classical: end ---


def fit_predict(blocks: List[Block], train: Part, evals: Dict[str, Part], *, seed: int) -> Dict[str, np.ndarray]:
    """``_fit_predict`` inside the agent process at the fixed scoring thread count (as validate.py runs)."""
    limit = _threadpool_limits(resource_budget.SCORING_THREADS) if _threadpool_limits else nullcontext()
    with limit:
        return _fit_predict(blocks, train, evals, seed=seed)
