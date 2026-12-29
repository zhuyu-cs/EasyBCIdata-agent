"""Pipeline step observability — elapsed timing recorder for operator skills."""

import datetime
import logging

from easybci_lib.constants import get_easybci_home
from easybci_lib.tools.neural_processing.progress.fingerprint import coarse_fingerprint
from easybci_lib.tools.neural_processing.progress.history import (
    ProgressHistoryEntry,
    ProgressHistoryStore,
)

logger = logging.getLogger(__name__)


def record_step_elapsed(
    *,
    operator: str,
    elapsed_s: float,
    modality: str,
    n_channels: int,
    frequency_hz: float,
    duration_s: float,
) -> None:
    """Mirror an elapsed sample into ~/.easybci/progress_history.jsonl.

    Failures are non-fatal — this is observability, not correctness.
    """
    try:
        store = ProgressHistoryStore(path=get_easybci_home() / "progress_history.jsonl")
        fp = coarse_fingerprint(
            modality=modality, n_channels=n_channels,
            frequency_hz=frequency_hz, duration_s=duration_s,
        )
        store.append(ProgressHistoryEntry(
            stage="preprocess",
            operator=operator,
            fingerprint_hash=fp,
            elapsed_s=elapsed_s,
            n_channels=n_channels,
            duration_s=duration_s,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
        ))
    except Exception:  # noqa: BLE001
        logger.debug("record_step_elapsed failed", exc_info=True)
