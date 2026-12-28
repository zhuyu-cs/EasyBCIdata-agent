"""Stage-0 deterministic raw-data forensics and anti-leakage governance layer."""
from easybci_lib.tools.neural_processing.governance.alignment_check import (
    check_evoked_alignment,
    check_stimulus_completeness,
    compute_evoked_rms_ratio,
)
from easybci_lib.tools.neural_processing.governance.dedup_guard import (
    compute_full_sha256,
    compute_waveform_fingerprint,
    detect_duplicates,
)
from easybci_lib.tools.neural_processing.governance.reference_detector import (
    detect_online_reference,
)
from easybci_lib.tools.neural_processing.governance.rules_registry import (
    GOVERNANCE_AUDIT_FILENAME,
    GOVERNANCE_RULES,
    load_governance_audit,
    register_governance_rule,
    render_forensics_markdown,
    run_governance_audit,
    save_governance_audit,
)
from easybci_lib.tools.neural_processing.governance.trigger_forensics import (
    analyze_triggers,
)

__all__ = [
    "GOVERNANCE_AUDIT_FILENAME",
    "GOVERNANCE_RULES",
    "analyze_triggers",
    "check_evoked_alignment",
    "check_stimulus_completeness",
    "compute_evoked_rms_ratio",
    "compute_full_sha256",
    "compute_waveform_fingerprint",
    "detect_duplicates",
    "detect_online_reference",
    "load_governance_audit",
    "register_governance_rule",
    "render_forensics_markdown",
    "run_governance_audit",
    "save_governance_audit",
]
