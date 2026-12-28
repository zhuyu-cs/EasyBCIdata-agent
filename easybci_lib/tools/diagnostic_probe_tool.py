"""Diagnostic probe tool — controlled read-only exploration inside contract guards."""
from __future__ import annotations

import json
from typing import Any, Dict

from easybci_lib.tools.neural_processing.diagnostics.probe_sandbox import run_probe
from easybci_lib.tools.neural_processing.preprocess.governance_scope import (
    GOVERNANCE_SCOPES,
    scope_dataset,
)
from easybci_lib.tools.neural_processing.return_budget import cap_return
from easybci_lib.tools.registry import registry

RUN_DIAGNOSTIC_PROBE_SCHEMA = {
    "name": "run_diagnostic_probe",
    "description": (
        "Run a read-only Python diagnostic probe against neural data files or "
        "work_dir artifacts for exploratory auditing (e.g. header/event forensics, "
        "cross-file alignment, evoked response sanity checks, custom statistics). "
        "Enforces source-data immutability, blocks writes outside "
        "<work_dir>/middle_process/probes/<probe_id>/, blocks reads of unfinalized "
        "locked evaluation sets, and redacts raw waveform arrays from stdout/JSON. "
        "Print a concise JSON summary or write summary.json into PROBE_DIR. "
        "Predefined globals: PROBE_DIR (Path), WORK_DIR (Path), DATA_PATHS (list[str])."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python diagnostic script to run in the read-only sandbox.",
            },
            "work_dir": {
                "type": "string",
                "description": "Absolute path to the work directory where probe artifacts are archived.",
            },
            "data_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Input data file or directory paths inspected by the probe (registered read-only).",
            },
            "probe_name": {
                "type": "string",
                "description": "Short descriptive slug for the probe (e.g. 'trigger_histogram').",
            },
            "timeout_s": {
                "type": "integer",
                "description": "Execution timeout in seconds (default 60, max 300).",
            },
        },
        "required": ["code", "work_dir"],
    },
}


def _handle_run_diagnostic_probe(args: Dict[str, Any], **kwargs) -> str:
    code = str(args.get("code") or "")
    work_dir = str(args.get("work_dir") or "").strip()
    if not work_dir:
        return json.dumps({"success": False, "error": "work_dir is required"})
    data_paths = args.get("data_paths") or []
    if isinstance(data_paths, str):
        data_paths = [data_paths]
    probe_name = str(args.get("probe_name") or "")
    timeout_s = min(max(int(args.get("timeout_s") or 60), 1), 300)
    res = run_probe(
        code=code,
        work_dir=work_dir,
        data_paths=data_paths,
        timeout_s=timeout_s,
        probe_name=probe_name,
    )
    return cap_return(res)


registry.register(
    name="run_diagnostic_probe",
    toolset="neural",
    schema=RUN_DIAGNOSTIC_PROBE_SCHEMA,
    handler=_handle_run_diagnostic_probe,
    emoji="\U0001f52c",
)

SCOPE_DATASET_SCHEMA = {
    "name": "scope_dataset",
    "description": (
        "Pivot the active dataset scope or governance mode before proposal confirmation "
        "without aborting the work directory. Narrows middle_process/inputs_routing.json "
        "by exact paths, file_ids, or glob patterns (e.g. include_patterns=['*4.cnt']), "
        "records every dropped input in middle_process/excluded_inputs.json for auditability, "
        "and optionally switches governance_scope (audit_only, curate_only, "
        "research_governance, decoder_aligned)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {
                "type": "string",
                "description": "Absolute path to the work directory.",
            },
            "include_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Exact file paths, basenames, or file_ids to keep.",
            },
            "exclude_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Exact file paths, basenames, or file_ids to exclude.",
            },
            "include_patterns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Glob patterns (fnmatch against path/basename/stem) to keep.",
            },
            "exclude_patterns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Glob patterns (fnmatch against path/basename/stem) to exclude.",
            },
            "governance_scope": {
                "type": "string",
                "enum": sorted(GOVERNANCE_SCOPES),
                "description": "Optional scoped governance mode to record for this run.",
            },
            "reason": {
                "type": "string",
                "description": "Audit reason written into excluded_inputs.json and governance_scope.json.",
            },
        },
        "required": ["work_dir"],
    },
}


def _handle_scope_dataset(args: Dict[str, Any], **kwargs) -> str:
    work_dir = str(args.get("work_dir") or "").strip()
    if not work_dir:
        return json.dumps({"success": False, "error": "work_dir is required"})
    res = scope_dataset(
        work_dir,
        include_files=args.get("include_files"),
        exclude_files=args.get("exclude_files"),
        include_patterns=args.get("include_patterns"),
        exclude_patterns=args.get("exclude_patterns"),
        governance_scope=args.get("governance_scope"),
        reason=str(args.get("reason") or "user_scope_pivot"),
    )
    return cap_return(res)


registry.register(
    name="scope_dataset",
    toolset="neural",
    schema=SCOPE_DATASET_SCHEMA,
    handler=_handle_scope_dataset,
    emoji="\U0001f3af",
)
