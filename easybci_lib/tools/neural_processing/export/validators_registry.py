"""Extensible registry for external community standard validators (nwbinspector, BIDS)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List


@dataclass(frozen=True)
class ValidatorSpec:
    name: str
    fn: Callable[[Path], Dict[str, Any]]
    description: str = ""


def _run_nwbinspector(work_dir: Path) -> Dict[str, Any]:
    pre_root = work_dir / "preprocessed_output" / "preprocessed"
    nwb_files = sorted(pre_root.rglob("*.nwb")) if pre_root.is_dir() else []
    if not nwb_files:
        return {"validator": "nwbinspector", "status": "skipped", "reason": "no NWB files found", "passed": True}

    try:
        import importlib
        _nwb_insp = importlib.import_module("nwbinspector")
        inspect_nwbfile = _nwb_insp.inspect_nwbfile
    except ImportError:
        return {
            "validator": "nwbinspector",
            "status": "unavailable",
            "passed": None,
            "hint": "Install optional extra 'easybcidata-agent[nwbinspector]' (or lazy_deps feature 'neural.nwbinspector') to run NWB validation.",
            "n_files": len(nwb_files),
        }

    findings: List[Dict[str, Any]] = []
    n_critical = 0
    n_error = 0
    n_bp_violation = 0
    n_bp_suggestion = 0
    for fpath in nwb_files:
        for msg in inspect_nwbfile(nwbfile_path=str(fpath)):
            imp = str(getattr(msg, "importance", "")).upper()
            is_crit = "CRITICAL" in imp
            is_err = "ERROR" in imp
            if is_crit:
                n_critical += 1
            elif is_err:
                n_error += 1
            elif "BEST_PRACTICE_VIOLATION" in imp:
                n_bp_violation += 1
            elif "BEST_PRACTICE_SUGGESTION" in imp:
                n_bp_suggestion += 1
            findings.append({
                "file": fpath.name,
                "importance": imp,
                "check_function": getattr(msg, "check_function_name", ""),
                "message": getattr(msg, "message", str(msg)),
                "blocking": is_crit or is_err,
            })

    critical_or_error = n_critical + n_error
    report = {
        "validator": "nwbinspector",
        "status": "passed" if critical_or_error == 0 else "failed",
        "passed": critical_or_error == 0,
        "n_files": len(nwb_files),
        "n_critical": n_critical,
        "n_error": n_error,
        "n_critical_or_error": critical_or_error,
        "n_best_practice_violation": n_bp_violation,
        "n_best_practice_suggestion": n_bp_suggestion,
        "n_total_messages": len(findings),
        "findings": findings,
    }
    qc_out = work_dir / "preprocessed_output" / "QC_out"
    qc_out.mkdir(parents=True, exist_ok=True)
    out_path = qc_out / "nwb_inspector_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(out_path)
    return report


STANDARD_VALIDATORS: Dict[str, ValidatorSpec] = {
    "nwbinspector": ValidatorSpec(
        name="nwbinspector",
        fn=_run_nwbinspector,
        description="Official NWB Inspector check requiring 0 CRITICAL / 0 ERROR messages.",
    ),
}


def register_validator(spec: ValidatorSpec) -> None:
    """Register an additional community standard validator plugin."""
    STANDARD_VALIDATORS[spec.name] = spec


def run_standard_validators(
    work_dir: Path | str,
    *,
    only: List[str] | None = None,
) -> Dict[str, Any]:
    """Run all (or selected) registered community validators against ``work_dir``."""
    wd = Path(work_dir)
    names = list(only) if only else list(STANDARD_VALIDATORS)
    results: Dict[str, Any] = {}
    all_passed = True
    for name in names:
        spec = STANDARD_VALIDATORS.get(name)
        if spec is None:
            continue
        res = spec.fn(wd)
        results[name] = res
        if res.get("passed") is False:
            all_passed = False
    return {"passed": all_passed, "validators": results}
