"""A candidate pipeline as a self-contained mini work dir.

``middle_process/search/cand_<id>/`` holds the generated ``pipeline.py`` and
``build_ai_ready.py`` plus a copy of the routing table; ``script_runner``
runs them exactly like the delivery scripts. The id hashes the data
fingerprint and both scripts' source, so an identical candidate is never run
twice. The preprocessed NWB is removed once the epochs exist — the search
only reads AI_ready output.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from easybci_lib.tools.neural_processing.codegen.generator import (
    generate_build_ai_ready_script, generate_pipeline_script)
from easybci_lib.tools.neural_processing.codegen.io_bundle import bundle_io_loaders
from easybci_lib.tools.neural_processing.codegen.script_runner import run_script
from easybci_lib.tools.neural_processing.decoder.profile import contract_value, expected_shape
from easybci_lib.tools.neural_processing.decoder.search.context import SearchContext
from easybci_lib.tools.neural_processing.decoder.search.space import Candidate
from easybci_lib.tools.neural_processing.io.inspection_report import load_report_for_codegen

RESULT = "result.json"
# Per-input status written by the generated scripts; both exit 0 while one input succeeds.
_STATUS = (("pipeline", "pipeline_status_aggregate.json"), ("build_ai_ready", "build_ai_ready_status.json"))


def scripts_for(ctx: SearchContext, cand: Candidate) -> Dict[str, str]:
    return {
        "pipeline.py": generate_pipeline_script(
            steps=list(cand.steps), data_info={}, modality=ctx.modality, analysis_goal=ctx.goal,
            inspection_report=load_report_for_codegen(ctx.work_dir / "middle_process" / "inspection_report.json"),
            epoch_window=list(cand.window),
            fallback_segment_duration=ctx.segment_duration, declared_data_unit=ctx.declared_unit,
            trial_labels=ctx.trial_labels),
        "build_ai_ready.py": generate_build_ai_ready_script(
            modality=ctx.modality, analysis_goal=ctx.goal, events_present=True,
            segment_duration=ctx.segment_duration, stride=ctx.stride,
            target_unit=contract_value(ctx.profile, "unit"), algorithm=ctx.profile.get("name"),
            expected_shape=expected_shape(ctx.profile)),
    }


def cand_id(cand_dir: Path) -> str:
    return Path(cand_dir).name[len("cand_"):]


def materialize(ctx: SearchContext, cand: Candidate) -> Path:
    scripts = scripts_for(ctx, cand)
    h = hashlib.sha256(ctx.data_hash().encode("utf-8"))
    for name in sorted(scripts):
        h.update(name.encode("utf-8") + scripts[name].encode("utf-8"))
    d = ctx.search_dir / f"cand_{h.hexdigest()[:12]}"
    if (d / "candidate.json").is_file():
        return d
    (d / "code").mkdir(parents=True, exist_ok=True)
    (d / "middle_process").mkdir(exist_ok=True)
    for name, src in scripts.items():
        (d / "code" / name).write_text(src, encoding="utf-8")
    first = (ctx.routing.get("inputs") or [{}])[0].get("data_path", "")
    bundle_io_loaders(d / "code", input_path=first, data_info={}, work_dir=ctx.work_dir)
    routing = copy.deepcopy(ctx.routing)
    for e in routing.get("inputs") or []:
        rel = e.get("inspection_report_path")
        if rel and not Path(rel).is_absolute():
            e["inspection_report_path"] = str(ctx.work_dir / rel)
    (d / "middle_process" / "inputs_routing.json").write_text(json.dumps(routing, indent=1), encoding="utf-8")
    (d / "candidate.json").write_text(json.dumps({
        "id": cand_id(d), "label": cand.label(), "choice": dict(cand.choice), "steps": list(cand.steps),
        "epoch_window": list(cand.window)}, indent=1), encoding="utf-8")
    return d


def _failure(stage: str, res: Dict[str, Any]) -> Dict[str, Any]:
    return {"status": "failed", "stage": stage, "traceback": res.get("traceback"),
            "stderr_path": res.get("stderr_path"), "stderr_tail": res.get("stderr_tail")}


def _failed_inputs(cand_dir: Path) -> List[Dict[str, Any]]:
    """Inputs a script skipped after an error — the first failing stage per file."""
    out: Dict[str, Dict[str, Any]] = {}
    for stage, name in _STATUS:
        try:
            data = json.loads((cand_dir / "middle_process" / name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for e in data.get("inputs") or []:
            if isinstance(e, dict) and (e.get("error") or e.get("success") is False):
                key = str(e.get("file_id"))
                out.setdefault(key, {"stage": stage, "file_id": e.get("file_id"), "subject_id": e.get("subject_id"),
                                     "session_id": e.get("session_id"), "error": str(e.get("error"))[:500]})
    return list(out.values())


def run_preprocessing(cand_dir: Path, *, raw_scan_hull: Optional[Tuple[float, float]] = None,
                      timeout: Optional[int] = None, parallel: int = 1) -> Dict[str, Any]:
    """Run pipeline + build_ai_ready once; later calls return the cached result.

    ``parallel`` = candidates preprocessed side by side (splits the thread headroom).
    """
    cand_dir = Path(cand_dir)
    res_path = cand_dir / RESULT
    hull = [float(raw_scan_hull[0]), float(raw_scan_hull[1])] if raw_scan_hull is not None else None
    if res_path.is_file():
        cached = json.loads(res_path.read_text(encoding="utf-8"))
        # A raw scan is valid only for the window hull it was taken with.
        if hull is None or cached.get("raw_scan_hull") == hull or cached.get("status") != "ok":
            return {**cached, "cache_hit": True}
    t0 = time.monotonic()
    env = {"EASYBCI_FORCE_REPROCESS": "1"}
    if hull is not None:
        env["EASYBCI_RAW_TRIAL_SCAN"] = f"{hull[0]},{hull[1]}"
    r = run_script(work_dir=str(cand_dir), stage="pipeline", timeout=timeout, env_extra=env, parallel=parallel)
    peaks = [r.get("peak_rss_mb")]
    if not r["ok"]:
        result = _failure("pipeline", r)
    else:
        r = run_script(work_dir=str(cand_dir), stage="build_ai_ready", timeout=timeout,
                       env_extra={"EASYBCI_EMIT_ALL_TRIALS": "1"}, parallel=parallel)
        peaks.append(r.get("peak_rss_mb"))
        result = {"status": "ok"} if r["ok"] else _failure("build_ai_ready", r)
    # A candidate missing an input would be scored on fewer trials than the others.
    failed = _failed_inputs(cand_dir)
    if failed:
        result = {**result, "status": "failed", "stage": result.get("stage") or failed[0]["stage"],
                  "failed_inputs": failed}
    shutil.rmtree(cand_dir / "preprocessed_output" / "preprocessed", ignore_errors=True)
    result["seconds"] = round(time.monotonic() - t0, 2)
    result["peak_rss_mb"] = max(filter(None, peaks), default=None)
    if hull is not None:
        result["raw_scan_hull"] = hull
    res_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return {**result, "cache_hit": False}
