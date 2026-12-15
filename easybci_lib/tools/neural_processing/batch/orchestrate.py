"""Batch orchestration → standard reproducible mini-repo.

Both batch entry points (`batch_process` fixed-steps and
`batch_process_adaptive` reference-driven) route through `build_repro_repo`,
which produces the SAME canonical layout as the single-file flow instead of
hand-rolling load→preprocess→flat-save:

    <work_dir>/
    ├── plan/            proposal.json reasoning.md pipeline_record.json goal.json
    ├── code/            pipeline.py qc.py vis.py run.py requirements.txt
    ├── preprocessed_output/
    │   ├── preprocessed/sub-<id>/ses-<ses>/<stem>_preprocessed.nwb  (NWB-only)
    │   ├── figures/sub-<id>/ses-<ses>/*.png
    │   └── QC_out/sub-<id>/ses-<ses>/qc_report.json
    ├── middle_process/  inputs_routing.json + status sidecars + excluded_inputs.json
    └── README.md

The orchestrator OWNS ordering; the LLM is not in the loop:
  1. Populate the routing table SEQUENTIALLY via deep_inspect (one entry per
     input). Serial on purpose — deep_inspect writes a single shared
     inputs_routing.json and concurrent writers race on its .tmp (the
     [Errno 2] failure this fixes). Pre-filter OOM-oversized and
     out-of-adaptation-range inputs here (recorded, never silently dropped).
  2. Choose ONE step list: adaptive → build_adaptive_steps (per-file :auto
     markers resolved at runtime by the generated operators); fixed → verbatim.
  3. Scaffold the repo (build_mini_repo regenerates code/pipeline.py from the
     steps) + write qc.py / vis.py.
  4. Run pipeline.py → qc.py → vis.py via run_script (multi-input subprocess).
  5. Finalize (build_mini_repo status=ok, force) + contract-check.

Reproducibility contract: because the steps are `:auto` for the per-file
knobs (notch / resample / reject_by_labels), re-running `python code/pipeline.py
<work_dir>` reproduces the batch's heterogeneous results exactly.
"""
from __future__ import annotations

import json
import logging
import os
from easybci_lib.tools.neural_processing.export.layout_spec import code_dir as _code_dir
from pathlib import Path
from typing import Any, Optional, Sequence

from easybci_lib.tools.neural_processing.quality.data_rank import (
    summarize_work_dir as summarize_data_rank,
)
from easybci_lib.tools.neural_processing.quality.session_consistency import (
    summarize_work_dir as summarize_session_consistency,
)
from easybci_lib.tools.neural_processing.quality.time_separability import (
    summarize_work_dir as summarize_time_separability,
)
from easybci_lib.tools.neural_processing.quality.trial_reject import (
    summarize_work_dir as summarize_trial_rejection,
)

logger = logging.getLogger(__name__)


def _infer_modality_from_report(report: dict) -> str:
    fp = report.get("fingerprint", {}) if isinstance(report, dict) else {}
    return str(fp.get("modality") or "").lower()


def _has_ica_step(steps: Optional[Sequence[str]]) -> bool:
    return any(isinstance(s, str) and s.split(":", 1)[0].strip() == "ica"
               for s in (steps or []))


def _peak_for_report(report: dict, target_hz: Optional[float] = None,
                     steps: Optional[Sequence[str]] = None) -> tuple[float, float]:
    """Estimated peak-processing footprint and memory budget for one file (MB).

    Single source shared by ``_oom_excluded`` (single-file admission) and the
    per-file peak recorded into the routing table (reused by the batch scheduler
    and the cross-instance global gate). Routes through the authoritative
    ``estimate_peak_mb`` — float32, recipe-aware overhead, decimation-aware.
    Falls back to preload_full_mb × overhead when fingerprint metadata is thin.
    """
    from easybci_lib.tools.neural_processing.preprocess.memory_strategy import (
        _get_available_memory_mb, _MEMORY_BUDGET_RATIO, _NO_ICA_OVERHEAD_FACTOR,
        _PIPELINE_OVERHEAD_FACTOR, estimate_peak_mb,
    )
    fp = report.get("fingerprint", {}) if isinstance(report, dict) else {}
    mem = report.get("memory_estimate", {}) if isinstance(report, dict) else {}
    n_ch = int(fp.get("n_channels") or 0)
    fs = float(fp.get("sampling_freq_hz") or 0.0)
    dur = float(fp.get("duration_s") or 0.0)
    has_ica = _has_ica_step(steps)
    peak_mb = estimate_peak_mb(n_channels=n_ch, frequency=fs, duration_s=dur,
                               has_ica=has_ica, target_hz=target_hz)
    if peak_mb <= 0.0:  # fingerprint too thin — fall back to loader estimate
        overhead = _PIPELINE_OVERHEAD_FACTOR if has_ica else _NO_ICA_OVERHEAD_FACTOR
        peak_mb = float(mem.get("preload_full_mb") or 0.0) * overhead
    budget_mb = _get_available_memory_mb() * _MEMORY_BUDGET_RATIO
    return peak_mb, budget_mb


def _oom_excluded(report: dict, target_hz: Optional[float] = None,
                  steps: Optional[Sequence[str]] = None) -> Optional[dict]:
    """Return an exclusion record when this file's estimated peak footprint
    blows the memory budget, else None.

    Threshold semantics: this is the LOWER-BOUND admission gate — a file is
    rejected only when even the decimated-load peak (target_hz-effective fs)
    still exceeds the memory budget. Generated pipeline.py runs a second
    per-file check at load time and picks between native-rate loading (preserves
    filter semantics; requires more RAM) and decimated loading (fits the budget
    but filters lose content above Nyquist=target_hz/2). If we gated on the
    native peak here, huge sEEG that CAN run in decimated mode would be
    incorrectly excluded from the batch. Overhead is recipe-aware (8× with ICA,
    3× without)."""
    from easybci_lib.tools.neural_processing.preprocess.memory_strategy import (
        _NO_ICA_OVERHEAD_FACTOR, _PIPELINE_OVERHEAD_FACTOR, safe_max_duration_s,
    )
    fp = report.get("fingerprint", {}) if isinstance(report, dict) else {}
    n_ch = int(fp.get("n_channels") or 0)
    fs = float(fp.get("sampling_freq_hz") or 0.0)
    dur = float(fp.get("duration_s") or 0.0)
    eff_fs = fs
    if target_hz and target_hz > 0 and fs > 0 and target_hz < fs:
        eff_fs = float(target_hz)
    has_ica = _has_ica_step(steps)
    overhead = _PIPELINE_OVERHEAD_FACTOR if has_ica else _NO_ICA_OVERHEAD_FACTOR
    peak_mb, budget_mb = _peak_for_report(report, target_hz=target_hz, steps=steps)
    if peak_mb > budget_mb:
        safe_s = safe_max_duration_s(n_ch, eff_fs, dur, overhead_factor=overhead)
        return {
            "reason": "oom_guard",
            "peak_processing_mb_estimate": round(peak_mb, 1),
            "memory_budget_mb": round(budget_mb, 1),
            "effective_sfreq_hz": eff_fs,
            "overhead_factor": overhead,
            "safe_max_duration_s": (round(safe_s, 1) if safe_s else None),
            "detail": (f"peak ~{peak_mb:.0f} MB > budget {budget_mb:.0f} MB "
                       f"(eff_fs={eff_fs:.0f}Hz, overhead={overhead:g}x); crop with "
                       "max_duration, add a lower resample target, or use a "
                       "larger environment"),
        }
    return None


def build_repro_repo(
    files: Sequence[str],
    *,
    work_dir: str,
    modality: str = "auto",
    analysis_goal: str = "generic",
    steps: Optional[Sequence[str]] = None,
    skill: Any = None,
    reject_keywords: Sequence[str] = (),
    adaptive: bool = False,
    paradigm: str = "",
    timeout: Optional[int] = None,
    preview: bool = False,
    epoch_window: Optional[Sequence[float]] = None,
) -> dict:
    """Orchestrate a batch into the standard reproducible mini-repo.

    Parameters
    ----------
    files : list of raw input paths (already globbed + coverage-checked).
    work_dir : the mini-repo root (created if absent).
    adaptive : True → derive one self-adapting step list from `skill` via
        build_adaptive_steps; False → use `steps` verbatim (fixed-steps batch).
    skill : proven-pipeline entry (required when adaptive=True) — supplies
        steps/adaptation_slots/reject_keywords + gold n_channels/modality for
        the out-of-range check.
    reject_keywords : union'd into the adaptive reject_by_labels step.
    epoch_window : trial window passed to the generated pipeline.py (proven
        skill / plan); None keeps runtime resolution.

    Returns a dict envelope: {success, work_dir, n_inputs, n_routed,
    n_excluded, excluded, steps, contract, stage_results}.
    """
    from easybci_lib.tools.neural_processing.io.deep_inspect import deep_inspect
    from easybci_lib.tools.neural_processing.io.routing_table import (
        load_routing_table,
    )

    wd = Path(work_dir)
    (wd / "middle_process").mkdir(parents=True, exist_ok=True)

    # Ensure the machine-global NK io_loader plugin exists so interactive
    # deep_inspect (and any generated pipeline run) reads Nihon Kohden correctly.
    # Best-effort — never block the batch on provisioning.
    try:
        from easybci_lib.tools.neural_processing.io.nk_loader_plugin import (
            ensure_global_plugin,
        )
        ensure_global_plugin()
    except Exception as exc:  # noqa: BLE001
        logger.warning("NK io_loader global provisioning failed: %s", exc)

    adapt_pipeline = None
    if adaptive:
        if skill is None:
            return {"success": False, "error": "adaptive=True requires a skill"}
        from easybci_lib.tools.neural_processing.proven_adapt import (
            adapt_pipeline as _adapt,
        )
        adapt_pipeline = _adapt

    # ---- Choose the step list UP FRONT (needed by the OOM guard) -----------
    # The recipe's concrete resample target is the load-time decimation hint:
    # the loader decimates on the fly so the guard can budget the decimated
    # footprint, not the native one. Must be known before the pre-filter loop.
    from easybci_lib.tools.neural_processing.codegen.generator import (
        build_adaptive_steps, resample_target_hz,
    )
    if adaptive:
        kw = list(getattr(skill, "reject_keywords", []) or []) + list(reject_keywords)
        repo_steps = build_adaptive_steps(skill, reject_keywords=kw)
    else:
        repo_steps = list(steps or [])
    if not repo_steps:
        return {"success": False, "error": "no steps to run"}
    # Enforce the goal-driven channel cleanup ONCE, here at the point batch
    # authors its step list — batch never passes through a proposal, so this is
    # its plan-construction boundary. Downstream (build_mini_repo / codegen)
    # renders repo_steps verbatim, so this single enforce is what keeps batch
    # output clean without any re-injection at emit time.
    try:
        from easybci_lib.tools.neural_processing.codegen.generator import (
            _enforce_clean_output,
        )
        from easybci_lib.tools.neural_processing.io.dataset_scan import final_channels_for
        repo_steps = _enforce_clean_output(repo_steps, analysis_goal=analysis_goal,
                                           final_channels=final_channels_for(work_dir))
    except Exception:
        pass
    load_target_hz = resample_target_hz(repo_steps)

    # ---- Step 1: populate routing SEQUENTIALLY + pre-filter ----------------
    excluded: list[dict] = []
    routed_modalities: list[str] = []
    for f in files:
        try:
            insp = deep_inspect(f, str(wd))
        except Exception as exc:  # deep_inspect shouldn't raise, but be safe
            excluded.append({"data_path": str(f), "reason": "inspect_failed",
                             "detail": str(exc)})
            continue
        report = insp.get("report", {}) if isinstance(insp, dict) else {}

        oom = _oom_excluded(report, target_hz=load_target_hz, steps=repo_steps)
        if oom is not None:
            _unroute(wd, f)
            excluded.append({"data_path": str(f), **oom})
            continue

        if adaptive and adapt_pipeline is not None:
            adapted = adapt_pipeline(
                list(skill.steps), list(skill.adaptation_slots), report,
                gold_n_channels=getattr(skill, "n_channels", 0),
                gold_modality=getattr(skill, "modality", ""),
                reject_keywords=list(getattr(skill, "reject_keywords", []) or []),
            )
            if adapted.out_of_range:
                _unroute(wd, f)
                excluded.append({"data_path": str(f), "reason": "out_of_range",
                                 "reasons": adapted.out_of_range_reasons})
                continue
        routed_modalities.append(_infer_modality_from_report(report))

        # Record BOTH peak estimates on this file's routing entry:
        # * peak_mb          — decimated (target_hz) peak, i.e. LOWER-BOUND used
        #   by _oom_excluded as the admission gate and by the batch scheduler.
        # * peak_native_mb   — native-rate peak, i.e. UPPER-BOUND used by the
        #   runtime memory-adaptive branch in pipeline.py (native vs decimated
        #   load decision) and by the dispatch-layer XL exclusive lease.
        peak_mb, _budget_mb = _peak_for_report(report, target_hz=load_target_hz,
                                                steps=repo_steps)
        peak_native_mb, _ = _peak_for_report(report, target_hz=None,
                                              steps=repo_steps)
        if peak_mb > 0 or peak_native_mb > 0:
            _record_peak(wd, str(f), peak_mb=peak_mb,
                         peak_native_mb=peak_native_mb)

    # Record exclusions loudly (never silent).
    excluded_path = wd / "middle_process" / "excluded_inputs.json"
    excluded_path.write_text(json.dumps(excluded, indent=2, ensure_ascii=False),
                             encoding="utf-8")

    table = load_routing_table(wd)
    n_routed = len(table.inputs) if table else 0
    if n_routed == 0:
        return {"success": False, "work_dir": str(wd), "n_inputs": len(files),
                "n_routed": 0, "n_excluded": len(excluded), "excluded": excluded,
                "error": "no inputs survived pre-filter (all OOM/out-of-range)"}

    # ---- Layer B: heterogeneous batch memory plan (advisory) ---------------
    # Data-review-driven + hardware-aware: derive parallel-vs-serial from each
    # routed file's recorded peak_mb + CPU count. Persisted for inspection and
    # surfaced in preview; execution stays serial by default (the in-pipeline
    # global gate makes any concurrency safe, so this never forces parallelism).
    memory_plan = _write_memory_plan(wd, table)

    # Resolve modality: explicit arg wins; else most-common routed modality.
    resolved_modality = modality
    if resolved_modality in ("", "auto") and routed_modalities:
        resolved_modality = max(set(routed_modalities), key=routed_modalities.count) or "auto"

    # ---- Preview gate: return the computed plan WITHOUT scaffolding/running --
    # Reuses the exact Step-1 computation above (deep_inspect + OOM guard +
    # out-of-range adapt check + routing population), so a preview can never
    # drift from what a confirm run does. Routing/excluded JSON are written and
    # reused by the subsequent confirm run (no double deep_inspect).
    if preview:
        return {
            "success": True, "preview": True, "work_dir": str(wd),
            "n_inputs": len(files), "n_routed": n_routed,
            "n_excluded": len(excluded), "excluded": excluded,
            "steps": repo_steps, "modality": resolved_modality,
            "analysis_goal": analysis_goal, "adaptive": adaptive,
            "memory_plan": memory_plan,
            "epoch_window": list(epoch_window) if epoch_window else None,
        }

    # ---- Step 3: scaffold repo (writes code/pipeline.py) + qc.py/vis.py ----
    scaffold = _scaffold_repo(wd, repo_steps, resolved_modality, analysis_goal,
                              paradigm, table, epoch_window=epoch_window)
    if not scaffold.get("ok"):
        return {"success": False, "work_dir": str(wd), "error": scaffold.get("error"),
                "steps": repo_steps}

    # ---- Step 4: run pipeline (chunked) → qc → vis --------------------------
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script
    chunk_size = _resolve_chunk_size(memory_plan)

    pipe_result = _run_pipeline_chunks(wd, table, timeout=timeout,
                                        chunk_size=chunk_size)
    stage_results: dict[str, Any] = {
        "pipeline": {
            "ok": pipe_result["ok"],
            "chunks": pipe_result["chunks"],
            "n_success": pipe_result["n_success"],
            "n_failed": pipe_result["n_failed"],
            "first_failure": pipe_result["first_failure"],
            "chunk_size": chunk_size,
        }
    }
    # Pipeline stage is fatal ONLY when zero files completed. Any partial
    # progress lets qc/vis + finalize run so the user gets a repo for the
    # successful subset (rest can be resumed via resume_preprocessing).
    if pipe_result["n_success"] == 0:
        return {"success": False, "work_dir": str(wd), "steps": repo_steps,
                "n_routed": n_routed, "n_excluded": len(excluded),
                "excluded": excluded, "stage_results": stage_results,
                "chunks": pipe_result["chunks"],
                "n_success": 0, "n_failed": pipe_result["n_failed"],
                "n_pending": pipe_result["n_pending"],
                "error": "pipeline stage failed — 0 files completed"}

    for stage in ("qc", "vis"):
        res = run_script(work_dir=str(wd), stage=stage, input_path=None,
                         timeout=timeout)
        stage_results[stage] = {"ok": res.get("ok"),
                                "retcode": res.get("retcode"),
                                "status": res.get("status")}
        if not res.get("ok"):
            # qc/vis failures are surfaced but the repo is still finalized so
            # the user can inspect + repair.
            stage_results[stage]["stderr_tail"] = res.get("stderr_tail")
            stage_results[stage]["stderr_path"] = res.get("stderr_path")

    # ---- Step 5: finalize + contract-check ---------------------------------
    _finalize_repo(wd, repo_steps, resolved_modality, analysis_goal, paradigm, table,
                   epoch_window=epoch_window)
    contract = _contract_check(wd, analysis_goal)

    result = {
        "success": bool(contract.get("ok")) and pipe_result["ok"],
        "work_dir": str(wd),
        "n_inputs": len(files),
        "n_routed": n_routed,
        "n_excluded": len(excluded),
        "excluded": excluded,
        "steps": repo_steps,
        "modality": resolved_modality,
        "adaptive": adaptive,
        "contract": contract,
        "stage_results": stage_results,
        "chunks": pipe_result["chunks"],
        "n_success": pipe_result["n_success"],
        "n_failed": pipe_result["n_failed"],
        "n_pending": pipe_result["n_pending"],
    }
    # Surface the raw-vs-preprocessed footprint build_mini_repo stamped into
    # plan/pipeline_record.json, so the batch tool return shows it in chat.
    try:
        _rec = json.loads((wd / "plan" / "pipeline_record.json").read_text(encoding="utf-8"))
        if _rec.get("storage_footprint"):
            result["storage_footprint"] = _rec["storage_footprint"]
    except Exception:
        pass
    # Trial rejection (pipeline.py) + cross-session consistency and
    # time-resolved separability (qc.py).
    try:
        _tr = summarize_trial_rejection(wd)
        if _tr:
            result["trial_rejection"] = _tr
        _sc = summarize_session_consistency(wd)
        if _sc:
            result["session_consistency"] = _sc
        _ts = summarize_time_separability(wd)
        if _ts:
            result["time_separability"] = _ts
        _dr = summarize_data_rank(wd)
        if _dr:
            result["data_rank"] = _dr
    except Exception as exc:  # noqa: BLE001
        logger.debug("quality summaries skipped: %s", exc)
    return result


def _unroute(work_dir: Path, data_path: str) -> None:
    """Remove any routing entry deep_inspect wrote for `data_path` (used when a
    file is excluded AFTER inspection). Idempotent."""
    from easybci_lib.tools.neural_processing.io.routing_table import (
        load_routing_table, save_routing_table,
    )
    table = load_routing_table(work_dir)
    if not table:
        return
    before = len(table.inputs)
    table.inputs = [e for e in table.inputs if e.data_path != str(data_path)]
    if len(table.inputs) != before:
        save_routing_table(work_dir, table)


def _record_peak(work_dir: Path, data_path: str, *,
                 peak_mb: float = 0.0,
                 peak_native_mb: float = 0.0) -> None:
    """Stamp recipe-aware peak estimates (MB) onto this file's routing entry.

    Records two values (either may be 0/skipped): ``peak_mb`` is the decimated
    lower-bound (admission gate + scheduler); ``peak_native_mb`` is the native
    upper-bound (runtime load-decision + XL exclusive lease). Matched by
    ``data_path`` like :func:`_unroute`. Idempotent; a no-op when the entry is
    absent (deep_inspect failed to route it). Never raises — peak recording is
    advisory and must not break the batch."""
    from easybci_lib.tools.neural_processing.io.routing_table import (
        load_routing_table, save_routing_table,
    )
    try:
        table = load_routing_table(work_dir)
        if not table:
            return
        changed = False
        for e in table.inputs:
            if e.data_path == str(data_path):
                if peak_mb > 0:
                    e.peak_mb = round(float(peak_mb), 1)
                    changed = True
                if peak_native_mb > 0:
                    e.peak_native_mb = round(float(peak_native_mb), 1)
                    changed = True
        if changed:
            save_routing_table(work_dir, table)
    except Exception as exc:  # advisory only — never break the batch
        logger.warning("could not record peak_mb for %s: %s", data_path, exc)


def _write_memory_plan(work_dir: Path, table) -> dict:
    """Compute the heterogeneous batch memory plan from routed peak_mb values and
    persist it to ``<work_dir>/middle_process/batch_memory_plan.json``.

    Advisory only: the plan records what parallelism the data + hardware would
    permit (large files → serial, small files → parallel, CPU-capped). The batch
    still executes serially; the in-pipeline global gate is what actually makes
    concurrency safe. Never raises — a plan-write failure must not break the
    batch. Returns the plan dict (also embedded in the preview envelope)."""
    from easybci_lib.tools.neural_processing.preprocess.memory_strategy import (
        _available_cpu_count, compute_strategy_from_peaks, is_exclusive_peak,
    )
    try:
        peaks = [e.peak_mb for e in (table.inputs if table else [])
                 if e.peak_mb is not None]
        peaks_native = [e.peak_native_mb for e in (table.inputs if table else [])
                        if e.peak_native_mb is not None]
        n_known = len(peaks)
        # Files with no recorded peak (thin metadata) count as unknown; pass 0.0
        # so the scheduler pessimistically treats them as the batch max.
        n_missing = (len(table.inputs) if table else 0) - n_known
        peaks_arg = peaks + [0.0] * n_missing
        strat = compute_strategy_from_peaks(peaks_arg)
        cpu = _available_cpu_count()
        # XL classification uses NATIVE peak (upper-bound) — a file whose native
        # peak reaches EXCLUSIVE_RATIO of physical RAM must own the machine
        # even if its decimated fallback would fit, because the dispatch-layer
        # lease is acquired BEFORE the runtime branch selects native vs decimated.
        xl_entries = []
        for e in (table.inputs if table else []):
            p_native = e.peak_native_mb if e.peak_native_mb is not None else e.peak_mb
            if p_native is not None and is_exclusive_peak(float(p_native)):
                xl_entries.append({
                    "data_path": e.data_path,
                    "peak_native_mb": round(float(p_native), 1),
                    "peak_decimated_mb": (round(float(e.peak_mb), 1)
                                          if e.peak_mb is not None else None),
                })
        plan = {
            "mode": strat.mode,
            "max_workers": strat.max_workers,
            "cpu_count": cpu,
            "memory_budget_mb": strat.memory_budget_mb,
            "available_mb": round(strat.available_mb, 1),
            "n_files": (len(table.inputs) if table else 0),
            "n_peaks_known": n_known,
            "n_peaks_missing": n_missing,
            "peak_max_mb": (round(max(peaks), 1) if peaks else None),
            "peak_native_max_mb": (round(max(peaks_native), 1)
                                   if peaks_native else None),
            "total_estimated_mb": round(strat.total_estimated_mb, 1),
            "reason": strat.reason,
            "exclusive": bool(xl_entries),
            "xl_files": xl_entries,
            "note": ("advisory — batch executes serially; the in-pipeline global "
                     "memory gate makes any concurrency safe. peak_max_mb is the "
                     "decimated lower-bound (used by _oom_excluded); "
                     "peak_native_max_mb is the native upper-bound (used by the "
                     "runtime load-decision and XL exclusive lease). When "
                     "exclusive=true, the dispatch layer additionally takes a "
                     "machine-wide lease so peer batches cannot overlap."),
        }
        out = work_dir / "middle_process" / "batch_memory_plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        return plan
    except Exception as exc:  # advisory only — never break the batch
        logger.warning("could not write batch_memory_plan.json: %s", exc)
        return {}


def _data_info_from_table(table) -> dict:
    """Minimal data_info for build_mini_repo, from the first routed input's
    inspection report if available."""
    if not table or not table.inputs:
        return {}
    return {}


def _scaffold_repo(wd: Path, steps, modality, analysis_goal, paradigm, table, scenario="research",
                   epoch_window=None) -> dict:
    """Run build_mini_repo (writes plan/ + code/pipeline.py + run.py +
    requirements.txt + README) and additionally write code/qc.py + code/vis.py
    (build_mini_repo deliberately omits them)."""
    try:
        from easybci_lib.tools.neural_processing.export.repo_builder import build_mini_repo
        from easybci_lib.tools.neural_processing.codegen.generator import (
            generate_qc_script_v2, generate_vis_script,
        )
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"codegen/export import failed: {exc}"}

    data_info = _data_info_from_table(table)
    pipeline_record = {"analysis_goal": analysis_goal, "batch": True}
    input_path = table.inputs[0].data_path if (table and table.inputs) else ""
    try:
        build_mini_repo(
            output_dir=str(wd), steps=list(steps), data_info=data_info,
            pipeline_record=pipeline_record, input_path=input_path,
            modality=modality, paradigm=paradigm, analysis_goal=analysis_goal,
            status="ok", force=True, epoch_window=epoch_window,
        )
    except Exception as exc:
        return {"ok": False, "error": f"build_mini_repo failed: {exc}"}

    # qc.py + vis.py (mirror _handle_generate_code — repo_builder omits them).
    try:
        code_dir = _code_dir(wd)
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / "qc.py").write_text(
            generate_qc_script_v2(steps=list(steps), data_info=data_info,
                                  modality=modality, analysis_goal=analysis_goal,
                                  scenario=scenario),
            encoding="utf-8")
        (code_dir / "vis.py").write_text(
            generate_vis_script(modality=modality, analysis_goal=analysis_goal),
            encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"qc/vis codegen failed: {exc}"}
    return {"ok": True}


def _pending_file_ids(work_dir: Path, table) -> list[str]:
    """Return file_ids in the routing table that have NO successful
    pipeline_status__<fid>.json yet. Used as chunk-loop scheduling input so
    each new chunk skips work the previous chunks already committed.

    Idempotent: pipeline.py itself also runs _already_done() per file, so a
    stale status file re-included here is a cheap no-op inside the subprocess.
    """
    mp = work_dir / "middle_process"
    pending: list[str] = []
    for e in getattr(table, "inputs", []) or []:
        fid = getattr(e, "file_id", None) or ""
        if not fid:
            continue
        sidecar = mp / f"pipeline_status__{fid}.json"
        if not sidecar.is_file():
            pending.append(fid)
            continue
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pending.append(fid)
            continue
        if not payload.get("success"):
            pending.append(fid)
    return pending


def _resolve_chunk_size(memory_plan: Optional[dict]) -> int:
    """Decide how many files pipeline.py should process per subprocess.

    Policy:
      1. Env override EASYBCI_BATCH_CHUNK wins (integer >= 1). Lets a user
         force strict isolation (=1) or aggressive throughput regardless of
         what the memory plan estimates.
      2. Otherwise: chunk_size = max(1, floor(memory_budget_mb / (2 *
         peak_max_mb))). Halving the budget guards against peak-alignment
         overshoot when several files hit their working-set apex at the same
         instant inside one subprocess.
      3. Falls back to 1 when the plan is missing/empty/invalid (safest
         default when we can't reason about footprint).

    Returns a positive int.
    """
    env_override = os.environ.get("EASYBCI_BATCH_CHUNK", "").strip()
    if env_override:
        try:
            v = int(env_override)
            if v >= 1:
                return v
        except ValueError:
            pass
    try:
        budget = float((memory_plan or {}).get("memory_budget_mb") or 0)
        peak = float((memory_plan or {}).get("peak_max_mb") or 0)
        if budget > 0 and peak > 0:
            return max(1, int(budget // (2 * peak)))
    except (TypeError, ValueError):
        pass
    return 1


def _run_pipeline_chunks(wd: Path, table, timeout, chunk_size: int) -> dict:
    """Run pipeline.py in chunks of chunk_size file_ids at a time.

    Each chunk = a fresh subprocess with EASYBCI_FILE_IDS=<comma-separated>
    in its env. pipeline.py filters inputs by this whitelist. Between chunks
    all working memory is released (subprocess exits). A chunk's failure
    (retcode != 0, OOM, timeout) does NOT abort the batch — the next chunk
    still starts. Final ok/failure is decided by counting successful
    pipeline_status__*.json sidecars vs the routing table size.

    Returns:
        {"ok": bool, "chunks": [...], "n_success": int, "n_failed": int,
         "n_pending": int, "first_failure": <dict or None>}
    """
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script

    pending = _pending_file_ids(wd, table)
    if not pending:
        return {"ok": True, "chunks": [],
                "n_success": len(getattr(table, "inputs", []) or []),
                "n_failed": 0, "n_pending": 0, "first_failure": None}

    step = max(1, chunk_size)
    chunks: list[dict] = []
    first_failure: Optional[dict] = None
    total_chunks = (len(pending) + step - 1) // step
    for i in range(0, len(pending), step):
        chunk_ids = pending[i:i + step]
        env_extra = {"EASYBCI_FILE_IDS": ",".join(chunk_ids)}
        res = run_script(
            work_dir=str(wd), stage="pipeline", input_path=None,
            timeout=timeout, env_extra=env_extra,
        )
        entry = {
            "chunk_index": i // step,
            "file_ids": chunk_ids,
            "ok": bool(res.get("ok")),
            "retcode": res.get("retcode"),
            "stderr_path": res.get("stderr_path"),
        }
        if not res.get("ok") and first_failure is None:
            first_failure = {
                "chunk_index": entry["chunk_index"],
                "file_ids": chunk_ids,
                "retcode": res.get("retcode"),
                "traceback": res.get("traceback"),
                "stderr_tail": res.get("stderr_tail"),
                "stderr_path": res.get("stderr_path"),
                "archived_to": res.get("archived_to"),
            }
        chunks.append(entry)
        logger.info(
            "batch pipeline chunk %d/%d: file_ids=%s ok=%s",
            entry["chunk_index"] + 1, total_chunks,
            ",".join(chunk_ids), entry["ok"],
        )

    n_total = len(getattr(table, "inputs", []) or [])
    n_success = 0
    for e in getattr(table, "inputs", []) or []:
        fid = getattr(e, "file_id", None) or ""
        sidecar = wd / "middle_process" / f"pipeline_status__{fid}.json"
        if not sidecar.is_file():
            continue
        try:
            if json.loads(sidecar.read_text(encoding="utf-8")).get("success"):
                n_success += 1
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "ok": n_success == n_total,
        "chunks": chunks,
        "n_success": n_success,
        "n_failed": n_total - n_success,
        "n_pending": max(0, n_total - n_success
                         - sum(1 for c in chunks if not c["ok"])),
        "first_failure": first_failure,
    }


def _finalize_repo(wd: Path, steps, modality, analysis_goal, paradigm, table,
                   epoch_window=None) -> None:
    """Re-run build_mini_repo after execution to consolidate intermediates +
    refresh README/record now that outputs exist."""
    try:
        from easybci_lib.tools.neural_processing.export.repo_builder import build_mini_repo
        build_mini_repo(
            output_dir=str(wd), steps=list(steps),
            data_info=_data_info_from_table(table),
            pipeline_record={"analysis_goal": analysis_goal, "batch": True},
            input_path=table.inputs[0].data_path if (table and table.inputs) else "",
            modality=modality, paradigm=paradigm, analysis_goal=analysis_goal,
            status="ok", force=True, epoch_window=epoch_window,
        )
    except Exception as exc:  # non-fatal — outputs already on disk
        logger.warning("batch finalize build_mini_repo failed: %s", exc)


def _contract_check(wd: Path, analysis_goal: str) -> dict:
    """Run both layout verifiers; return a structured result (never raises)."""
    from easybci_lib.tools.neural_processing.export.contract_check import (
        validate_mini_repo, verify_layout_strict_multi,
    )
    out: dict[str, Any] = {"ok": True, "violations": []}
    basic = validate_mini_repo(str(wd))
    if not basic.get("ok"):
        out["ok"] = False
        out["missing"] = basic.get("missing")
    try:
        verify_layout_strict_multi(str(wd), analysis_goal=analysis_goal)
    except Exception as exc:
        out["ok"] = False
        out["violations"].append(str(exc))
    return out
