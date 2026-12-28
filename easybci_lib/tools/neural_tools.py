"""BCI/Neural data processing tools — self-registering into the easybci tool registry.

Provides 11 tools for inspecting, preprocessing, segmenting, and exporting
neural data (EEG, sEEG, ECoG, MEG, Spike). All handlers lazy-import from
``tools.neural_processing`` so this module is importable even without MNE
installed (the check_fn gates availability).

Primary tools:
    inspect_data, preprocess_neural, quality_check, segment_data,
    save_processed, plan_pipeline, list_data, export_repo, bin_spikes,
    batch_process, research_preprocessing

Backward-compatible aliases:
    inspect_neural → inspect_data
    suggest_pipeline → plan_pipeline
    propose_pipeline → plan_pipeline
    confirm_output_format → save_processed
    generate_code → export_repo
"""

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from easybci_agent.source_data_guard import (
    check_output_path,
    register_source_path,
    unread_docs as _unread_docs,
)
from easybci_lib.tools.neural_processing.codegen.generator import (
    _enforce_clean_output as _clean_output,
    cleanup_was_appended as _cleanup_was_appended,
    inserted_step_reason as _inserted_step_reason,
)
from easybci_lib.tools.neural_processing.codegen.io_bundle import bundle_io_loaders
from easybci_lib.tools.neural_processing.export.layout_spec import (
    code_dir as _layout_code_dir,
    is_middle_process_state as _is_mp_state,
    rel_code as _layout_rel_code,
)
from easybci_lib.tools.neural_processing.io.inspection_report import load_report_for_codegen
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
    OPERATOR_RENAMES as _OPERATOR_RENAMES,
    check_runnable as _check_runnable,
    non_runnable_envelope as _non_runnable_envelope,
    runnable_operators as _runnable_operators,
    step_to_string as _step_to_string,
)
from easybci_lib.tools.neural_processing.progress.context import (
    end_stage_if_active,
    start_stage_if_active,
)
from easybci_lib.tools.neural_processing.return_budget import cap_return
from easybci_lib.tools.registry import registry

try:
    from easybci_lib.constants import get_easybci_home as _get_easybci_home  # type: ignore
    from easybci_lib.tools.neural_processing.research.citation_banner import (
        build_banner as _build_citation_banner,
        latest_flagged_citation_ids as _latest_flagged_citation_ids,
    )
except Exception:  # noqa: BLE001
    _get_easybci_home = None  # type: ignore[assignment]
    _build_citation_banner = None  # type: ignore[assignment]
    _latest_flagged_citation_ids = None  # type: ignore[assignment]

# Top-level binding so tests can mock.patch via
# ``easybci_lib.tools.neural_tools.diagnose_active_provider``. Falls back to
# None if the agent package isn't importable in light-install environments;
# call sites guard with an explicit None check.
try:
    from easybci_agent.web_search_registry import (
        diagnose_active_provider,  # noqa: F401
        extract_with_failover,
        failover_providers,
        search_with_failover,
    )
except Exception:  # noqa: BLE001
    diagnose_active_provider = None  # type: ignore[assignment]
    extract_with_failover = None  # type: ignore[assignment]
    failover_providers = None  # type: ignore[assignment]
    search_with_failover = None  # type: ignore[assignment]

try:
    from easybci_lib.tools.neural_processing.quality.trial_reject import (
        summarize_work_dir as _summarize_trial_rejection,
    )
    from easybci_lib.tools.neural_processing.quality.session_consistency import (
        summarize_work_dir as _summarize_session_consistency,
    )
except Exception:  # noqa: BLE001
    _summarize_trial_rejection = None  # type: ignore[assignment]
    _summarize_session_consistency = None  # type: ignore[assignment]

try:
    from easybci_lib.tools.neural_processing.quality.time_separability import (
        summarize_work_dir as _summarize_time_separability,
    )
except Exception:  # noqa: BLE001
    _summarize_time_separability = None  # type: ignore[assignment]

try:
    from easybci_lib.tools.neural_processing.quality.data_rank import (
        summarize_work_dir as _summarize_data_rank,
    )
except Exception:  # noqa: BLE001
    _summarize_data_rank = None  # type: ignore[assignment]

try:
    from easybci_lib.tools.neural_processing.quality.trial_reject import (
        confirmed_trial_labels,
        normalize_epoch_window as _normalize_epoch_window,
        normalize_trial_labels,
    )
except Exception:  # noqa: BLE001
    def confirmed_trial_labels(work_dir):  # type: ignore[misc]
        return None

    def normalize_trial_labels(value):  # type: ignore[misc]
        return None

    def _normalize_epoch_window(value):  # type: ignore[misc]
        try:
            a, b = float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        return [a, b] if b > a else None

try:
    from easybci_lib.tools.neural_processing.io.dataset_survey import (
        register_survey_docs as _register_survey_docs,
        survey_dataset_dir as _survey_dataset_dir,
        survey_next_action as _survey_next_action,
    )
except Exception:  # noqa: BLE001
    _survey_dataset_dir = None  # type: ignore[assignment]

try:
    from easybci_lib.tools.neural_processing.preprocess.epoch_window_policy import (
        NOT_APPLICABLE as _WINDOW_NOT_APPLICABLE,
        decide_epoch_window as _decide_epoch_window,
        render_reasoning_sections as _render_window_sections,
        trial_events_present as _trial_events_present,
    )
except Exception:  # noqa: BLE001
    _decide_epoch_window = None  # type: ignore[assignment]
try:
    from easybci_lib.tools.neural_processing.decoder import contract as _decoder_contract
    from easybci_lib.tools.neural_processing.decoder import profile as _decoder_profile
    from easybci_lib.tools.neural_processing.decoder.render import (
        render_algorithm_section as _render_algorithm_section,
    )
    from easybci_lib.tools.neural_processing.preprocess.deliverables import (
        ALGORITHM_CONTRACT_REASON as _ALGORITHM_CONTRACT_REASON,
        require_ai_ready_for_algorithm as _require_ai_ready_for_algorithm,
    )
    from easybci_lib.tools.neural_processing.output.format_policy import is_invasive as _is_invasive
    from easybci_lib.tools.neural_processing.preprocess.amplitude_units import (
        normalize_unit as _normalize_unit,
    )
except Exception:  # noqa: BLE001
    _decoder_profile = None  # type: ignore[assignment]
try:
    from easybci_lib.tools.neural_processing.decoder.search import defaults as _search_defaults
except Exception:  # noqa: BLE001 — the search is optional; plans work without it
    _search_defaults = None  # type: ignore[assignment]
try:
    from easybci_lib.tools.neural_processing.decoder.validation_bundle import (
        write_validation_bundle as _write_validation_bundle,
    )
except Exception:  # noqa: BLE001 — see _search_defaults
    _write_validation_bundle = None  # type: ignore[assignment]
try:
    from easybci_lib.tools.neural_processing.preprocess.ocular_policy import (
        assess_ocular_multi as _assess_ocular_multi,
        render_reasoning_section as _render_ocular_section,
    )
except Exception:  # noqa: BLE001
    _assess_ocular_multi = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _trial_rejection_block(work_dir) -> Optional[dict]:
    """Tool-return block summarising pipeline.py's trial decisions (fail-open)."""
    if _summarize_trial_rejection is None or not work_dir:
        return None
    try:
        return _summarize_trial_rejection(work_dir)
    except Exception as exc:  # noqa: BLE001
        logger.debug("trial_rejection summary skipped: %s", exc)
        return None


def _qc_quality_blocks(work_dir) -> dict:
    """trial_rejection + session_consistency blocks for QC tool returns."""
    out = {}
    tr = _trial_rejection_block(work_dir)
    if tr:
        out["trial_rejection"] = tr
    sc = _session_consistency_block(work_dir)
    if sc:
        out["session_consistency"] = sc
    if _summarize_time_separability is not None and work_dir:
        try:
            ts = _summarize_time_separability(work_dir)
        except Exception as exc:  # noqa: BLE001
            logger.debug("time_separability summary skipped: %s", exc)
            ts = None
        if ts:
            out["time_separability"] = ts
    dr = _data_rank_block(work_dir)
    if dr:
        out["data_rank"] = dr
    return out


def _data_rank_block(work_dir) -> Optional[dict]:
    """Tool-return block with the effective data rank pipeline.py recorded (fail-open)."""
    if _summarize_data_rank is None or not work_dir:
        return None
    try:
        return _summarize_data_rank(work_dir)
    except Exception as exc:  # noqa: BLE001
        logger.debug("data_rank summary skipped: %s", exc)
        return None


def _qc_extra_hint(blocks: dict) -> str:
    """Presentation instructions for the quality blocks (empty when none)."""
    parts = []
    tr = blocks.get("trial_rejection")
    if tr:
        parts.append(
            " Also present trial_rejection: kept/rejected trials per session and "
            "the reasons" + (" — and its warnings" if tr.get("warnings") else "") + "."
        )
    sc = blocks.get("session_consistency")
    if sc and sc.get("status") in ("PASS", "WARN"):
        parts.append(
            " Present session_consistency (status " + str(sc.get("status")) + ")"
            + (": " + sc["hint"] if sc.get("hint") else ".")
        )
    ts = blocks.get("time_separability")
    if ts and ts.get("status") in ("WARN", "INFO"):
        parts.append(" Present time_separability (status " + str(ts.get("status")) + ")"
                     + (": " + ts["hint"] if ts.get("hint") else "."))
    dr = blocks.get("data_rank")
    if dr and dr.get("must_present"):
        parts.append(" Present data_rank (effective rank {} of the channels): {}".format(
            dr.get("rank_min"), dr.get("hint") or ""))
    return "".join(parts)


def _session_consistency_block(work_dir) -> Optional[dict]:
    """Tool-return block summarising qc.py's cross-session check (fail-open)."""
    if _summarize_session_consistency is None or not work_dir:
        return None
    try:
        return _summarize_session_consistency(work_dir)
    except Exception as exc:  # noqa: BLE001
        logger.debug("session_consistency summary skipped: %s", exc)
        return None


def _attach_dataset_context(result: dict, data_path: str, *, then: str,
                            work_dir: Optional[str] = None) -> None:
    """Attach the dataset survey (docs / timing metadata / derived files) and
    steer next_action to the docs first. Fail-open."""
    if _survey_dataset_dir is None or not data_path or not isinstance(result, dict):
        return
    try:
        ctx = _survey_dataset_dir(data_path)
        _register_survey_docs(ctx)
        result["dataset_context"] = ctx
        na = _survey_next_action(ctx, then=then)
        if na is not None:
            prev = result.get("next_action")
            if isinstance(prev, dict) and prev.get("must_present"):
                # A blocking step (e.g. register_io_loader) stays first; the
                # docs ride along since they often describe the file layout.
                if na["next_tool"] == "read_file":
                    prev["dataset_docs"] = na["paths"]
                prev["hint"] = (str(prev.get("hint") or "") + " " + na["hint"]).strip()
            elif na["next_tool"] == "read_file":
                result["next_action"] = na
            elif isinstance(prev, dict):
                prev["hint"] = (str(prev.get("hint") or "") + " " + na["hint"]).strip()
                prev["dataset_info_case"] = na["case"]
            elif isinstance(prev, str) and prev:
                result["next_action"] = prev + " " + na["hint"]
            else:
                result["next_action"] = na
        if work_dir:
            mp = Path(work_dir) / "middle_process"
            mp.mkdir(parents=True, exist_ok=True)
            (mp / "dataset_survey.json").write_text(
                json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.debug("dataset survey skipped: %s", exc)

# ---------------------------------------------------------------------------
# Session-level data cache — avoids redundant load_neural() calls within a
# single preprocessing session. Each tool that loads data checks here first.
# Bounded to 1 file (raw + processed) to prevent memory accumulation.
# When a new file enters, the old file's data is evicted.
# ---------------------------------------------------------------------------

_data_cache: dict = {}
_cache_current_file: str = ""

# ---------------------------------------------------------------------------
# Pending QC payload cache — preprocess_neural runs the pipeline in-memory
# but defers writing figures + QC report to disk until quality_check is
# called. This dict holds (data_path, modality) -> payload so quality_check
# can pop the latest run and finalize ``preprocessed_output/{figures, QC_out}``
# from it. Process-local; lost on Gateway restart, which matches existing
# session semantics.
# ---------------------------------------------------------------------------

_PENDING_QC_PAYLOADS: dict = {}


# Session-level fallback for `_require_inspection_report`: when `suggest_pipeline`
# / `propose_pipeline` / `generate_code` are called WITHOUT a work_dir
# argument, fall back to whatever work_dir the last `deep_inspect` was given.
# The agent occasionally drops work_dir from the args between turns; this
# keeps the gate from failing with a confusing "auto-discovery failed" error
# when middle_process/inspection_report.json is sitting right there on disk.
_LAST_DEEP_INSPECT_WORK_DIR: str | None = None

# Signal: set after proposal confirmation, consumed by the agent loop
# to trigger a silent context prune of Phase 1 tool results.
_PHASE1_COMPACT_REQUESTED: bool = False


def consume_phase1_compact_signal() -> bool:
    """Check and reset the Phase 1 compact signal. Called by the agent loop."""
    global _PHASE1_COMPACT_REQUESTED
    if _PHASE1_COMPACT_REQUESTED:
        _PHASE1_COMPACT_REQUESTED = False
        return True
    return False


def _resolve_timeout(raw) -> int | None:
    """LLM-opt-in wall-clock cap for run_script; None/0/absent → unlimited.

    Aligns with the gateway's ``EASYBCI_AGENT_TIMEOUT=0`` default: BCI
    preprocessing must not be hard-killed by a wall-clock, only by inactivity
    (or by an explicit override the LLM passes). See ``EASYBCI_SCRIPT_TIMEOUT_MAX``
    in ``script_runner.run_script`` for the environment-wide ceiling.
    """
    if raw in (None, "", 0, "0"):
        return None
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _register_last_work_dir(work_dir: str | None) -> None:
    """Stash work_dir from deep_inspect for later auto-discovery fallback."""
    global _LAST_DEEP_INSPECT_WORK_DIR
    if work_dir:
        _LAST_DEEP_INSPECT_WORK_DIR = str(work_dir)


def _get_last_work_dir() -> str | None:
    return _LAST_DEEP_INSPECT_WORK_DIR


def _stash_qc_payload(data_path: str, modality: str, payload: dict) -> None:
    """Stash a QC payload for later quality_check() to finalize."""
    _PENDING_QC_PAYLOADS[(os.path.realpath(data_path), modality)] = payload


def _pop_qc_payload(data_path: str, modality: str):
    """Pop the latest QC payload for (data_path, modality), or None."""
    return _PENDING_QC_PAYLOADS.pop(
        (os.path.realpath(data_path), modality), None
    )


def _drain_qc_payloads_for(work_dir: str) -> list:
    """Pop and return every pending QC payload whose work_dir matches.

    Safety net for the case where the agent jumps from preprocess_neural
    straight to export_repo without calling quality_check — without this
    drain, figures + per-session QC reports would stay in memory until
    process exit and never land on disk.
    """
    if not work_dir:
        return []
    try:
        target = os.path.realpath(work_dir)
    except Exception:
        return []
    matches = []
    for key in list(_PENDING_QC_PAYLOADS.keys()):
        payload = _PENDING_QC_PAYLOADS.get(key)
        if not isinstance(payload, dict):
            continue
        try:
            payload_wd = os.path.realpath(payload.get("work_dir", ""))
        except Exception:
            continue
        if payload_wd == target:
            matches.append(_PENDING_QC_PAYLOADS.pop(key))
    return matches


def _peek_qc_payload_for(work_dir: str):
    """Return the first pending QC payload whose work_dir matches, without popping.

    Used by _handle_export_repo to backfill input_path / data_info before calling
    build_mini_repo. The actual pop happens after the build via _drain_qc_payloads_for.
    """
    if not work_dir:
        return None
    try:
        target = os.path.realpath(work_dir)
    except Exception:
        return None
    for payload in _PENDING_QC_PAYLOADS.values():
        if not isinstance(payload, dict):
            continue
        try:
            payload_wd = os.path.realpath(payload.get("work_dir", ""))
        except Exception:
            continue
        if payload_wd == target:
            return payload
    return None


# ---------------------------------------------------------------------------
# Two-phase pipeline helpers — shared across Phase 1 gating
# (_require_inspection_report) and Phase 2 AutoFixer attempt-cap state
# (_bump_autofix_attempts / _clear_autofix_stage).
# ---------------------------------------------------------------------------

MAX_AUTOFIX_ATTEMPTS = 10


def _resolve_work_dir_from_args(args: dict) -> Path | None:
    """Best-effort recovery of <work_dir> from any of the path-like args a
    propose / plan / generate call may carry. Returns None when nothing is
    usable. Mirrors the work_dir resolution logic in ``_handle_propose_pipeline``.
    """
    for key in ("work_dir", "output_path", "output_dir"):
        raw = args.get(key)
        if not raw:
            continue
        p = Path(raw)
        # output_path can be a file inside work_dir/results/, a file inside
        # work_dir/, or work_dir itself. Replicate the propose-side heuristic.
        try:
            is_dir = p.is_dir()
        except OSError:
            is_dir = False
        treat_as_dir = (
            is_dir
            or not p.suffix
            or p.name.endswith("_preprocess_work_dir")
        )
        if treat_as_dir:
            return p
        if p.parent.name == "results":
            return p.parent.parent
        return p.parent
    return None


def _read_memory_footprint_from_workdir(
    work_dir: Path,
    analysis_goal: Optional[str],
    current_sfreq_hz: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Read middle_process/batch_memory_plan.json and build an advisory.

    Fail-open: missing file / malformed JSON / missing keys -> None (no
    advisory, tool return proceeds as usual). See
    ``preprocess/memory_advisory.build_memory_footprint`` for the schema
    of the returned dict.
    """
    from easybci_lib.tools.neural_processing.preprocess.memory_advisory import (
        build_memory_footprint,
    )
    plan_path = work_dir / "middle_process" / "batch_memory_plan.json"
    if not plan_path.is_file():
        return None
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return build_memory_footprint(
        peak_native_mb=plan.get("peak_native_max_mb") or plan.get("peak_max_mb"),
        memory_budget_mb=plan.get("memory_budget_mb"),
        analysis_goal=analysis_goal,
        current_sfreq_hz=current_sfreq_hz,
    )


def _attach_memory_footprint(result: dict, args: dict) -> None:
    """Merge a memory_footprint advisory into ``result`` when peak > budget.

    Reads work_dir + sfreq + goal off ``args`` best-effort and attaches:
      - ``result['memory_footprint']`` (structured dict, protected key)
      - ``result['proposal_hint']`` (appended recommendation line so it
        survives cap_return compression as protected content)

    Fail-open: any error -> no advisory, ``result`` unchanged.
    """
    try:
        wd = _resolve_work_dir_from_args(args)
        if wd is None or not wd.is_dir():
            return
        # sfreq: prefer fingerprint.frequency_hz (canonical name used across
        # tool boundaries), fall back to inspection_report keys, then None.
        fp = args.get("fingerprint") or {}
        sfreq = None
        if isinstance(fp, dict):
            sfreq = fp.get("frequency_hz") or fp.get("sampling_freq_hz")
        if sfreq is None:
            insp = args.get("inspection_report") or {}
            if isinstance(insp, dict):
                sfreq = insp.get("sampling_freq_hz") or insp.get("frequency_hz")
        goal = args.get("analysis_goal")
        adv = _read_memory_footprint_from_workdir(
            wd, goal, float(sfreq) if sfreq else None,
        )
    except Exception:
        return
    if not adv:
        return
    result["memory_footprint"] = adv
    hint_line = adv.get("recommendation") or ""
    if not hint_line:
        return
    existing = result.get("proposal_hint")
    if existing:
        result["proposal_hint"] = f"{existing}\n\n{hint_line}"
    else:
        result["proposal_hint"] = hint_line


def _pipeline_has_produced_output(work_dir: Path) -> bool:
    """True if the pipeline stage already produced NWB output files."""
    out = work_dir / "preprocessed_output" / "preprocessed"
    if not out.is_dir():
        return False
    return any(out.rglob("*.nwb"))


def _maybe_archive_prior_run(args: dict, kw: dict, *, phase: str) -> Path | None:
    """Best-effort: if work_dir resolved from args already contains a finalized
    (``plan/pipeline_record.json status=="ok"``) run, rename it to ``_runN`` so
    a fresh preprocessing request starts in a clean directory.

    Returns the archived path, or None when nothing was renamed. Callers that
    go on to READ the work_dir must act on that: everything the old run left
    behind — inspection_report.json included — moved with it, so it no longer
    describes the new request.

    A work_dir with ``middle_process/proposal.confirmed`` is never archived:
    that marker means Phase 1 is closed and the run is being continued
    (generate_code → preprocess → export), which archiving would destroy.

    Idempotent within a session — only the first handler entry in a given turn
    actually archives; subsequent calls on the same (session_id, work_dir) are
    no-ops. See ``maybe_archive_completed_work_dir`` in finalize.py.
    """
    try:
        from easybci_lib.tools.neural_processing.export.finalize import (
            maybe_archive_completed_work_dir,
        )
        wd = _resolve_work_dir_from_args(args)
        if wd is None:
            return None
        if (wd / "middle_process" / "proposal.confirmed").is_file():
            return None
        # Don't archive if autofix is mid-flight on any stage — the run is
        # being actively debugged; archiving would destroy working artifacts.
        afs = _read_autofix_state(str(wd))
        if any(isinstance(r, dict) and int(r.get("attempts", 0)) > 0
               for r in afs.values()):
            return None
        sid = (kw.get("session_id") or args.get("_session_id") or "").strip() or None
        archived = maybe_archive_completed_work_dir(wd, sid)
        if archived is not None:
            logger.info(
                "%s: archived previous finalized run %s → %s", phase, wd, archived
            )
        return archived
    except Exception as exc:  # noqa: BLE001
        logger.debug("%s: archive check failed (continuing): %s", phase, exc)
        return None


def _reject_if_already_confirmed(work_dir, tool_name: str) -> dict | None:
    """Symmetric Phase-1 gate: refuse plan/propose/suggest when Phase 1 has
    already closed.

    Mirrors the marker check in ``_do_handle_generate_code``: once
    ``middle_process/proposal.confirmed`` exists, calling plan/propose/
    suggest again is a state-machine violation that used to trigger a
    resume-time loop (the propose handler unlinked the marker, forcing
    another user confirmation). Returns an error dict ready for
    ``json.dumps``, or None if the call is allowed to proceed.

    A per-work_dir counter (``autofix_state.plan_after_confirm``) bounds a
    runaway LLM that ignores the fix_hint — once it hits
    ``MAX_AUTOFIX_ATTEMPTS``, the returned payload carries
    ``recovery_exhausted=True`` so upstream can escalate.
    """
    if work_dir is None:
        return None
    marker = Path(str(work_dir)) / "middle_process" / "proposal.confirmed"
    if not marker.is_file():
        return None
    from easybci_agent.i18n import t
    payload = {
        "success": False,
        "error": t("plan.reject_after_confirmed_error"),
        "fix_hint": t("plan.reject_after_confirmed_fix_hint"),
        "rejected_tool": tool_name,
        "work_dir": str(work_dir),
    }
    try:
        rec = _bump_autofix_attempts(work_dir=str(work_dir),
                                     stage="plan_after_confirm")
        attempts = int(rec.get("attempts", 0))
        payload["attempts_after_confirm"] = attempts
        if attempts >= MAX_AUTOFIX_ATTEMPTS:
            payload["recovery_exhausted"] = True
    except Exception:
        pass
    return payload


def _require_inspection_report(args: dict) -> dict | None:
    """Phase 1 gate: returns None on success or an error payload on failure.

    Resolution order, since proposal.confirmed / inspection_report.json on
    disk are the ground truth (the LLM-supplied path arg is just a hint):

      1. ``args['inspection_report_path']`` set + file exists → use it.
      2. Fall back to ``<work_dir>/middle_process/inspection_report.json``
         derived from work_dir/output_path/output_dir. Inject the discovered
         path back into ``args`` so downstream code sees it.
      3. Last-resort fallback to the work_dir registered by the most recent
         ``deep_inspect`` call this session — covers the case where the agent
         forgot to forward work_dir between turns but inspection_report
         clearly exists on disk.
      4. Otherwise return the error payload.

    Mutating ``args`` (step 2/3) is intentional — the caller passes its own
    kwargs dict, and the discovered path needs to flow into subsequent gates
    (e.g. ``_do_handle_generate_code`` re-reads ``args['inspection_report_path']``
    later in the call). Without injection the gate would pass here but the
    second use would still see the empty arg.
    """
    p = args.get("inspection_report_path")
    if p and Path(p).is_file():
        return None

    wd = _resolve_work_dir_from_args(args)
    if wd is not None:
        candidate = wd / "middle_process" / "inspection_report.json"
        if candidate.is_file():
            args["inspection_report_path"] = str(candidate)
            # Backfill work_dir so downstream tools that read it directly
            # (e.g. _handle_propose_pipeline) get the recovered path too.
            args.setdefault("work_dir", str(wd))
            return None

    # Session-level fallback — agent forgot to pass any path arg, but
    # deep_inspect already established a work_dir earlier this session.
    last_wd = _get_last_work_dir()
    if last_wd:
        candidate = Path(last_wd) / "middle_process" / "inspection_report.json"
        if candidate.is_file():
            args["inspection_report_path"] = str(candidate)
            args.setdefault("work_dir", str(last_wd))
            logger.info(
                "inspection_report auto-discovered via session-level "
                "last_work_dir=%s",
                last_wd,
            )
            return None

    if not p:
        return {
            "success": False,
            "error": (
                "inspection_report_path is required, and "
                "<work_dir>/middle_process/inspection_report.json was not "
                "found via work_dir / output_path / output_dir args either. "
                "Run deep_inspect first (SKILL.md Phase 1 Step 3) and pass "
                "the returned report_path, OR pass work_dir so it can be "
                "auto-discovered."
            ),
            "fix_hint": (
                "deep_inspect(data_path=<...>, work_dir=<work_dir>) → use "
                "the returned 'report_path' as inspection_report_path."
            ),
        }
    return {
        "success": False,
        "error": f"inspection_report_path does not exist: {p}",
        "fix_hint": (
            "Re-run deep_inspect; the path is created at "
            "<work_dir>/middle_process/inspection_report.json."
            ),
        }
    return None


def _autofix_state_path(work_dir: str) -> Path:
    return Path(work_dir) / "middle_process" / "autofix_state.json"


def _read_autofix_state(work_dir: str) -> dict:
    p = _autofix_state_path(work_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _bump_autofix_attempts(*, work_dir: str, stage: str) -> dict:
    """Increment failure counter for a Phase 2 stage; returns stage record."""
    state = _read_autofix_state(work_dir)
    rec = state.get(stage) or {}
    rec["attempts"] = int(rec.get("attempts", 0)) + 1
    state[stage] = rec
    p = _autofix_state_path(work_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return rec


def _clear_autofix_stage(work_dir: str, stage: str) -> None:
    """Clear a stage's slot on success. Other stages preserved."""
    state = _read_autofix_state(work_dir)
    if state.pop(stage, None) is not None:
        _autofix_state_path(work_dir).write_text(
            json.dumps(state, indent=2), encoding="utf-8",
        )


def _recovery_exhausted_payload(*, stage: str, attempts: int, last: dict) -> dict:
    return {
        "success": False,
        "fatal": True,
        "recovery_exhausted": True,
        "stage": stage,
        "attempts": attempts,
        "last_traceback": last.get("traceback"),
        "stdout_tail": last.get("stdout_tail", ""),
        "stderr_tail": last.get("stderr_tail", ""),
        "fix_hint": (
            "AutoFixer exhausted its attempt budget. Do NOT call write_file "
            "again and do NOT re-plan — the pipeline is linear with no path back "
            "to Phase 1. Surface this failure to the user along with the "
            "inspection_report summary + the last traceback, then STOP. The user "
            "may start a fresh preprocessing request if they want to retry."
        ),
    }


def _write_qc_artifacts(payload: dict) -> dict:
    """Materialize figures + QC report from a stashed preprocess payload.

    Extracted from _handle_quality_check so _handle_export_repo can call the
    same path as a safety net. Never raises — failures are logged.
    Returns a summary dict (figures_dir, figure list, qc_report_dir, ...).
    """
    summary: dict = {}
    if not isinstance(payload, dict):
        return summary
    try:
        from easybci_lib.tools.neural_processing.quality.compare_viz import (
            generate_comparison_figures,
        )
        from easybci_lib.tools.neural_processing.quality.visualize import (
            generate_qc_figures as _gen_qc_figs,
        )
        from easybci_lib.tools.neural_processing.quality.qc_report_writer import (
            write_session_qc_report,
        )
        import base64 as _b64

        work_dir = payload["work_dir"]
        session_id = payload["session_id"]
        subject_id = payload["subject_id"]
        # Identity from inspection_report is authoritative when present —
        # the stale payload subject_id from a previous file would otherwise
        # land figures in the wrong sub-X/ses-Y/ directory.
        try:
            _ir_path = Path(work_dir) / "middle_process" / "inspection_report.json"
            if _ir_path.is_file():
                _ir = json.loads(_ir_path.read_text(encoding="utf-8"))
                _ident = (_ir or {}).get("identity") or {}
                _ir_sub = _ident.get("subject_id")
                _ir_ses = _ident.get("session_id")
                if _ir_sub:
                    subject_id = _ir_sub
                if _ir_ses:
                    session_id = (
                        _ir_ses if str(_ir_ses).startswith("ses-")
                        else f"ses-{_ir_ses}"
                    )
        except (OSError, json.JSONDecodeError) as _ident_exc:
            logger.debug("identity read failed in _write_qc_artifacts: %s", _ident_exc)
        input_stem = Path(payload["data_path"]).stem
        before_snippet = payload["before_snippet"]
        after_data = payload["after_data"]
        freq_before = payload["freq"]
        freq_after = payload["out_freq"]
        channels_before = payload["channels"]
        channels_after = payload["out_channels"]
        steps = payload["steps"]

        fig_dir = (
            Path(work_dir) / "preprocessed_output" / "figures"
            / f"sub-{subject_id}" / session_id
        )
        fig_dir.mkdir(parents=True, exist_ok=True)

        # Single contract for every figure helper: build one FinalDataView
        # snapshot with classifier-based safety net (multi-modal). After this
        # point, no figure code can mistakenly use raw arrays / channels.
        from easybci_lib.tools.neural_processing.quality.final_view import FinalDataView

        modality = payload.get("modality", "unknown")
        after_2d = after_data if after_data.ndim >= 2 else after_data.reshape(1, -1)
        try:
            view = FinalDataView.from_pipeline_result(
                after_data=after_2d, channels=channels_after,
                frequency=freq_after, modality=modality,
                enforce_data_only=True,
            )
        except ValueError as exc:
            logger.warning(
                "FinalDataView construction failed (%s); falling back to "
                "unfiltered view", exc,
            )
            view = FinalDataView(
                data=after_2d, channels=tuple(channels_after),
                frequency=freq_after, modality=modality,
            )

        comp_figs = generate_comparison_figures(
            before_data=before_snippet, before_freq=freq_before,
            channels_before=channels_before, after_view=view,
            steps=steps, subject_id=input_stem,
        )
        for name, png_bytes in comp_figs.items():
            (fig_dir / name).write_bytes(png_bytes)

        try:
            qc_fig_b64 = _gen_qc_figs(
                view, max_channels_display=min(view.data.shape[0], 32),
            )
            for fig_type, b64_str in qc_fig_b64.items():
                png_bytes = _b64.b64decode(b64_str)
                (fig_dir / f"{input_stem}_{fig_type}.png").write_bytes(png_bytes)
        except Exception as e_figs:
            logger.debug("Additional QC figures failed: %s", e_figs)

        try:
            from easybci_lib.tools.neural_processing.quality.paradigm_viz import (
                generate_paradigm_figures,
            )
            para_written = generate_paradigm_figures(
                view, fig_dir=str(fig_dir), stem=input_stem,
            )
            if para_written:
                summary["paradigm_figures"] = para_written
        except Exception as e_para:
            logger.debug("Paradigm figures failed: %s", e_para)

        summary["comparison_figures_dir"] = str(fig_dir)
        summary["comparison_figures"] = list(comp_figs.keys())

        try:
            qc_out_dir = (
                Path(work_dir) / "preprocessed_output" / "QC_out"
                / f"sub-{subject_id}" / session_id
            )
            qc_out_dir.mkdir(parents=True, exist_ok=True)
            write_session_qc_report(
                output_dir=str(qc_out_dir),
                session_id=session_id,
                subject_id=subject_id,
                data_path=payload["data_path"],
                steps=steps,
                frequency_before=freq_before,
                frequency_after=freq_after,
                channels_before=channels_before,
                channels_after=channels_after,
                qc_metrics=payload.get("qc_metrics"),
                qc_feedback=payload.get("qc_feedback"),
                step_states=payload.get("step_states"),
                data_shape_before=(
                    list(before_snippet.shape)
                    if hasattr(before_snippet, "shape") else None
                ),
                data_shape_after=list(after_data.shape),
            )
            summary["qc_report_dir"] = str(qc_out_dir)
        except Exception as e_qc:
            logger.warning("QC report write failed: %s", e_qc)
    except Exception as exc:
        logger.warning("Could not finalize QC artifacts: %s", exc)
    return summary


def _cache_key(filepath: str, modality: str = "auto", processed: bool = False) -> str:
    """Build a cache key from filepath + modality + processing state."""
    tag = "processed" if processed else "raw"
    return f"{os.path.realpath(filepath)}::{modality}::{tag}"


def _cache_evict_if_new_file(filepath: str) -> None:
    """Evict cache if a different file is being accessed (LRU-1 policy)."""
    global _cache_current_file
    real = os.path.realpath(filepath)
    if _cache_current_file and _cache_current_file != real:
        _data_cache.clear()
    _cache_current_file = real


def _cache_get(filepath: str, modality: str = "auto", processed: bool = False):
    """Retrieve cached data dict, or None if not cached."""
    key = _cache_key(filepath, modality, processed)
    return _data_cache.get(key)


def _cache_put(filepath: str, data_dict: dict, modality: str = "auto", processed: bool = False):
    """Store a data dict in the session cache."""
    _cache_evict_if_new_file(filepath)
    key = _cache_key(filepath, modality, processed)
    _data_cache[key] = data_dict


def _cache_get_processed(filepath: str, modality: str = "auto"):
    """Get processed data for a source file, regardless of exact modality."""
    result = _cache_get(filepath, modality, processed=True)
    if result:
        return result
    real = os.path.realpath(filepath)
    for key, val in _data_cache.items():
        if key.startswith(real + "::") and key.endswith("::processed"):
            return val
    return None


def _load_cached(filepath: str, modality: str = "auto", **kwargs):
    """Load neural data with caching — avoids re-reading the same file."""
    from easybci_lib.tools.neural_processing.io.loader import load_neural

    cached = _cache_get(filepath, modality)
    if cached is not None:
        logger.debug("Cache hit for %s (modality=%s)", filepath, modality)
        return cached

    data_dict = load_neural(filepath, modality=modality, **kwargs)
    # The loader returns a (1, 0) zeros-sentinel with meta.load_error when the
    # file is missing or unreadable. Don't cache that — a corrected path on the
    # next call must hit the loader, not stale empty data, and downstream tools
    # check meta.load_error to short-circuit cleanly instead of crashing on
    # np.min(empty_array).
    if not (isinstance(data_dict.get("meta"), dict) and data_dict["meta"].get("load_error")):
        _cache_put(filepath, data_dict, modality)
    return data_dict


def _check_neural_requirements() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _current_analysis_goals() -> list:
    """Runtime enum for analysis_goal: builtin REGISTRY ∪ third-party yaml.

    Floor-not-authority (shared principles §二·五): the built-in REGISTRY is a
    starting point; third-party goals dropped under
    ``~/.easybci/skills/analysis_goals/*.yaml`` (loaded via
    ``analysis_goals_loader``) are unioned in so the agent can *see* them in the
    tool schema. Kept cheap — get_definitions is memoized on config mtime and
    the loader globs a tiny dir. Never raises: a bad third-party file must not
    break the schema panel.
    """
    try:
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals import (
            REGISTRY as _GOAL_REGISTRY,
        )
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals_loader import (
            load_and_merge_third_party as _merge_tp,
        )
        reg = dict(_GOAL_REGISTRY)  # do not mutate the real REGISTRY
        try:
            _merge_tp(reg)
        except Exception:  # noqa: BLE001 — schema panel survives loader failure
            pass
        return sorted(reg.keys())
    except Exception:  # noqa: BLE001 — fall back to static enum in the schema
        return []


def _goal_enum_schema_override(schema: dict):
    """Build a zero-arg ``dynamic_schema_overrides`` callable that patches the
    ``analysis_goal`` enum of ``schema`` with the live goal set at definition
    time. Returns the whole ``parameters`` dict (shallow-merge is top-level, so
    a nested enum edit must replace the entire ``parameters`` key). Falls back
    to the static schema enum when the live set is empty.
    """
    def _override() -> dict:
        import copy
        goals = _current_analysis_goals()
        if not goals:
            return {}  # keep static enum
        params = copy.deepcopy(schema.get("parameters", {}))
        ag = params.get("properties", {}).get("analysis_goal")
        if isinstance(ag, dict) and "enum" in ag:
            ag["enum"] = goals
        return {"parameters": params}
    return _override


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

INSPECT_DATA_SCHEMA = {
    "name": "inspect_data",
    "description": (
        "Start here for any neural data exploration. "
        "Load a neural data file or directory bundle and return a "
        "non-destructive summary: channels, sampling frequency, duration, "
        "modality, and basic stats. Handles single files AND directory-packaged "
        "formats (Compumedics .SLP, Nihon Kohden, BIDS, etc.). "
        "Use this FIRST before proposing a pipeline."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to neural data file (EDF, FIF, SET, NWB, MAT, CSV, etc.)"},
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"], "description": "Data modality (auto-detected if omitted)"},
        },
        "required": ["data_path"],
    },
}

DEEP_INSPECT_SCHEMA = {
    "name": "deep_inspect",
    "description": (
        "Full-data scan: per-channel variance/NaN/flat/spike stats, welch PSD "
        "(50/60 Hz peak detection), artifact rate, bad-channel candidates. "
        "Writes <work_dir>/middle_process/inspection_report.json (schema v1). "
        "Phase 1 of the two-phase pipeline flow — call this AFTER "
        "inspect_data + before plan_pipeline."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to neural data file"},
            "work_dir": {"type": "string", "description": "Explicit preprocessing work directory (optional). Prefer passing output_base_dir instead when the user names a location; omit both to use the default next to the data."},
            "output_base_dir": {
                "type": "string",
                "description": (
                    "Optional. The directory the USER asked results to be stored "
                    "under (extract it verbatim from their request). The "
                    "'{subject}_preprocess_work_dir/' folder is created INSIDE it, "
                    "and may live on a different disk than the raw data. Do NOT "
                    "compute the work_dir path yourself — pass only this base dir. "
                    "Omit entirely if the user gave no location."
                ),
            },
            "sample_pct": {"type": "number", "description": "Fraction of data sampled for artifact rate (default 0.10)"},
            "psd_resolution_hz": {"type": "number", "description": "Welch PSD frequency resolution in Hz (default 1.0)"},
            "max_preload_mb": {"type": "integer", "description": "Cap on full-preload size in MB; degrades if exceeded (default 4096)"},
            "timeout_s": {"type": "integer", "description": "Wall-clock cap in seconds; degrades if exceeded (default 300)"},
        },
        "required": ["data_path"],
    },
}

INSPECT_DETAIL_SCHEMA = {
    "name": "inspect_detail",
    "description": (
        "Retrieve detailed inspection data that was omitted from the compact "
        "deep_inspect summary. Use when you need per-channel stats, full event "
        "distributions, or other detail to make a decision."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {"type": "string", "description": "Preprocessing work directory"},
            "aspect": {
                "type": "string",
                "enum": ["channel_stats", "events", "proven_matches"],
                "description": "Which detail to retrieve",
            },
            "filter": {
                "type": "string",
                "description": "Optional filter (e.g. channel name pattern)",
            },
        },
        "required": ["work_dir", "aspect"],
    },
}

MARK_PROPOSAL_CONFIRMED_SCHEMA = {
    "name": "mark_proposal_confirmed",
    "description": (
        "Record the user's decision on the Phase 1 proposal AND materialize "
        "the post-confirmation deliverable on 'confirm'. "
        "propose_pipeline stages the proposal into "
        "<work_dir>/middle_process/proposal.staged.json but writes nothing to "
        "plan/ — this tool reads the staged envelope and materializes "
        "plan/proposal.json + plan/goal.json + plan/web_evidence.json "
        "(+ plan/reasoning.md when the evidence-driven step form was used) "
        "+ pipeline.yaml (legacy form), then writes the "
        "<work_dir>/middle_process/proposal.confirmed marker that "
        "generate_code requires. 'modify' clears the marker but keeps the "
        "staged envelope so the next propose_pipeline overwrites it; "
        "'abort' clears both. Call AFTER the user explicitly accepts the "
        "proposal — never self-confirm."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {"type": "string", "description": "Preprocessing work directory"},
            "user_decision": {
                "type": "string", "enum": ["confirm", "modify", "abort"],
                "description": "Verbatim user choice from Phase 1 Step 7",
            },
            "proposal_summary": {
                "type": "string",
                "description": "One-line summary of the proposal (audit trail)",
            },
            "decoder_search": {
                "type": "object",
                "description": (
                    "Only when an algorithm profile exists: what the user said about the decoder-guided search "
                    "shown in the proposal (decoder_search_defaults). Omit to use the defaults. Keys: enabled "
                    "(false = do not search), mode (fast|full), budget (>= 2), dimensions (restrict to listed "
                    "dimensions: a full name, a step like car@6, an operator like bandpass, or a class: "
                    "reference / ocular / line_noise / window), sessions_per_subject (0 = every session)."),
                "properties": {"enabled": {"type": "boolean"}, "mode": {"type": "string", "enum": ["fast", "full"]},
                               "budget": {"type": "integer", "minimum": 2},
                               "dimensions": {"type": "array", "items": {"type": "string"}},
                               "sessions_per_subject": {"type": "integer", "minimum": 0}},
            },
            "presented_steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "REQUIRED on 'confirm': the ordered list of operator names "
                    "you presented to the user (e.g. "
                    "[\"drop_nondata_channels\",\"notch\",\"bandpass\",...]). This "
                    "is the PROOF that you showed the user the FULL pipeline "
                    "(every step + its rationale) before they confirmed. It MUST "
                    "match the staged proposal's steps exactly (same count, same "
                    "order, same operators) or confirmation is REJECTED. Do not "
                    "invent it — list what you actually rendered in chat."
                ),
            },
        },
        "required": ["work_dir", "user_decision"],
    },
}

REVISE_PROPOSAL_SCHEMA = {
    "name": "revise_proposal",
    "description": (
        "Revise the confirmed pipeline steps in place. Call this AFTER "
        "mark_proposal_confirmed('confirm') when the user wants to change "
        "operators, parameters, or ordering. Updates plan/proposal.json, "
        "deletes code/ to force regeneration, and appends an audit entry to "
        "middle_process/revision_history.jsonl. The B4 guard in generate_code "
        "will read the updated proposal.json, so no bypass flag is needed."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {"type": "string", "description": "Preprocessing work directory"},
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "The COMPLETE revised step list in canonical form, e.g. "
                    "['notch:50', 'bandpass:1,40', 'resample:256']. This "
                    "replaces the existing steps entirely — omit a step to "
                    "remove it, add a step to insert it, reorder as needed. "
                    "The analysis goal's output cleanup is re-applied as in "
                    "propose_pipeline (steps it adds come back in system_inserted)."
                ),
            },
            "revision_reason": {
                "type": "string",
                "description": (
                    "Why the user wants to revise (e.g. 'user asked for a "
                    "wider band: bandpass 1-40 Hz')"
                ),
            },
            "trial_labels": {"type": "object", "additionalProperties": {"type": "string"},
                             "description": "Optional new {event: class} trial selection (replaces the "
                                            "confirmed one). Omit to keep it."},
            "epoch_window": {
                "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                "description": (
                    "Optional new [tmin, tmax] seconds relative to each trial onset. "
                    "Omit to keep the confirmed window."
                ),
            },
            "epoch_window_basis": {
                "type": "object",
                "description": (
                    "Why this window: {source: dataset_doc|metadata|paradigm_default|"
                    "event_duration|user, evidence: '<file + phase/time it states>'}."
                ),
            },
        },
        "required": ["work_dir", "steps", "revision_reason"],
    },
}

PREPROCESS_NEURAL_SCHEMA = {
    "name": "preprocess_neural",
    "description": (
        "Execute the preprocessing pipeline by running code/[preprocessing/]pipeline.py "
        "(code/preprocessing/ when a decoder-guided search was confirmed) in a "
        "subprocess. If pipeline.py is missing, the tool generates the "
        "full bundle from `steps` first; if an existing EASYBCI-versioned "
        "script's header doesn't match, the tool archives it and regenerates. "
        "User-provided scripts (no version marker) are preserved as-is. On "
        "non-zero exit, returns a structured traceback "
        "(file/line/error_type/suggestion_kind) without raising — repair the "
        "script via write_file and re-invoke."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to raw neural data file"},
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered processing steps, e.g. ['notch:50', 'bandpass:1,40', 'resample:256', 'scale:robust']",
            },
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "analysis_goal": {
                "type": "string",
                "enum": [
                    "classification", "source_localization", "feature_extraction",
                    "clinical_screening", "exploratory", "generic",
                    "connectivity", "phase_amplitude_coupling", "online_inference",
                ],
                "description": (
                    "Same enum as plan_pipeline. Drives drop_bads:auto + "
                    "drop_nondata_channels:data_only injection per the §1.3 "
                    "decision table. Falls back to plan/goal.json side file or 'generic' when omitted."
                ),
            },
            "output_path": {
                "type": "string",
                "description": (
                    "Directory to write the mini-repo into. MUST end with "
                    "'_preprocess_work_dir' — the layout contract "
                    "(LayoutSpec.CANONICAL) requires that shape. Preprocessed "
                    "NWBs land at output_path/preprocessed_output/preprocessed/"
                    "sub-<id>/ses-<ses>/, figures under preprocessed_output/"
                    "figures/... and QC under preprocessed_output/QC_out/... "
                    "Any layout drift at tool return will be auto-repaired by "
                    "verify_and_repair; if the repair loop still reports "
                    "residual violations, call the repair_layout tool with the "
                    "returned work_dir before proceeding — do NOT issue manual "
                    "mv/rm/mkdir commands. Default: derived from data_path."
                ),
            },
            "data_info": {"type": "object", "description": "Fingerprint from inspect_data — used when script must be generated"},
            "reasoning": {"type": "object", "description": "Step → rationale string"},
            "label_config": {"type": "object"},
            "segment_duration": {"type": "number"},
            "stride": {"type": "number"},
            "timeout": {"type": "integer", "description": "Subprocess wall-clock limit (seconds, default 900)"},
        },
        "required": ["data_path", "steps"],
    },
}

QUALITY_CHECK_SCHEMA = {
    "name": "quality_check",
    "description": (
        "Run code/[preprocessing/]qc.py (code/preprocessing/ when a decoder-guided "
        "search was confirmed) in a subprocess to produce figures "
        "(preprocessed_output/figures/sub-{id}/{ses}/) and the QC report "
        "(preprocessed_output/QC_out/sub-{id}/{ses}/). The script must already be "
        "written by generate_code in Step 5 — quality_check returns a clear "
        "error if qc.py is missing. On non-zero exit, returns a "
        "structured traceback so the agent can repair via write_file and re-invoke."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to RAW neural data file (qc.py reads raw + preprocessed)"},
            "output_path": {
                "type": "string",
                "description": (
                    "Root of the mini-repo. The layout contract requires "
                    "preprocessed_output/preprocessed/sub-<id>/ses-<ses>/ to "
                    "hold NWB inputs and preprocessed_output/QC_out/sub-<id>/"
                    "ses-<ses>/ to receive qc_report.{json,md}. Missing or "
                    "mislocated artefacts trigger auto-repair; residual drift "
                    "becomes a tool error. Default: derived from data_path."
                ),
            },
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "timeout": {"type": "integer", "description": "Subprocess wall-clock limit (seconds, default 450)"},
        },
        "required": ["data_path"],
    },
}

SEGMENT_DATA_SCHEMA = {
    "name": "segment_data",
    "description": (
        "Segment continuous neural data into fixed-size epochs. "
        "Supports sliding window or event-triggered segmentation. "
        "Optionally applies preprocessing before segmentation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to neural data file"},
            "method": {"type": "string", "enum": ["sliding", "event"], "description": "Segmentation method"},
            "duration": {"type": "number", "description": "Segment duration in seconds (default: 2.0)"},
            "stride": {"type": "number", "description": "Stride in seconds for sliding window (default: 1.0)"},
            "events": {"type": "array", "description": "Event list for event-triggered (each with 'start' key)"},
            "offset": {"type": "number", "description": "Offset from event onset in seconds"},
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "preprocess_steps": {"type": "array", "items": {"type": "string"}, "description": "Optional preprocessing before segmentation"},
        },
        "required": ["data_path"],
    },
}

RESUME_PREPROCESSING_SCHEMA = {
    "name": "resume_preprocessing",
    "description": (
        "Resume an incomplete preprocessing run in an existing work_dir. "
        "Reads middle_process/inputs_routing.json and reports which routing "
        "entries still need work (missing preprocessed.nwb / figures / "
        "qc_report.json / AI_ready epochs). When check_only=True, only "
        "returns the completeness snapshot. Otherwise runs pipeline → qc → "
        "vis → build_ai_ready via the existing generated scripts (which are "
        "per-file idempotent — already-done entries are skipped automatically) "
        "and returns before/after snapshots. Set force=True to disable the "
        "per-file skip (injects EASYBCI_FORCE_REPROCESS=1 for the subprocess)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {
                "type": "string",
                "description": (
                    "Absolute or relative path to the work_dir containing "
                    "code/[preprocessing/]pipeline.py + middle_process/inputs_routing.json. "
                    "The layout contract requires "
                    "preprocessed_output/preprocessed/sub-<id>/ses-<ses>/ to "
                    "hold NWB inputs and preprocessed_output/QC_out/sub-<id>/"
                    "ses-<ses>/ to receive qc_report.{json,md}. Missing or "
                    "mislocated artefacts trigger auto-repair; residual drift "
                    "becomes a tool error."
                ),
            },
            "check_only": {
                "type": "boolean",
                "description": (
                    "When true, do not run any stage; only enumerate pending "
                    "entries and return the snapshot. Default false."
                ),
                "default": False,
            },
            "force": {
                "type": "boolean",
                "description": (
                    "When true, disables per-file idempotent skip by setting "
                    "EASYBCI_FORCE_REPROCESS=1 in the subprocess env. "
                    "Default false."
                ),
                "default": False,
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Wall-clock timeout per stage in seconds (default 900)."
                ),
            },
        },
        "required": ["work_dir"],
    },
}

SAVE_PROCESSED_SCHEMA = {
    "name": "save_processed",
    "description": (
        "Run code/[preprocessing/]build_ai_ready.py (code/preprocessing/ when a "
        "decoder-guided search was confirmed) in a subprocess to write "
        "AI_ready/{id}/{ses}/*_epochs.pkl. When build_ai_ready.py is "
        "absent (ai_ready not in deliverables), the tool reports "
        "skipped=true. When events/labels exist, epochs are event-locked; "
        "otherwise fixed-length sliding windows are used (self-supervised "
        "compatible). Set confirm=true to delegate to the legacy "
        "output-format selector."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Raw input or *_preprocessed.nwb path"},
            "output_path": {
                "type": "string",
                "description": (
                    "Root of the mini-repo (must end with '_preprocess_work_dir'). "
                    "Continuous outputs go under preprocessed_output/preprocessed/"
                    "sub-<id>/ses-<ses>/ as NWB — the layout contract enforces "
                    "preprocessed_output/preprocessed/ is NWB-only since the "
                    "format unification. If a drift is detected, verify_and_repair "
                    "moves stray files to middle_process/sweep_<ts>/; do not "
                    "attempt manual fixes. Default: derived from data_path."
                ),
            },
            "output_format": {
                "type": "string",
                "enum": ["nwb", "auto"],
                "description": "Output format for the preprocessed/ layer. NWB-only since the format unification — 'auto' and 'nwb' both resolve to NWB; the legacy 'pkl' override has been removed. AI_ready/*_epochs.pkl is unaffected and remains pkl.",
            },
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "analysis_goal": {
                "type": "string",
                "enum": [
                    "classification", "source_localization", "feature_extraction",
                    "clinical_screening", "exploratory", "generic",
                    "connectivity", "phase_amplitude_coupling", "online_inference",
                ],
            },
            "data_info": {"type": "object", "description": "events / fingerprint — used when build_ai_ready.py must be generated"},
            "label_config": {"type": "object"},
            "preprocess_steps": {"type": "array", "items": {"type": "string"}},
            "segment_method": {"type": "string", "enum": ["sliding", "event"]},
            "segment_duration": {"type": "number"},
            "stride": {"type": "number"},
            "subject_id": {"type": "string"},
            "paradigm": {"type": "string"},
            "timeout": {"type": "integer", "description": "Subprocess wall-clock limit (seconds, default 450)"},
            "confirm": {"type": "boolean", "description": "If true, return format options for user to choose instead of saving immediately"},
            "n_segments": {"type": "integer", "description": "Number of segments (used with confirm=true)"},
            "data_shape": {"type": "object", "description": "Dict of modality -> shape (used with confirm=true)"},
        },
        "required": ["data_path", "output_path"],
    },
}

PLAN_PIPELINE_SCHEMA = {
    "name": "plan_pipeline",
    "description": (
        "Plan a preprocessing pipeline. mode='suggest': return best-practice steps for a "
        "modality+paradigm (no data_path needed). mode='propose': build a full YAML config "
        "with per-step rationale for user review before execution."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["suggest", "propose"], "description": "Planning mode (default: suggest)"},
            "modality": {"type": "string", "enum": ["eeg", "seeg", "ecog", "meg", "spike"], "description": "Data modality"},
            "paradigm": {"type": "string", "description": "BCI paradigm (motor_imagery, erp, ssvep, or default)"},
            "analysis_goal": {
                "type": "string",
                "enum": [
                    "classification",
                    "source_localization",
                    "feature_extraction",
                    "clinical_screening",
                    "exploratory",
                    "generic",
                    "connectivity",
                    "phase_amplitude_coupling",
                    "online_inference",
                ],
                "description": (
                    "Required. The downstream analysis the user actually wants — drives "
                    "channel-cleanup mode, bandpass, ICA strategy, segmentation, output "
                    "format. Infer from the user's natural-language intent: "
                    "'classify / decoder / 解码 / 分类' → classification; "
                    "'source / dipole / 源定位' → source_localization; "
                    "'feature / 特征 / spectrogram' → feature_extraction; "
                    "'clinical / 临床 / screening / 筛查' → clinical_screening; "
                    "'explore / 探索 / 看一下' → exploratory; "
                    "'connectivity / coherence / PLV / 功能连接 / 网络' → connectivity; "
                    "'PAC / cross-frequency / theta-gamma coupling / 跨频耦合' → phase_amplitude_coupling; "
                    "'online / realtime / 实时 / 在线 / streaming inference' → online_inference. "
                    "If you cannot infer (user said 'just process this' / no signal), use "
                    "'generic' — never leave empty, never invent a goal."
                ),
            },
            "data_path": {"type": "string", "description": "Path to input neural data file (required for propose mode unless steps are passed in object form)"},
            "steps": {
                "description": (
                    "Ordered preprocessing steps. **Preferred — evidence-driven form**: "
                    "array of objects [{operator, method?, params, param_evidence?}, ...] where "
                    "`method` is an optional one-sentence human description of the "
                    "concrete technique applied at this step (e.g. "
                    "'Remove MEG line noise using ZapLine/DSS line-noise removal'). "
                    "It complements the abstract `operator` token by naming the "
                    "specific algorithm / variant used, and is written verbatim to "
                    "plan/proposal.json. param_evidence is keyed by param name and carries "
                    "{source, value, confidence (a number 0–1), rationale?, default_origin?}. "
                    "This form writes the full post-confirmation deliverable: "
                    "plan/proposal.json (with per-parameter evidence AND embedded "
                    "web_evidence), plan/goal.json, plan/web_evidence.json (raw web "
                    "search payload when research_preprocessing ran), and "
                    "plan/reasoning.md (rendered Parameter evidence tables + "
                    "web-evidence banner). "
                    "**Fallback only — legacy string form**: array of strings like "
                    "'bandpass:1,40'. Produces a husk proposal.json "
                    "(params:{raw:\"…\"}, param_evidence:{} empty) and SKIPS "
                    "plan/reasoning.md entirely. Use only when no parameter rationale "
                    "is available; you must accept that the post-confirm deliverable "
                    "will be missing explainability content. Pair with the top-level "
                    "`methods` array to attach a per-step one-sentence method description."
                ),
            },
            "rationale": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Per-step reasoning (same length as steps). Each entry MUST be 3+ sentences (80+ words) following observation/strategy/implementation structure. Short entries will be replaced by system defaults. Cover only the steps you list; steps the system inserts (drop_nondata_channels, equalize_channels, drop_bads:auto) get their reason automatically.",
            },
            "methods": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional per-step one-sentence method description (same length and order as "
                    "`steps`), e.g. 'Remove MEG line noise using ZapLine/DSS line-noise removal'. "
                    "Unlike `rationale` (long observation/strategy/implementation prose), each "
                    "entry should be a single sentence naming the concrete technique used. "
                    "Written verbatim to the per-step `method` field of plan/proposal.json. "
                    "Used by the legacy string-step form; when steps are passed as objects, "
                    "prefer embedding `method` directly inside each step object instead."
                ),
            },
            "output_path": {"type": "string", "description": "Output file path or work directory (auto-generated if omitted). Object-form steps require output_path."},
            "subject_id": {"type": "string"},
            "segment_method": {"type": "string", "enum": ["sliding", "event", "none"]},
            "segment_duration": {"type": "number"},
            "stride": {"type": "number"},
            "trial_labels": {"type": "object", "additionalProperties": {"type": "string"},
                             "description": "Which events are trials and their class: {event code or description: class name}, e.g. {\"769\": \"left_hand\", \"770\": \"right_hand\"}. Events not listed are not trials. Take it from the dataset documentation (event table / README); if the documentation does not say what the codes mean, ask the user. Omit only when every non-artifact event is a trial of its own class."},
            "epoch_window": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "[tmin, tmax] seconds relative to each trial event. For event-locked "
                    "classification take the phase whose signal differs between classes "
                    "(task / imagery / stimulus); phases identical for all classes "
                    "(fixation, cue, rest) do not belong in the feature window — a "
                    "baseline is for normalisation only. Take the timeline from the "
                    "dataset's documentation or metadata (dataset_context); without "
                    "either, use the paradigm default and say so in epoch_window_basis. "
                    "Omit only when dataset_understanding.trial_timeline marks the "
                    "label-dependent phase (the window is then taken from it), or for a "
                    "continuous recording without trial events (any modality: sleep, "
                    "resting state, connectivity) where no epoching applies."
                ),
            },
            "dataset_understanding": {
                "type": "object",
                "description": (
                    "What you learned about the dataset BEFORE planning: the documents / "
                    "metadata files you read, the trial timeline and other facts that "
                    "constrain the pipeline. Times are relative to the trial event "
                    "(same reference as epoch_window)."
                ),
                "properties": {
                    "sources": {"type": "array", "items": {"type": "object", "properties": {
                        "path": {"type": "string"},
                        "kind": {"type": "string", "enum": ["doc", "metadata", "data_inspection", "user"]},
                    }}},
                    "trial_timeline": {"type": "array", "items": {"type": "object", "properties": {
                        "phase": {"type": "string"},
                        "start_s": {"type": "number"},
                        "end_s": {"type": "number"},
                        "label_dependent": {"type": "boolean",
                                            "description": "True when this phase differs between classes."},
                    }}},
                    "notes": {"type": "array", "items": {"type": "string"},
                              "description": "Bad/open channels, units, reference, files not to use, …"},
                    "data_unit": {"type": "string",
                                  "description": ("Signal unit the documentation states for the raw "
                                                  "data (V, mV, uV, nV, T, pT, fT). Used when the file "
                                                  "itself does not record it.")},
                },
            },
            "epoch_window_basis": {
                "type": "object",
                "description": "Where the epoch window comes from.",
                "properties": {
                    "source": {"type": "string", "enum": [
                        "dataset_doc", "metadata", "paradigm_default", "event_duration", "user", "proven_skill"]},
                    "evidence": {"type": "string",
                                 "description": "File + the phase/time it states, e.g. '说明.md: Task 3.5–7.0 s'."},
                },
            },
            "output_format": {"type": "string", "enum": ["nwb", "auto"]},
            "scenario": {
                "type": "string",
                "enum": ["research", "clinical", "deployment"],
                "description": (
                    "Delivery context — ORTHOGONAL to analysis_goal. Infer from the "
                    "user's words about who the output is for: 'clinical / 临床 / "
                    "patient / diagnosis / 诊断' → clinical; 'online / real-time / 实时 "
                    "/ deploy / 部署' → deployment; otherwise → research (default). "
                    "Biases recommended parameters (conservative for clinical, "
                    "low-latency for deployment) but forces NO pipeline branching — "
                    "every step still appears in proposal.json for review. If not "
                    "stated, default to research and mark it '(inferred)' in the "
                    "Step 7 confirmation so the user can override."
                ),
            },
            "deliverables": {
                "type": "array",
                "items": {"type": "string", "enum": ["preprocessed", "ai_ready"]},
                "description": (
                    "Output artefact families to produce. 'preprocessed' (NWB) is "
                    "ALWAYS produced and is the default. 'ai_ready' (epochs.pkl for "
                    "ML training) is OPT-IN — add it ONLY when the user explicitly "
                    "asks for AI-ready / training data / epochs. Do NOT infer it from "
                    "the mere presence of events/labels. Default (omitted) = "
                    "['preprocessed']. The final decision is confirmed by the user at "
                    "Step 7 before any beyond-NWB artefact is generated."
                ),
            },
            "reuse_source": {
                "type": "string",
                "description": (
                    "In Reuse Mode ONLY: the proven-pipeline skill name being reused "
                    "(from suggest_pipeline's proven_recommendation.name). Persisted into "
                    "plan/proposal.json so downstream tooling knows this run reuses a "
                    "proven pipeline. Omit for New-Plan Mode."
                ),
            },
            "inspection_report": {
                "type": "object",
                "description": (
                    "Optional. The full deep_inspect report dict "
                    "(report['report'] from deep_inspect). When provided AND the "
                    "top proven match is a reference-import enhanced skill, suggest "
                    "returns reuse_contract='adaptive_reference' with per-recording "
                    "recomputed params + a per-slot adaptation_report. Omit for the "
                    "legacy locked-replay behavior."
                ),
            },
            "adaptation_report": {
                "type": "array",
                "items": {"type": "object"},
                "description": (
                    "Optional. The per-slot adaptation_report from suggest_pipeline's "
                    "adaptive_reference proven_recommendation (原值→实测→采用 per slot). "
                    "Pass through verbatim; persisted into plan/proposal.json under "
                    "'reuse_adaptation' for auditability. Omit for New-Plan / legacy Reuse."
                ),
            },
        },
        "required": ["modality", "analysis_goal"],
    },
}

LIST_DATA_SCHEMA = {
    "name": "list_data",
    "description": (
        "List available neural data files in a directory. Scans for known "
        "neural data extensions. If this returns 0 files, the directory may "
        "itself be a recording bundle — use inspect_data on it directly."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "directory": {"type": "string", "description": "Directory to scan (default: current working directory)"},
            "pattern": {"type": "string", "description": "Glob pattern filter (default: *)"},
        },
    },
}

EXPORT_REPO_SCHEMA = {
    "name": "export_repo",
    "description": (
        "Export a reproducible mini-repo with executable code (pipeline.py + run.py), "
        "config.yaml, reasoning.md, and results. Set code_only=true to return generated "
        "pipeline code without building the full repo. "
        "The mini-repo is standalone: scripts inline mne/scipy/numpy/sklearn logic and "
        "MUST NOT import from easybci_lib / easybci_agent / easybci_cli / services.* / "
        "run_agent — anyone with `pip install mne numpy scipy scikit-learn matplotlib` "
        "must be able to run it without easybci installed (CODE_STANDARD.md Rule 15)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "output_dir": {
                "type": "string",
                "description": (
                    "Output directory for the mini-repo — MUST match the "
                    "'_preprocess_work_dir' shape defined by the layout "
                    "contract. verify_and_repair runs after build_mini_repo; "
                    "if it reports residual issues, invoke the repair_layout "
                    "tool to converge before returning."
                ),
            },
            "steps": {"type": "array", "items": {"type": "string"}},
            "data_info": {"type": "object", "description": "Data inspection result"},
            "pipeline_record": {"type": "object", "description": "Pipeline record dict with timing and QC"},
            "input_path": {"type": "string"},
            "modality": {"type": "string"},
            "segment_duration": {"type": "number"},
            "stride": {"type": "number"},
            "subject_id": {"type": "string"},
            "paradigm": {"type": "string"},
            "pkl_path": {"type": "string", "description": "Path to pkl output to include"},
            "code_only": {"type": "boolean", "description": "If true, return generated code only without building repo"},
            "work_dir": {"type": "string", "description": "Optional. When provided in code_only mode, the generated pipeline is written directly to {work_dir}/code/pipeline.py (any pre-existing pipeline.py is archived to middle_process/code/<timestamp>). Without work_dir, code is returned as a string only and a warning is emitted."},
            "reasoning": {"type": "object", "description": "Step -> reason mapping for code comments (code_only mode)"},
            "step_states": {"type": "array", "description": "Per-step state transitions from preprocess_neural (before/after for each step)"},
        },
        "required": ["steps", "data_info"],
    },
}

BIN_SPIKES_SCHEMA = {
    "name": "bin_spikes",
    "description": "Load spike data (NWB/HDF5) and bin spike trains into a dense array at target frequency.",
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {"type": "string", "description": "Path to spike data file (NWB or HDF5)"},
            "bin_frequency": {"type": "number", "description": "Target bin frequency in Hz (default: 100)"},
        },
        "required": ["data_path"],
    },
}

REPAIR_LAYOUT_SCHEMA = {
    "name": "repair_layout",
    "description": (
        "Bring a preprocess work_dir back into contract via code-driven "
        "repair. Detects layout drift (missing required dirs/files, "
        "forbidden paths, orphan files, husk proposal fields) and applies "
        "matched Python fix primitives; residual violations are returned "
        "unchanged. This tool REPLACES manual `terminal(command='mv ...')` "
        "moves in Step 12 pre-export self-check — never issue mv/rm/mkdir "
        "for layout drift yourself; call this tool instead so the whole "
        "session leaves a consistent audit trail in plan/repair_report.json."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {
                "type": "string",
                "description": "Absolute path to the {subject}_preprocess_work_dir/",
            },
            "dry_run": {
                "type": "boolean",
                "description": (
                    "When true, report what would be done without touching "
                    "the filesystem (default false)."
                ),
            },
            "allow_subprocess": {
                "type": "boolean",
                "description": (
                    "When true, allow re-running code/<stage>.py subprocesses "
                    "to regenerate missing artefacts (default false — hot "
                    "tool path). Set true only when calling from a slow "
                    "finalize context."
                ),
            },
            "only_kinds": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Optional whitelist of violation kinds to attempt. Kinds "
                    "match the prefix (e.g. 'missing_dir:', 'forbidden:'); "
                    "use the full kind for exact match. Everything else is "
                    "left alone."
                ),
            },
            "analysis_goal": {
                "type": "string",
                "description": (
                    "Optional. When omitted, the tool reads it from "
                    "plan/proposal.json. Passing it explicitly overrides — "
                    "useful when proposal.json is a husk."
                ),
            },
        },
        "required": ["work_dir"],
    },
}

BATCH_PROCESS_SCHEMA = {
    "name": "batch_process",
    "description": (
        "Batch process multiple neural data files in parallel. "
        "Accepts a glob pattern and applies the same pipeline to all matching files. "
        "Concurrency is memory-aware: actual workers may be fewer than max_workers "
        "if file sizes would exceed available RAM. Hard limit: 8 workers."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern for input files, e.g. '/data/sub-*/eeg.fif'"},
            "steps": {"type": "array", "items": {"type": "string"}, "description": "Preprocessing steps"},
            "output_dir": {"type": "string", "description": "Output directory for results"},
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "segment_duration": {"type": "number"},
            "stride": {"type": "number"},
            "max_workers": {"type": "integer", "description": "Max parallel workers (default: 4, hard limit: 8). Actual workers may be lower based on available memory."},
        },
        "required": ["pattern", "steps", "output_dir"],
    },
}

BATCH_PROCESS_ADAPTIVE_SCHEMA = {
    "name": "batch_process_adaptive",
    "description": (
        "Reference-driven adaptive batch: anchor every matching file to an "
        "enhanced proven-pipeline skill (source_kind=reference_import), then "
        "per file recompute numeric params (bad channels, notch freqs, resample "
        "target, reject segments) from that file's own deep_inspect. Skeleton "
        "step kinds/order stay locked to the skill. Each file gets internal QC "
        "(A-F) plus a SOFT comparison to the skill's qc_baselines (advisory "
        "warnings only, never fails a file). One file's failure never aborts the "
        "batch. Use this instead of batch_process when reusing a reference skill."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob giving the signal-file EXTENSION and (if no source_root) the anchor directory, e.g. '/data/patientX/**/*.EEG'. NOTE: this is NOT the enumerator — every signal file of this extension under source_root (or the pattern's fixed anchor dir) is included by default, whether or not the glob itself would have matched it. To narrow the set, use exclude_paths/exclude_globs, not a tighter pattern. A pattern with no extension (e.g. '*') falls back to plain glob enumeration."},
            "skill_name": {"type": "string", "description": "Enhanced proven-pipeline skill name (from import_reference)"},
            "output_dir": {"type": "string"},
            "modality": {"type": "string", "enum": ["auto", "eeg", "seeg", "ecog", "meg", "spike"]},
            "max_workers": {"type": "integer", "description": "Max parallel workers (default 4, hard limit 8)"},
            "max_duration": {"type": "number", "description": "If set, crop each file's load to the first N seconds (memory guard for large recordings). If omitted, oversized files are auto-skipped rather than loaded."},
            "source_root": {"type": "string", "description": "PRIMARY ENUMERATOR. Every signal file (of the pattern's extension) found by a recursive walk of this directory is included by default — this makes silent under-coverage impossible (a pattern one folder-level too shallow can no longer drop a whole sibling subtree). Pass the top-level data dir the user pointed at (e.g. the patient folder). If omitted, the pattern's deepest wildcard-free directory is used as the scan root."},
            "exclude_paths": {"type": "array", "items": {"type": "string"}, "description": "Absolute file paths to EXCLUDE from the default-included candidate set. This is the ONLY way to drop a same-extension file under source_root. Use when the user, after seeing the preview, asks to skip specific recordings."},
            "exclude_globs": {"type": "array", "items": {"type": "string"}, "description": "Glob patterns to exclude from the candidate set (fnmatch against each candidate path), e.g. '*/calibration/*'. Same purpose as exclude_paths for whole subtrees/name patterns."},
            "extra_reject_keywords": {"type": "array", "items": {"type": "string"}, "description": "Extra time-segment reject keywords for this environment, union'd with the skill's keywords AND a built-in multilingual floor (seizure/stim/IID across en+zh). Use when the tool's returned label_diagnostics.suspicious_labels shows unlisted seizure/stim markers. Word-START boundary matched (IID→IIDa, but not mid-word). Add confirmed terms to the skill via skill_manage patch so they persist."},
            "confirm": {"type": "boolean", "description": "Two-phase gate. Omit or false = PREVIEW: compute the plan (routed file count, per-file exclusions + reasons, dropped companions, resolved steps/modality) and return awaiting_confirmation WITHOUT scaffolding or running anything. Paste the returned `presentation_block` VERBATIM to the user in chat (every numbered step + n_routed + every included/excluded file) and wait for their plain-text reply — do NOT summarize it and do NOT use the `clarify` tool. When they approve, re-call with the SAME pattern/skill_name/output_dir (plus any exclude_paths they named) AND confirm=true to actually run the batch."},
        },
        "required": ["pattern", "skill_name", "output_dir"],
    },
}


# ---------------------------------------------------------------------------
# Visualization helpers — produce lightweight JSON for WebUI rendering
# ---------------------------------------------------------------------------

def _build_signal_compare_viz(before, after, before_freq, after_freq, channels, out_channels):
    """Build a signal_compare viz payload (before/after snippets, max 5s, 8 channels)."""
    import numpy as np

    try:
        max_ch = 8
        duration_s = 5.0

        b_ch = min(before.shape[0], max_ch) if before.ndim >= 2 else 1
        b_samples = min(before.shape[-1], int(before_freq * duration_s))
        b_snippet = before[:b_ch, :b_samples] if before.ndim >= 2 else before[:b_samples].reshape(1, -1)

        a_ch = min(after.shape[0], max_ch) if after.ndim >= 2 else 1
        a_samples = min(after.shape[-1], int(after_freq * duration_s))
        a_snippet = after[:a_ch, :a_samples] if after.ndim >= 2 else after[:a_samples].reshape(1, -1)

        return {
            "type": "signal_compare",
            "before": {
                "data": np.round(b_snippet, 4).tolist(),
                "channels": (channels[:b_ch] if channels else [f"Ch{i}" for i in range(b_ch)]),
                "frequency": before_freq,
            },
            "after": {
                "data": np.round(a_snippet, 4).tolist(),
                "channels": (out_channels[:a_ch] if out_channels else [f"Ch{i}" for i in range(a_ch)]),
                "frequency": after_freq,
            },
            "duration_shown": duration_s,
        }
    except Exception:
        return None


def _build_qc_viz(data, frequency, channels):
    """Build a qc_dashboard viz payload (PSD + channel variance)."""
    import numpy as np

    try:
        max_ch = 8
        n_ch = min(data.shape[0], max_ch) if data.ndim >= 2 else 1

        variance = np.nanvar(data, axis=-1) if data.ndim >= 2 else [float(np.nanvar(data))]
        ch_names = channels if channels else [f"Ch{i}" for i in range(data.shape[0] if data.ndim >= 2 else 1)]
        var_data = [{"ch": ch_names[i], "var": round(float(variance[i]), 4)} for i in range(min(len(variance), 32))]

        psd_data = []
        try:
            from scipy.signal import welch
            subset = data[:n_ch] if data.ndim >= 2 else data.reshape(1, -1)
            nperseg = min(1024, subset.shape[-1])
            if nperseg >= 8:
                freqs, psd = welch(subset[0], fs=frequency, nperseg=nperseg)
                max_freq_idx = min(len(freqs), 128)
                psd_data = [[round(float(freqs[i]), 2), round(float(psd[i]), 6)] for i in range(max_freq_idx)]
        except (ImportError, Exception):
            pass

        return {
            "type": "qc_dashboard",
            "psd": psd_data,
            "variance": var_data,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

# Signal file extensions recognized by the loader
_SIGNAL_EXTENSIONS = {
    ".edf", ".bdf", ".gdf", ".fif", ".set", ".cnt", ".vhdr",
    ".xdf", ".mat", ".npy", ".npz", ".csv", ".hdf5", ".h5",
    ".mef", ".nwb", ".plx", ".nex", ".nex5", ".smr",
}


def _is_single_recording_bundle(directory: str) -> bool:
    """True when a directory is a single-recording bundle owned by a directory-type
    loader (Compumedics .SLP = STUDYCFG.XML + CHANNELn.DAT), so it must load as ONE
    recording via load_neural, not be scanned as a multi-file dataset.

    The only extension seam: add another loader's matches() here to teach
    inspect_data about a new directory-packaged format.
    """
    try:
        from easybci_lib.tools.neural_processing.io.compumedics_loader import (
            matches as _compumedics_matches,
        )
        return bool(_compumedics_matches(directory))
    except Exception:
        return False


def _scan_directory_for_signals(directory: str) -> list:
    """Scan a directory for neural signal files and recording bundles."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return []
    signal_files = []
    try:
        for entry in sorted(dir_path.iterdir()):
            if entry.is_file() and entry.suffix.lower() in _SIGNAL_EXTENSIONS:
                signal_files.append(str(entry))
            elif entry.is_dir() and _is_single_recording_bundle(str(entry)):
                signal_files.append(str(entry))
    except (PermissionError, OSError):
        pass
    return signal_files


def _build_channel_summary(channels, meta, modality):
    """Compact channel-type summary for inspect_data fingerprint.

    Pure: derives from already-loaded meta (ch_types/bad_channels). Never
    re-reads the file. Returns a JSON-friendly dict the LLM can act on.
    """
    from easybci_lib.tools.neural_processing.io.channel_classifier import classify_channels

    cls = classify_channels(
        channels,
        ch_types=(meta or {}).get("ch_types"),
        modality=modality,
        bad_channels=(meta or {}).get("bad_channels"),
    )
    if not cls["applicable"]:
        return {"applicable": False}
    return {
        "applicable": True,
        "used_fallback": cls["used_fallback"],
        "counts": cls["summary"],
        "must_drop": cls["must_drop"],
        "suggest_drop": cls["suggest_drop"],
    }


def _handle_inspect_data(args, **kw):
    from easybci_lib.tools.neural_processing.io.loader import load_neural
    import numpy as np

    data_path = args["data_path"]

    # --- Directory input: sampling mode ---
    # A single-recording bundle (Compumedics .SLP: STUDYCFG.XML + CHANNELn.DAT)
    # is a directory that must load as ONE recording — route it through the
    # normal single-file path below, not the multi-file dataset scan.
    if Path(data_path).is_dir() and not _is_single_recording_bundle(data_path):
        return _handle_inspect_directory(data_path, args, kw)

    register_source_path(data_path)
    modality = args.get("modality", "auto")

    data_dict = load_neural(data_path, modality=modality, inspect_only=True)
    data = data_dict["data"]
    freq = data_dict.get("frequency", 0)
    channels = data_dict.get("channels", [])
    meta = data_dict.get("meta", {})

    # The loader returns a zero-size sentinel + meta.load_error when it cannot
    # find / read the file. Surface that as a clean tool error instead of
    # marching downstream into np.nanmin(empty) — that crash forced the agent
    # to retry the same wrong path 3× before the same_tool_failure_warning
    # finally kicked in (see gateway.stderr.log root-cause trace).
    if isinstance(meta, dict) and meta.get("load_error"):
        return json.dumps({
            "success": False,
            "error": meta["load_error"],
            "file": data_path,
            "hint": (
                "Verify the path exists and is readable. Use list_data on the "
                "parent directory to enumerate available files before retrying."
            ),
        })

    # Handle spike data (list of arrays) vs continuous data (ndarray)
    if isinstance(data, list):
        n_channels = len(data)
        n_samples = meta.get("n_samples_total", sum(len(t) for t in data))
        duration_s = data_dict.get("duration", 0)
        stats = {
            "n_units": n_channels,
            "total_spikes": sum(len(t) for t in data),
            "sample_only": False,
        }
    else:
        n_channels = meta.get("n_channels") or (data.shape[0] if data.ndim >= 2 else 1)
        n_samples = meta.get("n_samples_total") or meta.get("n_samples") or data.shape[-1]
        duration_s = data_dict.get("duration") or (n_samples / freq if freq > 0 else 0)
        # Defense in depth: even though load_error short-circuits above, any
        # other path that produces an empty sample (truncated file, all-NaN
        # channels) must not crash inspect_data with the cryptic
        # "zero-size array to reduction operation fmin" — emit zeros and let
        # the caller see an "empty" flag.
        if getattr(data, "size", 0) > 0:
            stats = {
                "mean": float(np.nanmean(data)),
                "std": float(np.nanstd(data)),
                "min": float(np.nanmin(data)),
                "max": float(np.nanmax(data)),
                "nan_count": int(np.isnan(data).sum()),
                "sample_only": True,
            }
        else:
            stats = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "nan_count": 0,
                "sample_only": True,
                "empty": True,
            }

    result = {
        "success": True,
        "file": data_path,
        "modality": data_dict.get("modality", modality),
        "n_channels": int(n_channels),
        "n_samples": int(n_samples),
        "frequency_hz": float(freq),
        "duration_seconds": round(float(duration_s), 2),
        "channels": channels[:32],
        "dtype": str(data.dtype) if hasattr(data, "dtype") else "object",
        "stats": stats,
        "data_nbytes_estimate": int(meta.get("data_nbytes_estimate", n_channels * n_samples * 4)),
    }

    # Channel-type summary — surfaces marker/physio/misc channels so the LLM
    # can drop non-data channels in PLAN. Best-effort; never fails inspect.
    try:
        result["channel_summary"] = _build_channel_summary(
            channels, meta, result.get("modality", modality),
        )
    except Exception as exc:
        logger.debug("channel_summary skipped: %s", exc)

    if meta.get("annotations"):
        annotations = meta["annotations"]
        n_events = len(annotations.get("onset", []))
        unique_types = len(set(annotations.get("description", [])))
        result["events"] = {"n_events": n_events, "n_types": unique_types}

    # Sidecar file detection — discover companion event/behavior/aux files
    try:
        from easybci_lib.tools.neural_processing.io.sidecar_detector import (
            detect_sidecar_files, build_event_source_report,
        )
        sidecar_result = detect_sidecar_files(data_path)
        if sidecar_result["sidecar_files"]:
            result["sidecar_files"] = sidecar_result["sidecar_files"]
            result["data_type"] = sidecar_result["data_type"]
            result["relationships"] = sidecar_result["relationships"]
        else:
            result["data_type"] = "signal-only"

        # Unified event source report (embedded + sidecar)
        event_report = build_event_source_report(meta, sidecar_result)
        result["event_sources"] = event_report

        # Cross-validate multiple event sources if more than one exists
        try:
            from easybci_lib.tools.neural_processing.io.event_cross_validator import cross_validate_events
            embedded_evts = None
            if meta.get("annotations"):
                ann = meta["annotations"]
                embedded_evts = [
                    {"onset": o, "duration": d, "type": t}
                    for o, d, t in zip(
                        ann.get("onset", []),
                        ann.get("duration", []),
                        ann.get("description", []),
                    )
                ]
            elif meta.get("embedded_events"):
                embedded_evts = meta["embedded_events"]

            external_event_paths = [
                sf["path"] for sf in sidecar_result.get("sidecar_files", [])
                if sf.get("role") in ("event", "marker", "trigger")
                and sf.get("path")
            ]

            if embedded_evts and external_event_paths:
                xval = cross_validate_events(
                    embedded_events=embedded_evts,
                    external_paths=external_event_paths,
                    frequency=freq,
                )
                result["event_cross_validation"] = xval
        except Exception as exc:
            logger.debug("Event cross-validation failed: %s", exc)
    except Exception as exc:
        logger.debug("Sidecar detection failed: %s", exc)

    # BIDS directory structure recognition
    try:
        from easybci_lib.tools.neural_processing.io.bids_detector import detect_bids_structure
        bids_info = detect_bids_structure(data_path)
        if bids_info and bids_info.get("is_bids"):
            result["bids"] = bids_info
            if bids_info.get("associated_files"):
                result.setdefault("sidecar_files", [])
                for key, info in bids_info["associated_files"].items():
                    if isinstance(info, dict) and "path" in info:
                        result["sidecar_files"].append({
                            "path": info["path"],
                            "role": key,
                            "source": "bids",
                        })
                    elif isinstance(info, list):
                        for item in info:
                            if isinstance(item, dict) and "path" in item:
                                result["sidecar_files"].append({
                                    "path": item["path"],
                                    "role": key,
                                    "source": "bids",
                                })
    except Exception as exc:
        logger.debug("BIDS detection failed: %s", exc)

    # XDF multi-stream info (from loader meta)
    if meta.get("stream_index"):
        result["streams"] = meta["stream_index"]
        result["data_type"] = "multi-stream"

        # Auto-trigger alignment step configuration (Step 1.5 ALIGN)
        try:
            from easybci_lib.tools.neural_processing.preprocess.alignment import build_alignment_step_config
            align_config = build_alignment_step_config(result)
            if align_config:
                result["alignment_step"] = align_config
        except Exception as exc:
            logger.debug("Alignment step config failed: %s", exc)

    # Compute data profile for adaptive routing (continuous data only)
    if not isinstance(data, list) and data.ndim >= 2 and freq > 0:
        try:
            from easybci_lib.tools.neural_processing.profile.data_profile import compute_profile
            # T1.5 — pass data_path so compute_profile auto-resolves cohort_tag
            # via BIDS participants.tsv. The CLI override (set by `easybci
            # profile set-cohort`) lives in the per-session data_profile.json
            # written by this very handler one turn ago; read any prior tag
            # so a re-inspect on the same session honors it.
            _prior_cohort: Optional[str] = None
            try:
                _sess_id = (kw.get("session_id") or args.get("_session_id") or "").strip()
                if _sess_id:
                    from easybci_lib.constants import get_easybci_home as _gh
                    _prof_path = _gh() / "sessions" / _sess_id / "data_profile.json"
                    if _prof_path.exists():
                        _prior = json.loads(_prof_path.read_text(encoding="utf-8"))
                        _prior_cohort = (_prior.get("cohort_tag") or "").strip() or None
            except Exception:
                _prior_cohort = None
            profile = compute_profile(
                data, freq,
                channels=channels,
                data_path=str(data_path),
                cli_cohort_override=_prior_cohort,
            )
            result["data_profile"] = profile.to_dict()
        except Exception as exc:
            logger.debug("Data profile computation failed: %s", exc)

    # Memory estimation for large file handling
    try:
        from easybci_lib.tools.neural_processing.preprocess.chunked import estimate_memory_requirements
        n_ch = data.shape[0] if not isinstance(data, list) and data.ndim >= 2 else 0
        dur = data.shape[-1] / freq if not isinstance(data, list) and data.ndim >= 2 and freq > 0 else 0
        mem_est = estimate_memory_requirements(
            data_path, n_channels=n_ch, frequency=freq, duration_s=dur,
        )
        if mem_est.get("needs_chunking"):
            result["memory_warning"] = mem_est
    except Exception as exc:
        logger.debug("Memory estimation failed: %s", exc)

    result["next_action"] = {
        "next_tool": "deep_inspect",
        "hint": (
            "Data loaded successfully. Call deep_inspect(data_path=...) "
            "for full profiling (per-channel stats, artifact detection, "
            "bad-channel candidates) before planning the pipeline."
        ),
    }
    _attach_dataset_context(result, data_path, then="deep_inspect")

    return cap_return(result)


def _guard_output_dir_collision(work_dir: str) -> dict | None:
    """Return an error payload if work_dir exists, is non-empty, and does NOT
    look like an EasyBCI run (finalized or in-progress); otherwise None.

    - missing / empty dir            → None (proceed)
    - has plan/pipeline_record.json  → None (finalized run; _runN archive handles it)
    - has middle_process/            → None (in-progress run; deep_inspect is
                                        called once-per-input into the SAME
                                        work_dir and is idempotent — see
                                        SKILL.md multi-input runs)
    - non-empty & unrelated files    → refuse + ask (structured error)
    """
    from pathlib import Path
    wd = Path(work_dir)
    if not wd.exists():
        return None
    try:
        entries = list(wd.iterdir())
    except OSError:
        return None
    if not entries:
        return None
    if (wd / "plan" / "pipeline_record.json").is_file():
        return None  # finalized easybci run — defer to _maybe_archive_prior_run
    if (wd / "middle_process").is_dir():
        return None  # in-progress easybci run — multi-input / re-inspect is idempotent
    return {
        "success": False,
        "error_kind": "output_dir_not_empty",
        "error": (
            f"Output directory {work_dir!r} already exists and is not empty, and "
            "does not look like a previous EasyBCI run. Refusing to write into it "
            "to avoid clobbering unrelated files."
        ),
        "fix_hint": (
            "Ask the user to confirm a different output location (pass it as "
            "output_base_dir), or to clear/rename this directory first."
        ),
    }


IMPORT_REFERENCE_SCHEMA = {
    "name": "import_reference",
    "description": (
        "Ingest a structured gold-standard preprocessing project (raw + code + "
        "config + products) into an enhanced proven-pipeline skill: skeleton "
        "steps anchored to the gold standard + adaptation_slots (per-recording "
        "recompute rules) + qc_baselines (soft baselines for later comparison). "
        "The skill is written under proven-pipelines/ and becomes recallable via "
        "match_proven_pipelines. Source data is read-only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reference_dir": {
                "type": "string",
                "description": "Root directory of the gold-standard project "
                               "(contains Code/config.json + Data/Processed/...).",
            },
            "analysis_goal": {
                "type": "string",
                "description": "Analysis goal for the resulting skill; sEEG "
                               "default is clinical_screening. Optional.",
            },
            "modality": {
                "type": "string",
                "description": "Modality override (default seeg). Optional.",
            },
            "dry_run": {
                "type": "boolean",
                "description": "When true, build+return the profile WITHOUT "
                               "writing the skill to disk. Optional.",
            },
        },
        "required": ["reference_dir"],
    },
}


REGISTER_IO_LOADER_SCHEMA = {
    "name": "register_io_loader",
    "description": (
        "Register a custom data loader for a format the built-in loaders cannot "
        "read (deep_inspect / inspect_data returned reason='unsupported_format'). "
        "Provide `source_code` for a python module exposing `matches(path) -> bool` "
        "(narrow: match only your format by extension/magic bytes) and "
        "`load(path, inspect_only=False) -> dict` returning the standard loader "
        "dict {data:(n_channels,n_samples) float32 ndarray, frequency>0, channels "
        "(len==n_channels), duration, meta{format,source_file,data_unit}}. "
        "Registration writes the loader under ~/.easybci/io_loaders/<name>.py, then "
        "AUTO-PROBES it: it dry-runs load(probe_path, inspect_only=True) and requires "
        "the result to pass validation — if that fails the loader is NOT kept and a "
        "structured error is returned for you to fix. Built-in formats always win; a "
        "plugin only fills genuine blanks. Source data is read-only. On success, "
        "re-run deep_inspect — your loader now serves every load (inspect/batch/cache)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Module name (python identifier, e.g. 'neuralynx_ncs'). "
                               "Becomes ~/.easybci/io_loaders/<name>.py.",
            },
            "source_code": {
                "type": "string",
                "description": "Full python source defining matches(path) and "
                               "load(path, inspect_only=False).",
            },
            "probe_path": {
                "type": "string",
                "description": "Path to the real file this loader should read; "
                               "registration dry-runs load() on it to verify.",
            },
        },
        "required": ["name", "source_code", "probe_path"],
    },
}


def _handle_register_io_loader(args, **kw):
    """Register + auto-probe an agent-authored IO loader plugin.

    Never raises into the agent loop. On success attaches a next_action telling
    the agent to re-run deep_inspect (touchpoint 4 of the extensible-io design).
    """
    if not isinstance(args, dict):
        return json.dumps({"success": False, "error": "invalid args"})
    name = args.get("name")
    source_code = args.get("source_code")
    probe_path = args.get("probe_path")
    if not name or not source_code or not probe_path:
        return json.dumps({
            "success": False,
            "error": "name, source_code, and probe_path are all required",
        })
    try:
        from easybci_lib.tools.neural_processing.io.loader_registry import register
        res = register(name=name, source_code=source_code, probe_path=probe_path)
    except Exception as exc:  # noqa: BLE001
        logger.exception("register_io_loader failed")
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"})

    payload = {
        "success": res.success,
        "name": res.name,
        "registered_path": res.registered_path,
        "stage": res.stage,
        "error": res.error,
        "fix_hint": res.fix_hint,
    }
    if res.success:
        payload["next_action"] = {
            "next_tool": "deep_inspect",
            "must_present": True,
            "reason": "loader_registered",
            "hint": (
                f"Loader '{res.name}' registered and probe-validated. Re-run "
                "deep_inspect on the data — it (and batch/inspect/cache) now uses "
                "your loader automatically."
            ),
        }
    return json.dumps(payload, default=str)


REGISTER_ANALYSIS_GOAL_SCHEMA = {
    "name": "register_analysis_goal",
    "description": (
        "Register a new analysis_goal for a methodology not covered by the "
        "built-in REGISTRY (classification / source_localization / "
        "feature_extraction / clinical_screening / exploratory / generic / "
        "connectivity / phase_amplitude_coupling / online_inference). The goal "
        "controls pipeline-wide flags (drop_bads / drop_nondata / notch / ICA / "
        "figures / crystallize eligibility). Registration writes "
        "~/.easybci/skills/analysis_goals/<name>.yaml, then AUTO-VALIDATES by "
        "reloading it through the third-party loader — if it does not merge "
        "cleanly the file is removed and a structured error is returned for you "
        "to fix. Built-in goals always win (you cannot shadow them). On success, "
        "re-run plan_pipeline with analysis_goal='<name>' — it is now selectable "
        "everywhere. Use this only when no built-in goal fits; prefer 'generic' "
        "when unsure."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Lowercase snake_case identifier, e.g. 'drift_tracking'.",
            },
            "description": {
                "type": "string",
                "description": "One line: what methodology this goal drives.",
            },
            "display_name": {
                "type": "object",
                "description": "Optional {\"en\": ..., \"zh\": ...} display names.",
            },
            "inject_drop_bads": {
                "type": "boolean",
                "description": "Inject drop_bads:auto into generated pipelines (default true).",
            },
            "inject_drop_nondata": {
                "type": "boolean",
                "description": "Inject drop_nondata_channels:data_only (default true). "
                               "Set false to keep all channels (e.g. connectivity).",
            },
            "allow_aggressive_notch": {"type": "boolean"},
            "allow_ica": {"type": "boolean"},
            "produces_figures": {"type": "boolean"},
            "crystallize_eligible": {"type": "boolean"},
            "notes": {"type": "string"},
            "rationale": {
                "type": "string",
                "description": "Why the built-in goals were insufficient (stored in notes).",
            },
        },
        "required": ["name", "description"],
    },
}


def _handle_register_analysis_goal(args, **kw):
    """Register an agent-authored analysis_goal (third-party yaml + TOFU).

    Mirrors register_io_loader: validate → write yaml → reload-validate →
    next_action. Never raises into the agent loop. Built-in REGISTRY always
    wins; a bad/failing yaml is removed so the dir never holds a half-registered
    goal.
    """
    import re
    if not isinstance(args, dict):
        return json.dumps({"success": False, "error": "invalid args"})
    name = (args.get("name") or "").strip()
    desc = (args.get("description") or "").strip()
    if not re.match(r"^[a-z][a-z0-9_]{0,63}$", name):
        return json.dumps({
            "success": False, "error": "invalid name",
            "fix_hint": "name must be a lowercase snake_case identifier, e.g. 'drift_tracking'",
        })
    if not desc:
        return json.dumps({
            "success": False, "error": "description required",
            "fix_hint": "one line: what methodology this goal drives",
        })
    try:
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals import (
            REGISTRY as _GOAL_REGISTRY,
        )
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals_loader import (
            load_and_merge_third_party as _merge_tp,
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"analysis_goals unavailable: {exc}"})

    if name in _GOAL_REGISTRY:
        return json.dumps({
            "success": False, "error": f"'{name}' is a builtin goal",
            "fix_hint": "builtin REGISTRY takes precedence; pick a different name",
        })

    try:
        from easybci_lib.constants import get_easybci_home
        d = get_easybci_home() / "skills" / "analysis_goals"
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": name,
            "display_name": args.get("display_name") or {"en": name, "zh": name},
            "description": desc,
            "inject_drop_bads": bool(args.get("inject_drop_bads", True)),
            "inject_drop_nondata": bool(args.get("inject_drop_nondata", True)),
            "allow_aggressive_notch": bool(args.get("allow_aggressive_notch", True)),
            "allow_ica": bool(args.get("allow_ica", True)),
            "produces_figures": bool(args.get("produces_figures", True)),
            "crystallize_eligible": bool(args.get("crystallize_eligible", True)),
            "notes": (args.get("notes") or "")
            + (f"\nrationale: {args.get('rationale')}" if args.get("rationale") else ""),
        }
        target = d / f"{name}.yaml"
        import yaml as _yaml
        target.write_text(
            _yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8"
        )
        # Validation gate: reload through the loader and require it to merge.
        # Merge into the LIVE registry so _enforce_clean_output sees the new goal
        # in the same process (previously validated against a discarded copy).
        conflicts = _merge_tp(_GOAL_REGISTRY)
        if name not in _GOAL_REGISTRY:
            target.unlink(missing_ok=True)  # do not leave a half-registered goal
            bad = next((c for c in conflicts if c.name == name), None)
            return json.dumps({
                "success": False, "stage": "validate",
                "error": bad.reason if bad else "goal did not load",
                "fix_hint": "check field types match AnalysisGoalSpec (bools/strings)",
            })
    except Exception as exc:  # noqa: BLE001
        logger.exception("register_analysis_goal failed")
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"})

    return json.dumps({
        "success": True,
        "name": name,
        "registered_path": str(target),
        "next_action": {
            "next_tool": "plan_pipeline",
            "must_present": True,
            "reason": "goal_registered",
            "hint": (
                f"analysis_goal '{name}' registered and validated. It is now "
                "selectable in plan_pipeline/propose_pipeline. Re-run planning "
                f"with analysis_goal='{name}'."
            ),
        },
    }, default=str)


def _handle_import_reference(args, **kw):
    """Dispatch reference ingest. Never raises into the agent loop."""
    if not isinstance(args, dict):
        return json.dumps({"success": False, "error": "invalid args"})
    reference_dir = args.get("reference_dir")
    if not reference_dir:
        return json.dumps({"success": False, "error": "reference_dir is required"})
    try:
        from easybci_lib.tools.neural_processing.reference.ingest import ingest_reference
        res = ingest_reference(
            reference_dir,
            analysis_goal=args.get("analysis_goal") or "clinical_screening",
            modality=args.get("modality") or "seeg",
            dry_run=bool(args.get("dry_run", False)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("import_reference failed")
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"})
    return json.dumps(res, default=str)


def _handle_deep_inspect(args, **kw):
    """Phase 1: full-data scan producing inspection_report.json.

    Validates args, calls deep_inspect, returns the result as a JSON string.
    Never raises into the agent loop — degraded paths still return success.
    """
    from easybci_lib.tools.neural_processing.io.deep_inspect import deep_inspect

    data_path = args.get("data_path")
    if not data_path:
        return json.dumps({"success": False, "error": "data_path is required"})

    output_base_dir = args.get("output_base_dir") or None
    work_dir = args.get("work_dir")
    if not work_dir:
        # No explicit work_dir: derive it. output_base_dir (if the user named a
        # location) becomes the parent; otherwise the default sits next to data.
        work_dir = resolve_work_dir(data_path, output_base_dir)
        if not work_dir:
            return json.dumps({
                "success": False,
                "error": f"data_path does not exist: {data_path!r}",
            })

    # Collision guard (refuse + ask): a non-empty target that is NOT a prior
    # easybci run must not be clobbered. Prior finalized runs are left to the
    # existing _runN archive machinery; empty / missing dirs proceed.
    _guard = _guard_output_dir_collision(work_dir)
    if _guard is not None:
        return json.dumps(_guard)

    register_source_path(data_path)
    _register_last_work_dir(work_dir)
    result = deep_inspect(
        data_path=data_path,
        work_dir=work_dir,
        sample_pct=float(args.get("sample_pct", 0.10)),
        psd_resolution_hz=float(args.get("psd_resolution_hz", 1.0)),
        max_preload_mb=int(args.get("max_preload_mb", 4096)),
        timeout_s=int(args.get("timeout_s", 300)),
        cli_subject_id=args.get("subject_id") or None,
        cli_session_id=args.get("session_id") or None,
    )
    # Additive guidance for weak models: after a successful deep_inspect the
    # next step is always plan_pipeline (which itself triggers research). This
    # reduces redundant re-inspection round-trips. Purely a hint — no control
    # flow depends on it.
    if isinstance(result, dict) and result.get("success") and "next_action" not in result:
        result["next_action"] = {
            "next_tool": "plan_pipeline",
            "hint": "Inspection complete. Decide analysis_goal+paradigm, then call plan_pipeline.",
        }
        # C-2 speculative prewarm: kick off background research for the generic
        # goal now that modality is known, so a later plan_pipeline(goal=generic)
        # hits a warm SearchCache instead of blocking. Only prewarms the generic
        # key (paradigm/goal aren't known yet); a specific goal simply misses and
        # runs normally (or backgrounds via C-1). Best-effort, never fatal.
        try:
            _fp = (result.get("report") or {}).get("fingerprint") or {}
            _modality = _fp.get("modality") or "unknown"
            if _modality and _modality != "unknown" and _research_preprocessing_available()[0]:
                _prewarm_args = _build_research_question({
                    "modality": _modality,
                    "paradigm": "general",
                    "analysis_goal": "generic",
                    "fingerprint": {
                        "n_channels": _fp.get("n_channels"),
                        "frequency_hz": _fp.get("sampling_freq_hz"),
                    },
                })
                if _research_cache_probe(_prewarm_args) is None:
                    _start_background_research(_prewarm_args)
        except Exception as _exc:  # noqa: BLE001 — prewarm must never break inspect
            logger.debug("deep_inspect research prewarm skipped: %s", _exc)
    if isinstance(result, dict) and result.get("success"):
        _attach_dataset_context(result, data_path, then="plan_pipeline", work_dir=work_dir)
    return cap_return(result)


def _handle_inspect_detail(args, **kw):
    """On-demand detail retrieval for data omitted from compact tool returns."""
    work_dir = args.get("work_dir")
    aspect = args.get("aspect")
    name_filter = args.get("filter") or ""

    if not work_dir or not aspect:
        return json.dumps({"success": False, "error": "work_dir and aspect are required"})

    work_path = Path(work_dir)
    if not work_path.is_dir():
        return json.dumps({"success": False, "error": f"work_dir not found: {work_dir}"})

    if aspect == "channel_stats":
        report_path = work_path / "middle_process" / "inspection_report.json"
        if not report_path.is_file():
            return json.dumps({"success": False, "error": "inspection_report.json not found"})
        from easybci_lib.tools.neural_processing.io.inspection_report import load_inspection_report
        from dataclasses import asdict as _asdict
        report = load_inspection_report(report_path)
        stats = [_asdict(c) for c in report.channel_stats]
        if name_filter:
            import re
            pat = re.compile(name_filter, re.IGNORECASE)
            stats = [s for s in stats if pat.search(s["name"])]
        return json.dumps({"success": True, "aspect": "channel_stats",
                           "count": len(stats), "channel_stats": stats})

    elif aspect == "events":
        report_path = work_path / "middle_process" / "inspection_report.json"
        if not report_path.is_file():
            return json.dumps({"success": False, "error": "inspection_report.json not found"})
        from easybci_lib.tools.neural_processing.io.inspection_report import load_inspection_report
        report = load_inspection_report(report_path)
        if report.events_summary:
            from dataclasses import asdict as _asdict
            return json.dumps({"success": True, "aspect": "events",
                               "events_summary": _asdict(report.events_summary)})
        return json.dumps({"success": True, "aspect": "events", "events_summary": None})

    elif aspect == "proven_matches":
        return json.dumps({"success": False,
                           "error": "proven_matches detail is available in suggest_pipeline return"})

    return json.dumps({"success": False, "error": f"unknown aspect: {aspect}"})

def _staged_proposal_steps(envelope: dict) -> list:
    """Extract the ``steps`` list from a staged proposal envelope.

    The evidence-driven envelope carries the full proposal JSON text under
    ``plan_files["proposal.json"]``; parse it and return ``steps`` (each a
    dict with operator/method/params/param_evidence). Returns [] when the
    envelope is the legacy form or steps can't be recovered.
    """
    try:
        plan_files = envelope.get("plan_files") or {}
        raw = plan_files.get("proposal.json")
        if not isinstance(raw, str):
            return []
        proposal = json.loads(raw)
        steps = proposal.get("steps")
        return steps if isinstance(steps, list) else []
    except (ValueError, TypeError, AttributeError):
        return []


def _staged_step_operators(envelope: dict) -> list:
    """Ordered operator names of the staged proposal (presentation baseline)."""
    ops = []
    for s in _staged_proposal_steps(envelope):
        if isinstance(s, dict):
            op = s.get("operator")
            if op:
                ops.append(str(op))
    return ops


def _render_staged_pipeline(envelope: dict) -> str:
    """Produce a ready-to-paste, full pipeline rendering for the user.

    Prefers the already-rendered ``plan_files["reasoning.md"]`` (per-step +
    per-parameter evidence). Falls back to a compact per-step render from the
    structured steps via the terminal renderer, then to a bare operator list.
    """
    plan_files = envelope.get("plan_files") or {}
    reasoning = plan_files.get("reasoning.md")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    # Legacy (string-step) proposals do not pre-render reasoning.md; their
    # dataset-understanding / epoch-window sections lead the fallback render.
    _du_md = plan_files.get("dataset_understanding.md") or ""
    steps = _staged_proposal_steps(envelope)
    if steps:
        try:
            from easybci_cli.evidence_render import render_proposal
            evidence_per_step = [
                (s.get("param_evidence") or {}) if isinstance(s, dict) else {}
                for s in steps
            ]
            rendered = render_proposal(steps, evidence_per_step)
            if rendered and rendered.strip():
                return _du_md + rendered
        except Exception:  # noqa: BLE001 — renderer is best-effort
            pass
        # Bare fallback: numbered operator + params list.
        lines = []
        for i, s in enumerate(steps, 1):
            if not isinstance(s, dict):
                continue
            lines.append(f"Step {i} — {s.get('operator','?')}  params={s.get('params', {})}")
        if lines:
            return _du_md + "\n".join(lines)
    return _du_md + "(no structured steps found in staged proposal)"


def _handle_mark_proposal_confirmed(args, **kw):
    """Phase 1 → Phase 2 hand-off: confirms a staged proposal and materializes
    the post-confirmation deliverable.

    On ``confirm``, reads ``<work_dir>/middle_process/proposal.staged.json``
    (written by propose_pipeline), materializes the files it carries — plan/
    side files (proposal.json, goal.json, web_evidence.json, optionally
    reasoning.md) and root-level files (pipeline.yaml for the legacy step
    form) — then writes the proposal.confirmed marker and clears
    autofix_state.json so Phase 2 starts with a clean attempt budget per
    stage. plan/ does not exist on disk until this moment.

    On ``abort``, cleans both the marker and the staged envelope so a
    future run starts from scratch. On ``modify``, cleans the marker only;
    the staged envelope persists so the next propose_pipeline call revises it
    in place (overwrites it) — a same-stage revision, not a step back to
    planning. The pipeline is linear; there is no return to an earlier stage.
    """
    from datetime import datetime as _dt
    work_dir = args.get("work_dir")
    user_decision = args.get("user_decision")
    if not work_dir:
        return json.dumps({"success": False, "error": "work_dir is required"})
    if user_decision not in ("confirm", "modify", "abort"):
        return json.dumps({
            "success": False,
            "error": "user_decision must be one of: confirm, modify, abort",
        })
    work_dir_path = Path(work_dir)
    middle = work_dir_path / "middle_process"
    middle.mkdir(parents=True, exist_ok=True)
    marker = middle / "proposal.confirmed"
    autofix_state = middle / "autofix_state.json"
    staged = middle / "proposal.staged.json"

    if user_decision == "confirm":
        # Read the staged envelope — without it there is nothing to confirm.
        if not staged.is_file():
            return json.dumps({
                "success": False,
                "error": (
                    f"no staged proposal at {staged} — call propose_pipeline "
                    "before mark_proposal_confirmed(user_decision='confirm')."
                ),
            })
        try:
            envelope = json.loads(staged.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return json.dumps({
                "success": False,
                "error": f"failed to read staged proposal: {exc!r}",
            })
        if not isinstance(envelope, dict):
            return json.dumps({
                "success": False,
                "error": "staged proposal envelope is not a JSON object",
            })

        _bad = _check_runnable(_staged_proposal_steps(envelope))
        if _bad:
            _env = _non_runnable_envelope(_bad, tool="propose_pipeline")
            _env["error"] = "Cannot confirm: " + _env["error"]
            return json.dumps(_env, ensure_ascii=False)

        # ── Presentation guard (code-enforced Step-7 gate) ──────────────────
        # The FULL pipeline (every step + rationale) MUST be shown to the user
        # before confirmation. We cannot read chat history from here, so the
        # LLM must PROVE it presented by passing presented_steps=[operators...].
        # We compare against the staged proposal's real steps. Mismatch/empty →
        # reject and hand back a ready-to-paste rendering so the LLM shows it
        # and retries. Works identically in CLI and WebUI (no clarify/SSE dep).
        _baseline_ops = _staged_step_operators(envelope)
        if _baseline_ops:  # only guard when the envelope actually carries steps
            _presented = args.get("presented_steps")
            _norm_presented = [
                str(s).strip().lower() for s in _presented
            ] if isinstance(_presented, list) else []
            _norm_baseline = [str(o).strip().lower() for o in _baseline_ops]
            if _norm_presented != _norm_baseline:
                return json.dumps({
                    "success": False,
                    "guard": "presentation_required",
                    "error": (
                        "Cannot confirm: you must present the COMPLETE pipeline "
                        "(all "
                        f"{len(_baseline_ops)} steps, each with its rationale) to "
                        "the user for review BEFORE confirming, and pass "
                        "presented_steps matching the proposal's operators. "
                        + (
                            f"Got presented_steps={_norm_presented!r}, "
                            f"expected {_norm_baseline!r}."
                            if _norm_presented else
                            "presented_steps was missing or empty."
                        )
                    ),
                    "expected_steps": list(_baseline_ops),
                    "rendered_pipeline": _render_staged_pipeline(envelope),
                    "fix_hint": (
                        "1) Show the user the FULL pipeline above (rendered_pipeline) "
                        "verbatim — every step with operator, params and rationale — "
                        "and ask them to confirm / modify / abort. "
                        "2) Only after they respond, call mark_proposal_confirmed "
                        "again with presented_steps set to the exact ordered list of "
                        "operators shown (expected_steps)."
                    ),
                }, ensure_ascii=False)

        _ds = None
        if envelope.get("decoder_search_defaults") is not None and _search_defaults is not None:
            try:
                _ds = _search_defaults.merge_settings(envelope["decoder_search_defaults"],
                                                      args.get("decoder_search"))
            except (TypeError, ValueError) as exc:
                return json.dumps({"success": False, "field": "decoder_search", "error": str(exc),
                                   "decoder_search_defaults": envelope["decoder_search_defaults"]},
                                  ensure_ascii=False)

        materialized: list = []

        # Root-level files (pipeline.yaml for the legacy form).
        root_files = envelope.get("root_files") or {}
        if isinstance(root_files, dict):
            for relname, content in root_files.items():
                if not isinstance(relname, str) or not isinstance(content, str):
                    continue
                target = work_dir_path / relname
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                materialized.append(relname)

        # plan/* files — this is the moment plan/ first appears on disk.
        plan_dir = work_dir_path / "plan"
        plan_files = envelope.get("plan_files") or {}
        if isinstance(plan_files, dict) and plan_files:
            plan_dir.mkdir(parents=True, exist_ok=True)
            for relname, content in plan_files.items():
                if not isinstance(relname, str) or not isinstance(content, str):
                    continue
                target = plan_dir / relname
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                materialized.append(f"plan/{relname}")

        marker.write_text(
            json.dumps({
                "user_decision": "confirm",
                "proposal_summary": args.get("proposal_summary", ""),
                "confirmed_at": _dt.utcnow().isoformat(timespec="seconds"),
                "envelope_kind": envelope.get("kind", "unknown"),
                "analysis_goal": envelope.get("analysis_goal") or "generic",
                "scenario": envelope.get("scenario") or "research",
                "deliverables": envelope.get("deliverables") or ["preprocessed"],
                "segment_duration": envelope.get("segment_duration"),
                "stride": envelope.get("stride"),
                "epoch_window": envelope.get("epoch_window"),
                "trial_labels": envelope.get("trial_labels"),
                "epoch_window_source": envelope.get("epoch_window_source"),
                "epoch_window_evidence": envelope.get("epoch_window_evidence"),
                "dataset_quality": envelope.get("dataset_quality"),
                "algorithm": envelope.get("algorithm"),
                "validation_scenario": envelope.get("validation_scenario"),
                "deliverables_reason": envelope.get("deliverables_reason"),
                "decoder_search": _ds,
                "materialized": materialized,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if autofix_state.exists():
            autofix_state.unlink()
        global _PHASE1_COMPACT_REQUESTED
        _PHASE1_COMPACT_REQUESTED = True
        _search_next = bool(_ds and _ds.get("enabled"))
        return json.dumps({
            "success": True,
            "marker_written": True,
            "materialized": materialized,
            "plan_dir": str(plan_dir),
            **({"decoder_search": _ds} if _ds else {}),
            "next_action": ({
                "next_tool": "optimize_pipeline_for_decoder",
                "hint": ("Call optimize_pipeline_for_decoder(work_dir='" + str(work_dir) + "') and keep calling "
                         "it while it returns in_progress. It runs the confirmed search settings to the end and "
                         "adopts the result itself — do not ask the user about mode, budget or adoption."),
            } if _search_next else {
                "next_tool": "generate_code",
                "hint": (
                    "Call generate_code(work_dir='" + str(work_dir) + "') to "
                    "generate the preprocessing scripts. All parameters are "
                    "already saved in proposal.confirmed — do NOT read source "
                    "code or inspect internal implementation."
                ),
            }),
        }, ensure_ascii=False)

    if user_decision == "abort":
        if marker.exists():
            marker.unlink()
        # On abort the staged envelope is no longer relevant — drop it so a
        # later run is not surprised by a stale proposal from this session.
        if staged.exists():
            staged.unlink()
        # The confirmed algorithm profile goes too: a new define_decoder → plan
        # must not be served the aborted one.
        if _decoder_profile is not None:
            (work_dir_path / "plan" / _decoder_profile.PLAN_NAME).unlink(missing_ok=True)
        return json.dumps({
            "success": True, "marker_written": False, "aborted": True,
        })

    # modify → revise the proposal in place: keep staged.json so the next
    # propose_pipeline call overwrites it with the adjusted proposal, then
    # re-present for confirmation. This is NOT a step back to planning — the
    # flow is linear. Clear any stale confirmation marker so the agent cannot
    # accidentally trip the Phase 2 gate with a previous confirmation.
    if marker.exists():
        marker.unlink()
    return json.dumps({
        "success": True,
        "marker_written": False,
        "next_action": (
            "Revise the requested step(s) and call propose_pipeline again to "
            "overwrite the staged proposal in place, then re-present the full "
            "pipeline for confirmation. Do not re-run inspection or re-plan."
        ),
    }, ensure_ascii=False)


def _handle_revise_proposal(args, **kw):
    """Revise confirmed pipeline steps in place — user-driven modification.

    Updates plan/proposal.json, purges code/ to force regeneration, writes
    an audit trail to middle_process/revision_history.jsonl.
    """
    from datetime import datetime as _dt
    from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
        normalize_steps as _normalize_steps,
    )

    work_dir = args.get("work_dir") or ""
    if not work_dir:
        return json.dumps({
            "success": False,
            "error": "revise_proposal requires work_dir.",
        })
    work_dir = Path(work_dir)
    if not work_dir.is_dir():
        return json.dumps({
            "success": False,
            "error": f"work_dir does not exist: {work_dir}",
        })

    marker = work_dir / "middle_process" / "proposal.confirmed"
    if not marker.is_file():
        if (work_dir / "plan" / "pipeline_record.json").is_file():
            # Exported before export_repo kept the run state in middle_process/.
            return json.dumps({
                "success": False,
                "code": "run_state_removed",
                "error": ("This work dir was exported by an older EasyBCI that deleted middle_process/ "
                          "(confirm marker, routing table, inspection), so its plan cannot be revised in place."),
                "fix_hint": ("Tell the user. To apply the change, start a new run on a NEW work dir "
                             "(e.g. <name>_v2_preprocess_work_dir): scan_dataset_quality / deep_inspect → "
                             "(define_decoder) → plan_pipeline with the revised steps → confirm. Do not "
                             "re-run tools on this work dir — it is finished and would be archived."),
            }, ensure_ascii=False)
        return json.dumps({
            "success": False,
            "error": (
                "No proposal.confirmed marker — the proposal has not been "
                "confirmed yet. Use propose_pipeline → mark_proposal_confirmed "
                "first, then call revise_proposal to modify."
            ),
        })

    proposal_path = work_dir / "plan" / "proposal.json"
    if not proposal_path.is_file():
        return json.dumps({
            "success": False,
            "error": f"plan/proposal.json missing at {proposal_path}.",
        })

    new_steps = args.get("steps")
    if not isinstance(new_steps, list) or not new_steps:
        return json.dumps({
            "success": False,
            "error": "steps must be a non-empty list of strings.",
        })
    revision_reason = args.get("revision_reason") or ""
    _new_window = None
    if args.get("epoch_window") is not None:
        _new_window = _normalize_epoch_window(args.get("epoch_window"))
        if _new_window is None:
            return json.dumps({
                "success": False,
                "field": "epoch_window",
                "error": f"epoch_window must be [tmin, tmax] with tmax > tmin, got {args.get('epoch_window')!r}",
            })
    _basis = args.get("epoch_window_basis") if isinstance(args.get("epoch_window_basis"), dict) else {}
    _new_labels = normalize_trial_labels(args.get("trial_labels")) if "trial_labels" in args else None

    _bad = _check_runnable(new_steps)
    if _bad:
        return json.dumps(
            _non_runnable_envelope(_bad, tool="revise_proposal"), ensure_ascii=False,
        )

    try:
        normalized, warnings = _normalize_steps(
            [_step_to_string(s) for s in new_steps],
        )
    except Exception as exc:
        return json.dumps({
            "success": False,
            "error": f"Step validation failed: {exc}",
            "fix_hint": (
                "Ensure every step uses a canonical operator name "
                "(e.g. 'notch:50', 'bandpass:1,40', 'resample:256'). "
                "Run normalize_steps on the list to see which step failed."
            ),
        })

    try:
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return json.dumps({
            "success": False,
            "error": f"Failed to read proposal.json: {exc!r}",
        })

    # Same goal-driven cleanup as propose_pipeline, so a revised plan is
    # delivered (and searched) with the steps the rules add.
    _requested = list(normalized)
    normalized = [_step_to_string(s) for s in _clean_output(
        normalized, analysis_goal=proposal.get("analysis_goal"),
        final_channels=_scan_final_channels(work_dir))]
    _cleanup_applied = _cleanup_was_appended(_requested, normalized)

    old_steps = proposal.get("steps", [])
    old_window = proposal.get("epoch_window")
    old_labels = proposal.get("trial_labels")
    _alg = _algorithm_plan({}, work_dir, normalized, analysis_goal=proposal.get("analysis_goal"),
                           modality=proposal.get("modality"),
                           epoch_window=_new_window if _new_window is not None else old_window,
                           tool="revise_proposal")
    if _alg["rejection"]:
        return json.dumps(_alg["rejection"], ensure_ascii=False)
    if _alg["block"]:
        proposal["algorithm_contract"] = _alg["block"]

    proposal["steps"] = [
        {
            "operator": s.split(":")[0] if ":" in s else s,
            "method": "",
            "params": {"raw": s.split(":", 1)[1]} if ":" in s else {},
            "param_evidence": {},
        }
        for s in normalized
    ]
    if _new_window is not None:
        proposal["epoch_window"] = _new_window
        proposal["epoch_window_source"] = str(_basis.get("source") or "user")
        proposal["epoch_window_evidence"] = str(_basis.get("evidence") or revision_reason)
    if "trial_labels" in args:
        proposal["trial_labels"] = _new_labels

    proposal_path.write_text(
        json.dumps(proposal, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    try:
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        marker_data = {}
    marker_data["revised_at"] = _dt.utcnow().isoformat(timespec="microseconds")  # vs pipeline_record.exported_at
    marker_data["revision_reason"] = revision_reason
    if _new_window is not None:
        marker_data["epoch_window"] = _new_window
        marker_data["epoch_window_source"] = proposal["epoch_window_source"]
        marker_data["epoch_window_evidence"] = proposal["epoch_window_evidence"]
    if "trial_labels" in args:
        marker_data["trial_labels"] = _new_labels
    _ds_preview = _recompute_search_settings(work_dir, marker_data, normalized, proposal)
    marker.write_text(
        json.dumps(marker_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    code_dir = _layout_code_dir(work_dir)
    deleted_files: list = []
    if code_dir.is_dir():
        archive_dir = work_dir / "middle_process" / "code"
        archive_dir.mkdir(parents=True, exist_ok=True)
        ts = _dt.now().strftime("%Y%m%d_%H%M%S")
        for f in code_dir.iterdir():
            if f.is_file() and f.suffix == ".py":
                f.rename(archive_dir / f"{f.stem}_pre_revision_{ts}{f.suffix}")
                deleted_files.append(f.name)

    # Clear stale pipeline output so generate_code / preprocess_neural guards
    # (which check for NWB existence) allow the fresh run after revision.
    import shutil as _shutil
    pre_out = work_dir / "preprocessed_output" / "preprocessed"
    if pre_out.is_dir() and any(pre_out.rglob("*.nwb")):
        archive_dir.mkdir(parents=True, exist_ok=True)
        _shutil.move(str(pre_out), str(archive_dir / f"preprocessed_pre_revision_{ts}"))

    # Clear autofix state — the revision resets all counters.
    _autofix_state_path(str(work_dir)).unlink(missing_ok=True)

    audit_entry = {
        "revised_at": _dt.utcnow().isoformat(timespec="seconds"),
        "reason": revision_reason,
        "old_steps": old_steps,
        "new_steps": normalized,
        "old_epoch_window": old_window,
        "new_epoch_window": _new_window if _new_window is not None else old_window,
        "old_trial_labels": old_labels,
        "new_trial_labels": proposal.get("trial_labels"),
        "archived_code": deleted_files,
    }
    history_path = work_dir / "middle_process" / "revision_history.jsonl"
    with open(history_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")

    payload = {
        "success": True,
        "revised_steps": normalized,
        "epoch_window": proposal.get("epoch_window"),
        "archived_code": deleted_files,
        "next_action": (
            "Call generate_code to regenerate the code bundle with the "
            "revised steps. The B4 guard will read the updated "
            "plan/proposal.json — no bypass needed."
        ),
    }
    if warnings:
        payload["step_warnings"] = warnings
    if _cleanup_applied:
        _asked = set(_requested)
        payload["output_cleanup_applied"] = True
        payload["system_inserted"] = [
            {"step": s, "reason": _inserted_step_reason(s, analysis_goal=proposal.get("analysis_goal"))}
            for s in normalized if s not in _asked]
    _oc = _ocular_block({}, work_dir, normalized, analysis_goal=proposal.get("analysis_goal"),
                        modality=proposal.get("modality"), paradigm=proposal.get("paradigm"))
    if _oc:
        payload["ocular_artifact"] = _oc
    _dq = _dataset_quality_block(work_dir, normalized)
    if _dq:
        payload["dataset_quality"] = _dq
    _attach_algorithm(payload, _alg)
    if _ds_preview is not None:
        payload["decoder_search_defaults"] = _ds_preview
        payload["decoder_search"] = marker_data.get("decoder_search")
    return json.dumps(payload, ensure_ascii=False)


def _recompute_search_settings(work_dir: Path, marker_data: dict, steps: list, proposal: dict) -> Optional[dict]:
    """Refresh the frozen search settings for revised steps / window, before the search starts.

    Fields the user set themselves are kept (a dimension the new plan no
    longer has is dropped from that override). Updates ``marker_data`` in
    place; returns the new preview, or None when nothing was recomputed.
    """
    old = marker_data.get("decoder_search")
    if not isinstance(old, dict) or _search_defaults is None or _decoder_profile is None:
        return None
    if (work_dir / "middle_process" / "search" / "config.json").is_file():
        return None
    prev = _search_defaults.preview(
        work_dir=work_dir, steps=steps, epoch_window=marker_data.get("epoch_window"),
        profile=_decoder_profile.load_profile(work_dir), report=_inspection_report_dict({}, work_dir),
        modality=proposal.get("modality") or "", goal=proposal.get("analysis_goal") or "generic",
        final_channels=_scan_final_channels(work_dir),
        trial_labels=normalize_trial_labels(marker_data.get("trial_labels")))
    keep = {k: old[k] for k in old.get("user_set") or [] if k in old}
    if "enabled" in old and not old.get("enabled"):
        keep["enabled"] = False
    try:
        marker_data["decoder_search"] = _search_defaults.merge_settings(prev, keep)
    except ValueError:
        keep.pop("dimensions", None)
        marker_data["decoder_search"] = _search_defaults.merge_settings(prev, keep)
    return prev


def _directory_next_action(directory: str, n_files: int) -> dict:
    if n_files < 2:
        return {"next_tool": "deep_inspect",
                "hint": "Call deep_inspect on the file, then plan_pipeline."}
    return {"next_tool": "scan_dataset_quality", "data_dir": directory,
            "hint": (f"Directory contains {n_files} signal files. Run scan_dataset_quality "
                     "once (all files, LLM-free) — it judges channels and subjects across the "
                     "dataset and returns the representative file for deep_inspect.")}


def _handle_inspect_directory(directory: str, args: dict, kw: dict) -> str:
    """Handle inspect when input is a directory — uses sampling for large datasets.

    Strategy:
    - If <= 10 signal files: inspect all individually
    - If > 10: inspect one representative sample, generate Dataset Fingerprint
    """
    from easybci_lib.tools.neural_processing.io.loader import load_neural
    from easybci_lib.tools.neural_processing.preprocess.memory_strategy import should_use_sampling
    import numpy as np

    signal_files = _scan_directory_for_signals(directory)
    if not signal_files:
        return json.dumps({
            "success": False,
            "error": f"No recognized neural signal files found in {directory}",
            "directory": directory,
        })

    modality = args.get("modality", "auto")
    n_files = len(signal_files)

    try:
        from easybci_lib.tools.neural_processing.io.sidecar_detector import detect_sidecar_files
        # Use first file to get sidecar context for the whole directory
        sidecar_result = detect_sidecar_files(signal_files[0])
    except Exception:
        sidecar_result = {"sidecar_files": [], "data_type": "signal-only", "relationships": {}}

    # Decide: full inspect vs sampling
    use_sampling = should_use_sampling(signal_files)

    if not use_sampling:
        # Small directory: inspect all files individually
        inspections = []
        for fpath in signal_files:
            register_source_path(fpath)
            try:
                data_dict = load_neural(fpath, modality=modality, inspect_only=True)
                data = data_dict["data"]
                freq = data_dict.get("frequency", 0)
                channels = data_dict.get("channels", [])
                n_channels = data_dict.get("meta", {}).get("n_channels") or (
                    data.shape[0] if hasattr(data, "ndim") and data.ndim >= 2 else 1
                )
                inspections.append({
                    "file": fpath,
                    "n_channels": int(n_channels),
                    "frequency_hz": float(freq),
                    "channels_preview": channels[:8],
                })
            except Exception as exc:
                # Loader errors can embed whole arrays / file dumps; keep the
                # per-file entry short so a directory of failures stays small.
                _msg = f"{type(exc).__name__}: {exc}"
                inspections.append({
                    "file": fpath,
                    "error": _msg if len(_msg) <= 300 else _msg[:300] + f"… [+{len(_msg) - 300} chars]",
                })

        payload = {
            "success": True,
            "mode": "full_directory",
            "directory": directory,
            "n_signal_files": n_files,
            "inspections": inspections,
            "sidecar_files": sidecar_result.get("sidecar_files", []),
            "data_type": sidecar_result.get("data_type", "signal-only"),
            "next_action": _directory_next_action(directory, n_files),
        }
        _attach_dataset_context(payload, directory,
                                then="scan_dataset_quality" if n_files >= 2 else "deep_inspect")
        return cap_return(payload)

    # Large directory: sampling mode — inspect one representative
    sample_path = signal_files[0]
    register_source_path(sample_path)

    try:
        data_dict = load_neural(sample_path, modality=modality, inspect_only=True)
    except Exception as exc:
        _msg = str(exc)
        return json.dumps({
            "success": False,
            "error": f"Failed to inspect sample file {sample_path}: "
                     + (_msg if len(_msg) <= 300 else _msg[:300] + "…"),
            "directory": directory,
            "n_signal_files": n_files,
        })

    data = data_dict["data"]
    freq = data_dict.get("frequency", 0)
    channels = data_dict.get("channels", [])
    meta = data_dict.get("meta", {})

    if isinstance(data, list):
        n_channels = len(data)
        n_samples = sum(len(t) for t in data)
        duration_s = data_dict.get("duration", 0)
    else:
        n_channels = meta.get("n_channels") or (data.shape[0] if data.ndim >= 2 else 1)
        n_samples = meta.get("n_samples_total") or meta.get("n_samples") or data.shape[-1]
        duration_s = data_dict.get("duration") or (n_samples / freq if freq > 0 else 0)

    # Estimate total size across all files
    try:
        from easybci_lib.tools.neural_processing.preprocess.memory_strategy import compute_execution_strategy
        strategy = compute_execution_strategy(
            signal_files, n_channels=int(n_channels), frequency=float(freq), duration_s=float(duration_s)
        )
        batch_strategy = {
            "mode": strategy.mode,
            "max_workers": strategy.max_workers,
            "estimated_per_file_mb": round(strategy.estimated_per_file_mb, 1),
            "total_estimated_mb": round(strategy.total_estimated_mb, 1),
            "reason": strategy.reason,
        }
    except Exception:
        batch_strategy = None

    # Dataset fingerprint — derived from the sample
    dataset_fingerprint = {
        "sample_file": sample_path,
        "format": Path(sample_path).suffix.lower(),
        "n_channels": int(n_channels),
        "frequency_hz": float(freq),
        "duration_seconds": round(float(duration_s), 2),
        "modality": data_dict.get("modality", modality),
        "channels_preview": channels[:16],
    }

    # Label type detection on sample
    try:
        from easybci_lib.tools.neural_processing.io.label_classifier import classify_label_type
        label_info = classify_label_type(meta, sidecar_result)
        dataset_fingerprint["label_type"] = label_info.get("type", "none")
        dataset_fingerprint["label_source"] = label_info.get("source", "")
    except Exception:
        dataset_fingerprint["label_type"] = "none"

    payload = {
        "success": True,
        "mode": "sampling",
        "directory": directory,
        "n_signal_files": n_files,
        "sampled_from": sample_path,
        "dataset_fingerprint": dataset_fingerprint,
        "sidecar_files": sidecar_result.get("sidecar_files", []),
        "data_type": sidecar_result.get("data_type", "signal-only"),
        "batch_strategy": batch_strategy,
        "all_signal_files": signal_files[:50],  # cap listing at 50
        "note": (
            f"Sampled 1 of {n_files} files. Dataset appears homogeneous "
            f"({dataset_fingerprint['format']}, {n_channels}ch, {freq}Hz). "
            f"Confirm this fingerprint applies to all files before proceeding with batch processing."
        ),
        "next_action": _directory_next_action(directory, n_files),
    }
    _attach_dataset_context(payload, directory,
                            then="scan_dataset_quality" if n_files >= 2 else "deep_inspect")
    return cap_return(payload)


def _resolve_analysis_goal_for_run(args: dict, work_dir: str) -> str:
    """Resolve `analysis_goal` for the actual-execution path.

    Priority: explicit args > plan/goal.json side file (written by
    propose_pipeline) > "generic". The fallback matches the schema default so
    `_enforce_clean_output` can validate without raising and the run-time
    enforcement always agrees with what the plan/pipeline_record path applied.
    """
    from pathlib import Path as _Path

    goal = args.get("analysis_goal")
    if isinstance(goal, str) and goal.strip():
        return goal.strip()
    if work_dir:
        side = _Path(work_dir) / "plan" / "goal.json"
        if side.exists():
            try:
                payload = json.loads(side.read_text(encoding="utf-8"))
                cand = payload.get("analysis_goal")
                if isinstance(cand, str) and cand.strip():
                    return cand.strip()
            except (OSError, json.JSONDecodeError):
                pass
    return "generic"


def _script_header_matches(script_path: Path, *, steps: list, analysis_goal: str) -> bool:
    """See ``codegen.generator.script_header_matches``."""
    from easybci_lib.tools.neural_processing.codegen.generator import script_header_matches
    return script_header_matches(script_path, steps=steps, analysis_goal=analysis_goal)


def _script_has_version_marker(script_path: Path) -> bool:
    """See ``codegen.generator.script_has_version_marker``."""
    from easybci_lib.tools.neural_processing.codegen.generator import script_has_version_marker
    return script_has_version_marker(script_path)


def _inject_nwb_banners(work_dir: Path) -> None:
    """Prepend NWB-related banners to plan/reasoning.md when applicable.

    Banner A (downgrade, Spec § 6.2): ``middle_process/format_downgrade.json``
        exists — the pipeline.py runtime fell back to .pkl because pynwb
        wasn't available.

    (Banner B — "non-invasive saved as NWB per user override" — was removed
    when NWB became the universal default for preprocessed/ output; that
    case is no longer noteworthy.)
    """
    reasoning_md = work_dir / "plan" / "reasoning.md"
    if not reasoning_md.is_file():
        return

    banner_a = ""

    # Banner A — runtime downgrade.
    downgrade_path = work_dir / "middle_process" / "format_downgrade.json"
    if downgrade_path.is_file():
        try:
            info = json.loads(downgrade_path.read_text(encoding="utf-8"))
        except Exception:
            info = {}
        requested = info.get("requested", "?")
        actual = info.get("actual", "?")
        banner_a = (
            f"⚠️ **Output format downgraded**: requested `{requested}` but "
            f"`pynwb` is not available on the execution environment. "
            f"Saved as `.{actual}` instead.\n\n"
            f"To enable NWB output, install `pynwb==3.1.3` and `hdmf==4.3.1` "
            f"in the active venv (or set `security.allow_lazy_installs: true`).\n\n"
        )

    if not banner_a:
        return

    existing = reasoning_md.read_text(encoding="utf-8")
    if "Output format downgraded" not in existing:
        reasoning_md.write_text(banner_a + existing, encoding="utf-8")


def _handle_preprocess_neural(args, **kw):
    """Adapted: ensure code/pipeline.py exists matching the requested steps,
    then run it as subprocess. Returns success+status sidecar or structured
    error report; never raises into the agent loop.

    Normalizes ``work_dir`` to an absolute path so CLI/gateway/sandbox
    produce identical artifacts regardless of the caller's cwd. After the
    inner handler returns, runs ``verify_layout_strict`` on the resulting
    work_dir — if the layout violates the mini-repo contract (missing
    required dirs or 'unknown' husk fields in plan/proposal.json), the
    success envelope is replaced with an error envelope so the agent /
    SSE relay shows the failure instead of writing a half-broken repo.
    """
    if isinstance(args, dict):
        wd = args.get("work_dir")
        if wd:
            try:
                args = {**args, "work_dir": str(Path(wd).expanduser().resolve())}
            except (OSError, RuntimeError) as exc:
                logger.warning("work_dir resolve failed for %r: %s", wd, exc)

    # Retry hygiene: if a previous attempt on this stage failed, sweep its partial
    # outputs so the new attempt starts from a clean state. First-attempt is a no-op.
    try:
        _wd = _resolve_work_dir_from_args(args)
        if _wd is not None:
            # _read_autofix_state takes a str work_dir and returns the whole state;
            # index the per-stage record to read this stage's attempts.
            _state = _read_autofix_state(str(_wd))
            _rec = (_state or {}).get("preprocess_neural") or {}
            if int(_rec.get("attempts", 0)) > 0:
                from easybci_lib.tools.neural_processing.export.layout_repair import (
                    sweep_failed_partials,
                )
                _sweep_result = sweep_failed_partials(_wd, "preprocess_neural")
                if _sweep_result.get("moved_files"):
                    logger.info(
                        "swept %d partial file(s) from previous preprocess_neural retry to %s",
                        len(_sweep_result["moved_files"]),
                        _sweep_result.get("target_dir"),
                    )
    except Exception:  # never let hygiene break the tool
        logger.exception("sweep_failed_partials failed for preprocess_neural — ignoring")

    _steps_for_progress = (args or {}).get("steps", []) if isinstance(args, dict) else []

    # Compute a coarse fingerprint from args so ETA can hit history.
    _operator_repr = None
    _fp_hash = None
    if isinstance(args, dict) and _steps_for_progress:
        try:
            from easybci_lib.tools.neural_processing.progress.fingerprint import coarse_fingerprint
            _first = _steps_for_progress[0]
            _operator_repr = (_first.get("operator") if isinstance(_first, dict) else None) or "pipeline"
            _di = args.get("data_info") or {}
            _modality = (args.get("modality") or _di.get("modality") or "unknown")
            _n_ch = int(_di.get("n_channels", 0) or 0)
            _sfreq = float(_di.get("sampling_rate", 0) or _di.get("sfreq", 0) or 0.0)
            _dur = float(_di.get("duration_seconds", 0) or _di.get("duration_s", 0) or 0.0)
            _fp_hash = coarse_fingerprint(
                modality=str(_modality),
                n_channels=_n_ch,
                frequency_hz=_sfreq,
                duration_s=_dur,
            )
        except Exception as _fp_exc:
            logger.debug("coarse_fingerprint failed: %s", _fp_exc)

    start_stage_if_active(
        "preprocess",
        sub_total=len(_steps_for_progress) or None,
        with_daemon=True,
        operator=_operator_repr,
        fingerprint_hash=_fp_hash,
    )
    try:
        result = _do_handle_preprocess_neural(args, **kw)
    finally:
        end_stage_if_active(with_daemon=True)

    # Hard-constraint verify on success envelopes — see Task 3 plan.
    try:
        return _verify_preprocess_result_envelope(result)
    except Exception as _v_err:
        logger.debug("verify_layout_strict wrapper failed: %s", _v_err)
        return result


def _verify_preprocess_result_envelope(raw_result):
    """Run verify_layout_strict on a preprocess tool result.

    Accepts either a JSON string (the canonical handler return format) or a
    dict envelope. Returns the same shape as the input: when verification
    fails on a success envelope, returns an error envelope; otherwise
    returns the input unchanged.
    """
    import json as _json

    if isinstance(raw_result, str):
        try:
            envelope = _json.loads(raw_result)
        except _json.JSONDecodeError:
            return raw_result
        repaired = _check_envelope_against_layout(envelope)
        if repaired is envelope:
            return raw_result
        return _json.dumps(repaired)
    if isinstance(raw_result, dict):
        return _check_envelope_against_layout(raw_result)
    return raw_result


def _check_envelope_against_layout(envelope):
    """Return the same envelope when no violation; else an error envelope."""
    if not isinstance(envelope, dict):
        return envelope
    if not envelope.get("success"):
        return envelope
    wd = envelope.get("work_dir") or envelope.get("output_path")
    if not wd:
        return envelope

    from easybci_lib.tools.neural_processing.export.contract_check import (
        verify_layout_strict,
        verify_layout_strict_multi,
    )
    from easybci_lib.tools.neural_processing.export.errors import (
        LayoutContractError,
    )

    try:
        # Multi-input runs use the routing-table-driven checker; single-file
        # runs fall through to the legacy verifier (preserves existing behaviour).
        # auto_repair=True lets verify_and_repair heal fixable drift before we
        # decide whether to reject; allow_subprocess=False keeps the hot
        # tool-return path fast (subprocess re-run happens only at finalize).
        routing = Path(wd) / "middle_process" / "inputs_routing.json"
        checker = verify_layout_strict_multi if routing.is_file() else verify_layout_strict
        checker(wd, auto_repair=True, allow_subprocess=False)
    except LayoutContractError as exc:
        return {
            "success": False,
            "error": f"layout contract violation: {exc}",
            "missing": exc.missing,
            "husk_fields": exc.husk_fields,
            "work_dir": str(wd),
        }
    return envelope


SCAN_DATASET_QUALITY_SCHEMA = {
    "name": "scan_dataset_quality",
    "description": (
        "Dataset-level quality scan for 2+ input files (subjects / sessions). "
        "Reads a few excerpts of every file (no LLM, no full inspection), judges "
        "each channel against its own file AND the same channel across the "
        "dataset, excludes low-quality files, records per-file bad channels in "
        "the routing table and decides the final shared channel set. Run it "
        "once after reading the dataset docs and before deep_inspect; then "
        "deep_inspect only the returned representative file and plan. To change "
        "the result, re-run with force_include / force_exclude / "
        "extra_bad_channels — the plan shows the dataset_quality block to the user."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_dir": {"type": "string",
                         "description": "Dataset root; searched recursively for signal files."},
            "data_paths": {"type": "array", "items": {"type": "string"},
                           "description": "Explicit input files (instead of / in addition to data_dir)."},
            "work_dir": {"type": "string",
                         "description": "Absolute path to the {subject}_preprocess_work_dir/"},
            "modality": {"type": "string", "description": "eeg / meg / ecog / seeg / spike …"},
            "analysis_goal": {
                "type": "string",
                "enum": [
                    "classification", "source_localization", "feature_extraction",
                    "clinical_screening", "exploratory", "generic",
                    "connectivity", "phase_amplitude_coupling", "online_inference",
                ],
            },
            "min_duration_s": {"type": "number",
                               "description": "Files shorter than this are excluded (default 60)."},
            "z_thr": {"type": "number", "description": "Robust |z| for a bad channel (default 5)."},
            "force_include": {"type": "array", "items": {"type": "string"},
                              "description": "file_ids to keep even if judged low quality."},
            "force_exclude": {"type": "array", "items": {"type": "string"},
                              "description": "file_ids to exclude."},
            "extra_bad_channels": {
                "type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}},
                "description": "file_id → channels to mark bad in addition to the scan."},
        },
        "required": ["work_dir", "modality", "analysis_goal"],
    },
}


def _collect_dataset_files(args: dict) -> list:
    """Input files for the dataset scan: explicit paths + recordings under data_dir."""
    from easybci_lib.tools.neural_processing.io.dataset_scan import discover_recordings

    found = [str(p) for p in args.get("data_paths") or []]
    root = args.get("data_dir")
    if root and Path(root).is_dir():
        found.extend(discover_recordings(root))
    return sorted(set(found))


def _handle_scan_dataset_quality(args, **_kw):
    from easybci_lib.tools.neural_processing.io.dataset_scan import scan_dataset

    work_dir = args.get("work_dir")
    if not work_dir:
        return json.dumps({"success": False, "error": "work_dir is required"})
    files = _collect_dataset_files(args)
    if len(files) < 2:
        return json.dumps({
            "success": False, "error": f"found {len(files)} input file(s); the dataset scan "
            "needs 2 or more — use deep_inspect for a single recording",
            "files": files})
    for f in files:
        register_source_path(f)
    thresholds = {k: float(args[k]) for k in ("min_duration_s", "z_thr") if args.get(k) is not None}
    try:
        out = scan_dataset(
            files, work_dir, modality=str(args.get("modality") or "eeg"),
            analysis_goal=str(args.get("analysis_goal") or "generic"), thresholds=thresholds,
            force_include=args.get("force_include") or (),
            force_exclude=args.get("force_exclude") or (),
            extra_bad_channels=args.get("extra_bad_channels") or None)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"})
    j = out["judgment"]
    result = {
        "success": True,
        "n_files": j["n_files"], "n_kept": j["n_kept"],
        "dataset_quality": _dataset_quality_payload(j),
        "governance_audit": out.get("governance_audit"),
        "failed": out["failed"],
        "next_action": {
            "next_tool": "deep_inspect", "data_path": out["representative"],
            "then": "plan_pipeline",
            "hint": ("deep_inspect ONLY this representative file (the other files are "
                     "already routed with their bad channels), then plan_pipeline. The "
                     "plan returns the dataset_quality block — show it to the user."),
        },
    }
    if out["failed"]:
        result["next_action"]["hint"] += (f" {len(out['failed'])} file(s) could not be read "
                                          "(see failed) — tell the user, they are not routed.")
    return cap_return(result)


def _handle_repair_layout(args, **_kw):
    """Tool handler for repair_layout — always returns JSON string envelope.

    Public LLM entry-point that wraps ``layout_repair.verify_and_repair``.
    Supports the ``only_kinds`` filter to let the LLM converge one class of
    violation at a time (useful in Step 12 self-check).
    """
    import json as _json

    if not isinstance(args, dict):
        return _json.dumps({"success": False, "error": "args must be a dict"})
    wd_raw = args.get("work_dir")
    if not wd_raw:
        return _json.dumps({"success": False, "error": "work_dir is required"})
    wd = Path(str(wd_raw)).expanduser()
    try:
        wd = wd.resolve()
    except OSError as exc:
        return _json.dumps({"success": False, "error": f"work_dir resolve failed: {exc}"})
    if not wd.is_dir():
        return _json.dumps({"success": False, "error": f"work_dir not a directory: {wd}"})

    dry_run = bool(args.get("dry_run", False))
    allow_subprocess = bool(args.get("allow_subprocess", False))
    only_kinds = args.get("only_kinds")
    goal = args.get("analysis_goal") or None

    from easybci_lib.tools.neural_processing.export.layout_repair import (
        FixResult,
        RepairReport,
        _default_codegen_generator,
        _default_script_runner,
        _dispatch_violation,
        _read_deliverables_for_layout,
        detect_violations,
        resolve_for_goal,
        verify_and_repair,
    )

    # Fast path: no filter → the whole loop.
    if not only_kinds:
        report = verify_and_repair(
            wd, analysis_goal=goal, dry_run=dry_run,
            allow_subprocess=allow_subprocess, write_report=not dry_run,
        )
        payload = report.to_dict()
        payload["success"] = True
        return _json.dumps(payload)

    # Filtered path: only touch violations whose kind matches any of only_kinds.
    # deliverables overrides the goal's AI-ready hint (same as verify_and_repair)
    # so an NWB-only run is not false-flagged as missing build_ai_ready.py.
    resolved = resolve_for_goal(goal, _read_deliverables_for_layout(wd))
    generator = None if dry_run else _default_codegen_generator(wd, resolved)
    runner = None if (dry_run or not allow_subprocess) else _default_script_runner()

    kinds = tuple(only_kinds)

    def _matches(kind: str) -> bool:
        return any(kind == k or kind.startswith(k) for k in kinds)

    initial_matches = [v for v in detect_violations(wd, resolved=resolved) if _matches(v.kind)]
    fixes = []
    for v in initial_matches:
        try:
            r = _dispatch_violation(
                wd, v, dry_run=dry_run, allow_subprocess=allow_subprocess,
                generator=generator, runner=runner,
            )
        except Exception as exc:  # noqa: BLE001
            r = FixResult(kind=v.kind, applied=False, notes=[str(exc)], residual=True)
        fixes.append(r)
    remaining = len(
        [v for v in detect_violations(wd, resolved=resolved) if _matches(v.kind)]
    )
    filtered_report = RepairReport(
        work_dir=str(wd),
        initial_violations=len(initial_matches),
        remaining_violations=remaining,
        rounds=1,
        fixes=fixes,
        wall_clock_s=0.0,
        unrepairable=[],
    )
    payload = filtered_report.to_dict()
    payload["success"] = True
    payload["filtered"] = list(kinds)
    return _json.dumps(payload)


def _do_handle_preprocess_neural(args, **kw):
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script

    # Archive any previously-finalized run on this work_dir (same session).
    _maybe_archive_prior_run(args, kw, phase="preprocess_neural")

    data_path = args["data_path"]
    register_source_path(data_path)
    modality = args.get("modality", "auto")
    output_path = args.get("output_path") or resolve_work_dir(data_path)
    # After generate_code the confirmed steps (search-adopted ones included) are
    # in plan/proposal.json; an agent that omits `steps` gets those.
    steps = _recover_steps_from_proposal(output_path, args)
    if not steps:
        return json.dumps({
            "success": False,
            "error": "`steps` is missing and plan/proposal.json has no confirmed steps.",
            "field": "steps",
            "fix_hint": (
                "Pass the confirmed steps, or confirm a proposal first "
                "(plan_pipeline → mark_proposal_confirmed → generate_code)."
            ),
        })
    analysis_goal = (
        args.get("analysis_goal")
        or _resolve_analysis_goal_for_run(args, output_path)
        or "generic"
    )

    work_dir = Path(output_path) if output_path else Path.cwd()
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = _layout_code_dir(work_dir) / "pipeline.py"

    # Guard: if pipeline already produced NWB output and the incoming steps
    # differ from the existing script, block — regenerating would archive
    # the entire successful run and force a restart from scratch.
    if (script_path.exists()
            and _pipeline_has_produced_output(work_dir)
            and _script_has_version_marker(script_path)
            and not _script_header_matches(
                script_path, steps=steps, analysis_goal=analysis_goal
            )):
        return json.dumps({
            "success": False,
            "error": (
                "Pipeline already produced NWB output. Re-invoking with changed "
                "steps/goal would archive the run and restart from scratch. "
                "Fix the specific failing downstream script directly."
            ),
            "fix_hint": (
                f"Edit {_layout_rel_code(work_dir, 'build_ai_ready.py')}, {_layout_rel_code(work_dir, 'qc.py')}, "
                f"or {_layout_rel_code(work_dir, 'vis.py')} via "
                "write_file, then call the appropriate stage tool (save_processed / "
                "quality_check). If pipeline steps are genuinely wrong, use "
                "revise_proposal to update them safely."
            ),
        })

    # 1. Ensure the script exists with a matching header (only regenerate
    #    when missing OR when the existing script is EasyBCI-versioned but
    #    stale; user-supplied scripts without a marker are preserved as-is).
    needs_regen = (
        not script_path.exists()
        or (
            _script_has_version_marker(script_path)
            and not _script_header_matches(
                script_path, steps=steps, analysis_goal=analysis_goal
            )
        )
    )
    if needs_regen:
        data_info = args.get("data_info") or {}
        # Internal regen path: Phase 2 already past the human gate. Synthesize
        # proposal_confirmed=True + inspection_report_path so the gate doesn't
        # block code regeneration during AutoFixer retries.
        insp_path = args.get("inspection_report_path") or str(
            work_dir / "middle_process" / "inspection_report.json"
        )
        gen_args = {
            "steps": steps,
            "data_info": data_info,
            "modality": modality if modality != "auto" else "eeg",
            "analysis_goal": analysis_goal,
            "work_dir": str(work_dir),
            "reasoning": args.get("reasoning"),
            "label_config": args.get("label_config"),
            "segment_duration": args.get("segment_duration", 2.0),
            "stride": args.get("stride", 1.0),
            "inspection_report_path": insp_path,
            "proposal_confirmed": True,
        }
        _handle_generate_code(gen_args)

    # 2. Run via subprocess. Multi-input mode (routing table present) →
    #    pipeline.py loops internally and we pass input_path=None. Legacy
    #    single-file mode keeps the original argv shape.
    routing_path = work_dir / "middle_process" / "inputs_routing.json"
    multi_input = routing_path.is_file()
    if multi_input:
        try:
            _table = json.loads(routing_path.read_text(encoding="utf-8"))
            for _inp in (_table.get("inputs") or []):
                _ip = _inp.get("data_path")
                if _ip:
                    register_source_path(_ip)
        except Exception as exc:
            return json.dumps({
                "success": False,
                "error": (
                    f"inputs_routing.json exists but cannot be parsed: {exc}. "
                    f"The generated pipeline.py expects multi-input mode — "
                    f"running in single-file mode would produce incorrect results. "
                    f"Re-run deep_inspect to regenerate the routing table."
                ),
                "fix_hint": "Call deep_inspect again on each input file to rebuild middle_process/inputs_routing.json.",
            })

    # Dispatch-layer XL admission: any input whose recorded peak_mb reaches
    # EXCLUSIVE_RATIO of physical RAM triggers a machine-wide exclusive lease
    # held for the entire pipeline.py subprocess. The in-pipeline per-file gate
    # (inlined into generated code) remains as defense-in-depth. Two agent
    # instances launching XL batches will now serialize at the parent level.
    _gate_token = None
    try:
        from easybci_lib.tools.neural_processing.preprocess.memory_strategy import (
            is_exclusive_peak,
        )
        from easybci_lib.tools.neural_processing.batch import global_gate as _gate
        _xl_peaks: list[float] = []
        if multi_input:
            try:
                _tbl = json.loads(routing_path.read_text(encoding="utf-8"))
                for _inp in (_tbl.get("inputs") or []):
                    # XL classification uses NATIVE peak: the dispatch-layer
                    # lease is taken BEFORE pipeline.py's runtime branch picks
                    # native vs decimated loading. Fall back to peak_mb only
                    # for legacy routing tables that predate peak_native_mb.
                    _p = _inp.get("peak_native_mb") or _inp.get("peak_mb")
                    if isinstance(_p, (int, float)) and _p > 0 and is_exclusive_peak(float(_p)):
                        _xl_peaks.append(float(_p))
            except Exception:
                _xl_peaks = []
        if _xl_peaks:
            _max_peak = max(_xl_peaks)
            _wd_id = work_dir.name
            logger.info(
                "[gate] XL batch %s: %d file(s) peak>=50%% RAM, "
                "acquiring exclusive lease (max_peak=%.0f MB)",
                _wd_id, len(_xl_peaks), _max_peak,
            )
            _gate_token = _gate.acquire_exclusive(
                _max_peak, file_id=_wd_id, timeout=None,
            )
            logger.info("[gate] exclusive lease acquired for %s", _wd_id)
    except Exception as _gate_err:
        # Gate is defense-in-depth; a failure here must not break dispatch.
        # The in-pipeline per-file gate still runs inside the subprocess.
        logger.warning("dispatch-layer gate skipped: %s", _gate_err)
        _gate_token = None

    try:
        result = run_script(
            work_dir=str(work_dir),
            stage="pipeline",
            input_path=None if multi_input else str(data_path),
            timeout=_resolve_timeout(args.get("timeout")),
        )
    finally:
        if _gate_token:
            try:
                _gate.release(_gate_token)
                logger.info("[gate] exclusive lease released for %s", work_dir.name)
            except Exception as _rel_err:
                logger.warning("gate release failed: %s", _rel_err)

    if result["ok"]:
        # Stage succeeded — clear its AutoFixer counter (other stages preserved).
        _clear_autofix_stage(str(work_dir), "preprocess_neural")
        status = result.get("status") or {}
        # NWB-output banners — see Spec § 5.3 / § 6.2.
        # Inspect the mini-repo for two conditions and prepend banners to
        # plan/reasoning.md if either is present. Idempotent: banners are
        # only inserted on the first run that produces them.
        try:
            _inject_nwb_banners(Path(work_dir))
        except Exception as _ban_err:
            logger.debug("NWB banner injection skipped: %s", _ban_err)
        _trial_block = _trial_rejection_block(work_dir)
        _rank_block = _data_rank_block(work_dir)
        return json.dumps({
            "success": True,
            "stage": "pipeline",
            "status": status,
            "output_file": status.get("output_file"),
            "stdout_tail": result["stdout_tail"],
            "analysis_goal": analysis_goal,
            **({"trial_rejection": _trial_block} if _trial_block else {}),
            **({"data_rank": _rank_block} if _rank_block else {}),
            "next_action": {
                "next_tool": "quality_check",
                "hint": (
                    "Pipeline executed successfully. Call "
                    "quality_check(work_dir=...) to run QC metrics "
                    "and generate visualization figures."
                ),
            },
        })

    # Failure path: bump counter and check cap.
    rec = _bump_autofix_attempts(work_dir=str(work_dir), stage="preprocess_neural")
    if rec["attempts"] >= MAX_AUTOFIX_ATTEMPTS:
        return json.dumps(_recovery_exhausted_payload(
            stage="preprocess_neural", attempts=rec["attempts"], last=result,
        ))

    return json.dumps({
        "success": False,
        "stage": "pipeline",
        "attempts": rec["attempts"],
        "attempts_remaining": MAX_AUTOFIX_ATTEMPTS - rec["attempts"],
        "retcode": result["retcode"],
        "stdout_tail": result["stdout_tail"],
        "stderr_tail": result["stderr_tail"],
        "traceback": result["traceback"],
        "archived_to": result["archived_to"],
        "hint": (
            "Read traceback.error_type + traceback.error_message. Edit "
            f"{script_path} via write_file to fix the error, then re-invoke "
            "preprocess_neural with the SAME args. "
            f"Attempts remaining: {MAX_AUTOFIX_ATTEMPTS - rec['attempts']}."
        ),
    })


def resolve_work_dir(data_path: str, output_base_dir: str | None = None) -> str:
    """Compute the canonical preprocess work_dir.

    Naming convention (unchanged): ``{parent_name}_preprocess_work_dir`` where
    ``parent_name = Path(data_path).parent.name``.

    * ``output_base_dir`` is None  → base = data's ``parent.parent`` (legacy default,
      i.e. work_dir sits next to the data). BUT if that base is not writable — the
      common case when data lives directly under a removable-drive mount point whose
      parent (``/media/<user>``) is root-owned — fall back to the data's own
      ``parent`` (the writable drive interior). This stops the default from landing
      on a root-owned mount-point parent and forcing a scramble to ``$HOME``.
    * ``output_base_dir`` given    → base = that directory (fully independent absolute
      path; may live on a different disk than the data).

    The ``_preprocess_work_dir`` suffix is ALWAYS present (four detectors key off it).
    If ``output_base_dir`` already ends in that suffix (user pasted a full work_dir),
    it is used as-is and NOT double-suffixed.

    Returns "" when ``data_path`` does not exist (preserves legacy _derive_work_dir).
    """
    import os
    from pathlib import Path
    p = Path(data_path)
    if not p.exists():
        return ""
    parent = p.parent
    if output_base_dir:
        base = Path(output_base_dir).expanduser()
        if base.name.endswith("_preprocess_work_dir"):
            return str(base)
        return str(base / f"{parent.name}_preprocess_work_dir")
    # Default: sit next to the data (parent.parent). If that dir is not writable
    # (e.g. data at /media/<user>/DRIVE/... whose parent /media/<user> is root-owned),
    # drop the work_dir INSIDE the data's parent — the writable drive interior —
    # rather than emitting an un-creatable path that weak models "fix" by scrambling
    # to $HOME.
    default_base = parent.parent
    if not os.access(default_base, os.W_OK):
        default_base = parent
    return str(default_base / f"{parent.name}_preprocess_work_dir")


def _derive_work_dir(data_path: str) -> str:
    """Backward-compatible thin wrapper around resolve_work_dir (no base dir)."""
    return resolve_work_dir(data_path)


def _handle_resume_preprocessing(args, **kw):
    """Enumerate and (optionally) resume an incomplete preprocessing run.

    Non-mutating when check_only=True; otherwise runs each stage script in
    order and relies on their per-file idempotent skip (Phase 2) to avoid
    reprocessing already-done inputs.
    """
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script
    from easybci_lib.tools.neural_processing.export.contract_check import (
        enumerate_pending,
    )

    if not isinstance(args, dict):
        return json.dumps({"success": False, "error": "invalid args"})

    wd_raw = args.get("work_dir")
    if not wd_raw:
        return json.dumps({
            "success": False,
            "error": "work_dir is required",
        })
    try:
        wd = Path(str(wd_raw)).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        return json.dumps({
            "success": False,
            "error": f"work_dir resolve failed: {exc!r}",
        })

    if not wd.is_dir():
        return json.dumps({
            "success": False,
            "error": f"work_dir does not exist: {wd}",
        })

    routing_path = wd / "middle_process" / "inputs_routing.json"
    if not routing_path.is_file():
        return json.dumps({
            "success": False,
            "error": (
                "no inputs_routing.json — nothing to resume. Multi-input "
                "resume requires the routing table produced by deep_inspect."
            ),
            "work_dir": str(wd),
        })

    # Discover analysis_goal (same source as verify_layout_strict_multi).
    goal = "generic"
    proposal_path = wd / "plan" / "proposal.json"
    if proposal_path.is_file():
        try:
            proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
            if isinstance(proposal, dict):
                goal = proposal.get("analysis_goal") or "generic"
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("proposal.json unreadable, using goal=generic: %s", exc)

    # Track work_dir on the thread-local so downstream tools (WebUI /artifacts)
    # can find it after a resume triggered outside the normal handler chain.
    try:
        from easybci_lib.tools.neural_processing.export.finalize import (
            set_current_work_dir,
        )
        set_current_work_dir(str(wd))
    except Exception as exc:
        logger.debug("set_current_work_dir failed (non-fatal): %s", exc)

    try:
        before = enumerate_pending(wd, analysis_goal=goal)
    except (FileNotFoundError, ValueError) as exc:
        return json.dumps({
            "success": False,
            "error": f"enumerate_pending failed: {exc!r}",
            "work_dir": str(wd),
        })

    check_only = bool(args.get("check_only"))
    if check_only or before["pending"] == 0:
        return json.dumps({
            "success": True,
            "resumed": False,
            "reason": "check_only" if check_only else "already_complete",
            "work_dir": str(wd),
            "analysis_goal": goal,
            "before": before,
        })

    force = bool(args.get("force"))
    timeout = _resolve_timeout(args.get("timeout"))

    # Register every input for source-path tracking (mirrors _do_handle_preprocess_neural).
    try:
        table = json.loads(routing_path.read_text(encoding="utf-8"))
        for _inp in (table.get("inputs") or []):
            _ip = _inp.get("data_path")
            if _ip:
                register_source_path(_ip)
    except Exception as exc:
        logger.debug("source-path registration during resume failed: %s", exc)

    # force → EASYBCI_FORCE_REPROCESS=1 for the duration of this call.
    _prev_force = os.environ.get("EASYBCI_FORCE_REPROCESS")
    if force:
        os.environ["EASYBCI_FORCE_REPROCESS"] = "1"

    stages_run: list = []
    stage_results: dict = {}
    chunk_diagnostics: dict = {}
    try:
        for stage in ("pipeline", "qc", "vis", "build_ai_ready"):
            script = _layout_code_dir(wd) / f"{stage}.py"
            if not script.is_file():
                stage_results[stage] = {"ok": False, "skipped_stage": True,
                                        "reason": f"{stage}.py missing"}
                continue
            if stage == "pipeline":
                # Multi-file pipeline stage runs chunked, mirroring
                # batch_process_adaptive's orchestration: each chunk is a fresh
                # subprocess with EASYBCI_FILE_IDS scoping its work, so a single
                # file crash (OOM/SIGKILL/exception) stops at that chunk instead
                # of collapsing the whole resume run. qc/vis/build_ai_ready still
                # run once at the end over the completed subset.
                from easybci_lib.tools.neural_processing.batch.orchestrate import (
                    _resolve_chunk_size, _run_pipeline_chunks,
                )
                from easybci_lib.tools.neural_processing.io.routing_table import (
                    load_routing_table,
                )
                memory_plan: dict = {}
                mp_path = wd / "middle_process" / "batch_memory_plan.json"
                if mp_path.is_file():
                    try:
                        memory_plan = json.loads(mp_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        logger.debug("resume: memory_plan unreadable: %s", exc)
                routing = load_routing_table(wd)
                chunk_size = _resolve_chunk_size(memory_plan)
                pipe_result = _run_pipeline_chunks(
                    wd, routing, timeout=timeout, chunk_size=chunk_size,
                )
                stages_run.append(stage)
                stage_results[stage] = {
                    "ok": pipe_result["ok"],
                    "chunks": pipe_result["chunks"],
                    "n_success": pipe_result["n_success"],
                    "n_failed": pipe_result["n_failed"],
                    "first_failure": pipe_result["first_failure"],
                    "chunk_size": chunk_size,
                }
                chunk_diagnostics = {
                    "chunks": pipe_result["chunks"],
                    "n_success": pipe_result["n_success"],
                    "n_failed": pipe_result["n_failed"],
                    "n_pending": pipe_result["n_pending"],
                }
                # Zero files completed → stop; qc/vis have nothing to consume.
                # Any partial progress → keep going so qc/vis run over the subset.
                if pipe_result["n_success"] == 0:
                    break
                continue
            result = run_script(
                work_dir=str(wd),
                stage=stage,
                input_path=None,   # multi-input; script reads routing table
                timeout=timeout,
            )
            stages_run.append(stage)
            stage_results[stage] = {
                "ok": bool(result.get("ok")),
                "retcode": result.get("retcode"),
                "stdout_tail": result.get("stdout_tail"),
                "stderr_tail": result.get("stderr_tail"),
                "stderr_path": result.get("stderr_path"),
            }
            if not result.get("ok"):
                break
    finally:
        if force:
            if _prev_force is None:
                os.environ.pop("EASYBCI_FORCE_REPROCESS", None)
            else:
                os.environ["EASYBCI_FORCE_REPROCESS"] = _prev_force

    try:
        after = enumerate_pending(wd, analysis_goal=goal)
    except (FileNotFoundError, ValueError) as exc:
        after = {"error": f"enumerate_pending failed: {exc!r}"}

    return json.dumps({
        "success": True,
        "resumed": True,
        "work_dir": str(wd),
        "analysis_goal": goal,
        "force": force,
        "stages_run": stages_run,
        "stage_results": stage_results,
        "before": before,
        "after": after,
        **chunk_diagnostics,
        **_qc_quality_blocks(wd),
    })


def _handle_quality_check(args, **kw):
    """Adapted: run code/qc.py as a subprocess to write figures + QC report.

    The script must already exist at ``<work_dir>/code/qc.py`` (generate_code in
    Step 5). On non-zero exit, returns a structured traceback so the agent can
    repair via write_file and re-invoke.
    """
    start_stage_if_active("qc")

    # Retry hygiene: sweep partial QC/figure outputs from a previous failed
    # attempt of this stage before re-running. First-attempt is a no-op.
    try:
        _wd = _resolve_work_dir_from_args(args)
        if _wd is not None:
            _state = _read_autofix_state(str(_wd))
            _rec = (_state or {}).get("quality_check") or {}
            if int(_rec.get("attempts", 0)) > 0:
                from easybci_lib.tools.neural_processing.export.layout_repair import (
                    sweep_failed_partials,
                )
                _sweep_result = sweep_failed_partials(_wd, "quality_check")
                if _sweep_result.get("moved_files"):
                    logger.info(
                        "swept %d partial file(s) from previous quality_check retry to %s",
                        len(_sweep_result["moved_files"]),
                        _sweep_result.get("target_dir"),
                    )
    except Exception:
        logger.exception("sweep_failed_partials failed for quality_check — ignoring")

    try:
        return _do_handle_quality_check(args, **kw)
    finally:
        end_stage_if_active()


def _do_handle_quality_check(args, **kw):
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script

    data_path = args["data_path"]
    register_source_path(data_path)
    output_path = args.get("output_path") or resolve_work_dir(data_path)
    work_dir = Path(output_path) if output_path else Path.cwd()
    work_dir.mkdir(parents=True, exist_ok=True)

    script_path = _layout_code_dir(work_dir) / "qc.py"
    if not script_path.exists():
        return json.dumps({
            "success": False,
            "error": (
                f"{_layout_rel_code(work_dir, 'qc.py')} is missing — call generate_code (Step 5) before "
                "quality_check, or pass enough data_info for the handler to "
                "generate the bundle now."
            ),
            "missing_script": str(script_path),
        })

    result = run_script(
        work_dir=str(work_dir),
        stage="qc",
        input_path=None if (work_dir / "middle_process" / "inputs_routing.json").is_file() else str(data_path),
        timeout=_resolve_timeout(args.get("timeout")),
    )
    if result["ok"]:
        _clear_autofix_stage(str(work_dir), "quality_check")
        status = result.get("status") or {}

        # ── Chain vis.py: figures live in code/vis.py since the qc.py
        # refactor. When vis.py is absent, the analysis_goal opted out of
        # figures (REGISTRY[goal].produces_figures=False, e.g.
        # online_inference) — return the qc-only success payload.
        _qc_extra = _qc_quality_blocks(work_dir)
        vis_script_path = _layout_code_dir(work_dir) / "vis.py"
        if not vis_script_path.exists():
            return json.dumps({
                "success": True,
                "stage": "qc",
                "status": status,
                "grade": status.get("grade"),
                "figures": status.get("figures", []),
                "stdout_tail": result["stdout_tail"],
                "vis": {"skipped": True, "reason": "vis.py not generated for this goal"},
                **_qc_extra,
                "next_action": {
                    "hint": (
                        "QC complete (figures skipped for this goal). Present "
                        "the grade to the user, then finalize with export_repo."
                        + _qc_extra_hint(_qc_extra)
                    ),
                    "must_present": True,
                },
            })

        vis_result = run_script(
            work_dir=str(work_dir),
            stage="vis",
            input_path=None if (work_dir / "middle_process" / "inputs_routing.json").is_file() else str(data_path),
            timeout=_resolve_timeout(args.get("vis_timeout") or args.get("timeout")),
        )
        if vis_result["ok"]:
            _clear_autofix_stage(str(work_dir), "quality_check_vis")
            vis_status = vis_result.get("status") or {}
            # Prefer figures reported in vis_status.json; fall back to a glob.
            figures = vis_status.get("figures") or status.get("figures") or []
            if not figures:
                try:
                    figures = [
                        str(p.relative_to(work_dir))
                        for p in sorted(
                            (work_dir / "preprocessed_output" / "figures").rglob("*.png")
                        )
                    ]
                except Exception:
                    figures = []
            return json.dumps({
                "success": True,
                "stage": "qc",
                "status": status,
                "grade": status.get("grade"),
                "figures": figures,
                "stdout_tail": result["stdout_tail"],
                "vis": {
                    "ok": True,
                    "stdout_tail": vis_result["stdout_tail"],
                    "status": vis_status,
                },
                **_qc_extra,
                "next_action": {
                    "hint": (
                        "QC complete. Present the grade and figures to "
                        "the user, then finalize with export_repo or "
                        "save_processed."
                        + _qc_extra_hint(_qc_extra)
                    ),
                    "must_present": True,
                },
            })

        # vis.py failed — separate autofix counter so qc and vis budgets
        # don't interfere. The agent must repair code/vis.py via write_file
        # and re-invoke quality_check (qc.py re-runs idempotently).
        rec = _bump_autofix_attempts(work_dir=str(work_dir), stage="quality_check_vis")
        if rec["attempts"] >= MAX_AUTOFIX_ATTEMPTS:
            return json.dumps(_recovery_exhausted_payload(
                stage="quality_check_vis", attempts=rec["attempts"], last=vis_result,
            ))
        return json.dumps({
            "success": False,
            "stage": "vis",
            "qc_ok": True,
            "qc_grade": status.get("grade"),
            "attempts": rec["attempts"],
            "attempts_remaining": MAX_AUTOFIX_ATTEMPTS - rec["attempts"],
            "retcode": vis_result["retcode"],
            "stdout_tail": vis_result["stdout_tail"],
            "stderr_tail": vis_result["stderr_tail"],
            "traceback": vis_result["traceback"],
            "archived_to": vis_result["archived_to"],
            "hint": (
                f"qc.py succeeded but vis.py failed — edit {_layout_rel_code(work_dir, 'vis.py')} via write_file "
                "to fix the error, then re-invoke quality_check (qc.py will re-run "
                f"idempotently). Attempts remaining: {MAX_AUTOFIX_ATTEMPTS - rec['attempts']}."
            ),
        })
    rec = _bump_autofix_attempts(work_dir=str(work_dir), stage="quality_check")
    if rec["attempts"] >= MAX_AUTOFIX_ATTEMPTS:
        return json.dumps(_recovery_exhausted_payload(
            stage="quality_check", attempts=rec["attempts"], last=result,
        ))
    return json.dumps({
        "success": False,
        "stage": "qc",
        "attempts": rec["attempts"],
        "attempts_remaining": MAX_AUTOFIX_ATTEMPTS - rec["attempts"],
        "retcode": result["retcode"],
        "stdout_tail": result["stdout_tail"],
        "stderr_tail": result["stderr_tail"],
        "traceback": result["traceback"],
        "archived_to": result["archived_to"],
        "hint": (
            f"Edit {_layout_rel_code(work_dir, 'qc.py')} via write_file to fix the error, then re-invoke quality_check. "
            f"Attempts remaining: {MAX_AUTOFIX_ATTEMPTS - rec['attempts']}."
        ),
    })


def _handle_segment_data(args, **kw):
    from easybci_lib.tools.neural_processing.preprocess.pipeline import preprocess
    from easybci_lib.tools.neural_processing.segment.segment import segment_data, sliding_windows

    data_path = args["data_path"]
    register_source_path(data_path)
    method = args.get("method", "sliding")
    duration = args.get("duration", 2.0)
    stride = args.get("stride", 1.0)
    events = args.get("events")
    offset = args.get("offset", 0.0)
    modality = args.get("modality", "auto")
    preprocess_steps = args.get("preprocess_steps")

    # Use processed cache if available and no custom preprocess_steps given
    if not preprocess_steps:
        data_dict = _cache_get_processed(data_path, modality)
        if data_dict is None:
            data_dict = _load_cached(data_path, modality=modality)
    else:
        data_dict = _load_cached(data_path, modality=modality)
        import copy
        data_dict = copy.deepcopy(data_dict)
        data_dict = preprocess(data_dict, steps=preprocess_steps)

    data = data_dict["data"]
    freq = data_dict["frequency"]

    if method == "event" and events:
        result = segment_data(data, freq, events, duration, offset=offset)
    else:
        result = sliding_windows(data, freq, duration, stride)

    return json.dumps({
        "success": True,
        "n_segments": result["segments"].shape[0],
        "segment_shape": list(result["segments"].shape),
        "frequency": freq,
    })


def _handle_confirm_output_format(args, **kw):
    """Internal helper: legacy output-format selector.

    Since the preprocessed/ layer is NWB-only, there is nothing to ask the
    user — we return the resolved format immediately, mirroring the JSON
    shape callers expect but with ``awaiting_user_input=False``.
    """
    default_path = args.get("output_path") or args.get("default_path", "")
    return json.dumps({
        "success": True,
        "awaiting_user_input": False,
        "chosen_format": "nwb",
        "default_format": "nwb",
        "supported_formats": ["nwb"],
        "default_path": default_path,
        "note": (
            "preprocessed/ is NWB-only since the format unification; the "
            "legacy interactive format prompt is now a no-op."
        ),
    })


def _handle_save_processed(args, **kw):
    """Adapted: run code/build_ai_ready.py as a subprocess to write
    AI_ready/{id}/{ses}/*_epochs.pkl.

    ``data_path`` may point to either the raw input (the script then
    auto-discovers the corresponding preprocessed nwb under work_dir) or
    directly to a ``*_preprocessed.nwb`` file. When no events or labels are
    available, the script falls back to fixed-length sliding-window epoching
    (suitable for self-supervised / unsupervised models).
    """
    # Legacy interactive flow (output-format selector) — keep behavior intact.
    if args.get("confirm"):
        return _handle_confirm_output_format(args, **kw)

    from easybci_lib.tools.neural_processing.codegen.script_runner import run_script

    data_path = args["data_path"]
    register_source_path(data_path)
    output_path = args.get("output_path") or resolve_work_dir(data_path)
    work_dir = Path(output_path) if output_path else Path.cwd()
    work_dir.mkdir(parents=True, exist_ok=True)

    # Retry hygiene: sweep partial AI_ready outputs from a previous failed
    # attempt before re-running. First-attempt (and the skip path below) both
    # short-circuit to a no-op when attempts==0. Placed before the skip-check so
    # a retry cleans residual regardless of which path it later takes.
    try:
        _state = _read_autofix_state(str(work_dir))
        _rec = (_state or {}).get("save_processed") or {}
        if int(_rec.get("attempts", 0)) > 0:
            from easybci_lib.tools.neural_processing.export.layout_repair import (
                sweep_failed_partials,
            )
            _sweep_result = sweep_failed_partials(work_dir, "save_processed")
            if _sweep_result.get("moved_files"):
                logger.info(
                    "swept %d partial file(s) from previous save_processed retry to %s",
                    len(_sweep_result["moved_files"]),
                    _sweep_result.get("target_dir"),
                )
    except Exception:
        logger.exception("sweep_failed_partials failed for save_processed — ignoring")

    analysis_goal = (
        args.get("analysis_goal")
        or _resolve_analysis_goal_for_run(args, str(work_dir))
        or "generic"
    )
    modality = args.get("modality", "eeg")

    script_path = _layout_code_dir(work_dir) / "build_ai_ready.py"
    if not script_path.exists():
        data_info = args.get("data_info") or {}
        events = data_info.get("events") or []
        label_config = args.get("label_config")

        # Deliverables gate (mirrors codegen): if the confirmed deliverables do
        # not include ai_ready, build_ai_ready.py was intentionally not
        # generated at Step 8 — regenerating here would just be rejected by
        # generate_code. Report the honest reason instead of the misleading
        # "no events" message.
        _deliverables = None
        try:
            from easybci_lib.tools.neural_processing.preprocess.deliverables import (
                resolve_deliverables as _resolve_deliverables,
            )
            _marker_p = work_dir / "middle_process" / "proposal.confirmed"
            _marker_obj = None
            if _marker_p.is_file():
                _marker_obj = json.loads(_marker_p.read_text(encoding="utf-8"))
            _deliverables = _resolve_deliverables(
                _marker_obj if isinstance(_marker_obj, dict) else None,
                work_dir=work_dir,
            )
        except Exception:  # noqa: BLE001
            _deliverables = None
        if _deliverables is not None and "ai_ready" not in _deliverables:
            return json.dumps({
                "success": False,
                "skipped": True,
                "reason": "not_requested",
                "detail": (
                    "AI-ready not in the confirmed deliverables (default is "
                    "preprocessed/NWB only) — build_ai_ready.py was not generated. "
                    "Re-confirm with deliverables including 'ai_ready' if the user "
                    "wants training epochs."
                ),
            })

        # Generate the bundle (writes build_ai_ready.py among others).
        # Internal regen path: Phase 2 already past the human gate, so synth
        # proposal_confirmed=True + inspection_report_path to satisfy the gate.
        insp_path = args.get("inspection_report_path") or str(
            work_dir / "middle_process" / "inspection_report.json"
        )
        _handle_generate_code({
            "steps": args.get("preprocess_steps") or args.get("steps") or [],
            "data_info": data_info,
            "modality": modality if modality != "auto" else "eeg",
            "analysis_goal": analysis_goal,
            "work_dir": str(work_dir),
            "label_config": label_config,
            "segment_duration": args.get("segment_duration", 2.0),
            "stride": args.get("stride", 1.0),
            "inspection_report_path": insp_path,
            "proposal_confirmed": True,
        })

    if not script_path.exists():
        return json.dumps({
            "success": False,
            "skipped": True,
            "reason": (f"build_ai_ready.py not found in {_layout_rel_code(work_dir)}/ — was ai_ready included "
                       "in deliverables?"),
        })

    result = run_script(
        work_dir=str(work_dir),
        stage="build_ai_ready",
        input_path=None if (work_dir / "middle_process" / "inputs_routing.json").is_file() else str(data_path),
        timeout=_resolve_timeout(args.get("timeout")),
    )
    if result["ok"]:
        _clear_autofix_stage(str(work_dir), "save_processed")
        status = result.get("status") or {}
        return json.dumps({
            "success": True,
            "stage": "ai_ready",
            "status": status,
            "output_file": status.get("output_file"),
            "stdout_tail": result["stdout_tail"],
        })
    rec = _bump_autofix_attempts(work_dir=str(work_dir), stage="save_processed")
    if rec["attempts"] >= MAX_AUTOFIX_ATTEMPTS:
        return json.dumps(_recovery_exhausted_payload(
            stage="save_processed", attempts=rec["attempts"], last=result,
        ))
    return json.dumps({
        "success": False,
        "stage": "ai_ready",
        "attempts": rec["attempts"],
        "attempts_remaining": MAX_AUTOFIX_ATTEMPTS - rec["attempts"],
        "retcode": result["retcode"],
        "stdout_tail": result["stdout_tail"],
        "stderr_tail": result["stderr_tail"],
        "traceback": result["traceback"],
        "archived_to": result["archived_to"],
        "hint": (
            f"Edit {_layout_rel_code(work_dir, 'build_ai_ready.py')} via write_file to fix the error, then "
            "re-invoke save_processed with the same args. "
            f"Attempts remaining: {MAX_AUTOFIX_ATTEMPTS - rec['attempts']}."
        ),
    })


def _handle_suggest_pipeline(args, **kw):
    """Internal helper: recommend best-practice pipeline steps.

    Enhanced with:
    1. Data-adaptive routing: uses DataProfile to conditionally include/skip/modify steps
    2. Proven pipeline matching: finds similar validated pipelines from experience library
    3. Web search: when the scenario exceeds static knowledge
    """
    modality = args["modality"]
    paradigm = args.get("paradigm", "default")
    user_intent = args.get("user_intent", "")
    fingerprint = args.get("fingerprint")
    inspection_report = args.get("inspection_report") or {}

    # --- Proven pipeline matching ---
    # An algorithm run (define_decoder) only reuses pipelines proven for the same decoder.
    _wd_proven = _resolve_work_dir_from_args(args)
    _alg_name = ((_decoder_profile.load_profile(_wd_proven) or {}).get("name")
                 if _wd_proven is not None and _decoder_profile is not None else None)
    proven_matches = []
    try:
        from easybci_lib.tools.neural_processing.proven_match import match_proven_pipelines
        n_channels = fingerprint.get("n_channels", 0) if isinstance(fingerprint, dict) else 0
        freq_hz = fingerprint.get("frequency_hz", 0) if isinstance(fingerprint, dict) else 0
        duration_s = fingerprint.get("duration_seconds", 0) if isinstance(fingerprint, dict) else 0
        # T1.5 — pull cohort_tag from the previously-computed DataProfile so
        # the cohort similarity dimension actually receives a value (it has
        # been registered in proven_match_dimensions for a while but no
        # caller was passing it).
        _cohort = ""
        if isinstance(fingerprint, dict):
            _dp = fingerprint.get("data_profile") or {}
            _cohort = (_dp.get("cohort_tag") or args.get("cohort_tag") or "").strip()
        proven_matches = match_proven_pipelines(
            modality=modality,
            paradigm=paradigm,
            n_channels=n_channels,
            frequency_hz=freq_hz,
            duration_s=duration_s,
            top_n=3,
            cohort_tag=_cohort,
            analysis_goal=(args.get("analysis_goal") or "generic"),
            algorithm=_alg_name,
        )
    except Exception as exc:
        logger.debug("Proven pipeline matching failed: %s", exc)

    # --- Data-adaptive routing ---
    routed = None
    data_profile_dict = None
    if isinstance(fingerprint, dict) and fingerprint.get("data_profile"):
        try:
            from easybci_lib.tools.neural_processing.profile.data_profile import DataProfile
            from easybci_lib.tools.neural_processing.preprocess.routing import route_pipeline

            # Reconstruct DataProfile from the profile dict
            dp = fingerprint["data_profile"]
            profile = DataProfile(
                powerline_present=dp.get("powerline", {}).get("present", False),
                powerline_freq=dp.get("powerline", {}).get("freq_hz", 0),
                powerline_amplitude_db=dp.get("powerline", {}).get("amplitude_db", 0),
                dominant_frequency=dp.get("frequency", {}).get("dominant_hz", 0),
                effective_bandwidth=dp.get("frequency", {}).get("effective_bandwidth_hz", 0),
                snr_per_band=dp.get("frequency", {}).get("snr_per_band", {}),
                drift_severity=dp.get("drift", {}).get("severity", 0),
                has_significant_drift=dp.get("drift", {}).get("significant", False),
                channel_consistency=dp.get("channels", {}).get("consistency", 1.0),
                n_bad_channels=dp.get("channels", {}).get("n_bad", 0),
                bad_channel_names=dp.get("channels", {}).get("bad_names", []),
                flat_channel_ratio=dp.get("channels", {}).get("flat_ratio", 0),
                artifact_ratio=dp.get("artifacts", {}).get("ratio", 0),
                has_extreme_amplitudes=dp.get("artifacts", {}).get("extreme_amplitudes", False),
                dynamic_range_db=dp.get("artifacts", {}).get("dynamic_range_db", 0),
                has_nans=dp.get("data", {}).get("has_nans", False),
                nan_ratio=dp.get("data", {}).get("nan_ratio", 0),
                sampling_rate=dp.get("data", {}).get("sampling_rate", 0),
                n_channels=dp.get("data", {}).get("n_channels", 0),
                duration_s=dp.get("data", {}).get("duration_s", 0),
                noise_score=dp.get("scores", {}).get("noise", 0),
                quality_score=dp.get("scores", {}).get("quality", 1.0),
            )

            routed = route_pipeline(profile, modality, paradigm,
                                    scenario=args.get("scenario") or "research")
            data_profile_dict = dp
        except Exception as exc:
            logger.debug("Adaptive routing failed: %s", exc)

    # Use routed pipeline if available, else fall back to static recommendations
    if routed:
        steps = routed.steps
    else:
        PIPELINE_RECOMMENDATIONS = {
            "eeg": {
                "motor_imagery": ["notch:50", "bandpass:0.5,40", "resample:256", "scale:robust"],
                "erp": ["notch:50", "bandpass:0.1,30", "resample:256", "scale:standard"],
                "ssvep": ["notch:50", "bandpass:5,45", "resample:256", "scale:robust"],
                "default": ["notch:50", "bandpass:0.5,40", "resample:256", "scale:robust"],
            },
            "seeg": {
                "default": ["bipolar_ref", "notch:50", "bandpass:1,200", "scale:robust"],
            },
            "ecog": {
                "default": ["bipolar_ref", "notch:50", "bandpass:1,200", "scale:robust"],
            },
            "meg": {
                "default": ["notch:50", "bandpass:1,100", "resample:500", "scale:robust"],
            },
            "spike": {
                "default": ["bin:100", "scale:standard"],
            },
        }
        mod_pipelines = PIPELINE_RECOMMENDATIONS.get(modality, PIPELINE_RECOMMENDATIONS["eeg"])
        steps = mod_pipelines.get(paradigm, mod_pipelines.get("default", []))

    # When analysis_goal=generic, override with the
    # broad-coverage Generic Safe Defaults table. The static
    # PIPELINE_RECOMMENDATIONS above are paradigm-tuned (and reasonable
    # given a real paradigm); generic mode means "no signal from user, give
    # me defaults that won't harm any downstream task" — that's what
    # generic_pipeline_defaults() encodes from §1.3.
    _goal_for_default = (args.get("analysis_goal") or "").strip()
    if _goal_for_default == "generic":
        try:
            from easybci_lib.tools.neural_processing.preprocess.generic_defaults import (
                generic_pipeline_defaults,
            )
            _gd = generic_pipeline_defaults(fingerprint if isinstance(fingerprint, dict) else {})
            steps = _gd["steps"]
        except Exception as exc:
            logger.debug("generic_pipeline_defaults skipped (%s); keeping static steps", exc)

    # --- Web search enhancement ---
    from easybci_lib.tools.neural_processing.research.complexity_classifier import classify_complexity

    has_exact_match = routed is not None or paradigm in (
        PIPELINE_RECOMMENDATIONS.get(modality, {}) if not routed else {}
    )
    has_proven = len(proven_matches) > 0

    level = classify_complexity(
        fingerprint=fingerprint,
        user_intent=user_intent,
        modality=modality,
        paradigm=paradigm,
        matched_skill=paradigm if has_exact_match else None,
        proven_match=has_proven,
    )

    web_evidence = None
    if level >= 2:
        try:
            web_evidence = _research_for_suggestion(modality, paradigm, user_intent, level)
        except Exception as exc:
            logger.debug("Web research failed during suggest_pipeline: %s", exc)

    # Inject scenario bias so the LLM adjusts parameter choices accordingly.
    _scenario_bias = ""
    try:
        from easybci_lib.tools.neural_processing.preprocess.scenario import get_scenario
        _sc = get_scenario(args.get("scenario") or "research")
        _scenario_bias = _sc.param_bias_notes
    except Exception:
        pass

    # Build response
    # Recommend only what the generated pipeline can run: a non-runnable
    # default is swapped for its first substitute (dropped when there is none
    # or the substitute is already present) and reported, so propose does
    # not bounce on a step the system itself suggested.
    _bad_rec = _check_runnable(steps)
    if _bad_rec:
        _bad_idx = {p["index"]: p for p in _bad_rec}
        _present = {str(s).split(":", 1)[0].strip() for s in steps}
        _kept_steps = []
        for _i, _s in enumerate(steps):
            _p = _bad_idx.get(_i)
            if _p is None:
                _kept_steps.append(_s)
                continue
            _sub = next(iter(_p.get("substitutes") or []), None)
            if _sub and _sub not in _present:
                _kept_steps.append(_sub)
                _present.add(_sub)
                _p["replaced_by"] = _sub
            else:
                _p["replaced_by"] = None
        steps = _kept_steps

    result = {
        "success": True,
        "modality": modality,
        "paradigm": paradigm,
        "recommended_steps": steps,
        "description": " → ".join(steps),
        "complexity_level": level,
        "runnable_operators": _runnable_operators(),
    }
    if _bad_rec:
        result["non_runnable_recommended"] = _bad_rec
    if _scenario_bias:
        result["scenario_bias"] = _scenario_bias

    # Include adaptive routing details
    if routed:
        result["adaptive_routing"] = {
            "enabled": True,
            "adaptations_made": routed.adaptations_made,
            "profile_summary": routed.profile_summary,
            "decisions": [
                {"step": d.step, "action": d.action, "reason": d.reason}
                for d in routed.decisions
            ],
        }
    else:
        result["adaptive_routing"] = {"enabled": False, "reason": "No data profile available"}

    # Include proven pipeline matches
    if proven_matches:
        best = proven_matches[0]
        result["proven_matches"] = [best.to_dict()] + [
            {"name": m.entry.name, "similarity": round(m.similarity, 3),
             "modality": m.entry.modality, "steps": m.entry.steps}
            for m in proven_matches[1:3]
        ]
        # Strict analysis_goal gate for Reuse Mode: emit proven_recommendation
        # (which the SKILL.md Step 4 contract treats as a hard signal to Reuse)
        # only when the matched entry's analysis_goal exactly equals the query
        # goal. Legacy entries with an empty analysis_goal are visible in
        # proven_matches above for reference, but are NOT promoted to a Reuse
        # recommendation — that prevents replaying a feature_extraction
        # pipeline for an online_inference request.
        _query_goal = (args.get("analysis_goal") or "").strip().lower()
        _entry_goal = (best.entry.analysis_goal or "").strip().lower()
        _goal_ok = bool(_query_goal) and bool(_entry_goal) and _query_goal == _entry_goal
        if best.similarity > 0.6 and best.entry.steps and _goal_ok:
            _is_reference = (
                getattr(best.entry, "source_kind", "") == "reference_import"
                and getattr(best.entry, "adaptation_slots", None)
            )
            if _is_reference and isinstance(inspection_report, dict) and inspection_report:
                from easybci_lib.tools.neural_processing.proven_adapt import adapt_pipeline
                _adapted = adapt_pipeline(
                    best.entry.steps, best.entry.adaptation_slots, inspection_report,
                    gold_n_channels=best.entry.n_channels,
                    gold_modality=best.entry.modality,
                )
                if _adapted.out_of_range:
                    result["proven_reuse_out_of_range"] = {
                        "name": best.entry.name,
                        "similarity": round(best.similarity, 2),
                        "reasons": _adapted.out_of_range_reasons,
                        "note": "Out of adaptation range — fall back to New-Plan Mode.",
                    }
                else:
                    result["proven_recommendation"] = {
                        "name": best.entry.name,
                        "steps": _adapted.steps,
                        "similarity": round(best.similarity, 2),
                        "analysis_goal": best.entry.analysis_goal,
                        "reuse_contract": "adaptive_reference",
                        "source_kind": "reference_import",
                        "reference_origin": getattr(best.entry, "reference_origin", ""),
                        "adaptation_report": _adapted.self_report,
                        "qc_baselines": getattr(best.entry, "qc_baselines", {}),
                        "reuse_note": (
                            "Adaptive reference: skeleton locked, values adapted from this recording."
                            " Pass its epoch_window + epoch_window_basis={source:'proven_skill'} to propose."
                        ),
                        **_proven_window_fields(best.entry),
                    }
                    result["next_action"] = {
                        "next_tool": "batch_process_adaptive",
                        "must_present": True,
                        "workflow": "reference_adaptive",
                        "hint": (
                            "A proven reference skill exists. Load the "
                            "reference_adaptive workflow: "
                            "skill_view('pipeline/workflows/reference_adaptive') "
                            "and follow it. Use batch_process_adaptive — do NOT "
                            "write custom scripts (work_dir is sealed)."
                        ),
                    }
            else:
                result["proven_recommendation"] = {
                    "name": best.entry.name,
                    "steps": best.entry.steps,
                    "similarity": round(best.similarity, 2),
                    "analysis_goal": best.entry.analysis_goal,
                    "reuse_contract": "full_flow_required",
                    "reuse_note": (
                        "Proven pipeline matched. Lock steps+params; run full flow per SKILL.md Step 2.0."
                        " Pass its epoch_window + epoch_window_basis={source:'proven_skill'} to propose."
                    ),
                    **_proven_window_fields(best.entry),
                }
                result["next_action"] = {
                    "next_tool": "batch_process_adaptive",
                    "must_present": True,
                    "workflow": "reference_adaptive",
                    "hint": (
                        "A proven skill matched. Load the reference_adaptive "
                        "workflow: skill_view('pipeline/workflows/reference_adaptive') "
                        "and follow it. Use batch_process_adaptive — do NOT "
                        "write custom scripts (work_dir is sealed)."
                    ),
                }
        elif best.similarity > 0.6 and best.entry.steps:
            # Similarity passes but goal mismatch / missing — surface a clear
            # downgrade reason so reasoning.md can explain why we fell back
            # to New-Plan Mode despite a top match.
            if not _entry_goal:
                _reason = (
                    f"proven match '{best.entry.name}' rejected: "
                    f"entry has no analysis_goal (legacy skill)"
                )
            elif not _query_goal:
                _reason = (
                    f"proven match '{best.entry.name}' rejected: "
                    f"query analysis_goal missing (required for Reuse gate)"
                )
            else:
                _reason = (
                    f"proven match '{best.entry.name}' rejected: "
                    f"goal mismatch ({_entry_goal} vs {_query_goal})"
                )
            result["proven_reuse_rejected"] = {
                "name": best.entry.name,
                "similarity": round(best.similarity, 2),
                "reason": _reason,
            }

    if _alg_name and result.get("proven_recommendation"):
        # Algorithm runs always plan through new_pipeline: the proven steps are
        # the starting proposal, checked against the input contract like any other.
        _rec = result["proven_recommendation"]
        _rec["reuse_contract"] = "propose_via_new_pipeline"
        _rec["reuse_note"] = (
            f"Proven for the same decoder ({_alg_name}). Propose these steps with plan_pipeline "
            "(its epoch_window + epoch_window_basis={source:'proven_skill'}); the input contract and "
            "the decoder-guided search apply as usual.")
        result["next_action"] = {
            "next_tool": "plan_pipeline",
            "must_present": True,
            "workflow": "new_pipeline",
            "hint": ("Algorithm run: follow skill_view('pipeline/workflows/new_pipeline') and propose the "
                     "proven steps with plan_pipeline — do NOT use batch_process_adaptive."),
        }

    if web_evidence and web_evidence.get("confidence", 0) > 0.3:
        result["web_evidence"] = _compact_web_evidence_for_context(web_evidence)
        result["note"] = f"Web research confidence: {web_evidence['confidence']:.0%}."
    else:
        result["note"] = "Standard recommendations."

    # Surface the web_evidence prepared by _handle_plan_pipeline
    # (mandatory call when research_preprocessing is available). Falls back to
    # an "unavailable" envelope when the dispatch entry didn't run (e.g. tests
    # invoking _handle_suggest_pipeline directly).
    _dispatch_evidence = args.get("_web_evidence")
    if _dispatch_evidence is not None:
        question = _build_research_question(args)["question"]
        result["web_evidence"] = _compact_web_evidence_for_context(
            _shape_web_evidence_payload(_dispatch_evidence, question=question)
        )

    # --- Contradiction detection: paradigm requires events but data has none ---
    contradictions = _detect_paradigm_contradictions(paradigm, fingerprint)
    if contradictions:
        result["contradictions"] = contradictions
        result["has_contradictions"] = True

    # --- Label type classification (if sidecar/event info available) ---
    label_type_info = _classify_label_from_fingerprint(fingerprint)
    if label_type_info:
        result["label_type"] = label_type_info

    # T1.4 — surface the negatives prompt block (computed by
    # `_do_handle_plan_pipeline` from ExperienceStore.find_relevant_negatives)
    # so the LLM treats it as a hard hint when picking steps.
    _neg_block = args.get("_negatives_block")
    if _neg_block:
        result["negatives_hint"] = _neg_block

    # Additive guidance: after suggest, the next step is propose_pipeline
    # (which stages a proposal for user confirmation). Reduces re-suggest loops.
    if result.get("success") and "next_action" not in result:
        result["next_action"] = {
            "next_tool": "propose_pipeline",
            "hint": (
                "Call propose_pipeline with the recommended_steps above. "
                "Map each step to the evidence-driven form with param_evidence "
                "(source: inspection_report / paradigm_skill / web_evidence / "
                "empirical_default). Use ONLY operators in runnable_operators — "
                "propose_pipeline rejects any other step. Do NOT call skill_view "
                "on individual operators — the suggest return already contains "
                "all parameters."
            ),
        }

    _oc = _ocular_block(args, _resolve_work_dir_from_args(args),
                        result.get("recommended_steps") or [],
                        analysis_goal=args.get("analysis_goal"), modality=modality,
                        paradigm=paradigm)
    if _oc:
        result["ocular_artifact"] = _oc
    _dq = _dataset_quality_block(_resolve_work_dir_from_args(args))
    if _dq:
        result["dataset_quality"] = _dq

    _attach_algorithm(result, _algorithm_plan(
        args, _resolve_work_dir_from_args(args), result.get("recommended_steps") or [],
        analysis_goal=args.get("analysis_goal"), modality=modality,
        epoch_window=args.get("epoch_window"), tool="propose_pipeline"))
    _attach_memory_footprint(result, args)
    return cap_return(result)


def _research_for_suggestion(modality, paradigm, user_intent, level):
    """Run web research and return evidence dict (or None on failure)."""
    from easybci_lib.tools.neural_processing.research.query_builder import build_queries
    from easybci_lib.tools.neural_processing.research.search_cache import SearchCache
    from easybci_lib.tools.neural_processing.research.evidence_synthesizer import synthesize_evidence

    question = user_intent or f"{paradigm} {modality} preprocessing best practices"
    cache = SearchCache()
    cached = cache.get(modality, paradigm, question)
    if cached:
        return cached

    queries = build_queries(level=level, modality=modality, paradigm=paradigm, question=question)
    if not queries:
        return None

    search_results, _search_errors, provider_name, _discarded = _execute_research_searches(
        queries, modality=modality, paradigm=paradigm,
    )
    if not search_results:
        return None

    report = synthesize_evidence(
        search_results=search_results,
        modality=modality,
        paradigm=paradigm,
        question=question,
    )

    evidence = report.to_dict()
    evidence["provider"] = provider_name
    evidence["discarded"] = _discarded
    cache.put(modality, paradigm, question, evidence)
    return evidence


# Paradigms that require event-locked epoching (point events with onset times)
_PARADIGMS_REQUIRING_EVENTS = {
    "erp", "p300", "n400", "mmn", "n170", "n200",
    "motor_imagery", "mi",
    "ssvep",
    "oddball",
    "go_nogo", "gonogo",
    "flanker", "stroop",
}

# Paradigms that work without events (resting state, continuous, session-level)
_PARADIGMS_NO_EVENTS_OK = {
    "resting_state", "rest", "resting",
    "sleep", "sleep_staging",
    "fatigue", "drowsiness",
    "continuous", "default",
}


def _detect_paradigm_contradictions(paradigm: str, fingerprint) -> list:
    """Detect contradictions between paradigm requirements and data availability.

    Returns a list of warning dicts, empty if no contradictions found.
    """
    if not paradigm or not isinstance(fingerprint, dict):
        return []

    contradictions = []
    paradigm_lower = paradigm.lower().replace("-", "_").replace(" ", "_")

    # Check if paradigm needs events
    needs_events = paradigm_lower in _PARADIGMS_REQUIRING_EVENTS
    if not needs_events:
        return []

    # Determine event availability from fingerprint
    has_embedded_events = False
    has_sidecar_events = False
    n_events = 0

    # Check embedded events
    events_info = fingerprint.get("events")
    if events_info and isinstance(events_info, dict):
        n_events = events_info.get("n_events", 0)
        has_embedded_events = n_events > 0

    # Check event_sources report
    event_sources = fingerprint.get("event_sources")
    if isinstance(event_sources, dict):
        status = event_sources.get("status", "")
        if status == "none_detected":
            has_embedded_events = False
            has_sidecar_events = False
        elif status == "sidecar_only":
            has_sidecar_events = True
        elif status == "available":
            has_embedded_events = True
        sources = event_sources.get("sources", [])
        for src in sources:
            if src.get("source") == "sidecar":
                has_sidecar_events = True

    # Check sidecar_files directly
    sidecar_files = fingerprint.get("sidecar_files", [])
    for sf in sidecar_files:
        if sf.get("type_guess") == "events":
            has_sidecar_events = True
            break

    # Paradigm requires events but none found
    if needs_events and not has_embedded_events and not has_sidecar_events:
        contradictions.append({
            "type": "paradigm_event_mismatch",
            "severity": "error",
            "paradigm": paradigm,
            "message": (
                f"Paradigm '{paradigm}' requires event-locked epoching, but no events "
                f"were detected in the data (neither embedded annotations nor sidecar event files). "
                f"Segmentation will fail without event markers."
            ),
            "suggestions": [
                "Provide an external event file (CSV/TSV with onset + type columns)",
                "Check if events are stored in a separate .mat or .json file",
                "If this is continuous (no-event) data, consider changing paradigm to 'resting_state' or using sliding_windows",
            ],
        })

    # Events are very sparse for the paradigm
    if needs_events and has_embedded_events and n_events < 5:
        duration_s = fingerprint.get("duration_seconds", 0)
        contradictions.append({
            "type": "sparse_events",
            "severity": "warning",
            "paradigm": paradigm,
            "message": (
                f"Only {n_events} events found in {duration_s:.0f}s of data. "
                f"Paradigm '{paradigm}' typically requires more trials for meaningful analysis."
            ),
            "suggestions": [
                "Verify event extraction was complete (some events may be in sidecar files)",
                "Check if annotations use non-standard descriptions that were not parsed",
                f"Consider whether {n_events} trials is sufficient for your analysis",
            ],
        })

    return contradictions


def _classify_label_from_fingerprint(fingerprint) -> dict:
    """Attempt to classify label type from inspect fingerprint data.

    Returns label type info dict or None if insufficient data.
    """
    if not isinstance(fingerprint, dict):
        return None

    try:
        from easybci_lib.tools.neural_processing.io.label_classifier import classify_label_type, LabelType
    except ImportError:
        return None

    # Try classification from event_sources
    event_sources = fingerprint.get("event_sources")
    if isinstance(event_sources, dict):
        sources = event_sources.get("sources", [])
        if sources:
            # Build synthetic event list for classification
            for src in sources:
                if src.get("source") == "embedded" and src.get("n_events", 0) > 0:
                    # Embedded events with type distribution
                    n_events = src["n_events"]
                    types = src.get("types", ["unknown"])
                    synthetic_events = [
                        {"onset": float(i), "duration": 0.0, "type": types[i % len(types)]}
                        for i in range(min(n_events, 20))
                    ]
                    result = classify_label_type(synthetic_events)
                    if result["confidence"] > 0.5:
                        return {
                            "label_type_name": result["label_type_name"],
                            "strategy": result["strategy"],
                            "confidence": result["confidence"],
                        }

    # Check sidecar event files for label classification
    sidecar_files = fingerprint.get("sidecar_files", [])
    for sf in sidecar_files:
        if sf.get("type_guess") == "events" and sf.get("path"):
            try:
                n_samples = fingerprint.get("n_samples", 0)
                freq = fingerprint.get("frequency_hz", 0)
                duration = fingerprint.get("duration_seconds", 0)
                result = classify_label_type(
                    sf["path"],
                    n_samples=n_samples,
                    frequency=freq,
                    data_duration=duration,
                )
                if result["confidence"] > 0.5:
                    return {
                        "label_type_name": result["label_type_name"],
                        "strategy": result["strategy"],
                        "confidence": result["confidence"],
                        "source_file": sf.get("filename", ""),
                    }
            except Exception:
                pass

    return None


def _project_step_dict_to_str(s: dict) -> str:
    """Project a structured proposal step dict to its ``operator:params`` string
    form, for enforcement in string-space."""
    return _step_to_string(s)


def _scan_final_channels(work_dir) -> Optional[list]:
    """Final dataset channel set from the current scan (propose time)."""
    block = _dataset_quality_block(work_dir)
    if block and (block.get("n_kept") or 0) >= 2:
        return block.get("final_channels")
    return None


def _enforce_proposal_step_dicts(raw_steps: list, *, analysis_goal: str,
                                 final_channels: Optional[list] = None) -> list:
    """Apply the goal-driven channel-cleanup injection ONCE, at proposal
    construction, to a structured (dict) step list.

    The evidence propose path stores structured steps (operator/method/params/
    param_evidence). To keep proposal.json the authoritative final plan — the
    same invariant the legacy path already satisfies — the injection is
    materialized here as visible steps rather than deferred to codegen. Existing
    steps keep their param_evidence; injected steps (which carry none) become
    minimal dicts, matching the legacy proposal shape.

    Enforcement runs in string-space (``_enforce_clean_output`` inserts/replaces
    whole operators, never mutates existing params), then the result is mapped
    back to dicts in the enforced order.
    """
    from collections import deque
    try:
        from easybci_lib.tools.neural_processing.codegen.generator import (
            _enforce_clean_output,
        )
    except Exception:
        return list(raw_steps)
    projected = [_project_step_dict_to_str(s) for s in raw_steps if isinstance(s, dict)]
    try:
        enforced = _enforce_clean_output(projected, analysis_goal=analysis_goal,
                                         final_channels=final_channels)
    except Exception:
        return list(raw_steps)
    by_str: dict = {}
    for s in raw_steps:
        if isinstance(s, dict):
            by_str.setdefault(_project_step_dict_to_str(s), deque()).append(s)
    out: list = []
    for step_str in enforced:
        q = by_str.get(step_str)
        if q:
            out.append(q.popleft())
        else:
            op, _, praw = step_str.partition(":")
            out.append({
                "operator": op,
                "method": "",
                "params": {"raw": praw} if praw else {},
                "param_evidence": {},
            })
    return out


def _proposal_data_info_from_args(args: dict) -> tuple:
    """``(data_info, input_path)`` from the inspection report a propose call
    references — embedded in proposal.json so the README "Input Data" table
    survives middle_process/ cleanup. Fail-open: ``({}, "")``."""
    try:
        _insp_path = args.get("inspection_report_path")
        if not _insp_path or not Path(_insp_path).is_file():
            return {}, str(args.get("data_path") or "")
        _insp = json.loads(Path(_insp_path).read_text(encoding="utf-8"))
        _fp = (_insp or {}).get("fingerprint") or {}
        info = {
            k: v for k, v in {
                "n_channels": _fp.get("n_channels"),
                "frequency_hz": _fp.get("sampling_freq_hz"),
                "duration_seconds": _fp.get("duration_s"),
                "format": _fp.get("format"),
            }.items() if v not in (None, "")
        }
        return info, str(_insp.get("data_path") or args.get("data_path") or "")
    except Exception:  # noqa: BLE001
        return {}, str(args.get("data_path") or "")


def _align_rationale(raw_steps: list, final_steps: list, rationale: list, *,
                     analysis_goal: Optional[str] = None) -> tuple:
    """Re-key ``rationale`` (aligned with ``raw_steps``) onto ``final_steps``.

    Steps injected by plan construction (``_enforce_clean_output``) get the
    reason they were added. Only a rationale count that does not match the
    caller's own steps is a warning. Returns ``(aligned_rationale, warning_or_None)``.
    """
    rationale = list(rationale or [])
    keys = [_step_to_string(s) for s in raw_steps]
    warning = None
    if rationale and len(rationale) != len(raw_steps):
        warning = (f"rationale has {len(rationale)} entries for the {len(raw_steps)} steps you wrote — "
                   "rationale[i] must describe steps[i]; steps the system inserts need none.")
    pool: dict = {}
    for i, k in enumerate(keys):
        pool.setdefault(k, []).append(rationale[i] if i < len(rationale) else "")
    out = []
    for s in final_steps:
        k = _step_to_string(s)
        if pool.get(k):
            out.append(pool[k].pop(0))
        else:
            out.append("[system-inserted] " + _inserted_step_reason(k, analysis_goal=analysis_goal))
    return out, warning


def _epoch_window_plan(args: dict, work_dir) -> dict:
    """Window decision + reasoning sections + hints for a proposal (fail-open).

    Returns ``{decision, sections_md, understanding, unread, hint}``; the
    decision's ``epoch_window`` replaces ``args['epoch_window']`` downstream.
    Whether the recording has trial events comes from the inspection report —
    continuous recordings (any modality) get a ``not_applicable`` decision.
    """
    empty = {"decision": None, "sections_md": "", "understanding": None, "unread": [], "hint": None}
    if _decide_epoch_window is None:
        return empty
    try:
        du = args.get("dataset_understanding") if isinstance(args.get("dataset_understanding"), dict) else None
        report = None
        _rp = args.get("inspection_report_path")
        if not _rp and work_dir:
            _rp = str(Path(work_dir) / "middle_process" / "inspection_report.json")
        if _rp and Path(_rp).is_file():
            report = json.loads(Path(_rp).read_text(encoding="utf-8"))
        fixed = None
        if work_dir and _decoder_profile is not None:
            fixed = _decoder_profile.fixed_window_s(_decoder_profile.load_profile(work_dir))
        decision = _decide_epoch_window(args.get("epoch_window"), du, args.get("epoch_window_basis"),
                                        has_trial_events=_trial_events_present(report),
                                        fixed_length_s=fixed)
        docs: list = []
        if work_dir:
            _sv = Path(work_dir) / "middle_process" / "dataset_survey.json"
            if _sv.is_file():
                docs = [d["path"] for d in json.loads(_sv.read_text(encoding="utf-8")).get("docs") or []]
        unread = _unread_docs(docs) if docs else []
        hint = None
        if docs and not du:
            if decision.get("source") == _WINDOW_NOT_APPLICABLE:
                hint = ("This dataset has documentation ({}). Read it and pass "
                        "dataset_understanding (sources + notes: bad channels, units, "
                        "reference, files not to use) in the next propose call.").format(", ".join(docs))
            else:
                hint = ("This dataset has documentation ({}). Read it and pass "
                        "dataset_understanding (sources + trial_timeline + notes) and "
                        "epoch_window_basis in the next propose call.").format(", ".join(docs))
        return {"decision": decision,
                "sections_md": _render_window_sections(du, decision, unread_docs=unread),
                "understanding": du, "unread": unread, "hint": hint}
    except Exception as exc:  # noqa: BLE001
        logger.debug("epoch window plan skipped: %s", exc)
        return empty


def _attach_window_plan(result: dict, plan: dict) -> None:
    if plan.get("decision") is not None:
        result["epoch_window_decision"] = plan["decision"]
    if plan.get("unread"):
        result["unread_dataset_docs"] = plan["unread"]
    if plan.get("hint"):
        result["dataset_understanding_hint"] = plan["hint"]


_DQ_MAX_FILES = 40


def _dataset_quality_payload(judgment: dict) -> dict:
    """Plan-facing view of a dataset_qc judgment (no thresholds noise)."""
    files = judgment.get("files") or []
    flagged = (any(f.get("excluded") or f.get("bad_channels") for f in files)
               or bool(judgment.get("dataset_bad_channels")))
    out = {k: judgment.get(k) for k in ("n_files", "n_kept", "excluded_subjects",
                                        "dataset_bad_channels", "handling", "positions",
                                        "final_channels")}
    # Only files with a finding, capped: the full table is middle_process/dataset_qc.json.
    shown = [f for f in files if f.get("excluded") or f.get("bad_channels")][:_DQ_MAX_FILES]
    out["files"] = [{k: f.get(k) for k in ("file_id", "subject_id", "session_id", "excluded",
                                           "exclude_reasons", "bad_channel_reasons")}
                    for f in shown]
    out["files_clean"] = sum(1 for f in files if not (f.get("excluded") or f.get("bad_channels")))
    out["files_omitted"] = len(files) - len(shown) - out["files_clean"]
    out["must_present"] = bool(len(files) >= 2 and flagged)
    hint = {"interpolate": "Plan interpolate_bads (set_montage:standard_1005 first when "
                           "positions are standard_names) so every kept file keeps the final set.",
            "drop": "No electrode positions: the final set already excludes every bad channel; "
                    "drop_bads removes them per file.",
            "per_subject_drop": "Invasive data: each file drops its own bad channels; "
                                "channel sets differ across files."}.get(out.get("handling"), "")
    out["hint"] = ("Show the excluded files, per-file bad channels and the final channel set "
                   "to the user with the proposal. " + hint + " To change it, re-run "
                   "scan_dataset_quality with force_include / force_exclude / extra_bad_channels.")
    return out


def _dataset_quality_block(work_dir, steps=None) -> Optional[dict]:
    """dataset_quality block from middle_process/dataset_qc.json (None without a scan).

    With ``steps``, warns when files keep bad channels the final set needs but
    no ``interpolate_bads`` step is planned — equalize_channels would fail."""
    if not work_dir:
        return None
    try:
        from easybci_lib.tools.neural_processing.io.dataset_scan import load_dataset_qc
        qc = load_dataset_qc(work_dir)
        if not qc:
            return None
        block = _dataset_quality_payload(qc["judgment"])
    except Exception as exc:  # noqa: BLE001
        logger.debug("dataset quality block skipped: %s", exc)
        return None
    if steps is not None and block.get("handling") == "interpolate":
        ops = {(s.get("operator") if isinstance(s, dict) else str(s).split(":", 1)[0]).strip()
               for s in steps}
        final = set(block.get("final_channels") or [])
        needs = sorted({f["file_id"] for f in block["files"] if not f.get("excluded")
                        and final & set(f.get("bad_channel_reasons") or {})})
        if needs and "interpolate_bads" not in ops:
            block["step_warning"] = (
                "files {} have bad channels inside the final set but no interpolate_bads "
                "step is planned — equalize_channels will fail on them. Add interpolate_bads "
                "(after set_montage:standard_1005 when positions are standard_names) before "
                "any re-reference / ICA.".format(needs))
            block["must_present"] = True
    return block


def _inspection_report_dict(args: dict, work_dir) -> dict:
    """The inspection report a plan call references (``{}`` when absent)."""
    rp = args.get("inspection_report_path")
    if not rp and work_dir:
        rp = str(Path(work_dir) / "middle_process" / "inspection_report.json")
    try:
        if rp and Path(rp).is_file():
            return json.loads(Path(rp).read_text(encoding="utf-8")) or {}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _declared_data_unit(args: dict, work_dir) -> Optional[str]:
    """Signal unit the dataset documentation states (``dataset_understanding.data_unit``),
    from the plan call or, after confirm, ``plan/dataset_understanding.json``."""
    du = args.get("dataset_understanding")
    if isinstance(du, dict):
        return _normalize_unit(du["data_unit"]) if du.get("data_unit") else None
    return _decoder_contract.declared_data_unit(work_dir) if work_dir else None


def _algorithm_plan(args: dict, work_dir, steps, *, analysis_goal, modality, epoch_window,
                    tool: str) -> dict:
    """Algorithm-profile block, ``## Algorithm`` section and proposal fields for a plan.

    Empty when no ``define_decoder`` profile exists. ``rejection`` is the
    envelope to return when the steps violate the input contract.
    """
    empty = {"block": None, "section_md": "", "fields": {}, "plan_files": {}, "rejection": None,
             "search_defaults": None}
    if work_dir is None or _decoder_profile is None:
        return empty
    profile = _decoder_profile.load_profile(work_dir)
    if not profile:
        return empty
    block = _decoder_contract.check_contract(
        list(steps or []), profile, epoch_window=epoch_window, analysis_goal=analysis_goal,
        **_decoder_contract.contract_inputs(_inspection_report_dict(args, work_dir), modality=modality,
                                            declared_unit=_declared_data_unit(args, work_dir)))
    scenario = profile.get("validation_scenario") or {}
    search_defaults = None
    if _search_defaults is not None:
        try:
            search_defaults = _search_defaults.preview(
                work_dir=work_dir, steps=[_step_to_string(s) for s in steps or []], epoch_window=epoch_window,
                profile=profile, report=_inspection_report_dict(args, work_dir), modality=modality,
                goal=analysis_goal or "generic", final_channels=_scan_final_channels(work_dir),
                trial_labels=normalize_trial_labels(args.get("trial_labels")))
        except Exception as exc:  # noqa: BLE001 — a failing preview must not block the plan
            logger.debug("decoder search preview skipped: %s", exc)
    return {
        "block": block,
        "section_md": (_render_algorithm_section(profile, block, scenario)
                       + (_search_defaults.render_section(search_defaults) if search_defaults else "")),
        "search_defaults": search_defaults,
        "fields": {
            "algorithm": {"name": profile.get("name"), "kind": profile.get("kind"),
                          "source": profile.get("source"),
                          "profile_sha256": _decoder_profile.profile_sha256(profile)},
            "algorithm_contract": block,
            "validation_scenario": scenario,
            "deliverables_reason": _ALGORITHM_CONTRACT_REASON,
        },
        "plan_files": {_decoder_profile.PLAN_NAME: json.dumps(profile, ensure_ascii=False, indent=2)},
        "rejection": (_decoder_contract.contract_envelope(block, tool=tool)
                      if block["violations"] else None),
    }


def _attach_algorithm(result: dict, plan: dict) -> None:
    if plan["block"]:
        result["algorithm_contract"] = plan["block"]
        result["validation_scenario"] = plan["fields"]["validation_scenario"]
    if plan.get("search_defaults"):
        result["decoder_search_defaults"] = plan["search_defaults"]


def _dataset_quality_md(block: Optional[dict]) -> str:
    if not block:
        return ""
    from easybci_lib.tools.neural_processing.quality.dataset_qc import render_reasoning_section
    return render_reasoning_section(block)


def _governance_audit_md(work_dir) -> str:
    if not work_dir:
        return ""
    from easybci_lib.tools.neural_processing.governance.rules_registry import (
        load_governance_audit,
        render_forensics_markdown,
    )
    audit = load_governance_audit(work_dir)
    if not audit or not (audit.get("summary") or {}).get("must_present"):
        return ""
    return render_forensics_markdown(audit)


def _ocular_block(args: dict, work_dir, steps, *, analysis_goal, modality,
                  paradigm=None) -> Optional[dict]:
    """Plan-time ocular-artifact coverage of the proposed steps (fail-open).

    Reads every per-file inspection report of the work_dir; falls back to
    ``args['inspection_report_path']``.
    """
    if _assess_ocular_multi is None:
        return None
    try:
        report = None
        _rp = args.get("inspection_report_path")
        if _rp and Path(_rp).is_file():
            report = json.loads(Path(_rp).read_text(encoding="utf-8"))
        return _assess_ocular_multi(work_dir, list(steps or []), analysis_goal=analysis_goal,
                                    modality=modality, paradigm=paradigm,
                                    fallback_report=report)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ocular assessment skipped: %s", exc)
        return None


def _handle_propose_pipeline_evidence(args, **kw):
    """Evidence-driven propose: validates step-level param_evidence, hydrates
    missing entries from the parameter-uncertainty registry, and STAGES the
    full plan/ deliverable inside ``middle_process/proposal.staged.json``
    (proposal.json + goal.json + web_evidence.json + reasoning.md as text
    blobs in the envelope). Nothing lands under plan/ here — the actual files
    materialize only when the user confirms via ``mark_proposal_confirmed``,
    so iterative modify cycles never leave partial drafts behind.
    """
    # Contract: every proposal must reference a fresh inspection_report.
    err = _require_inspection_report(args)
    if err is not None:
        return json.dumps(err)

    from pathlib import Path as _Path
    from easybci_lib.tools.neural_processing.research.parameter_evidence import ParameterEvidence
    from easybci_lib.tools.neural_processing.research.parameter_evidence import coerce_confidence as _coerce_confidence
    from easybci_lib.tools.neural_processing.research import parameter_registry as pr

    output_path = args.get("output_path") or ""
    if not output_path:
        return json.dumps({
            "success": False,
            "error": "output_path is required for evidence-driven propose",
        })

    modality = args.get("modality", "")
    paradigm = args.get("paradigm", "")
    # analysis_goal is validated by _handle_plan_pipeline before
    # dispatch — fall back to "generic" defensively in case this handler is
    # invoked through a non-dispatch path.
    analysis_goal = (args.get("analysis_goal") or "generic").strip() or "generic"
    rationale = args.get("rationale") or []
    raw_steps = args.get("steps") or []

    warnings: list = []
    registry_version = pr.registry_version_hash()

    for i, step in enumerate(raw_steps):
        if not isinstance(step, dict):
            return json.dumps({
                "success": False,
                "error": f"step {i}: expected mapping, got {type(step).__name__}",
            })
        params = step.get("params") or {}
        _op_in = str(step.get("operator") or "").strip()
        if _op_in.lower() in _OPERATOR_RENAMES:
            # canonical name in proposal.json / presented steps, so the search and codegen see one operator
            step["operator"] = _OPERATOR_RENAMES[_op_in.lower()]
            warnings.append(f"step {i}: operator '{_op_in}' written as its canonical name '{step['operator']}'")
        ev_block = step.get("param_evidence")
        if ev_block is None:
            ev_block = {}
            step["param_evidence"] = ev_block
        if not isinstance(ev_block, dict):
            return json.dumps({
                "success": False,
                "error": f"step {i}: param_evidence must be a mapping",
            })

        for pname, raw in list(ev_block.items()):
            if not isinstance(raw, dict) or "source" not in raw:
                return json.dumps({
                    "success": False,
                    "error": (
                        f"step {i}.{pname}: param_evidence entry missing required 'source'"
                    ),
                })

        # Values given only as evidence would otherwise be dropped below and the
        # step would run with no parameters at all.
        if not params and ev_block:
            _from_ev = {k: v.get("value") for k, v in sorted(ev_block.items())}
            return json.dumps({
                "success": False,
                "error": (
                    f"step {i} ({step.get('operator', '')}): params is empty but "
                    f"param_evidence names {sorted(ev_block)} — put the parameter "
                    "values in params; param_evidence only justifies them"
                ),
                "fix_hint": (
                    "If the operator takes no parameters (e.g. drop_bads acting on "
                    "channels marked earlier), delete param_evidence and put the "
                    "reason in `method`. Otherwise set params to "
                    f"{json.dumps(_from_ev, ensure_ascii=False)} and keep "
                    "param_evidence as its justification."
                ),
            })

        for pname in list(ev_block.keys()):
            if pname not in params:
                warnings.append(
                    f"step {i}: param_evidence has extra key '{pname}' "
                    f"not in params; dropped"
                )
                del ev_block[pname]

        for pname, val in params.items():
            if pname in ev_block:
                continue
            d = pr.get_default(
                operator=step.get("operator", ""),
                parameter=pname,
                modality=modality,
                paradigm=paradigm,
            )
            ev_block[pname] = ParameterEvidence(
                operator=step.get("operator", ""),
                parameter=pname,
                value=val,
                source="empirical_default",
                confidence=1.0,
                default_origin=d.origin if d else "operator skill default",
                registry_version=registry_version,
            ).to_dict()
            warnings.append(
                f"step {i}: param_evidence missing for '{pname}'; "
                f"auto-filled empirical_default"
            )

        for pname, raw in ev_block.items():
            raw["registry_version"] = registry_version
            raw.setdefault("cache_key", "")
            if "confidence" in raw:
                raw["confidence"] = _coerce_confidence(raw["confidence"])

    work_dir_path = _Path(output_path)
    middle_dir = work_dir_path / "middle_process"
    middle_dir.mkdir(parents=True, exist_ok=True)

    # Register work_dir so the run's finally hook can finalize (best-effort)
    # even if the LLM stops before confirmation. With the post-confirm plan/
    # lifecycle, finalize will find no plan/ when no confirm happened — that's
    # by design (user never approved); recovery falls back to middle_process/.
    try:
        from easybci_lib.tools.neural_processing.export.finalize import set_current_work_dir
        set_current_work_dir(output_path)
    except Exception:
        pass

    # Shape the web_evidence payload — same content as before, but now it
    # rides in the staging envelope instead of going straight to disk. When
    # research_preprocessing ran (status=ok), the payload carries provider +
    # recommendations + applied_to_steps + confidence; otherwise it carries
    # {status: "unavailable", reason: ...} so the post-confirm deliverable can
    # still render the "unavailable" badge consistently.
    _web_evidence = args.get("_web_evidence") or {"status": "unavailable", "reason": "not invoked"}
    _evidence_payload = _shape_web_evidence_payload(
        _web_evidence,
        question=_build_research_question(args)["question"],
    )

    # Enforce the goal-driven channel cleanup ONCE, here at proposal
    # construction, so proposal.json carries the final authoritative step list
    # (visible to the user at confirm, editable via revise_proposal). Codegen
    # renders it verbatim thereafter — no hidden re-injection downstream. This
    # matches the legacy propose path, which already enforces before storing.
    _enforced_step_dicts = _enforce_proposal_step_dicts(
        [
            {
                "operator": s.get("operator", ""),
                "method": str(s.get("method", "") or ""),
                "params": s.get("params", {}) or {},
                "param_evidence": s.get("param_evidence", {}) or {},
            }
            for s in raw_steps
        ],
        analysis_goal=analysis_goal,
        final_channels=_scan_final_channels(output_path),
    )
    rationale, _rationale_warning = _align_rationale(raw_steps, _enforced_step_dicts, rationale,
                                                     analysis_goal=analysis_goal)
    _ev_data_info, _ev_input_path = _proposal_data_info_from_args(args)
    _wplan = _epoch_window_plan(args, output_path)
    _wdec = _wplan["decision"] or {}
    _epoch_window = _wdec.get("epoch_window", args.get("epoch_window"))
    _ocular = _ocular_block(args, output_path, _enforced_step_dicts,
                            analysis_goal=analysis_goal, modality=modality, paradigm=paradigm)
    _dq = _dataset_quality_block(output_path, _enforced_step_dicts)
    _alg = _algorithm_plan(args, output_path, _enforced_step_dicts, analysis_goal=analysis_goal,
                           modality=modality, epoch_window=_epoch_window, tool="propose_pipeline")
    if _alg["rejection"]:
        return json.dumps(_alg["rejection"], ensure_ascii=False)
    proposal = {
        "modality": modality,
        "paradigm": paradigm,
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "registry_version": registry_version,
        "segment_duration": args.get("segment_duration"),
        "stride": args.get("stride"),
        "epoch_window": _epoch_window,
        "trial_labels": normalize_trial_labels(args.get("trial_labels")),
        "epoch_window_source": _wdec.get("source"),
        "epoch_window_evidence": _wdec.get("evidence"),
        "dataset_quality": _dq,
        **_alg["fields"],
        "steps": _enforced_step_dicts,
        "rationale": rationale,
        "web_evidence": _evidence_payload,
        "data_info": _ev_data_info,
        "input_path": _ev_input_path,
    }
    # Reuse Mode signal (P3): persist the proven-skill name so reuse_mode_guard
    # can recognize Reuse Mode from plan/proposal.json downstream. Only written
    # when non-empty — New-Plan Mode leaves the key absent (guard fail-opens).
    _reuse_source = (args.get("reuse_source") or "").strip()
    _adaptation_report = args.get("adaptation_report") or None
    _assemble_reuse_provenance(
        proposal, reuse_source=_reuse_source, adaptation_report=_adaptation_report
    )
    proposal_json_text = json.dumps(proposal, indent=2, default=str, ensure_ascii=False)

    goal_json_text = json.dumps({
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "modality": modality,
        "paradigm": paradigm,
    }, indent=2, ensure_ascii=False)

    web_evidence_json_text = json.dumps(
        _evidence_payload, indent=2, ensure_ascii=False, default=str,
    )

    # Render reasoning.md to a string. We still run the full render_full_reasoning
    # + banner-prepend chain — only the destination changes from disk to the
    # staging envelope. mark_proposal_confirmed will materialize this text to
    # plan/reasoning.md when the user actually confirms.
    try:
        from easybci_lib.tools.neural_processing.quality.reasoning_writer import render_full_reasoning
        evidence_per_step: list = []
        for s in _enforced_step_dicts:
            block = s.get("param_evidence", {}) or {}
            evidence_per_step.append({
                k: ParameterEvidence.from_dict(v) for k, v in block.items()
            })
        md = render_full_reasoning(
            title=f"{paradigm} {modality} — Reasoning",
            steps=_enforced_step_dicts,
            rationales=rationale,
            evidence_per_step=evidence_per_step,
        )
        _pre_steps_md = (_alg["section_md"] + _governance_audit_md(output_path) + _dataset_quality_md(_dq) + _wplan["sections_md"]
                         + (_render_ocular_section(_ocular) if _ocular else ""))
        if _pre_steps_md:
            _h1, _sep, _rest = md.partition("\n")
            md = _h1 + "\n\n" + _pre_steps_md + _rest.lstrip("\n")
        # Prepend the web-evidence banner so reviewers see, immediately under
        # the title, which search provider (if any) shaped the proposal.
        # Format mirrors `_write_reasoning_md` (the export-time fallback) so
        # the propose-time reasoning.md and the export-time fallback look the
        # same. Only render when the payload is non-trivial.
        if isinstance(_evidence_payload, dict) and _evidence_payload:
            if _evidence_payload.get("status") == "ok" and _evidence_payload.get("recommendations"):
                _provider = _evidence_payload.get("provider") or "unknown provider"
                _confidence = _evidence_payload.get("confidence")
                _applied = _evidence_payload.get("applied_to_steps") or []
                _applied_txt = f" applied to {', '.join(_applied)}" if _applied else ""
                _conf_txt = (
                    f" · confidence {float(_confidence):.2f}"
                    if isinstance(_confidence, (int, float)) else ""
                )
                md = (
                    f"> **Web evidence:** queried {_provider} for SOTA preprocessing"
                    f"{_conf_txt}{_applied_txt}. See `plan/web_evidence.json`.\n\n"
                ) + md
            elif _evidence_payload.get("reason"):
                _reason = _evidence_payload.get("reason", "unknown")
                md = (
                    f"> **Web evidence:** unavailable ({_reason}) — proposal "
                    "uses domain-skill defaults. Configure a web search "
                    "provider for SOTA parameter recommendations.\n\n"
                ) + md
        # Prepend a retracted-citation banner if any flagged citations are
        # recorded in the audit log. Best-effort, never blocks reasoning.md.
        try:
            if _latest_flagged_citation_ids is not None and _get_easybci_home is not None and _build_citation_banner is not None:
                flagged = _latest_flagged_citation_ids(
                    audit_log_path=_get_easybci_home() / "citation_audit.jsonl",
                )
                if flagged:
                    banner = _build_citation_banner([
                        ("registry", f"{len(flagged)} flagged citation(s) — see `easybci registry check`")
                    ])
                    md = banner + md
        except Exception:  # noqa: BLE001
            pass
        # T1.4 — append the negatives prompt block so reasoning.md reviewers
        # see what hints the LLM was given.  ``_negatives_block`` is filled
        # by ``_do_handle_plan_pipeline`` before suggest/propose dispatch.
        _neg_block_for_md = args.get("_negatives_block")
        if _neg_block_for_md:
            md = md + "\n\n## Domain context — known failure modes for similar data\n\n" + _neg_block_for_md.strip() + "\n"
        reasoning_md_text = md
    except Exception as exc:
        logger.error("reasoning_writer failed: %s", exc)
        # the reason goes into the stub itself: presentation_block is never shed by cap_return
        reasoning_md_text = (f"# Reasoning (degraded; renderer failed: {type(exc).__name__}: {str(exc)[:200]})\n\n"
                             "Present the steps from presented_steps_expected with their params.\n")

    # Stage everything in middle_process/proposal.staged.json — this envelope
    # is the single source of truth between propose and confirm. Each new
    # propose call overwrites it, so iterative modify cycles always land on
    # the latest version. mark_proposal_confirmed reads this envelope and
    # materializes plan/ files (and pipeline.yaml for the legacy path) only
    # when the user actually confirms.
    envelope = {
        "version": "1",
        "kind": "evidence",
        "modality": modality,
        "paradigm": paradigm,
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "segment_duration": args.get("segment_duration"),
        "stride": args.get("stride"),
        "epoch_window": _epoch_window,
        "trial_labels": normalize_trial_labels(args.get("trial_labels")),
        "epoch_window_source": _wdec.get("source"),
        "epoch_window_evidence": _wdec.get("evidence"),
        "dataset_quality": _dq,
        **_alg["fields"],
        "decoder_search_defaults": _alg["search_defaults"],
        "web_evidence": _evidence_payload,
        "root_files": {},
        "plan_files": {
            "proposal.json": proposal_json_text,
            "goal.json": goal_json_text,
            "web_evidence.json": web_evidence_json_text,
            "reasoning.md": reasoning_md_text,
            **_alg["plan_files"],
            **({"dataset_understanding.json": json.dumps(_wplan["understanding"], ensure_ascii=False, indent=2)}
               if _wplan["understanding"] else {}),
        },
    }
    staged_path = middle_dir / "proposal.staged.json"

    # Symmetric Phase-1 gate: refuse propose when the user has already
    # confirmed a prior proposal on this work_dir. The previous behavior
    # (silently unlinking proposal.confirmed) caused a resume-time loop
    # where a re-planning LLM would drop the marker and force the user to
    # confirm the same proposal again. Refuse BEFORE writing the staged
    # envelope so on-disk state stays consistent with the rejection.
    _rej = _reject_if_already_confirmed(work_dir_path, "propose_pipeline")
    if _rej is not None:
        return json.dumps(_rej)

    staged_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # Structured pipeline view for Step 7 CONFIRM. The legacy propose branch
    # returns a `viz` field and the SKILL.md CONFIRM step tells the LLM to
    # render it; the evidence branch historically returned only prose
    # (reasoning_preview), which let weaker models collapse the confirmation to
    _evidence_propose_result = {
        "success": True,
        "work_dir": output_path,
        "staged_path": str(staged_path),
        "registry_version": registry_version,
        "warnings": warnings,
        "awaiting_confirmation": True,
        "modality": modality,
        "paradigm": paradigm,
        "analysis_goal": analysis_goal,
        "web_evidence": _compact_web_evidence_for_context(_evidence_payload),
        "proposal": {
            k: ([{sk: sv for sk, sv in s.items() if sk != "param_evidence"}
                 for s in v] if k == "steps" and isinstance(v, list) else v)
            for k, v in proposal.items() if k != "web_evidence"
        },
        "presentation_block": reasoning_md_text,
        "presented_steps_expected": [
            s.get("operator") for s in (proposal.get("steps") or [])
            if isinstance(s, dict) and s.get("operator")
        ],
        "next_action": {
            "next_tool": "mark_proposal_confirmed",
            "hint": "Show full pipeline to user, then call mark_proposal_confirmed(user_decision=..., presented_steps=presented_steps_expected).",
        },
        "note": "Present presentation_block to user, then call mark_proposal_confirmed.",
    }
    if _rationale_warning:
        _evidence_propose_result["rationale_warning"] = _rationale_warning
    try:
        from easybci_lib.tools.neural_processing.preprocess.scenario import get_scenario
        _sc = get_scenario(args.get("scenario") or "research")
        if _sc.param_bias_notes:
            _evidence_propose_result["scenario_bias"] = _sc.param_bias_notes
    except Exception:
        pass
    _attach_window_plan(_evidence_propose_result, _wplan)
    if _ocular:
        _evidence_propose_result["ocular_artifact"] = _ocular
    if _dq:
        _evidence_propose_result["dataset_quality"] = _dq
    _attach_algorithm(_evidence_propose_result, _alg)
    _attach_memory_footprint(_evidence_propose_result, args)
    return cap_return(_evidence_propose_result)


def _handle_propose_pipeline(args, **kw):
    """Internal helper: build full YAML config for user review.

    Two step forms accepted:
      - legacy:    steps = ["notch:50", "bandpass:1,40", ...]
      - evidence:  steps = [{operator, params, param_evidence?}, ...]
    """
    # Contract: every proposal must reference a fresh inspection_report.
    err = _require_inspection_report(args)
    if err is not None:
        return json.dumps(err)

    raw_steps = args.get("steps") or []
    # An ``epoch`` step next to an epoch window / segment duration only repeats it (epoching is
    # built in, not a step): drop it instead of a round trip through the runnability gate.
    _epoch_notes = []
    if args.get("epoch_window") or args.get("segment_duration"):
        _kept = [s for s in raw_steps
                 if _step_to_string(s).split(":", 1)[0].strip().lower() not in ("epoch", "epochs", "epoching")]
        if len(_kept) != len(raw_steps):
            _epoch_notes.append("removed the `epoch` step: epoching is built in and follows "
                                "epoch_window / segment_duration")
            raw_steps = args["steps"] = _kept
    # Plan-time runnability gate: never stage a proposal the user would be
    # asked to confirm when the generated pipeline.py cannot execute a step.
    _bad = _check_runnable(raw_steps)
    if _bad:
        return json.dumps(
            _non_runnable_envelope(_bad, tool="propose_pipeline"), ensure_ascii=False,
        )
    if raw_steps and isinstance(raw_steps[0], dict):
        out = _handle_propose_pipeline_evidence(args, **kw)
        if _epoch_notes:
            try:
                res = json.loads(out)
                res.setdefault("warnings", []).extend(_epoch_notes)
                out = json.dumps(res, ensure_ascii=False)
            except (TypeError, ValueError):
                pass
        return out

    import yaml as _yaml

    # Guard the two fields this legacy string-step branch dereferences by
    # index. `steps` is NOT marked required in the plan_pipeline schema, so an
    # LLM can legitimately reach propose mode (mode="propose" with empty/absent
    # steps) and a bare args["steps"]/args["data_path"] would raise an
    # uncaught KeyError — collapsing the whole tool dispatch into an opaque
    # "Tool execution failed: KeyError" with no guidance. Return a structured
    # error instead (same style as the other guards in this handler).
    if not raw_steps:
        return json.dumps({
            "success": False,
            "error": (
                "propose mode requires a non-empty `steps` array. Either pass "
                "the ordered preprocessing steps, or call plan_pipeline in "
                "suggest mode (omit `mode`/`steps`) to have the system propose "
                "them for you."
            ),
            "field": "steps",
        })
    data_path = args.get("data_path")
    if not data_path:
        return json.dumps({
            "success": False,
            "error": "data_path is required for propose mode (path to the raw neural data file).",
            "field": "data_path",
        })
    register_source_path(data_path)
    steps = raw_steps
    # Analysis_goal is already validated by _handle_plan_pipeline.
    # It flows into pipeline.yaml + plan/goal.json so finalize / build_mini_repo
    # can stamp it into reasoning.md banner and pipeline_record.json.
    analysis_goal = (args.get("analysis_goal") or "generic").strip() or "generic"
    # Enforce that the final pipeline never emits marker /
    # physio (EOG/ECG/Trigger) channels. Do it here so the YAML written below
    # AND the codegen path stay in sync (both consume `steps`).
    # Cleanup is goal-conditional.
    try:
        from easybci_lib.tools.neural_processing.codegen.generator import (
            _enforce_clean_output,
            cleanup_was_appended,
        )
        _orig_steps = list(steps)
        steps = _enforce_clean_output(
            steps, analysis_goal=analysis_goal,
            final_channels=_scan_final_channels(_resolve_work_dir_from_args(args)))
        _output_cleanup_applied = cleanup_was_appended(_orig_steps, steps)
    except Exception as exc:
        logger.debug("_enforce_clean_output skipped (%s); using raw steps", exc)
        _output_cleanup_applied = False
    rationale, _rationale_warning = _align_rationale(
        raw_steps, steps, args.get("rationale", []) or [], analysis_goal=analysis_goal,
    )
    methods = args.get("methods", []) or []
    output_path = args.get("output_path", "")
    modality = args.get("modality", "auto")
    paradigm = args.get("paradigm", "")
    subject_id = args.get("subject_id", "")
    segment_method = args.get("segment_method", "sliding")
    segment_duration = args.get("segment_duration", 2.0)
    stride = args.get("stride", 1.0)
    output_format = args.get("output_format", "auto")
    # Resolve "auto" to a concrete format via format_policy. NWB is the
    # universal default for the preprocessed/ output across every modality;
    # pkl is only chosen when explicitly overridden. resolve_default_format
    # validates the override against {auto, pkl, nwb} and raises ValueError
    # for anything else (legacy hdf5/npz/mat are no longer allowed).
    try:
        from easybci_lib.tools.neural_processing.output.format_policy import (
            resolve_default_format,
        )
        chosen_format = resolve_default_format(modality, output_format)
    except ValueError as _vfe:
        return json.dumps({
            "success": False,
            "error": str(_vfe),
        })

    if not output_path:
        from pathlib import Path as _Path
        input_stem = _Path(data_path).stem
        work_dir = resolve_work_dir(data_path)
        output_path = str(_Path(work_dir) / "results" / f"{input_stem}_preprocessed.{chosen_format}")
    else:
        from pathlib import Path as _Path
        # Reverse-engineer work_dir from the agent-supplied output_path. Three
        # legitimate shapes the agent passes:
        #   (1) <work_dir>/results/<file>.<ext> → work_dir = parent.parent
        #   (2) <work_dir>/<file>.<ext>         → work_dir = parent
        #   (3) <work_dir>                      → work_dir = output_path itself
        # Shape (3) used to fall through to (2), giving work_dir = parent
        # (the directory ABOVE work_dir). That dropped pipeline.yaml / plan/
        # one level too high and polluted the sibling tree — exactly what users
        # reported when output_path = ".../our_EEG_preprocess_work_dir".
        _out = _Path(output_path)
        _treat_as_dir = (
            _out.is_dir()
            or not _out.suffix
            or _out.name.endswith("_preprocess_work_dir")
        )
        if _treat_as_dir:
            work_dir = str(_out)
        elif _out.parent.name == "results":
            work_dir = str(_out.parent.parent)
        else:
            work_dir = str(_out.parent)

    config_dict = {
        "input": {
            "path": data_path,
            "modality": modality,
            "analysis_goal": analysis_goal,
        },
        "processing": {
            "steps": steps,
            "segment": {
                "method": segment_method,
                "duration": segment_duration,
                "stride": stride,
            },
        },
        "output": {
            "path": output_path,
            "format": chosen_format,
            "format_user_override": output_format,
        },
    }

    if paradigm:
        config_dict["input"]["paradigm"] = paradigm
    if subject_id:
        config_dict["input"]["subject"] = subject_id

    yaml_str = _yaml.dump(config_dict, default_flow_style=False, sort_keys=False, allow_unicode=True)

    # Compute the work_dir layout — no writes to plan/ here. propose now
    # stages the proposal inside middle_process/proposal.staged.json, and
    # plan/ (+ pipeline.yaml at work_dir root) only materializes when the
    # user confirms via mark_proposal_confirmed.
    _Path(work_dir).mkdir(parents=True, exist_ok=True)
    middle_dir = _Path(work_dir) / "middle_process"
    middle_dir.mkdir(parents=True, exist_ok=True)

    # analysis_goal payload that will land in plan/goal.json on
    # confirm. Same single source of truth (proposal → pipeline_record →
    # reasoning.md banner), but the on-disk file appears post-confirm only.
    _goal_payload = {
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "modality": modality,
        "paradigm": paradigm,
        "output_cleanup_applied": bool(_output_cleanup_applied),
    }
    goal_json_text = json.dumps(_goal_payload, indent=2, ensure_ascii=False)

    # Shape the web_evidence payload (no disk write). When
    # research_preprocessing ran (status=ok), the payload carries provider +
    # recommendations + applied_to_steps + confidence; otherwise it carries
    # {status: "unavailable", reason: ...} so the post-confirm deliverable
    # still renders the "unavailable" badge consistently.
    _web_evidence = args.get("_web_evidence") or {"status": "unavailable", "reason": "not invoked"}
    _evidence_payload = _shape_web_evidence_payload(
        _web_evidence,
        question=_build_research_question(args)["question"],
    )
    web_evidence_json_text = json.dumps(
        _evidence_payload, indent=2, ensure_ascii=False, default=str,
    )

    # Render the legacy-form proposal payload. The string-step form produces
    # a minimal proposal.json (params:{raw}, param_evidence:{}) — keep that
    # shape so contract_check / finalize fallbacks read it the same way they
    # would after confirm.
    _proposal_steps = []
    for _i, _s in enumerate(steps):
        _op, _, _params_str = _s.partition(":")
        _method = ""
        if _i < len(methods) and isinstance(methods[_i], str):
            _method = methods[_i].strip()
        _proposal_steps.append({
            "operator": _op,
            "method": _method,
            "params": {"raw": _params_str} if _params_str else {},
            "param_evidence": {},
        })
    # Embed fingerprint into proposal.json so finalize / build_mini_repo can
    # populate the README "Input Data" table even after middle_process/ has
    # been cleaned up. Without this, the inspection_report.json sits in
    # middle_process/ and gets archived/removed by Step-14 cleanup before
    # finalize can extract n_channels / sampling_rate / duration.
    _proposal_data_info, _proposal_input_path = _proposal_data_info_from_args(args)
    _wplan = _epoch_window_plan(args, work_dir)
    _wdec = _wplan["decision"] or {}
    _epoch_window = _wdec.get("epoch_window", args.get("epoch_window"))
    _ocular = _ocular_block(args, work_dir, steps, analysis_goal=analysis_goal, modality=modality,
                            paradigm=paradigm)
    _dq = _dataset_quality_block(work_dir, steps)
    _alg = _algorithm_plan(args, work_dir, steps, analysis_goal=analysis_goal, modality=modality,
                           epoch_window=_epoch_window, tool="propose_pipeline")
    if _alg["rejection"]:
        return json.dumps(_alg["rejection"], ensure_ascii=False)
    # Sections shown before the steps at confirm time (_render_staged_pipeline).
    _pre_steps_md = (_alg["section_md"] + _governance_audit_md(work_dir) + _dataset_quality_md(_dq) + _wplan["sections_md"]
                     + (_render_ocular_section(_ocular) if _ocular else ""))
    _proposal_payload = {
        "modality": modality,
        "paradigm": paradigm,
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "subject_id": subject_id,
        "segment_duration": segment_duration,
        "stride": stride,
        "epoch_window": _epoch_window,
        "trial_labels": normalize_trial_labels(args.get("trial_labels")),
        "epoch_window_source": _wdec.get("source"),
        "epoch_window_evidence": _wdec.get("evidence"),
        "dataset_quality": _dq,
        **_alg["fields"],
        "steps": _proposal_steps,
        "rationale": rationale,
        "output_cleanup_applied": bool(_output_cleanup_applied),
        "web_evidence": _evidence_payload,
        "data_info": _proposal_data_info,
        "input_path": _proposal_input_path,
        "output_format": output_format,
        "chosen_format": chosen_format,
    }
    proposal_json_text = json.dumps(
        _proposal_payload, indent=2, ensure_ascii=False, default=str,
    )

    # Stage the proposal in middle_process/proposal.staged.json — single
    # source of truth between propose and confirm. Each new propose call
    # overwrites it, so iterative modify cycles always land on the latest
    # version. mark_proposal_confirmed reads this envelope and materializes
    # pipeline.yaml + plan/* only when the user actually confirms.
    # NOTE: the legacy string-step path intentionally does NOT pre-render
    # reasoning.md — that file appears post-confirm only via the export-time
    # fallback (_write_reasoning_md), matching the pre-refactor husk-path
    # behaviour. Use the evidence-driven step form to get reasoning.md at
    # confirm time.
    envelope = {
        "version": "1",
        "kind": "legacy",
        "modality": modality,
        "paradigm": paradigm,
        "analysis_goal": analysis_goal,
        "scenario": args.get("scenario") or "research",
        "deliverables": args.get("deliverables") or ["preprocessed"],
        "segment_duration": segment_duration,
        "stride": stride,
        "epoch_window": _epoch_window,
        "trial_labels": normalize_trial_labels(args.get("trial_labels")),
        "epoch_window_source": _wdec.get("source"),
        "epoch_window_evidence": _wdec.get("evidence"),
        "dataset_quality": _dq,
        **_alg["fields"],
        "decoder_search_defaults": _alg["search_defaults"],
        "web_evidence": _evidence_payload,
        "root_files": {
            "pipeline.yaml": yaml_str,
        },
        "plan_files": {
            "proposal.json": proposal_json_text,
            "goal.json": goal_json_text,
            "web_evidence.json": web_evidence_json_text,
            **_alg["plan_files"],
            **({"dataset_understanding.md": _pre_steps_md} if _pre_steps_md else {}),
            **({"dataset_understanding.json": json.dumps(_wplan["understanding"], ensure_ascii=False, indent=2)}
               if _wplan["understanding"] else {}),
        },
    }
    staged_path = middle_dir / "proposal.staged.json"

    # Symmetric Phase-1 gate: refuse propose after prior confirmation.
    # See _reject_if_already_confirmed / _handle_propose_pipeline_evidence
    # for the shared rationale — this branch previously silently unlinked
    # the marker, which was the propose-side half of the resume-time loop.
    _rej = _reject_if_already_confirmed(work_dir, "propose_pipeline")
    if _rej is not None:
        return json.dumps(_rej)

    staged_path.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    # Register work_dir with the finalize registry so the run's finally hook
    # can produce a (possibly partial) mini-repo if the LLM stops before
    # calling export_repo. Best-effort — never let registry errors break the
    # tool call.
    try:
        from easybci_lib.tools.neural_processing.export.finalize import set_current_work_dir
        set_current_work_dir(work_dir)
    except Exception:
        pass

    summary_parts = [f"{modality} data: {data_path}"]
    summary_parts.append(f"analysis_goal: {analysis_goal}")
    summary_parts.append(f"Steps: {' → '.join(steps)}")
    if segment_method != "none":
        summary_parts.append(f"Segment: {segment_method} ({segment_duration}s, stride {stride}s)")
    summary_parts.append(f"Output: {config_dict['output']['path']}")

    viz_steps = []
    for i, step in enumerate(steps):
        step_viz = {"name": step.split(":")[0], "params": step}
        if i < len(rationale) and rationale[i]:
            step_viz["rationale"] = rationale[i]
        viz_steps.append(step_viz)

    _propose_result = {
        "success": True,
        "work_dir": work_dir,
        "staged_path": str(staged_path),
        "yaml": yaml_str,
        "summary": " | ".join(summary_parts),
        "analysis_goal": analysis_goal,
        "output_cleanup_applied": bool(_output_cleanup_applied),
        "web_evidence": _compact_web_evidence_for_context(_evidence_payload),
        "awaiting_confirmation": True,
        "note": "Present proposal to user via viz.steps, then call mark_proposal_confirmed.",
        "negatives_hint": args.get("_negatives_block") or "",
        "viz": {
            "type": "pipeline_flow",
            "steps": viz_steps,
        },
        "epoch_window_section": _wplan["sections_md"],
        "next_action": {
            "next_tool": "mark_proposal_confirmed",
            "hint": (
                "Present the full pipeline proposal to the user (steps, "
                "rationale, parameters). Then call mark_proposal_confirmed"
                "(work_dir=..., user_decision='confirm') once they accept."
            ),
            "must_present": True,
        },
    }
    if _rationale_warning:
        _propose_result["rationale_warning"] = _rationale_warning
    try:
        from easybci_lib.tools.neural_processing.preprocess.scenario import get_scenario
        _sc = get_scenario(args.get("scenario") or "research")
        if _sc.param_bias_notes:
            _propose_result["scenario_bias"] = _sc.param_bias_notes
    except Exception:
        pass
    _attach_window_plan(_propose_result, _wplan)
    if _ocular:
        _propose_result["ocular_artifact"] = _ocular
    if _dq:
        _propose_result["dataset_quality"] = _dq
    _attach_algorithm(_propose_result, _alg)
    _attach_memory_footprint(_propose_result, args)
    return cap_return(_propose_result)


def _assemble_reuse_provenance(proposal: dict, *, reuse_source: str,
                               adaptation_report: list | None) -> dict:
    """Persist reuse provenance into the proposal dict.

    Keeps `reuse_source` a plain string (layout_repair.py:936 reads it as such).
    The per-slot adaptive-reference self-report goes under a separate
    `reuse_adaptation` key so the audit trail (原值→实测→采用) is machine-readable.
    """
    if reuse_source:
        proposal["reuse_source"] = reuse_source
    if adaptation_report:
        proposal["reuse_adaptation"] = {
            "contract": "adaptive_reference",
            "slots": list(adaptation_report),
        }
    return proposal


def _handle_plan_pipeline(args, **kw):
    """Unified pipeline planning: dispatches to suggest or propose mode."""
    start_stage_if_active("plan")
    try:
        return _do_handle_plan_pipeline(args, **kw)
    finally:
        end_stage_if_active()


def _do_handle_plan_pipeline(args, **kw):
    """Unified pipeline planning: dispatches to suggest or propose mode."""
    # Hard gate: reject re-entry when the previous run's autofix budget was
    # exhausted. The pipeline is linear — once Phase 2 fails irreparably, the
    # user must start a fresh request (new work_dir). Without this gate, an
    # LLM could ignore the fix_hint and loop indefinitely.
    _wd = _resolve_work_dir_from_args(args)
    if _wd is not None:
        _afs = _read_autofix_state(str(_wd))
        if isinstance(_afs, dict):
            for _stage, _rec in _afs.items():
                if isinstance(_rec, dict) and int(_rec.get("attempts", 0)) >= MAX_AUTOFIX_ATTEMPTS:
                    return json.dumps({
                        "success": False,
                        "error": (
                            f"Cannot re-plan: autofix budget was exhausted for stage "
                            f"'{_stage}' ({_rec.get('attempts')} attempts). The pipeline "
                            f"is linear — there is no path back to planning after Phase 2 "
                            f"failure. Start a fresh preprocessing request on a new work_dir."
                        ),
                        "recovery_exhausted": True,
                    })

    # Symmetric Phase-1 gate: refuse re-planning once the user has confirmed
    # a proposal on this work_dir. Mirrors the marker check in
    # _do_handle_generate_code. Without this, an LLM recovering from an API
    # disconnect could re-run plan/propose, triggering the propose handler's
    # marker unlink and forcing the user to confirm the same proposal again.
    _wd_gate = _resolve_work_dir_from_args(args)
    _rej = _reject_if_already_confirmed(_wd_gate, "plan_pipeline")
    if _rej is not None:
        return json.dumps(_rej)

    # Both gates passed — this really is a new request, so a finished previous
    # run may be moved aside. The ORDER matters: archiving renames the
    # directory, so running it before the gates made them read a path that no
    # longer existed (the symptom was "run deep_inspect first" for a report
    # that was on disk, with the confirmed run already renamed to _run1).
    if (_archived := _maybe_archive_prior_run(args, kw, phase="plan_pipeline")) is not None:
        # The report just moved with the archived run; it describes the OLD
        # request and must not be handed to this one. The caller has to
        # re-inspect — the same answer deep_inspect gives a clean directory.
        args.pop("inspection_report_path", None)
        return json.dumps({
            "success": False,
            "error_kind": "work_dir_archived",
            "error": (
                "The previous run on this work_dir was finalized, so it was "
                f"moved to {_archived} and this planning call's inspection "
                "report went with it."
            ),
            "archived_to": str(_archived),
            "fix_hint": (
                "Re-run deep_inspect(data_path=<file>, work_dir=<work_dir>) on "
                "the new run, then call plan_pipeline again. The archived run "
                f"keeps its own report under {_archived}/."
            ),
        })

    # Contract: every plan call must reference a fresh inspection_report.
    insp_err = _require_inspection_report(args)
    if insp_err is not None:
        return json.dumps(insp_err)

    # Contract: analysis_goal is required for all plan_pipeline /
    # suggest_pipeline / propose_pipeline calls. The schema marks it required
    # but server-side enforcement isn't guaranteed across LLM transports —
    # validate here so misuse fails loudly with a useful message instead of
    # silently degrading to "generic" downstream.
    # Derive the accepted goal set from the REGISTRY (single source of truth,
    # includes third-party goals) so this never drifts from the schema enum.
    from easybci_lib.tools.neural_processing.preprocess.analysis_goals import (
        REGISTRY as _GOAL_REGISTRY,
    )
    # Floor-not-authority (shared principles §二·五): built-in REGISTRY is the
    # floor; third-party goals registered via `register_analysis_goal`
    # (~/.easybci/skills/analysis_goals/*.yaml) are unioned in so a goal the
    # agent just self-registered is actually accepted here, not rejected.
    _goal_reg = dict(_GOAL_REGISTRY)
    try:
        from easybci_lib.tools.neural_processing.preprocess.analysis_goals_loader import (
            load_and_merge_third_party as _merge_tp,
        )
        _merge_tp(_goal_reg)
    except Exception:  # noqa: BLE001 — validation still works off builtin floor
        pass
    allowed_goals = set(_goal_reg.keys())
    goal = args.get("analysis_goal")
    if not goal or not isinstance(goal, str) or not goal.strip():
        return json.dumps({
            "success": False,
            "error": (
                "analysis_goal is required (one of: "
                + ", ".join(sorted(allowed_goals))
                + "). Infer from the user's natural-language intent; "
                "use 'generic' when the user gave no signal."
            ),
            "field": "analysis_goal",
        })
    goal = goal.strip()
    args["analysis_goal"] = goal
    if goal not in allowed_goals:
        return json.dumps({
            "success": False,
            "error": f"analysis_goal={goal!r} not in {sorted(allowed_goals)}",
            "field": "analysis_goal",
            "fix_hint": (
                "Pick one of the listed goals, or — if none fits your "
                "methodology — call register_analysis_goal to add a new one, "
                "then retry with that name. Prefer 'generic' when unsure."
            ),
        })

    # Normalise + validate the two orthogonal axes (both optional). scenario
    # defaults to research; deliverables defaults to ["preprocessed"]. Unknown
    # values are rejected here (same contract as analysis_goal) so a bad value
    # never reaches the proposal builders. This runs BEFORE mode dispatch so a
    # bad scenario/deliverable fails loudly regardless of suggest/propose path.
    from easybci_lib.tools.neural_processing.preprocess.scenario import (
        is_valid_scenario as _is_valid_scenario,
        DEFAULT_SCENARIO as _DEFAULT_SCENARIO,
    )
    from easybci_lib.tools.neural_processing.preprocess.deliverables import (
        normalize_deliverables as _normalize_deliverables,
    )
    _scenario = (args.get("scenario") or _DEFAULT_SCENARIO).strip() or _DEFAULT_SCENARIO
    if not _is_valid_scenario(_scenario):
        return json.dumps({
            "success": False,
            "error": f"scenario={_scenario!r} not one of: research, clinical, deployment",
            "field": "scenario",
        })
    args["scenario"] = _scenario
    try:
        args["deliverables"] = _normalize_deliverables(args.get("deliverables"))
    except ValueError as exc:
        return json.dumps({
            "success": False,
            "error": str(exc),
            "field": "deliverables",
        })
    # An algorithm profile (define_decoder) makes AI_ready a required deliverable.
    _wd_alg = _resolve_work_dir_from_args(args)
    if _wd_alg is not None and _decoder_profile is not None and _decoder_profile.load_profile(_wd_alg):
        args["deliverables"] = _require_ai_ready_for_algorithm(args["deliverables"])

    mode = args.get("mode")
    if mode is None:
        # Auto-detect: if steps are provided, user wants propose mode
        if args.get("steps"):
            mode = "propose"
        else:
            mode = "suggest"

    # When research_preprocessing is detected as available,
    # call it once before dispatching to suggest/propose so the pipeline is
    # informed by current SOTA. The result lands on `args` as
    # ``_web_evidence`` and downstream handlers persist it into
    # ``plan/proposal.json:web_evidence`` + reasoning.md banner.
    available, reason = _research_preprocessing_available()
    if available:
        _research_args = _build_research_question(args)
        # Reliability over latency (user directive): the planning path is where
        # web_evidence.json is persisted into the finalized plan, so it must
        # carry REAL evidence — never a "pending" placeholder that later goes
        # stale. A prior background prewarm (deep_inspect C-2) may have already
        # warmed the SearchCache for this (modality, paradigm, goal); if so we
        # use it synchronously with zero wait. On a cache miss we BLOCK on the
        # research call rather than backgrounding it: the whole chain is already
        # bounded by web.research.total_budget_seconds (60s) + per-hop timeouts
        # + a cooperative interrupt, so this waits at most ~budget seconds and
        # then either returns evidence or a bounded "unavailable" — both of
        # which are honest, durable states (unlike "pending", which had no
        # writer to ever resolve it: the next plan/propose call re-derived the
        # key and, when paradigm/goal drifted, missed the freshly-written entry,
        # leaving web_evidence.json stuck on the placeholder).
        _cached = _research_cache_probe(_research_args)
        if _cached is not None:
            evidence = _cached
        else:
            try:
                evidence = _call_research_preprocessing(_research_args)
            except Exception as exc:
                logger.warning("research_preprocessing raised; treating as unavailable: %s", exc)
                evidence = {"status": "unavailable", "reason": f"call failed: {exc}"}
    else:
        evidence = {"status": "unavailable", "reason": reason}
        # Attach per-provider diagnostics so the downstream payload shaping
        # can render a `(why?)` panel / banner footer with fix hints.
        try:
            from easybci_agent.web_search_registry import diagnose_active_provider
            _, _diag_errors = diagnose_active_provider("search")
            if _diag_errors:
                evidence["diagnostics"] = [
                    f"{e.provider}: {e.reason}" for e in _diag_errors
                ]
        except Exception:
            pass
    args.setdefault("_web_evidence", evidence)

    # T1.4 — render any relevant negative examples into a hint-tone prompt
    # block. The LLM sees this block in `_negatives_block` on the response;
    # the renderer (in suggest/propose) injects it into the user-visible
    # reasoning.md and into the system_prompt extension passed to
    # `_handle_plan_pipeline`. Best-effort: any failure here just leaves the
    # block empty, never aborts the plan.
    try:
        from easybci_lib.tools.neural_processing.experience import ExperienceStore
        from easybci_lib.tools.neural_processing.experience.prompt_block import (
            build_negatives_prompt_block,
        )
        from easybci_lib.constants import get_easybci_home as _get_home_for_neg
        _neg_store = ExperienceStore(store_dir=str(_get_home_for_neg() / "experience"))
        _negs = _neg_store.find_relevant_negatives(
            modality=args.get("modality", "") or "",
            paradigm=args.get("paradigm", "") or "",
            cohort_tag=(args.get("cohort_tag") or ""),
            analysis_goal=goal,
        )
        if _negs:
            args["_negatives_block"] = build_negatives_prompt_block(_negs)
    except Exception as exc:  # noqa: BLE001
        logger.debug("negatives prompt block skipped: %s", exc)

    if mode == "propose":
        return _handle_propose_pipeline(args, **kw)
    return _handle_suggest_pipeline(args, **kw)


_CITATION_SNIPPET_BUDGET = 4000


def _compact_web_evidence_for_context(payload: dict) -> dict:
    """Return a minimal web_evidence dict for tool-return context.

    The full payload (with citations/snippets/key_information) lives on disk
    in plan/web_evidence.json.  The agent only needs actionable signal:
    recommendations, extracted parameters, and confidence.
    """
    if not isinstance(payload, dict):
        return payload
    status = payload.get("status", "")
    if status != "ok":
        return {"status": status, "reason": payload.get("reason", "")}
    compact: dict = {"status": "ok", "confidence": payload.get("confidence")}
    recs = payload.get("recommendations")
    if recs:
        compact["recommendations"] = recs
    params = payload.get("parameters_extracted")
    if params:
        compact["parameters_extracted"] = params
    conflicts = payload.get("conflicts")
    if conflicts:
        compact["conflicts"] = conflicts
    applied = payload.get("applied_to_steps")
    if applied:
        compact["applied_to_steps"] = applied
    return compact


def _budget_trim_citations(raw_citations: list) -> list:
    """Trim citation snippets under a total character budget.

    Strategy:
    - Snippets already within per-item share pass through untouched.
    - Over-budget snippets are truncated proportionally so the total
      snippet chars stays under _CITATION_SNIPPET_BUDGET.
    - key_information is never trimmed (already the synthesis product).
    """
    if not raw_citations:
        return []

    total_snippet = sum(
        len(c.get("snippet", "") or "") for c in raw_citations if isinstance(c, dict)
    )
    if total_snippet <= _CITATION_SNIPPET_BUDGET:
        return list(raw_citations)

    n = len(raw_citations)
    per_item = _CITATION_SNIPPET_BUDGET // max(n, 1)

    trimmed = []
    for c in raw_citations:
        if not isinstance(c, dict):
            trimmed.append(c)
            continue
        tc = dict(c)
        snippet = tc.get("snippet", "") or ""
        if isinstance(snippet, str) and len(snippet) > per_item:
            tc["snippet"] = snippet[:per_item] + "…"
        trimmed.append(tc)
    return trimmed


def _shape_web_evidence_payload(evidence: dict, *, question: str = "") -> dict:
    """Coerce the raw research_preprocessing response into the canonical
    ``web_evidence`` shape stored in ``plan/web_evidence.json`` and surfaced
    via ``plan/proposal.json:web_evidence``.

    Three branches:
      - "unavailable": pass-through {"status": "unavailable", "reason": ...}
      - successful research call: extract recommendations / citations /
        confidence / provider, drop the verbose query log
      - anything else (no success flag): mark as unavailable with the raw
        error so reasoning.md can still tell the user what happened.

    The ``diagnostics`` (list[str]) field is preserved when present so the
    WebUI / CLI banner can render per-provider activation hints. ``reason``
    remains a string for backwards compatibility.
    """
    if not isinstance(evidence, dict) or evidence.get("status") == "unavailable":
        out = {
            "status": "unavailable",
            "reason": (evidence or {}).get("reason", "unknown"),
            "question": question,
        }
        diags = (evidence or {}).get("diagnostics")
        if diags:
            out["diagnostics"] = diags
        return out
    # "pending": research is running in the background (C-1). Distinct from
    # "unavailable" — the pipeline uses registry defaults NOW and a later call
    # will surface the completed evidence from cache. Passed through so
    # reasoning.md / pipeline_record.json record it honestly.
    if evidence.get("status") == "pending":
        return {
            "status": "pending",
            "reason": evidence.get("reason", "web research running in background"),
            "question": question or evidence.get("question", ""),
        }
    if not evidence.get("success") and evidence.get("status") != "ok":
        out = {
            "status": "unavailable",
            "reason": evidence.get("error") or "research_preprocessing returned failure",
            "question": question,
        }
        if evidence.get("diagnostics"):
            out["diagnostics"] = evidence["diagnostics"]
        return out
    raw_citations = evidence.get("citations") or []
    trimmed_citations = _budget_trim_citations(raw_citations)
    payload = {
        "status": "ok",
        "question": question,
        "provider": evidence.get("provider"),
        "level": evidence.get("level"),
        "recommendations": evidence.get("recommendations") or [],
        "parameters_extracted": evidence.get("parameters_extracted") or [],
        "citations": trimmed_citations,
        "confidence": evidence.get("confidence"),
    }
    if evidence.get("conflicts") is not None:
        payload["conflicts"] = evidence["conflicts"]
    if evidence.get("applied_to_steps") is not None:
        payload["applied_to_steps"] = evidence["applied_to_steps"]
    # Surface relevance-gate drops so the user / reasoning.md can see what
    # was filtered. discarded is a list of dicts each with a "reason" field.
    discarded = (evidence or {}).get("discarded") or []
    if discarded:
        payload["discarded_count"] = len(discarded)
        reasons: dict[str, int] = {}
        for d in discarded:
            r = d.get("reason") or "unknown"
            reasons[r] = reasons.get(r, 0) + 1
        payload["discard_reasons"] = reasons
    return payload


def _research_preprocessing_available() -> tuple[bool, str]:
    """Return ``(available, reason)`` for the research_preprocessing must-call detection.

    Two conditions must hold:
      1. ``research_preprocessing`` is in the registry with a handler.
      2. A web-search provider is currently active (strict-availability:
         the provider is registered, supports search, AND its
         ``is_available()`` returns True).

    The empty ``reason`` is returned when both hold; otherwise an actionable
    diagnostic enumerating each registered provider's specific failure
    (``tavily: TAVILY_API_KEY environment variable not set; exa: EXA_API_KEY
    environment variable not set``) so reasoning.md / WebUI / CLI banner can
    render a fix path rather than a generic "unavailable".
    """
    entry = registry.get_entry("research_preprocessing")
    if entry is None or entry.handler is None:
        return False, "research_preprocessing tool not registered"
    try:
        from easybci_agent.web_search_registry import diagnose_active_provider
    except ImportError:
        return False, "easybci_agent.web_search_registry not importable"
    try:
        provider, errors = diagnose_active_provider("search")
    except Exception as exc:
        return False, f"web search provider lookup failed: {exc}"
    if provider is None:
        if errors:
            joined = "; ".join(f"{e.provider}: {e.reason}" for e in errors)
            return False, f"no usable web search backend ({joined})"
        return False, "no web search provider configured"
    return True, ""


def _build_research_question(args: dict) -> dict:
    """Compose the canonical research_preprocessing call args from a
    plan_pipeline call's args. Keeps the two contracts in lock-step."""
    paradigm = args.get("paradigm") or "general"
    modality = args.get("modality") or "unknown"
    goal = (args.get("analysis_goal") or "generic").strip() or "generic"
    scenario = (args.get("scenario") or "research").strip() or "research"
    fingerprint = args.get("fingerprint") or {}
    n_ch = fingerprint.get("n_channels") if isinstance(fingerprint, dict) else None
    fs = (
        fingerprint.get("frequency_hz") or fingerprint.get("frequency")
        if isinstance(fingerprint, dict)
        else None
    )
    bits = [f"{paradigm} preprocessing parameters for {goal}"]
    if n_ch:
        bits.append(f"{n_ch}-channel {modality}")
    elif modality:
        bits.append(modality.upper())
    if fs:
        bits.append(f"at {fs} Hz")
    bits.append(
        "SOTA recommendations for bandpass / notch / ICA / artifact rejection / segmentation"
    )
    _SCENARIO_SEARCH_CONTEXT = {
        "research": "reproducible research best practices; published standard parameters",
        "clinical": "clinical guidelines; conservative processing preserving morphology",
        "deployment": "real-time low-latency processing; causal filters only",
    }
    _scenario_ctx = _SCENARIO_SEARCH_CONTEXT.get(scenario)
    if _scenario_ctx:
        bits.append(_scenario_ctx)
    question = "; ".join(bits)
    # Stable cache key: only the semantic dimensions that change the ANSWER
    # (modality + paradigm + analysis_goal + scenario). Volatile fields
    # (n_channels, fs) are deliberately excluded so two runs on the same
    # paradigm/goal/scenario that differ only in channel count / sampling rate
    # share one cache entry.
    cache_key = f"goal={goal}|scenario={scenario}"
    return {
        "question": question,
        "modality": modality,
        "paradigm": paradigm,
        "cache_key": cache_key,
        "context": {
            "fingerprint": fingerprint,
            "analysis_goal": goal,
            "scenario": scenario,
        },
    }


def _research_config_seconds(key: str, default: float) -> float:
    """Read a ``web.research.<key>`` timeout/budget (seconds) from config.

    Mirrors :func:`_sources_per_query`'s read pattern — the sole config
    entry point is ``load_config()`` and every failure falls back to the
    empirical default so a malformed config never blocks research.
    """
    try:
        from easybci_cli.config import load_config
        research = ((load_config() or {}).get("web") or {}).get("research") or {}
        return max(0.0, float(research.get(key, default)))
    except Exception:  # noqa: BLE001
        return default


def _call_research_preprocessing(call_args: dict) -> dict:
    """Invoke ``research_preprocessing`` via the registry and parse the
    JSON envelope. Errors return ``{"status": "unavailable", "reason": ...}``
    so the caller never has to wrap in try/except.

    The whole research chain (query planning + web search + per-citation
    extraction + synthesis) is bounded by ``web.research.total_budget_seconds``
    (default 60s). On budget exhaustion the same ``status=="unavailable"``
    envelope is returned — indistinguishable from any other research failure,
    so ``suggest``/``propose`` fall back to registry defaults via the existing
    empty-results contract. The handler runs in a single worker thread; on
    timeout we signal that thread's cooperative interrupt (honoured by
    ``exa/provider.py`` search/extract and by each hop's own short timeout)
    and return without joining, so a wedged endpoint can never block the
    agent past the budget.
    """
    entry = registry.get_entry("research_preprocessing")
    if entry is None or entry.handler is None:
        return {"status": "unavailable", "reason": "tool not registered"}

    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

    from easybci_lib.tools.interrupt import set_interrupt

    # The budget wraps the entire chain: query planning + web search +
    # per-citation extraction (up to 10 hops × 25s) + aggregate synthesis
    # (90-360s depending on provider). With reasoning models behind slow
    # proxies the synthesis call alone can take >120s, so the budget must
    # leave headroom ABOVE the synthesis timeout.  Default raised to 240s;
    # override via web.research.total_budget_seconds.
    budget = _research_config_seconds("total_budget_seconds", 240.0)

    worker_tid: dict = {}

    def _run() -> dict:
        worker_tid["id"] = threading.current_thread().ident
        raw = entry.handler(call_args)
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except (ValueError, TypeError) as exc:
                return {"status": "unavailable", "reason": f"non-JSON response: {exc}"}
        return {"status": "unavailable", "reason": "unrecognised response type"}

    # max_workers=1, never joined on timeout — the worker's per-hop timeouts
    # (P0-2/P0-4/P0-5) plus the cooperative interrupt guarantee it converges.
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research")
    fut = ex.submit(_run)
    try:
        result = fut.result(timeout=budget)
    except _FutureTimeout:
        tid = worker_tid.get("id")
        if tid is not None:
            set_interrupt(True, thread_id=tid)
        ex.shutdown(wait=False)
        return {
            "status": "unavailable",
            "reason": f"research budget exceeded ({budget:.0f}s)",
        }
    except Exception as exc:  # noqa: BLE001 — mirror the legacy handler-raised path
        ex.shutdown(wait=False)
        return {"status": "unavailable", "reason": f"handler raised: {exc}"}
    else:
        ex.shutdown(wait=False)
        return result


# Tracks background research threads by cache_key so we never launch a second
# thread for a key already in flight (dedup within a process). Threads are
# daemon + fire-and-forget; the SearchCache file is the only durable handoff.
_RESEARCH_INFLIGHT: "set[str]" = set()
_RESEARCH_INFLIGHT_LOCK = threading.Lock()


def _research_cache_probe(call_args: dict) -> dict | None:
    """Return the cached research payload for these args, or None on miss.

    Uses the SAME (modality, paradigm, cache_key) the synchronous handler
    checks, so a background prewarm and a later foreground call rendezvous on
    one entry. Never raises.
    """
    try:
        from easybci_lib.tools.neural_processing.research.search_cache import SearchCache
        cache = SearchCache()
        cached = cache.get(
            call_args.get("modality", ""),
            call_args.get("paradigm", ""),
            call_args.get("question", ""),
            cache_key=call_args.get("cache_key") or None,
        )
        if cached:
            return {"success": True, "from_cache": True, **cached}
    except Exception as exc:  # noqa: BLE001 — probe is best-effort
        logger.debug("research cache probe failed: %s", exc)
    return None


def _start_background_research(call_args: dict) -> bool:
    """Fire-and-forget: run research on a daemon thread that writes SearchCache.

    Returns True if a thread was launched (or one is already in flight for
    this key), False if research is unavailable / can't be backgrounded. The
    result is picked up later via :func:`_research_cache_probe` — this call
    never blocks. Deduped by cache_key within the process.
    """
    key = "|".join((
        (call_args.get("modality") or "").lower(),
        (call_args.get("paradigm") or "").lower(),
        (call_args.get("cache_key") or call_args.get("question") or "").lower(),
    ))
    with _RESEARCH_INFLIGHT_LOCK:
        if key in _RESEARCH_INFLIGHT:
            return True
        _RESEARCH_INFLIGHT.add(key)

    def _run() -> None:
        try:
            _call_research_preprocessing(call_args)  # writes SearchCache internally
        except Exception as exc:  # noqa: BLE001 — daemon thread must never raise out
            logger.debug("background research failed: %s", exc)
        finally:
            with _RESEARCH_INFLIGHT_LOCK:
                _RESEARCH_INFLIGHT.discard(key)

    try:
        threading.Thread(
            target=_run, name="research-bg", daemon=True,
        ).start()
        return True
    except Exception as exc:  # noqa: BLE001 — thread spawn failure is non-fatal
        logger.debug("could not start background research thread: %s", exc)
        with _RESEARCH_INFLIGHT_LOCK:
            _RESEARCH_INFLIGHT.discard(key)
        return False


def _handle_list_data(args, **kw):
    directory = args.get("directory", ".")
    pattern = args.get("pattern", "*")

    NEURAL_EXTENSIONS = {
        ".edf", ".bdf", ".fif", ".set", ".cnt", ".gdf", ".ds",
        ".nwb", ".h5", ".hdf5",
        ".mat",
        ".csv", ".tsv",
        ".21e",
    }

    dir_path = Path(directory).expanduser().resolve()
    if not dir_path.is_dir():
        return json.dumps({"error": f"Directory not found: {directory}"})

    # The target directory itself may be a single-recording bundle
    # (e.g. Compumedics .SLP with STUDYCFG.XML + CHANNELn.DAT).
    if _is_single_recording_bundle(str(dir_path)):
        return json.dumps({
            "total_files": 1,
            "neural_files": [str(dir_path)],
            "directory": str(dir_path),
            "truncated": False,
            "is_bundle": True,
            "next_action": (
                "This directory is a single-recording bundle. "
                "Pass it directly to inspect_data(data_path=...) as-is."
            ),
        })

    files = []
    for f in sorted(dir_path.rglob(pattern)):
        if f.is_file() and f.suffix.lower() in NEURAL_EXTENSIONS:
            files.append(str(f))
            if len(files) >= 100:
                break
        elif f.is_dir() and _is_single_recording_bundle(str(f)):
            files.append(str(f))
            if len(files) >= 100:
                break

    result = {
        "total_files": len(files),
        "neural_files": files[:50],
        "directory": str(dir_path),
        "truncated": len(files) >= 100,
    }

    if not files:
        result["next_action"] = (
            "No files with recognized neural extensions found. "
            "Try inspect_data(data_path=...) on the directory — "
            "it handles bundle formats (Compumedics .SLP, Nihon Kohden, etc.) "
            "and custom IO loaders that list_data cannot enumerate."
        )
    else:
        result["next_action"] = (
            "Use inspect_data(data_path=...) on a file to get "
            "channel/frequency/duration details."
        )

    _attach_dataset_context(result, str(dir_path), then="inspect_data")
    return json.dumps(result, ensure_ascii=False)


def _recover_steps_from_proposal(work_dir, args):
    """Return `steps` list for post-confirm handlers.

    Order: args["steps"] (explicit override) → plan/proposal.json (SoT after
    mark_proposal_confirmed). Dict-shaped steps are normalized to "op:p1,p2"
    strings. Returns [] when neither source yields a non-empty list; caller
    decides whether that is fatal (generate_code) or worth a fix_hint envelope.
    """
    steps = args.get("steps") if isinstance(args, dict) else None
    if steps:
        return steps
    if work_dir is None:
        return []
    try:
        _p = Path(work_dir) / "plan" / "proposal.json"
        if not _p.is_file():
            return []
        _obj = json.loads(_p.read_text(encoding="utf-8"))
        _cs = _obj.get("steps")
        if not isinstance(_cs, list) or not _cs:
            return []
    except Exception:
        return []

    return [_step_to_string(s) for s in _cs]


def _handle_generate_code(args, **kw):
    """Write the full code bundle: pipeline.py + qc.py + run.py + requirements.txt
    (+ build_ai_ready.py iff 'ai_ready' in deliverables).

    Pre-existing files are archived to ``<work_dir>/middle_process/code/`` only
    when their content would change — byte-identical regenerations are no-ops.
    The archive location is the root ``middle_process/code/`` per the layout
    contract — ``<work_dir>/code/middle_process/`` is forbidden.
    """
    start_stage_if_active("codegen", with_daemon=True)
    try:
        return _do_handle_generate_code(args, **kw)
    finally:
        end_stage_if_active(with_daemon=True)


def _do_handle_generate_code(args, **kw):
    # Archive any previously-finalized run on this work_dir (same session).
    _maybe_archive_prior_run(args, kw, phase="generate_code")

    # Phase 1 → Phase 2 gate: <work_dir>/middle_process/proposal.confirmed is
    # the GROUND TRUTH. It is written only by mark_proposal_confirmed after
    # the user explicitly accepts; no other path produces it. We check the
    # marker first; the LLM-supplied ``proposal_confirmed=True`` parameter is
    # no longer required (it was a redundant declaration of what the marker
    # already proves). ``inspection_report_path`` is similarly auto-discovered
    # from work_dir by ``_require_inspection_report`` when the arg is absent.
    work_dir_check = _resolve_work_dir_from_args(args)
    if work_dir_check is None:
        return json.dumps({
            "success": False,
            "error": (
                "generate_code requires work_dir (or output_dir / output_path) "
                "so the proposal.confirmed marker and inspection_report.json "
                "can be located on disk."
            ),
            "fix_hint": (
                "Pass work_dir=<your_preprocess_work_dir>."
            ),
        })

    marker = work_dir_check / "middle_process" / "proposal.confirmed"
    if not marker.is_file():
        return json.dumps({
            "success": False,
            "error": (
                f"proposal.confirmed marker missing at {marker}. The user "
                "has not yet accepted the proposal — generate_code is the "
                "Phase 2 entry point and only runs post-confirmation."
            ),
            "fix_hint": (
                "Present the staged proposal to the user (see "
                "<work_dir>/middle_process/proposal.staged.json), then call "
                "mark_proposal_confirmed(work_dir=<work_dir>, "
                "user_decision='confirm') once they accept. THAT step "
                "materializes plan/ + writes this marker."
            ),
        })

    # Guard: reject re-entry when the pipeline already produced NWB output.
    # Regenerating code at this point would (on next preprocess_neural call)
    # trigger _maybe_archive_prior_run → archive everything → restart loop.
    if _pipeline_has_produced_output(work_dir_check):
        return json.dumps({
            "success": False,
            "error": (
                "Pipeline output already exists in preprocessed_output/. "
                "Regenerating code would trigger archive + full restart. "
                "Fix the specific failing script directly."
            ),
            "fix_hint": (
                f"Edit the relevant script ({_layout_rel_code(work_dir_check, 'build_ai_ready.py')}, "
                f"{_layout_rel_code(work_dir_check, 'qc.py')}, {_layout_rel_code(work_dir_check, 'vis.py')}) "
                "and re-run that stage. If pipeline steps need "
                "changing, use revise_proposal first — it clears stale output "
                "so generate_code can proceed safely."
            ),
        })

    insp_err = _require_inspection_report(args)
    if insp_err is not None:
        return json.dumps(insp_err)

    _decoder_prof = (_decoder_profile.load_profile(work_dir_check)
                     if _decoder_profile is not None else None)
    if _decoder_prof:
        _changed = _decoder_profile.verify_frozen_files(_decoder_prof)
        if _changed:
            return json.dumps({
                "success": False,
                "guard": "algorithm_files_changed",
                "error": ("generate_code: the decoder files frozen at define_decoder changed: "
                          + ", ".join(c["role"] for c in _changed)),
                "changed": _changed,
                "fix_hint": ("The user's model / train / eval files must not change after the "
                             "plan is confirmed. Ask the user whether the change is intended; if "
                             "so, start a new run (define_decoder → plan) for the new files."),
            }, ensure_ascii=False)

    from datetime import datetime as _dt
    from easybci_lib.tools.neural_processing.codegen.generator import (
        generate_build_ai_ready_script,
        generate_pipeline_script,
        generate_qc_script_v2,
        generate_requirements,
        generate_run_script_v2,
        generate_vis_script,
    )

    steps = _recover_steps_from_proposal(work_dir_check, args)
    if not steps:
        return json.dumps({
            "success": False,
            "error": "generate_code requires 'steps' — a list of pipeline step strings (e.g. ['notch:50', 'bandpass:0.3,35']).",
            "fix_hint": (
                "Read the confirmed proposal at <work_dir>/plan/proposal.json "
                "for the step list, then pass it as steps=[...]. Each step is "
                "a string like 'operator:param1,param2', not a dict."
            ),
        })
    data_info = args.get("data_info") or {}
    modality = args.get("modality", "eeg")
    analysis_goal = args.get("analysis_goal") or None
    label_config = args.get("label_config")
    segment_duration = args.get("segment_duration")
    stride = args.get("stride")
    epoch_window = args.get("epoch_window")
    _epoch_window_override = None
    work_dir = args.get("work_dir") or args.get("output_dir")

    # Parameter propagation from confirmed proposal on disk.
    # The confirmed proposal (plan/proposal.json, plan/goal.json, marker,
    # and middle_process/proposal.staged.json) is the Phase-2 ground truth.
    # LLM args serve as optional override; when absent we read from disk
    # rather than falling back to generic defaults.
    if work_dir:
        # analysis_goal: marker → proposal.json → goal.json → arg → default
        if analysis_goal is None:
            try:
                _mk = Path(work_dir) / "middle_process" / "proposal.confirmed"
                if _mk.is_file():
                    _mk_obj = json.loads(_mk.read_text(encoding="utf-8"))
                    analysis_goal = _mk_obj.get("analysis_goal") or None
            except Exception:
                pass
        if analysis_goal is None:
            try:
                _pp = Path(work_dir) / "plan" / "proposal.json"
                if _pp.is_file():
                    _pp_obj = json.loads(_pp.read_text(encoding="utf-8"))
                    analysis_goal = _pp_obj.get("analysis_goal") or None
            except Exception:
                pass
        if analysis_goal is None:
            try:
                _gj = Path(work_dir) / "plan" / "goal.json"
                if _gj.is_file():
                    _gj_obj = json.loads(_gj.read_text(encoding="utf-8"))
                    analysis_goal = _gj_obj.get("analysis_goal") or None
            except Exception:
                pass

        # segment_duration / stride: marker → staged envelope → arg → default
        if segment_duration is None or stride is None:
            try:
                _mk = Path(work_dir) / "middle_process" / "proposal.confirmed"
                if _mk.is_file():
                    _mk_obj = json.loads(_mk.read_text(encoding="utf-8"))
                    if segment_duration is None and _mk_obj.get("segment_duration") is not None:
                        segment_duration = _mk_obj["segment_duration"]
                    if stride is None and _mk_obj.get("stride") is not None:
                        stride = _mk_obj["stride"]
            except Exception:
                pass
        if segment_duration is None or stride is None:
            try:
                _staged = Path(work_dir) / "middle_process" / "proposal.staged.json"
                if _staged.is_file():
                    _staged_obj = json.loads(_staged.read_text(encoding="utf-8"))
                    if segment_duration is None and _staged_obj.get("segment_duration") is not None:
                        segment_duration = _staged_obj["segment_duration"]
                    if stride is None and _staged_obj.get("stride") is not None:
                        stride = _staged_obj["stride"]
            except Exception:
                pass
        if segment_duration is None or stride is None:
            try:
                _pp = Path(work_dir) / "plan" / "proposal.json"
                if _pp.is_file():
                    _pp_obj = json.loads(_pp.read_text(encoding="utf-8"))
                    if segment_duration is None and _pp_obj.get("segment_duration") is not None:
                        segment_duration = _pp_obj["segment_duration"]
                    if stride is None and _pp_obj.get("stride") is not None:
                        stride = _pp_obj["stride"]
            except Exception:
                pass

        # epoch_window: the confirmed plan is the ground truth (same contract as
        # the B4 step guard). marker → staged envelope → proposal.json; the LLM
        # arg is used only when none of them carries a window.
        _arg_window = _normalize_epoch_window(epoch_window)
        _disk_window = None
        for _ew_src in (
            Path(work_dir) / "middle_process" / "proposal.confirmed",
            Path(work_dir) / "middle_process" / "proposal.staged.json",
            Path(work_dir) / "plan" / "proposal.json",
        ):
            try:
                if _ew_src.is_file():
                    _disk_window = _normalize_epoch_window(
                        json.loads(_ew_src.read_text(encoding="utf-8")).get("epoch_window"))
                    if _disk_window is not None:
                        break
            except Exception:
                continue
        if _disk_window is not None:
            if _arg_window is not None and _arg_window != _disk_window:
                _epoch_window_override = {
                    "used": _disk_window,
                    "ignored_arg": _arg_window,
                    "hint": (
                        "generate_code keeps the confirmed epoch_window. To change it, "
                        "call revise_proposal(work_dir, steps, revision_reason, "
                        "epoch_window=[tmin, tmax], epoch_window_basis={...})."
                    ),
                }
            epoch_window = _disk_window
        else:
            epoch_window = _arg_window

    analysis_goal = analysis_goal or "generic"
    segment_duration = float(segment_duration if segment_duration is not None else 2.0)
    stride = float(stride if stride is not None else 1.0)

    # output_format propagation: prefer explicit arg, otherwise read from
    # the staged proposal (written by _handle_propose_pipeline) under
    # middle_process/proposal.staged.json. Defaults to "auto" → resolved by
    # codegen via resolve_default_format(modality, output_format).
    output_format = args.get("output_format")
    if output_format is None and work_dir:
        try:
            _staged = Path(work_dir) / "middle_process" / "proposal.staged.json"
            if _staged.is_file():
                _staged_obj = json.loads(_staged.read_text(encoding="utf-8"))
                output_format = _staged_obj.get("output_format")
        except Exception:
            pass
    if output_format is None:
        output_format = "auto"

    if not work_dir:
        return json.dumps({
            "success": False,
            "error": (
                "generate_code requires work_dir (or legacy output_dir). "
                "Pass <your_preprocess_work_dir> so the bundle is written to "
                "<work_dir>/code/ (code/preprocessing/ when a decoder-guided search was confirmed)."
            ),
        })

    # B4 guard: reconcile LLM-supplied steps with the confirmed proposal on
    # disk. If proposal.json exists and has a steps list, use THAT as ground
    # truth — the user approved those specific operators at Step 7.
    try:
        _proposal_path = Path(work_dir) / "plan" / "proposal.json"
        if _proposal_path.is_file():
            _prop = json.loads(_proposal_path.read_text(encoding="utf-8"))
            _confirmed_steps = _prop.get("steps")
            if isinstance(_confirmed_steps, list) and _confirmed_steps:
                _confirmed_str = [_step_to_string(s) for s in _confirmed_steps]
                _arg_str = [_step_to_string(s) for s in steps]
                # Extract just operators for structural comparison
                _conf_ops = [s.split(":")[0] if isinstance(s, str) else s for s in _confirmed_str]
                _arg_ops = [s.split(":")[0] if isinstance(s, str) else s for s in _arg_str]
                if _conf_ops != _arg_ops:
                    logger.warning(
                        "generate_code steps diverge from confirmed proposal: "
                        "args=%r vs confirmed=%r — using confirmed steps",
                        _arg_ops, _conf_ops,
                    )
                    steps = _confirmed_str
    except Exception:
        pass

    _bad = _check_runnable(steps)
    if _bad:
        _env = _non_runnable_envelope(_bad, tool="revise_proposal")
        _env["error"] = "generate_code: " + _env["error"]
        return json.dumps(_env, ensure_ascii=False)

    from easybci_lib.tools.neural_processing.preprocess.deliverables import (
        normalize_deliverables as _normalize_deliverables,
    )

    events = data_info.get("events") or []
    if isinstance(events, (int, float)):
        has_events = events > 0
    else:
        has_events = bool(events) and len(events) > 0
    # The LLM's data_info.events fingerprint is often empty even when BIDS
    # sidecar event files exist on disk. deep_inspect records the discovered
    # sidecar in the routing table's events_path — treat that as authoritative
    # evidence of events too, so event-locked epoching is not silently
    # downgraded to sliding windows.
    if not has_events and work_dir:
        try:
            from easybci_lib.tools.neural_processing.io.routing_table import (
                load_routing_table as _load_routing_table,
            )

            _rt = _load_routing_table(work_dir)
            if _rt is not None and any(
                getattr(e, "events_path", None) for e in _rt.inputs
            ):
                has_events = True
            # In-recording events (annotations / trial onsets) counted by
            # deep_inspect are equally authoritative.
            if not has_events and _rt is not None:
                for _e in _rt.inputs:
                    _irp = getattr(_e, "inspection_report_path", None)
                    if not _irp:
                        continue
                    _irp_path = Path(_irp)
                    if not _irp_path.is_absolute():
                        _irp_path = Path(work_dir) / _irp_path
                    if _irp_path.is_file():
                        _fp = json.loads(_irp_path.read_text(encoding="utf-8")).get("fingerprint") or {}
                        if int(_fp.get("n_events") or 0) > 0:
                            has_events = True
                            break
        except Exception:  # noqa: BLE001
            pass
    has_labels = bool(label_config)

    # Deliverables drive beyond-NWB generation.
    # Ground truth is the confirm marker (Phase 1 → Phase 2 gate); the LLM's
    # arg is a fallback only. NWB (preprocessed) is always produced regardless.
    deliverables = None
    _codegen_scenario = "research"
    try:
        _marker_obj = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(_marker_obj, dict) and isinstance(_marker_obj.get("deliverables"), list):
            deliverables = _marker_obj["deliverables"]
        if isinstance(_marker_obj, dict) and _marker_obj.get("scenario"):
            _codegen_scenario = str(_marker_obj["scenario"]).strip() or "research"
    except Exception:  # noqa: BLE001
        pass
    if deliverables is None:
        deliverables = args.get("deliverables")
    try:
        deliverables = _normalize_deliverables(deliverables)
    except ValueError:
        deliverables = ["preprocessed"]

    wants_ai_ready = "ai_ready" in deliverables
    needs_ai_ready = wants_ai_ready
    ai_ready_skipped_reason = None
    if not wants_ai_ready and (has_events or has_labels):
        # events exist but the user did not ask for AI-ready — this is the new
        # default. Record why, so reasoning/README can explain the skip.
        ai_ready_skipped_reason = "not_requested"

    # Load inspection_report (path validated by the gate above). Fail open if
    # the file is empty/malformed (e.g. the internal regen path passes a stub
    # path when no real inspection report exists — codegen still proceeds, just
    # without inspection-driven hints).
    inspection_report = load_report_for_codegen(args.get("inspection_report_path"))

    files = {
        "pipeline.py": generate_pipeline_script(
            steps=steps, data_info=data_info, modality=modality,
            analysis_goal=analysis_goal,
            inspection_report=inspection_report,
            epoch_window=epoch_window,
            fallback_segment_duration=segment_duration,
            declared_data_unit=_declared_data_unit({}, work_dir),
            trial_labels=confirmed_trial_labels(work_dir),
        ),
        "qc.py": generate_qc_script_v2(
            steps=steps, data_info=data_info, modality=modality,
            analysis_goal=analysis_goal, scenario=_codegen_scenario,
            inspection_report=inspection_report,
        ),
        "vis.py": generate_vis_script(
            modality=modality, analysis_goal=analysis_goal,
            inspection_report=inspection_report,
        ),
        "run.py": generate_run_script_v2(has_build_ai_ready=needs_ai_ready, has_vis=True),
        "requirements.txt": generate_requirements(),
    }
    if needs_ai_ready:
        files["build_ai_ready.py"] = generate_build_ai_ready_script(
            modality=modality, analysis_goal=analysis_goal,
            events_present=has_events, label_config=label_config,
            segment_duration=segment_duration, stride=stride,
            target_unit=_decoder_profile.contract_value(_decoder_prof, "unit") if _decoder_prof else None,
            algorithm=(_decoder_prof or {}).get("name"),
            expected_shape=_decoder_profile.expected_shape(_decoder_prof) if _decoder_prof else None,
        )

    code_dir = _layout_code_dir(work_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    # Archive into <work_dir>/middle_process/code/ (root middle_process, per
    # the layout contract — code/middle_process/ is forbidden).
    archive_dir = Path(work_dir) / "middle_process" / "code"
    written = []
    for name, body in files.items():
        target = code_dir / name
        if target.exists():
            try:
                existing = target.read_text(encoding="utf-8")
            except OSError:
                existing = None
            if existing == body:
                continue
            archive_dir.mkdir(parents=True, exist_ok=True)
            ts = _dt.now().strftime("%Y%m%d_%H%M%S")
            target.rename(archive_dir / f"{Path(name).stem}_{ts}{Path(name).suffix}")
        target.write_text(body, encoding="utf-8")
        written.append(name)

    # Sync registered io_loader plugins and the built-in ones the input needs
    # into code/io_loaders/ so the repo reads data the same way elsewhere.
    for _rel in bundle_io_loaders(code_dir, input_path=(data_info.get("meta") or {}).get("input_path", ""),
                                  data_info=data_info, work_dir=Path(work_dir)):
        if _rel not in written:
            written.append(_rel)
    # A confirmed decoder-guided search also delivers code/decoder_validation/ (validate.py).
    if _write_validation_bundle is not None:
        written += _write_validation_bundle(work_dir)

    # Static routing-safety check on the freshly-written code/. Multi-input
    # mode is mandatory for safety: any stage script that still derives
    # (sub, ses) from the raw stem is a regression of the multi-session fix.
    try:
        from easybci_lib.tools.neural_processing.codegen.code_standard_check import (
            run_routing_safety_check,
        )
        routing_violations = run_routing_safety_check(code_dir)
    except Exception as exc:  # noqa: BLE001
        logger.debug("routing-safety check unavailable: %s", exc)
        routing_violations = []
    if routing_violations:
        return json.dumps({
            "success": False,
            "error": (
                "generate_code produced scripts that violate the routing-safety "
                "contract (stem-based subject_id derivation or _find_preprocessed "
                "fallback). The routing table at middle_process/inputs_routing.json "
                "is the single source of truth — generated code MUST consume it."
            ),
            "routing_violations": routing_violations,
            "fix_hint": f"Re-generate (delete {_layout_rel_code(work_dir, 'pipeline.py')} and re-invoke).",
        })

    # AST safety scan: catch generated scripts that write back into protected
    # source data. Defense-in-depth — file_safety + approval already cover the
    # other surfaces, but pipeline.py is a subprocess and can side-step them.
    try:
        from easybci_lib.tools.neural_processing.codegen.safety_scan import (
            scan_script as _safety_scan_script,
            CodegenSafetyViolation as _CodegenSafetyViolation,
        )
        for _stage_name in ("pipeline", "qc", "vis", "build_ai_ready", "run"):
            _script_path = code_dir / f"{_stage_name}.py"
            if not _script_path.is_file():
                continue
            try:
                _safety_scan_script(str(_script_path), work_dir=str(work_dir))
            except _CodegenSafetyViolation as exc:
                return json.dumps({
                    "success": False,
                    "error": (
                        "generate_code produced a script that writes back into "
                        "registered source data. This violates the source-data "
                        "immutability contract — choose an output path inside "
                        "the work_dir mini-repo instead."
                    ),
                    "safety_violation": {
                        "file": exc.script_path,
                        "line": exc.line,
                        "target": exc.target,
                        "reason": exc.reason,
                    },
                    "fix_hint": (
                        f"Rewrite {_layout_rel_code(work_dir, _stage_name + '.py')} so the listed write target "
                        "lands under preprocessed_output/ or middle_process/."
                    ),
                })
    except ImportError:
        pass

    # Build key_config summary so the LLM has enough context to proceed
    # without reading back the generated scripts (token-saving measure).
    key_config: dict = {
        "n_steps": len(steps) if isinstance(steps, list) else 0,
        "analysis_goal": analysis_goal,
        "output_format": "nwb",
    }
    if needs_ai_ready:
        key_config["segment_duration"] = segment_duration
        key_config["stride"] = stride
        if label_config and isinstance(label_config, dict):
            key_config["label_config"] = label_config
        elif events:
            _event_ids = sorted(set(
                str(e.get("id", e.get("event_id", "")))
                for e in (events if isinstance(events, list) else [])
                if isinstance(e, dict)
            ))[:20]
            if _event_ids:
                key_config["event_ids_sample"] = _event_ids
    if inspection_report and isinstance(inspection_report, dict):
        _fp = inspection_report.get("fingerprint") or {}
        if _fp.get("n_channels"):
            key_config["n_channels"] = _fp["n_channels"]
        if _fp.get("sampling_freq_hz"):
            key_config["sfreq_hz"] = _fp["sampling_freq_hz"]

    payload = {
        "success": True,
        "written": written,
        "code_dir": str(code_dir),
        "has_build_ai_ready": needs_ai_ready,
        "deliverables": deliverables,
        "analysis_goal": analysis_goal,
        "work_dir": str(work_dir),
        "key_config": key_config,
        "next_action": {
            "next_tool": "preprocess_neural",
            "hint": (
                "Call preprocess_neural(work_dir='" + str(work_dir) + "') to "
                "execute the generated scripts. Do NOT read or modify the "
                "generated code — the executor handles script running, error "
                "recovery, and QC."
            ),
        },
        **_lint_generated_pipeline(code_dir / "pipeline.py"),
    }
    if ai_ready_skipped_reason is not None:
        payload["ai_ready_skipped_reason"] = ai_ready_skipped_reason
    if _epoch_window_override is not None:
        payload["epoch_window_override_warning"] = _epoch_window_override
    payload["epoch_window"] = epoch_window
    try:
        from easybci_lib.tools.neural_processing.codegen.generator import (
            split_epoch_stage_steps as _split_epoch,
        )
        _tr_warn: list = []
        _split_epoch([_step_to_string(s) for s in steps], _tr_warn)
        if _tr_warn:
            payload["step_param_warnings"] = _tr_warn
    except Exception:  # noqa: BLE001
        pass
    return json.dumps(payload)


def _lint_generated_pipeline(pipeline_path: Path) -> dict:
    """Run the code-standard checker on the freshly-written
    pipeline.py.  Returns a dict snippet to merge into the generate_code
    success payload (or a structured error block when the script violates
    the standard so the agent can repair via write_file).
    """
    if not pipeline_path.exists():
        return {}
    try:
        from easybci_lib.tools.neural_processing.codegen.code_standard_check import (
            check_pipeline_code_standard,
            has_blocking_violations,
            violations_to_agent_error,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("code_standard_check unavailable: %s", exc)
        return {}
    violations = check_pipeline_code_standard(pipeline_path)
    if not violations:
        return {"code_standard": {"version": "1.0.0", "violations": []}}
    payload = {
        "code_standard": {
            "version": "1.0.0",
            "violations": [
                {"rule": v["rule"], "line": v["line"],
                 "message": v["message"], "blocking": v["blocking"]}
                for v in violations
            ],
        }
    }
    if has_blocking_violations(violations):
        payload["code_standard_error"] = violations_to_agent_error(
            violations, pipeline_path,
        )
    return payload


def _crystallize_after_export(output_dir: str, result: dict) -> Optional[dict]:
    """Save the run as a proven-pipeline skill once its export succeeded (both CLI and WebUI pass here)."""
    if not result.get("success"):
        return None
    rp = result.get("decoder_reproduced")
    if isinstance(rp, dict) and not rp.get("ok"):
        # A score the delivered code does not reproduce must not become a proven pipeline.
        return {"crystallized": False, "reason": "decoder_score_not_reproduced"}
    try:
        from datetime import datetime as _dt
        from easybci_lib.tools.neural_processing.export import contract_check as _cc
        return _cc.maybe_crystallize_proven(output_dir, _dt.now().strftime("%Y%m%d"))
    except Exception as exc:  # noqa: BLE001 — the flywheel must never fail an export
        logger.debug("proven crystallization skipped: %s", exc)
        return None


def _search_delivery_block(work_dir: Path, reproduced: Optional[dict] = None) -> dict:
    """export_repo return fields that make the final answer show the search's before → after."""
    from easybci_lib.tools.neural_processing.export.repo_builder import search_comparison

    cmp = search_comparison(work_dir)
    if not cmp:
        return {}
    hint = ("The final answer must show the decoder-guided search before → after from search_comparison: "
            "the test score before (confirmed plan) and after (delivered) — the delivered row is the reported "
            "performance, not the best candidate — with the metric, mean ± std over seeds when given, the "
            "secondary accuracy, the majority-class accuracy, the split (training / test trials), the changed "
            "steps, and the mode / seeds. If the search kept the plan, say so and give its best "
            "candidate as not delivered. Say that `python code/decoder_validation/validate.py` reproduces it. "
            "Use only these numbers; the README already has the same table.")
    if (cmp.get("signal") or {}).get("no_signal"):
        hint += (" signal.no_signal is set: say the decoder found no signal on this data, so the search could not "
                 "tell the preprocessing options apart — never say the preprocessing does not matter — and that "
                 "the pipeline was therefore not saved as a proven skill.")
    if isinstance(reproduced, dict) and not reproduced.get("ok"):
        hint += (f" decoder_reproduced.ok is false ({reproduced.get('reason')}): say the delivered code did not "
                 "reproduce the reported score and show stderr_tail; do not present the score as final.")
    return {"search_comparison": cmp, "next_action": {"must_present": True, "hint": hint}}


def _handle_export_repo(args, **kw):
    # If code_only=true, delegate to code generation helper
    if args.get("code_only"):
        return _handle_generate_code(args, **kw)

    from easybci_lib.tools.neural_processing.export.repo_builder import build_mini_repo

    output_dir = args.get("output_dir")
    if not output_dir:
        return json.dumps({
            "success": False,
            "error": (
                "export_repo requires output_dir (path for the mini-repo). "
                "Pass output_dir=<your_preprocess_work_dir>, or set "
                "code_only=true if you only want to (re)generate the code bundle "
                "into <work_dir>/code/."
            ),
        })
    output_error = check_output_path(output_dir)
    if output_error:
        return json.dumps({"success": False, "error": output_error})

    # Register the work_dir so the run's finally hook knows where to finalize.
    try:
        from easybci_lib.tools.neural_processing.export.finalize import set_current_work_dir
        set_current_work_dir(output_dir)
    except Exception:
        pass

    pipeline_record = args.get("pipeline_record", {})

    # Merge top-level reasoning into pipeline_record so it renders in reasoning.md
    top_level_reasoning = args.get("reasoning")
    if top_level_reasoning and isinstance(top_level_reasoning, dict):
        existing = pipeline_record.get("reasoning") or {}
        existing.update(top_level_reasoning)
        pipeline_record["reasoning"] = existing

    # Merge top-level step_states into pipeline_record for per-step explainability
    top_level_states = args.get("step_states")
    if top_level_states and isinstance(top_level_states, list):
        pipeline_record["step_states"] = top_level_states

    # Fix B2 — Backfill input_path / data_info from a pending QC payload that
    # matches this work_dir. The agent (especially the evidence-driven propose
    # path) frequently lands in export_repo without populating these args, which
    # leaves the README with "?" / "unknown" everywhere.  preprocess_neural
    # already stashed everything we need; reuse it here BEFORE build_mini_repo
    # so README / pipeline_record / config.yaml all see the same recovered values.
    _input_path = args.get("input_path", "")
    _data_info = args.get("data_info", {}) or {}
    _modality = args.get("modality", "eeg")
    _subject_id = args.get("subject_id", "")
    _peeked = _peek_qc_payload_for(output_dir)
    if _peeked:
        if not _input_path:
            _input_path = _peeked.get("data_path", "") or _input_path
        if not _subject_id:
            _subject_id = _peeked.get("subject_id", "") or _subject_id
        if not _data_info:
            states = _peeked.get("step_states") or []
            before = (states[0].get("before") if states and isinstance(states[0], dict) else {}) or {}
            channels = list(before.get("channels") or _peeked.get("channels") or [])
            recovered = {
                "n_channels": before.get("n_channels") or (len(channels) if channels else None),
                "frequency_hz": before.get("frequency") or _peeked.get("freq"),
                "duration_seconds": before.get("duration_s"),
                "channels": channels,
                "file": _peeked.get("data_path", ""),
            }
            _data_info = {k: v for k, v in recovered.items() if v not in (None, "", [])}

    # scenario/deliverables passthrough: prefer the confirm marker (ground
    # truth), then the LLM arg. build_mini_repo also falls back to
    # pipeline_record / plan/goal.json, so this is belt-and-suspenders — it
    # just lets the marker win when both exist.
    _exp_scenario = args.get("scenario")
    _exp_deliverables = args.get("deliverables")
    try:
        _marker_p = Path(output_dir) / "middle_process" / "proposal.confirmed"
        if _marker_p.is_file():
            _mk = json.loads(_marker_p.read_text(encoding="utf-8"))
            if isinstance(_mk, dict):
                if _mk.get("scenario") and _exp_scenario is None:
                    _exp_scenario = _mk["scenario"]
                if isinstance(_mk.get("deliverables"), list) and _exp_deliverables is None:
                    _exp_deliverables = _mk["deliverables"]
    except Exception:  # noqa: BLE001
        pass

    # Steps: args override → plan/proposal.json (post-confirm SoT). Same
    # recovery pattern as _do_handle_generate_code — export_repo runs after
    # mark_proposal_confirmed, so the LLM omitting steps is expected when
    # the proposal on disk is authoritative.
    _steps = _recover_steps_from_proposal(output_dir, args)
    if not _steps:
        return json.dumps({
            "success": False,
            "error": (
                "export_repo requires 'steps' — a list of pipeline step "
                "strings (e.g. ['notch:50', 'bandpass:0.3,35'])."
            ),
            "fix_hint": (
                "Read the confirmed proposal at "
                f"{output_dir}/plan/proposal.json for the step list, then "
                "pass it as steps=[...]. Each step is a string like "
                "'operator:param1,param2', not a dict."
            ),
        })

    result = build_mini_repo(
        output_dir=output_dir,
        steps=_steps,
        data_info=_data_info,
        pipeline_record=pipeline_record,
        input_path=_input_path,
        modality=_modality,
        segment_duration=args.get("segment_duration", 2.0),
        stride=args.get("stride", 1.0),
        subject_id=_subject_id,
        paradigm=args.get("paradigm", ""),
        pkl_path=args.get("pkl_path", ""),
        force=args.get("force", False),
        label_config=args.get("label_config"),
        split_config=args.get("split_config"),
        scenario=_exp_scenario,
        deliverables=_exp_deliverables,
        epoch_window=args.get("epoch_window"),
    )

    # Crystallize the run into a proven-pipeline skill here — before the
    # middle_process cleanup below removes inputs_routing.json — so both the
    # CLI and the WebUI (which both pass through export_repo) sediment it.
    _proven = _crystallize_after_export(output_dir, result)
    if _proven is not None:
        result["proven_skill"] = _proven
    if result.get("success", True):
        _search_blk = _search_delivery_block(Path(output_dir), result.get("decoder_reproduced"))
        if _search_blk:
            result.update(_search_blk)
        elif isinstance(result.get("baseline_ladder"), dict):
            _bl = result["baseline_ladder"]
            _bl_hint = (
                "The final answer must summarize the research-mode baseline ladder "
                "comparison from baseline_ladder (passthrough vs textbook vs proposed, "
                "source_file, absolute QC metrics, anchored scores, and beats_passthrough). "
                "Use only these numbers; README.md contains the same table."
            )
            if _bl.get("beats_passthrough") is False:
                _bl_hint += (
                    " beats_passthrough is false: state clearly that the proposed pipeline "
                    "did not outperform passthrough on the anchored ladder and was therefore "
                    "not crystallized as a proven skill."
                )
            if _bl.get("expectation_missed"):
                _bl_hint += (
                    " expectation_missed is non-empty: report each missed expected_effect "
                    "transparently."
                )
            result["next_action"] = {"must_present": True, "hint": _bl_hint}

    # Fix A-2 — Drain any QC payloads still pending for this work_dir and
    # write their figures + per-session QC reports.  Defensive: when the
    # agent goes preprocess_neural → export_repo and skips quality_check,
    # the figures would otherwise stay in _PENDING_QC_PAYLOADS until the
    # process exits.  Idempotent w.r.t. quality_check (which already drained
    # its specific (data_path, modality) key) — this only catches whatever
    # quality_check missed.
    try:
        drained = _drain_qc_payloads_for(output_dir)
        if drained:
            artifacts = [_write_qc_artifacts(p) for p in drained]
            result.setdefault("post_export_qc_artifacts", [a for a in artifacts if a])
    except Exception as exc:
        logger.warning("Post-export QC artifact write failed: %s", exc)

    # If this is a fresh export (not cached), record the stage in experience store
    if result.get("success") and not result.get("cached"):
        try:
            from easybci_lib.tools.neural_processing.experience import ExperienceStore, create_processing_record
            store = ExperienceStore()
            record = create_processing_record(
                data_path=args.get("input_path", ""),
                modality=args.get("modality", "eeg"),
                paradigm=args.get("paradigm", ""),
                initial_steps=_steps,
                final_steps=_steps,
                success=True,
                stage="exported",
            )
            store.save_record(record)
        except Exception:
            pass

    # Post-export hygiene: clean middle_process/ as soon as the export succeeds
    # end-to-end, instead of waiting for the run-level finalize hook. Reuses
    # finalize's cleanup so env semantics + best-effort behavior stay identical.
    # Gating uses the REAL export signals (build_mini_repo does not surface a
    # contract_check / layout_repair key): Gate A = validate_mini_repo().ok,
    # Gate B = verify_and_repair().unrepairable is empty, Gate C = env-pin.
    _cleanup_reason = None
    _cleaned = False
    try:
        _wd_path = Path(output_dir) if isinstance(output_dir, str) else output_dir

        # Gate A: contract must be clean.
        from easybci_lib.tools.neural_processing.export.contract_check import (
            validate_mini_repo,
        )
        _cc_ok = bool(validate_mini_repo(str(_wd_path)).get("ok", False))

        # Gate B: layout must converge with no unrepairable residual. Run on the
        # hot tool-return path with allow_subprocess=False (matching the tool
        # boundary convention); the finalize hook re-runs it with subprocess
        # allowed as defense-in-depth. Idempotent.
        _vr_residual = []
        if _cc_ok:
            from easybci_lib.tools.neural_processing.export.layout_repair import (
                verify_and_repair,
            )
            _vr = verify_and_repair(
                _wd_path, analysis_goal=args.get("analysis_goal"),
                allow_subprocess=False, dry_run=False, write_report=True,
            )
            _vr_residual = list(_vr.unrepairable or [])

        from easybci_lib.tools.neural_processing.export.finalize import (
            _cleanup_middle_process,
            _should_keep_middle_process,
        )

        if not _cc_ok:
            _cleanup_reason = "contract_check_failed"
        elif _vr_residual:
            _cleanup_reason = "verify_and_repair_residual"
        elif _should_keep_middle_process():
            _cleanup_reason = "env_pinned"
        else:
            _mp = _wd_path / "middle_process"
            _existed = _mp.is_dir()
            _cleanup_middle_process(_wd_path, "ok")  # honors env-pin internally too
            # The run's state stays (layout_spec.is_middle_process_state); everything else goes.
            _cleaned = _existed and all(_is_mp_state(p.name) for p in _mp.iterdir())
            if not _cleaned and _existed:
                _cleanup_reason = "cleanup_failed"
    except Exception:
        logger.exception("middle_process cleanup failed at export_repo tail — ignoring")
        _cleanup_reason = "cleanup_exception"

    # Append hygiene fields to the result (backward-compatible add).
    result["middle_process_cleaned"] = _cleaned
    result["cleanup_skipped_reason"] = _cleanup_reason

    return json.dumps(result, default=str)


def _handle_bin_spikes(args, **kw):
    from easybci_lib.tools.neural_processing.preprocess.spikes import bin_spikes

    data_path = args["data_path"]
    register_source_path(data_path)
    bin_frequency = args.get("bin_frequency", 100.0)

    data_dict = _load_cached(data_path, modality="spike")
    spike_trains = data_dict.get("spike_trains")
    if spike_trains is None:
        spike_trains = data_dict.get("data", [])

    result = bin_spikes(
        spike_trains,
        bin_frequency=bin_frequency,
        duration=data_dict.get("duration"),
        unit_names=data_dict.get("channels"),
    )
    return json.dumps({
        "success": True,
        "data_shape": list(result["data"].shape),
        "frequency": result["frequency"],
        "n_units": result["data"].shape[0],
    })


def _batch_results_from_status(work_dir: Path) -> list:
    """Reconstruct per-subject batch results from the produced repo's
    pipeline_status sidecars, for generate_batch_summary. Reads QC pass/fail
    from the qc aggregate when present."""
    mp = work_dir / "middle_process"
    results: list = []
    if not mp.is_dir():
        return results
    # QC pass/fail keyed by file_id, if a qc aggregate exists.
    qc_pass: dict = {}
    qc_agg = mp / "qc_status.json"
    if qc_agg.is_file():
        try:
            qc = json.loads(qc_agg.read_text(encoding="utf-8"))
            for entry in (qc.get("inputs") or []):
                if isinstance(entry, dict) and entry.get("file_id"):
                    qc_pass[entry["file_id"]] = bool(entry.get("qc_passed", True))
        except (OSError, json.JSONDecodeError):
            pass
    for sidecar in sorted(mp.glob("pipeline_status__*.json")):
        try:
            s = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        fid = s.get("file_id")
        results.append({
            "subject_id": s.get("subject_id", "unknown"),
            "success": bool(s.get("success")),
            "qc_passed": qc_pass.get(fid, bool(s.get("success"))),
            "error": s.get("error", "") or "",
            "output": s.get("output_file", ""),
        })
    return results


def _handle_batch_process(args, **kw):
    from easybci_lib.tools.neural_processing.batch.orchestrate import build_repro_repo
    import glob as _glob

    pattern = args["pattern"]
    steps = args["steps"]
    output_dir = args["output_dir"]

    matched_files = _glob.glob(pattern)
    for matched_path in matched_files:
        register_source_path(matched_path)

    output_error = check_output_path(output_dir)
    if output_error:
        return json.dumps({"success": False, "error": output_error})

    modality = args.get("modality", "auto")
    segment_duration = args.get("segment_duration", 2.0)
    stride = args.get("stride", 1.0)
    max_workers = args.get("max_workers", 4)

    # Environment recommendation for large batches
    try:
        from easybci_lib.tools.environments.advisor import recommend_environment
        import os
        total_size_mb = sum(os.path.getsize(f) for f in matched_files) / (1024 * 1024)
        env_rec = recommend_environment(
            data_size_mb=total_size_mb,
            n_subjects=len(matched_files),
            operation="batch",
        )
        if env_rec.recommended != "local":
            return json.dumps({
                "success": True,
                "environment_recommendation": env_rec.to_dict(),
                "message": (
                    f"Recommend using {env_rec.recommended} environment: {env_rec.reason} "
                    f"Set environment in config or proceed with local execution."
                ),
                "n_files": len(matched_files),
            }, default=str)
    except Exception:
        pass

    result = build_repro_repo(
        matched_files, work_dir=output_dir, modality=modality,
        analysis_goal=(args.get("analysis_goal") or "generic"),
        steps=steps, adaptive=False,
        paradigm=args.get("paradigm", ""),
    )

    # Generate batch summary dashboard from the produced repo's status sidecars.
    try:
        from easybci_lib.tools.neural_processing.batch.summary import (
            generate_batch_summary, save_batch_summary,
        )
        batch_results = _batch_results_from_status(Path(output_dir))
        if batch_results:
            summary_report = generate_batch_summary(
                batch_results=batch_results,
                output_dir=output_dir,
                pipeline=steps,
            )
            summary_paths = save_batch_summary(summary_report, output_dir)
            result["batch_summary"] = summary_report.to_dict()
            result["batch_summary_text"] = summary_report.summary_text
            result["batch_summary_paths"] = summary_paths
    except Exception as exc:
        logger.debug("Batch summary generation failed: %s", exc)

    return cap_return(result)


def _aggregate_batch_label_diagnostics(work_dir: Path) -> dict:
    """Union unmatched/suspicious reject labels across per-file pipeline_status
    sidecars written by the generated reject_by_labels op. Replaces the old
    in-memory aggregate_label_diagnostics now that the run is subprocess-based.
    """
    from easybci_lib.tools.neural_processing.preprocess.label_reject import (
        flag_suspicious_labels,
    )
    mp = work_dir / "middle_process"
    unmatched: set = set()
    if mp.is_dir():
        for sidecar in mp.glob("pipeline_status__*.json"):
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for lab in (data.get("unmatched_labels") or []):
                unmatched.add(str(lab))
    suspicious = sorted(set(flag_suspicious_labels(sorted(unmatched))))
    return {
        "unmatched_labels": sorted(unmatched),
        "suspicious_labels": suspicious,
        "suspicious_count": len(suspicious),
    }


def _aggregate_batch_decimation_notes(work_dir: Path) -> dict:
    """Union per-file ``decimated_at_load`` notes across the batch's
    pipeline_status sidecars.

    The generated pipeline.py records this when native-rate loading would have
    exceeded the memory budget and it fell back to load-time decimation
    (filters before the resample step then only see content up to
    target_hz/2 — high-frequency content is IRREVERSIBLY lost). Surfacing the
    count + affected files in the final chat block prevents the downgrade
    from going unnoticed."""
    mp = work_dir / "middle_process"
    files = []
    if mp.is_dir():
        for sidecar in mp.glob("pipeline_status__*.json"):
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            note = data.get("decimated_at_load")
            if not note:
                continue
            files.append({
                "file_id": data.get("file_id"),
                "loaded_target_hz": note.get("loaded_target_hz"),
                "native_peak_mb": note.get("native_peak_mb"),
                "decimated_peak_mb": note.get("decimated_peak_mb"),
                "budget_mb": note.get("budget_mb"),
            })
    return {"count": len(files), "files": files}


def _handle_batch_process_adaptive(args, **kw):
    import fnmatch
    import glob as _glob
    from easybci_lib.tools.neural_processing.batch.coverage import (
        _anchor_dir, _is_strict_ancestor, dataset_root_from_output_dir,
        enumerate_signal_inputs, pattern_extensions,
    )
    from easybci_lib.tools.neural_processing.io.loader import filter_signal_files
    from easybci_lib.tools.neural_processing.proven_match import scan_proven_pipelines

    pattern = args["pattern"]
    skill_name = args["skill_name"]
    output_dir = args["output_dir"]
    modality = args.get("modality", "auto")
    max_workers = args.get("max_workers", 4)
    max_duration = args.get("max_duration")
    source_root = args.get("source_root")
    exclude_paths = args.get("exclude_paths") or []
    exclude_globs = args.get("exclude_globs") or []
    extra_reject_keywords = args.get("extra_reject_keywords") or []
    confirm = bool(args.get("confirm", False))

    # Enumeration model: source_root (recursive walk + signal extensions) is the
    # PRIMARY enumerator; `pattern` degrades to an extension/anchor hint. Every
    # signal file under the scan root is included BY DEFAULT — silent
    # under-coverage (a pattern one directory-level too shallow dropping a whole
    # sibling subtree) is architecturally impossible RELATIVE TO THE SCAN ROOT.
    # But a too-DEEP root has the same failure: if the LLM passes
    # source_root=.../NKT/EEG2100, a sibling subtree .../SEEG/NKT/EEG2100 is
    # never walked. So before walking we widen the scan root to the DATASET ROOT
    # when we can recover it mechanically: the output_dir sits inside the dataset
    # folder by convention (.../SEEG_ZHU/SEEG_ZHU_preprocess_work_dirs), so
    # dirname of the *_preprocess_work_dir(s) marker IS the dataset root. This
    # makes the scan comprehensive at enumeration time — no post-hoc "detect
    # missed files and add them back" step. The widen is bounded by the dataset
    # root (never climbs into a sibling dataset) and excludes the work_dir's own
    # output/archive subtree. When the pattern carries no extension we can't
    # safely scope a walk, so we fall back to plain glob.glob(pattern).
    exts = pattern_extensions(pattern)
    initial_scan = source_root or _anchor_dir(pattern)
    scan_root = initial_scan
    widened_from = None
    dataset_root = dataset_root_from_output_dir(output_dir)
    # Exclude the whole work_dir container subtree (outputs, _runN archives,
    # middle_process copies) so a widened walk never re-ingests its own output.
    exclude_under = [os.path.abspath(output_dir)] if output_dir else []
    if (exts and dataset_root and os.path.isdir(dataset_root)
            and _is_strict_ancestor(dataset_root, initial_scan)):
        wide = enumerate_signal_inputs(dataset_root, exts, exclude_under=exclude_under)
        narrow = enumerate_signal_inputs(initial_scan, exts, exclude_under=exclude_under)
        # Only widen when it actually recovers more files (guards degenerate /
        # oddly-named layouts). Deterministic across the preview and the
        # confirm=true re-entry — both derive scan_root from the same args.
        if len(wide) > len(narrow):
            scan_root, widened_from = dataset_root, initial_scan
    if exts and scan_root and os.path.isdir(scan_root):
        candidates = enumerate_signal_inputs(scan_root, exts, exclude_under=exclude_under)
        enum_mode = "source_root_walk"
    else:
        # glob_fallback: pattern has no extension (can't scope a walk). Untouched
        # by the dataset-root widen — a bare-glob run is the LLM's explicit
        # narrow choice, and there is no extension to enumerate a wider tree by.
        raw_matched = _glob.glob(pattern)
        candidates = filter_signal_files(raw_matched)
        enum_mode = "glob_fallback"
    if not candidates:
        return json.dumps({"success": False,
                           "error": f"no signal files found (mode={enum_mode}, "
                                    f"scan_root={scan_root!r}, pattern={pattern!r})"})

    # Apply explicit exclusions (default = include everything under the root).
    excl_abs = {os.path.abspath(p) for p in exclude_paths}
    excluded_by_user = []
    files = []
    for f in candidates:
        fa = os.path.abspath(f)
        if fa in excl_abs or any(fnmatch.fnmatch(f, g) for g in exclude_globs):
            excluded_by_user.append(f)
            continue
        files.append(f)
    # Report sidecars dropped from what the raw walk/glob saw, for the preview.
    dropped_companions = []
    if enum_mode == "glob_fallback":
        dropped_companions = sorted(set(raw_matched) - set(candidates))
    for f in files:
        register_source_path(f)
    if not files:
        return json.dumps({"success": False,
                           "error": "all candidate files were excluded "
                                    f"({len(excluded_by_user)} via exclude_paths/exclude_globs)"})

    # With source-root enumeration there is no residual coverage gap by
    # construction; keep a zero-gap dict for the preview/result shape.
    coverage = {"anchor": scan_root, "extensions": exts, "matched_count": len(files),
                "uncovered": [], "gap_count": 0, "enum_mode": enum_mode,
                "excluded_by_user": excluded_by_user, "widened_from": widened_from}

    output_error = check_output_path(output_dir)
    if output_error:
        return json.dumps({"success": False, "error": output_error})

    # Resolve the enhanced skill by name.
    skill = next((e for e in scan_proven_pipelines() if e.name == skill_name), None)
    if skill is None:
        return json.dumps({"success": False,
                           "error": f"proven skill not found: {skill_name}"})
    if getattr(skill, "source_kind", "") != "reference_import" or not skill.adaptation_slots:
        return json.dumps({"success": False,
                           "error": f"skill {skill_name} is not a reference-import "
                                    "enhanced skill (no adaptation_slots)"})

    from easybci_lib.tools.neural_processing.batch.orchestrate import build_repro_repo
    goal = args.get("analysis_goal") or getattr(skill, "analysis_goal", "") or "generic"

    # ---- PHASE 1: preview (default) — inspect + adapt + exclusions, no run ----
    # batch_process_adaptive is otherwise a bypass around the propose→confirm
    # gate the single-file path enforces. Force the same discipline: the first
    # call computes the plan (routed count, per-file exclusions + reasons,
    # resolved steps/modality) WITHOUT scaffolding or running, and returns an
    # awaiting_confirmation envelope the LLM must present before re-calling with
    # confirm=true.
    if not confirm:
        preview = build_repro_repo(
            files, work_dir=output_dir, modality=modality, analysis_goal=goal,
            skill=skill, reject_keywords=extra_reject_keywords, adaptive=True,
            paradigm=getattr(skill, "paradigm", ""), preview=True,
            epoch_window=getattr(skill, "epoch_window", None),
        )
        if not preview.get("success"):
            return json.dumps(preview, default=str)
        preview["awaiting_confirmation"] = True
        preview["n_matched"] = len(files)
        preview["dropped_companions"] = dropped_companions
        preview["enum_mode"] = coverage.get("enum_mode")
        preview["scan_root"] = coverage.get("anchor")
        preview["excluded_by_user"] = coverage.get("excluded_by_user") or []
        preview.update({k: v for k, v in _proven_window_fields(skill).items()
                        if k != "epoch_window" or v})
        preview["presentation_block"] = _render_batch_preview_block(
            preview, dropped_companions, coverage)
        preview["next_action"] = {
            "next_tool": "batch_process_adaptive",
            "must_present": True,
            "hint": (
                "Paste the FULL `presentation_block` VERBATIM in chat — the "
                "numbered steps and n_routed (every signal file under the scan "
                "root is already included). Do NOT summarize or abbreviate it. "
                "Do NOT call the `clarify` tool: ask for approval in plain chat "
                "text and wait for the user's natural reply. When the user "
                "approves, re-call batch_process_adaptive with the SAME pattern/"
                "skill_name/output_dir AND confirm=true. If the user names files "
                "to skip, pass them as exclude_paths=[...] on that same call — "
                "NEVER narrow the pattern to drop files."),
        }
        # Second tool-return-level guard (weak models follow the return, not
        # SKILL.md prose): the single-file propose flow presents the full plan
        # in chat and waits for a natural reply — NEVER a clarify popup. The
        # batch flow is identical. A clarify box only shows its short question
        # text, dropping the steps, so it is forbidden here.
        preview["note"] = (
            "This is a PREVIEW — nothing has run. Every signal file under the "
            "scan root is ALREADY included (source-root enumeration — no file is "
            "silently skipped). BEFORE re-calling with confirm=true you MUST "
            "present the FULL plan to the user in chat: paste `presentation_block` "
            "verbatim (every numbered step + n_routed), then ask them to confirm "
            "in plain text and wait for their reply. To skip specific recordings, "
            "the user names them and you pass exclude_paths=[...] — do NOT narrow "
            "the pattern. NEVER ask for confirmation via the `clarify` tool or "
            "without showing the steps. Same discipline as the single-file "
            "propose→confirm flow."
        )
        return json.dumps(preview, default=str)

    # ---- PHASE 2: confirmed — run the full pipeline ------------------------
    result = build_repro_repo(
        files, work_dir=output_dir, modality=modality, analysis_goal=goal,
        skill=skill, reject_keywords=extra_reject_keywords, adaptive=True,
        paradigm=getattr(skill, "paradigm", ""),
        epoch_window=getattr(skill, "epoch_window", None),
    )
    result.update(_proven_window_fields(skill))
    result["dropped_companions"] = dropped_companions
    result["enum_mode"] = coverage.get("enum_mode")
    result["scan_root"] = coverage.get("anchor")
    if coverage.get("excluded_by_user"):
        result["excluded_by_user"] = coverage["excluded_by_user"]
    # Surface suspicious unmatched labels loudly: an unfamiliar environment may
    # label seizures/stim with terms the keyword list doesn't cover yet. The
    # generated reject_by_labels op records unmatched labels into each file's
    # pipeline_status sidecar; aggregate + flag the suspicious subset here.
    diag = _aggregate_batch_label_diagnostics(Path(output_dir))
    result["label_diagnostics"] = diag
    # Surface memory-gated decimation: files where native-rate loading would
    # have exceeded the budget and the runtime fell back to decimated load
    # (filters before resample only saw content <= target_hz/2 — the loss is
    # irreversible for THIS run). Aggregated for the completion block so the
    # user sees the downgrade in the final chat.
    result["decimation_diagnostics"] = _aggregate_batch_decimation_notes(
        Path(output_dir))
    if diag.get("suspicious_count"):
        result["reject_review_needed"] = (
            f"{diag['suspicious_count']} label(s) went unmatched but look "
            "clinically suspicious (seizure/stim). Review "
            f"{diag['suspicious_labels']}; if any are real reject markers, re-run "
            "with extra_reject_keywords=[...] (and add them to the skill via "
            "skill_manage patch so the fix persists)."
        )
        logger.warning("batch_process_adaptive %s", result["reject_review_needed"])
    # Source-root enumeration means there is no residual coverage gap by
    # construction (gap_count is always 0). The old "widen the pattern & re-run"
    # warning is retired — a weak model can't be relied on to act on prose, so
    # coverage is now guaranteed by the enumerator, not a post-hoc nudge.
    result["success"] = bool(result.get("success", True))
    # Tool-return-level presentation contract (weak models follow the return,
    # not README/prose): build a human-readable completion block — including the
    # raw→preprocessed storage footprint — and require the LLM to paste it in the
    # final chat so the user gets an immediate, visual before/after summary.
    result["completion_block"] = _render_batch_completion_block(result)
    result["must_present"] = True
    n_success = int(result.get("n_success") or 0)
    n_failed = int(result.get("n_failed") or 0)
    n_pending = int(result.get("n_pending") or 0)
    first_failure = (
        ((result.get("stage_results") or {}).get("pipeline") or {}).get("first_failure")
        or {}
    )
    if result["success"]:
        result["next_action"] = {
            "must_present": True,
            "hint": (
                "The batch is DONE. Paste the FULL `completion_block` VERBATIM in "
                "chat as your final message — including the Storage Footprint line "
                "(raw → preprocessed size + reduction). Do NOT summarize it away; the "
                "user wants the before/after size at a glance."),
        }
    else:
        stderr_hint = ""
        if first_failure.get("stderr_path"):
            stderr_hint = (
                f" Full stderr of the first failed chunk is at "
                f"`{first_failure['stderr_path']}` — read it BEFORE proposing a fix."
            )
        elif first_failure.get("stderr_tail"):
            stderr_hint = (
                " (See `stage_results.pipeline.first_failure.stderr_tail` for a snippet.)"
            )
        result["next_action"] = {
            "must_present": True,
            "hint": (
                f"Batch PARTIALLY COMPLETED: {n_success} succeeded, {n_failed} failed, "
                f"{n_pending} not attempted (of {result.get('n_routed', 0)} routed)."
                f"{stderr_hint} Do NOT claim success. Show the user the counts, propose "
                "a fix for the failing file(s), then call resume_preprocessing to "
                "continue where the batch left off. If any files are unrecoverable, "
                "name them and re-run batch_process_adaptive with exclude_paths=[...]."
            ),
        }
        result["fix_hint"] = (
            "Read stderr_path, fix pipeline.py or drop the file, then resume_preprocessing."
        )
    return cap_return(result)


def _render_batch_completion_block(result):
    """Human-readable done-summary the LLM must show the user after a run.

    Leads with the raw→preprocessed storage footprint so the user gets an
    immediate visual before/after (e.g. ``raw 5.6 TB → preprocessed 98 GB``).
    """
    lines = ["## Batch preprocessing complete", ""]
    ok = result.get("success")
    lines.append(f"**Status:** {'✓ success' if ok else '⚠ finished with issues'}")
    lines.append(f"**Processed:** {result.get('n_routed', 0)} file(s)"
                 + (f" (excluded {result.get('n_excluded', 0)})"
                    if result.get("n_excluded") else ""))
    if result.get("work_dir"):
        lines.append(f"**Work dir:** `{result['work_dir']}`")
    fp = result.get("storage_footprint") or {}
    if fp.get("raw_size_bytes") or fp.get("output_size_bytes"):
        raw = fp.get("raw_size_human", "?")
        out = fp.get("output_size_human", "?")
        line = f"**Storage footprint:** raw {raw} → preprocessed {out}"
        if fp.get("reduction_pct") is not None:
            line += f"  (↓ {fp['reduction_pct']:.1f}%)"
        lines.append(line)
    if result.get("excluded_by_user"):
        lines.append(f"**Excluded by your request:** {len(result['excluded_by_user'])} file(s)")
    dec = result.get("decimation_diagnostics") or {}
    if dec.get("count"):
        n = dec["count"]
        # Take the first file's target as a representative — batches with mixed
        # targets are rare; individual per-file numbers are in the sidecars.
        first = (dec.get("files") or [{}])[0]
        tgt = first.get("loaded_target_hz")
        lines.append("")
        tgt_txt = f"~{tgt:.0f} Hz" if isinstance(tgt, (int, float)) else "the resample target"
        lines.append(
            f"⚠ **Memory-gated decimation:** {n} file(s) loaded at {tgt_txt} "
            "instead of native rate because the native-rate peak footprint "
            "exceeded the memory budget. Filters BEFORE the resample step in "
            "those files only saw content up to Nyquist=(target/2) — "
            "high-frequency content was NOT preserved. If you need full "
            "bandwidth, re-run on a larger host or crop with max_duration."
        )
    if result.get("reject_review_needed"):
        lines.append("")
        lines.append(f"⚠ {result['reject_review_needed']}")
    return "\n".join(lines)


def _proven_window_fields(entry) -> dict:
    """Epoch-window fields a proven recommendation carries into the plan."""
    win = getattr(entry, "epoch_window", None)
    if not win:
        return {"epoch_window": None, "epoch_window_warning": "proven_skill_has_no_window"}
    orig = getattr(entry, "epoch_window_source", "") or "unspecified"
    return {"epoch_window": list(win), "epoch_window_source": "proven_skill",
            "epoch_window_evidence": f"proven skill (originally {orig})"}


def _render_batch_preview_block(preview, dropped_companions, coverage):
    """Human-readable plan the LLM must show the user before confirm=true."""
    lines = ["## Batch preprocessing plan (preview — NOT yet run)", ""]
    steps = preview.get("steps") or []
    lines.append(f"**Pipeline** ({preview.get('modality', 'auto')}, "
                 f"goal={preview.get('analysis_goal', '')}):")
    for i, s in enumerate(steps, 1):
        lines.append(f"  {i}. {s}")
    lines.append("")
    _ew = preview.get("epoch_window")
    if _ew:
        lines.append(f"**Epoch window:** {list(_ew)} s (from the proven skill)")
        lines.append("")
    elif preview.get("epoch_window_warning") == "proven_skill_has_no_window":
        lines.append("**Epoch window:** ⚠ the proven skill records none — the event "
                     "duration will be used. Confirm it fits this dataset.")
        lines.append("")
    anchor = coverage.get("anchor")
    exts = "/".join(coverage.get("extensions") or []) or "signal"
    widened_from = coverage.get("widened_from")
    if coverage.get("enum_mode") == "source_root_walk" and anchor:
        lines.append(f"**Source (all included):** every `{exts}` file under "
                     f"`{anchor}` — enumerated recursively, none skipped.")
        if widened_from:
            lines.append(f"  ↳ scan root auto-widened from `{widened_from}` to the "
                         "dataset root above it — a sibling subtree held more "
                         f"`{exts}` files, so the narrower path would have under-"
                         "covered. All of them are included below.")
    lines.append(f"**Will process:** {preview.get('n_routed', 0)} file(s)")
    excluded = preview.get("excluded") or []
    if excluded:
        lines.append(f"**Auto-excluded (unreadable/out-of-range):** {len(excluded)} "
                     "file(s) — will NOT be processed:")
        for e in excluded:
            why = e.get("reasons") or e.get("reason") or "?"
            if isinstance(why, list):
                why = "; ".join(why)
            lines.append(f"  - {e.get('data_path', '?')} — {why}")
    user_excl = coverage.get("excluded_by_user") or []
    if user_excl:
        lines.append(f"**Excluded by your request:** {len(user_excl)} file(s):")
        for p in user_excl:
            lines.append(f"  - {p}")
    if dropped_companions:
        lines.append(f"**Dropped companions/sidecars:** {len(dropped_companions)} "
                     "(e.g. .21E/.LOG next to .EEG — not signal inputs)")
    lines.append("")
    lines.append("Everything above is INCLUDED by default. To skip any file, tell "
                 "me which and I'll re-run with them in `exclude_paths` — do not "
                 "narrow the pattern.")
    lines.append("Re-call with `confirm=true` to run this plan.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Registration — 10 primary tools + backward-compatible aliases
# ---------------------------------------------------------------------------

# 1. inspect_data (primary) + inspect_neural (alias)
registry.register(
    name="inspect_data",
    toolset="neural",
    schema=INSPECT_DATA_SCHEMA,
    handler=_handle_inspect_data,
    check_fn=_check_neural_requirements,
    emoji="\U0001f9e0",
)

registry.register(
    name="inspect_neural",
    toolset="neural",
    schema=INSPECT_DATA_SCHEMA,
    handler=_handle_inspect_data,
    check_fn=_check_neural_requirements,
    emoji="\U0001f9e0",
)

# 1b. deep_inspect — Phase 1 full-data scan (writes inspection_report.json)
registry.register(
    name="deep_inspect",
    toolset="neural",
    schema=DEEP_INSPECT_SCHEMA,
    handler=_handle_deep_inspect,
    check_fn=_check_neural_requirements,
    emoji="\U0001f50d",
)

# 1c. inspect_detail — on-demand detail retrieval for compact deep_inspect returns
registry.register(
    name="inspect_detail",
    toolset="neural",
    schema=INSPECT_DETAIL_SCHEMA,
    handler=_handle_inspect_detail,
    check_fn=_check_neural_requirements,
    emoji="\U0001f50e",
)

# 1d. import_reference — ingest a gold-standard reference project into a skill
registry.register(
    name="import_reference",
    toolset="neural",
    schema=IMPORT_REFERENCE_SCHEMA,
    handler=_handle_import_reference,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4da",  # 📚
)

# 1d. register_io_loader — agent-authored loader plugins for unsupported formats
registry.register(
    name="register_io_loader",
    toolset="neural",
    schema=REGISTER_IO_LOADER_SCHEMA,
    handler=_handle_register_io_loader,
    check_fn=_check_neural_requirements,
    emoji="\U0001f50c",  # 🔌
)

# 1e. register_analysis_goal — agent-authored analysis_goal for uncovered methodology
registry.register(
    name="register_analysis_goal",
    toolset="neural",
    schema=REGISTER_ANALYSIS_GOAL_SCHEMA,
    handler=_handle_register_analysis_goal,
    check_fn=_check_neural_requirements,
    emoji="\U0001f3af",  # 🎯
)

# 1c. mark_proposal_confirmed — Phase 1 → Phase 2 hand-off marker
registry.register(
    name="mark_proposal_confirmed",
    toolset="neural",
    schema=MARK_PROPOSAL_CONFIRMED_SCHEMA,
    handler=_handle_mark_proposal_confirmed,
    check_fn=_check_neural_requirements,
    emoji="✅",
)

# 1c-bis. revise_proposal — post-confirm step modification
registry.register(
    name="revise_proposal",
    toolset="neural",
    schema=REVISE_PROPOSAL_SCHEMA,
    handler=_handle_revise_proposal,
    check_fn=_check_neural_requirements,
    emoji="✏️",
)

# 2. preprocess_neural
registry.register(
    name="preprocess_neural",
    toolset="neural",
    schema=PREPROCESS_NEURAL_SCHEMA,
    handler=_handle_preprocess_neural,
    check_fn=_check_neural_requirements,
    emoji="⚡",
    dynamic_schema_overrides=_goal_enum_schema_override(PREPROCESS_NEURAL_SCHEMA),
)

# 3. quality_check
registry.register(
    name="quality_check",
    toolset="neural",
    schema=QUALITY_CHECK_SCHEMA,
    handler=_handle_quality_check,
    check_fn=_check_neural_requirements,
    emoji="✅",
)

# 3b. resume_preprocessing — explicit continue-where-you-left-off entrypoint
registry.register(
    name="resume_preprocessing",
    toolset="neural",
    schema=RESUME_PREPROCESSING_SCHEMA,
    handler=_handle_resume_preprocessing,
    check_fn=_check_neural_requirements,
    emoji="⏭",
)

# 4. segment_data
registry.register(
    name="segment_data",
    toolset="neural",
    schema=SEGMENT_DATA_SCHEMA,
    handler=_handle_segment_data,
    check_fn=_check_neural_requirements,
    emoji="✂️",
)

# 5. save_processed (primary) + confirm_output_format (alias)
registry.register(
    name="save_processed",
    toolset="neural",
    schema=SAVE_PROCESSED_SCHEMA,
    handler=_handle_save_processed,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4be",
    dynamic_schema_overrides=_goal_enum_schema_override(SAVE_PROCESSED_SCHEMA),
)

registry.register(
    name="confirm_output_format",
    toolset="neural",
    schema=SAVE_PROCESSED_SCHEMA,
    handler=_handle_save_processed,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4e4",
    dynamic_schema_overrides=_goal_enum_schema_override(SAVE_PROCESSED_SCHEMA),
)

# 6. plan_pipeline (primary) + suggest_pipeline, propose_pipeline (aliases)
registry.register(
    name="plan_pipeline",
    toolset="neural",
    schema=PLAN_PIPELINE_SCHEMA,
    handler=_handle_plan_pipeline,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4a1",
    dynamic_schema_overrides=_goal_enum_schema_override(PLAN_PIPELINE_SCHEMA),
)

# suggest_pipeline / propose_pipeline are aliases of plan_pipeline sharing
# the same handler. They are registered under a separate internal toolset
# ("neural-alias") so they don't appear in resolve_toolset("neural") and
# their schemas are never emitted to the model (saves ~3.4K tok). They
# remain dispatchable for backward compat (SKILL.md / proven-pipeline refs).
registry.register(
    name="suggest_pipeline",
    toolset="neural-alias",
    schema=PLAN_PIPELINE_SCHEMA,
    handler=_handle_plan_pipeline,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4a1",
    dynamic_schema_overrides=_goal_enum_schema_override(PLAN_PIPELINE_SCHEMA),
)

registry.register(
    name="propose_pipeline",
    toolset="neural-alias",
    schema=PLAN_PIPELINE_SCHEMA,
    handler=_handle_plan_pipeline,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4cb",
    dynamic_schema_overrides=_goal_enum_schema_override(PLAN_PIPELINE_SCHEMA),
)

# 7. list_data
registry.register(
    name="list_data",
    toolset="neural",
    schema=LIST_DATA_SCHEMA,
    handler=_handle_list_data,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4c2",
)

# 8. export_repo (primary) + generate_code (alias)
registry.register(
    name="export_repo",
    toolset="neural",
    schema=EXPORT_REPO_SCHEMA,
    handler=_handle_export_repo,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4e6",
)


def _handle_generate_code_alias(args, **kw):
    # The generate_code alias's name implies "code only" — force the flag so
    # callers that omit it don't fall through to the full repo path (which
    # demands output_dir and would otherwise fail with KeyError).
    if not args.get("code_only"):
        args = {**args, "code_only": True}
    return _handle_export_repo(args, **kw)


registry.register(
    name="generate_code",
    toolset="neural",
    schema=EXPORT_REPO_SCHEMA,
    handler=_handle_generate_code_alias,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4dd",
)

# 9. bin_spikes
registry.register(
    name="bin_spikes",
    toolset="neural",
    schema=BIN_SPIKES_SCHEMA,
    handler=_handle_bin_spikes,
    check_fn=_check_neural_requirements,
    emoji="\U0001f52c",
)

# 10. batch_process
registry.register(
    name="batch_process",
    toolset="neural",
    schema=BATCH_PROCESS_SCHEMA,
    handler=_handle_batch_process,
    check_fn=_check_neural_requirements,
    emoji="\U0001f504",
)

# 10b. batch_process_adaptive — reference-driven adaptive batch (coexists)
registry.register(
    name="batch_process_adaptive",
    toolset="neural",
    schema=BATCH_PROCESS_ADAPTIVE_SCHEMA,
    handler=_handle_batch_process_adaptive,
    check_fn=_check_neural_requirements,
    emoji="\U0001f504",
)


# ---------------------------------------------------------------------------
# 11. compare_pipelines — A/B pipeline comparison
# ---------------------------------------------------------------------------

COMPARE_PIPELINES_SCHEMA = {
    "name": "compare_pipelines",
    "description": (
        "Compare two preprocessing pipeline variants on the same data. "
        "Runs both pipelines, computes QC metrics for each, and generates a "
        "comparative report with a recommendation of which pipeline is better."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "data_path": {
                "type": "string",
                "description": "Path to the neural data file.",
            },
            "pipeline_a": {
                "type": "array",
                "items": {"type": "string"},
                "description": "First pipeline variant (list of step strings).",
            },
            "pipeline_b": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Second pipeline variant (list of step strings).",
            },
            "modality": {
                "type": "string",
                "description": "Data modality (auto, eeg, seeg, ecog, meg, spike, fnirs).",
                "default": "auto",
            },
        },
        "required": ["data_path", "pipeline_a", "pipeline_b"],
    },
}


def _handle_compare_pipelines(args, **kw):
    import json as _json
    from easybci_lib.tools.neural_processing.quality.comparison import compare_pipelines

    data_path = args["data_path"]
    register_source_path(data_path)
    pipeline_a = args["pipeline_a"]
    pipeline_b = args["pipeline_b"]
    modality = args.get("modality", "auto")

    data_dict = _load_cached(data_path, modality=modality)

    result = compare_pipelines(data_dict, pipeline_a, pipeline_b)

    response = result.to_dict()
    response["comparison_text"] = result.to_text()
    return _json.dumps(response, default=str)


registry.register(
    name="compare_pipelines",
    toolset="neural",
    schema=COMPARE_PIPELINES_SCHEMA,
    handler=_handle_compare_pipelines,
    check_fn=_check_neural_requirements,
    emoji="\U0001f4ca",
)

RESEARCH_PREPROCESSING_SCHEMA = {
    "name": "research_preprocessing",
    "description": (
        "Search academic sources and documentation for preprocessing best practices "
        "when the standard domain skills don't cover the scenario. Use when facing "
        "non-standard paradigms, unusual data characteristics, or repeated QC failures. "
        "Returns evidence-based pipeline recommendations with source citations."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Specific preprocessing question to research (e.g. 'best preprocessing for auditory attention decoding EEG')",
            },
            "modality": {
                "type": "string",
                "enum": ["eeg", "seeg", "ecog", "meg", "spike", "fnirs", "ieeg"],
                "description": "Neural data modality",
            },
            "paradigm": {
                "type": "string",
                "description": "Processing paradigm or task (e.g. 'motor_imagery', 'neurofeedback', 'TMS-EEG')",
            },
            "context": {
                "type": "object",
                "description": "Additional context: data fingerprint, failed_steps, qc_issues, dataset_name",
            },
        },
        "required": ["question"],
    },
}


def _reuse_suppression_envelope(args: dict) -> str | None:
    """Shared Reuse-Mode gate for the research tools. Returns a soft-suppressed
    JSON envelope string when the current run is in Reuse Mode, else None.

    Locates work_dir from the args (rare for research calls) or falls back to
    finalize.get_current_work_dir() (set by export/propose). Defensive: any
    failure returns None so research proceeds normally.
    """
    try:
        _wd = _resolve_work_dir_from_args(args)
        if _wd is None:
            from easybci_lib.tools.neural_processing.export.finalize import (
                get_current_work_dir,
            )
            _cur = get_current_work_dir()
            _wd = Path(_cur) if _cur else None
        if _wd is None:
            return None
        from easybci_lib.tools.neural_processing.export.layout_repair import (
            reuse_mode_guard,
        )
        _reuse = reuse_mode_guard(_wd)
        if _reuse.active:
            from easybci_agent.i18n import t
            return json.dumps({
                "success": False,
                "error_kind": "reuse_mode_suppressed",
                "suppressed": True,
                "reuse_source": _reuse.source,
                "fix_hint": t(
                    "layout_repair.hygiene.reuse_suppressed",
                    reuse_source=_reuse.source or "<unknown>",
                ),
            })
    except Exception:
        logger.exception("reuse_mode_guard failed — proceeding without suppression")
    return None


def _handle_research_preprocessing(args, **kw):
    """Search web for preprocessing best practices and synthesize evidence."""
    _suppressed = _reuse_suppression_envelope(args)
    if _suppressed is not None:
        return _suppressed

    from easybci_lib.tools.neural_processing.research.complexity_classifier import classify_complexity
    from easybci_lib.tools.neural_processing.research.query_builder import build_queries
    from easybci_lib.tools.neural_processing.research.search_cache import SearchCache
    from easybci_lib.tools.neural_processing.research.evidence_synthesizer import synthesize_evidence

    question = args["question"]
    modality = args.get("modality", "")
    paradigm = args.get("paradigm", "")
    context = args.get("context", {})
    # Stable semantic key (excludes volatile n_channels/fs); None → legacy
    # question-based keying, preserving behaviour for callers that don't set it.
    cache_key = args.get("cache_key") or None

    # Check cache first
    cache = SearchCache()
    cached = cache.get(modality, paradigm, question, cache_key=cache_key)
    if cached:
        return json.dumps({"success": True, "from_cache": True, **cached})

    # Classify complexity to determine search depth
    level = classify_complexity(
        fingerprint=context.get("fingerprint"),
        user_intent=question,
        modality=modality,
        paradigm=paradigm,
        matched_skill=context.get("matched_skill"),
        proven_match=context.get("proven_match", False),
        qc_failures=context.get("qc_failures", 0),
        failed_remedies=context.get("failed_remedies", []),
    )

    # Level 0 means no search needed
    if level == 0:
        return json.dumps({
            "success": True,
            "level": 0,
            "message": "Standard scenario — domain skills are sufficient, no web search needed.",
        })

    # Build queries
    queries = build_queries(
        level=level,
        modality=modality,
        paradigm=paradigm,
        question=question,
        context=context,
    )

    if not queries:
        return json.dumps({
            "success": False,
            "error": "Could not construct search queries for this scenario.",
        })

    # Execute searches via the web search registry
    search_results, search_errors, provider_name, discarded = _execute_research_searches(
        queries, modality=modality, paradigm=paradigm,
    )

    if not search_results:
        # Bubble each provider's real reason up so reasoning.md banner
        # and plan/web_evidence.json:reason can show "tavily: TAVILY_API_KEY
        # environment variable not set; exa: EXA_API_KEY environment variable not set"
        # instead of the generic "Web search unavailable" placeholder.
        joined_error = (
            "; ".join(search_errors)
            if search_errors
            else "Web search unavailable or returned no results. Falling back to domain skills."
        )
        return json.dumps({
            "success": False,
            "level": level,
            "error": joined_error,
            "diagnostics": search_errors,
        })

    # Synthesize evidence
    report = synthesize_evidence(
        search_results=search_results,
        modality=modality,
        paradigm=paradigm,
        question=question,
    )

    result = {
        "success": True,
        "level": level,
        "queries_executed": len(search_results),
        "provider": provider_name,
        "discarded": discarded,
        **report.to_dict(),
    }

    # Cache the result
    cache.put(modality, paradigm, question, result, cache_key=cache_key)

    return json.dumps(result, default=str)


def _sources_per_query(default: int = 8) -> int:
    """Per-query candidate count for research search, from web.research config."""
    try:
        from easybci_cli.config import load_config
        research = ((load_config() or {}).get("web") or {}).get("research") or {}
        return max(1, int(research.get("sources_per_query", default)))
    except Exception:  # noqa: BLE001
        return default


def _execute_research_searches(
    queries,
    *,
    modality: str = "",
    paradigm: str = "",
) -> tuple[list, list[str], str | None, list[dict]]:
    """Execute search queries via the web search provider registry.

    Returns ``(results, per_query_errors, provider_name, discarded)``.

    - ``results``: list of ``{"query", "purpose", "results": [...]}`` dicts for
      every query that returned at least one result that passed the relevance
      gate. Empty when every query failed or every result was filtered out.
    - ``per_query_errors``: per-provider/per-query diagnostic strings.
    - ``provider_name``: the provider(s) that answered (comma-joined), or None
      when no provider was usable.
    - ``discarded``: items dropped by :func:`relevance_filter.filter_results`,
      each carrying ``"reason"`` (``"blacklisted_domain"`` | ``"low_score"``)
      and, for low-score drops, the computed ``"score"``. ``modality`` /
      ``paradigm`` flow into the keyword-hit scorer; pass empty strings to
      fall back to whitelist/blacklist-only filtering.
    """
    if diagnose_active_provider is None or search_with_failover is None:
        logger.warning("web_search_registry not available")
        return [], ["web_search_registry not importable"], None, []

    from easybci_lib.tools.neural_processing.research.relevance_filter import (
        filter_results,
    )

    provider, errors = diagnose_active_provider("search")
    if provider is None:
        if errors:
            return [], [f"{e.provider}: {e.reason}" for e in errors], None, []
        logger.warning("No web search provider available for research_preprocessing")
        return [], ["no web search provider configured"], None, []

    results: list = []
    per_query_errors: list[str] = []
    discarded: list[dict] = []

    def _run_one_query(sq):
        """Execute + filter one query → (result_set|None, dropped, error|None, provider|None).

        Runs in a worker thread; never mutates shared state — the caller
        merges the returned pieces on the main thread. ``search_with_failover``
        moves to the next provider when one fails, so ``error`` is set only
        when every provider failed.
        """
        response = search_with_failover(sq.query, limit=_sources_per_query())
        if not response.get("success"):
            err_msg = response.get("error") or "unknown error"
            logger.debug("Search returned error for '%s': %s", sq.query, err_msg)
            return None, [], err_msg, None

        raw_items = response.get("data", {}).get("web", []) or []
        kept, dropped = filter_results(
            raw_items,
            modality=modality, paradigm=paradigm, question=sq.query,
        )
        for d in dropped:
            d.setdefault("query", sq.query)
        result_set = None
        if kept:
            result_set = {
                "query": sq.query,
                "purpose": sq.purpose,
                "results": kept,
            }
        return result_set, dropped, None, response.get("provider")

    # Queries are independent HTTP round-trips; run them concurrently. The
    # provider's search() is a stateless HTTP call (Exa/Tavily hold no shared
    # mutable state), so this is thread-safe. Ordering is irrelevant —
    # synthesize_evidence re-dedupes and re-ranks.
    from concurrent.futures import ThreadPoolExecutor

    answered: set[str] = set()
    query_list = list(queries)
    if query_list:
        with ThreadPoolExecutor(max_workers=min(6, len(query_list))) as ex:
            for result_set, dropped, error, answered_by in ex.map(_run_one_query, query_list):
                if error:
                    per_query_errors.append(error)
                if answered_by:
                    answered.add(answered_by)
                discarded.extend(dropped)
                if result_set is not None:
                    results.append(result_set)

    # Optional enrichment: fetch full page content for the top result of each
    # query via the active extract provider. This is strictly additive — the
    # EvidenceSynthesizer already handles a missing "extracted_content" field,
    # so when no extract-capable provider is configured (or extraction fails)
    # the behavior is byte-for-byte identical to snippet-only synthesis.
    _enrich_with_extracted_content(results)

    return results, per_query_errors, ", ".join(sorted(answered)) or provider.name, discarded


def _enrich_with_extracted_content(results: list) -> None:
    """Best-effort: populate each result set's "extracted_content" in place.

    Fully guarded — any absence/failure leaves the results untouched so the
    no-web and no-extract paths are unaffected. Extraction goes through
    ``extract_with_failover`` on a worker thread, so async providers work too.
    """
    if not results or extract_with_failover is None:
        return
    try:
        # Collect the single top URL per query (cap total to 2 to bound latency).
        top_urls: list[str] = []
        for result_set in results:
            web_results = result_set.get("results") or []
            if web_results:
                url = web_results[0].get("url")
                if url:
                    top_urls.append(url)
            if len(top_urls) >= 2:
                break
        if not top_urls:
            return

        # Best-effort, short-bounded: enrichment is purely additive (the
        # synthesizer handles a missing "extracted_content"), so a slow/hung
        # extract must never eat into the research budget. Bound it on a worker
        # thread; a timeout raises into the outer handler and skips silently.
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

        _enrich_budget = _research_config_seconds("search_timeout_seconds", 15.0)
        _ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enrich")
        try:
            documents = _ex.submit(extract_with_failover, top_urls).result(
                timeout=_enrich_budget if _enrich_budget > 0 else None
            )["results"]
        except _FutureTimeout:
            raise TimeoutError(f"extract enrichment exceeded {_enrich_budget:.0f}s")
        finally:
            _ex.shutdown(wait=False)
        # Map URL -> extracted text for assignment back onto the result sets.
        by_url: dict[str, str] = {}
        for doc in documents or []:
            if not isinstance(doc, dict) or doc.get("error"):
                continue
            content = doc.get("content") or doc.get("raw_content") or ""
            if doc.get("url") and content:
                by_url[doc["url"]] = content

        for result_set in results:
            web_results = result_set.get("results") or []
            if web_results:
                url = web_results[0].get("url")
                if url and url in by_url:
                    result_set["extracted_content"] = by_url[url]
    except Exception as exc:
        logger.debug("Extract enrichment skipped: %s", exc)


# research_preprocessing does NOT require numpy — it only needs web search
registry.register(
    name="research_preprocessing",
    toolset="neural",
    schema=RESEARCH_PREPROCESSING_SCHEMA,
    handler=_handle_research_preprocessing,
    check_fn=None,
    emoji="\U0001f50d",
)


# ===========================================================================
# research_parameter — single-parameter, evidence-driven recommendation
# ===========================================================================
from easybci_lib.tools.neural_processing.research.search_cache import SearchCache as _SearchCache  # noqa: E402

RESEARCH_PARAMETER_SCHEMA = {
    "name": "research_parameter",
    "description": (
        "For a single preprocessing parameter, return an evidence-backed "
        "recommendation. Consults the parameter-uncertainty registry to decide "
        "whether to web-search or use the empirical default. Always returns a "
        "ParameterEvidence object (JSON) — never raises on search failure."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operator":  {"type": "string"},
            "parameter": {"type": "string"},
            "modality":  {"type": "string",
                          "enum": ["eeg", "seeg", "ecog", "meg",
                                   "spike", "fnirs", "ieeg"]},
            "paradigm":  {"type": "string"},
            "context":   {"type": "object"},
        },
        "required": ["operator", "parameter", "modality"],
    },
}


def _handle_research_parameter(args, **kw):
    """Resolve one parameter via registry / cache / web search.

    Contract: never raises on search failure — every failure path returns a
    ParameterEvidence-backed JSON string with source=='empirical_default'
    (or 'registry_miss' for unknown operator/parameter).
    """
    _suppressed = _reuse_suppression_envelope(args)
    if _suppressed is not None:
        return _suppressed

    from easybci_lib.tools.neural_processing.research import parameter_registry as pr
    from easybci_lib.tools.neural_processing.research.parameter_evidence import (
        ParameterEvidence, Citation,
    )

    operator = args.get("operator", "")
    parameter = args.get("parameter", "")
    modality = args.get("modality", "")
    paradigm = args.get("paradigm", "")
    context = args.get("context") or {}

    registry_version = pr.registry_version_hash()

    entry = pr.lookup(operator, parameter)
    if entry is None:
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=None,
            source="registry_miss", confidence=0.0,
            registry_version=registry_version, needs_user=True,
            summary=(
                f"No registry entry for {operator}.{parameter}. "
                "Please specify this value explicitly."
            ),
        ).to_dict_json()

    if not pr.needs_research(operator, parameter, fingerprint=context.get("fingerprint")):
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
        ).to_dict_json()

    cache = _SearchCache()
    cached = cache.get_parameter(
        modality=modality, paradigm=paradigm,
        parameter=parameter, registry_version=registry_version,
    )
    if cached:
        return json.dumps(cached, default=str)

    if failover_providers is None or not failover_providers("search"):
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason="no_provider",
        ).to_dict_json()

    from easybci_lib.tools.neural_processing.research.evidence_synthesizer import synthesize_parameter

    question = pr.render_canonical_question(
        operator, parameter, modality=modality, paradigm=paradigm,
    )
    if not question:
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason="empty_question",
        ).to_dict_json()

    resp = search_with_failover(question, limit=_sources_per_query())
    if not resp.get("success"):
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason=f"search_error:{str(resp.get('error') or '')[:120]}",
        ).to_dict_json()

    web = ((resp or {}).get("data") or {}).get("web") or []
    search_results = [{"query": question, "results": web}]
    synth = synthesize_parameter(
        operator=operator, parameter=parameter,
        search_results=search_results,
        sanity_range=entry.sanity_range,
    )

    if synth is None:
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason="empty_results",
        ).to_dict_json()

    if synth.get("rejected_reason") == "out_of_range":
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason=f"out_of_range:{synth.get('raw_candidates', [])[:3]}",
            attempted_evidence=synth,
        ).to_dict_json()

    if synth.get("confidence", 0.0) < 0.3:
        d = entry.get_default(modality=modality, paradigm=paradigm)
        return ParameterEvidence(
            operator=operator, parameter=parameter, value=d.value,
            source="empirical_default", confidence=1.0,
            default_origin=d.origin, registry_version=registry_version,
            fallback_reason="low_confidence",
            attempted_evidence=synth,
        ).to_dict_json()

    citations = tuple(
        Citation(url=c.get("url", ""), title=c.get("title", ""),
                 snippet=c.get("snippet", ""))
        for c in synth.get("citations", [])
    )
    evidence = ParameterEvidence(
        operator=operator, parameter=parameter,
        value=synth["value"], source="web",
        confidence=float(synth["confidence"]),
        citations=citations,
        summary=synth.get("summary", ""),
        registry_version=registry_version,
    )
    cache.put_parameter(
        modality=modality, paradigm=paradigm,
        parameter=parameter, registry_version=registry_version,
        result=evidence.to_dict(),
    )
    return evidence.to_dict_json()


registry.register(
    name="research_parameter",
    toolset="neural",
    schema=RESEARCH_PARAMETER_SCHEMA,
    handler=_handle_research_parameter,
    check_fn=None,
    emoji="\U0001f4cf",
)

# repair_layout — LLM-facing hook into layout_repair.verify_and_repair.
# Registered without a check_fn so it's always available (no MNE / signal-lib
# imports needed to fix layout drift).
registry.register(
    name="scan_dataset_quality",
    toolset="neural",
    schema=SCAN_DATASET_QUALITY_SCHEMA,
    handler=_handle_scan_dataset_quality,
    check_fn=_check_neural_requirements,
    emoji="\U0001f9ee",
    dynamic_schema_overrides=_goal_enum_schema_override(SCAN_DATASET_QUALITY_SCHEMA),
)

registry.register(
    name="repair_layout",
    toolset="neural",
    schema=REPAIR_LAYOUT_SCHEMA,
    handler=_handle_repair_layout,
    check_fn=None,
    emoji="\U0001f527",
)
