"""Decoder-guided search — the preprocessing that serves a frozen decoder best.

optimize_pipeline_for_decoder: estimate → (user confirms) → baseline +
single-factor ablation; evaluate_candidates: LLM combinations of ablation
values; finalize_search: top-k recheck, adoption, the report. Every candidate
trains on the frozen training trials and is scored on the frozen test trials.
Each call works at most ``decoder_search.slice_seconds`` and resumes on the
next call.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict

from easybci_lib.tools.neural_processing.decoder.search.config import settings
from easybci_lib.tools.neural_processing.decoder.search.context import SearchError
from easybci_lib.tools.neural_processing.progress.context import end_stage_if_active, start_stage_if_active
from easybci_lib.tools.neural_processing.return_budget import cap_return
from easybci_lib.tools.registry import registry

DEFAULT_BUDGET = 30

_FIX_HINTS = {
    "not_confirmed": "Confirm the preprocessing plan first; the confirmed plan is the baseline of the search.",
    "ai_ready_required": "Call define_decoder before planning so the plan serves the decoder and produces AI_ready.",
    "no_decoder": "Call define_decoder before planning; the search needs the decoder's profile.",
    "epoch_window_required": "Set the window with revise_proposal(epoch_window=[tmin, tmax]) from the plan's "
                             "epoch_window_decision, then call again.",
    "no_routing": "Inspect the data first (deep_inspect or scan_dataset_quality).",
    "modality_unknown": "Set the modality in the plan (revise_proposal with the proposal's modality field, "
                        "from deep_inspect), then call again.",
    "no_trial_events": "The search scores trials; these recordings have no trial events. Tell the user.",
    "scenario_infeasible": "The validation scenario does not fit the dataset; re-run define_decoder with a "
                           "feasible validation_scenario after asking the user.",
    "no_recipe": "Build a recipe from the blocks listed in `blocks` (e.g. ['csp:n=4', 'lda']), show it to the "
                 "user, and pass recipe=[...].",
    "recipe_invalid": "Fix the recipe: blocks from `blocks`, one estimator at the end, matching the task.",
    "adapter_not_applicable": "Drop adapter; classical decoders run from their recipe.",
    "adapter_missing": "Write the adapter under middle_process/search/, show it to the user, and pass its path.",
    "deep_needs_train_eval": "Ask the user for the train and eval scripts; re-run define_decoder with "
                             "train_script and eval_script.",
    "deep_interface_mismatch": "The one-epoch smoke run on a few training trials failed (see role, command, "
                               "stderr_tail): the scripts do not follow the standard interface in "
                               "decoder/runtime/interface.md. Write an adapter.py under middle_process/search/ "
                               "that only converts arguments and data formats, show it to the user, and pass "
                               "adapter=<path>; or ask the user to fix the scripts.",
    "trial_labels_required": "Every event label is scored as a class and the class structure looks wrong "
                             "(see classes). Read the dataset documentation for what each event code means, then "
                             "call revise_proposal(work_dir, steps=<current steps>, revision_reason, "
                             "trial_labels={event: class}) listing only the trial events; if the documentation "
                             "does not say, ask the user. Then call optimize_pipeline_for_decoder again.",
    "deps_unavailable": "Ask the user to install the optional dependency with the command in `install`.",
    "baseline_failed": "Show the user the traceback (or failed_inputs: the files the confirmed pipeline fails "
                       "on): the confirmed pipeline or the decoder fails on this data. Fix the plan with "
                       "revise_proposal, or the scripts with the user.",
    "bad_setting": "Use mode fast|full, a budget of at least 2 and sessions_per_subject >= 0.",
    "estimate_first": "Call optimize_pipeline_for_decoder(work_dir) without confirm to get the estimate.",
    "search_frozen": "Settings are frozen once the user confirmed them. Pass restart=true only if the user "
                     "asks to start over.",
    "search_not_confirmed": "Show the estimate to the user; after they agree call again with confirm=true.",
    "ablation_not_done": "Call optimize_pipeline_for_decoder(work_dir) until it returns ablation_done.",
    "frozen_file_changed": "A decoder file changed after it was approved; tell the user. The search cannot "
                           "continue with changed files — re-run define_decoder and start over.",
    "eval_set_changed": "The frozen scoring set was modified; tell the user. Start over with restart=true.",
    "eval_set_missing": "Call optimize_pipeline_for_decoder(work_dir) to build the scoring set.",
    "search_disabled": "The user confirmed the plan without a search. Continue with generate_code; search only "
                       "if the user asks (then call with manual=true).",
}


def _next_action(out: Dict[str, Any], work_dir: str) -> Dict[str, Any]:
    status, nxt, s = out["status"], out["next"], out["summary"]
    if status == "awaiting_confirmation":
        return {"next_tool": "optimize_pipeline_for_decoder", "must_present": True, "hint":
                "Show the user the split (search_summary.split, with warnings), the data the search runs on "
                "(search_summary.data: sessions used of the total — scores cover only these), the searched "
                "dimensions and values, the skipped dimensions with reasons, and the estimate — including "
                "estimate.signal_warning and estimate.torch_warning if present. Ask for mode (fast: seed 42; "
                "full: the best candidates rerun with several seeds, ranked by the mean) and budget. Only after "
                "the user agrees call "
                f"optimize_pipeline_for_decoder(work_dir='{work_dir}', confirm=true[, mode, budget])."}
    if status == "in_progress":
        est = s.get("estimate") or {}
        pre = est.get("preprocess_seconds_per_candidate")
        lead = f"The baseline took {pre} s per candidate. " if pre else ""
        return {"next_tool": nxt, "must_present": False, "hint":
                f"{lead}Not finished ({s.get('phase')}): call {nxt}(work_dir='{work_dir}') again. "
                "Tell the user the progress in one line; do not ask anything."}
    if status in ("ablation_done", "round_done") and nxt == "evaluate_candidates":
        return {"next_tool": "evaluate_candidates", "must_present": True, "hint":
                "Show the table (score, delta_vs_baseline, improved). Propose combinations ONLY of values "
                "marked improved; each candidate is {dimension: value}. Call "
                f"evaluate_candidates(work_dir='{work_dir}', candidates=[...]); if nothing is worth combining "
                "call finalize_search."}
    if status in ("ablation_done", "round_done"):
        return {"next_tool": "finalize_search", "must_present": True, "hint":
                "Stop: the budget is used or no value scored above the baseline. Show the "
                f"table, then call finalize_search(work_dir='{work_dir}')."}
    if status == "finalized":
        adopted = s.get("adopted")
        best = s.get("best") or {}
        what = (f"adopted {best.get('label')}" if adopted else
                f"kept the confirmed plan ({s.get('adopt_error') or 'no candidate scored above it on the test trials'})")
        warn = (" signal.no_signal is set: say the decoder found no signal, so the candidates were compared on "
                "noise." if (s.get("signal") or {}).get("no_signal") else "")
        return {"next_tool": "generate_code", "must_present": True, "hint":
                f"The search {what}. Show the report (test score of the baseline and the delivered pipeline, the "
                f"gain, the split, red-line audit).{warn} Do not ask whether to adopt — that is done. Then call "
                f"generate_code(work_dir='{work_dir}')."}
    return {"next_tool": "generate_code", "must_present": True, "hint":
            "Show the report, then continue with generate_code."}


def _ok(out: Dict[str, Any], work_dir: str) -> str:
    summary = out["summary"]
    if isinstance(summary, dict):
        summary.setdefault("status", out["status"])          # the report carries no status of its own
    return cap_return({"success": True, "search_summary": summary,
                       "next_action": _next_action(out, work_dir)})


def _error(exc: SearchError) -> str:
    return json.dumps({"success": False, "error": str(exc), "code": exc.code,
                       "fix_hint": _FIX_HINTS.get(exc.code, ""), **exc.details}, ensure_ascii=False, default=str)


def _engine():
    # Lazy import keeps heavy ML deps (sklearn/scipy/pandas) out of CLI startup.
    from easybci_lib.tools.neural_processing.decoder.search.engine import Deadline, Search
    return Deadline, Search


def _deadline():
    Deadline, _ = _engine()
    return Deadline(float(settings().get("slice_seconds") or 1500))


def _changed(s: Any, args: Dict[str, Any]) -> bool:
    cfg = s.cfg
    if cfg is None:
        return False
    if "dimensions" in args and sorted(args["dimensions"] or []) != sorted(cfg.dimensions):
        return True
    if args.get("sessions_per_subject") is not None and int(args["sessions_per_subject"]) != cfg.sessions_per_subject:
        return True
    if args.get("recipe") and list(args["recipe"]) != list(cfg.recipe or []):
        return True
    if args.get("adapter"):
        return not cfg.adapter or str(Path(args["adapter"]).resolve()) != cfg.adapter["path"]
    return False


def _run(fn: Callable[[], str]) -> str:
    start_stage_if_active("train", with_daemon=True, operator="decoder_search")
    try:
        return fn()
    except SearchError as exc:
        return _error(exc)
    finally:
        end_stage_if_active(with_daemon=True)


def _handle_optimize(args: Dict[str, Any], **_kw: Any) -> str:
    wd = str(args.get("work_dir") or "")

    def go() -> str:
        _, Search = _engine()
        s = Search(wd)
        if args.get("restart"):
            s.restart()
        if s.frozen_settings() and not args.get("restart") and not args.get("manual"):
            return _ok(s.autopilot_step(_deadline(), recipe=args.get("recipe"), adapter=args.get("adapter")), wd)
        cfg = s.cfg
        if cfg is None or not cfg.confirmed:
            if cfg is None or not args.get("confirm") or _changed(s, args):
                return _ok(s.estimate(
                    mode=args.get("mode") or (cfg.mode if cfg else "fast"),
                    budget=int(args.get("budget") or (cfg.budget if cfg else DEFAULT_BUDGET)),
                    dimensions=args["dimensions"] if "dimensions" in args else (cfg.dimensions if cfg else []),
                    recipe=args.get("recipe") or (cfg.recipe if cfg else None),
                    adapter=args.get("adapter") or ((cfg.adapter or {}).get("path") if cfg else None),
                    deadline=_deadline(), sessions=args.get("sessions_per_subject",
                                                            cfg.sessions_per_subject if cfg else None)), wd)
            s.confirm(mode=args.get("mode"), budget=args.get("budget"))
        else:
            if _changed(s, args):
                raise SearchError("search_frozen",
                                  "dimensions, sessions, recipe and adapter are frozen once confirmed")
            if args.get("budget") or args.get("mode"):
                s.confirm(mode=args.get("mode"), budget=args.get("budget"))
        return _ok(s.run(_deadline()), wd)
    return _run(go)


def _handle_evaluate(args: Dict[str, Any], **_kw: Any) -> str:
    wd = str(args.get("work_dir") or "")
    _, Search = _engine()
    return _run(lambda: _ok(Search(wd).combine(args.get("candidates"), _deadline()), wd))


def _handle_finalize(args: Dict[str, Any], **_kw: Any) -> str:
    wd = str(args.get("work_dir") or "")
    _, Search = _engine()
    return _run(lambda: _ok(Search(wd).finalize(_deadline()), wd))


_WD = {"type": "string", "description": "Absolute path of the work dir whose proposal is confirmed"}

OPTIMIZE_SCHEMA = {
    "name": "optimize_pipeline_for_decoder",
    "description": (
        "Find the preprocessing that serves the user's decoder best. The decoder (from define_decoder) is "
        "frozen; candidate pipelines vary one decision at a time around the confirmed plan, then the engine "
        "combines the changes that helped, rechecks the best and adopts the winner itself: every candidate "
        "trains on the earlier trials and is scored on the latest ones (the test split), the highest test "
        "score above the baseline's wins. It uses the search settings the user confirmed with the plan: call "
        "optimize_pipeline_for_decoder(work_dir) and repeat while it returns in_progress. Never train or score "
        "a decoder yourself."),
    "parameters": {"type": "object", "properties": {
        "work_dir": _WD,
        "mode": {"type": "string", "enum": ["fast", "full"],
                 "description": "fast: seed 42 only; full: the best candidates rerun with several seeds, ranked by the mean (default for deep decoders)"},
        "budget": {"type": "integer", "minimum": 2,
                   "description": "Maximum candidate pipelines evaluated; the baseline counts as one"},
        "dimensions": {"type": "array", "items": {"type": "string"},
                       "description": "Restrict the search to these dimensions — names from the estimate's "
                                      "search_summary.space.dimensions (default: all that apply)"},
        "sessions_per_subject": {"type": "integer", "minimum": 0,
                                 "description": "Sessions of each subject the search runs on (default "
                                                "decoder_search.sessions_per_subject, 2); 0 = every session"},
        "recipe": {"type": "array", "items": {"type": "string"},
                   "description": "Classical decoder without a built-in recipe: ordered blocks, "
                                  "e.g. ['csp:n=4', 'lda']"},
        "adapter": {"type": "string",
                    "description": "Deep decoder whose scripts do not follow the standard interface: path of "
                                   "the adapter.py you wrote under middle_process/search/ and the user approved"},
        "confirm": {"type": "boolean", "description": "true only after the user agreed to the estimate"},
        "restart": {"type": "boolean", "description": "Archive this search and start a new one (user request only)"},
        "manual": {"type": "boolean", "description": "Use the two-step estimate / confirm flow instead of the "
                                                     "settings frozen at confirmation (only when the user asks)"},
    }, "required": ["work_dir"]},
}

EVALUATE_SCHEMA = {
    "name": "evaluate_candidates",
    "description": (
        "Evaluate combinations of ablation values. Each candidate is an object {dimension: value} using "
        "values from the ablation table — combine only values marked improved. Unlisted "
        "dimensions keep the baseline. Repeat the call while it returns in_progress."),
    "parameters": {"type": "object", "properties": {
        "work_dir": _WD,
        "candidates": {"type": "array", "items": {"type": "object", "additionalProperties": {"type": "string"}}},
    }, "required": ["work_dir", "candidates"]},
}

FINALIZE_SCHEMA = {
    "name": "finalize_search",
    "description": (
        "Recheck the best candidates with every seed, pick the highest mean test score (adopted when it is "
        "above the baseline's; a tie keeps the baseline) and write plan/search_report.json. "
        "Repeat while it returns in_progress."),
    "parameters": {"type": "object", "properties": {"work_dir": _WD}, "required": ["work_dir"]},
}

registry.register(name="optimize_pipeline_for_decoder", toolset="neural", schema=OPTIMIZE_SCHEMA,
                  handler=_handle_optimize, emoji="\U0001f50e")
registry.register(name="evaluate_candidates", toolset="neural", schema=EVALUATE_SCHEMA,
                  handler=_handle_evaluate, emoji="\U0001f9ea")
registry.register(name="finalize_search", toolset="neural", schema=FINALIZE_SCHEMA,
                  handler=_handle_finalize, emoji="\U0001f3c1")
