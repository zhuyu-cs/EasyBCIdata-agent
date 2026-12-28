"""define_decoder — record the decoder the preprocessed data is fed to.

Builds the algorithm profile (``neural_processing/decoder/profile.py``),
decides the validation scenario and stages both in ``middle_process/``. The
plan tools read the staged profile, enforce its input contract and make
AI_ready a required deliverable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from easybci_agent.source_data_guard import register_readable_docs, register_source_path
from easybci_lib.tools import neural_tools as _nt
from easybci_lib.tools.neural_processing.decoder.catalog import find_entry, norm_name
from easybci_lib.tools.neural_processing.decoder.profile import (
    FILE_ROLES, ProfileError, build_profile, load_profile, stage_profile, summarize)
from easybci_lib.tools.neural_processing.decoder.schema import CONTRACT_FIELDS, KINDS, TASKS
from easybci_lib.tools.neural_processing.decoder.validation_scenario import (
    SCENARIOS, count_units, decide_validation_scenario)
from easybci_lib.tools.neural_processing.return_budget import cap_return
from easybci_lib.tools.registry import registry

RESEARCH_FILE = "algorithm_research.json"

_FIX_HINTS = {
    "kind_required": "Tell from the name whether it is a classical decoder (no code needed) or a "
                     "deep-learning model (the user must provide its model file); pass kind.",
    "deep_requires_model_file": "Ask the user for the model file (and, for later optimization, "
                                "the train and eval scripts); pass model_file=<path>.",
    "classical_takes_no_code": "Drop model_file / train_script / eval_script — EasyBCI implements "
                               "classical decoders itself.",
    "file_missing": "Check the path with the user; files must exist on this machine.",
    "bad_task": "task is classification or regression.",
}

DEFINE_DECODER_SCHEMA = {
    "name": "define_decoder",
    "description": (
        "Record the decoding algorithm the preprocessed data will be fed to. Call it BEFORE "
        "plan_pipeline whenever the user names a decoder (EEGNet, CSP+LDA, Riemannian, xDAWN, "
        "Kalman …) or gives a model file. Classical decoders need only the name; deep-learning "
        "decoders need the user's model file. Builds the algorithm profile (input contract + "
        "reference preprocessing) from the built-in catalog, the model file you read, or web "
        "research, and decides the validation scenario. Once a profile exists the plan must "
        "satisfy its input contract and AI_ready output is always produced. Call again with "
        "contract_fields to fill what the first call reports as unknown."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "work_dir": {"type": "string", "description": "Absolute path to the {subject}_preprocess_work_dir/"},
            "name": {"type": "string", "description": "Algorithm name as the user said it."},
            "kind": {"type": "string", "enum": list(KINDS),
                     "description": "Needed only when the name is not in the built-in catalog."},
            "task": {"type": "string", "enum": list(TASKS)},
            "model_file": {"type": "string", "description": "Deep models: the user's model definition file."},
            "train_script": {"type": "string", "description": "Deep models: the user's training script (optional now)."},
            "eval_script": {"type": "string", "description": "Deep models: the user's evaluation script (optional now)."},
            "contract_fields": {
                "type": "object",
                "description": ("Input-contract fields you established: {field: {value, source, citation?, "
                                "confidence?}}; field in " + ", ".join(CONTRACT_FIELDS) + "; source = user "
                                "(the user said it) | model_file (read from the model code) | web_research "
                                "(citation = a url from the research citations)."),
                "additionalProperties": {"type": "object"},
            },
            "reference_preprocessing": {
                "type": "array",
                "description": "Original-paper preprocessing steps from research: [{step, citation}] "
                               "with step in EasyBCI form (e.g. 'bandpass:4,40') and citation a research url.",
                "items": {"type": "object"},
            },
            "validation_scenario": {"type": "string", "enum": list(SCENARIOS),
                                    "description": "How the decoder is validated, when the user said it "
                                                   "(else the dataset structure decides and the plan asks)."},
            "validation_scenario_quote": {"type": "string",
                                          "description": "The user's own words that state validation_scenario. "
                                                         "Without them the scenario is recorded as your choice "
                                                         "and the plan asks the user to confirm it."},
            "modality": {"type": "string", "description": "eeg / meg / ecog / seeg / spike …"},
        },
        "required": ["work_dir", "name"],
    },
}


def _research_algorithm(name: str, modality: str, work_dir: Path) -> Dict[str, Any]:
    """Web research on the algorithm's input preprocessing; full payload saved to middle_process/."""
    available, reason = _nt._research_preprocessing_available()
    if not available:
        return {"status": "unavailable", "reason": reason}
    raw = _nt._call_research_preprocessing({
        "question": (f"{name} decoder: preprocessing of its input in the original paper — sampling "
                     "rate, band-pass, epoch window length, number of channels, normalization, "
                     "signal unit"),
        # The algorithm name is the paradigm so template queries (used when
        # the LLM query planner is unavailable) still search for it.
        "modality": modality or "", "paradigm": name,
        "cache_key": f"decoder={norm_name(name)}",
        "context": {"analysis_goal": "classification"},
    })
    citations = [{"url": c["url"], "title": c.get("title") or ""}
                 for c in (raw or {}).get("citations") or []
                 if isinstance(c, dict) and isinstance(c.get("url"), str)]
    if not (raw or {}).get("success") or not citations:
        return {"status": "unavailable",
                "reason": str((raw or {}).get("error") or (raw or {}).get("reason") or "no sources found")}
    (work_dir / "middle_process" / RESEARCH_FILE).write_text(
        json.dumps(raw, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return {"status": "ok", "citations": citations,
            "recommendations": list(raw.get("recommendations") or [])[:10],
            "parameters_extracted": raw.get("parameters_extracted") or {}}


def _next_action(profile: Dict[str, Any]) -> Dict[str, Any]:
    research = profile.get("research") or {}
    rejected = profile.get("rejected_fields") or []
    note = (" Rejected inputs (see algorithm_profile.rejected_fields) were not used — fix them."
            if rejected else "")
    if profile.get("must_ask_fields"):
        return {"next_tool": "define_decoder", "must_present": True,
                "hint": ("Read the model file (read_file) for the input shape and pass n_channels / "
                         "n_times / sfreq_hz as contract_fields with source=model_file; ask the user "
                         "for whatever the code does not state (signal unit, sampling rate) and pass "
                         "it with source=user. Then call define_decoder again." + note)}
    if profile.get("source") == "web_research" and research.get("status") == "ok" and \
            not profile.get("input_contract"):
        return {"next_tool": "define_decoder",
                "hint": ("Fill contract_fields and reference_preprocessing from research.citations "
                         "(source=web_research, citation=<one of those urls>); leave out what the "
                         "sources do not state. Then call define_decoder again." + note)}
    if profile.get("source") == "web_research" and research.get("status") != "ok" and \
            not profile.get("input_contract"):
        return {"next_tool": "clarify", "must_present": True,
                "hint": ("Web research is unavailable: ask the user for the decoder's input "
                         "requirements (band, sampling rate, channels, epoch length, unit) and pass "
                         "them as contract_fields with source=user." + note)}
    return {"next_tool": "plan_pipeline", "must_present": True,
            "hint": ("Show the user the algorithm profile and the validation scenario (ask them to "
                     "confirm it when validation_scenario.must_present). Then plan: the plan returns "
                     "algorithm_contract and always produces AI_ready." + note)}


def _handle_define_decoder(args: Dict[str, Any], **_kw: Any) -> str:
    work_dir, name = args.get("work_dir"), str(args.get("name") or "").strip()
    if not work_dir or not name:
        return json.dumps({"success": False, "error": "work_dir and name are required"})
    rej = _nt._reject_if_already_confirmed(work_dir, "define_decoder")
    if rej is not None:
        return json.dumps(rej)
    wd = Path(work_dir)
    (wd / "middle_process").mkdir(parents=True, exist_ok=True)
    entry = find_entry(name)
    files = {r: str(args[r]) for r in FILE_ROLES if args.get(r)}
    # The user's decoder code: never edited (also frozen by sha256), but the agent
    # reads it for the input shape and interface. Its folder is not a dataset.
    for p in files.values():
        if Path(p).is_file():
            register_source_path(p, protect_parent=False)
    register_readable_docs([p for p in files.values() if Path(p).is_file()])
    prior: Optional[Dict[str, Any]] = load_profile(wd)
    research = None
    if entry is None:
        if prior and norm_name(prior.get("name")) == norm_name(name) and prior.get("research"):
            research = prior["research"]
        else:
            research = _research_algorithm(name, str(args.get("modality") or ""), wd)
    try:
        profile = build_profile(name=name, kind=args.get("kind"), task=args.get("task"),
                                catalog_entry=entry, files=files,
                                llm_fields=args.get("contract_fields"),
                                llm_reference=args.get("reference_preprocessing"), research=research)
    except ProfileError as exc:
        return json.dumps({"success": False, "error": str(exc), "code": exc.code,
                           "fix_hint": _FIX_HINTS.get(exc.code, "")})
    n_sub, n_ses = count_units(wd)
    profile["validation_scenario"] = decide_validation_scenario(
        args.get("validation_scenario"), n_subjects=n_sub, n_sessions=n_ses,
        user_quote=args.get("validation_scenario_quote"))
    staged = stage_profile(wd, profile)
    result: Dict[str, Any] = {
        "success": True,
        "staged_path": str(staged),
        "algorithm_profile": summarize(profile),
        "validation_scenario": profile["validation_scenario"],
        "next_action": _next_action(profile),
    }
    if research is not None:
        result["research"] = research
    return cap_return(result)


registry.register(
    name="define_decoder",
    toolset="neural",
    schema=DEFINE_DECODER_SCHEMA,
    handler=_handle_define_decoder,
    emoji="\U0001f9e0",
)
