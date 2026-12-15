"""Plan-time check of a step list against an algorithm profile.

Violations block propose / revise (envelope ``guard: algorithm_contract``);
differences from the algorithm's reference preprocessing and the warnings are
advisory and shown in the ``## Algorithm`` section. Rank is only hinted here —
the delivered rank is measured at run time (``quality/data_rank``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from easybci_lib.tools.neural_processing.output.format_policy import is_invasive
from easybci_lib.tools.neural_processing.preprocess.amplitude_units import (
    normalize_unit, to_data_units)
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
    runnable_operators, step_to_string)
from easybci_lib.tools.neural_processing.preprocess.ops.channel import nondata_reasons

_N_TIMES_TOL = 1


def _op_param(step: Any) -> Tuple[str, str]:
    op, _, param = step_to_string(step).partition(":")
    return op.strip().lower(), param.strip()


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def _channel_droppers(ops: List[Tuple[str, str]], channel_names: Optional[List[str]],
                      unpositioned: Optional[List[str]], invasive: bool) -> List[Tuple[int, str]]:
    """``(step index, cause)`` of steps that remove a per-file number of channels.

    ``drop_bads`` always does. ``interpolate_bads`` drops bad channels it cannot
    interpolate: every contact of an invasive recording, and channels without a
    sensor position unless ``set_montage`` runs before it. ``unpositioned=None``
    (not measured) is not counted — the delivery-time shape check catches it.
    """
    data = set(channel_names or [])
    if channel_names:
        data = {c for c, r in zip(channel_names, nondata_reasons(channel_names, None, "data_only"))
                if r is None}
    no_pos = [c for c in unpositioned or [] if not data or c in data]
    montage = [i for i, (op, _) in enumerate(ops) if op == "set_montage"]
    out = []
    for i, (op, _) in enumerate(ops):
        if op == "drop_bads":
            out.append((i, "drop_bads"))
        elif op == "interpolate_bads" and invasive:
            out.append((i, "interpolate_bads_invasive"))
        elif op == "interpolate_bads" and no_pos and not any(m < i for m in montage):
            out.append((i, "interpolate_bads_no_position"))
    return out


def predict_output(steps: Sequence[Any], *, sfreq_in: Any, channel_names: Optional[List[str]],
                   n_channels_in: Any, epoch_window: Any,
                   unpositioned_channels: Optional[List[str]] = None,
                   invasive: bool = False) -> Dict[str, Any]:
    """Sampling rate, channel count and epoch length the pipeline will deliver."""
    ops = [_op_param(s) for s in steps or []]
    sfreq = float(sfreq_in) if sfreq_in else None
    unreachable = None
    for op, p in ops:
        if op != "resample" or not p or p.lower() == "auto":
            continue
        try:
            target = float(p.split(",")[0])
        except ValueError:
            continue
        if sfreq is None or target < sfreq:
            sfreq = target
        elif target > sfreq:
            unreachable = target
    eq = [i for i, (op, _) in enumerate(ops) if op == "equalize_channels"]
    drops = [(i, cause) for i, cause in _channel_droppers(ops, channel_names, unpositioned_channels,
                                                           invasive)
             if not eq or i > eq[-1]]
    nondata = [p for op, p in ops if op == "drop_nondata_channels"]
    if eq:
        n_ch, basis = len([c for c in ops[eq[-1]][1].split(",") if c.strip()]), "equalize_channels"
    elif channel_names and nondata:
        reasons = nondata_reasons(channel_names, None, nondata[0] or "data_only")
        n_ch, basis = sum(1 for r in reasons if r is None), "data_channels"
    elif channel_names:
        n_ch, basis = len(channel_names), "input"
    else:
        n_ch, basis = (int(n_channels_in) if n_channels_in else None), "input"
    n_times = None
    if epoch_window and sfreq:
        n_times = int(round((float(epoch_window[1]) - float(epoch_window[0])) * sfreq))
    return {"sfreq_hz": sfreq, "sfreq_unreachable": unreachable, "n_channels": n_ch,
            "channels_basis": basis, "channels_vary": bool(drops),
            "channels_vary_causes": sorted({cause for _, cause in drops}), "n_times": n_times}


def _item(code: str, message: str, substitutes: Optional[List[str]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"code": code, "message": message}
    if substitutes is not None:
        out["substitutes"] = substitutes
    return out


def _norm_param(p: str) -> Tuple:
    parts = []
    for x in p.split(","):
        x = x.strip()
        try:
            parts.append(float(x))
        except ValueError:
            parts.append(x.lower())
    return tuple(parts)


def _differences(steps: Sequence[Any], profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    planned: Dict[str, str] = {}
    for op, p in (_op_param(s) for s in steps or []):
        planned.setdefault(op, p)
    runnable = set(runnable_operators())
    out = []
    for ref in profile.get("reference_preprocessing") or []:
        op, p = _op_param(ref.get("step"))
        item: Dict[str, Any] = {"reference": step_to_string(ref.get("step"))}
        if op not in planned:
            item.update(kind="missing", runnable=op in runnable)
        elif _norm_param(planned[op]) != _norm_param(p):
            item.update(kind="param", planned=f"{op}:{planned[op]}" if planned[op] else op)
        else:
            continue
        item.update(citation=ref.get("citation"), confidence=ref.get("confidence"))
        out.append(item)
    return out


_VARY_CAUSES = {
    "drop_bads": ("drop_bads removes a different number of channels per file",
                  ["detect_bads:auto", "interpolate_bads"]),
    "interpolate_bads_no_position": (
        "interpolate_bads cannot interpolate a bad channel without a sensor position and drops "
        "it instead — this recording has data channels without positions",
        ["set_montage:auto (before interpolate_bads)",
         "or, when the model is trained on this data: equalize_channels:<channels every file "
         "keeps> after interpolate_bads, and define_decoder with that n_channels"]),
    "interpolate_bads_invasive": (
        "interpolate_bads drops bad contacts of invasive recordings instead of interpolating them",
        ["equalize_channels:<channels every file keeps> (after interpolate_bads)"]),
}


def _channel_count_varies(causes: List[str], want_ch: Any) -> Dict[str, Any]:
    reasons = "; ".join(_VARY_CAUSES[c][0] for c in causes)
    subs = [s for c in causes for s in _VARY_CAUSES[c][1]]
    if "drop_bads" in causes and "interpolate_bads_no_position" in causes:
        subs = ["detect_bads:auto", "set_montage:auto", "interpolate_bads"]
    out = _item("channel_count_varies", f"{reasons}; the model needs exactly {want_ch} channels",
                list(dict.fromkeys(subs)))
    out["causes"] = causes
    return out


def _unit_warning(want: Any, data_unit: Any) -> Optional[Dict[str, Any]]:
    if not want:
        return None
    src = normalize_unit(data_unit)
    if src is None:
        return _item("data_unit_unknown", f"the recording's signal unit is unknown, so AI_ready cannot be "
                     f"converted to the model's {want}; read the dataset documentation or ask the user, "
                     "then pass dataset_understanding.data_unit")
    if to_data_units(1.0, src, want)[1] == "unit_mismatch":
        return _item("data_unit_mismatch", f"the recording is in {data_unit} but the model expects {want}")
    return None


def _deep_shape(c: Dict[str, Any], pred: Dict[str, Any], sfreq_in: Any,
                violations: List[dict], warnings: List[dict]) -> None:
    want_fs, want_ch, want_t = c.get("sfreq_hz"), c.get("n_channels"), c.get("n_times")
    if want_fs:
        if pred["sfreq_unreachable"] or (sfreq_in and want_fs > float(sfreq_in) + 1e-6):
            violations.append(_item("sfreq_unreachable", f"the model expects {_num(want_fs)} Hz but the "
                                    f"recording is {sfreq_in} Hz; resample never upsamples", []))
        elif pred["sfreq_hz"] is not None and abs(pred["sfreq_hz"] - want_fs) > 1e-6:
            violations.append(_item("sfreq_mismatch", f"the pipeline delivers {_num(pred['sfreq_hz'])} Hz, "
                                    f"the model expects {_num(want_fs)} Hz", [f"resample:{_num(want_fs)}"]))
    if want_ch:
        if pred["channels_vary"]:
            violations.append(_channel_count_varies(pred["channels_vary_causes"], want_ch))
        elif pred["n_channels"] is not None and pred["n_channels"] != want_ch:
            violations.append(_item("n_channels_mismatch", f"the pipeline delivers {pred['n_channels']} "
                                    f"channels ({pred['channels_basis']}), the model expects {want_ch}",
                                    [f"equalize_channels:<{want_ch} channel names>"]))
    if want_t:
        if pred["n_times"] is None:
            warnings.append(_item("n_times_unverified", "the epoch window or sampling rate is resolved "
                                  "at run time, so the model input length cannot be checked now"))
        elif abs(pred["n_times"] - want_t) > _N_TIMES_TOL:
            secs = want_t / pred["sfreq_hz"]
            violations.append(_item("n_times_mismatch", f"the epoch window gives {pred['n_times']} samples, "
                                    f"the model expects {want_t}", [f"epoch_window length {secs:g} s"]))


def declared_data_unit(work_dir: Any) -> Optional[str]:
    """Unit the dataset documentation states (``plan/dataset_understanding.json``), normalised."""
    try:
        du = json.loads((Path(work_dir) / "plan" / "dataset_understanding.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = du.get("data_unit") if isinstance(du, dict) else None
    return normalize_unit(raw) if raw else None


def contract_inputs(report: Optional[Dict[str, Any]], *, modality: Optional[str],
                    declared_unit: Optional[str]) -> Dict[str, Any]:
    """``check_contract`` keyword arguments read from an inspection report."""
    report = report or {}
    fp = report.get("fingerprint") or {}
    names = [c["name"] for c in report.get("channel_stats") or [] if isinstance(c, dict) and c.get("name")]
    return {"sfreq_in": fp.get("sampling_freq_hz"), "channel_names": names or None,
            "n_channels_in": fp.get("n_channels"), "modality": modality,
            "unpositioned_channels": fp.get("unpositioned_channels"),
            "invasive": bool(is_invasive(modality)), "data_unit": declared_unit or fp.get("data_unit")}


def check_contract(steps: Sequence[Any], profile: Dict[str, Any], *, sfreq_in: Any = None,
                   channel_names: Optional[List[str]] = None, n_channels_in: Any = None,
                   epoch_window: Any = None, analysis_goal: Optional[str] = None,
                   modality: Optional[str] = None,
                   unpositioned_channels: Optional[List[str]] = None, invasive: bool = False,
                   data_unit: Any = None) -> Dict[str, Any]:
    """``algorithm_contract`` block: violations / differences / warnings / predicted.

    ``unpositioned_channels`` / ``invasive`` predict whether interpolate_bads
    drops channels; ``data_unit`` is the recording's unit (declared or loaded).
    """
    c = {f: (e or {}).get("value") for f, e in (profile.get("input_contract") or {}).items()}
    pred = predict_output(steps, sfreq_in=sfreq_in, channel_names=channel_names,
                          n_channels_in=n_channels_in, epoch_window=epoch_window,
                          unpositioned_channels=unpositioned_channels, invasive=invasive)
    violations: List[dict] = []
    warnings: List[dict] = []
    mods = profile.get("compatible_modalities") or []
    if modality and mods and str(modality).lower() not in mods:
        violations.append(_item("modality_incompatible", f"{profile.get('name')} works on "
                                f"{', '.join(mods)}, not {modality}", []))
    if c.get("causal") is True and analysis_goal != "online_inference":
        violations.append(_item("causal_requires_online_goal", "the decoder runs online, so the "
                                "preprocessing must be causal", ["analysis_goal=online_inference"]))
    if profile.get("kind") == "deep":
        _deep_shape(c, pred, sfreq_in, violations, warnings)
    unit_warn = _unit_warning(c.get("unit"), data_unit)
    if unit_warn:
        warnings.append(unit_warn)
    for field in profile.get("must_ask_fields") or []:
        warnings.append(_item("field_unknown", f"{field} is unknown — ask the user"))
    if c.get("requires_full_rank") is True:
        warnings.append(_item("rank_reduced_possible", "the decoder needs full-rank data; re-referencing "
                              "or ICA lower the rank — pass AI_ready `rank` to the decoder"))
    goals = profile.get("compatible_goals") or []
    if analysis_goal and goals and analysis_goal not in goals:
        warnings.append(_item("goal_incompatible", f"analysis_goal {analysis_goal} is not one of "
                              f"{', '.join(goals)} for {profile.get('name')}"))
    return {"algorithm": profile.get("name"), "kind": profile.get("kind"),
            "violations": violations, "differences": _differences(steps, profile),
            "warnings": warnings, "predicted": pred, "must_present": True}


def contract_envelope(block: Dict[str, Any], *, tool: str) -> Dict[str, Any]:
    """Structured rejection of a plan that violates the algorithm's input contract."""
    codes = ", ".join(v["code"] for v in block.get("violations") or [])
    return {
        "success": False,
        "guard": "algorithm_contract",
        "error": f"{tool}: the pipeline does not satisfy the input contract of "
                 f"{block.get('algorithm')}: {codes}",
        "algorithm_contract": block,
        "fix_hint": (f"Fix each violation with its substitutes (or change analysis_goal when it says "
                     f"so), call {tool} again and tell the user what changed and why. If the "
                     "algorithm profile itself is wrong, call define_decoder again with corrected "
                     "contract_fields."),
    }
