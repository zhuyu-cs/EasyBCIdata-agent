"""Default settings of decoder-guided search, shown with the proposal.

The user confirms them together with the plan (or changes mode / budget /
dimensions in the same reply); ``mark_proposal_confirmed`` freezes the merged
settings in the confirm marker and the search runs without asking again.
Dimensions come from ``space.build_space`` — the same rules the search uses.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from easybci_lib.tools.neural_processing.decoder.runtime import deep
from easybci_lib.tools.neural_processing.decoder.search.config import MODES, sessions_per_subject, settings
from easybci_lib.tools.neural_processing.decoder.search.context import SearchContext
from easybci_lib.tools.neural_processing.decoder.search.space import build_space, matches
from easybci_lib.tools.neural_processing.decoder.search.subset import pick_sessions
from easybci_lib.tools.neural_processing.preprocess.epoch_window_policy import trial_events_present
from easybci_lib.tools.neural_processing.quality.trial_reject import normalize_epoch_window

__all__ = ["preview", "merge_settings", "render_section"]

DEFAULT_MODE = "fast"
# A deep decoder's score moves with the seed; averaging several seeds ranks the candidates more reliably.
DEFAULT_MODE_DEEP = "full"
DEFAULT_COMBINATIONS = 6
_FIELDS = ("enabled", "mode", "budget", "dimensions", "sessions_per_subject")


def _load_t() -> Optional[Callable[..., str]]:
    try:
        from easybci_agent.i18n import t
    except Exception:  # noqa: BLE001
        return None
    return t


_t = _load_t()
_FALLBACK = {
    "decoder_search.defaults.section": "Decoder-guided search",
    "decoder_search.defaults.intro": ("After you confirm, the search runs with these settings without asking again "
                                      "and adopts the pipeline with the highest test score when it is above the "
                                      "confirmed plan's (every candidate trains on the earlier trials and is "
                                      "scored on the latest ones). Change mode, budget or dimensions in your "
                                      "reply, or say not to search."),
    "decoder_search.defaults.mode": ("Mode: {mode} — fast: seed 42 only; full: the best candidates rerun with 3 "
                                     "seeds and are ranked by the mean (about 2–3× longer; the default for deep "
                                     "decoders, whose scores move with the seed)"),
    "decoder_search.defaults.budget": ("Budget: {budget} candidate pipelines (baseline + {n_ablation} single changes "
                                       "+ up to {n_comb} combinations)"),
    "decoder_search.defaults.dimension": "{name}: {changes}",
    "decoder_search.defaults.skipped": "Not searched: {name} — {reason}",
    "decoder_search.defaults.space": ("{n} single changes over {groups} parts of the plan (each step: leave it out, "
                                      "swap it for another method of the same job, or move a parameter "
                                      "to its neighbours):"),
    "decoder_search.defaults.cost": ("Each candidate runs the preprocessing once and trains the decoder once; the "
                                     "time per candidate is measured on the baseline and reported when the search "
                                     "starts."),
    "decoder_search.defaults.disabled": "No search: {reason}",
    "decoder_search.defaults.data_subset": ("Data: {per_subject} session(s) per subject — {used} of {total} sessions; "
                                            "the scores cover only these (say \"all sessions\" to search on "
                                            "everything)"),
    "decoder_search.defaults.data_all": "Data: all {total} session(s)",
}


def _tr(key: str, **kw: Any) -> str:
    if _t is not None:
        try:
            s = _t(key, **kw)
            if s and s != key:
                return s
        except Exception:  # noqa: BLE001
            pass
    return _FALLBACK[key].format(**kw)


def _default_combinations() -> int:
    try:
        return max(0, int(settings().get("default_combinations", DEFAULT_COMBINATIONS)))
    except (TypeError, ValueError):
        return DEFAULT_COMBINATIONS


def _disabled(reason: str) -> Dict[str, Any]:
    return {"enabled": False, "disabled_reason": reason, "must_present": True}


def _routing(work_dir: Any) -> Dict[str, Any]:
    try:
        data = json.loads((Path(work_dir) / "middle_process" / "inputs_routing.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {"inputs": []}
    return data if isinstance(data, dict) else {"inputs": []}


def data_block(routing: Dict[str, Any], scenario: str, per_subject: Any = None) -> Dict[str, Any]:
    """Sessions the search would run on (``subset.pick_sessions``)."""
    _ids, info = pick_sessions(routing, scenario, sessions_per_subject(per_subject))
    return info


def preview(*, work_dir: Any, steps: List[Any], epoch_window: Any, profile: Optional[Dict[str, Any]],
            report: Dict[str, Any], modality: str, goal: str, final_channels: Optional[List[str]],
            trial_labels: Optional[Dict[str, str]], routing: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """``decoder_search_defaults`` for a plan; None without an algorithm profile."""
    if not profile:
        return None
    if profile.get("kind") == "deep":
        try:
            deep.entry_points(profile, None)
        except deep.DeepSetupError:
            return _disabled("the deep decoder has no train and eval scripts — ask the user for them and "
                             "re-run define_decoder with train_script= and eval_script= to search")
    if trial_events_present(report) is False:
        return _disabled("the recordings have no trial events — the search scores trials")
    window = normalize_epoch_window(epoch_window)
    if window is None:
        return _disabled("the plan has no explicit epoch window")
    scen = profile.get("validation_scenario") or {}
    chosen = scen.get("scenario")
    if any(o.get("scenario") == chosen and o.get("feasible") is False for o in scen.get("options") or []):
        return _disabled(f"validation scenario {chosen} is not possible for this dataset")
    routing = routing or _routing(work_dir)
    ctx = SearchContext.from_plan(work_dir=work_dir, steps=list(steps), window=list(window), goal=goal,
                                  modality=modality, profile=profile, report=report,
                                  final_channels=final_channels, scenario=str(chosen or "pooled"),
                                  routing=routing, trial_labels=trial_labels)
    space = build_space(ctx)
    n_abl = len(space.ablation())
    n_comb = _default_combinations()
    return {"enabled": n_abl > 0, "mode": DEFAULT_MODE_DEEP if profile.get("kind") == "deep" else DEFAULT_MODE,
            "budget": 1 + n_abl + n_comb,
            "dimensions": [{k: v for k, v in d.to_dict().items() if k != "rejected"} for d in space.dimensions],
            "skipped": dict(space.skipped), "n_ablation": n_abl, "default_combinations": n_comb,
            "sessions_per_subject": sessions_per_subject(), "data": data_block(routing, ctx.scenario),
            "modes": {"fast": "seed 42 only", "full": "top candidates rerun with several seeds"},
            "must_present": True,
            **({} if n_abl else {"disabled_reason": "no preprocessing decision has an alternative to try"})}


def merge_settings(preview_block: Optional[Dict[str, Any]], user: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Settings frozen in the confirm marker: the defaults, overridden by what the user said."""
    base = preview_block or {"enabled": False}
    out = {"enabled": bool(base.get("enabled")), "mode": base.get("mode") or DEFAULT_MODE,
           "budget": int(base.get("budget") or 2), "dimensions": [d["name"] for d in base.get("dimensions") or []],
           "sessions_per_subject": int(base.get("sessions_per_subject") or 0)}
    user = {k: v for k, v in (user or {}).items() if k in _FIELDS and v is not None}
    if "enabled" in user:
        out["enabled"] = bool(user["enabled"])
    if "mode" in user:
        if user["mode"] not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        out["mode"] = user["mode"]
    if "budget" in user:
        if int(user["budget"]) < 2:
            raise ValueError("budget must be at least 2 (the baseline counts as one candidate)")
        out["budget"] = int(user["budget"])
    if "dimensions" in user:
        dims = [str(d) for d in user["dimensions"] or []]
        avail = base.get("dimensions") or []
        bad = [t for t in dims if not any(matches(d, t) for d in avail)]
        if bad:
            raise ValueError(f"dimensions {bad} are not searchable here; available: "
                             f"{sorted({d['name'] for d in avail} | {d['group'] for d in avail})}")
        out["dimensions"] = dims
    if "sessions_per_subject" in user:
        out["sessions_per_subject"] = sessions_per_subject(user["sessions_per_subject"])
    if out["enabled"] and not base.get("enabled") and "enabled" in user:
        raise ValueError(base.get("disabled_reason") or "the search is not possible for this plan")
    out["user_set"] = sorted(k for k in user if k != "enabled")
    return out


def _change_text(d: Dict[str, Any]) -> str:
    """One dimension in a line: ``off / laplacian_ref``, ``hi 30 → 15 / 60``, ``3.5~7 → 4.38~7 / …``."""
    alts = " / ".join(d["values"][1:])
    if d.get("kind") == "param":
        return f"{d['name'].rsplit('.', 1)[-1]} {d['base']} → {alts}"
    if d.get("kind") == "window":
        return f"{d['base']} → {alts}"
    return alts


def render_section(block: Optional[Dict[str, Any]]) -> str:
    """Markdown section placed before the steps of the proposal."""
    if not block:
        return ""
    lines = [f"## {_tr('decoder_search.defaults.section')}", ""]
    if not block.get("enabled"):
        return "\n".join(lines + ["- " + _tr("decoder_search.defaults.disabled",
                                             reason=block.get("disabled_reason") or "-"), "", ""])
    lines += [_tr("decoder_search.defaults.intro"), "",
              "- " + _tr("decoder_search.defaults.mode", mode=block["mode"]),
              "- " + _tr("decoder_search.defaults.budget", budget=block["budget"], n_ablation=block["n_ablation"],
                         n_comb=block["default_combinations"])]
    data = block.get("data") or {}
    if data.get("sessions_total"):
        lines.append("- " + (_tr("decoder_search.defaults.data_subset", per_subject=data["sessions_per_subject"],
                                 used=data["sessions_used"], total=data["sessions_total"]) if data.get("subset")
                             else _tr("decoder_search.defaults.data_all", total=data["sessions_total"])))
    groups: Dict[str, List[str]] = {}
    for d in block["dimensions"]:
        groups.setdefault(d.get("group") or d["name"], []).append(_change_text(d))
    lines.append("- " + _tr("decoder_search.defaults.space", n=block["n_ablation"], groups=len(groups)))
    for name, changes in groups.items():
        lines.append("  - " + _tr("decoder_search.defaults.dimension", name=name, changes="; ".join(changes)))
    by_reason: Dict[str, List[str]] = {}
    for name, reason in (block.get("skipped") or {}).items():
        by_reason.setdefault(reason, []).append(name)
    for reason, names in by_reason.items():
        lines.append("  - " + _tr("decoder_search.defaults.skipped", name=", ".join(names), reason=reason))
    lines += ["- " + _tr("decoder_search.defaults.cost"), "", ""]
    return "\n".join(lines)
