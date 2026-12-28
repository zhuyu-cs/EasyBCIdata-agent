"""Markdown ``## Algorithm`` section placed before the steps of a proposal."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from easybci_lib.tools.neural_processing.decoder.schema import CONTRACT_FIELDS


def _load_t() -> Optional[Callable[..., str]]:
    try:
        from easybci_agent.i18n import t
    except Exception:  # noqa: BLE001
        return None
    return t


_t = _load_t()

_FALLBACK = {
    "decoder.section": "Algorithm",
    "decoder.algorithm": "Algorithm: {name} ({kind}, source: {source})",
    "decoder.ai_ready": "AI_ready output is produced for this algorithm, shaped to its input contract.",
    "decoder.scenario": "Validation scenario: {scenario} ({source})",
    "decoder.scenario_ask": "Please confirm the validation scenario. Options: {options}",
    "decoder.not_feasible": "not possible for this dataset",
    "decoder.contract": "Input contract",
    "decoder.unknown": "unknown — ask the user",
    "decoder.violations": "Contract violations (fix before confirming)",
    "decoder.differences": "Differences from the reference preprocessing",
    "decoder.no_differences": "The plan matches the reference preprocessing.",
    "decoder.diff_missing": "reference step {reference} is not in the plan",
    "decoder.diff_not_runnable": "no runnable EasyBCI operator",
    "decoder.diff_param": "planned {planned}, reference {reference}",
    "decoder.notes": "Notes",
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


def _fmt(value: Any) -> str:
    if isinstance(value, list):
        return "–".join(_fmt(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _scenario_lines(scenario: Dict[str, Any]) -> List[str]:
    if not scenario:
        return []
    lines = ["- " + _tr("decoder.scenario", scenario=scenario.get("scenario"),
                        source=scenario.get("source"))]
    if scenario.get("must_present"):
        opts = "; ".join("{} — {}{}".format(o["scenario"], o["meaning"],
                                            "" if o["feasible"] else f" ({_tr('decoder.not_feasible')})")
                         for o in scenario.get("options") or [])
        lines += ["", "> ⚠ " + _tr("decoder.scenario_ask", options=opts)]
    lines += [x for w in scenario.get("warnings") or [] for x in ("", "> ⚠ " + w["message"])]
    return lines


def _difference_lines(block: Dict[str, Any]) -> List[str]:
    diffs = block.get("differences") or []
    lines = ["", f"### {_tr('decoder.differences')}", ""]
    if not diffs:
        return lines + [_tr("decoder.no_differences")]
    for d in diffs:
        ref = f"`{d['reference']}`"
        if d["kind"] == "missing":
            text = _tr("decoder.diff_missing", reference=ref)
            if not d.get("runnable", True):
                text += f" ({_tr('decoder.diff_not_runnable')})"
        else:
            text = _tr("decoder.diff_param", planned=f"`{d['planned']}`", reference=ref)
        cite = " — {} ({})".format(d.get("citation"), d.get("confidence")) if d.get("citation") else ""
        lines.append(f"- {text}{cite}")
    return lines


def render_algorithm_section(profile: Dict[str, Any], block: Dict[str, Any],
                             scenario: Dict[str, Any]) -> str:
    lines = [f"## {_tr('decoder.section')}", "",
             "- " + _tr("decoder.algorithm", name=profile.get("name"), kind=profile.get("kind"),
                        source=profile.get("source")),
             "- " + _tr("decoder.ai_ready")]
    lines += _scenario_lines(scenario)
    lines += ["", f"### {_tr('decoder.contract')}", "",
              "| field | value | source | evidence |", "|---|---|---|---|"]
    contract = profile.get("input_contract") or {}
    for f in CONTRACT_FIELDS:
        e = contract.get(f)
        if e:
            lines.append(f"| {f} | {_fmt(e.get('value'))} | {e.get('source')} | {e.get('citation') or ''} |")
        elif f in (profile.get("must_ask_fields") or []):
            lines.append(f"| {f} | {_tr('decoder.unknown')} | | |")
    if block.get("violations"):
        lines += ["", f"### {_tr('decoder.violations')}", ""]
        for v in block["violations"]:
            subs = f" → {', '.join(v['substitutes'])}" if v.get("substitutes") else ""
            lines.append(f"- `{v['code']}`: {v['message']}{subs}")
    lines += _difference_lines(block)
    if profile.get("notes"):
        lines += ["", f"### {_tr('decoder.notes')}", ""] + [f"- {n}" for n in profile["notes"]]
    lines += [x for w in block.get("warnings") or [] for x in ("", "> ⚠ " + w["message"])]
    return "\n".join(lines) + "\n\n"
