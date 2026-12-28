"""Search report: ``plan/search_report.json``, the reasoning.md section and the red-line audit.

Scores live here and in the ledger only — never in the README or a proven skill.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from easybci_lib.tools.neural_processing.decoder.runtime.metrics import METRIC
from easybci_lib.tools.neural_processing.decoder.search.config import SEED, better
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import LABEL_FIT_OPS

REPORT = "search_report.json"
LEDGER_COPY = "search_ledger.jsonl"
SECTION_BEGIN = "<!-- decoder-guided-search -->"
SECTION_END = "<!-- /decoder-guided-search -->"


def _load_t() -> Optional[Callable[..., str]]:
    try:
        from easybci_agent.i18n import t
    except Exception:  # noqa: BLE001
        return None
    return t


_t = _load_t()

_FALLBACK = {
    "decoder_search.section": "Decoder-guided search",
    "decoder_search.setup": "Algorithm: {name} · metric: {metric} · validation scenario: {scenario} · mode: {mode} (seeds {seeds})",
    "decoder_search.split": "Split: {rule} — {n_train} training and {n_test} test trials",
    "decoder_search.rule": "Every candidate is trained on the training trials and scored on the test trials; the "
                           "highest test score is adopted when it is above the baseline's (a tie keeps the baseline).",
    "decoder_search.candidates": "Candidates evaluated: {n} of a budget of {budget}",
    "decoder_search.selection": "The winner is the highest of {n} candidates on {m} test trials: the more candidates "
                                "and the fewer trials, the more its score flatters it.",
    "decoder_search.data_subset": "Data: {used} of {total} sessions ({per_subject} per subject) — every score "
                                  "covers only these sessions.",
    "decoder_search.adopt": "Adopted: {label} — test {delta:+.3f} over the baseline",
    "decoder_search.keep": "Baseline kept: no candidate scored above it on the test trials (best: {label}, {delta:+.3f})",
    "decoder_search.ablation": "Single-factor ablation",
    "decoder_search.audit": "Red-line audit",
    "decoder_search.frozen": "Frozen decoder files verified: {files}",
    "decoder_search.eval_set": "Scoring set sha256: {sha}",
    "decoder_search.label_fit": "Steps fitted on labels: {steps}",
    "decoder_search.adopted": "Adopted into the plan: {label} (plan/proposal.json, middle_process/revision_history.jsonl)",
    "decoder_search.adopt_failed": "Not adopted — revising the plan failed: {error}",
    "decoder_search.user_scripts": "The result relies on the user's scripts reading only the directories they are given.",
    "decoder_search.none": "none",
    "decoder_search.delivered": "Delivered pipeline ({label}): test {test}",
    "decoder_search.context": "accuracy {acc} · balanced accuracy {bacc} · always guessing the largest class "
                              "{majority} · chance {chance}",
    "decoder_search.no_signal": "No signal: the decoder scores {score} on the baseline, not above chance ({chance}), "
                                "or predicts one class. The candidates were compared on noise — equal scores do not "
                                "show that the preprocessing does not matter.",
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


def _fmt(x: Any) -> str:
    return "–" if x is None else f"{float(x):.3f}"


def format_score(value: Any, detail: Optional[Dict[str, Any]] = None) -> str:
    """``0.781`` or, with several seeds, the seed mean ± its spread: ``0.781 ± 0.012 (3 seeds)``."""
    if value is None:
        return "–"
    seeds = [float(v) for v in (detail or {}).get("per_seed") or []]
    if len(seeds) > 1:
        m = sum(seeds) / len(seeds)
        sd = math.sqrt(sum((v - m) ** 2 for v in seeds) / len(seeds))
        return f"{float(value):.3f} ± {sd:.3f} ({len(seeds)} seeds)"
    return _fmt(value)


def context_line(d: Dict[str, Any]) -> str:
    """Accuracy, balanced accuracy, majority-class accuracy and chance next to the primary metric."""
    if d.get("accuracy") is None:
        return ""
    return _tr("decoder_search.context", acc=_fmt(d.get("accuracy")), bacc=_fmt(d.get("balanced_accuracy")),
               majority=_fmt(d.get("majority_accuracy")),
               chance=_fmt(d.get("chance_level")))


def ablation_table(space, ledger, id_of: Callable[[Any], str], *, deep: bool,
                   delta: Callable[[str, str], Optional[float]],
                   ineligible: Optional[Callable[[str, str], Optional[str]]] = None) -> List[Dict[str, Any]]:
    """One row per single-factor candidate; its gain is over the baseline run of the same fidelity.

    ``improved`` needs a gain and a candidate that decodes something (``ineligible`` → None); a
    ``screened_low`` row only had the cheap run — not promoted, which is not evidence it is no better.
    """
    rows = []
    for d in space.dimensions:
        for v in d.values:
            if v == d.base:
                continue
            cid = id_of(space.combine({d.name: v}))
            r = ledger.find(cid, SEED, "full") or ledger.find(cid, SEED, "low") or {}
            fid = r.get("fidelity") or ("low" if deep else "full")
            ok = r.get("status") == "ok"
            gain = delta(cid, fid) if ok else None
            why = ineligible(cid, fid) if ok and ineligible is not None else None
            rows.append({"dimension": d.name, "value": v, "base": d.base, "label": d.describe(v), "cand_id": cid,
                         "status": r.get("status") or "not_run", "fidelity": r.get("fidelity"),
                         "score": r.get("score"), "delta_vs_baseline": gain,
                         "improved": better(gain) and why is None,
                         **({"ineligible": why} if why else {}),
                         **({"screened_low": True} if ok and r.get("fidelity") == "low" else {}),
                         "train_retention": r.get("train_retention"),
                         "error": r.get("error")})
    return rows


def _collect_warnings(cfg, eval_set, signal: Optional[Dict[str, Any]] = None,
                      ineligible: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Report warnings: the split's own, the ones recorded at estimate (torch), no signal, candidates that
    could not win because they decode nothing, and a cheap rung that could not rank the ablation."""
    out = list(eval_set.get("warnings") or [])
    est = cfg.estimate or {}
    if est.get("torch_warning"):
        out.append({"code": "torch_warning", "message": est["torch_warning"]})
    sig = signal or {}
    if sig.get("no_signal"):
        why = "predicts one class" if sig.get("collapsed") else "is not above chance"
        out.append({"code": "no_signal", "must_present": True, "message": (
            f"the decoder {why} on the baseline (test score {_fmt(sig.get('score'))}, chance "
            f"{_fmt(sig.get('chance_level'))}): the candidates were "
            "compared on noise, so equal scores do not show that the preprocessing does not matter")})
    if ineligible:
        out.append({"code": "candidates_without_signal", "must_present": True, "message": (
            "not eligible to win — the decoder predicts one class or is not above chance on them, so their "
            "test score is no gain: " + ", ".join(
                f"{r.get('label') or r['cand_id']} ({_fmt(r.get('mean'))}, {r['ineligible']})" for r in ineligible))})
    data = getattr(cfg, "subset", None) or {}
    if data.get("subset"):
        out.append({"code": "search_data_subset", "must_present": True, "message": (
            f"the search ran on {data.get('sessions_used')} of {data.get('sessions_total')} sessions "
            f"({data.get('sessions_per_subject')} per subject); every score covers only these sessions")})
    low = getattr(cfg, "low_fidelity_uninformative", None) or {}
    if low:
        out.append({"code": "low_fidelity_uninformative", "message": (
            f"the cheap ablation run decodes nothing on the baseline (test score {_fmt(low.get('score'))}, "
            f"chance {_fmt(low.get('chance_level'))}), so every single change got the full run instead")})
    return out


def delivered_scores(rep: Dict[str, Any]) -> Dict[str, Any]:
    """The test score of the pipeline the plan delivers (``best`` when adopted, else ``baseline``) — the headline."""
    key = "best" if rep.get("adopted") else "baseline"
    entry = rep.get(key) or {}
    return {"entry": key, "label": entry.get("label") if key == "best" else "baseline",
            "test": entry.get("score"), "test_detail": entry.get("detail") or {}, "source": "search"}


def build_report(*, ctx, cfg, space, ledger, eval_set, ranking, base_id, best_id, adopt, candidates, delta,
                 ablation: List[Dict[str, Any]], signal: Optional[Dict[str, Any]] = None,
                 detail: Optional[Dict[str, Dict[str, Any]]] = None,
                 ineligible: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    by_id = {r["cand_id"]: r for r in ranking}
    best_c, base_c = candidates[best_id], candidates[base_id]
    inel = [{**r, "label": candidates[r["cand_id"]].label() if r["cand_id"] in candidates else r["cand_id"]}
            for r in ineligible or []]
    steps_run = {cid: [s for s in c.steps if s.split(":", 1)[0] in LABEL_FIT_OPS] for cid, c in candidates.items()}
    statuses = [r.get("status") for r in ledger.rows]
    impl = ctx.profile.get("implementation") or {}
    det = detail or {}
    return {
        "schema": 2,
        "algorithm": {"name": ctx.profile.get("name"), "kind": ctx.kind, "task": ctx.task},
        "metric": METRIC[ctx.task], "validation_scenario": ctx.scenario, "mode": cfg.mode, "seeds": cfg.seeds,
        "budget": cfg.budget, "n_candidates": len(ledger.candidates()),
        "data": getattr(cfg, "subset", None) or {},
        "selection_rule": "highest test score; adopted when above the baseline's (a tie keeps the baseline)",
        "baseline": {"cand_id": base_id, "steps": list(base_c.steps), "epoch_window": list(base_c.window),
                     "score": by_id[base_id]["mean"], "n_seeds": by_id[base_id]["n_seeds"],
                     "detail": det.get(base_id) or {}},
        "best": {"cand_id": best_id, "label": best_c.label(), "choice": dict(best_c.choice),
                 "steps": list(best_c.steps), "epoch_window": list(best_c.window),
                 "score": by_id[best_id]["mean"], "n_seeds": by_id[best_id]["n_seeds"],
                 "detail": det.get(best_id) or {}, "delta_vs_baseline": delta},
        "adopt": adopt,
        "signal": signal or {},
        "ranking": [{**r, "label": candidates[r["cand_id"]].label()} for r in ranking],
        "ablation": ablation,
        "ineligible": inel,
        **({"low_fidelity_uninformative": cfg.low_fidelity_uninformative}
           if getattr(cfg, "low_fidelity_uninformative", None) else {}),
        "split": {"rule": eval_set.get("split_rule"), "counts": eval_set.get("counts"),
                  "warnings": eval_set.get("warnings")},
        "notes": space.notes, "skipped_dimensions": space.skipped, "truncated": cfg.truncated,
        "audit": {
            "frozen_files": [{"role": role, "sha256": rec.get("sha256")} for role, rec in impl.items()]
                            + ([{"role": "adapter", "sha256": cfg.adapter["sha256"]}] if cfg.adapter else []),
            "eval_set_sha256": eval_set.get("sha256"),
            "label_fit_steps": sorted({s for v in steps_run.values() for s in v}),
            "relies_on_user_scripts": ctx.kind == "deep",
            "rows": {"ok": statuses.count("ok"), "failed": statuses.count("failed"),
                     "invalid": statuses.count("invalid")},
            "cache_hits": sum(1 for r in ledger.rows if r.get("cache_hit")),
        },
        "warnings": _collect_warnings(cfg, eval_set, signal, inel),
    }


def render_section(rep: Dict[str, Any]) -> str:
    best, split = rep["best"], rep["split"]
    counts = split.get("counts") or {}
    lines = [SECTION_BEGIN, f"## {_tr('decoder_search.section')}", "",
             "- " + _tr("decoder_search.setup", name=rep["algorithm"]["name"], metric=rep["metric"],
                        scenario=rep["validation_scenario"], mode=rep["mode"],
                        seeds=", ".join(str(s) for s in rep["seeds"])),
             "- " + _tr("decoder_search.split", rule=split.get("rule"), n_train=(counts.get("train") or {}).get("n"),
                        n_test=(counts.get("test") or {}).get("n")),
             "- " + _tr("decoder_search.rule"),
             "- " + _tr("decoder_search.candidates", n=rep["n_candidates"], budget=rep["budget"])]
    if rep.get("adopt"):
        lines.append("- " + _tr("decoder_search.selection", n=rep["n_candidates"],
                                m=(counts.get("test") or {}).get("n")))
    data = rep.get("data") or {}
    if data.get("subset"):
        lines.append("- **" + _tr("decoder_search.data_subset", used=data.get("sessions_used"),
                                  total=data.get("sessions_total"),
                                  per_subject=data.get("sessions_per_subject")) + "**")
    dl = rep.get("delivered") or {}
    if dl:
        lines.append("- **" + _tr("decoder_search.delivered", label=dl.get("label"),
                                  test=format_score(dl.get("test"), dl.get("test_detail"))) + "**")
        ctx_line = context_line(dl.get("test_detail") or {})
        if ctx_line:
            lines.append("  - " + ctx_line)
    sig = rep.get("signal") or {}
    if sig.get("no_signal"):
        lines.append("- **" + _tr("decoder_search.no_signal", score=_fmt(sig.get("score")),
                                  chance=_fmt(sig.get("chance_level"))) + "**")
    key = "decoder_search.adopt" if rep["adopt"] else "decoder_search.keep"
    lines.append("- " + _tr(key, label=best["label"], delta=best.get("delta_vs_baseline") or 0.0))
    if rep.get("adopted") is True:
        lines.append("- " + _tr("decoder_search.adopted", label=best["label"]))
    elif rep.get("adopt_error"):
        lines.append("- " + _tr("decoder_search.adopt_failed", error=rep["adopt_error"]))
    lines += ["", f"### {_tr('decoder_search.ablation')}", "",
              "| Change | Dimension | Test score | Δ test | Better | Train kept |",
              "|---|---|---|---|---|---|"]
    for r in rep["ablation"]:
        what = r.get("label") or f"{r['value']} ({r['base']})"
        lines.append(f"| {what} | `{r['dimension']}` | {_fmt(r.get('score'))} | "
                     f"{_fmt(r['delta_vs_baseline'])} | {'yes' if r.get('improved') else 'no'} | "
                     f"{_fmt(r.get('train_retention'))} |")
    a = rep["audit"]
    none = _tr("decoder_search.none")
    lines += ["", f"### {_tr('decoder_search.audit')}", "",
              "- " + _tr("decoder_search.frozen", files=", ".join(f["role"] for f in a["frozen_files"]) or none),
              "- " + _tr("decoder_search.eval_set", sha=a["eval_set_sha256"]),
              "- " + _tr("decoder_search.label_fit", steps=", ".join(a["label_fit_steps"]) or none)]
    if a.get("relies_on_user_scripts"):
        lines.append("- " + _tr("decoder_search.user_scripts"))
    lines.append(SECTION_END)
    return "\n".join(lines) + "\n"


def write_report(work_dir: Any, rep: Dict[str, Any], ledger_path: Any) -> None:
    plan = Path(work_dir) / "plan"
    plan.mkdir(parents=True, exist_ok=True)
    (plan / REPORT).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    shutil.copyfile(ledger_path, plan / LEDGER_COPY)
    md_path = plan / "reasoning.md"
    md = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
    section = render_section(rep)
    if SECTION_BEGIN in md and SECTION_END in md:
        head, rest = md.split(SECTION_BEGIN, 1)
        md = head + section + rest.split(SECTION_END, 1)[1].lstrip("\n")
    else:
        md = (md.rstrip() + "\n\n" if md.strip() else "") + section
    md_path.write_text(md, encoding="utf-8")


def load_report(work_dir: Any) -> Dict[str, Any]:
    return json.loads((Path(work_dir) / "plan" / REPORT).read_text(encoding="utf-8"))
