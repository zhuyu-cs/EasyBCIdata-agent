"""code/decoder_validation/: re-score the delivered preprocessing with its decoder, outside EasyBCI.

Written with the code bundle of every run that serves a decoder.
``validate.py`` rebuilds every trial from the delivered NWB files, splits them
with ``split.json`` (the search's frozen scoring set, or — without a search —
the delivered pipeline's trials under the same split rules), trains on the
training split only, scores the test split and, when the delivered steps are a
candidate the search scored, compares the score with ``plan/search_report.json``. Scores stay in
the report — the README written here carries none.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from easybci_lib.resource_budget import blas_lock_source
from easybci_lib.tools.neural_processing.decoder.catalog import find_entry
from easybci_lib.tools.neural_processing.decoder.eval_set import EvalSetError, apply_parts, load_eval_set
from easybci_lib.tools.neural_processing.decoder.profile import load_profile
from easybci_lib.tools.neural_processing.decoder.runtime import inline_runtime
from easybci_lib.tools.neural_processing.decoder.search.config import SEED, load_state
from easybci_lib.tools.neural_processing.decoder.search.context import SEARCH_DIR
from easybci_lib.tools.neural_processing.export.layout_spec import CANONICAL, validation_dir
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import step_to_string

REL = f"{CANONICAL.code_root}/{CANONICAL.validation_subdir}"

_TEMPLATE = r'''"""Reproduce the reported decoder score of the delivered preprocessing — one command.

    python code/decoder_validation/validate.py [<work_dir>] [--rerun-preprocessing]

Runs code/preprocessing/run.py first when preprocessed_output/ is missing (or
with --rerun-preprocessing), rebuilds every trial (EASYBCI_EMIT_ALL_TRIALS=1)
into a scratch directory, splits them with split.json, trains on training
trials only and prints the test score. Exit 1 when it differs from the
delivered pipeline's score in plan/search_report.json.
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIND = {kind!r}
TASK = {task!r}

{blas_lock}
{inline_runtime}


def _eval_set():
    sp = json.loads((HERE / "split.json").read_text(encoding="utf-8"))
    files = {{}}
    for fid, tidx, part, hard, group, label, onset, order in sp["trials"]:
        f = files.setdefault(fid, {{"trials": [], "order": order}})
        f["trials"].append({{"trial_index": tidx, "part": part, "hard": hard, "group": group, "label": label,
                            "onset_s": onset}})
    return sp, {{"files": files, "scenario": sp.get("scenario")}}


def _load_trials(root):
    out = {{}}
    for pkl in sorted(Path(root).rglob("*_epochs.pkl")):
        p = pickle.loads(pkl.read_bytes())
        out[str(p["file_id"])] = p
    return out


def _build_trials(work_dir, out):
    env = {{**os.environ, "EASYBCI_EMIT_ALL_TRIALS": "1", "EASYBCI_FORCE_REPROCESS": "1",
           "EASYBCI_ROUTING_PATH": str(HERE / "inputs.json"), "EASYBCI_AI_READY_OUT": str(out)}}
    r = subprocess.run([sys.executable, str(HERE.parent / "preprocessing" / "build_ai_ready.py"), str(work_dir)],
                       env=env)
    if r.returncode != 0:
        sys.exit("build_ai_ready.py failed")
    return _load_trials(out)


def _classical(payloads, es, seeds):
    blocks = parse_recipe(json.loads((HERE / "decoder" / "recipe.json").read_text(encoding="utf-8"))["recipe"])
    plan = split_plan(es, task=TASK)
    out = []
    for seed in seeds:
        fit = lambda tr, sc, _st, seed=seed: fit_predict(blocks, tr, {{"s": sc}}, seed=seed)["s"]  # noqa: E731
        res = fit_plan(payloads, es, plan, task=TASK, fit=fit)
        out.append(score(TASK, res["y"], res["pred"]))
    return out


def _deep(payloads, es, seeds, tmp):
    frozen = json.loads((HERE / "decoder" / "frozen.json").read_text(encoding="utf-8"))
    for f in frozen:
        if hashlib.sha256((HERE / "decoder" / f["file"]).read_bytes()).hexdigest() != f["sha256"]:
            sys.exit("decoder file changed since the search: {{}}".format(f["file"]))
    entry = {{r["role"]: HERE / "decoder" / r["file"] for r in frozen}}
    adapter = entry.get("adapter")
    train_cmd = [str(adapter), "train"] if adapter else [str(entry["train_script"])]
    eval_cmd = [str(adapter), "eval"] if adapter else [str(entry["eval_script"])]
    plan = split_plan(es, task=TASK)
    out = []
    for seed in seeds:
        env = {{**os.environ, "EASYBCI_SEED": str(seed), "PYTHONHASHSEED": str(seed)}}

        def train_fn(d, env=env):
            subprocess.run([sys.executable, *train_cmd, "--train", str(d / "train"), "--val", str(d / "val"),
                            "--out", str(d / "ckpt")], env=env, check=True, cwd=d)

        def predict_fn(d, n, env=env):
            subprocess.run([sys.executable, *eval_cmd, "--data", str(d / "eval"), "--ckpt", str(d / "ckpt"),
                            "--out", str(d / "pred.json")], env=env, check=True, cwd=d)
            return read_predictions_file(d / "pred.json", n_expected=n)

        n = [0]

        def fit(tr, sc, st, seed=seed, n=n):
            n[0] += 1
            return fit_rows(Path(tmp) / "s{{}}_{{}}".format(seed, n[0]), tr, sc, st,
                            train_fn=train_fn, predict_fn=predict_fn)
        res = fit_plan(payloads, es, plan, task=TASK, fit=fit, early_stop=True)
        out.append(score(TASK, res["y"], res["pred"]))
    return out


def _preprocessed_ready(work_dir):
    nwb = list((Path(work_dir) / "preprocessed_output" / "preprocessed").rglob("*.nwb"))
    return bool(nwb)


def _run_preprocessing(work_dir):
    """code/preprocessing/run.py: the delivered preprocessing from the raw recordings."""
    routing = Path(work_dir) / "middle_process" / "inputs_routing.json"
    pre_routing = HERE.parent / "preprocessing" / "inputs_routing.json"
    if not routing.is_file() and not pre_routing.is_file() and (HERE / "inputs.json").is_file():
        # middle_process/ was cleaned away: the recording list frozen here is the same routing table.
        routing.parent.mkdir(parents=True, exist_ok=True)
        routing.write_text((HERE / "inputs.json").read_text(encoding="utf-8"), encoding="utf-8")
    print("[validate] running code/preprocessing/run.py (preprocessing from the raw data) ...", flush=True)
    r = subprocess.run([sys.executable, str(HERE.parent / "preprocessing" / "run.py"), str(work_dir)])
    if r.returncode != 0:
        sys.exit("code/preprocessing/run.py failed")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rerun = "--rerun-preprocessing" in sys.argv[1:]
    work_dir = Path(args[0]).resolve() if args else HERE.parent.parent
    sp, es = _eval_set()
    if not sp.get("trials"):
        sys.exit("split.json has no trials: {{}}".format(sp.get("note") or "run code/preprocessing/ first"))
    if rerun or not _preprocessed_ready(work_dir):
        _run_preprocessing(work_dir)
    with tempfile.TemporaryDirectory() as tmp:
        payloads = _build_trials(work_dir, Path(tmp) / "trials")
        per_seed = (_classical(payloads, es, sp["seeds"]) if KIND == "classical"
                    else _deep(payloads, es, sp["seeds"], tmp))
    test = sum(per_seed) / len(per_seed) if per_seed else None
    print(json.dumps({{"metric": sp["metric"], "scenario": sp.get("scenario"), "seeds": sp["seeds"],
                      "test": test, "per_seed": per_seed}}, indent=1))
    rep_path = work_dir / "plan" / "search_report.json"
    key = sp.get("compare")
    if key and rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        # Every copy of the delivered score in the report must match: its entry and the headline.
        want = [(key, rep[key]["score"]), ("delivered", (rep.get("delivered") or {{}}).get("test"))]
        tol = 1e-9 if KIND == "classical" else 1e-6
        off = {{k: (test, w) for k, w in want if w is not None and (test is None or abs(test - w) > tol)}}
        if off:
            print("differs from plan/search_report.json:", off, file=sys.stderr)
            sys.exit(1)
        print("matches plan/search_report.json (delivered pipeline: test {{:.3f}})".format(test))
    elif key and sp.get("expected_score") is not None:
        want_val = float(sp["expected_score"])
        tol = 1e-9 if KIND == "classical" else 1e-6
        if test is None or abs(test - want_val) > tol:
            print("differs from split.json expected_score:", {{key: (test, want_val)}}, file=sys.stderr)
            sys.exit(1)
        print("matches expected search score (delivered pipeline: test {{:.3f}})".format(test))
    elif rep_path.is_file():
        print("not compared: the delivered steps are not a candidate the search scored (plan revised after it)")


if __name__ == "__main__":
    main()
'''

_FALLBACK = {
    "decoder_validation.readme.title": "Decoder validation",
    "decoder_validation.readme.purpose": "Re-scores the delivered preprocessing with {name}, the decoder it was "
                                         "chosen for, without EasyBCI.",
    "decoder_validation.readme.run": "One command reproduces the reported score (it runs code/preprocessing/run.py "
                                     "first when preprocessed_output/ is missing; --rerun-preprocessing forces it):",
    "decoder_validation.readme.split": "Split: {rule} ({scenario}); trials and parts are frozen in split.json "
                                       "(sha256 {sha}).",
    "decoder_validation.readme.metric": "Metric: {metric}; seeds: {seeds}. Training uses the training split only.",
    "decoder_validation.readme.scores": "The scores are in plan/search_report.json; validate.py exits 1 when it "
                                        "gets different ones. The scripts pin BLAS to one thread, so the scores "
                                        "match exactly whatever the core count; another CPU type or other package "
                                        "versions (requirements.txt) can still change the last digits and, on few "
                                        "trials, a prediction.",
    "decoder_validation.readme.no_search": "No decoder-guided search scored these steps, so validate.py only "
                                           "prints the scores (nothing to compare with).",
    "decoder_validation.readme.user_scripts": "The result relies on the decoder scripts in decoder/ reading only "
                                              "the directories they are given.",
    "decoder_validation.readme.files": "Files: validate.py (the check), split.json (frozen split), inputs.json "
                                       "(recordings), decoder/ (recipe or frozen decoder files).",
}


def _load_t() -> Optional[Callable[..., str]]:
    try:
        from easybci_agent.i18n import t
    except Exception:  # noqa: BLE001
        return None
    return t


_t = _load_t()


def _tr(key: str, **kw: Any) -> str:
    if _t is not None:
        try:
            s = _t(key, **kw)
            if s and s != key:
                return s
        except Exception:  # noqa: BLE001
            pass
    return _FALLBACK[key].format(**kw)


def generate_validate_script(*, kind: str, task: str) -> str:
    return _TEMPLATE.format(kind=kind, task=task, blas_lock=blas_lock_source("os"), inline_runtime=inline_runtime())


def _split(es: Dict[str, Any], *, scenario: Optional[str], metric: Optional[str], task: str,
           seeds: List[int], compare: Optional[str]) -> Dict[str, Any]:
    """split.json: one row per trial — file, trial, part, hard, group (one model), label, onset, run order."""
    trials = []
    for fid, f in sorted(es["files"].items()):
        for t in f["trials"]:
            trials.append([fid, int(t["trial_index"]), t["part"], t.get("hard") or "", t.get("group") or "",
                           t.get("label"), float(t.get("onset_s") or 0.0), int(f.get("order") or 0)])
    return {"scenario": es.get("scenario") or scenario, "rule": es.get("split_rule"), "metric": metric,
            "task": task, "seeds": list(seeds), "trials": trials, "sha256": es.get("sha256"),
            "compare": compare}


def _canonical(steps: List[Any], wd: Path) -> List[str]:
    """Steps as the search records a candidate: the goal's output cleanup applied (as in space._apply)."""
    # codegen.generator imports this module (via export/) while it initialises — import at call time.
    from easybci_lib.tools.neural_processing.codegen.generator import _enforce_clean_output
    try:
        marker = json.loads((wd / "middle_process" / "proposal.confirmed").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marker = {}
    steps = _enforce_clean_output(list(steps), analysis_goal=marker.get("analysis_goal") or "generic",
                                  final_channels=(marker.get("dataset_quality") or {}).get("final_channels"))
    return [s for s in (step_to_string(x) for x in steps) if s]


def delivered_entry(rep: Dict[str, Any], wd: Path) -> Optional[str]:
    """The report entry whose steps and window are the delivered ones (``best`` / ``baseline``), else None."""
    try:
        proposal = json.loads((wd / "plan" / "proposal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    steps = _canonical(proposal.get("steps") or [], wd)
    window = [float(x) for x in proposal.get("epoch_window") or []]
    for key in (("best", "baseline") if rep.get("adopted") else ("baseline", "best")):
        entry = rep.get(key) or {}
        for cand_steps, cand_win in ((entry.get("adopted_steps"), entry.get("adopted_window")),
                                     (entry.get("steps"), entry.get("epoch_window"))):
            if cand_steps and steps == _canonical(cand_steps, wd) and \
                    (not window or [float(x) for x in cand_win or window] == window):
                return key
    return None


def _split_from_delivery(wd: Path, scenario: str) -> Dict[str, Any]:
    """Scoring set from the delivered pipeline's own trial decisions (no search ran).

    Same trial identity and split rules as the search (``eval_set.apply_parts``);
    trials the delivered pipeline rejected stay out of train / test (``hard``)
    because the delivered AI_ready has no epochs for them.
    """
    routing = json.loads((wd / "middle_process" / "inputs_routing.json").read_text(encoding="utf-8"))
    ident = {str(e.get("file_id")): e for e in routing.get("inputs") or []}
    files: Dict[str, Dict[str, Any]] = {}
    for p in sorted((wd / "middle_process").glob("trial_rejection__*.json")):
        fid = p.stem.split("__", 1)[1]
        d = json.loads(p.read_text(encoding="utf-8"))
        trials = [{"trial_index": int(t["trial_index"]), "onset_s": float(t.get("onset_s") or 0.0),
                   "label": t.get("label"), "hard": ""} for t in d.get("kept") or []]
        trials += [{"trial_index": int(t["trial_index"]), "onset_s": float(t.get("onset_s") or 0.0),
                    "label": t.get("label"), "hard": "rejected_in_delivery"} for t in d.get("rejected") or []]
        if trials:
            e = ident.get(fid) or {}
            files[fid] = {"subject_id": str(e.get("subject_id") or "01"),
                          "session_id": str(e.get("session_id") or "1"),
                          "trials": sorted(trials, key=lambda t: (t["onset_s"], t["trial_index"]))}
    if not files:
        raise EvalSetError("no_trial_events", "the delivered pipeline recorded no trials")
    order = {str(e.get("file_id")): i for i, e in enumerate(routing.get("inputs") or [])}
    for fid, f in files.items():
        f["order"] = order.get(fid, 0)
    warnings, rule = apply_parts(files, scenario)
    doc = {"scenario": scenario, "split_rule": rule, "files": files, "warnings": warnings}
    doc["sha256"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()
    return doc


def _readme(name: Any, split: Dict[str, Any], kind: str) -> str:
    lines = [f"# {_tr('decoder_validation.readme.title')}", "",
             _tr("decoder_validation.readme.purpose", name=name), "",
             _tr("decoder_validation.readme.run"), "", "```bash",
             f"python {REL}/validate.py", "```", "",
             "- " + _tr("decoder_validation.readme.split", rule=split.get("rule"), scenario=split.get("scenario"),
                        sha=split.get("sha256")),
             "- " + _tr("decoder_validation.readme.metric", metric=split.get("metric"),
                        seeds=", ".join(str(s) for s in split["seeds"])),
             "- " + _tr("decoder_validation.readme.scores" if split.get("compare")
                        else "decoder_validation.readme.no_search")]
    if kind == "deep":
        lines.append("- " + _tr("decoder_validation.readme.user_scripts"))
    lines += ["- " + _tr("decoder_validation.readme.files"), ""]
    return "\n".join(lines)


def write_validation_bundle(work_dir: Any) -> List[str]:
    """Write code/decoder_validation/ for a run that serves a decoder; returns the files written (relative).

    After a decoder-guided search the split is the search's frozen scoring set
    and validate.py compares with plan/search_report.json when the delivered
    steps are a candidate it scored. Without a search (declined, impossible, or
    the plan revised afterwards beyond what was scored) the split comes from the
    delivered pipeline's trial decisions and validate.py only prints scores.
    Returns [] when the work dir serves no decoder or has nothing to split yet.
    """
    wd = Path(work_dir)
    vd = validation_dir(wd)
    profile = load_profile(wd) or {}
    if vd is None or not profile:
        return []
    kind = str(profile.get("kind") or "")
    task = str(profile.get("task") or "classification")
    scenario = str((profile.get("validation_scenario") or {}).get("scenario") or "pooled")
    rep_path = wd / "plan" / "search_report.json"
    cfg = load_state(wd.joinpath(*SEARCH_DIR))
    rep: Dict[str, Any] = {}
    es: Optional[Dict[str, Any]] = None
    if rep_path.is_file() and cfg is not None:
        try:
            es = load_eval_set(wd)
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except (EvalSetError, OSError, ValueError):
            es, rep = None, {}
    recipe = list(cfg.recipe or []) if cfg is not None and cfg.recipe else \
        list((find_entry(profile.get("name")) or {}).get("recipe") or [])
    if es is not None:
        _cmp_key = delivered_entry(rep, wd)
        split = _split(
            es,
            scenario=scenario,
            metric=rep.get("metric"),
            task=task,
            seeds=list(rep.get("seeds") or (cfg.seeds if cfg is not None else [SEED])),
            compare=_cmp_key,
        )
        if _cmp_key and isinstance(rep.get(_cmp_key), dict) and rep[_cmp_key].get("score") is not None:
            split["expected_score"] = rep[_cmp_key]["score"]
    else:
        try:
            es = _split_from_delivery(wd, scenario)
        except (EvalSetError, OSError, ValueError, KeyError):
            return []
        from easybci_lib.tools.neural_processing.decoder.runtime.metrics import METRIC

        split = _split(es, scenario=scenario, metric=METRIC.get(task), task=task, seeds=[SEED], compare=None)
    if kind == "classical" and not recipe:
        return []
    files: Dict[str, str] = {"validate.py": generate_validate_script(kind=kind, task=task),
                             "split.json": json.dumps(split, indent=1),
                             "README.md": _readme(profile.get("name"), split, kind)}
    routing = wd / "middle_process" / "inputs_routing.json"
    if routing.is_file():
        files["inputs.json"] = routing.read_text(encoding="utf-8")
    (vd / "decoder").mkdir(parents=True, exist_ok=True)
    if kind == "classical":
        files["decoder/recipe.json"] = json.dumps({"recipe": recipe}, indent=1)
    else:
        frozen: List[Dict[str, str]] = []
        for role, rec in (profile.get("implementation") or {}).items():
            src = Path(rec["path"])
            # keep the user's file names: their train / eval scripts import the model module by name
            name = src.name if src.name not in {f["file"] for f in frozen} else f"{role}_{src.name}"
            shutil.copyfile(src, vd / "decoder" / name)
            frozen.append({"role": role, "file": name, "sha256": rec["sha256"]})
        if cfg is not None and cfg.adapter:
            shutil.copyfile(cfg.adapter["path"], vd / "decoder" / "adapter.py")
            frozen.append({"role": "adapter", "file": "adapter.py", "sha256": cfg.adapter["sha256"]})
        files["decoder/frozen.json"] = json.dumps(frozen, indent=1)
    for rel, body in files.items():
        (vd / rel).write_text(body, encoding="utf-8")
    return [f"{REL}/{r}" for r in files]


def check_reproduction(work_dir: Any, *, timeout: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Run ``code/decoder_validation/validate.py`` once and record the outcome in the search report.

    Returns ``{ok, reason?, seconds, stdout_tail?, stderr_tail?}`` (also stored as
    ``search_report.json["reproduced"]`` so the README shows it), or None when there is no
    bundle or no search report to compare with.
    """
    # codegen imports this module (via export/) while it initialises — import at call time.
    from easybci_lib.tools.neural_processing.codegen.script_runner import run_python

    wd = Path(work_dir)
    vd = validation_dir(wd)
    rep_path = wd / "plan" / "search_report.json"
    if vd is None or not (vd / "validate.py").is_file() or not rep_path.is_file():
        return None
    sp = json.loads((vd / "split.json").read_text(encoding="utf-8")) if (vd / "split.json").is_file() else {}
    if not sp.get("compare"):
        out: Dict[str, Any] = {"ok": False, "reason": "the delivered steps were not scored by the search"}
    else:
        t0 = time.monotonic()
        res = run_python(vd / "validate.py", [str(wd)], cwd=wd, label="decoder_validate", timeout=timeout)
        out = {"ok": bool(res.get("ok")), "seconds": round(time.monotonic() - t0, 1)}
        if not res.get("ok"):
            tail = str(res.get("stderr_tail") or res.get("traceback") or "")
            out["reason"] = ("scores differ from the report" if "differs from plan/search_report.json" in tail
                             else "validate.py failed")
            out["stderr_tail"] = tail[-1500:]
        out["stdout_tail"] = str(res.get("stdout_tail") or "")[-800:]
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["reproduced"] = out
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out
