"""Decoder-guided search driver.

estimate → (user confirms) → baseline seeds → single-factor ablation (deep:
successive halving) → combinations → top-k recheck with every seed → adoption.
Every candidate trains on the frozen training trials and is scored on the
frozen test trials; the highest test score wins when it is above the baseline's.
State lives on disk — config.json, eval_set.json, ledger.jsonl and the
candidate cache — so every call stops at its deadline between candidates and
the next call continues where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional

from easybci_lib import resource_budget
from easybci_lib.tools import lazy_deps
from easybci_lib.tools.neural_processing.decoder.catalog import find_entry
from easybci_lib.tools.neural_processing.decoder.eval_protocols import (
    paired_significance_gate,
    resolve_protocol,
)
from easybci_lib.tools.neural_processing.decoder.eval_set import EvalSetError, build_eval_set, load_eval_set
from easybci_lib.tools.neural_processing.decoder.profile import sha256_file, verify_frozen_files
from easybci_lib.tools.neural_processing.decoder.runtime import classical, deep
from easybci_lib.tools.neural_processing.decoder.runtime.data import (
    CandidateDataError, fit_plan, load_payloads, split_plan)
from easybci_lib.tools.neural_processing.decoder.runtime.metrics import METRIC, score, secondary_scores
from easybci_lib.tools.neural_processing.decoder.runtime.recipe import (
    BLOCKS, RecipeError, parse_recipe, recipe_task, required_features)
from easybci_lib.tools.neural_processing.decoder.search import report as _report
from easybci_lib.tools.neural_processing.decoder.search.candidate import cand_id, materialize, run_preprocessing
from easybci_lib.tools.neural_processing.decoder.search.config import (
    SEED, SearchConfig, better, load_state, new_config, save_state, settings)
from easybci_lib.tools.neural_processing.decoder.search.context import SearchContext, SearchError
from easybci_lib.tools.neural_processing.decoder.search.fidelity import promote
from easybci_lib.tools.neural_processing.decoder.search.ledger import Ledger
from easybci_lib.tools.neural_processing.decoder.search.space import (
    Candidate, Space, SpaceError, auto_combinations, build_space, problems)
from easybci_lib.tools.neural_processing.decoder.search.signal import signal_check
from easybci_lib.tools.neural_processing.decoder.search.subset import pick_sessions, restrict
from easybci_lib.tools.neural_processing.progress.context import get_active_tracker

FINALIZED = "finalized.json"
# Without a confirmed trial_labels decision, more labels than this (or rarer ones) look like structural markers.
MAX_IMPLICIT_CLASSES = 8
MIN_CLASS_TRIALS = 5
PREDICTIONS = "predictions"


class Deadline:
    def __init__(self, seconds: float):
        self.t_end = time.monotonic() + max(float(seconds), 0.0)

    def passed(self) -> bool:
        return time.monotonic() >= self.t_end


def _tick(label: str, done: int, total: int) -> None:
    tracker = get_active_tracker()
    if tracker is None:
        return
    try:
        tracker.tick(sub_step=label, sub_index=done, percent=100.0 * done / max(total, 1))
    except Exception:  # noqa: BLE001 — progress is advisory
        pass


def _sha_list(values: Iterable[Any]) -> str:
    return hashlib.sha256(json.dumps([str(v) for v in values]).encode("utf-8")).hexdigest()[:16]


def _plain(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


def _mean_secondary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Seed mean of each secondary score (``secondary_scores``); the top prediction share is the seeds' max."""
    out: Dict[str, Any] = {}
    for k in {k for r in rows for k in r}:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if vals:
            out[k] = max(vals) if k == "top_prediction_share" else sum(vals) / len(vals)
    return out


def _dir_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e6


def decide_workers(*, configured: int, peak_mb: Optional[float]) -> tuple:
    """Candidates preprocessed in parallel: the setting, capped by CPU and memory headroom."""
    w, why = max(1, int(configured)), f"setting {configured}"
    cpu = resource_budget.max_parallel()
    if cpu < w:
        w, why = cpu, f"cpu headroom allows {cpu}"
    budget = resource_budget.memory_budget_mb()
    if peak_mb and budget:
        mem = max(1, int(budget // float(peak_mb)))
        if mem < w:
            w, why = mem, f"memory headroom {budget:.0f} MB / {peak_mb:.0f} MB per candidate"
    elif not peak_mb:
        why += " (peak memory not measured)"
    return w, why


def _revise(args: Dict[str, Any]) -> Dict[str, Any]:
    # neural_tools imports the decoder search package; importing it at module level would be circular.
    from easybci_lib.tools import neural_tools
    return json.loads(neural_tools._handle_revise_proposal(args))


class Search:
    def __init__(self, work_dir: Any):
        self.ctx = SearchContext.load(work_dir)
        self.dir = self.ctx.search_dir
        self.cfg: Optional[SearchConfig] = load_state(self.dir)
        self._full_routing = self.ctx.routing
        self._plan = (list(self.ctx.steps), list(self.ctx.window))
        if self.cfg and self.cfg.inputs:
            self.ctx.routing = restrict(self._full_routing, self.cfg.inputs)
        if self.cfg and self.cfg.base_steps:
            # the baseline is the plan the search started from, also after it adopted a change
            self.ctx.steps, self.ctx.window = list(self.cfg.base_steps), list(self.cfg.base_window)
        self.ledger = Ledger(self.dir)
        self.es: Optional[Dict[str, Any]] = None
        self._space: Optional[Space] = None
        self._ids: Dict[Candidate, str] = {}

    # ---------------------------------------------------------------- helpers
    def space(self) -> Space:
        if self._space is None:
            self._space = build_space(self.ctx, (self.cfg.dimensions if self.cfg else None) or None)
        return self._space

    def _dir(self, cand: Candidate) -> Path:
        d = materialize(self.ctx, cand)
        self._ids[cand] = cand_id(d)
        return d

    def _id(self, cand: Candidate) -> str:
        return self._ids.get(cand) or cand_id(self._dir(cand))

    def _base_id(self) -> str:
        return self._id(self.space().baseline)

    def _load_es(self) -> Dict[str, Any]:
        try:
            return load_eval_set(self.ctx.work_dir)
        except EvalSetError as exc:
            raise SearchError(exc.code, str(exc))

    def _ensure(self, feature: str) -> None:
        try:
            lazy_deps.ensure(feature, prompt=False)
        except Exception as exc:  # noqa: BLE001 — FeatureUnavailable or an install failure
            raise SearchError("deps_unavailable", f"{feature}: {exc}",
                              install=lazy_deps.feature_install_command(feature))

    def _require_confirmed(self) -> SearchConfig:
        if not self.cfg or not self.cfg.confirmed:
            raise SearchError("search_not_confirmed", "the search estimate has not been confirmed by the user")
        return self.cfg

    def check_frozen(self) -> None:
        changed = verify_frozen_files(self.ctx.profile)
        ad = self.cfg.adapter if self.cfg else None
        if ad and (not Path(ad["path"]).is_file() or sha256_file(ad["path"]) != ad["sha256"]):
            changed.append({"role": "adapter", "path": ad["path"], "expected": ad["sha256"]})
        if changed:
            raise SearchError("frozen_file_changed", "a frozen decoder file changed since it was approved",
                              changed=changed)

    def _summary(self, status: str, **extra: Any) -> Dict[str, Any]:
        es = self.es or {}
        return {
            "status": status, "algorithm": self.ctx.profile.get("name"), "kind": self.ctx.kind,
            "metric": METRIC[self.ctx.task], "validation_scenario": self.ctx.scenario,
            "mode": self.cfg.mode if self.cfg else None, "seeds": self.cfg.seeds if self.cfg else None,
            "budget": self.cfg.budget if self.cfg else None,
            "candidates_evaluated": len(self.ledger.candidates()),
            "data": self.cfg.subset if self.cfg else None,
            "space": self.space().to_dict(),
            "split": {"rule": es.get("split_rule"), "counts": es.get("counts"), "warnings": es.get("warnings")},
            **extra}

    def _progress(self, phase: str, again: str, done: int = 0, total: int = 0) -> Dict[str, Any]:
        return {"status": "in_progress", "next": again,
                "summary": {"status": "in_progress", "phase": phase, "done": done, "total": total,
                            "candidates_evaluated": len(self.ledger.candidates()),
                            "budget": self.cfg.budget if self.cfg else None}}

    # ---------------------------------------------------------------- setup
    def _resolve_runtime(self, recipe: Optional[List[str]], adapter: Optional[str]) -> Dict[str, Any]:
        ctx = self.ctx
        if ctx.kind == "classical":
            if adapter:
                raise SearchError("adapter_not_applicable", "classical decoders take no adapter")
            items = recipe or (find_entry(ctx.profile.get("name")) or {}).get("recipe")
            if not items:
                raise SearchError("no_recipe", f"{ctx.profile.get('name')} has no built-in recipe",
                                  blocks=sorted(BLOCKS))
            try:
                blocks = parse_recipe(list(items))
                if recipe_task(blocks) != ctx.task:
                    raise RecipeError(f"the recipe is for {recipe_task(blocks)}, the decoder does {ctx.task}")
            except RecipeError as exc:
                raise SearchError("recipe_invalid", str(exc), blocks=sorted(BLOCKS))
            for feature in sorted(required_features(blocks)):
                self._ensure(feature)
            return {"recipe": list(items), "adapter": None}
        ad = None
        if adapter:
            p = Path(adapter)
            if not p.is_file():
                raise SearchError("adapter_missing", f"adapter not found: {adapter}")
            ad = {"path": str(p.resolve()), "sha256": sha256_file(p)}
        try:
            entries = deep.entry_points(ctx.profile, ad)
        except deep.DeepSetupError as exc:
            raise SearchError("deep_needs_train_eval", str(exc))
        if not settings().get("python") and deep.mentions_torch(entries):
            self._ensure("decoder.deep")
        return {"recipe": None, "adapter": ad}

    def restart(self) -> None:
        if self.dir.is_dir():
            n = 1
            while (self.dir.parent / f"search_{n}").exists():
                n += 1
            self.dir.rename(self.dir.parent / f"search_{n}")
        self.cfg, self.es, self._space, self._ids = None, None, None, {}
        self.ctx.routing = self._full_routing
        self.ctx.steps, self.ctx.window = list(self._plan[0]), list(self._plan[1])
        self.ledger = Ledger(self.dir)

    def frozen_settings(self) -> Optional[Dict[str, Any]]:
        """``decoder_search`` settings frozen in the confirm marker, if the user confirmed them there."""
        try:
            marker = json.loads((self.ctx.work_dir / "middle_process"
                                 / "proposal.confirmed").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        ds = marker.get("decoder_search")
        return ds if isinstance(ds, dict) else None

    def autopilot(self, deadline: Deadline, *, recipe=None, adapter=None) -> Dict[str, Any]:
        """estimate → confirm → ablation → automatic combinations → finalize, resumable at any deadline."""
        ds = self.frozen_settings() or {}
        if not ds.get("enabled"):
            raise SearchError("search_disabled", "the user confirmed the plan without a decoder-guided search")
        if self.cfg is None or not self.cfg.estimate:
            # Warnings (small_scoring_set, class_missing, torch_warning) stay in cfg.estimate and the
            # split; they reach the report, they do not stop the search.
            self.estimate(mode=ds.get("mode") or "fast", budget=int(ds.get("budget") or 2),
                          dimensions=list(ds.get("dimensions") or []), recipe=recipe, adapter=adapter,
                          deadline=deadline, sessions=ds.get("sessions_per_subject"))
        if not self._cfg().confirmed:
            self.confirm()
        if (self.dir / FINALIZED).is_file():
            return self.finalize(deadline)
        if not self._cfg().ablation_done:
            out = self.run(deadline)
            if out["status"] == "in_progress":
                return out
        if self._cfg().round_no == 0:
            out = self.auto_combine(deadline)
            if out["status"] == "in_progress":
                return out
        return self.finalize(deadline)

    def autopilot_step(self, deadline: Deadline, **kw) -> Dict[str, Any]:
        out = self.autopilot(deadline, **kw)
        if out["status"] == "in_progress":
            out["next"] = "optimize_pipeline_for_decoder"
        return out

    def estimate(self, *, mode: str, budget: int, dimensions: Optional[List[str]], recipe: Optional[List[str]],
                 adapter: Optional[str], deadline: Deadline, sessions: Any = None,
                 evaluation_protocol: Optional[str] = None) -> Dict[str, Any]:
        if self.cfg and self.cfg.confirmed:
            raise SearchError("search_frozen", "this search is confirmed; pass restart=true to start over")
        rt = self._resolve_runtime(recipe, adapter)
        try:
            cfg = new_config(mode=mode, budget=budget, dimensions=list(dimensions or []),
                             recipe=rt["recipe"], adapter=rt["adapter"], sessions=sessions,
                             evaluation_protocol=evaluation_protocol)
        except ValueError as exc:
            raise SearchError("bad_setting", str(exc))
        cfg.inputs, cfg.subset = pick_sessions(self._full_routing, self.ctx.scenario, cfg.sessions_per_subject)
        self.ctx.routing = restrict(self._full_routing, cfg.inputs)
        self.ctx.steps, self.ctx.window = list(self._plan[0]), list(self._plan[1])
        cfg.base_steps, cfg.base_window = list(self.ctx.steps), list(self.ctx.window)
        self.cfg = cfg
        self._space, self._ids = None, {}
        space = self.space()
        bdir = self._dir(space.baseline)
        pre = run_preprocessing(bdir, raw_scan_hull=space.hull())
        if pre["status"] != "ok":
            raise SearchError("baseline_failed", "the confirmed pipeline fails in the search", stage=pre.get("stage"),
                              traceback=pre.get("traceback"), stderr_path=pre.get("stderr_path"),
                              failed_inputs=pre.get("failed_inputs"))
        cfg.workers, cfg.workers_reason = decide_workers(configured=cfg.workers, peak_mb=pre.get("peak_rss_mb"))
        try:
            self.es = build_eval_set(self.ctx.work_dir, bdir, self.ctx.scenario, window_hull=list(space.hull()),
                                     baseline_payloads=load_payloads(bdir), task=self.ctx.task,
                                     protocol=cfg.evaluation_protocol)
        except EvalSetError as exc:
            raise SearchError(exc.code, str(exc))
        self._check_classes()
        fit_s = None
        extra: Dict[str, Any] = {}
        if self.ctx.kind == "classical":
            row = self._evaluate(space.baseline, bdir, seed=SEED, fidelity="full", phase="baseline")
            if row["status"] != "ok":
                raise SearchError("baseline_failed", "the decoder cannot be fit on the baseline",
                                  error=row.get("error"))
            fit_s = row.get("fit_seconds")
        else:
            extra = self._deep_smoke(bdir)
        cfg.estimate = {**self._numbers(space, pre, fit_s, bdir), **extra}
        if self.ctx.kind == "classical":
            # The baseline is already scored: say before the user agrees when it decodes nothing.
            sig = self._signal(self._base_id())
            cfg.estimate["signal"] = sig
            if sig.get("no_signal"):
                cfg.estimate["signal_warning"] = (
                    "the decoder is at chance on the confirmed plan (or predicts one class): the search would "
                    "compare candidates on noise. Check the labels, the epoch window and the channels first.")
        save_state(self.dir, cfg)
        return {"status": "awaiting_confirmation", "next": "optimize_pipeline_for_decoder",
                "summary": self._summary("awaiting_confirmation", estimate=cfg.estimate)}

    def _check_classes(self) -> None:
        """Without a confirmed trial selection every event label is a class; refuse when that looks wrong."""
        if self.ctx.task != "classification" or self.ctx.trial_labels:
            return
        es = self._es()
        per: Counter = Counter()
        for c in (es.get("counts") or {}).values():
            per.update(c.get("per_class") or {})
        reasons = []
        if len(per) > MAX_IMPLICIT_CLASSES:
            reasons.append(f"{len(per)} distinct event labels would be scored as classes")
        rare = sorted(c for c, n in per.items() if n < MIN_CLASS_TRIALS)
        if rare:
            reasons.append(f"labels with fewer than {MIN_CLASS_TRIALS} trials: {rare[:10]}")
        if any(w.get("code") == "class_missing" for w in es.get("warnings") or []):
            reasons.append("some labels are missing from a split")
        if reasons:
            raise SearchError("trial_labels_required", "; ".join(reasons), classes=dict(per.most_common(20)))

    def _deep_smoke(self, bdir: Path) -> Dict[str, Any]:
        """Run the scripts once on a few training trials so an interface mismatch shows before the user agrees."""
        cfg = self._cfg()
        entries = deep.entry_points(self.ctx.profile, cfg.adapter)
        dest = self.dir / "smoke"
        shutil.rmtree(dest, ignore_errors=True)
        out: Dict[str, Any] = {}
        if deep.mentions_torch(entries):
            dev = deep.torch_device(dest, cfg.python)
            out["torch"] = dev
            if dev and dev.get("device_count") and not dev.get("cuda_available"):
                out["torch_warning"] = ("a GPU is present but CUDA is not usable from the scripts' interpreter; "
                                        "training will run on the CPU if the scripts fall back")
        try:
            first = split_plan(self._es(), task=self.ctx.task)[:1]
            out["deep_smoke"] = deep.smoke(entries, load_payloads(bdir), self._es(), task=self.ctx.task,
                                           dest=dest, python=cfg.python, timeout=cfg.deep_timeout or None,
                                           train_ids=first[0]["train"] if first else None)
        except deep.DeepInterfaceError as exc:
            raise SearchError("deep_interface_mismatch", str(exc), **exc.details)
        except CandidateDataError as exc:
            raise SearchError(exc.code, str(exc), **exc.details)
        return out

    def _numbers(self, space: Space, pre: Dict[str, Any], fit_s: Optional[float], bdir: Path) -> Dict[str, Any]:
        cfg = self._cfg()
        n_abl = len(space.ablation())
        n_run = min(n_abl, max(cfg.budget - 1, 0))
        combos = max(cfg.budget - 1 - n_run, 0)
        extra_seeds = len(cfg.seeds) - 1
        trainings = len(cfg.seeds) + n_run + cfg.top_k * extra_seeds
        if self.ctx.kind == "deep":
            trainings += 1 + math.ceil(n_run / max(cfg.eta, 1))
        pre_s = pre.get("seconds") or 0.0
        minutes = None
        if fit_s is not None:
            minutes = round((pre_s * (1 + n_run + combos) + fit_s * (trainings + combos)) / 60.0, 1)
        # A "training" fits one model per group (one per session for within_session); a classical
        # fit_s already covers them, a deep decoder's time grows with the number of groups.
        groups = len(split_plan(self._es(), task=self.ctx.task))
        return {"n_ablation_candidates": n_abl, "n_ablation_run": n_run, "ablation_truncated": n_abl - n_run,
                "max_combination_candidates": combos, "trainings_before_combinations": trainings,
                "fits_per_training": groups,
                "preprocess_seconds_per_candidate": pre_s, "fit_seconds_per_training": fit_s,
                "approx_minutes_upper_bound": minutes,
                "deep_training_time": (f"measured once the baseline trains; {groups} fits per training "
                                       "(one per session)" if groups > 1 else "measured once the baseline trains")
                if self.ctx.kind == "deep" else None,
                "disk_mb_per_candidate": round(_dir_mb(bdir), 1), "workers": cfg.workers,
                "workers_reason": cfg.workers_reason}

    def _cfg(self) -> SearchConfig:
        if self.cfg is None:
            raise SearchError("estimate_first", "no search settings — call optimize_pipeline_for_decoder first")
        return self.cfg

    def confirm(self, *, mode: Optional[str] = None, budget: Optional[int] = None) -> None:
        if not self.cfg or not self.cfg.estimate:
            raise SearchError("estimate_first", "no estimate to confirm")
        if self.cfg.confirmed:
            if mode and mode != self.cfg.mode:
                raise SearchError("search_frozen", "the mode cannot change once the search runs")
            if budget:
                if int(budget) < len(self.ledger.candidates()):
                    raise SearchError("bad_setting", "budget is below the candidates already evaluated")
                self.cfg.budget = int(budget)
                save_state(self.dir, self.cfg)
            return
        try:
            fresh = new_config(mode=mode or self.cfg.mode, budget=budget or self.cfg.budget,
                               dimensions=self.cfg.dimensions, recipe=self.cfg.recipe, adapter=self.cfg.adapter,
                               sessions=self.cfg.sessions_per_subject)
        except ValueError as exc:
            raise SearchError("bad_setting", str(exc))
        fresh.estimate, fresh.confirmed = self.cfg.estimate, True
        fresh.inputs, fresh.subset = self.cfg.inputs, self.cfg.subset
        fresh.base_steps, fresh.base_window = self.cfg.base_steps, self.cfg.base_window
        fresh.workers, fresh.workers_reason = self.cfg.workers, self.cfg.workers_reason
        self.cfg = fresh
        save_state(self.dir, fresh)

    # ---------------------------------------------------------------- evaluation
    def _es(self) -> Dict[str, Any]:
        if self.es is None:
            self.es = self._load_es()
        return self.es

    def _deep_fit(self, run: Path, *, seed: int, max_epochs: Optional[int]):
        """``fit(train, score, stop)`` for ``fit_plan``: one train + eval run of the user's scripts per group."""
        cfg = self._cfg()
        entries = deep.entry_points(self.ctx.profile, cfg.adapter)
        timeout = cfg.deep_timeout or None
        n = [0]

        def train_fn(d: Path) -> None:
            res = deep.train(entries, cwd=d, train_dir=d / "train", val_dir=d / "val", ckpt=d / "ckpt", seed=seed,
                             max_epochs=max_epochs, python=cfg.python, timeout=timeout)
            if not res["ok"]:
                raise deep.DeepRunError("train", res)

        def predict_fn(d: Path, n_expected: int) -> List[Any]:
            return deep.predict(entries, cwd=d, data_dir=d / "eval", ckpt=d / "ckpt", out=d / "pred.json",
                                seed=seed, python=cfg.python, timeout=timeout, n_expected=n_expected)

        def fit(train, score_part, stop):
            d = run / f"e{n[0]}"
            n[0] += 1
            shutil.rmtree(d, ignore_errors=True)
            try:
                return deep.fit_rows(d, train, score_part, stop, train_fn=train_fn, predict_fn=predict_fn)
            finally:
                shutil.rmtree(d, ignore_errors=True)
        return fit

    def _fit(self, payloads: Dict[str, Any], *, seed: int, fidelity: str, run: Path,
             score_part: Optional[str] = None) -> Dict[str, Any]:
        """Score predictions of one candidate: one model per group trained on its training trials."""
        cfg, task = self._cfg(), self.ctx.task
        proto = resolve_protocol(getattr(cfg, "evaluation_protocol", "pooled_2way"))
        target_part = score_part or proto.selection_part
        plan = split_plan(self._es(), task=task, score_part=target_part)
        if self.ctx.kind == "classical":
            blocks = parse_recipe(cfg.recipe)
            fit = lambda tr, sc, _st: classical.fit_predict(blocks, tr, {"s": sc}, seed=seed)["s"]  # noqa: E731
            return fit_plan(payloads, self._es(), plan, task=task, fit=fit)
        frac = cfg.low_train_fraction if fidelity == "low" else 1.0
        fit = self._deep_fit(run, seed=seed, max_epochs=cfg.low_max_epochs if fidelity == "low" else None)
        try:
            return fit_plan(payloads, self._es(), plan, task=task, fit=fit, early_stop=True, train_fraction=frac)
        finally:
            shutil.rmtree(run, ignore_errors=True)

    def _evaluate(self, cand: Candidate, cdir: Path, *, seed: int, fidelity: str, phase: str,
                  round_no: Optional[int] = None) -> Dict[str, Any]:
        cid = cand_id(cdir)
        old = self.ledger.find(cid, seed, fidelity)
        if old is not None:
            return old
        row: Dict[str, Any] = {"cand_id": cid, "label": cand.label(), "choice": dict(cand.choice),
                               "phase": phase, "round": round_no, "seed": seed, "fidelity": fidelity}
        pre = run_preprocessing(cdir)
        row["preprocess_seconds"], row["cache_hit"] = pre.get("seconds"), bool(pre.get("cache_hit"))
        if pre["status"] != "ok":
            return self.ledger.append({**row, "status": "failed", "error": {
                "code": f"{pre.get('stage')}_failed", "traceback": pre.get("traceback"),
                "stderr_path": pre.get("stderr_path"), "failed_inputs": pre.get("failed_inputs")}})
        t0 = time.monotonic()
        try:
            res = self._fit(load_payloads(cdir), seed=seed, fidelity=fidelity,
                            run=cdir / "runs" / f"{fidelity}_s{seed}")
            task = self.ctx.task
            row.update(status="ok", score=score(task, res["y"], res["pred"]), n_train=res["n_train"],
                       n_test=res["n"], train_retention=res["retention"], predictions_sha=_sha_list(res["pred"]),
                       predictions=self._save_predictions(cid, fidelity, seed, res["ids"], res["y"], res["pred"]))
            if len(res["parts"]) > 1:       # within_session: one model and one test per session
                row["per_session"] = {p["group"]: score(task, p["y"], p["pred"]) for p in res["parts"]}
        except CandidateDataError as exc:
            row.update(status="invalid", error={"code": exc.code, "message": str(exc), **exc.details})
        except deep.DeepRunError as exc:
            row.update(status="failed", error=exc.summary())
        except Exception as exc:  # noqa: BLE001 — one failing candidate must not stop the search
            row.update(status="failed", error={"code": type(exc).__name__, "message": str(exc)[:500]})
        row["fit_seconds"] = round(time.monotonic() - t0, 2)
        return self.ledger.append(row)

    def _save_predictions(self, cid: str, fidelity: str, seed: int, ids: List[Any], y: Any, pred: Any) -> str:
        rel = f"{PREDICTIONS}/{cid}_{fidelity}_s{seed}.json"
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ids": [[str(f), int(t)] for f, t in ids], "y_true": list(map(_plain, y)),
                                    "y_pred": list(map(_plain, pred))}), encoding="utf-8")
        return rel

    def _predictions(self, cid: str, fidelity: str) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for r in self._ok_rows(cid, fidelity):
            if r.get("predictions") and (self.dir / r["predictions"]).is_file():
                out[int(r["seed"])] = json.loads((self.dir / r["predictions"]).read_text(encoding="utf-8"))
        return out

    def _ok_rows(self, cid: str, fidelity: str = "full") -> List[Dict[str, Any]]:
        return [r for r in self.ledger.rows
                if r.get("cand_id") == cid and r.get("fidelity") == fidelity and r.get("status") == "ok"]

    def _delta(self, cid: str, other: str, fidelity: str = "full") -> Optional[float]:
        """Test-score gain of ``cid`` over ``other``: the difference of their means over the seeds both ran."""
        a = {r["seed"]: float(r["score"]) for r in self._ok_rows(cid, fidelity)}
        b = {r["seed"]: float(r["score"]) for r in self._ok_rows(other, fidelity)}
        seeds = sorted(set(a) & set(b))
        if not seeds:
            return None
        return mean(a[s] for s in seeds) - mean(b[s] for s in seeds)

    def _prepare(self, cands: List[Candidate], deadline: Deadline) -> Optional[Dict[Candidate, Path]]:
        dirs = {c: self._dir(c) for c in cands}
        pending = [d for d in dict.fromkeys(dirs.values()) if not (d / "result.json").is_file()]
        w = max(1, self._cfg().workers)
        with ThreadPoolExecutor(max_workers=w) as pool:
            for i in range(0, len(pending), w):
                if deadline.passed():
                    return None
                list(pool.map(lambda d: run_preprocessing(d, parallel=w), pending[i:i + w]))
                _tick("preprocess", min(i + w, len(pending)), len(pending))
        return dirs

    def _scores(self, exclude_round: Optional[int] = None) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for r in self.ledger.rows:
            if (r.get("fidelity") == "full" and r.get("status") == "ok"
                    and (exclude_round is None or r.get("round") != exclude_round)):
                out.setdefault(r["cand_id"], []).append(float(r["score"]))
        return out

    def _ranking(self) -> List[Dict[str, Any]]:
        # ties go to the baseline: a change is only worth adopting when it scores higher;
        # a candidate that decodes nothing (``_ineligible``) ranks below the baseline whatever its score
        base = self._base_id()
        rows = []
        for cid, v in self._scores().items():
            why = self._ineligible(cid)
            rows.append({"cand_id": cid, "mean": mean(v), "n_seeds": len(v), **({"ineligible": why} if why else {})})
        return sorted(rows, key=lambda r: ("ineligible" in r, -r["mean"], r["cand_id"] != base, r["cand_id"]))

    def _leader(self, exclude_round: Optional[int] = None) -> Optional[str]:
        s = self._scores(exclude_round)
        if not s:
            return None
        base = self._base_id()
        return min(s, key=lambda cid: (self._ineligible(cid) is not None, -mean(s[cid]), cid != base, cid))

    def _ineligible(self, cid: str, fidelity: str = "full") -> Optional[str]:
        """Why a candidate cannot win (``collapsed`` / ``at_chance``) — ``signal_check`` on its own
        test predictions — or None. The baseline is always eligible: it is what the plan keeps."""
        if cid == self._base_id():
            return None
        sig = self._signal(cid, fidelity)
        if not sig.get("no_signal"):
            return None
        return "collapsed" if sig.get("collapsed") else "at_chance"

    def _candidates(self) -> Dict[str, Candidate]:
        space = self.space()
        out: Dict[str, Candidate] = {}
        for r in self.ledger.rows:
            if r.get("cand_id") and r["cand_id"] not in out:
                try:
                    out[r["cand_id"]] = space.combine(r.get("choice") or {})
                except SpaceError:
                    continue
        return out

    # ---------------------------------------------------------------- phases
    def run(self, deadline: Deadline) -> Dict[str, Any]:
        cfg = self._require_confirmed()
        self.check_frozen()
        self.es = self._load_es()
        space = self.space()
        base, bdir = space.baseline, self._dir(space.baseline)
        for i, seed in enumerate(cfg.seeds):
            if deadline.passed():
                return self._progress("baseline", "optimize_pipeline_for_decoder", i, len(cfg.seeds))
            _tick("baseline", i, len(cfg.seeds))
            row = self._evaluate(base, bdir, seed=seed, fidelity="full", phase="baseline")
            if row["status"] != "ok":
                raise SearchError("baseline_failed", "the decoder cannot be trained on the baseline",
                                  error=row.get("error"))
        if not cfg.ablation_done:
            cands = space.ablation()
            room = max(cfg.budget - 1, 0)
            todo, dropped = cands[:room], cands[room:]
            dirs = self._prepare(todo, deadline)
            if dirs is None:
                return self._progress("ablation_preprocessing", "optimize_pipeline_for_decoder")
            fid = "full" if self.ctx.kind == "classical" else "low"
            if fid == "low":
                self._evaluate(base, bdir, seed=SEED, fidelity="low", phase="ablation")
            for i, c in enumerate(todo):
                if deadline.passed():
                    return self._progress("ablation", "optimize_pipeline_for_decoder", i, len(todo))
                _tick("ablation", i, len(todo))
                self._evaluate(c, dirs[c], seed=SEED, fidelity=fid, phase="ablation")
            if fid == "low":
                base_low = self._signal(self._base_id(), "low")
                scored = []
                for c in todo:
                    r = self.ledger.find(cand_id(dirs[c]), SEED, "low")
                    if r and r.get("status") == "ok":
                        scored.append((cand_id(dirs[c]), float(r["score"])))
                if base_low.get("no_signal"):
                    # the cheap rung cannot tell candidates apart when its own baseline decodes nothing:
                    # every candidate gets the full run instead of a cut on noise
                    keep = {cid for cid, _ in scored}
                    cfg.low_fidelity_uninformative = {k: base_low.get(k) for k in (
                        "score", "chance_level", "collapsed", "top_prediction_share")}
                else:
                    # a cheap run that decodes nothing is no reason to promote it
                    keep = set(promote([s for s in scored if self._ineligible(s[0], "low") is None], cfg.eta))
                for c in todo:
                    if cand_id(dirs[c]) in keep:
                        if deadline.passed():
                            return self._progress("ablation_full", "optimize_pipeline_for_decoder")
                        self._evaluate(c, dirs[c], seed=SEED, fidelity="full", phase="ablation")
            cfg.ablation_done = True
            cfg.truncated = [c.label() for c in dropped]
            save_state(self.dir, cfg)
        # Values cut by the budget are listed in ``truncated``, not as table rows.
        table = [r for r in self._ablation_table() if r["status"] != "not_run"]
        budget_left = cfg.budget - len(self.ledger.candidates())
        nxt = "evaluate_candidates" if budget_left > 0 and any(r["improved"] for r in table) else "finalize_search"
        return {"status": "ablation_done", "next": nxt,
                "summary": self._summary("ablation_done", ablation=table, truncated=cfg.truncated,
                                         budget_left=budget_left)}

    def _ablation_table(self) -> List[Dict[str, Any]]:
        cfg, base_id = self._cfg(), self._base_id()
        return _report.ablation_table(
            self.space(), self.ledger, lambda c: "" if c.label() in cfg.truncated else self._id(c),
            deep=self.ctx.kind == "deep", delta=lambda cid, fid: self._delta(cid, base_id, fid),
            ineligible=self._ineligible)

    def combine(self, combos: Any, deadline: Deadline) -> Dict[str, Any]:
        cfg = self._require_confirmed()
        if not cfg.ablation_done:
            raise SearchError("ablation_not_done", "the single-factor ablation has not finished")
        self.check_frozen()
        self.es = self._load_es()
        space = self.space()
        cands: List[Candidate] = []
        rejected: List[Dict[str, Any]] = []
        for ch in combos if isinstance(combos, list) else []:
            if not isinstance(ch, dict) or not ch:
                rejected.append({"candidate": ch, "reason": "a candidate is a non-empty {dimension: value} object"})
                continue
            try:
                c = space.combine({str(k): str(v) for k, v in ch.items()})
            except SpaceError as exc:
                rejected.append({"candidate": ch, "reason": str(exc)})
                continue
            probs = problems(self.ctx, c)
            if probs:
                rejected.append({"candidate": ch, "problems": probs})
            elif c not in cands:
                cands.append(c)
        seen = set(self.ledger.candidates())
        room = max(cfg.budget - len(seen), 0)
        new = [c for c in cands if self._id(c) not in seen]
        over = new[room:]
        run = [c for c in cands if c not in over]
        round_no = cfg.round_no + 1
        before = self._leader(exclude_round=round_no)
        dirs = self._prepare(run, deadline)
        if dirs is None:
            return self._progress("combination_preprocessing", "evaluate_candidates")
        for i, c in enumerate(run):
            if deadline.passed():
                return self._progress("combination", "evaluate_candidates", i, len(run))
            self._evaluate(c, dirs[c], seed=SEED, fidelity="full", phase="combination", round_no=round_no)
        after = self._leader()
        run_ids = {self._id(c) for c in run}
        gain = self._delta(after, before) if after in run_ids and before else None
        gained = better(gain)
        cfg.round_no = round_no
        cfg.rounds_without_gain = 0 if gained else cfg.rounds_without_gain + 1
        save_state(self.dir, cfg)
        budget_left = cfg.budget - len(self.ledger.candidates())
        stop = budget_left <= 0 or cfg.rounds_without_gain >= cfg.patience
        base_id = self._base_id()
        results = []
        for c in run:
            r = self.ledger.find(self._id(c), SEED, "full") or {}
            delta = self._delta(self._id(c), base_id) if r.get("status") == "ok" else None
            results.append({"candidate": dict(c.choice), "cand_id": self._id(c), "status": r.get("status"),
                            "score": r.get("score"), "delta_vs_baseline": delta,
                            "improved": better(delta), "error": r.get("error")})
        return {"status": "round_done", "next": "finalize_search" if stop else "evaluate_candidates",
                "summary": {"status": "round_done", "round": round_no, "results": results, "rejected": rejected,
                            "over_budget": [c.label() for c in over], "new_leader": gained,
                            "rounds_without_gain": cfg.rounds_without_gain, "patience": cfg.patience,
                            "budget_left": budget_left}}

    def auto_combine(self, deadline: Deadline) -> Dict[str, Any]:
        """One round of engine-proposed combinations after the ablation (no LLM involved)."""
        cfg = self._require_confirmed()
        if cfg.round_no > 0:
            return {"status": "round_done", "next": "finalize_search", "summary": {"status": "round_done"}}
        room = max(cfg.budget - len(self.ledger.candidates()), 0)
        space = self.space()

        def clash(a: str, b: str) -> bool:
            try:
                return space.conflict(a, b)
            except SpaceError:
                return False
        combos, dropped = auto_combinations(self._ablation_table(), room=room, conflict=clash)
        if not combos:
            cfg.round_no = 1
            save_state(self.dir, cfg)
            return {"status": "round_done", "next": "finalize_search",
                    "summary": {"status": "round_done", "results": [], "auto": True, "over_budget": []}}
        out = self.combine(combos, deadline)
        if out["status"] == "round_done":
            out["summary"]["auto"] = True
            out["summary"]["over_budget"] = list(out["summary"].get("over_budget") or []) + [
                ", ".join(f"{k}={v}" for k, v in c.items()) for c in dropped]
            out["next"] = "finalize_search"
        return out

    def finalize(self, deadline: Deadline) -> Dict[str, Any]:
        cfg = self._require_confirmed()
        if not cfg.ablation_done:
            raise SearchError("ablation_not_done", "the single-factor ablation has not finished")
        if (self.dir / FINALIZED).is_file():
            rep = _report.load_report(self.ctx.work_dir)
            rep.setdefault("adopted", None)
            return {"status": "finalized", "next": "generate_code", "summary": rep}
        self.check_frozen()
        self.es = self._load_es()
        space = self.space()
        base_id = self._base_id()
        cands = self._candidates()
        top = [r["cand_id"] for r in self._ranking()
               if r["cand_id"] != base_id and "ineligible" not in r][: cfg.top_k]
        for cid in top:
            c = cands[cid]
            for seed in cfg.seeds:
                if deadline.passed():
                    return self._progress("recheck", "finalize_search")
                self._evaluate(c, self._dir(c), seed=seed, fidelity="full", phase="recheck")
        full_rank = self._ranking()
        ranking = [r for r in full_rank if r["cand_id"] in set(top) | {base_id}]
        best_id = ranking[0]["cand_id"]
        delta = self._delta(best_id, base_id) if best_id != base_id else 0.0
        adopt = best_id != base_id and better(delta)
        proto = resolve_protocol(getattr(cfg, "evaluation_protocol", "pooled_2way"))
        significance: Optional[Dict[str, Any]] = None
        if proto.require_significance and adopt:
            bp = self._predictions(base_id, "full")
            wp = self._predictions(best_id, "full")
            common_seeds = sorted(set(bp) & set(wp))
            if common_seeds:
                first_s = common_seeds[0]
                detail_pair = self._detail([base_id, best_id])
                significance = paired_significance_gate(
                    bp[first_s]["y_pred"],
                    wp[first_s]["y_pred"],
                    bp[first_s]["y_true"],
                    task=self.ctx.task,
                    per_group_base=(detail_pair.get(base_id) or {}).get("per_session"),
                    per_group_best=(detail_pair.get(best_id) or {}).get("per_session"),
                    alpha=float(getattr(cfg, "significance_alpha", 0.05)),
                )
                if not significance["significant"]:
                    adopt = False

        locked_eval: Optional[Dict[str, Any]] = None
        if proto.final_part:
            # Unlock locked_test ONCE exclusively for (baseline, selected_winner).
            winner_id = best_id if adopt else base_id
            eval_cids = [base_id] if winner_id == base_id else [base_id, winner_id]
            locked_scores: Dict[str, List[float]] = {}
            for cid in eval_cids:
                c = cands[cid]
                cdir = self._dir(c)
                pl = load_payloads(cdir)
                s_vals = []
                for seed in cfg.seeds:
                    res = self._fit(pl, seed=seed, fidelity="full",
                                    run=cdir / "runs" / f"locked_s{seed}",
                                    score_part=proto.final_part)
                    s_vals.append(float(score(self.ctx.task, res["y"], res["pred"])))
                locked_scores[cid] = s_vals
            base_test = mean(locked_scores[base_id])
            win_test = mean(locked_scores[winner_id])
            test_gain = win_test - base_test
            val_gain = float(delta) if adopt and delta is not None else 0.0
            locked_eval = {
                "protocol": proto.name,
                "final_part": proto.final_part,
                "baseline_locked_test": round(base_test, 5),
                "winner_locked_test": round(win_test, 5),
                "locked_test_gain": round(test_gain, 5),
                "val_gain": round(val_gain, 5),
                "optimism": round(val_gain - test_gain, 5),
                "evaluated_candidates": eval_cids,
            }

        rep = _report.build_report(ctx=self.ctx, cfg=cfg, space=space, ledger=self.ledger, eval_set=self.es,
                                   ranking=ranking, base_id=base_id, best_id=best_id, adopt=adopt,
                                   candidates=cands, delta=delta, ablation=self._ablation_table(),
                                   signal=self._signal(base_id), detail=self._detail([base_id, best_id]),
                                   ineligible=[r for r in full_rank if "ineligible" in r])
        rep["evaluation_protocol"] = proto.name
        if significance is not None:
            rep["significance"] = significance
            if not significance["significant"]:
                rep["adopt_blocked_reason"] = significance["reason"]
        if locked_eval is not None:
            rep["locked_test_evaluation"] = locked_eval
        self._adopt(rep, space, cands[best_id], adopt=adopt)
        rep["delivered"] = _report.delivered_scores(rep)
        _report.write_report(self.ctx.work_dir, rep, self.ledger.path)
        (self.dir / FINALIZED).write_text(json.dumps({"best": best_id, "adopt": adopt}), encoding="utf-8")
        return {"status": "finalized", "next": "generate_code", "summary": rep}

    def _signal(self, cid: str, fidelity: str = "full") -> Dict[str, Any]:
        """``signal_check`` on one candidate's test predictions of ``fidelity`` (all seeds)."""
        preds = self._predictions(cid, fidelity)
        if not preds:
            return {"no_signal": False}
        first = preds[min(preds)]
        return signal_check(first["y_true"], [p["y_pred"] for _s, p in sorted(preds.items())], task=self.ctx.task)

    def _detail(self, cids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Per candidate: the score of every seed, secondary scores and (within_session) per-session scores."""
        out: Dict[str, Dict[str, Any]] = {}
        for cid in dict.fromkeys(cids):
            rows = sorted(self._ok_rows(cid), key=lambda r: r["seed"])
            sec = [secondary_scores(self.ctx.task, p["y_true"], p["y_pred"])
                   for p in self._predictions(cid, "full").values()]
            d: Dict[str, Any] = {"per_seed": [float(r["score"]) for r in rows], **_mean_secondary(sec)}
            per_session: Dict[str, List[float]] = {}
            for r in rows:
                for g, v in (r.get("per_session") or {}).items():
                    per_session.setdefault(g, []).append(float(v))
            if per_session:
                d["per_session"] = {g: mean(v) for g, v in per_session.items()}
            out[cid] = d
        return out

    def _adopt(self, rep: Dict[str, Any], space: Space, best_c: Candidate, *, adopt: bool) -> None:
        """Write the winner into the plan (or keep the baseline), recording the outcome in the report."""
        steps, window = space.adopted_steps(dict(best_c.choice))
        rep["best"]["adopted_steps"], rep["best"]["adopted_window"] = steps, window
        rep["adopted"], rep["adopt_error"] = False, None
        if adopt:
            args = {"work_dir": str(self.ctx.work_dir), "steps": steps,
                    "revision_reason": f"decoder-guided search: {best_c.label()} (plan/search_report.json)"}
            if window != list(self.ctx.window):
                args["epoch_window"] = window
                args["epoch_window_basis"] = {"source": "user",
                                              "evidence": f"decoder-guided search: {best_c.label()}"}
            res = _revise(args)
            rep["adopted"] = bool(res.get("success"))
            if not res.get("success"):
                rep["adopt_error"] = str(res.get("error") or res.get("guard") or "revise_proposal failed")[:500]
