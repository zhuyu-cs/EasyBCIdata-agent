"""Search space of decoder-guided search, generated from the confirmed plan.

Every step of the plan is a source of changes, read from the operator
parameter table (``preprocess/op_params.py``):

* ``<op>@<n>`` — step n left out (``off``), or replaced by another member of
  its class (``reference`` / ``ocular`` / ``line_noise``);
* ``<op>@<n>.<param>`` — one parameter of step n moved to its neighbours (by
  kind: ×½ / ×2 for frequencies and durations, smaller steps for thresholds),
  plus the values the decoder's profile and its reference preprocessing name;
* ``<op>.<param>`` — the same for a step the plan leaves to the executor's
  defaults (``resample`` at the native rate, trial rejection in ``reject_epochs``);
* ``+<class>`` — a member of a class the plan has none of;
* ``window`` — the epoch window shifted / stretched.

Applicability is read, never named: operator skills (modalities, forbidden
goals), ``analysis_goals``, ``ocular_policy``, the data itself; every candidate
then passes the runnable-operator gate, the algorithm's input contract and
the label-fit red line before it is run. What is not searched says why.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Tuple

from easybci_lib.tools.neural_processing.codegen.generator import _enforce_clean_output
from easybci_lib.tools.neural_processing.decoder.contract import check_contract
from easybci_lib.tools.neural_processing.decoder.profile import contract_value, fixed_window_s
from easybci_lib.tools.neural_processing.decoder.search.context import SearchContext
from easybci_lib.tools.neural_processing.preprocess import op_params as P
from easybci_lib.tools.neural_processing.preprocess.eog_reference import resolve_eog_reference
from easybci_lib.tools.neural_processing.preprocess.ocular_policy import assess_ocular_multi
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
    LABEL_FIT_OPS, check_runnable, step_to_string)

OFF = "off"
NONE = "none"
WINDOW = "window"
# A step the plan leaves out but the executor runs with defaults anyway (trial rejection is on
# unless switched off) or that leaves the data unchanged (no resampling = the native rate).
_IMPLICIT = ("resample", "reject_epochs")
_KIND_ORDER = {"step": 0, "param": 1, "add": 2, "window": 3}

Steps = List[str]
Window = List[float]


class SpaceError(ValueError):
    """A dimension or value that is not part of the search space."""


@dataclass(frozen=True)
class Candidate:
    steps: Tuple[str, ...]
    window: Tuple[float, float]
    choice: Tuple[Tuple[str, str], ...] = ()

    def label(self) -> str:
        return ", ".join(f"{d}={v}" for d, v in self.choice) or "baseline"


@dataclass
class Dimension:
    name: str
    base: str
    values: List[str]
    rejected: List[Dict[str, Any]]
    kind: str                            # step | param | add | window
    op: Optional[str] = None
    cls: Optional[str] = None
    slot: Optional[str] = None           # "s<n>" for step n of the plan, the operator for an implicit step
    param: Optional[P.Param] = field(default=None, repr=False)
    sources: Dict[str, str] = field(default_factory=dict)   # value → profile | reference | recommended

    @property
    def group(self) -> str:
        """The plan step (or class / window) this dimension belongs to."""
        return self.name.split(".", 1)[0]

    def matches(self, token: str) -> bool:
        return matches(self.to_dict(), token)

    def describe(self, value: str) -> str:
        step = f"step {self.slot[1:]} " if self.slot and self.slot.startswith("s") else ""
        if self.kind == "window":
            return f"epoch window {self.base} → {value} s"
        if self.kind == "add":
            return f"add {value}"
        if self.kind == "param":
            return f"{step}{self.op} {self.param.name if self.param else ''}: {self.base} → {value}"
        if not step:                                   # a step the plan leaves to its defaults
            return f"{self.op}: {value}"
        return f"{step}{self.base} → {'removed' if value == OFF else value}"

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "base": self.base, "values": self.values,
                "rejected": self.rejected, "group": self.group, "op": self.op, "class": self.cls,
                **({"sources": self.sources} if self.sources else {})}


def matches(dim: Dict[str, Any], token: str) -> bool:
    """A requested dimension: its full name, its step (``car@6``), its operator (``bandpass``) or
    its class (``reference`` / ``ocular`` / ``line_noise``); ``window`` for the epoch window."""
    t = str(token).strip()
    return bool(t) and t in (dim.get("name"), dim.get("group"), dim.get("op"), dim.get("class"))


def _op(step: str) -> str:
    return P.split_step(step)[0]


def _num(token: Optional[str]) -> Optional[float]:
    parsed = P.parse_number(token)
    return parsed[0] if parsed else None


# --- what the data and the plan say -------------------------------------------------------------

def _bounds(ctx: SearchContext) -> Dict[str, float]:
    rates = [_num(P.split_step(s)[1][0]) for s in ctx.steps if _op(s) == "resample" and P.split_step(s)[1]]
    rates = [r for r in rates if r]
    final = rates[-1] if rates else ctx.native_sfreq
    lowpass = [_num(P.split_step(s)[1][1]) for s in ctx.steps
               if _op(s) == "bandpass" and len(P.split_step(s)[1]) > 1]
    lowpass = [h for h in lowpass if h]
    return {"nyquist": 0.45 * final if final else 0.0, "native_sfreq": ctx.native_sfreq,
            "band_floor": 2.5 * max(lowpass) if lowpass else 0.0, "n_channels": float(ctx.n_channels or 0)}


def _facts(ctx: SearchContext) -> Dict[str, bool]:
    fp = ctx.report.get("fingerprint") or {}
    unpositioned = fp.get("unpositioned_channels")
    names = [str(c["name"]) for c in ctx.report.get("channel_stats") or [] if isinstance(c, dict) and c.get("name")]
    return {"positions": any(_op(s) == "set_montage" for s in ctx.steps) or unpositioned == [],
            "eog_channel": bool(names) and resolve_eog_reference(names)["source"] == "eog_channel"}


def _line_noise_hz(ctx: SearchContext) -> Optional[float]:
    peak = (ctx.report.get("psd_summary") or {}).get("power_line_peak_hz")
    return float(peak) if isinstance(peak, (int, float)) and peak > 0 else None


@dataclass
class _Env:
    ctx: SearchContext
    bounds: Dict[str, float]
    facts: Dict[str, bool]
    ocular: Dict[str, Any]

    def unusable(self, step: str) -> Optional[str]:
        """Why ``step`` cannot be swapped in or added here, or None."""
        op = _op(step)
        why = P.op_applicability(op, modality=self.ctx.modality, goal=self.ctx.goal)
        if why:
            return f"{op}: {why}"
        missing = [n for n in P.OP_PARAMS[op].needs if not self.facts.get(n)]
        if missing:
            return f"{op} needs {', '.join(missing)}"
        if P.class_of(op) == "ocular":
            if self.ocular.get("exempt"):
                return f"ocular removal does not apply ({self.ocular['exempt']})"
            if not self.ocular.get("reference"):
                return "no EOG or frontal channel to remove ocular artifacts with"
        return None


def _profile_values(ctx: SearchContext, op: str, step: str) -> Dict[str, List[Tuple[str, str]]]:
    """``{param: [(value, source)]}`` the decoder's profile and reference preprocessing name for ``op``."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    spec = P.OP_PARAMS.get(op)
    if spec is None:
        return out
    named = {p.name: p for p in spec.params}
    if len(P.split_step(step)[1]) > len(named) and named:
        # extra tokens route the step to some channels; the profile speaks of the whole input
        return out
    if op == "bandpass":
        band = contract_value(ctx.profile, "band_hz")
        if band:
            out.setdefault("lo", []).append((str(band[0]), "profile"))
            out.setdefault("hi", []).append((str(band[1]), "profile"))
    if op == "resample":
        rate = contract_value(ctx.profile, "sfreq_hz")
        if rate:
            out.setdefault("sfreq", []).append((str(rate), "profile"))
    for ref in ctx.profile.get("reference_preprocessing") or []:
        rs = step_to_string(ref.get("step") if isinstance(ref, dict) else ref) or ""
        if _op(rs) != op:
            continue
        for name, p in named.items():
            v = P.get_value(rs, p)
            if v is not None:
                out.setdefault(name, []).append((v, "reference"))
    return out


# --- dimensions ---------------------------------------------------------------------------------

def _recommended(env: _Env, cls: Optional[str]) -> Optional[str]:
    """The operator ``ocular_policy`` recommends for this data, for the ocular class."""
    rec = env.ocular.get("recommended") if cls == "ocular" else None
    return _op(str(rec)) if rec else None


def _param_dim(env: _Env, name: str, op: str, slot: str, step: str, p: P.Param) -> Any:
    if p.unless and P.has_key(step, p.unless):
        return f"{p.name} is not used in this mode of {op}"
    cur = P.get_value(step, p)
    base = cur if cur is not None else p.default
    if base is None:
        return f"{p.name} is not set; the executor does without it"
    sources: Dict[str, str] = {}
    if p.kind == "choice":
        avail = {v for v, mod in p.modules if importlib.util.find_spec(mod) is None}
        values = [v for v in p.values if v.lower() != base.lower() and v not in avail]
    else:
        parsed = P.parse_number(base)
        if parsed is None:
            return f"{p.name}={base} is decided when the pipeline runs"
        x, unit = parsed
        values = [P.format_number(v, integer=p.integer, unit=unit) for v in P.neighbours(p, x, env.bounds)]
        for v, src in _profile_values(env.ctx, op, step).get(p.name, []):
            pv = P.parse_number(v)
            if pv is None:
                continue
            hi = env.bounds.get(p.hi) if isinstance(p.hi, str) else p.hi
            fv = P.format_number(pv[0], integer=p.integer, unit=unit)
            if (not hi or pv[0] < float(hi)) and fv not in values and pv[0] != x:
                values.insert(0, fv)
                sources[fv] = src
    if not values:
        return f"{p.name}={base}: no neighbouring value within its bounds"
    parsed = P.parse_number(base)
    base_id = P.format_number(parsed[0], integer=p.integer, unit=parsed[1]) if parsed else base
    return Dimension(name, base_id, [base_id] + values, [], "param", op=op, slot=slot, param=p, sources=sources)


def _step_dims(env: _Env, idx: int, step: str, skipped: Dict[str, str]) -> List[Dimension]:
    op = _op(step)
    group = f"{op}@{idx}"
    spec = P.OP_PARAMS.get(op)
    if spec is None:
        skipped[group] = "not a runnable operator"
        return []
    dims: List[Dimension] = []
    cls = P.class_of(op)
    if spec.optional:
        others = [c for c in (P.CLASSES[cls].candidates if cls else ()) if _op(c) != op]
        swaps = [c for c in others if not env.unusable(c)]
        why_not = [w for w in (env.unusable(c) for c in others) if w]
        if why_not:
            skipped[f"{group} swap"] = "; ".join(dict.fromkeys(why_not))
        rec = _recommended(env, cls)
        swaps.sort(key=lambda v: _op(v) != rec)
        dims.append(Dimension(group, step, [step, OFF] + swaps, [], "step", op=op, cls=cls, slot=f"s{idx}",
                              sources={v: "recommended" for v in swaps if _op(v) == rec}))
    for p in spec.params:
        d = _param_dim(env, f"{group}.{p.name}", op, f"s{idx}", step, p)
        if isinstance(d, str):
            skipped[f"{group}.{p.name}"] = d
        else:
            dims.append(d)
    if not dims:
        skipped[group] = "kept: the data needs it as it is" if not spec.optional else "no alternative"
    return dims


def _implicit_dims(env: _Env, skipped: Dict[str, str]) -> List[Dimension]:
    ctx, dims = env.ctx, []
    present = {_op(s) for s in ctx.steps}
    for op in _IMPLICIT:
        if op in present:
            continue
        why = P.op_applicability(op, modality=ctx.modality, goal=ctx.goal)
        if why:
            skipped[op] = why
            continue
        spec = P.OP_PARAMS[op]
        if op == "resample":
            if ctx.native_sfreq <= 0:
                skipped[op] = "unknown sampling rate"
                continue
            step = f"resample:{P.format_number(ctx.native_sfreq)}"
        else:
            step = op
            dims.append(Dimension(op, NONE, [NONE, OFF], [], "step", op=op, slot=op))
        for p in spec.params:
            d = _param_dim(env, f"{op}.{p.name}", op, op, step, p)
            if isinstance(d, str):
                skipped[f"{op}.{p.name}"] = d
            else:
                dims.append(d)
    return dims


def _add_dims(env: _Env, skipped: Dict[str, str]) -> List[Dimension]:
    ctx, dims = env.ctx, []
    present = {_op(s) for s in ctx.steps}
    for cls, c in P.CLASSES.items():
        if present & c.members:
            continue
        name = f"+{cls}"
        if cls == "line_noise":
            peak = _line_noise_hz(ctx)
            edges = [_num(P.split_step(s)[1][1]) for s in ctx.steps
                     if _op(s) == "bandpass" and len(P.split_step(s)[1]) > 1]
            if peak is None:
                skipped[name] = "no power-line peak in the recording"
                continue
            if edges and all(e and e < peak for e in edges):
                skipped[name] = f"the band-pass already ends below the {P.format_number(peak)} Hz line noise"
                continue
        why_not = [w for w in (env.unusable(cand) for cand in c.candidates) if w]
        adds = [cand for cand in c.candidates if not env.unusable(cand)]
        if not adds:
            skipped[name] = "; ".join(dict.fromkeys(why_not)) or "no member applies"
            continue
        rec = _recommended(env, cls)
        adds.sort(key=lambda v: _op(v) != rec)
        dims.append(Dimension(name, NONE, [NONE] + adds, [], "add", cls=cls,
                              sources={v: "recommended" for v in adds if _op(v) == rec}))
    return dims


def _window_dim(ctx: SearchContext) -> Dimension:
    a, b = ctx.window
    length = b - a
    d = max(0.1 * length, round(0.25 * length, 2))
    if fixed_window_s(ctx.profile):
        wins = [(a, b), (a + d, b + d), (a - d, b - d)]
    else:
        wins = [(a, b), (a + d, b), (a, b - d), (a, b + d)]
    ids = list(dict.fromkeys(f"{P.format_number(x)}~{P.format_number(y)}" for x, y in wins
                             if y - x >= 0.25 * length))
    return Dimension(WINDOW, ids[0], ids, [], "window")


def _priority(d: Dimension, ocular_flagged: bool) -> int:
    """Evidence first: a value named by the profile / reference preprocessing / ocular policy, or the
    ocular class when ocular artifacts are flagged ``must_present``; then plan order."""
    if d.sources or (ocular_flagged and d.cls == "ocular"):
        return 0
    return 1


# --- applying a choice --------------------------------------------------------------------------

def _mark_mode(step: str) -> str:
    if _op(step) != "reject_bad_segments":
        return step
    toks = [t.strip() for t in P.split_step(step)[1] if t.strip()]
    toks = ["action=mark" if t.lower() in ("drop", "action=drop", "action=remove", "action=excise") else t
            for t in toks]
    return "reject_bad_segments:" + ",".join(toks) if toks else "reject_bad_segments"


def _insert_at(slots: List[List[Any]], c: P.OpClass) -> int:
    ops = [(_op(s[1]) if s[1] else "") for s in slots]
    if not c.after and not c.before:
        # before the first step that is not structural
        return next((i for i, o in enumerate(ops) if o and P.OP_PARAMS.get(o, P._STRUCTURAL).optional), len(ops))
    pos = max((i + 1 for i, o in enumerate(ops) if o in c.after), default=0)
    first_before = next((i for i, o in enumerate(ops) if o in c.before), None)
    return min(pos, first_before) if first_before is not None else pos


def problems(ctx: SearchContext, cand: Candidate) -> List[Dict[str, Any]]:
    """Why a candidate may not run (empty = runnable)."""
    out: List[Dict[str, Any]] = []
    for p in check_runnable(list(cand.steps)):
        out.append({"guard": "non_runnable_steps", "step": p.get("step"), "reason": p.get("reason")})
    block = check_contract(list(cand.steps), ctx.profile, epoch_window=list(cand.window),
                           analysis_goal=ctx.goal, **ctx.contract_kwargs())
    for v in block.get("violations") or []:
        out.append({"guard": "algorithm_contract", **v})
    for s in cand.steps:
        why = P.step_problem(s)
        if why:
            out.append({"guard": "parameters", "step": s, "reason": why})
    lf = [s for s in cand.steps if _op(s) in LABEL_FIT_OPS]
    if lf:
        out.append({"guard": "label_fit", "steps": lf,
                    "reason": "reads trial labels; the search can only run it fitted on the training "
                              "split, which no executor supports"})
    return out


@dataclass
class Space:
    ctx: SearchContext
    dimensions: List[Dimension]
    skipped: Dict[str, str]
    notes: List[str]
    baseline: Candidate = field(init=False)

    def __post_init__(self) -> None:
        self.baseline = self.combine({})

    def _dim(self, name: str) -> Dimension:
        for d in self.dimensions:
            if d.name == name:
                return d
        raise SpaceError(f"{name!r} is not a searched dimension; searched: {[d.name for d in self.dimensions]}")

    def conflict(self, a: str, b: str) -> bool:
        """Two dimensions that cannot both change: the same step removed / replaced and edited."""
        da, db = self._dim(a), self._dim(b)
        return da.slot is not None and da.slot == db.slot and "step" in (da.kind, db.kind)

    def _apply(self, choice: Dict[str, str], *, mark: bool) -> Tuple[Steps, Window, List[Tuple[str, str]]]:
        for name in choice:
            self._dim(name)
        picked = [(self._dim(n), str(v)) for n, v in choice.items()]
        for d, v in picked:
            if v not in d.values:
                raise SpaceError(f"{d.name}={v} is not a value of the space; values: {d.values}")
        picked = [(d, v) for d, v in picked if v != d.base]
        names = [d.name for d, _ in picked]
        for a, b in combinations(names, 2):
            if self.conflict(a, b):
                raise SpaceError(f"{a} and {b} change the same step")
        # slot = [slot id, step or None (removed), locked (replaced / switched off)]
        slots: List[List[Any]] = [[f"s{i}", s, False] for i, s in enumerate(self.ctx.steps, 1)]
        window = list(self.ctx.window)
        order = {d.name: i for i, d in enumerate(self.dimensions)}
        for d, v in sorted(picked, key=lambda dv: (_KIND_ORDER[dv[0].kind], order[dv[0].name])):
            slot = next((s for s in slots if s[0] == d.slot), None)
            if d.kind == "window":
                x, y = v.split("~")
                window = [float(x), float(y)]
            elif d.kind == "add":
                if d.cls is None:
                    raise SpaceError(f"{d.name} names no operator class")
                slots.insert(_insert_at(slots, P.CLASSES[d.cls]), [None, v, True])
            elif d.kind == "step":
                if slot is None:                                    # an implicit step switched off
                    slots.append([d.slot, f"{d.op}:{v}", True])
                else:
                    slot[1], slot[2] = (None if v == OFF else v), True
            else:
                if d.param is None or d.op is None:
                    raise SpaceError(f"{d.name} names no parameter")
                if slot is None:                                    # an implicit step given a value
                    slots.append([d.slot, P.set_value(d.op, d.param, v), False])
                else:
                    slot[1] = P.set_value(str(slot[1]), d.param, v)
        steps = [s[1] for s in slots if s[1]]
        if mark:
            steps = [_mark_mode(s) for s in steps]
        steps = _enforce_clean_output(steps, analysis_goal=self.ctx.goal, final_channels=self.ctx.final_channels)
        picked_out = sorted(((d.name, v) for d, v in picked), key=lambda nv: order[nv[0]])
        return [s for s in (step_to_string(x) for x in steps) if s], window, picked_out

    def combine(self, choice: Dict[str, str]) -> Candidate:
        steps, window, picked = self._apply(choice, mark=True)
        return Candidate(tuple(steps), (float(window[0]), float(window[1])), tuple(picked))

    def adopted_steps(self, choice: Dict[str, str]) -> Tuple[Steps, Window]:
        """The confirmed plan with ``choice`` applied, as it is delivered (span excision kept)."""
        steps, window, _ = self._apply(choice, mark=False)
        return steps, [float(window[0]), float(window[1])]

    def ablation(self) -> List[Candidate]:
        return [self.combine({d.name: v}) for d in self.dimensions for v in d.values if v != d.base]

    def hull(self) -> Tuple[float, float]:
        wins = [self.baseline.window] + [c.window for c in self.ablation()]
        return min(w[0] for w in wins), max(w[1] for w in wins)

    def describe(self, name: str, value: str) -> str:
        return self._dim(name).describe(value)

    def to_dict(self) -> Dict[str, Any]:
        return {"dimensions": [d.to_dict() for d in self.dimensions], "skipped": self.skipped,
                "notes": self.notes, "baseline": {"steps": list(self.baseline.steps),
                                                  "epoch_window": list(self.baseline.window)}}


def auto_combinations(table: List[Dict[str, Any]], *, room: int,
                      conflict: Optional[Callable[[str, str], bool]] = None
                      ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Combinations of the single changes that scored above the baseline.

    The best value of each such dimension; every compatible pair and the
    largest compatible set (greedy by gain), the largest summed single-change
    gain first, cut at ``room``. Returns ``(to_run, dropped)``.
    """
    clash = conflict or (lambda _a, _b: False)
    best: Dict[str, Dict[str, Any]] = {}
    for r in table:
        if not r.get("improved") or r.get("delta_vs_baseline") is None:
            continue
        cur = best.get(r["dimension"])
        if cur is None or float(r["delta_vs_baseline"]) > float(cur["delta_vs_baseline"]):
            best[r["dimension"]] = r
    if len(best) < 2:
        return [], []
    gain: Dict[str, float] = {d: float(best[d]["delta_vs_baseline"]) for d in best}
    dims: List[str] = sorted(best)
    sets: List[Tuple[str, ...]] = [c for c in combinations(dims, 2) if not clash(*c)]
    picked: List[str] = []
    for d in sorted(dims, key=lambda x: (-gain[x], x)):
        if not any(clash(d, o) for o in picked):
            picked.append(d)
    if len(picked) > 2:
        sets.append(tuple(sorted(picked)))
    scored = sorted(dict.fromkeys(sets), key=lambda c: (-sum(gain[d] for d in c), c))
    combos = [{d: str(best[d]["value"]) for d in c} for c in scored]
    room = max(int(room), 0)
    return combos[:room], combos[room:]


def build_space(ctx: SearchContext, dimensions: Optional[List[str]] = None) -> Space:
    notes = [f"{s} runs as action=mark during the search: excising spans would change the scored trials"
             for s in ctx.steps if _mark_mode(s) != s]
    skipped: Dict[str, str] = {}
    ocular = assess_ocular_multi(ctx.work_dir, list(ctx.steps), analysis_goal=ctx.goal,
                                 modality=ctx.modality, fallback_report=ctx.report or None)
    env = _Env(ctx, _bounds(ctx), _facts(ctx), ocular)
    dims: List[Dimension] = []
    for i, step in enumerate(ctx.steps, 1):
        dims += _step_dims(env, i, step, skipped)
    dims += _implicit_dims(env, skipped) + _add_dims(env, skipped) + [_window_dim(ctx)]
    flagged = bool(ocular.get("must_present"))
    dims = sorted(dims, key=lambda d: _priority(d, flagged))       # stable: plan order within a rank
    if dimensions:
        wanted = [str(t) for t in dimensions]
        for d in [d for d in dims if not any(d.matches(t) for t in wanted)]:
            skipped[d.name] = "not requested"
        dims = [d for d in dims if any(d.matches(t) for t in wanted)]
    space = Space(ctx, [], skipped, notes)
    seen = {(space.baseline.steps, space.baseline.window)}
    for d in dims:
        space.dimensions.append(d)
        for vid in list(d.values):
            if vid == d.base:
                continue
            try:
                cand = space.combine({d.name: vid})
            except SpaceError as exc:
                d.values.remove(vid)
                d.rejected.append({"value": vid, "problems": [{"guard": "space", "reason": str(exc)}]})
                continue
            probs = problems(ctx, cand)
            if probs:
                d.values.remove(vid)
                d.rejected.append({"value": vid, "problems": probs})
            elif (cand.steps, cand.window) in seen:
                d.values.remove(vid)                    # the same pipeline as another change: run it once
            else:
                seen.add((cand.steps, cand.window))
        if len(d.values) < 2:
            space.dimensions.remove(d)
            skipped[d.name] = ("every alternative was rejected" if d.rejected
                               else "no alternative changes the pipeline")
    base_probs = problems(ctx, space.baseline)
    if base_probs:
        notes.append(f"the confirmed plan itself fails a check: {base_probs}")
    return space
