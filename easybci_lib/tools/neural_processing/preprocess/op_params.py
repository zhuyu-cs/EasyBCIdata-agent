"""Parameters of every runnable operator, as its executor reads them.

The single source of what decoder-guided search may change in a step:

* ``optional`` — the step may be left out. A structural step keeps the data
  readable, aligned or consistent across files and is never touched.
* ``params`` — the numbers and choices worth trying: the executor's slot
  (``pos`` = n-th bare token, ``key`` = ``key=value`` token, ``token`` = a
  bare choice token anywhere), its default, and a ``kind`` that sets how far a
  neighbour lies (``KIND_FACTORS``: relative steps, no modality constants).
  Bounds may name a quantity known only at run time (``BOUND_NAMES``).
* ``CLASSES`` — operators doing one job, so a member may replace another, or
  be added when the plan has none; ``after`` / ``before`` place an added one.

Which modality and analysis goal an operator applies to is read from its skill
frontmatter (``SKILLS_INDEX.yaml``) and ``analysis_goals`` by
``op_applicability`` — never listed here. A new executor needs one entry;
``tests/operators/test_op_params_invariants.py`` keeps this table, the
executors and ``step_to_string`` in agreement.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from easybci_lib.tools.neural_processing.preprocess import analysis_goals
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
    BAD_CHANNEL_HANDLERS, LINE_NOISE_OPS, OCULAR_OPS, REFERENCE_OPS)

# Neighbours of a value, as factors of it: frequencies, durations, counts and
# amplitudes halve / double; thresholds in SD (z) units and physical ratios move less.
KIND_FACTORS: Dict[str, Tuple[float, ...]] = {
    "freq": (0.5, 2.0), "duration": (0.5, 2.0), "count": (0.5, 2.0), "amplitude": (0.5, 2.0),
    "length": (0.5, 2.0), "threshold": (0.75, 1.5), "ratio": (0.8, 1.25), "choice": (),
}
# Bounds resolved from the plan and the data by the search:
#   nyquist — 0.45 × the sampling rate the data ends at; native_sfreq — the recording's rate;
#   band_floor — 2.5 × the highest low-pass edge of the plan (0 without one); n_channels.
BOUND_NAMES = ("nyquist", "native_sfreq", "band_floor", "n_channels")
# Facts about the data the search derives: sensor positions are known (a montage step or
# no unpositioned channel), a recorded EOG channel exists.
DATA_FACTS = ("positions", "eog_channel")


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    pos: Optional[int] = None
    key: Optional[str] = None
    aliases: Tuple[str, ...] = ()
    token: bool = False
    default: Optional[str] = None
    lo: Any = None                       # number or a BOUND_NAMES entry; values must exceed it
    hi: Any = None                       # number or a BOUND_NAMES entry; values must stay below it
    integer: bool = False
    values: Tuple[str, ...] = ()         # kind == "choice"
    unless: Tuple[str, ...] = ()         # not searched when one of these keys is set (another mode)
    modules: Tuple[Tuple[str, str], ...] = ()   # (choice, python module it needs; else the executor falls back)

    @property
    def keys(self) -> Tuple[str, ...]:
        return ((self.key,) if self.key else ()) + self.aliases


@dataclass(frozen=True)
class OpSpec:
    optional: bool
    params: Tuple[Param, ...] = ()
    needs: Tuple[str, ...] = ()          # data facts (DATA_FACTS) a swapped-in or added step needs
    ordered: Tuple[Tuple[str, str], ...] = ()   # (a, b): when both are set, a < b


@dataclass(frozen=True)
class OpClass:
    members: frozenset
    candidates: Tuple[str, ...]          # step strings that run without user-given arguments
    after: frozenset = field(default_factory=frozenset)
    before: frozenset = field(default_factory=frozenset)


_STRUCTURAL = OpSpec(optional=False)
_FILTERS = frozenset({"bandpass", "detrend"}) | LINE_NOISE_OPS

OP_PARAMS: Dict[str, OpSpec] = {
    # --- loading, channel set, alignment: keep the data readable and comparable
    "fill_nan": _STRUCTURAL, "set_montage": _STRUCTURAL, "pick_channels": _STRUCTURAL,
    "equalize_channels": _STRUCTURAL, "drop_nondata_channels": _STRUCTURAL, "mark_bads": _STRUCTURAL,
    "drop_bads": _STRUCTURAL, "interpolate_bads": _STRUCTURAL, "crop": _STRUCTURAL,
    "reject_by_labels": _STRUCTURAL, "derive_bipolar_channel": _STRUCTURAL,
    "detect_artifact_spans": _STRUCTURAL, "interpolate_artifact": _STRUCTURAL,
    "overlap_regression": _STRUCTURAL, "optical_density": _STRUCTURAL, "ctf_grad_comp": _STRUCTURAL,
    "detect_bads": OpSpec(False, (Param("k", "threshold", key="k", default="10", lo=1),)),
    # --- filters (the mains frequency is a fact of the recording, not a choice)
    "bandpass": OpSpec(True, (Param("lo", "freq", pos=0, lo=0, hi="nyquist"),
                              Param("hi", "freq", pos=1, lo=0, hi="nyquist")), ordered=(("lo", "hi"),)),
    "notch": OpSpec(True), "zapline": OpSpec(True), "comb_filter": OpSpec(True),
    "detrend": OpSpec(True, (Param("mode", "choice", pos=0, default="linear", values=("linear", "constant")),)),
    "smooth": OpSpec(True, (Param("method", "choice", pos=0, default="boxcar", values=("boxcar", "gauss")),
                            Param("win_ms", "duration", key="win_ms", default="50", lo=0))),
    "resample": OpSpec(False, (Param("sfreq", "freq", pos=0, default="256", lo="band_floor",
                                     hi="native_sfreq"),)),
    # --- re-reference
    "car": OpSpec(True), "bipolar_ref": OpSpec(True), "mastoid_reference": OpSpec(True),
    "reref_channels": OpSpec(True),
    "common_median_ref": OpSpec(True, (Param("mode", "choice", pos=0, default="global",
                                             values=("global", "shank")),)),
    "laplacian_ref": OpSpec(True, (Param("knn", "count", pos=0, default="4", lo=2, hi="n_channels",
                                         integer=True),), needs=("positions",)),
    # --- artifacts
    "ica": OpSpec(True, (Param("method", "choice", token=True, default="fastica",
                               values=("fastica", "infomax", "picard"), modules=(("picard", "picard"),)),)),
    "regression_eog": OpSpec(True),
    "ssp_eog": OpSpec(True, (Param("n_eeg", "count", pos=0, default="1", lo=0, hi="n_channels", integer=True),),
                      needs=("eog_channel",)),
    "ssp_ecg": OpSpec(True, (Param("n_eeg", "count", pos=0, default="1", lo=0, hi="n_channels", integer=True),)),
    "asr": OpSpec(True, (Param("k", "threshold", pos=0, default="20", lo=1),)),
    "clip": OpSpec(True, (Param("max_abs", "amplitude", pos=0, lo=0, unless=("sd",)),
                          Param("sd", "threshold", key="sd", lo=0))),
    "reject_bad_segments": OpSpec(True, (
        Param("k", "threshold", key="k", aliases=("mad", "z"), default="10", lo=1,
              unless=("thr", "threshold", "amp")),
        Param("pad", "duration", key="pad", aliases=("pad_s", "padding"), default="0.25", lo=0))),
    "reject_epochs": OpSpec(True, (
        Param("z", "threshold", key="z", aliases=("z_single", "single", "z_thresh", "z_threshold", "threshold"),
              default="5.0", lo=1),
        Param("multi", "threshold", key="multi", aliases=("z_multi",), default="3.5", lo=1))),
    # --- scaling and epochs
    "scale": OpSpec(True, (Param("method", "choice", pos=0, default="robust",
                                 values=("robust", "zscore", "minmax")),)),
    "minmax_scale": OpSpec(True),
    "baseline_correct": OpSpec(True, (Param("mode", "choice", pos=0, default="mean", values=("mean", "median")),)),
    # --- spikes, MEG, fNIRS
    "threshold_spike": OpSpec(False, (Param("k", "threshold", pos=0, default="5.0", lo=1),)),
    "mua_binning": OpSpec(False, (Param("bin_ms", "duration", pos=0, default="25", lo=0),)),
    "unit_qc": OpSpec(True, (
        Param("max_isi_viol", "ratio", key="max_isi_viol", default="0.05", lo=0, hi=1),
        Param("min_presence", "ratio", key="min_presence", default="0.5", lo=0, hi=1),
        Param("max_amp_cutoff", "ratio", key="max_amp_cutoff", default="0.1", lo=0, hi=1),
        Param("action", "choice", key="action", default="mark", values=("mark", "filter")),
    )),
    "maxwell_filter": OpSpec(True),
    "modified_beer_lambert": OpSpec(False, (Param("ppf", "ratio", pos=0, default="6", lo=1),)),
    "short_separation_regression": OpSpec(True, (Param("max_dist", "length", pos=0, default="0.01", lo=0),)),
}

CLASSES: Dict[str, OpClass] = {
    # an added line-noise filter goes before the first step that is not structural
    "line_noise": OpClass(LINE_NOISE_OPS, ("notch:auto", "zapline:auto")),
    # ocular removal before any re-reference (ocular_policy warns otherwise)
    "ocular": OpClass(OCULAR_OPS, ("ica", "regression_eog:auto", "ssp_eog"),
                      after=_FILTERS | BAD_CHANNEL_HANDLERS, before=REFERENCE_OPS),
    "reference": OpClass(REFERENCE_OPS, ("car", "laplacian_ref", "bipolar_ref:auto"),
                         after=_FILTERS | BAD_CHANNEL_HANDLERS | OCULAR_OPS),
}


def class_of(op: str) -> Optional[str]:
    return next((name for name, c in CLASSES.items() if op in c.members), None)


# --- applicability: skill frontmatter + analysis goals ---

_INDEX = Path(__file__).resolve().parent.parent / "SKILLS_INDEX.yaml"


@lru_cache(maxsize=1)
def _skill_index() -> Dict[str, Dict[str, Any]]:
    """``{operator: {"modalities": [...], "forbidden": [...]}}`` from the operator skills."""
    try:
        doc = yaml.safe_load(_INDEX.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for groups in (doc.get("layers") or {}).values():
        for entries in (groups or {}).values():
            for e in entries or []:
                op = str(e.get("step_string") or "").split(":", 1)[0].strip()
                if op and op not in out:
                    out[op] = {"modalities": [str(m).lower() for m in e.get("modalities") or []],
                               "forbidden": list(e.get("analysis_goal_forbidden") or [])}
    return out


def op_applicability(op: str, *, modality: str, goal: str) -> Optional[str]:
    """Why ``op`` does not apply to this modality and goal, or None.

    Reads the operator skill's declared modalities and forbidden goals, the
    goal's per-operator overrides and ``allow_ica``. An operator without a
    skill entry is not ruled out.
    """
    entry = _skill_index().get(op) or {}
    mods = entry.get("modalities") or []
    if mods and str(modality).lower() not in mods:
        return f"its skill applies to {', '.join(mods)}, not {modality}"
    if goal in (entry.get("forbidden") or []) or analysis_goals.is_op_forbidden(op, goal):
        return f"not allowed for analysis goal {goal}"
    spec = analysis_goals.REGISTRY.get(goal)
    if op == "ica" and spec is not None and not spec.allow_ica:
        return f"analysis goal {goal} does not allow ICA"
    return None


# --- reading and writing one parameter of a step string ---

_NUM = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-zµ]*)\s*$")


def split_step(step: str) -> Tuple[str, List[str]]:
    op, _, param = str(step).partition(":")
    return op.strip(), ([t.strip() for t in param.split(",")] if param.strip() else [])


def _join(op: str, toks: List[str]) -> str:
    while toks and toks[-1] == "":
        toks = toks[:-1]
    return f"{op}:{','.join(toks)}" if toks else op


def _kv(tok: str) -> Optional[Tuple[str, str]]:
    if "=" not in tok:
        return None
    k, _, v = tok.partition("=")
    return k.strip().lower(), v.strip()


def get_value(step: str, p: Param) -> Optional[str]:
    """The parameter's token in ``step``; None when the step leaves it to the default."""
    _op, toks = split_step(step)
    if p.token:
        return next((t for t in toks if t.lower() in p.values), None)
    if p.keys:
        for t in toks:
            kv = _kv(t)
            if kv and kv[0] in p.keys:
                return kv[1]
        return None
    bare = [t for t in toks if _kv(t) is None]
    if p.pos is not None and p.pos < len(bare) and bare[p.pos] != "":
        return bare[p.pos]
    return None


def has_key(step: str, keys: Tuple[str, ...]) -> bool:
    _op, toks = split_step(step)
    return any((_kv(t) or ("",))[0] in keys for t in toks)


def set_value(step: str, p: Param, value: str) -> str:
    """``step`` with the parameter set to ``value`` (earlier positional slots keep theirs)."""
    op, toks = split_step(step)
    if p.token:
        idx = next((i for i, t in enumerate(toks) if t.lower() in p.values), None)
        if idx is None:
            return _join(op, [value] + toks)
        toks[idx] = value
        return _join(op, toks)
    if p.keys:
        for i, t in enumerate(toks):
            kv = _kv(t)
            if kv and kv[0] in p.keys:
                toks[i] = f"{kv[0]}={value}"
                return _join(op, toks)
        return _join(op, toks + [f"{p.key}={value}"])
    if p.pos is None:                       # a parameter with no slot: nothing to fill
        return _join(op, toks + [value])
    bare_idx = [i for i, t in enumerate(toks) if _kv(t) is None]
    while len(bare_idx) <= p.pos:
        slot = len(bare_idx)
        prev = next((q for q in OP_PARAMS.get(op, _STRUCTURAL).params if q.pos == slot), None)
        toks.append(prev.default if prev is not None and prev.default is not None and slot < p.pos else "")
        bare_idx.append(len(toks) - 1)
    toks[bare_idx[p.pos]] = value
    return _join(op, toks)


def parse_number(token: Optional[str]) -> Optional[Tuple[float, str]]:
    """``"250uV"`` → ``(250.0, "uV")``; None for a non-numeric token (``auto``)."""
    m = _NUM.match(str(token or ""))
    return (float(m.group(1)), m.group(2)) if m else None


def format_number(x: float, *, integer: bool = False, unit: str = "") -> str:
    """Three significant digits, never in exponent form (``0.005``, ``6000``)."""
    if integer:
        return f"{int(round(x))}{unit}"
    r = Decimal(f"{float(x):.3g}").normalize()
    s = format(r, "f")
    return f"{s}{unit}"


def step_problem(step: str) -> Optional[str]:
    """A parameter combination the executor refuses (``ordered`` pairs), or None."""
    op, _toks = split_step(step)
    spec = OP_PARAMS.get(op)
    if spec is None:
        return None
    named = {p.name: p for p in spec.params}
    for a, b in spec.ordered:
        va, vb = parse_number(get_value(step, named[a])), parse_number(get_value(step, named[b]))
        if va and vb and not va[0] < vb[0]:
            return f"{step}: {a} must be below {b}"
    return None


def neighbours(p: Param, value: float, bounds: Dict[str, float]) -> List[float]:
    """Values one step away (``KIND_FACTORS``) inside the parameter's bounds."""
    lo = bounds.get(p.lo, 0.0) if isinstance(p.lo, str) else p.lo
    hi = bounds.get(p.hi) if isinstance(p.hi, str) else p.hi
    out: List[float] = []
    for f in KIND_FACTORS.get(p.kind, ()):
        v = round(value * f) if p.integer else float(format_number(value * f))
        if lo is not None and not v > float(lo):
            continue
        if hi is not None and hi and not v < float(hi):
            continue
        if v != value and v not in out:
            out.append(v)
    return out
