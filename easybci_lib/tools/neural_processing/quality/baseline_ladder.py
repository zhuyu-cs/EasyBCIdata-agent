"""Baseline ladder and anchored relative QC scoring for label-free research mode.

Single source of truth for comparing a proposed governance pipeline against
meaningful, registry-derived anchors rerun on the same raw representative file:
- ``passthrough``: empty step list (floor — proves processing adds value)
- ``textbook``: ``generic_defaults.generic_pipeline_defaults`` filtered by goal
- ``proven_best``: highest-scoring proven skill match (included when available)
- ``proposed``: the confirmed governance pipeline

Reuses ``preprocess.pipeline.preprocess``, ``quality.metrics.compute_qc_metrics``,
and ``quality.physiological_fidelity.compute_spectral_fidelity`` — zero custom
executors, zero modality literals.
"""
from __future__ import annotations

import copy
import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from easybci_lib.tools.neural_processing.preprocess.analysis_goals import (
    REGISTRY as GOAL_REGISTRY,
    get_qc_weights,
)
from easybci_lib.tools.neural_processing.preprocess.generic_defaults import (
    generic_pipeline_defaults,
)
from easybci_lib.tools.neural_processing.preprocess.operator_vocab import (
    engine_operators,
    step_to_string,
)
from easybci_lib.tools.neural_processing.quality.expected_effects import (
    verify_expected_effects,
)
from easybci_lib.tools.neural_processing.quality.metrics import (
    _multi_segment_welch_psd,
    compute_qc_metrics,
)
from easybci_lib.tools.neural_processing.quality.physiological_fidelity import (
    compute_spectral_fidelity,
)

LADDER_FILENAME = "baseline_ladder.json"
SCORE_VERSION = 2


def _filter_engine_steps(steps: Iterable[Any], *, analysis_goal: str) -> List[str]:
    """Keep steps runnable by ``preprocess.pipeline.preprocess`` and allowed by *analysis_goal*."""
    allowed_ops = set(engine_operators())
    spec = GOAL_REGISTRY.get((analysis_goal or "").strip().lower())
    allow_ica = True if spec is None else bool(spec.allow_ica)
    out: List[str] = []
    for s in steps or []:
        tok = step_to_string(s)
        if not tok:
            continue
        op = tok.split(":", 1)[0].strip().lower()
        if op not in allowed_ops:
            continue
        if op == "ica" and not allow_ica:
            continue
        out.append(tok)
    return out


def build_ladder_members(
    proposed_steps: Iterable[Any],
    *,
    fingerprint: Optional[Dict[str, Any]] = None,
    analysis_goal: str = "generic",
    proven_steps: Optional[Iterable[Any]] = None,
) -> List[Dict[str, Any]]:
    """Construct the ordered baseline ladder members purely from single sources of truth."""
    fp = dict(fingerprint or {})
    textbook_raw = generic_pipeline_defaults(fp).get("steps") or []
    # Clamp textbook bandpass high edge below Nyquist so any sampling rate (e.g. 10 Hz optical
    # up to 30 kHz electrophysiology) yields a valid textbook baseline without modality names.
    fs = float(fp.get("frequency_hz") or fp.get("frequency") or 0.0)
    textbook_adapted: List[str] = []
    for st in _filter_engine_steps(textbook_raw, analysis_goal=analysis_goal):
        op, _, param = st.partition(":")
        if fs > 0 and op == "notch":
            try:
                if float(param) >= 0.45 * fs:
                    continue
            except ValueError:
                pass
        if fs > 0 and op == "bandpass" and "," in param:
            lo_s, hi_s = param.split(",", 1)
            try:
                lo_v = float(lo_s) if lo_s else 0.0
                hi_v = float(hi_s) if hi_s else 0.45 * fs
                nyq_cap = round(0.45 * fs, 3)
                if hi_v >= nyq_cap:
                    hi_v = nyq_cap
                if lo_v >= hi_v:
                    lo_v = round(0.05 * hi_v, 4)
                st = f"bandpass:{lo_v:g},{hi_v:g}"
            except ValueError:
                pass
        textbook_adapted.append(st)

    members: List[Dict[str, Any]] = [
        {"name": "passthrough", "steps": []},
        {"name": "textbook", "steps": textbook_adapted},
    ]
    if proven_steps:
        p_steps = _filter_engine_steps(proven_steps, analysis_goal=analysis_goal)
        if p_steps:
            members.append({"name": "proven_best", "steps": p_steps})
    members.append({
        "name": "proposed",
        "steps": _filter_engine_steps(proposed_steps, analysis_goal=analysis_goal),
    })
    return members


_COMPONENT_TIE_TOL: Dict[str, float] = {
    "snr": 0.5,
    "artifact": 0.02,
    "retention": 0.05,
    "consistency": 0.02,
}


def _spectral_cleanliness_gain_db(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    bw_ret: float,
) -> float:
    """Scale-invariant, modality-free cleanliness gain (dB) over passthrough.

    Combines three universal noise-reduction signals from the Welch PSD:
    1. DC / ultra-low drift suppression (relative to core broadband power);
    2. Narrowband interference peak suppression (any bin >= 6 dB above its
       local flanking median in ``before``);
    3. Upper-Nyquist high-frequency noise rejection relative to core power.
    Positive gain is scaled by ``bw_ret`` so destructive over-filtering cannot
    manufacture artificial cleanliness gain.
    """
    fb, pb = _multi_segment_welch_psd(before, fs_before)
    fa, pa = _multi_segment_welch_psd(after, fs_after)
    if fb.size < 16 or fa.size < 16:
        return 0.0

    # Interpolate onto common frequency grid up to shared Nyquist
    f_max = min(float(fb[-1]), float(fa[-1]))
    common = fb <= f_max
    if int(np.sum(common)) < 16:
        return 0.0
    f = fb[common]
    pb_c = pb[common]
    pa_c = np.interp(f, fa, pa)

    peak_b = float(np.max(pb_c))
    peak_a = float(np.max(pa_c))
    if peak_b <= 0.0 or peak_a <= 0.0:
        return 0.0
    eps_b = max(1e-35, 1e-12 * peak_b)
    eps_a = max(1e-35, 1e-12 * peak_a)
    db_b = 10.0 * np.log10(pb_c + eps_b)
    db_a = 10.0 * np.log10(pa_c + eps_a)

    f_nyq = max(f_max, 1e-6)
    core_mask = (f >= 0.015 * f_nyq) & (f <= 0.35 * f_nyq)
    if not core_mask.any():
        core_mask = f > f[1]
    core_b = float(np.median(db_b[core_mask]))
    core_a = float(np.median(db_a[core_mask]))

    # 1. DC / ultra-low drift suppression (lowest 2 bins relative to core)
    low_mask = f <= max(2.0 * float(f[1] - f[0]), 0.004 * f_nyq)
    if low_mask.any():
        drift_b = float(np.max(db_b[low_mask])) - core_b
        drift_a = float(np.max(db_a[low_mask])) - core_a
        drift_drop = float(np.clip(drift_b - drift_a, -10.0, 30.0))
    else:
        drift_drop = 0.0

    # 2. Narrowband spectral peak suppression (auto-detected >= 6 dB above local median)
    n_bins = f.size
    half_w = max(3, min(10, n_bins // 30))
    spike_drops: List[float] = []
    for i in range(half_w + 1, n_bins - half_w):
        flank_idx = list(range(i - half_w, i - 1)) + list(range(i + 2, i + half_w + 1))
        if not flank_idx:
            continue
        loc_b = float(np.median(db_b[flank_idx]))
        prom_b = float(db_b[i] - loc_b)
        if prom_b >= 6.0:
            loc_a = float(np.median(db_a[flank_idx]))
            prom_a = float(db_a[i] - loc_a)
            spike_drops.append(float(np.clip(prom_b - prom_a, -10.0, 30.0)))
    has_spikes = len(spike_drops) > 0
    spike_drop = float(np.mean(spike_drops)) if has_spikes else 0.0

    # 3. High-frequency noise rejection (upper Nyquist tail relative to core)
    hf_mask = (f >= 0.55 * f_nyq) & (f <= 0.95 * f_nyq)
    if hf_mask.any():
        hf_b = float(np.median(db_b[hf_mask])) - core_b
        hf_a = float(np.median(db_a[hf_mask])) - core_a
        hf_drop = float(np.clip(hf_b - hf_a, -10.0, 30.0))
    else:
        hf_drop = 0.0

    if has_spikes:
        raw_gain = 0.35 * drift_drop + 0.40 * spike_drop + 0.25 * hf_drop
    else:
        raw_gain = 0.55 * drift_drop + 0.45 * hf_drop
    return float(raw_gain * bw_ret) if raw_gain > 0.0 else float(raw_gain)


def _raw_components(
    before: np.ndarray,
    after: np.ndarray,
    fs_before: float,
    fs_after: float,
    ch_before: List[str],
    ch_after: List[str],
) -> Dict[str, Any]:
    """Compute absolute QC + spectral-fidelity components for one ladder member."""
    m = compute_qc_metrics(
        before, after, fs_before, fs_after,
        channels_before=ch_before, channels_after=ch_after,
    )
    spec = compute_spectral_fidelity(before, after, fs_before, fs_after)
    bw_ret = float(spec.get("bandwidth_retention", 1.0)) if spec.get("applicable") else 1.0
    spec_score = float(spec.get("score", 1.0)) if spec.get("applicable") else 1.0
    over_flags = list(spec.get("flags") or [])

    snr_vals = list(m.snr_improvement_db.values())
    raw_snr_gain = float(np.mean(snr_vals)) if snr_vals else 0.0
    effective_snr_gain = _spectral_cleanliness_gain_db(
        before, after, fs_before, fs_after, bw_ret
    )

    artifact_clean = float(1.0 - min(1.0, m.artifact_residual_ratio))
    # Anchor retention on in-band spectral fidelity + bandwidth retention so
    # legitimate removal of large drift/mains does not penalize clean outputs
    # relative to passthrough, while narrowband over-cleaning drops sharply.
    retention = float(0.60 * spec_score + 0.40 * bw_ret)
    consistency = float(m.consistency_after)

    return {
        "components": {
            "snr": round(effective_snr_gain, 5),
            "artifact": round(artifact_clean, 5),
            "retention": round(retention, 5),
            "consistency": round(consistency, 5),
        },
        "absolute": {
            "legacy_score": round(float(m.overall_score), 4),
            "legacy_grade": m.grade,
            "avg_snr_improvement_db": round(raw_snr_gain, 4),
            "effective_snr_gain_db": round(effective_snr_gain, 4),
            "artifact_residual_ratio": round(float(m.artifact_residual_ratio), 4),
            "waveform_correlation": round(float(m.waveform_correlation), 4),
            "variance_retention": round(float(m.variance_retention), 4),
            "spectral_correlation": round(float(m.spectral_correlation), 4),
            "bandwidth_retention": round(bw_ret, 4),
            "spectral_fidelity_score": round(spec_score, 4),
            "consistency_after": round(consistency, 4),
            "over_cleaning_flags": over_flags,
        },
    }


def _anchor_scores(
    member_entries: List[Dict[str, Any]],
    weights: Dict[str, float],
) -> None:
    """Populate relative percentile-anchored scores across all valid ladder members."""
    valid = [e for e in member_entries if e.get("status") == "ok"]
    if not valid:
        return
    keys = ("snr", "artifact", "retention", "consistency")
    n = len(valid)
    per_comp: Dict[str, List[float]] = {}
    for k in keys:
        vals = [float(e["components"][k]) for e in valid]
        tol = _COMPONENT_TIE_TOL.get(k, 1e-6)
        spread = max(vals) - min(vals)
        if n <= 1 or spread <= tol:
            per_comp[k] = [0.5] * n
        else:
            ranks: List[float] = []
            for v in vals:
                less = sum(1 for x in vals if x < v - tol)
                eq = sum(1 for x in vals if abs(x - v) <= tol)
                # Mid-rank percentile mapped to [0, 1]
                r = (less + 0.5 * (eq - 1)) / (n - 1)
                ranks.append(float(r))
            per_comp[k] = ranks

    for idx, entry in enumerate(valid):
        comp_scores = {k: round(per_comp[k][idx], 4) for k in keys}
        weighted = sum(comp_scores[k] * weights[k] for k in keys)
        entry["anchored_components"] = comp_scores
        entry["anchored_score"] = round(float(weighted), 4)

    # Apply over-cleaning integrity cap: a member that triggers spectral_collapse
    # cannot score above passthrough (destroying broadband neural signal is worse than no-op).
    pt = next((e for e in valid if e["name"] == "passthrough"), None)
    pt_score = float(pt["anchored_score"]) if pt is not None else 0.5
    for entry in valid:
        if entry["name"] == "passthrough":
            continue
        flags = (entry.get("absolute") or {}).get("over_cleaning_flags") or []
        if "spectral_collapse" in flags:
            bw = float((entry.get("absolute") or {}).get("bandwidth_retention", 0.5))
            capped = min(float(entry["anchored_score"]) * max(0.1, bw), max(0.0, pt_score - 0.05))
            entry["anchored_score"] = round(capped, 4)
            entry["over_cleaning_penalty"] = "spectral_collapse"


def evaluate_baseline_ladder(
    data_dict: Optional[Dict[str, Any]],
    proposed_steps: Iterable[Any],
    *,
    analysis_goal: str = "generic",
    fingerprint: Optional[Dict[str, Any]] = None,
    proven_steps: Optional[Iterable[Any]] = None,
    source_file: str = "",
    expected_effects: Optional[Iterable[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the baseline ladder on one representative raw file and return anchored comparison."""
    weights = get_qc_weights(analysis_goal)
    if data_dict is None or data_dict.get("data") is None:
        return {
            "score_version": SCORE_VERSION,
            "unanchored": True,
            "reason": "raw_representative_data_unavailable",
            "analysis_goal": analysis_goal,
            "qc_weights": weights,
            "source_file": source_file,
            "members": [],
            "beats_passthrough": None,
            "must_present": False,
        }

    from easybci_lib.tools.neural_processing.preprocess.pipeline import preprocess

    before_arr = np.asarray(data_dict["data"], dtype=np.float32).copy()
    fs_before = float(data_dict.get("frequency") or 0.0)
    ch_before = list(data_dict.get("channels") or [])

    fp = dict(fingerprint or {})
    fp.setdefault("n_channels", int(before_arr.shape[0]) if before_arr.ndim >= 2 else 1)
    fp.setdefault("frequency_hz", fs_before)

    member_defs = build_ladder_members(
        proposed_steps,
        fingerprint=fp,
        analysis_goal=analysis_goal,
        proven_steps=proven_steps,
    )

    entries: List[Dict[str, Any]] = []
    proposed_after: Optional[np.ndarray] = None
    proposed_fs = fs_before

    for mdef in member_defs:
        name = mdef["name"]
        steps = list(mdef["steps"])
        try:
            if not steps:
                after_arr = before_arr.copy()
                fs_after = fs_before
                ch_after = list(ch_before)
            else:
                res = preprocess(copy.deepcopy(data_dict), steps=steps)
                after_arr = np.asarray(res["data"], dtype=np.float32)
                fs_after = float(res.get("frequency") or fs_before)
                ch_after = list(res.get("channels") or ch_before)
            if name == "proposed":
                proposed_after = after_arr
                proposed_fs = fs_after
            comp = _raw_components(before_arr, after_arr, fs_before, fs_after, ch_before, ch_after)
            entries.append({
                "name": name,
                "steps": steps,
                "status": "ok",
                **comp,
            })
        except Exception as exc:  # noqa: BLE001
            entries.append({
                "name": name,
                "steps": steps,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:300],
            })

    _anchor_scores(entries, weights)

    by_name = {e["name"]: e for e in entries}
    pt = by_name.get("passthrough")
    tb = by_name.get("textbook")
    pr = by_name.get("proposed")
    pb = by_name.get("proven_best")

    unanchored = not (pt and pt.get("status") == "ok" and pr and pr.get("status") == "ok")
    beats_passthrough: Optional[bool] = None
    delta_vs_passthrough: Optional[float] = None
    delta_vs_textbook: Optional[float] = None
    if not unanchored and pt is not None and pr is not None:
        pt_s = float(pt["anchored_score"])
        pr_s = float(pr["anchored_score"])
        delta_vs_passthrough = round(pr_s - pt_s, 4)
        # Empty proposed pipeline never beats passthrough.
        beats_passthrough = bool(pr.get("steps")) and (pr_s > pt_s + 1e-6)
        if tb is not None and tb.get("status") == "ok":
            delta_vs_textbook = round(pr_s - float(tb["anchored_score"]), 4)

    effects_report: Optional[Dict[str, Any]] = None
    if expected_effects and proposed_after is not None:
        effects_report = verify_expected_effects(
            before_arr, proposed_after, fs_before, proposed_fs, expected_effects
        )

    comparison = {
        "before": {
            "label": "passthrough",
            "steps": [],
            "anchored_score": pt.get("anchored_score") if pt else None,
        },
        "after": {
            "label": "proposed",
            "steps": pr.get("steps") if pr else [],
            "anchored_score": pr.get("anchored_score") if pr else None,
        },
        "textbook": {
            "label": "textbook",
            "steps": tb.get("steps") if tb else [],
            "anchored_score": tb.get("anchored_score") if tb else None,
        } if tb else None,
        "proven_best": {
            "label": "proven_best",
            "steps": pb.get("steps") if pb else [],
            "anchored_score": pb.get("anchored_score") if pb else None,
        } if pb else None,
        "delta_vs_passthrough": delta_vs_passthrough,
        "delta_vs_textbook": delta_vs_textbook,
        "beats_passthrough": beats_passthrough,
    }

    return {
        "score_version": SCORE_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "unanchored": unanchored,
        "analysis_goal": analysis_goal,
        "qc_weights": weights,
        "source_file": source_file,
        "members": entries,
        "comparison": comparison,
        "beats_passthrough": beats_passthrough,
        "delta_vs_passthrough": delta_vs_passthrough,
        "delta_vs_textbook": delta_vs_textbook,
        "expected_effects": effects_report,
        "expectation_missed": (effects_report or {}).get("expectation_missed") or [],
        "must_present": not unanchored,
    }


def save_baseline_ladder(work_dir: Path | str, ladder: Dict[str, Any]) -> Path:
    out = Path(work_dir) / "plan" / LADDER_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ladder, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_baseline_ladder(work_dir: Path | str) -> Optional[Dict[str, Any]]:
    p = Path(work_dir) / "plan" / LADDER_FILENAME
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def render_ladder_markdown(ladder: Optional[Dict[str, Any]]) -> str:
    """Render ``## Relative to Baseline Ladder`` table for README / final answer."""
    if not ladder or ladder.get("unanchored"):
        return ""
    lines = [
        "## Relative to Baseline Ladder",
        "",
        f"- Source file: `{ladder.get('source_file') or 'representative'}` · "
        f"Goal: `{ladder.get('analysis_goal')}` · Score version: `{ladder.get('score_version')}`",
        "",
        "| Member | Anchored Score | SNR Δ (dB) | Artifact Residual | Waveform Corr | Bandwidth Ret. | Steps |",
        "|--------|---------------:|-----------:|------------------:|--------------:|---------------:|-------|",
    ]
    for m in ladder.get("members") or []:
        if m.get("status") != "ok":
            continue
        ab = m.get("absolute") or {}
        steps_s = ", ".join(m.get("steps") or []) or "(none)"
        lines.append(
            f"| {m['name']} | {m.get('anchored_score', 0.0):.3f} | "
            f"{ab.get('avg_snr_improvement_db', 0.0):+.2f} | "
            f"{ab.get('artifact_residual_ratio', 0.0):.3f} | "
            f"{ab.get('waveform_correlation', 0.0):.3f} | "
            f"{ab.get('bandwidth_retention', 0.0):.3f} | `{steps_s}` |"
        )
    lines.append("")
    d_pt = ladder.get("delta_vs_passthrough")
    d_tb = ladder.get("delta_vs_textbook")
    verdict = "beats passthrough" if ladder.get("beats_passthrough") else "does NOT beat passthrough"
    summary_line = f"- Verdict: **proposed {verdict}**"
    if d_pt is not None:
        summary_line += f" (vs passthrough: `{d_pt:+.3f}`"
        if d_tb is not None:
            summary_line += f", vs textbook: `{d_tb:+.3f}`"
        summary_line += ")"
    lines.append(summary_line)
    missed = ladder.get("expectation_missed") or []
    if missed:
        lines.append(f"- Expected-effect warnings (`expectation_missed`): {len(missed)} item(s)")
    lines.append("")
    return "\n".join(lines)
