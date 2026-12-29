"""Single source of truth for the mini-repo layout contract.

Every checker, fixer, tool schema, and skill.md renderer that touches the
work_dir layout MUST read from ``CANONICAL`` (or ``resolve_for_goal(...)``
when it needs goal-conditional flags). Do not re-declare these constants
elsewhere — grep for ``layout_spec.CANONICAL`` when adding a new consumer.

Consumers:

- ``contract_check.py``       layout contract issues
- ``layout_repair.py``        detect + fix
- ``neural_tools.py``         verify_and_repair hook
- ``services/gateway/run.py`` verify_and_repair hook
- ``export/finalize.py``      verify_and_repair on finalize
- ``repair_layout`` tool      schema derives required paths
- ``pipeline`` SKILL.md       Step 12 references CANONICAL
- every reader of the generated scripts — through code_dir() / rel_code() / work_dir_of()

Any new consumer must be added here so we can grep the surface later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

try:
    from easybci_lib.tools.neural_processing.preprocess.analysis_goals import (
        REGISTRY as _GOAL_REGISTRY,
    )
except Exception:  # noqa: BLE001 - registry import must never break layout_spec
    _GOAL_REGISTRY = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LayoutSpec:
    """Immutable structural contract for a preprocessed mini-repo."""

    required_dirs: tuple[str, ...] = ("plan", "code", "preprocessed_output")
    required_files: tuple[str, ...] = ("README.md",)
    plan_files_required: tuple[str, ...] = (
        "proposal.json",
        "reasoning.md",
        "pipeline_record.json",
    )
    plan_files_optional: tuple[str, ...] = (
        "goal.json",
        "config.yaml",
        "web_evidence.json",
        "web_evidence_snapshot.json",
        "input_ref.json",
        "repair_report.json",
        "provenance.json",
        "baseline_ladder.json",
    )
    code_files_always: tuple[str, ...] = (
        "pipeline.py",
        "qc.py",
        "run.py",
        "requirements.txt",
    )
    code_files_conditional: Mapping[str, str] = field(default_factory=lambda: {
        "vis.py": "produces_figures",
        "build_ai_ready.py": "produces_ai_ready",
    })
    preproc_halves: tuple[str, ...] = (
        "preprocessed_output/preprocessed",
        "preprocessed_output/AI_ready",
    )
    figures_root: str = "preprocessed_output/figures"
    qc_root: str = "preprocessed_output/QC_out"
    code_root: str = "code"
    preprocessing_subdir: str = "preprocessing"
    validation_subdir: str = "decoder_validation"
    validation_files: tuple[str, ...] = ("validate.py", "split.json", "inputs.json", "README.md")
    forbidden_paths: tuple[str, ...] = (
        "code/middle_process",
        "code/preprocessing/middle_process",
    )
    filename_disallowed_chars: tuple[str, ...] = (" ",)
    preprocessed_ext_allowed: tuple[str, ...] = (".nwb", ".json")
    ai_ready_ext_allowed: tuple[str, ...] = (".pkl", ".h5", ".parquet", ".csv")
    figures_ext_allowed: tuple[str, ...] = (".png",)
    transient_top_level: tuple[str, ...] = ("middle_process",)
    # What stays in middle_process/ after a successful export: the run's state
    # (confirm marker, routing table, inspection, decoder profile, search
    # ledger / split / test read). The delivered scripts read the routing
    # table, and revise_proposal continues a finished run from this state.
    # Everything else (archived code, candidate pipelines, scratch) is removed.
    middle_process_state: tuple[str, ...] = (
        "proposal.confirmed", "proposal.staged.json", "inputs_routing.json", "inspection_report.json",
        "inspect", "dataset_qc.json", "dataset_survey.json", "excluded_inputs.json",
        "governance_audit.json", "governance_scope.json", "probes",
        "algorithm_profile.staged.json", "algorithm_research.json", "revision_history.jsonl",
        "batch_memory_plan.json", "format_downgrade.json", "search",
    )
    # Kept as well: the per-file trial decisions code/decoder_validation/ splits from.
    middle_process_state_globs: tuple[str, ...] = ("trial_rejection__*.json",)
    # Inside middle_process/search/: candidate pipelines and the smoke run (the bulk).
    search_scratch_globs: tuple[str, ...] = ("cand_*", "smoke")


@dataclass(frozen=True)
class ResolvedLayoutSpec:
    """LayoutSpec with goal-conditional fields flattened to concrete tuples."""

    base: LayoutSpec
    analysis_goal: str
    code_files_required: tuple[str, ...]
    produces_figures: bool
    produces_ai_ready: bool


CANONICAL = LayoutSpec()

# First line of the README layout_repair writes when a run has none; a build
# that finds it has not written the real README yet.
README_STUB_HEADING = "# Auto-generated stub"


def is_middle_process_state(name: str) -> bool:
    """Whether a top-level ``middle_process/`` entry is run state (kept after export)."""
    import fnmatch
    return name in CANONICAL.middle_process_state or any(
        fnmatch.fnmatch(name, g) for g in CANONICAL.middle_process_state_globs)


def revised_since_export(work_dir) -> bool:
    """True when ``revise_proposal`` changed the confirmed plan after the last export.

    Such a work dir is a finished run being continued, not a new request:
    it is not archived to ``_runN`` and its next export rebuilds everything.
    """
    wd = Path(work_dir)
    try:
        marker = json.loads((wd / "middle_process" / "proposal.confirmed").read_text(encoding="utf-8"))
        record = json.loads((wd / "plan" / "pipeline_record.json").read_text(encoding="utf-8"))
        revised, exported = str(marker.get("revised_at") or ""), str(record.get("exported_at") or "")
    except (OSError, ValueError, AttributeError):
        return False
    return bool(revised) and revised > exported


def readme_is_stub(work_dir) -> bool:
    """README.md missing or still layout_repair's placeholder."""
    try:
        text = (Path(work_dir) / "README.md").read_text(encoding="utf-8")
    except OSError:
        return True
    return text.lstrip().startswith(README_STUB_HEADING)


def is_finalized_clean_repo(work_dir) -> bool:
    """True when *work_dir* is an already-exported, pruned clean repo.

    A clean delivered repo has a non-stub ``README.md``, ``plan/reasoning.md``
    (with auxiliary ``plan/*`` files pruned), generated ``pipeline.py``,
    populated ``preprocessed_output/``, and no ``middle_process/`` directory.
    """
    wd = Path(work_dir)
    if not wd.is_dir():
        return False
    if (wd / "middle_process").exists():
        return False
    if (wd / "plan" / "pipeline_record.json").is_file():
        return False
    reasoning = wd / "plan" / "reasoning.md"
    try:
        if not reasoning.is_file() or reasoning.stat().st_size == 0:
            return False
    except OSError:
        return False
    if readme_is_stub(wd):
        return False
    if not (code_dir(wd) / "pipeline.py").is_file():
        return False
    preproc = wd / "preprocessed_output"
    if not preproc.is_dir():
        return False
    return any(
        (wd / sub).is_dir() and any((wd / sub).iterdir())
        for sub in CANONICAL.preproc_halves
    )


def resolve_for_goal(
    analysis_goal: str | None,
    deliverables: "list[str] | None" = None,
) -> ResolvedLayoutSpec:
    """Return a ResolvedLayoutSpec with conditional files/flags flattened.

    Unknown or missing goals fall back to the safe default (no figures /
    no AI_ready), matching ``generic`` semantics. This is the same fallback
    ``check_contract`` already uses.

    ``deliverables`` (when provided) is the SOURCE OF TRUTH for the AI-ready
    expectation — it OVERRIDES the goal's legacy ``produces_ai_ready`` hint.
    This is what decouples "does the method usually want epochs" (goal) from
    "did the user actually ask for AI-ready this run" (deliverables). When
    ``deliverables`` is None (legacy callers), we fall back to the goal hint so
    behaviour is unchanged.
    """
    goal = (analysis_goal or "").strip() or "generic"

    produces_figures = False
    produces_ai_ready = False
    if _GOAL_REGISTRY is not None:
        spec = _GOAL_REGISTRY.get(goal)
        if spec is not None:
            produces_figures = bool(getattr(spec, "produces_figures", False))
            produces_ai_ready = bool(getattr(spec, "produces_ai_ready", False))

    # deliverables overrides the goal's AI-ready hint (the whole point of the
    # goal × deliverables decoupling): NWB is always produced; ai_ready is only
    # expected when explicitly in the confirmed deliverables.
    if deliverables is not None:
        produces_ai_ready = "ai_ready" in deliverables

    code_required = list(CANONICAL.code_files_always)
    for name, flag_attr in CANONICAL.code_files_conditional.items():
        if flag_attr == "produces_figures" and produces_figures:
            code_required.append(name)
        elif flag_attr == "produces_ai_ready" and produces_ai_ready:
            code_required.append(name)

    return ResolvedLayoutSpec(
        base=CANONICAL,
        analysis_goal=goal,
        code_files_required=tuple(code_required),
        produces_figures=produces_figures,
        produces_ai_ready=produces_ai_ready,
    )


def is_split_layout(work_dir) -> bool:
    """Whether the work dir keeps its code in code/preprocessing/ + code/decoder_validation/.

    Every run that serves a decoder (``define_decoder`` profile confirmed with
    the plan) does — with or without a decoder-guided search. Decided by the
    confirm marker / ``plan/algorithm_profile.json``; once delivered the
    directory on disk still tells.
    """
    wd = Path(work_dir)
    if (wd / CANONICAL.code_root / CANONICAL.validation_subdir).is_dir():
        return True
    try:
        marker = json.loads((wd / "middle_process" / "proposal.confirmed").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict):
        return False
    ds = marker.get("decoder_search")
    if isinstance(ds, dict) and ds.get("enabled"):
        return True
    return bool(marker.get("algorithm")) and (wd / "plan" / "algorithm_profile.json").is_file()


def code_dir(work_dir) -> Path:
    """Directory of the generated data-preparation scripts (pipeline.py, qc.py, … , io_loaders/)."""
    root = Path(work_dir) / CANONICAL.code_root
    return root / CANONICAL.preprocessing_subdir if is_split_layout(work_dir) else root


def validation_dir(work_dir):
    """code/decoder_validation/ of a work dir with a confirmed search, else None."""
    if not is_split_layout(work_dir):
        return None
    return Path(work_dir) / CANONICAL.code_root / CANONICAL.validation_subdir


def rel_code(work_dir, name: str = "") -> str:
    """``code/<name>`` or ``code/preprocessing/<name>`` relative to the work dir (for messages and checks)."""
    rel = code_dir(work_dir).relative_to(Path(work_dir)).as_posix()
    return f"{rel}/{name}" if name else rel


def work_dir_of(script_path) -> Path:
    """The work dir of a generated script, flat or split layout."""
    p = Path(script_path).resolve().parent
    if p.name == CANONICAL.preprocessing_subdir and p.parent.name == CANONICAL.code_root:
        return p.parent.parent
    return p.parent
