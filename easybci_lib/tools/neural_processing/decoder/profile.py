"""Algorithm profile — what a decoder needs from the preprocessing.

Merged field by field from the built-in catalog, the user's model file (read
by the LLM) and web research (each web field must cite a url of that
research); precedence user > model_file > catalog > web_research.
``define_decoder`` stages it in ``middle_process/``; confirming the proposal
materializes ``plan/algorithm_profile.json``. Uploaded files are frozen by
sha256 so the confirmed plan always matches the code it was built for.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from easybci_lib.tools.neural_processing.decoder.schema import (
    CONFIDENCE, CONTRACT_FIELDS, DEEP_REQUIRED, FIELD_SOURCES, KINDS, LLM_SOURCES, SHAPE_FIELDS,
    TASKS, validate_value)

STAGED_NAME = "algorithm_profile.staged.json"
PLAN_NAME = "algorithm_profile.json"
FILE_ROLES = ("model_file", "train_script", "eval_script")
_DEFAULT_CONFIDENCE = {"user": "high", "model_file": "high", "web_research": "medium"}
_CITE_ERR = "citation must be one of research.citations[].url"


class ProfileError(ValueError):
    """A profile that cannot be built; ``code`` selects the tool's fix hint."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def profile_sha256(profile: Dict[str, Any]) -> str:
    blob = json.dumps(profile, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cites(spec: Dict[str, Any], urls: Iterable[str]) -> bool:
    cit = spec.get("citation")
    return isinstance(cit, str) and cit in urls


def _field_error(name: str, spec: Any, *, has_model_file: bool, urls: set) -> Optional[str]:
    if name not in CONTRACT_FIELDS:
        return "unknown_field"
    if not isinstance(spec, dict) or "value" not in spec:
        return "expected {value, source}"
    src = spec.get("source")
    if src not in LLM_SOURCES:
        return f"source must be one of {list(LLM_SOURCES)}"
    if src == "model_file" and not has_model_file:
        return "source=model_file needs model_file"
    if src == "web_research" and not _cites(spec, urls):
        return _CITE_ERR
    return validate_value(name, spec["value"])[1]


def check_llm_fields(fields: Any, *, has_model_file: bool,
                     urls: set) -> Tuple[Dict[str, dict], List[dict]]:
    """Accepted contract fields the LLM passed, and the rejected ones with reasons."""
    accepted: Dict[str, dict] = {}
    rejected: List[dict] = []
    for name, spec in (fields.items() if isinstance(fields, dict) else ()):
        err = _field_error(name, spec, has_model_file=has_model_file, urls=urls)
        if err:
            rejected.append({"field": name, "reason": err})
            continue
        src = spec["source"]
        conf = spec.get("confidence")
        accepted[name] = {"value": validate_value(name, spec["value"])[0], "source": src,
                          "citation": spec.get("citation"),
                          "confidence": conf if conf in CONFIDENCE else _DEFAULT_CONFIDENCE[src]}
    return accepted, rejected


def check_llm_reference(steps: Any, *, urls: set) -> Tuple[List[dict], List[dict]]:
    """Reference-preprocessing steps from research; each must cite a researched url."""
    accepted: List[dict] = []
    rejected: List[dict] = []
    for item in (steps if isinstance(steps, list) else ()):
        step = item.get("step") if isinstance(item, dict) else None
        if not isinstance(step, str) or not step.strip():
            rejected.append({"reference": item, "reason": "expected {step, citation}"})
        elif not _cites(item, urls):
            rejected.append({"reference": step, "reason": _CITE_ERR})
        else:
            conf = item.get("confidence")
            accepted.append({"step": step.strip(), "citation": item["citation"],
                             "confidence": conf if conf in CONFIDENCE else "medium"})
    return accepted, rejected


def merge_fields(layers: List[Dict[str, dict]]) -> Dict[str, dict]:
    """Per field, keep the entry whose source ranks highest in FIELD_SOURCES."""
    rank = {s: i for i, s in enumerate(FIELD_SOURCES)}
    out: Dict[str, dict] = {}
    for layer in layers:
        for field, entry in layer.items():
            if field not in out or rank[entry["source"]] < rank[out[field]["source"]]:
                out[field] = entry
    return out


def build_profile(*, name: str, kind: Optional[str] = None, task: Optional[str] = None,
                  catalog_entry: Optional[Dict[str, Any]] = None,
                  files: Optional[Dict[str, str]] = None, llm_fields: Any = None,
                  llm_reference: Any = None,
                  research: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    files = {r: str(p) for r, p in (files or {}).items() if r in FILE_ROLES and p}
    entry = catalog_entry or {}
    kind = kind or entry.get("kind") or ("deep" if files.get("model_file") else None)
    if kind not in KINDS:
        raise ProfileError("kind_required", f"{name!r} is not in the built-in catalog: pass "
                           "kind='classical' or kind='deep' (deep also needs model_file)")
    if kind == "deep" and not files.get("model_file"):
        raise ProfileError("deep_requires_model_file",
                           f"{name} is a deep-learning decoder: the user must provide its model file")
    if kind == "classical" and files:
        raise ProfileError("classical_takes_no_code", f"{name} is a classical decoder — EasyBCI "
                           "implements it; do not pass model / train / eval files")
    for role, p in files.items():
        if not Path(p).is_file():
            raise ProfileError("file_missing", f"{role} not found: {p}")
    task = task or entry.get("task") or "classification"
    if task not in TASKS:
        raise ProfileError("bad_task", f"task must be one of {list(TASKS)}")
    urls = {c["url"] for c in (research or {}).get("citations") or []
            if isinstance(c, dict) and isinstance(c.get("url"), str)}
    accepted, rejected = check_llm_fields(llm_fields, has_model_file=bool(files.get("model_file")),
                                          urls=urls)
    ref_ok, ref_rejected = check_llm_reference(llm_reference, urls=urls)
    catalog_fields = {f: dict(spec, source="catalog")
                      for f, spec in (entry.get("input_contract") or {}).items()}
    contract = merge_fields([catalog_fields, accepted])
    return {
        "name": entry.get("name") or str(name).strip(),
        "kind": kind,
        "task": task,
        "source": "user_upload" if files else ("catalog" if entry else "web_research"),
        "compatible_modalities": list(entry.get("compatible_modalities") or []),
        "compatible_goals": list(entry.get("compatible_goals") or []),
        "input_contract": {f: contract[f] for f in CONTRACT_FIELDS if f in contract},
        "reference_preprocessing": list(entry.get("reference_preprocessing") or []) + ref_ok,
        "notes": list(entry.get("notes") or []),
        "citations": list(entry.get("citations") or []),
        "implementation": {r: {"path": str(Path(p).resolve()), "sha256": sha256_file(p)}
                           for r, p in files.items()},
        "research": research,
        "unknown_fields": [f for f in CONTRACT_FIELDS if f not in contract],
        "must_ask_fields": [f for f in DEEP_REQUIRED if f not in contract] if kind == "deep" else [],
        "rejected_fields": rejected + ref_rejected,
    }


def stage_profile(work_dir: Any, profile: Dict[str, Any]) -> Path:
    path = Path(work_dir) / "middle_process" / STAGED_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def load_profile(work_dir: Any) -> Optional[Dict[str, Any]]:
    """The profile in force, else None.

    Once the proposal is confirmed that is the ``plan/`` copy; before that the
    staged one (``define_decoder``) — a ``plan/`` copy left by an aborted or
    modified plan is stale then.
    """
    wd = Path(work_dir)
    plan, staged = wd / "plan" / PLAN_NAME, wd / "middle_process" / STAGED_NAME
    confirmed = (wd / "middle_process" / "proposal.confirmed").is_file()
    for path in ((plan, staged) if confirmed else (staged, plan)):
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except (OSError, json.JSONDecodeError):
            continue
    return None


def verify_frozen_files(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Uploaded files whose sha256 no longer matches the profile (missing → actual None)."""
    changed = []
    for role, rec in (profile.get("implementation") or {}).items():
        path, expected = rec.get("path"), rec.get("sha256")
        actual = sha256_file(path) if path and Path(path).is_file() else None
        if actual != expected:
            changed.append({"role": role, "path": path, "expected": expected, "actual": actual})
    return changed


def contract_value(profile: Optional[Dict[str, Any]], field: str) -> Any:
    return (((profile or {}).get("input_contract") or {}).get(field) or {}).get("value")


def fixed_window_s(profile: Optional[Dict[str, Any]]) -> Optional[float]:
    """Epoch length a deep model fixes (``n_times / sfreq_hz``), else None."""
    if not profile or profile.get("kind") != "deep":
        return None
    n, fs = contract_value(profile, "n_times"), contract_value(profile, "sfreq_hz")
    return round(float(n) / float(fs), 6) if n and fs else None


def expected_shape(profile: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Input shape a deep model fixes (known fields only), else None."""
    if not profile or profile.get("kind") != "deep":
        return None
    shape = {f: contract_value(profile, f) for f in SHAPE_FIELDS}
    return {f: v for f, v in shape.items() if v is not None} or None


def summarize(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compact view for tool returns."""
    return {
        "name": profile.get("name"), "kind": profile.get("kind"), "task": profile.get("task"),
        "source": profile.get("source"),
        "input_contract": {f: e.get("value") for f, e in (profile.get("input_contract") or {}).items()},
        "reference_preprocessing": [r.get("step") for r in profile.get("reference_preprocessing") or []],
        "unknown_fields": profile.get("unknown_fields") or [],
        "must_ask_fields": profile.get("must_ask_fields") or [],
        "rejected_fields": profile.get("rejected_fields") or [],
        "implementation": {r: rec.get("path") for r, rec in (profile.get("implementation") or {}).items()},
    }
