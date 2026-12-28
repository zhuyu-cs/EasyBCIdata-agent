"""BIDS-Derivatives metadata and W3C PROV-JSON provenance emitters.

Produces community-standard metadata alongside preprocessed NWB outputs:
- ``preprocessed_output/preprocessed/dataset_description.json`` (BIDS-Derivatives)
- ``*_desc-preproc_<modality>.json`` sidecar per preprocessed file
- ``plan/provenance.json`` (W3C PROV-JSON entity -> activity -> derivation graph)
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def write_bids_derivatives_metadata(
    work_dir: Path | str,
    *,
    inputs_routing: Optional[List[Dict[str, Any]]] = None,
    steps: Optional[List[Any]] = None,
    modality: str = "neural",
    analysis_goal: str = "generic",
) -> Dict[str, Any]:
    """Write BIDS-Derivatives ``dataset_description.json`` and per-file sidecars."""
    wd = Path(work_dir)
    pre_root = wd / "preprocessed_output" / "preprocessed"
    pre_root.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    desc = {
        "Name": f"EasyBCIdata Preprocessed Derivatives ({wd.name})",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "EasyBCIdata-agent",
                "Description": f"Contract-governed neural preprocessing ({analysis_goal})",
                "Parameters": {
                    "modality": modality,
                    "analysis_goal": analysis_goal,
                    "steps": [str(s) for s in (steps or [])],
                },
            }
        ],
        "GeneratedAt": ts,
    }
    desc_path = pre_root / "dataset_description.json"
    desc_path.write_text(json.dumps(desc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Emit companion BIDS-Derivatives JSON sidecar for each preprocessed NWB file.
    routing_by_stem = {
        str(e.get("stem_safe") or ""): e
        for e in (inputs_routing or [])
        if isinstance(e, dict)
    }
    mod_slug = (modality or "neural").strip().lower() or "neural"
    sidecars: List[str] = []
    for nwb_file in sorted(pre_root.rglob("*.nwb")):
        stem_base = nwb_file.stem.replace("_preprocessed", "")
        entry = routing_by_stem.get(stem_base) or {}
        sidecar_path = nwb_file.with_name(f"{stem_base}_desc-preproc_{mod_slug}.json")
        sidecar = {
            "Description": "Preprocessed neural recording produced by EasyBCIdata-agent",
            "Modality": mod_slug,
            "AnalysisGoal": analysis_goal,
            "Sources": [entry.get("data_path")] if entry.get("data_path") else [],
            "SourceSha256Prefix": entry.get("sha256_1mb") or "",
            "ProcessingSteps": [str(s) for s in (steps or [])],
            "BadChannels": list(entry.get("bad_channels") or []),
            "GeneratedAt": ts,
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
        sidecars.append(str(sidecar_path))

    return {
        "dataset_description_path": str(desc_path),
        "sidecars": sidecars,
    }


def write_w3c_prov_json(
    work_dir: Path | str,
    *,
    inputs_routing: Optional[List[Dict[str, Any]]] = None,
    steps: Optional[List[Any]] = None,
    outputs: Optional[Iterable[str | Path]] = None,
    evidence_sources: Optional[List[Dict[str, Any]]] = None,
    analysis_goal: str = "generic",
    modality: str = "",
) -> Path:
    """Emit standard W3C PROV-JSON graph to ``plan/provenance.json``."""
    wd = Path(work_dir)
    plan_dir = wd / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    entities: Dict[str, Any] = {}
    activities: Dict[str, Any] = {}
    used: Dict[str, Any] = {}
    was_generated_by: Dict[str, Any] = {}
    was_derived_from: Dict[str, Any] = {}

    input_ids: List[str] = []
    for idx, entry in enumerate(inputs_routing or []):
        if not isinstance(entry, dict):
            continue
        eid = f"easybci:input/{entry.get('file_id') or idx}"
        input_ids.append(eid)
        entities[eid] = {
            "prov:type": "easybci:RawRecording",
            "easybci:path": str(entry.get("data_path") or ""),
            "easybci:sha256_1mb": str(entry.get("sha256_1mb") or ""),
            "easybci:subject_id": str(entry.get("subject_id") or ""),
            "easybci:session_id": str(entry.get("session_id") or ""),
        }

    step_ids: List[str] = []
    for idx, step in enumerate(steps or []):
        aid = f"easybci:step/{idx}"
        step_ids.append(aid)
        ev = (evidence_sources[idx] if evidence_sources and idx < len(evidence_sources) else {}) or {}
        activities[aid] = {
            "prov:type": "easybci:PreprocessingOperator",
            "easybci:step": str(step),
            "easybci:order": idx,
            "easybci:evidence_source": str(ev.get("source") or "plan"),
            "prov:startTime": ts,
        }
        if idx == 0:
            for in_idx, in_id in enumerate(input_ids):
                used[f"_:use_{idx}_{in_idx}"] = {"prov:activity": aid, "prov:entity": in_id}

    out_paths = [Path(p) for p in (outputs or [])]
    if not out_paths:
        pre_root = wd / "preprocessed_output"
        if pre_root.is_dir():
            out_paths = sorted(
                p for p in pre_root.rglob("*")
                if p.is_file() and p.suffix in (".nwb", ".h5", ".pkl")
            )

    last_act = step_ids[-1] if step_ids else None
    for idx, opath in enumerate(out_paths):
        oid = f"easybci:output/{idx}"
        entities[oid] = {
            "prov:type": "easybci:DerivedArtifact",
            "easybci:filename": opath.name,
            "easybci:format": opath.suffix.lstrip("."),
        }
        if last_act is not None:
            was_generated_by[f"_:wgb_{idx}"] = {"prov:entity": oid, "prov:activity": last_act}
        for in_idx, in_id in enumerate(input_ids):
            was_derived_from[f"_:wdf_{idx}_{in_idx}"] = {
                "prov:generatedEntity": oid,
                "prov:usedEntity": in_id,
            }

    prov_doc = {
        "prefix": {
            "easybci": "https://easybci.org/prov#",
            "prov": "http://www.w3.org/ns/prov#",
        },
        "agent": {
            "easybci:agent": {
                "prov:type": "prov:SoftwareAgent",
                "easybci:name": "EasyBCIdata-agent",
                "easybci:analysis_goal": analysis_goal,
                "easybci:modality": modality,
            }
        },
        "entity": entities,
        "activity": activities,
        "used": used,
        "wasGeneratedBy": was_generated_by,
        "wasDerivedFrom": was_derived_from,
    }
    out = plan_dir / "provenance.json"
    out.write_text(json.dumps(prov_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
