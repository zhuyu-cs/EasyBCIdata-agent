"""Extensible AI-ready output format registry (pickle backward-compat + modern HDF5/Parquet)."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class FormatHandler:
    name: str
    extension: str
    writer: Callable[[Dict[str, Any], Path], Path]
    reader: Callable[[Path], Dict[str, Any]]
    safe_cross_language: bool
    description: str = ""


def _write_pkl(payload: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _read_pkl(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _write_hdf5(payload: Dict[str, Any], path: Path) -> Path:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as f:
        for key in ("epochs", "data", "X", "trial_index", "kept"):
            val = payload.get(key)
            if val is not None:
                arr = np.asarray(val)
                f.create_dataset(key, data=arr)
        if payload.get("labels") is not None:
            dt = h5py.string_dtype(encoding="utf-8")
            labels_str = [str(v) for v in np.asarray(payload["labels"]).tolist()]
            f.create_dataset("labels", data=np.asarray(labels_str, dtype=object), dtype=dt)
        meta_obj = {
            k: v
            for k, v in payload.items()
            if k not in ("epochs", "data", "X", "trial_index", "kept", "labels")
        }
        f.attrs["metadata_json"] = json.dumps(meta_obj, ensure_ascii=False, default=str)

    # Also write sidecar trials metadata table (Parquet when pyarrow/pandas supports it, else CSV).
    if payload.get("labels") is not None:
        labels_list = [str(v) for v in np.asarray(payload["labels"]).tolist()]
        trial_idx = (
            [int(x) for x in np.asarray(payload["trial_index"]).tolist()]
            if payload.get("trial_index") is not None
            else list(range(len(labels_list)))
        )
        kept_list = (
            [bool(x) for x in np.asarray(payload["kept"]).tolist()]
            if payload.get("kept") is not None
            else [True] * len(labels_list)
        )
        rows = [
            {"trial_index": ti, "label": lb, "kept": kp}
            for ti, lb, kp in zip(trial_idx, labels_list, kept_list)
        ]
        try:
            import pandas as pd

            df = pd.DataFrame(rows)
            try:
                df.to_parquet(path.with_name(f"{path.stem}_trials.parquet"), index=False)
            except Exception:
                df.to_csv(path.with_name(f"{path.stem}_trials.csv"), index=False, encoding="utf-8")
        except Exception:
            pass
    return path


def _read_hdf5(path: Path) -> Dict[str, Any]:
    import h5py

    out: Dict[str, Any] = {}
    with h5py.File(str(path), "r") as f:
        meta_raw = f.attrs.get("metadata_json")
        if meta_raw:
            out.update(json.loads(str(meta_raw)))
        for key in f.keys():
            ds = f[key]
            if key == "labels":
                out[key] = np.asarray(
                    [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in ds[:]]
                )
            else:
                out[key] = np.asarray(ds[:])
    return out


AI_READY_FORMATS: Dict[str, FormatHandler] = {
    "pkl": FormatHandler(
        name="pkl",
        extension=".pkl",
        writer=_write_pkl,
        reader=_read_pkl,
        safe_cross_language=False,
        description="Legacy Python pickle format (kept for backward compatibility).",
    ),
    "hdf5": FormatHandler(
        name="hdf5",
        extension=".h5",
        writer=_write_hdf5,
        reader=_read_hdf5,
        safe_cross_language=True,
        description="Safe, cross-language, sliceable HDF5 + trials table archive.",
    ),
}


def register_ai_ready_format(handler: FormatHandler) -> None:
    """Register an additional AI-ready format without modifying core branches."""
    AI_READY_FORMATS[handler.name] = handler


def write_ai_ready(payload: Dict[str, Any], path: Path | str, *, fmt: str = "hdf5") -> Path:
    handler = AI_READY_FORMATS.get(fmt.strip().lower())
    if handler is None:
        raise ValueError(f"unknown AI-ready format {fmt!r}; supported: {sorted(AI_READY_FORMATS)}")
    return handler.writer(payload, Path(path))


def read_ai_ready(path: Path | str, *, fmt: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path)
    if fmt is None:
        ext = p.suffix.lower()
        for h in AI_READY_FORMATS.values():
            if h.extension == ext:
                return h.reader(p)
        raise ValueError(f"cannot infer AI-ready format from extension {ext!r}")
    handler = AI_READY_FORMATS.get(fmt.strip().lower())
    if handler is None:
        raise ValueError(f"unknown AI-ready format {fmt!r}; supported: {sorted(AI_READY_FORMATS)}")
    return handler.reader(p)
