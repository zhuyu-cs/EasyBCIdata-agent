"""NWB writer for the preprocessed/ layer.

Single entry point: :func:`save_nwb`. pynwb is loaded lazily via
``easybci_lib.tools.lazy_deps.ensure("neural.pynwb")`` so this module can be
imported even when pynwb is not installed (the import will trigger pip).

Output contract (Spec § 4.2):

- NWBFile with required identifier/session_description/session_start_time
- One ElectricalSeries named "preprocessed", shape (n_samples, n_channels)
- electrodes table with channel_name + channel_type custom columns
- Subject with subject_id (required upstream)
- Optional Units table for spike modality when payload["spike_times"] is set
"""
from __future__ import annotations

import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

# Lazy-guarded heavy imports. Documented CLAUDE.md exception:
# pynwb is an optional heavy dep, only loaded when this module is used.
try:
    from hdmf.backends.hdf5.h5_utils import H5DataIO
    from pynwb import NWBFile, NWBHDF5IO, TimeSeries
    from pynwb.ecephys import ElectricalSeries
    from pynwb.file import Subject
    from pynwb.misc import Units
except ImportError:
    from easybci_lib.tools.lazy_deps import ensure as _ensure_lazy
    _ensure_lazy("neural.pynwb")
    from hdmf.backends.hdf5.h5_utils import H5DataIO  # noqa: E402
    from pynwb import NWBFile, NWBHDF5IO, TimeSeries  # noqa: E402
    from pynwb.ecephys import ElectricalSeries  # noqa: E402
    from pynwb.file import Subject  # noqa: E402
    from pynwb.misc import Units  # noqa: E402

# Modality-to-NWB processing module, container kind & electrodes requirement
# (extensible registry table; no modality if/else branches).
_MODALITY_CONTAINER_MAP: dict[str, tuple[str, str, bool]] = {
    "fnirs": ("nirs", "timeseries", False),
    "nirs": ("nirs", "timeseries", False),
    "optical": ("nirs", "timeseries", False),
}
_DEFAULT_NWB_CONTAINER: tuple[str, str, bool] = ("ecephys", "electrical_series", True)

_SPECIES_ALIASES: dict[str, str] = {
    "human": "Homo sapiens",
    "homo sapiens": "Homo sapiens",
    "mouse": "Mus musculus",
    "mus musculus": "Mus musculus",
    "rat": "Rattus norvegicus",
    "rattus norvegicus": "Rattus norvegicus",
    "macaque": "Macaca mulatta",
    "monkey": "Macaca mulatta",
    "macaca mulatta": "Macaca mulatta",
}
_LATIN_BINOMIAL_RE = re.compile(r"^[A-Z][a-z]+ [a-z]+(?: [a-z]+)?$")
_ISO_DURATION_RE = re.compile(
    r"^P(?=\d|T\d)(?:\d+Y)?(?:\d+M)?(?:\d+W)?(?:\d+D)?(?:T(?:\d+H)?(?:\d+M)?(?:\d+(?:\.\d+)?S)?)?$"
)
_SEX_MAP: dict[str, str] = {
    "m": "M", "male": "M", "1": "M",
    "f": "F", "female": "F", "2": "F",
    "o": "O", "other": "O",
    "u": "U", "unknown": "U", "0": "U",
}


def _normalize_species(raw: Any) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val or val.lower() in ("unspecified", "unknown", "n/a", "none"):
        return None
    alias = _SPECIES_ALIASES.get(val.lower())
    if alias:
        return alias
    if val.startswith("http://purl.obolibrary.org/obo/NCBITaxon_") or _LATIN_BINOMIAL_RE.match(val):
        return val
    return None


def _normalize_sex(raw: Any, info: Any = None) -> str:
    if raw is None and info is not None:
        si = _info_get(info, "subject_info")
        if isinstance(si, Mapping):
            raw = si.get("sex")
        elif si is not None:
            raw = getattr(si, "sex", None)
    if raw is None:
        return "U"
    return _SEX_MAP.get(str(raw).strip().lower(), "U")


def _normalize_age(raw: Any) -> str:
    if isinstance(raw, str):
        val = raw.strip()
        if _ISO_DURATION_RE.match(val):
            return val
        if "/" in val:
            lo, hi = val.split("/", 1)
            lo_ok = (lo == "") or bool(_ISO_DURATION_RE.match(lo))
            hi_ok = (hi == "") or bool(_ISO_DURATION_RE.match(hi))
            if (lo or hi) and lo_ok and hi_ok:
                return val
    elif isinstance(raw, (int, float)) and math.isfinite(raw) and raw >= 0:
        return f"P{int(round(raw))}Y"
    return "P0D/"


def _wrap_h5_data(arr: Any) -> Any:
    """Wrap 2-D numeric arrays with gzip H5DataIO when non-empty."""
    try:
        if getattr(arr, "size", 0) > 0:
            return H5DataIO(data=arr, compression="gzip", chunks=True)
    except Exception:
        pass
    return arr

logger = logging.getLogger(__name__)

_DEFAULT_SESSION_START = datetime(1970, 1, 1, tzinfo=timezone.utc)

# Conservative alias lists — first non-None/non-empty match wins.
# Kept narrow on purpose: no lowercasing, no substring matching, no fuzzy
# matches, so harmless siblings like ``event_rate`` can't poison ``sfreq``.
_SFREQ_KEYS = ("sfreq", "frequency", "sampling_rate", "fs", "srate", "rate")
_CH_NAMES_KEYS = ("ch_names", "channels", "channel_names")
_CH_TYPES_KEYS = ("ch_types", "channel_types", "types")
_MEAS_DATE_KEYS = ("meas_date", "measurement_date", "date")
_SUBJECT_ID_KEYS = ("subject_id", "subject", "sub_id")


def _pick(d: Mapping[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    """Return ``d[k]`` for the first ``k`` whose value is not None/empty."""
    if not isinstance(d, Mapping):
        return default
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        if isinstance(v, str) and not v:
            continue
        return v
    return default


def _info_get(info: Any, name: str) -> Any:
    """``info[name]`` for mne.Info (mapping-like) without crashing on missing keys."""
    if info is None:
        return None
    try:
        return info[name]
    except (KeyError, TypeError, ValueError):
        try:
            return getattr(info, name, None)
        except Exception:
            return None


def _info_channel_types(info: Any) -> Optional[list[str]]:
    if info is None:
        return None
    fn = getattr(info, "get_channel_types", None)
    if callable(fn):
        try:
            return list(fn())
        except Exception:
            return None
    return None


def _info_subject_id(info: Any) -> Optional[str]:
    si = _info_get(info, "subject_info")
    if not si:
        return None
    if isinstance(si, Mapping):
        return si.get("his_id") or si.get("id") or si.get("subject_id")
    return getattr(si, "his_id", None) or getattr(si, "id", None)


def _coerce_session_start(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if value is None:
        return _DEFAULT_SESSION_START
    if isinstance(value, (tuple, list)) and len(value) == 2:
        # mne historically stored (secs, usecs) tuples in raw.info["meas_date"].
        try:
            secs, usecs = value
            return datetime.fromtimestamp(float(secs) + float(usecs) * 1e-6, tz=timezone.utc)
        except Exception:
            return _DEFAULT_SESSION_START
    return _DEFAULT_SESSION_START


def save_nwb(
    payload: dict[str, Any],
    out_path: Path,
    meta: dict[str, Any],
    mne_info: Any = None,
) -> Path:
    """Write a preprocessed payload to an NWB file.

    Args:
        payload: dict with keys "data" (np.ndarray, shape (n_ch, n_samp)),
            "labels" (optional), "meta" (mirror of meta arg, optional),
            "spike_times" (optional, list of per-unit spike-time iterables).
        out_path: target .nwb path.
        meta: NWB metadata. The writer looks up each field across an alias list
            (e.g. sfreq | frequency | sampling_rate | fs | srate | rate); the
            first non-empty value wins. ``ch_names`` is the only field that
            must be resolvable — everything else has a soft default. Missing
            fields fall back to ``mne_info`` (an mne.Info) when supplied,
            and finally to writer defaults (1970 UTC, ``"unknown"`` channel
            types, ``uuid4`` identifier, ``"unspecified"`` species).
        mne_info: optional mne.Info used as a secondary source when ``meta``
            doesn't carry the field. ``payload`` / ``meta`` may also include
            ``"_mne_info"`` to the same effect.

    Returns:
        The path that was written.
    """
    data = payload["data"]
    if data.ndim != 2:
        raise ValueError(f"payload['data'] must be 2-D, got shape {data.shape}")

    n_ch, _n_samp = data.shape

    # Resolve the secondary info source: explicit arg > payload > meta.
    info = mne_info
    if info is None:
        info = payload.get("_mne_info") if isinstance(payload, Mapping) else None
    if info is None and isinstance(meta, Mapping):
        info = meta.get("_mne_info")

    ch_names = _pick(meta, _CH_NAMES_KEYS)
    if ch_names is None:
        ch_names = _info_get(info, "ch_names")
    if ch_names is None:
        raise ValueError("save_nwb: ch_names not found in meta or mne_info")
    ch_names = list(ch_names)

    ch_types = _pick(meta, _CH_TYPES_KEYS)
    if ch_types is None:
        ch_types = _info_channel_types(info)
    if ch_types is None:
        ch_types = ["unknown"] * n_ch
    else:
        ch_types = list(ch_types)

    if len(ch_names) != n_ch:
        raise ValueError(
            f"ch_names length {len(ch_names)} != n_channels {n_ch}"
        )
    if len(ch_types) != n_ch:
        raise ValueError(
            f"ch_types length {len(ch_types)} != n_channels {n_ch}"
        )

    sfreq_raw = _pick(meta, _SFREQ_KEYS)
    if sfreq_raw is None:
        sfreq_raw = _info_get(info, "sfreq")
    if sfreq_raw is None:
        raise ValueError("save_nwb: sampling rate not found in meta or mne_info")
    sfreq = float(sfreq_raw)

    subject_id = _pick(meta, _SUBJECT_ID_KEYS)
    if subject_id is None:
        subject_id = _info_subject_id(info)
    analysis_goal = meta.get("analysis_goal", "") if isinstance(meta, Mapping) else ""

    meas_date = _pick(meta, _MEAS_DATE_KEYS)
    if meas_date is None:
        meas_date = _info_get(info, "meas_date")
    if meas_date is None:
        # INFO, not WARNING: many raw formats (e.g. Nihon Kohden) legitimately
        # carry no recording date, and this fires once per saved file — a
        # per-file WARNING floods errors.log during batch runs. Downgraded so
        # it stops polluting the error log; the 1970 fallback is expected.
        logger.info(
            "save_nwb: meas_date not found in meta or mne_info — using "
            "1970-01-01 UTC. Set raw.info['meas_date'] upstream (or pass meta["
            "'meas_date']) to get a real timestamp."
        )
    session_start = _coerce_session_start(meas_date)

    session_desc = (
        f"{analysis_goal} — preprocessed by EasyBCIdata"
        if analysis_goal
        else "preprocessed by EasyBCIdata"
    )

    modality = ""
    if isinstance(meta, Mapping):
        modality = (meta.get("modality") or "").strip().lower()

    identifier = str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"easybci://nwb/{subject_id or 'unknown'}/{out_path.stem}/{modality or 'neural'}",
    ))

    raw_species = meta.get("species") if isinstance(meta, Mapping) else None
    norm_species = _normalize_species(raw_species)
    raw_sex = meta.get("sex") if isinstance(meta, Mapping) else None
    norm_sex = _normalize_sex(raw_sex, info)
    raw_age = meta.get("age") if isinstance(meta, Mapping) else None
    norm_age = _normalize_age(raw_age)
    subj_kw: dict[str, Any] = {
        "subject_id": str(subject_id) if subject_id else "unknown",
        "sex": norm_sex,
        "age": norm_age,
        "description": (
            "Subject metadata propagated from recording."
            if raw_age is not None or raw_sex is not None
            else "Subject age/sex not present in source recording; defaults follow NWB ISO-8601 / unknown conventions."
        ),
    }
    if norm_species is not None:
        subj_kw["species"] = norm_species

    nwb = NWBFile(
        session_description=session_desc,
        identifier=identifier,
        session_start_time=session_start,
        experiment_description=f"Neural signal governance ({analysis_goal or 'general'})",
        experimenter=meta.get("experimenter") if isinstance(meta, Mapping) else None,
        institution=meta.get("institution") if isinstance(meta, Mapping) else None,
        session_id=meta.get("session_id") if isinstance(meta, Mapping) else None,
        subject=Subject(**subj_kw),
    )

    device = nwb.create_device(
        name="EasyBCIdata-recording-device",
        description="Recording device metadata carried through EasyBCIdata preprocessing.",
    )
    filtering_desc = ", ".join(str(s) for s in (meta.get("steps") or [])) if isinstance(meta, Mapping) else "preprocessed"
    ref_desc = str(meta.get("reference") or "unspecified") if isinstance(meta, Mapping) else "unspecified"

    # NWB 2.x standard compliance: preprocessed signals live inside a
    # ProcessingModule (never raw acquisition); optical modalities skip
    # electrophysiology electrode tables.
    proc_name, container_kind, needs_electrodes = _MODALITY_CONTAINER_MAP.get(modality, _DEFAULT_NWB_CONTAINER)

    electrode_region = None
    if needs_electrodes:
        electrode_group = nwb.create_electrode_group(
            name="preprocessed-group",
            description="Channels carried through EasyBCIdata preprocessing.",
            location="unspecified",
            device=device,
        )
        nwb.add_electrode_column(name="channel_name", description="Channel name.")
        nwb.add_electrode_column(name="channel_type", description="Channel type.")
        nwb.add_electrode_column(name="bad", description="Whether channel was flagged bad during QC.")

        # Extract optional 3D coordinates (meters) from meta['channel_positions'] or mne_info.
        positions: dict[str, tuple[float, float, float]] = {}
        if isinstance(meta, Mapping) and isinstance(meta.get("channel_positions"), Mapping):
            for k, v in meta["channel_positions"].items():
                if isinstance(v, (list, tuple)) and len(v) >= 3:
                    try:
                        xyz = (float(v[0]), float(v[1]), float(v[2]))
                        if all(math.isfinite(c) for c in xyz):
                            positions[str(k)] = xyz
                    except (TypeError, ValueError):
                        pass
        if not positions and info is not None:
            chs = _info_get(info, "chs") or []
            for ch_d in chs:
                try:
                    cname = str(ch_d["ch_name"])
                    loc = ch_d["loc"][:3]
                    xyz = (float(loc[0]), float(loc[1]), float(loc[2]))
                    if all(math.isfinite(c) for c in xyz) and any(c != 0.0 for c in xyz):
                        positions[cname] = xyz
                except Exception:
                    continue

        bad_set = set(str(c) for c in (meta.get("bad_channels") or [])) if isinstance(meta, Mapping) else set()
        has_any_pos = bool(positions)
        for name, ctype in zip(ch_names, ch_types):
            xyz = positions.get(str(name))
            kw_el: dict[str, Any] = {
                "location": "unspecified",
                "group": electrode_group,
                "channel_name": str(name),
                "channel_type": str(ctype),
                "filtering": filtering_desc or "preprocessed",
                "bad": str(name) in bad_set,
            }
            if has_any_pos:
                if xyz is not None:
                    kw_el["x"], kw_el["y"], kw_el["z"] = xyz
                else:
                    kw_el["x"], kw_el["y"], kw_el["z"] = (float("nan"), float("nan"), float("nan"))
            nwb.add_electrode(**kw_el)
        electrode_region = nwb.create_electrode_table_region(
            region=list(range(n_ch)),
            description="All preprocessed channels",
        )

    proc_mod = nwb.create_processing_module(
        name=proc_name,
        description=f"Preprocessed {modality or 'neural'} signals (ref={ref_desc}; steps={filtering_desc})",
    )
    if container_kind == "timeseries":
        ts_obj = TimeSeries(
            name="preprocessed",
            data=_wrap_h5_data(data.T),
            unit=str(meta.get("data_unit") or "a.u.") if isinstance(meta, Mapping) else "a.u.",
            rate=sfreq,
            starting_time=0.0,
            description="Continuous post-pipeline optical signal",
            comments=json.dumps({"ch_names": ch_names, "ch_types": ch_types}, ensure_ascii=False),
        )
        proc_mod.add(ts_obj)
    else:
        es = ElectricalSeries(
            name="preprocessed",
            data=_wrap_h5_data(data.T),
            electrodes=electrode_region,
            rate=sfreq,
            starting_time=0.0,
            filtering=filtering_desc or "preprocessed",
            description="Continuous post-pipeline signal",
        )
        proc_mod.add(es)

    # Write standard NWB trials table when trial metadata is supplied.
    trials_rows = payload.get("trials") if isinstance(payload, Mapping) else None
    if trials_rows is None and isinstance(meta, Mapping):
        trials_rows = meta.get("trials")
    if isinstance(trials_rows, list) and trials_rows:
        nwb.add_trial_column(name="label", description="Trial condition label.")
        nwb.add_trial_column(name="raw_code", description="Original event trigger code.")
        nwb.add_trial_column(name="kept", description="Whether trial passed QC.")
        for tr in trials_rows:
            if not isinstance(tr, Mapping):
                continue
            nwb.add_trial(
                start_time=float(tr["start_time"]),
                stop_time=float(tr["stop_time"]),
                label=str(tr.get("label", "")),
                raw_code=str(tr.get("raw_code", tr.get("label", ""))),
                kept=bool(tr.get("kept", True)),
            )

    # Self-contained provenance: the processing chain, modality and dropped
    # channels are NOT otherwise recoverable from the NWB (channels/rate/shape
    # already live in the electrode table + ElectricalSeries). Stored as a JSON
    # scratch string so a reader gets full provenance from the NWB alone, with
    # no external sidecar. Kept in sync with the inlined _save_nwb_inline in
    # codegen/generator.py:_NWB_HELPERS_BLOCK.
    try:
        _steps = meta.get("steps") if isinstance(meta, Mapping) else None
        _dropped = meta.get("dropped_channels") if isinstance(meta, Mapping) else None
        _prov = {
            "producer": "EasyBCI Data Agent",
            "analysis_goal": analysis_goal or "",
            "modality": modality or "",
            "steps": list(_steps) if _steps else [],
            "dropped_channels": list(_dropped) if _dropped else [],
            "channel_names": list(ch_names),
            "channel_types": list(ch_types),
        }
        nwb.add_scratch(
            json.dumps(_prov, ensure_ascii=False),
            name="easybci_provenance",
            description=(
                "EasyBCIdata preprocessing provenance (JSON): analysis_goal, "
                "modality, ordered steps, dropped_channels"
            ),
        )
    except Exception:
        logger.debug("save_nwb: failed to attach provenance scratch", exc_info=True)

    spike_times = payload.get("spike_times")
    if modality in ("spike", "spikes", "unit", "units"):
        if spike_times:
            if sfreq > 0 and nwb.units is None:
                nwb.units = Units(
                    name="units",
                    description="Spike-sorted units",
                    resolution=1.0 / sfreq,
                )
            unit_qc_rows = (
                (meta.get("unit_qc") or {}).get("units")
                if isinstance(meta, Mapping) and isinstance(meta.get("unit_qc"), Mapping)
                else None
            )
            has_qc_cols = isinstance(unit_qc_rows, list) and len(unit_qc_rows) == len(spike_times)
            if has_qc_cols:
                nwb.add_unit_column(name="isi_violation_rate", description="Fraction of inter-spike intervals below refractory period.")
                nwb.add_unit_column(name="presence_ratio", description="Fraction of time bins containing at least one spike.")
                nwb.add_unit_column(name="amplitude_cutoff", description="Estimated fraction of spikes missed below amplitude threshold (-1 if unavailable).")
                nwb.add_unit_column(name="qc_label", description="Unit quality classification (good / noise).")
            for i, st in enumerate(spike_times):
                ukw: dict[str, Any] = {"spike_times": list(st), "id": i}
                if has_qc_cols:
                    row = unit_qc_rows[i] if isinstance(unit_qc_rows[i], Mapping) else {}
                    ukw["isi_violation_rate"] = float(row.get("isi_violation_rate", float("nan")))
                    ukw["presence_ratio"] = float(row.get("presence_ratio", float("nan")))
                    ac = row.get("amplitude_cutoff")
                    ukw["amplitude_cutoff"] = float(ac) if ac is not None else -1.0
                    ukw["qc_label"] = str(row.get("qc_label", "good"))
                nwb.add_unit(**ukw)
        else:
            logger.warning(
                "save_nwb: modality is %r but payload['spike_times'] is empty "
                "— writing ElectricalSeries only, skipping Units table.",
                modality,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NWBHDF5IO(str(out_path), "w") as io:
        io.write(nwb)
    return out_path
