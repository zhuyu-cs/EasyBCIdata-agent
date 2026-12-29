"""Raw-input loader shared by the generated pipeline.py, qc.py and vis.py.

Pure numpy / stdlib (mne, pynwb, scipy imported lazily). The templates inline
the source between the ``# --- raw_input:`` markers so every stage reads an
input exactly the same way: registered io_loader plugins first (repo-local
``code/io_loaders/`` then ``EASYBCI_HOME/io_loaders/``), then the built-in
MNE / npz / csv / pkl / NWB readers. The returned ``data`` is always writable
(stages filter in place). The imports above the markers come from the
generated script's own header when inlined.
"""
import pickle  # noqa: F401
import sys
from pathlib import Path

import numpy as np

# --- raw_input: begin ---
_MNE_EXTS = {
    ".fif", ".edf", ".bdf", ".set", ".ds", ".cnt", ".gdf",
    ".vhdr", ".vmrk", ".eeg", ".cdt", ".mff", ".sqd", ".con",
}


def _readable_end(raw):
    """Number of leading samples MNE can actually read (a truncated file
    declares more than it holds; reading past the data raises ValueError)."""
    def _ok(i):
        try:
            raw.get_data(start=i, stop=i + 1)
            return True
        except ValueError:
            return False
    n = int(raw.n_times)
    if n == 0 or _ok(n - 1):
        return n
    lo, hi = -1, n - 1  # lo readable (or -1), hi not readable
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _ok(mid):
            lo = mid
        else:
            hi = mid
    return lo + 1


def read_raw_safe(path, preload=True, **kwargs):
    """``mne.io.read_raw`` that survives a truncated file.

    Returns ``(raw, truncation)``: the data past the last readable sample is
    cropped and ``truncation`` reports declared vs readable seconds (None when
    the file is complete). A file with no readable sample still raises."""
    import sys as _ri_sys

    import mne
    kwargs.setdefault("verbose", "ERROR")
    raw = mne.io.read_raw(str(path), preload=False, **kwargs)
    end = _readable_end(raw)
    trunc = None
    if end < raw.n_times:
        if end <= 0:
            raise ValueError("file truncated: no readable sample in {}".format(path))
        sf = float(raw.info["sfreq"])
        declared = raw.n_times / sf
        raw.crop(tmax=(end - 1) / sf)
        trunc = {"declared_s": round(float(declared), 3),
                 "readable_s": round(float(raw.n_times / sf), 3)}
        trunc["warning"] = ("file truncated: header declares {:.1f} s but only {:.1f} s are "
                            "readable - the readable part is used".format(
                                trunc["declared_s"], trunc["readable_s"]))
        print("WARN [load] " + trunc["warning"], file=_ri_sys.stderr)
    if preload:
        raw.load_data()
    return raw, trunc


def _easybci_home():
    """Locate EASYBCI_HOME the same way the app does, WITHOUT importing easybci
    (CODE_STANDARD Rule 15 — generated scripts stay self-contained). Env var
    wins (set by the batch orchestrator / CLI); falls back to ~/.easybci."""
    import os
    h = os.environ.get("EASYBCI_HOME")
    return Path(h) if h else (Path.home() / ".easybci")


def _discover_io_plugin(path):
    """Return (load_callable, name) for the first registered io_loader plugin
    whose matches(path) is True, else (None, None).

    Mirrors easybci's loader_registry.find(): the agent may have written a
    loader for a format the built-ins can't read (e.g. Nihon Kohden .EEG). The
    generated pipeline MUST prefer it over a partial built-in reader, so the
    reproducible repo reads data the same way the interactive session did.
    A repo-local ``code/io_loaders/`` (bundled at export) is scanned FIRST so
    the repo is portable, then the machine-global ``~/.easybci/io_loaders/``.
    Each plugin file is imported in isolation; a broken one is skipped."""
    import importlib.util as _ilu
    _dirs = []
    _self = globals().get("__file__")
    if _self:
        _dirs.append(Path(_self).resolve().parent / "io_loaders")
    _dirs.append(_easybci_home() / "io_loaders")
    for d in _dirs:
        if not d.is_dir():
            continue
        for py in sorted(d.glob("*.py")):
            if py.name.startswith("_"):
                continue
            _mod_name = "_ebci_io_" + py.stem
            try:
                spec = _ilu.spec_from_file_location(_mod_name, str(py))
                mod = _ilu.module_from_spec(spec)
                # Register BEFORE exec so decorators that resolve the owning
                # module (e.g. @dataclass -> sys.modules[cls.__module__]) work.
                sys.modules[_mod_name] = mod
                try:
                    spec.loader.exec_module(mod)
                    matches = getattr(mod, "matches", None)
                    load = getattr(mod, "load", None)
                    if callable(matches) and callable(load) and bool(matches(str(path))):
                        return load, py.stem
                finally:
                    sys.modules.pop(_mod_name, None)
            except Exception:
                continue
    return None, None


def _call_plugin_load(load, path, target_hz):
    """Call a plugin's load(), passing target_hz only if its signature accepts
    it (v1 plugins are load(path, inspect_only=False))."""
    import inspect as _insp
    kwargs = {}
    if target_hz is not None:
        try:
            params = _insp.signature(load).parameters
            if "target_hz" in params or any(
                pp.kind == _insp.Parameter.VAR_KEYWORD for pp in params.values()):
                kwargs["target_hz"] = target_hz
        except (ValueError, TypeError):
            pass
    return load(str(path), **kwargs)


def _load_input(path, target_hz=None):
    """Return a dict with keys: data (n_ch, n_samples float32), frequency, channels, meta.

    A registered io_loader plugin that matches `path` is tried FIRST (so custom
    formats read correctly and load-time decimation to `target_hz` applies);
    built-in MNE/npz/csv/pkl/nwb branches are the fallback."""
    p = Path(path)
    ext = p.suffix.lower()

    _plugin_load, _plugin_name = _discover_io_plugin(p)
    if _plugin_load is not None:
        _res = _call_plugin_load(_plugin_load, p, target_hz)
        if isinstance(_res, dict) and "data" in _res:
            _res.setdefault("meta", {}).setdefault("loaded_by_plugin", _plugin_name)
            return _res
        # Plugin returned something unusable — fall through to built-ins.

    if ext in _MNE_EXTS or (p.is_dir() and p.suffix == ".ds"):
        raw, _trunc = read_raw_safe(p)
        _meta = {"format": "mne", "source_file": str(p)}
        if _trunc:
            _meta["truncated"] = _trunc
            _meta["pipeline_warnings"] = [_trunc["warning"]]
        # Carry channel types (drop_bads scaling / QC) and annotations
        # (event markers) so per-file operators like reject_by_labels can
        # act on them at runtime — mirrors io/loader.py.
        try:
            _meta["ch_types"] = list(raw.get_channel_types())
        except Exception:
            pass
        # MNE gives SI base units: V for electrical, T for magnetic channels
        # (amplitude thresholds with a unit suffix are converted to these).
        _ct_set = {str(t).lower() for t in _meta.get("ch_types") or []}
        if _ct_set & {"eeg", "eog", "ecg", "seeg", "ecog", "emg", "bio", "stim", "misc", "dbs"}:
            _meta["data_unit"] = "V"
        elif _ct_set & {"mag", "grad"}:
            _meta["data_unit"] = "T"
        else:
            _meta["data_unit"] = "unknown"
        if raw.annotations is not None and len(raw.annotations) > 0:
            _meta["annotations"] = {
                "onset": raw.annotations.onset.tolist(),
                "duration": raw.annotations.duration.tolist(),
                "description": list(raw.annotations.description),
            }
        return {
            "data": raw.get_data().astype(np.float32),
            "frequency": float(raw.info["sfreq"]),
            "channels": list(raw.ch_names),
            "meta": _meta,
            "_mne_info": raw.info,
        }
    if ext in (".npz", ".npy"):
        npz = np.load(str(p), allow_pickle=True)
        if ext == ".npy":
            arr = np.asarray(npz, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            fs = 1.0
            ch = ["Ch{}".format(i) for i in range(arr.shape[0])]
        else:
            arr = np.asarray(npz["data"] if "data" in npz.files else npz[npz.files[0]], dtype=np.float32)
            fs = float(npz["frequency"]) if "frequency" in npz.files else 1.0
            ch = list(npz["channels"]) if "channels" in npz.files else ["Ch{}".format(i) for i in range(arr.shape[0])]
        return {"data": arr, "frequency": fs, "channels": ch, "meta": {"format": "npz", "source_file": str(p)}}
    if ext in (".csv", ".tsv"):
        import csv as _csv
        delim = "\t" if ext == ".tsv" else ","
        with open(str(p), "r", encoding="utf-8", errors="replace") as f:
            reader = _csv.reader(f, delimiter=delim)
            rows = list(reader)
        if not rows:
            raise ValueError("CSV empty: {}".format(p))
        header = rows[0]
        try:
            [float(x) for x in header]
            data_rows = rows
            channels = ["Ch{}".format(i) for i in range(len(header))]
        except ValueError:
            channels = [h.strip() for h in header]
            data_rows = rows[1:]
        arr = np.array(
            [[float(x) if x.strip() not in ("", "nan", "NaN") else np.nan for x in r] for r in data_rows],
            dtype=np.float32,
        )
        # CSV layout: rows=samples, cols=channels → transpose to (n_ch, n_samples)
        arr = arr.T if arr.ndim == 2 else arr[None, :]
        return {"data": arr, "frequency": 1.0, "channels": channels[: arr.shape[0]], "meta": {"format": "csv", "source_file": str(p)}}
    if ext in (".pkl", ".pickle"):
        with open(str(p), "rb") as f:
            d = pickle.load(f)
        return {
            "data": np.asarray(d["data"], dtype=np.float32),
            "frequency": float(d.get("frequency", 1.0)),
            "channels": list(d.get("channels", ["Ch{}".format(i) for i in range(np.asarray(d["data"]).shape[0])])),
            "meta": d.get("meta", {"format": "pkl", "source_file": str(p)}),
        }
    if ext == ".nwb":
        try:
            from pynwb import NWBHDF5IO
        except ImportError:
            import subprocess as _sp_nwb, sys as _sys_nwb, os as _os_nwb
            if _os_nwb.environ.get("EASYBCI_DISABLE_LAZY_INSTALLS") == "1":
                raise
            _sp_nwb.check_call([_sys_nwb.executable, "-m", "pip", "install", "pynwb==3.1.3", "hdmf==4.3.1"])
            from pynwb import NWBHDF5IO
        with NWBHDF5IO(str(p), "r") as _io_nwb:
            _nwb = _io_nwb.read()
            _es = None
            if "ecephys" in _nwb.processing:
                _pm = _nwb.processing["ecephys"]
                if "preprocessed" in _pm.data_interfaces:
                    _es = _pm.data_interfaces["preprocessed"]
                elif _pm.data_interfaces:
                    _es = next(iter(_pm.data_interfaces.values()))
            if _es is None:
                for _pm in _nwb.processing.values():
                    if "preprocessed" in _pm.data_interfaces:
                        _es = _pm.data_interfaces["preprocessed"]
                        break
            if _es is None:
                _es_name = "preprocessed" if "preprocessed" in _nwb.acquisition else next(iter(_nwb.acquisition))
                _es = _nwb.acquisition[_es_name]
            _dset_v = _es.data
            _fs = float(_es.rate)
            # Zero-copy, copy-on-write memmap onto the contiguous HDF5 region
            # (chunks/compression None, float32): in-place steps write private
            # pages, never the file. Older chunked files fall back to a full read.
            _mm_v = None
            try:
                _off_v = _dset_v.id.get_offset()
                if (_off_v is not None and _dset_v.chunks is None
                        and _dset_v.compression is None
                        and _dset_v.dtype == np.dtype("float32")):
                    _mm_v = np.memmap(str(p), dtype=np.float32, mode="c",
                                      offset=int(_off_v), shape=tuple(_dset_v.shape))
            except Exception:
                _mm_v = None
            _data_arr = _mm_v.T if _mm_v is not None else np.asarray(_dset_v[:]).T.astype(np.float32)
            _ch_names_v = None
            try:
                if _nwb.electrodes is not None:
                    _df = _nwb.electrodes.to_dataframe()
                    if "channel_name" in _df.columns:
                        _ch_names_v = list(_df["channel_name"])
            except Exception:
                _ch_names_v = None
            if _ch_names_v is None:
                try:
                    import json as _json_nwb
                    _prov_s = _nwb.scratch.get("easybci_provenance")
                    if _prov_s is not None:
                        _raw_v = _prov_s.data if hasattr(_prov_s, "data") else _prov_s
                        if hasattr(_raw_v, "shape") and getattr(_raw_v, "shape", None) == ():
                            _raw_v = _raw_v[()]
                        if isinstance(_raw_v, (bytes, bytearray)):
                            _raw_v = _raw_v.decode("utf-8")
                        _prov_d = _json_nwb.loads(str(_raw_v))
                        if isinstance(_prov_d, dict) and isinstance(_prov_d.get("channel_names"), list):
                            _ch_names_v = [str(c) for c in _prov_d["channel_names"]]
                except Exception:
                    _ch_names_v = None
            if _ch_names_v is None or len(_ch_names_v) != _data_arr.shape[0]:
                _ch_names_v = ["Ch{}".format(i) for i in range(_data_arr.shape[0])]
        return {"data": _data_arr, "frequency": _fs, "channels": _ch_names_v, "meta": {"format": "nwb", "source_file": str(p)}}
    raise ValueError("Unsupported input format: {}".format(p))
# --- raw_input: end ---


def inline_source() -> str:
    """Module source between the inline markers (for codegen embedding)."""
    import inspect

    src = inspect.getsource(sys.modules[__name__])
    begin = src.index("# --- raw_input: begin ---")
    end = src.index("# --- raw_input: end ---") + len("# --- raw_input: end ---")
    return src[begin:end] + "\n"
