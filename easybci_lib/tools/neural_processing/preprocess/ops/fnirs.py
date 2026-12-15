"""fNIRS executors: raw intensity -> optical density, modified Beer-Lambert
law to HbO / HbR, and short-separation regression of systemic signals."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _ch_types,
    _copy_d,
    _mne_apply,
    _not_applied,
    _parse_kv,
)

# --- ops_fnirs: begin ---
import numpy as np


def _has_fnirs_locs(d, kind):
    info = d.get("_mne_info")
    types = _ch_types(d)
    if info is None or kind not in types:
        return False
    return all(np.any(np.asarray(info["chs"][i]["loc"][3:9]) != 0)
               for i, t in enumerate(types) if t == kind and i < len(info["chs"]))


def op_optical_density(d, param):
    """Convert raw CW amplitude to optical density (MNE ``optical_density``)."""
    import mne
    op = "optical_density"
    if not _has_fnirs_locs(d, "fnirs_cw_amplitude"):
        return _not_applied(d, op, "no_raw_fnirs",
                            "needs fnirs_cw_amplitude channels with source/detector positions")

    def fn(raw):
        return mne.preprocessing.nirs.optical_density(raw, verbose="ERROR"), {}

    out = _mne_apply(d, op, fn)
    out["meta"]["data_unit"] = "OD"
    return out


def op_modified_beer_lambert(d, param):
    """Optical density -> HbO / HbR concentration (``modified_beer_lambert:ppf=6``)."""
    import mne
    op = "modified_beer_lambert"
    out0 = _copy_d(d)
    cfg = _parse_kv(param, ("ppf",), {"ppf": "6"}, out0["meta"], op)
    if not _has_fnirs_locs(d, "fnirs_od"):
        return _not_applied(d, op, "needs_optical_density",
                            "insert optical_density before modified_beer_lambert")
    ppf = float(cfg["ppf"])

    def fn(raw):
        return mne.preprocessing.nirs.beer_lambert_law(raw, ppf=ppf), {"ppf": ppf}

    out = _mne_apply(out0, op, fn)
    out["meta"]["data_unit"] = "M"
    return out


def op_short_separation_regression(d, param):
    """Regress the nearest short-separation channel (same chromophore /
    wavelength) out of every long channel (``max_dist=0.01`` m)."""
    import mne
    op = "short_separation_regression"
    out = _copy_d(d)
    cfg = _parse_kv(param, ("max_dist",), {"max_dist": "0.01"}, out["meta"], op)
    info = d.get("_mne_info")
    types = _ch_types(d)
    kinds = {"hbo", "hbr", "fnirs_od"}
    if info is None or not kinds & set(types):
        return _not_applied(d, op, "no_fnirs_signal",
                            "run optical_density (and modified_beer_lambert) first")
    max_dist = float(cfg["max_dist"])
    raw = mne.io.RawArray(np.asarray(d["data"], dtype=np.float64), info, verbose="ERROR")
    dist = np.asarray(mne.preprocessing.nirs.source_detector_distances(raw.info))
    rows = [i for i, t in enumerate(types) if t in kinds]
    short = [i for i in rows if dist[i] < max_dist]
    long_ = [i for i in rows if dist[i] >= max_dist]
    if not short or not long_:
        return _not_applied(d, op, "no_short_or_long_channels",
                            "found {} short / {} long channels at max_dist={} m".format(
                                len(short), len(long_), max_dist))

    def group(i):
        return types[i] if types[i] != "fnirs_od" else round(float(info["chs"][i]["loc"][9]))

    data = np.array(d["data"], dtype=np.float64, copy=True)
    src = {i: np.asarray(info["chs"][i]["loc"][3:6]) for i in rows}
    used = {}
    for i in long_:
        cands = [j for j in short if group(j) == group(i)]
        if not cands:
            continue
        j = min(cands, key=lambda c: float(np.linalg.norm(src[c] - src[i])))
        design = np.column_stack([data[j], np.ones(data.shape[1])])
        beta = np.linalg.lstsq(design, data[i], rcond=None)[0]
        data[i] = data[i] - beta[0] * data[j]
        used[d["channels"][i]] = d["channels"][j]
    out["data"] = data.astype(np.float32)
    return _applied(out, op, n_short=len(short), n_long=len(long_), max_dist=max_dist,
                    regressed=used)
# --- ops_fnirs: end ---
