"""Re-reference executors: explicit / mastoid references, bipolar montages,
derived bipolar channels and surface Laplacian."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _applied,
    _ch_types,
    _copy_d,
    _data_rows,
    _has_position,
    _mne_apply,
    _not_applied,
    _parse_kv,
    _to_mne_raw,
    _warn_meta,
)
from easybci_lib.tools.neural_processing.quality.data_rank import note_rank_reducer  # noqa: F401

# --- ops_reference: begin ---
import re as _rf_re

import numpy as np

_REF_TYPES = ("eeg", "ecog", "seeg", "dbs")
_MASTOID_PAIRS = (("M1", "M2"), ("A1", "A2"), ("TP9", "TP10"), ("LM", "RM"))
_BIPOLAR_AUTO_TYPES = {"seeg", "ecog", "dbs"}
_INVASIVE_MODALITIES = {"seeg", "ecog", "ieeg", "dbs"}
# Name prefixes of non-electrode inputs on invasive amplifiers (floor list;
# the chosen pairs are always reported).
_NON_CONTACT_PREFIXES = ("dc", "trig", "sti", "ekg", "ecg", "eog", "emg", "resp")


def _reref(d, op, ref, fields):
    """Re-reference the EEG-like channels to ``ref`` (names or "average")."""
    types = _ch_types(d)
    ch_type = next((t for t in _REF_TYPES if t in types), None)
    if ch_type is None:
        return _not_applied(d, op, "no_referenceable_channels", "needs EEG / ECoG / sEEG channels")

    def fn(raw):
        raw.set_eeg_reference(ref_channels=ref, projection=False, ch_type=ch_type, verbose="ERROR")
        return fields

    out = _mne_apply(d, op, fn)
    group = [c for c, t in zip(out["channels"], _ch_types(out)) if t == ch_type]
    note_rank_reducer(out, op, 1, channels=group)
    return out


def op_reref_channels(d, param):
    """Re-reference to the named channel(s) (their mean), or ``average``."""
    names = [t.strip() for t in str(param or "").split(",") if t.strip()]
    if not names:
        return _not_applied(d, "reref_channels", "no_reference", "reref_channels:<ch1>,<ch2> or average")
    if names == ["average"]:
        return _reref(d, "reref_channels", "average", {"reference": "average"})
    lower = {c.lower(): c for c in d["channels"]}
    missing = [n for n in names if n.lower() not in lower]
    if missing:
        return _not_applied(d, "reref_channels", "reference_not_present",
                            "channel(s) {} not in the recording".format(missing))
    ref = [lower[n.lower()] for n in names]
    return _reref(d, "reref_channels", ref, {"reference": ref})


def op_mastoid_reference(d, param):
    """Linked-mastoid reference; finds M1/M2, A1/A2, TP9/TP10 or LM/RM by name."""
    lower = {c.lower(): c for c in d["channels"]}
    ref, single = None, None
    for left, right in _MASTOID_PAIRS:
        hits = [lower[x.lower()] for x in (left, right) if x.lower() in lower]
        if len(hits) == 2:
            ref = hits
            break
        if hits and single is None:
            single = hits
    if ref is None and single:
        ref = single
    if ref is None:
        return _not_applied(d, "mastoid_reference", "no_mastoid_channels",
                            "no M1/M2, A1/A2, TP9/TP10 or LM/RM; use reref_channels:<ch>")
    out = _reref(d, "mastoid_reference", ref, {"reference": ref})
    if len(ref) == 1:
        _warn_meta(out["meta"], "[mastoid_reference] only one mastoid found ({}); "
                   "the reference is one-sided".format(ref[0]))
    return out


def _split_pair(token, channels):
    """``"a-b"`` -> (a, b) where both are channel names (names may contain '-')."""
    lower = {c.lower(): c for c in channels}
    for i, ch in enumerate(token):
        if ch == "-":
            a, b = token[:i].strip().lower(), token[i + 1:].strip().lower()
            if a in lower and b in lower:
                return lower[a], lower[b]
    return None


def _auto_pairs(channels, types, modality=""):
    invasive_rec = str(modality or "").strip().lower() in _INVASIVE_MODALITIES
    shanks = {}
    for c, t in zip(channels, types):
        if not (t in _BIPOLAR_AUTO_TYPES or (invasive_rec and t == "eeg")):
            continue
        m = _rf_re.match(r"^(.*?)(\d+)$", c.strip())
        if m and not m.group(1).strip().lower().startswith(_NON_CONTACT_PREFIXES):
            shanks.setdefault(m.group(1), []).append((int(m.group(2)), c))
    pairs = []
    for prefix in shanks:
        contacts = [c for _, c in sorted(shanks[prefix])]
        pairs += list(zip(contacts[:-1], contacts[1:]))
    return pairs


def op_bipolar_ref(d, param):
    """Bipolar montage: ``a-b,c-d`` or ``auto`` (adjacent contacts of each
    invasive shank / strip, by the trailing contact number; contacts are the
    sEEG / ECoG typed channels, or EEG-typed ones in an invasive recording).
    New channels come first; every channel used in a pair is replaced, the
    rest is kept."""
    import mne
    channels = list(d["channels"])
    p = str(param or "auto").strip() or "auto"
    if p.lower() == "auto":
        pairs = _auto_pairs(channels, _ch_types(d), (d.get("meta") or {}).get("modality"))
        if not pairs:
            return _not_applied(d, "bipolar_ref", "no_contact_sequence",
                                "auto pairs adjacent sEEG / ECoG contacts; name pairs a-b explicitly")
    else:
        pairs, bad = [], []
        for tok in [t for t in p.split(",") if t.strip()]:
            pr = _split_pair(tok.strip(), channels)
            (pairs.append(pr) if pr else bad.append(tok.strip()))
        if bad or not pairs:
            return _not_applied(d, "bipolar_ref", "unknown_pair",
                                "pair(s) {} do not name two channels".format(bad or p))
    names = ["{}-{}".format(a, b) for a, b in pairs]
    used = {c for pr in pairs for c in pr}
    rest = [c for c in channels if c not in used]

    def fn(raw):
        bip = mne.set_bipolar_reference(raw, [a for a, _ in pairs], [b for _, b in pairs],
                                        ch_name=names, drop_refs=False, copy=True, verbose="ERROR")
        bip.pick(names + rest)
        bip.reorder_channels(names + rest)
        return bip, {"pairs": names}

    return _mne_apply(d, "bipolar_ref", fn)


def op_derive_bipolar_channel(d, param):
    """Add derived difference channels, keeping the originals
    (``derive_bipolar_channel:VEOG=Fp1-Fz``). The type follows the name
    (EOG / ECG / EMG), else ``misc``."""
    import mne
    channels = list(d["channels"])
    specs, bad = [], []
    for tok in [t.strip() for t in str(param or "").split(",") if t.strip()]:
        name, _, expr = tok.partition("=")
        pr = _split_pair(expr, channels) if expr else None
        (specs.append((name.strip(), pr)) if name.strip() and pr else bad.append(tok))
    if bad or not specs:
        return _not_applied(d, "derive_bipolar_channel", "bad_spec",
                            "use NAME=a-b with two existing channels; got {}".format(bad or param))

    def fn(raw):
        data = raw.get_data()
        rows, kinds = [], []
        for name, (a, b) in specs:
            rows.append(data[raw.ch_names.index(a)] - data[raw.ch_names.index(b)])
            low = name.lower()
            kinds.append(next((k for k in ("eog", "ecg", "emg") if k in low), "misc"))
        extra = mne.io.RawArray(np.array(rows), mne.create_info([s[0] for s in specs],
                                raw.info["sfreq"], kinds), verbose="ERROR")
        raw.add_channels([extra], force_update_info=True)
        return {"derived": {s[0]: "{}-{}".format(*s[1]) for s in specs}}

    return _mne_apply(d, "derive_bipolar_channel", fn)


def op_laplacian_ref(d, param):
    """Surface Laplacian of the EEG channels; needs electrode positions.

    param: ``knn=4`` (subtract the mean of the k nearest electrodes) |
    ``method=spline`` (MNE current source density, written back onto the EEG
    channels so channel types are unchanged; unit becomes V/m^2).
    """
    import mne
    out0 = _copy_d(d)
    cfg = _parse_kv(param, ("knn",), {"knn": "4", "method": "knn"}, out0["meta"], "laplacian_ref")
    raw0 = _to_mne_raw(d)
    eeg = [c for c, t in zip(raw0.ch_names, raw0.get_channel_types()) if t == "eeg"]
    missing = [c for c in eeg if not _has_position(raw0.info, c)]
    if len(eeg) < 3 or missing:
        return _not_applied(d, "laplacian_ref", "no_positions",
                            "add set_montage:auto first (no position for {})".format(missing[:5] or eeg))
    method = (cfg["method"] or "knn").strip().lower()
    if method not in ("knn", "spline"):
        _warn_meta(out0["meta"], "[laplacian_ref] unknown method {!r}; falling back to 'knn'".format(method))
        method = "knn"
    k = int(cfg["knn"])

    def fn(raw):
        data = raw.get_data()
        idx = [raw.ch_names.index(c) for c in eeg]
        if method == "spline":
            csd = mne.preprocessing.compute_current_source_density(raw.copy().pick(eeg),
                                                                   verbose="ERROR")
            data[idx] = csd.get_data()
        else:
            xyz = np.array([raw.info["chs"][i]["loc"][:3] for i in idx])
            dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
            np.fill_diagonal(dist, np.inf)
            nn = np.argsort(dist, axis=1)[:, :min(k, len(idx) - 1)]
            src = data[idx].copy()
            data[idx] = src - src[nn].mean(axis=1)
        return mne.io.RawArray(data, raw.info, verbose="ERROR"), {"method": method, "k": k}

    out = _mne_apply(out0, "laplacian_ref", fn)
    if method == "spline":
        out["meta"]["data_unit"] = "V/m^2"
    return out


def op_common_median_ref(d, param):
    """Common Median Reference (CMR): subtract per-sample spatial median.

    Robust to outlier channels and large transient spikes on high-density
    arrays. Never mutates ``d["data"]``.

    param: ``mode`` (``global`` | ``shank``, default ``global``).
    In ``shank`` mode, channels sharing a non-numeric shank prefix with at
    least 3 contacts are median-referenced per shank; if fewer than 2 such
    groups exist, falls back to ``global`` with a recorded decision note.
    """
    out = _copy_d(d)
    cfg = _parse_kv(param, ("mode",), {"mode": "global"}, out["meta"], "common_median_ref")
    mode = (cfg["mode"] or "global").strip().lower()
    if mode not in ("global", "shank"):
        _warn_meta(out["meta"], "[common_median_ref] unknown mode {!r}; falling back to 'global'".format(mode))
        mode = "global"

    data = np.asarray(d["data"], dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 2:
        return _not_applied(d, "common_median_ref", "too_few_channels",
                            "needs at least 2 channels for common median reference")

    channels = list(d.get("channels") or [])
    rows = _data_rows(d)
    if len(rows) < 2:
        rows = list(range(data.shape[0]))

    res = data.copy()
    groups = []
    effective_mode = mode
    if mode == "shank":
        by_prefix = {}
        for idx in rows:
            cname = str(channels[idx]) if idx < len(channels) else str(idx)
            m = _rf_re.match(r"^(.*?)(\d+)$", cname.strip())
            if m and m.group(1).strip():
                by_prefix.setdefault(m.group(1).strip(), []).append(idx)
        shank_groups = [idxs for _, idxs in sorted(by_prefix.items()) if len(idxs) >= 3]
        if len(shank_groups) >= 2:
            groups = shank_groups
        else:
            effective_mode = "global"
            _warn_meta(out["meta"], "[common_median_ref] shank mode found <2 multi-contact groups; applied global CMR")
            groups = [rows]
    else:
        groups = [rows]

    touched = []
    for idxs in groups:
        sub = res[idxs]
        med = np.nanmedian(sub, axis=0, keepdims=True)
        res[idxs] = sub - med
        touched.extend(channels[i] for i in idxs if i < len(channels))

    out["data"] = res.astype(d["data"].dtype, copy=False)
    out["meta"]["reference"] = "cmr:" + effective_mode
    note_rank_reducer(out, "common_median_ref", 1, channels=touched)
    return _applied(out, "common_median_ref", mode=effective_mode, n_groups=len(groups), n_channels=len(touched))
# --- ops_reference: end ---
