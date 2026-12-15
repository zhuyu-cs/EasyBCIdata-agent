"""MEG hardware executors: Maxwell filtering (SSS / tSSS) and CTF gradient
compensation. Both need the original MNE measurement info."""
from easybci_lib.tools.neural_processing.preprocess.ops._common import (  # noqa: F401
    _copy_d,
    _mne_apply,
    _not_applied,
    _parse_kv,
)
from easybci_lib.tools.neural_processing.quality.data_rank import note_rank_reducer  # noqa: F401

# --- ops_meg: begin ---
import os as _mg_os


def _meg_info(d):
    info = d.get("_mne_info")
    if info is None:
        return None
    types = {ch["kind"] for ch in info["chs"]}
    import mne
    meg_kind = mne.io.constants.FIFF.FIFFV_MEG_CH
    return info if meg_kind in types else None


def op_maxwell_filter(d, param):
    """Signal-space separation (SSS) / temporal SSS of FIF MEG data.

    param: ``st=<s>`` (tSSS buffer; 0 = plain SSS), ``calibration=<path>``,
    ``cross_talk=<path>``, ``origin=auto`` (relative paths resolve against
    the recording's directory). The SSS dimension caps the data rank.
    """
    import mne
    op = "maxwell_filter"
    out0 = _copy_d(d)
    cfg = _parse_kv(param, ("st",), {"st": "0", "calibration": "", "cross_talk": "", "origin": "auto"},
                    out0["meta"], op)
    info = _meg_info(d)
    if info is None or not info.get("dig"):
        return _not_applied(d, op, "not_fif_meg",
                            "maxwell_filter needs a FIF MEG recording with digitisation")
    src_dir = _mg_os.path.dirname(str((d.get("meta") or {}).get("source_file") or ""))

    def _path(p):
        if not p:
            return None
        return p if _mg_os.path.isabs(p) or not src_dir else _mg_os.path.join(src_dir, p)

    st = float(cfg["st"])

    def fn(raw):
        new = mne.preprocessing.maxwell_filter(
            raw, origin=cfg["origin"], st_duration=st or None,
            calibration=_path(cfg["calibration"]), cross_talk=_path(cfg["cross_talk"]),
            verbose="ERROR")
        nfree = int(new.info["proc_history"][0]["max_info"]["sss_info"]["nfree"])
        return new, {"sss_dim": nfree, "st": st}

    try:
        out = _mne_apply(out0, op, fn)
    except Exception as exc:
        return _not_applied(d, op, "maxwell_failed", str(exc))
    meg = [c for c, t in zip(out["channels"], out["meta"].get("ch_types") or [])
           if t in ("mag", "grad")]
    note_rank_reducer(out, op, 0, channels=meg, cap=out["meta"][op]["sss_dim"])
    print("[maxwell_filter] SSS dimension {}{}".format(
        out["meta"][op]["sss_dim"], ", tSSS {} s".format(st) if st else ""))
    return out


def op_ctf_grad_comp(d, param):
    """Apply CTF synthetic-gradiometer compensation (``ctf_grad_comp:grade=3``)."""
    op = "ctf_grad_comp"
    out0 = _copy_d(d)
    cfg = _parse_kv(param, ("grade",), {"grade": "3"}, out0["meta"], op)
    info = _meg_info(d)
    if info is None or not info.get("comps"):
        return _not_applied(d, op, "not_ctf", "gradient compensation exists only for CTF MEG data")

    def fn(raw):
        prev = raw.compensation_grade
        raw.apply_gradient_compensation(int(cfg["grade"]), verbose="ERROR")
        return {"grade": int(cfg["grade"]), "previous_grade": prev}

    return _mne_apply(out0, op, fn)
# --- ops_meg: end ---
