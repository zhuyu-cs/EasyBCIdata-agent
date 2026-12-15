"""Deep decoders: the user's frozen train / eval scripts (or an approved
adapter) behind the standard interface in ``interface.md``.

Data reaches the scripts as one AI_ready-style pickle per input file. Eval
data never carries labels; the scripts return predictions and EasyBCI computes
the score, so every decoder is ranked by the same metric.
"""
from __future__ import annotations

import re
import time
from typing import Dict, Optional, Tuple

from easybci_lib import resource_budget
from easybci_lib.tools.neural_processing.codegen.script_runner import run_python
from easybci_lib.tools.neural_processing.decoder.runtime.data import CandidateDataError, assemble

# --- dv_deep: begin ---
import json
import pickle
from pathlib import Path
from typing import Any, List

import numpy as np


def _write_rows(dest: Path, data: Any, rows: List[int], *, with_labels: bool) -> List[int]:
    """Write ``rows`` of a Part as one pickle per file; returns the rows in prediction order."""
    dest.mkdir(parents=True, exist_ok=True)
    fids = list(dict.fromkeys(data.ids[i][0] for i in rows))
    for fid in fids:
        sel = [i for i in rows if data.ids[i][0] == fid]
        p = {"epochs": data.X[sel], "frequency": data.sfreq, "channels": data.channels,
             "trial_index": np.asarray([data.ids[i][1] for i in sel]), "file_id": fid}
        if with_labels:
            p["labels"] = data.y[sel]
        with open(dest / f"{fid}.pkl", "wb") as f:
            pickle.dump(p, f)
    return [i for fid in fids for i in rows if data.ids[i][0] == fid]


def read_predictions_file(path: Path, *, n_expected: int) -> List[Any]:
    try:
        preds = json.loads(Path(path).read_text(encoding="utf-8"))["predictions"]
    except (OSError, ValueError, KeyError, TypeError):
        raise CandidateDataError("prediction_file", f"{path} is not {{\"predictions\": [...]}}")
    if not isinstance(preds, list) or len(preds) != n_expected:
        raise CandidateDataError("prediction_count",
                                 f"eval script returned {len(preds) if isinstance(preds, list) else '?'} "
                                 f"predictions for {n_expected} trials")
    return preds


def fit_rows(d: Path, train: Any, score: Any, stop: Any, *, train_fn, predict_fn) -> List[Any]:
    """One train + eval run of the scripts in ``d``; predictions in ``score``'s own order.

    Early stopping (``--val``) reads ``stop`` — trials held back from training — or the training
    trials themselves, never the trials being scored. ``train_fn(d)`` trains into ``d / "ckpt"``;
    ``predict_fn(d, n)`` returns ``n`` predictions for ``d / "eval"``.
    """
    _write_rows(d / "train", train, list(range(len(train.ids))), with_labels=True)
    es = stop if stop is not None else train
    _write_rows(d / "val", es, list(range(len(es.ids))), with_labels=True)
    order = _write_rows(d / "eval", score, list(range(len(score.ids))), with_labels=False)
    train_fn(d)
    pred = predict_fn(d, len(order))
    back: List[Any] = [None] * len(order)      # files are written (and predicted) in file order
    for k, i in enumerate(order):
        back[i] = pred[k]
    return back
# --- dv_deep: end ---

Entry = Tuple[Path, List[str]]
_TORCH_RX = re.compile(r"^\s*(import|from)\s+torch\b", re.MULTILINE)


class DeepSetupError(ValueError):
    """A deep decoder that cannot be run (missing scripts)."""


class DeepRunError(RuntimeError):
    def __init__(self, role: str, result: Dict[str, Any]):
        super().__init__(f"{role} script failed (retcode {result.get('retcode')})")
        self.role = role
        self.result = result

    def summary(self) -> Dict[str, Any]:
        return {"code": f"deep_{self.role}_failed", "traceback": self.result.get("traceback"),
                "stderr_path": self.result.get("stderr_path")}


class DeepInterfaceError(RuntimeError):
    """The scripts do not follow the standard interface (found by the smoke run)."""

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.details = details


def entry_points(profile: Dict[str, Any], adapter: Optional[Dict[str, str]]) -> Dict[str, Entry]:
    if adapter:
        p = Path(adapter["path"])
        return {"train": (p, ["train"]), "eval": (p, ["eval"])}
    impl = profile.get("implementation") or {}
    if "train_script" not in impl or "eval_script" not in impl:
        raise DeepSetupError("the deep decoder needs the user's train and eval scripts "
                             "(define_decoder train_script= / eval_script=)")
    return {"train": (Path(impl["train_script"]["path"]), []),
            "eval": (Path(impl["eval_script"]["path"]), [])}


def mentions_torch(entries: Dict[str, Entry]) -> bool:
    for script, _ in entries.values():
        try:
            if _TORCH_RX.search(Path(script).read_text(encoding="utf-8")):
                return True
        except OSError:
            continue
    return False


def _env(seed: int, extra: Optional[Dict[str, str]]) -> Dict[str, str]:
    # validate.py runs the scripts with the same pinned thread count, so the score reproduces
    return {**resource_budget.scoring_thread_env(), "EASYBCI_SEED": str(seed), "PYTHONHASHSEED": str(seed),
            **(extra or {})}


def train(entries: Dict[str, Entry], *, cwd: Path, train_dir: Path, val_dir: Path, ckpt: Path, seed: int,
          max_epochs: Optional[int], python: Optional[str], timeout: Optional[int],
          env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    script, pre = entries["train"]
    args = pre + ["--train", str(train_dir), "--val", str(val_dir), "--out", str(ckpt)]
    if max_epochs:
        args += ["--max-epochs", str(int(max_epochs))]
    return run_python(script, args, cwd=cwd, label="deep_train", timeout=timeout,
                      env_extra=_env(seed, env_extra), python=python or None)


def predict(entries: Dict[str, Entry], *, cwd: Path, data_dir: Path, ckpt: Path, out: Path, seed: int,
            python: Optional[str], timeout: Optional[int], n_expected: int,
            env_extra: Optional[Dict[str, str]] = None) -> List[Any]:
    script, pre = entries["eval"]
    res = run_python(script, pre + ["--data", str(data_dir), "--ckpt", str(ckpt), "--out", str(out)],
                     cwd=cwd, label="deep_eval", timeout=timeout, env_extra=_env(seed, env_extra),
                     python=python or None)
    if not res["ok"]:
        raise DeepRunError("eval", res)
    return read_predictions_file(out, n_expected=n_expected)


def _command(entry: Entry, args: List[str], python: Optional[str]) -> str:
    return " ".join([python or "python", str(entry[0]), *entry[1], *args])


def smoke(entries: Dict[str, Entry], payloads: Dict[str, Dict[str, Any]], eval_set: Dict[str, Any], *,
          task: str, dest: Path, python: Optional[str], timeout: Optional[int], n_train: int = 16,
          n_eval: int = 8, train_ids: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:
    """Train one epoch on a few training trials and predict a few others, unlabelled.

    Uses the training split only (``train_ids``: the training trials of one model, e.g. one session
    of ``within_session``) — test trials are never touched — and raises
    ``DeepInterfaceError`` when the scripts do not follow the interface (arguments, checkpoint,
    prediction file, count, label set).
    """
    data, _ = assemble(payloads, eval_set, "train", task=task, ids=train_ids)
    if task == "regression":
        rr = list(range(len(data.ids)))
    else:   # round-robin over classes so the few training trials hold every class they can
        by_cls: Dict[str, List[int]] = {}
        for i, v in enumerate(data.y.tolist()):
            by_cls.setdefault(str(v), []).append(i)
        rr = [q[k] for k in range(max(map(len, by_cls.values()))) for q in by_cls.values() if k < len(q)]
    if len(rr) < 4:
        return {"skipped": "fewer than 4 training trials"}
    n_eval = min(n_eval, len(rr) // 2)
    tr_rows, ev_rows = sorted(rr[:min(n_train, len(rr) - n_eval)]), sorted(rr[-n_eval:])
    _write_rows(dest / "train", data, tr_rows, with_labels=True)
    order = _write_rows(dest / "eval", data, ev_rows, with_labels=False)
    t0 = time.monotonic()
    res = train(entries, cwd=dest, train_dir=dest / "train", val_dir=dest / "train", ckpt=dest / "ckpt", seed=42,
                max_epochs=1, python=python, timeout=timeout)
    train_s = round(time.monotonic() - t0, 1)
    targs = ["--train", str(dest / "train"), "--val", str(dest / "train"), "--out", str(dest / "ckpt"),
             "--max-epochs", "1"]
    if not res["ok"]:
        raise DeepInterfaceError("the train script failed on a one-epoch run", role="train",
                                 command=_command(entries["train"], targs, python), retcode=res.get("retcode"),
                                 stderr_tail=res.get("stderr_tail"), traceback=res.get("traceback"))
    if not (dest / "ckpt").exists():
        raise DeepInterfaceError("the train script exited 0 but wrote no checkpoint at --out", role="train",
                                 command=_command(entries["train"], targs, python))
    eargs = ["--data", str(dest / "eval"), "--ckpt", str(dest / "ckpt"), "--out", str(dest / "predictions.json")]
    t0 = time.monotonic()
    try:
        preds = predict(entries, cwd=dest, data_dir=dest / "eval", ckpt=dest / "ckpt",
                        out=dest / "predictions.json", seed=42, python=python, timeout=timeout,
                        n_expected=len(order))
    except DeepRunError as exc:
        raise DeepInterfaceError("the eval script failed", role="eval",
                                 command=_command(entries["eval"], eargs, python),
                                 retcode=exc.result.get("retcode"), stderr_tail=exc.result.get("stderr_tail"),
                                 traceback=exc.result.get("traceback"))
    except CandidateDataError as exc:
        raise DeepInterfaceError(str(exc), role="eval", command=_command(entries["eval"], eargs, python))
    if task == "regression":
        try:
            [float(v) for v in preds]
        except (TypeError, ValueError):
            raise DeepInterfaceError("regression predictions must be numbers", role="eval",
                                     command=_command(entries["eval"], eargs, python), sample=preds[:5])
    else:
        unknown = sorted({str(v) for v in preds} - {str(v) for v in data.y.tolist()})
        if unknown:
            raise DeepInterfaceError("predictions are not training labels", role="eval",
                                     command=_command(entries["eval"], eargs, python), unknown=unknown[:10],
                                     labels=sorted({str(v) for v in data.y.tolist()})[:20])
    return {"n_train": len(tr_rows), "n_eval": len(order), "train_seconds_one_epoch": train_s,
            "eval_seconds": round(time.monotonic() - t0, 1)}


_TORCH_PROBE = (
    "import json, torch\n"
    "n = torch.cuda.device_count()\n"
    "print(json.dumps({'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'device_count': n, "
    "'cuda_available': bool(torch.cuda.is_available())}))\n")


def torch_device(dest: Path, python: Optional[str]) -> Optional[Dict[str, Any]]:
    """What the scripts' interpreter sees: torch build and whether CUDA is usable. None if torch fails."""
    dest.mkdir(parents=True, exist_ok=True)
    probe = dest / "torch_probe.py"
    probe.write_text(_TORCH_PROBE, encoding="utf-8")
    res = run_python(probe, [], cwd=dest, label="torch_probe", timeout=120, python=python or None)
    if not res["ok"]:
        return None
    try:
        return json.loads(str(res.get("stdout_tail") or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
