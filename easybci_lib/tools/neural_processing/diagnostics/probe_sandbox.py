"""Controlled read-only diagnostic sandbox for exploratory neural data analysis.

Enforces three runtime invariants:
1. Source & sealed-container immutability: probes can only write inside their
   own archival directory ``<work_dir>/middle_process/probes/<probe_id>/``.
2. Raw-signal non-leakage: stdout/stderr and JSON summaries are scrubbed to
   prevent raw waveform sample arrays from entering the LLM context.
3. Evaluation non-leakage wall: while a decoder search is active (unfinalized),
   reads of ``eval_set.json`` and search predictions are blocked inside probes.
"""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from easybci_agent.source_data_guard import (
    register_source_directory,
    register_source_path,
    snapshot_source_files,
    verify_source_integrity,
)

_BLOCKED_IMPORTS = frozenset({
    "subprocess",
    "pty",
    "ctypes",
    "cffi",
    "importlib",
    "multiprocessing",
    "concurrent.futures",
    "socket",
    "http",
    "urllib",
    "requests",
    "httpx",
    "ftplib",
    "smtplib",
})

_BLOCKED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
})

_BLOCKED_ATTR_CALLS = frozenset({
    "system",
    "popen",
    "spawn",
    "spawnl",
    "spawnv",
    "execv",
    "execve",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "rename",
    "replace",
    "move",
    "truncate",
    "chmod",
    "chown",
})

_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z_])[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z_])")
_DEFAULT_MAX_NUMERIC_RUN = 64
_DEFAULT_MAX_OUTPUT_CHARS = 4000


class ProbeViolation(ValueError):
    """Raised when a diagnostic probe violates static or runtime invariants."""


def validate_probe_ast(code: str) -> List[str]:
    """Static AST check rejecting disallowed imports and mutating primitives."""
    violations: List[str] = []
    if not code or not code.strip():
        return ["probe code is empty"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if alias.name in _BLOCKED_IMPORTS or root in _BLOCKED_IMPORTS:
                    violations.append(f"disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if mod in _BLOCKED_IMPORTS or root in _BLOCKED_IMPORTS:
                violations.append(f"disallowed import-from: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_CALL_NAMES:
                violations.append(f"disallowed call: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _BLOCKED_ATTR_CALLS:
                violations.append(f"disallowed mutating/exec call: .{node.func.attr}()")
    return violations


def _is_pure_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def sanitize_probe_json(
    obj: Any,
    *,
    max_numeric_run: int = _DEFAULT_MAX_NUMERIC_RUN,
    _redactions: Optional[List[str]] = None,
    _path: str = "$",
) -> Tuple[Any, List[str]]:
    """Recursively redact raw numeric sample arrays from JSON summary payloads."""
    redactions = _redactions if _redactions is not None else []
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            clean_v, _ = sanitize_probe_json(
                v,
                max_numeric_run=max_numeric_run,
                _redactions=redactions,
                _path=f"{_path}.{k}",
            )
            out[k] = clean_v
        return out, redactions
    if isinstance(obj, list):
        if len(obj) > max_numeric_run and all(_is_pure_number(x) for x in obj):
            redactions.append(
                f"redacted numeric array at {_path} (len={len(obj)} > {max_numeric_run})"
            )
            return {"_redacted_raw_array": True, "length": len(obj)}, redactions
        # Also catch 2-D numeric matrices such as channel x sample arrays.
        if obj and all(isinstance(row, list) for row in obj):
            total_nums = sum(
                len(row) for row in obj if all(_is_pure_number(x) for x in row)
            )
            if total_nums > max_numeric_run and all(
                all(_is_pure_number(x) for x in row) for row in obj
            ):
                redactions.append(
                    f"redacted numeric matrix at {_path} (total_values={total_nums} > {max_numeric_run})"
                )
                return {
                    "_redacted_raw_matrix": True,
                    "rows": len(obj),
                    "total_values": total_nums,
                }, redactions
        cleaned_list = []
        for idx, item in enumerate(obj):
            clean_item, _ = sanitize_probe_json(
                item,
                max_numeric_run=max_numeric_run,
                _redactions=redactions,
                _path=f"{_path}[{idx}]",
            )
            cleaned_list.append(clean_item)
        return cleaned_list, redactions
    return obj, redactions


def _line_is_numeric_dump(line: str, max_numeric_run: int) -> bool:
    nums = _NUM_TOKEN_RE.findall(line)
    if len(nums) > max_numeric_run:
        return True
    # High-density numeric line (e.g. numpy array repr wrapped across lines).
    if len(nums) >= 6:
        stripped = re.sub(r"[\s,\[\]\(\);]+", "", line)
        num_chars = sum(len(n) for n in nums)
        if stripped and (num_chars / len(stripped)) >= 0.70:
            return True
    return False


def sanitize_probe_output(
    text: str,
    *,
    max_numeric_run: int = _DEFAULT_MAX_NUMERIC_RUN,
    max_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
) -> Tuple[str, List[str]]:
    """Scrub raw waveform sample dumps from text output while keeping summaries."""
    if not text:
        return "", []

    redactions: List[str] = []
    # If the entire stdout is valid JSON, sanitize structurally first.
    stripped_all = text.strip()
    if stripped_all.startswith("{") or stripped_all.startswith("["):
        try:
            parsed = json.loads(stripped_all)
            cleaned, json_redactions = sanitize_probe_json(
                parsed, max_numeric_run=max_numeric_run
            )
            serialized = json.dumps(cleaned, ensure_ascii=False, indent=2)
            if len(serialized) > max_chars:
                serialized = serialized[:max_chars] + f"\n...[truncated {len(serialized)} chars]"
            return serialized, json_redactions
        except (ValueError, TypeError):
            pass

    lines = text.splitlines()
    out_lines: List[str] = []
    run_nums = 0
    run_lines: List[str] = []

    def _flush_run() -> None:
        nonlocal run_nums, run_lines
        if not run_lines:
            return
        if run_nums > max_numeric_run:
            redactions.append(
                f"redacted raw numeric block ({run_nums} numbers across {len(run_lines)} lines)"
            )
            out_lines.append(
                f"[REDACTED_RAW_SIGNAL: {run_nums} numeric values blocked — "
                "return summary statistics instead]"
            )
        else:
            out_lines.extend(run_lines)
        run_nums = 0
        run_lines = []

    for line in lines:
        nums = _NUM_TOKEN_RE.findall(line)
        if len(nums) > max_numeric_run:
            _flush_run()
            redactions.append(f"redacted raw numeric line ({len(nums)} numbers)")
            out_lines.append(
                f"[REDACTED_RAW_SIGNAL: {len(nums)} numeric values blocked — "
                "return summary statistics instead]"
            )
            continue
        if _line_is_numeric_dump(line, max_numeric_run):
            run_nums += len(nums)
            run_lines.append(line)
        else:
            _flush_run()
            out_lines.append(line)
    _flush_run()

    cleaned_text = "\n".join(out_lines)
    if len(cleaned_text) > max_chars:
        cleaned_text = cleaned_text[:max_chars] + f"\n...[truncated {len(cleaned_text)} chars]"
    return cleaned_text, redactions


def _sealed_eval_paths(work_dir: Path) -> List[str]:
    """Return paths sealed against probe reads during an active decoder search."""
    search_dir = work_dir / "middle_process" / "search"
    finalized = search_dir / "finalized.json"
    if not search_dir.is_dir() or finalized.is_file():
        return []
    sealed: List[str] = []
    eval_set = search_dir / "eval_set.json"
    if eval_set.exists():
        sealed.append(os.path.realpath(str(eval_set)))
    preds = search_dir / "predictions"
    if preds.exists():
        sealed.append(os.path.realpath(str(preds)))
    return sealed


def _build_harness_script(
    user_code: str,
    *,
    probe_dir: Path,
    work_dir: Path,
    data_paths: List[str],
    sealed_read_paths: List[str],
) -> str:
    """Wrap user probe code in a runtime read-only + anti-leakage guard."""
    cfg = {
        "probe_dir": os.path.realpath(str(probe_dir)),
        "work_dir": os.path.realpath(str(work_dir)),
        "data_paths": [os.path.realpath(os.path.expanduser(p)) for p in data_paths],
        "sealed_read_paths": [os.path.realpath(p) for p in sealed_read_paths],
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False)
    indented = textwrap.indent(user_code, "    ")
    return f'''# EasyBCI diagnostic probe sandbox harness (auto-generated)
import builtins as _b
import io as _io
import json as _json
import os as _os
import pathlib as _pl
import shutil as _sh

_CFG = _json.loads({cfg_json!r})
_PROBE_DIR = _CFG["probe_dir"]
_SEALED_READ = _CFG["sealed_read_paths"]
PROBE_DIR = _pl.Path(_PROBE_DIR)
WORK_DIR = _pl.Path(_CFG["work_dir"])
DATA_PATHS = list(_CFG["data_paths"])


def _real(p):
    return _os.path.realpath(_os.path.expanduser(_os.fspath(p)))


def _is_under(path, root):
    return path == root or path.startswith(root + _os.sep)


def _check_read(p):
    rp = _real(p)
    for sealed in _SEALED_READ:
        if _is_under(rp, sealed):
            raise PermissionError(
                "diagnostic_probe: locked evaluation artifact is sealed until finalize(): " + str(p)
            )


def _check_write(p):
    rp = _real(p)
    if not _is_under(rp, _PROBE_DIR):
        raise PermissionError(
            "diagnostic_probe: read-only sandbox blocks write outside probe_dir: " + str(p)
        )


def _is_write_mode(mode):
    if not isinstance(mode, str):
        return False
    return any(ch in mode for ch in ("w", "a", "x", "+"))


_orig_open = _b.open
_orig_io_open = _io.open
_orig_os_open = _os.open
_orig_path_open = _pl.Path.open


def _guarded_open(file, mode="r", *args, **kwargs):
    if not isinstance(file, int):
        if _is_write_mode(mode):
            _check_write(file)
        else:
            _check_read(file)
    return _orig_open(file, mode, *args, **kwargs)


def _guarded_os_open(path, flags, *args, **kwargs):
    write_mask = (
        getattr(_os, "O_WRONLY", 1)
        | getattr(_os, "O_RDWR", 2)
        | getattr(_os, "O_CREAT", 64)
        | getattr(_os, "O_TRUNC", 512)
        | getattr(_os, "O_APPEND", 1024)
    )
    if flags & write_mask:
        _check_write(path)
    else:
        _check_read(path)
    return _orig_os_open(path, flags, *args, **kwargs)


def _guarded_path_open(self, mode="r", *args, **kwargs):
    if _is_write_mode(mode):
        _check_write(self)
    else:
        _check_read(self)
    return _orig_path_open(self, mode, *args, **kwargs)


def _deny_mut(name):
    def _fn(path, *args, **kwargs):
        _check_write(path)
        raise PermissionError("diagnostic_probe: mutating operation blocked: " + name)
    return _fn


def _guarded_write_text(self, data, encoding="utf-8", errors=None, newline=None):
    _check_write(self)
    with _orig_open(self, "w", encoding=encoding, errors=errors, newline=newline) as fh:
        return fh.write(data)


def _guarded_write_bytes(self, data):
    _check_write(self)
    with _orig_open(self, "wb") as fh:
        return fh.write(data)


_b.open = _guarded_open
_io.open = _guarded_open
_os.open = _guarded_os_open
_pl.Path.open = _guarded_path_open
_pl.Path.write_text = _guarded_write_text
_pl.Path.write_bytes = _guarded_write_bytes
_pl.Path.unlink = _deny_mut("Path.unlink")
_pl.Path.rmdir = _deny_mut("Path.rmdir")
_pl.Path.rename = _deny_mut("Path.rename")
_pl.Path.replace = _deny_mut("Path.replace")
_os.remove = _deny_mut("os.remove")
_os.unlink = _deny_mut("os.unlink")
_os.rmdir = _deny_mut("os.rmdir")
_os.rename = _deny_mut("os.rename")
_os.replace = _deny_mut("os.replace")
_os.truncate = _deny_mut("os.truncate")
_sh.rmtree = _deny_mut("shutil.rmtree")
_sh.move = _deny_mut("shutil.move")


def _run_user_probe():
{indented}


_run_user_probe()
'''


def _make_probe_id(code: str, probe_name: str = "") -> str:
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:8]
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", probe_name.strip()).strip("_")[:24]
    return f"{ts}_{slug}_{digest}" if slug else f"{ts}_{digest}"


def run_probe(
    code: str,
    work_dir: str | Path,
    data_paths: Iterable[str] = (),
    *,
    timeout_s: int = 60,
    probe_name: str = "",
    max_numeric_run: int = _DEFAULT_MAX_NUMERIC_RUN,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a read-only diagnostic Python probe and archive sanitized output."""
    wd = Path(work_dir).expanduser().resolve()
    paths = [str(Path(p).expanduser()) for p in (data_paths or []) if str(p).strip()]

    # Register every input path with source_data_guard before running anything.
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            register_source_directory(str(pp))
        else:
            register_source_path(str(pp))

    ast_violations = validate_probe_ast(code)
    if ast_violations:
        return {
            "success": False,
            "source": "diagnostic_probe",
            "blocked": True,
            "guard": "probe_ast_guard",
            "violations": ast_violations,
            "error": "Diagnostic probe blocked by static safety check: " + "; ".join(ast_violations),
        }

    probe_id = _make_probe_id(code, probe_name)
    probe_dir = wd / "middle_process" / "probes" / probe_id
    probe_dir.mkdir(parents=True, exist_ok=True)
    user_script_path = probe_dir / "probe.py"
    user_script_path.write_text(code, encoding="utf-8")

    sealed_read = _sealed_eval_paths(wd)
    harness_src = _build_harness_script(
        code,
        probe_dir=probe_dir,
        work_dir=wd,
        data_paths=paths,
        sealed_read_paths=sealed_read,
    )

    before_snapshot = snapshot_source_files()
    t0 = time.monotonic()
    py = python_executable or sys.executable

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["EASYBCI_PROBE_ID"] = probe_id
    env["EASYBCI_PROBE_DIR"] = str(probe_dir)
    env["PYTHONHASHSEED"] = "42"

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_probe_harness.py",
        delete=False,
        encoding="utf-8",
    ) as tf:
        tf.write(harness_src)
        harness_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [py, str(harness_path)],
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_s)),
            cwd=str(probe_dir),
            env=env,
        )
        elapsed_s = round(time.monotonic() - t0, 3)
        timed_out = False
        raw_stdout = proc.stdout or ""
        raw_stderr = proc.stderr or ""
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.monotonic() - t0, 3)
        timed_out = True
        raw_stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        raw_stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        returncode = -1
    finally:
        try:
            harness_path.unlink(missing_ok=True)
        except OSError:
            pass

    integrity_violations = verify_source_integrity(before_snapshot)

    clean_stdout, stdout_redactions = sanitize_probe_output(
        raw_stdout, max_numeric_run=max_numeric_run
    )
    clean_stderr, stderr_redactions = sanitize_probe_output(
        raw_stderr, max_numeric_run=max_numeric_run
    )
    all_redactions = stdout_redactions + stderr_redactions

    # If the probe wrote summary.json inside probe_dir, sanitize and surface it.
    probe_summary: Optional[Any] = None
    summary_file = probe_dir / "summary.json"
    if summary_file.is_file():
        try:
            raw_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            probe_summary, sum_redactions = sanitize_probe_json(
                raw_summary, max_numeric_run=max_numeric_run
            )
            all_redactions.extend(sum_redactions)
            summary_file.write_text(
                json.dumps(probe_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (OSError, ValueError):
            probe_summary = None
    elif clean_stdout.strip().startswith("{"):
        try:
            probe_summary = json.loads(clean_stdout)
        except ValueError:
            probe_summary = None

    blocked_by_runtime = (
        returncode != 0 and "diagnostic_probe:" in (raw_stderr + raw_stdout)
    )
    success = (returncode == 0) and (not timed_out) and (not integrity_violations)

    (probe_dir / "stdout_sanitized.txt").write_text(clean_stdout, encoding="utf-8")
    if clean_stderr:
        (probe_dir / "stderr_sanitized.txt").write_text(clean_stderr, encoding="utf-8")

    artifacts = sorted(
        str(p.relative_to(probe_dir))
        for p in probe_dir.rglob("*")
        if p.is_file() and p.name not in ("probe.py", "result.json", "stdout_sanitized.txt", "stderr_sanitized.txt")
    )

    result: Dict[str, Any] = {
        "success": success,
        "source": "diagnostic_probe",
        "probe_id": probe_id,
        "probe_dir": str(probe_dir),
        "work_dir": str(wd),
        "returncode": returncode,
        "elapsed_s": elapsed_s,
        "timed_out": timed_out,
        "blocked": blocked_by_runtime,
        "raw_signal_redacted": bool(all_redactions),
        "redactions": all_redactions,
        "stdout": clean_stdout,
        "stderr": clean_stderr,
        "probe_summary": probe_summary,
        "artifacts": artifacts,
        "source_integrity_ok": not integrity_violations,
        "source_integrity_violations": integrity_violations,
        "evidence_ref": {
            "source": "diagnostic_probe",
            "probe_id": probe_id,
            "script_path": str(user_script_path),
            "result_path": str(probe_dir / "result.json"),
        },
    }
    if not success:
        if timed_out:
            result["error"] = f"Diagnostic probe timed out after {timeout_s}s"
        elif integrity_violations:
            result["error"] = "Source integrity violation: " + "; ".join(integrity_violations)
        elif blocked_by_runtime:
            result["guard"] = "probe_runtime_sandbox"
            result["error"] = clean_stderr.strip().splitlines()[-1] if clean_stderr.strip() else "Blocked by probe sandbox"
        else:
            result["error"] = (
                clean_stderr.strip().splitlines()[-1]
                if clean_stderr.strip()
                else f"Probe exited with code {returncode}"
            )

    (probe_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return result
