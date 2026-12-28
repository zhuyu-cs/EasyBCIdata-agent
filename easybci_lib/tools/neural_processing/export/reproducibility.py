"""Pipeline reproducibility verification — smoke test, hash checks, Dockerfile.

Provides:
1. Smoke test: run pipeline.py in subprocess, verify output matches results/
2. Input hash verification: SHA256 full-file hash check before re-execution
3. Dockerfile generation: optional container for one-click reproducibility

Integrates with the mini-repo builder (export/repo_builder.py).
"""

from datetime import datetime, timezone
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from easybci_lib.tools.neural_processing.export.layout_spec import code_dir as _code_dir, rel_code as _rel_code

logger = logging.getLogger(__name__)


def compute_file_hash(filepath: str, algorithm: str = "sha256") -> str:
    """Compute full-content hash (default SHA256).

    For a single file: chunked hash of contents.
    For a directory: hash of a canonical manifest mapping each relative
    file path (sorted) to its file content hash. BIDS / multi-run datasets
    are commonly passed as a directory rather than a single file, so the
    helper accepts either — re-hashing the same tree always yields the
    same digest.
    """
    p = Path(filepath)
    if p.is_dir():
        manifest: Dict[str, str] = {}
        for child in sorted(p.rglob("*")):
            if child.is_file():
                rel = str(child.relative_to(p))
                manifest[rel] = compute_file_hash(str(child), algorithm)
        h = hashlib.new(algorithm)
        h.update(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()
    h = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def write_input_hash(meta_dir: str, input_path: str) -> Dict[str, Any]:
    """Write comprehensive input hash info to meta/input_ref.json.

    Extends the basic input_ref with full SHA256 (not just first 1MB).
    Accepts either a single file or a directory tree (BIDS / multi-run).

    Parameters
    ----------
    meta_dir : str
        Path to the meta/ directory in the mini-repo.
    input_path : str
        Path to the original input data file or directory.

    Returns
    -------
    Dict with hash info written to input_ref.json.
    """
    path = Path(input_path)
    meta = Path(meta_dir)
    meta.mkdir(parents=True, exist_ok=True)

    ref: Dict[str, Any] = {
        "path": str(path.resolve()) if path.exists() else input_path,
        "filename": path.name,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if path.is_dir():
        ref["is_directory"] = True
        files = [f for f in path.rglob("*") if f.is_file()]
        ref["size_bytes"] = sum(f.stat().st_size for f in files)
        ref["file_count"] = len(files)
        # Manifest-of-content-hashes for the whole tree.
        ref["sha256"] = compute_file_hash(str(path))
        # Partial hash is meaningless across multiple files; reuse the full
        # tree hash so callers that only inspect sha256_1mb still see a
        # stable fingerprint.
        ref["sha256_1mb"] = ref["sha256"]
    elif path.exists():
        stat = path.stat()
        ref["size_bytes"] = stat.st_size
        ref["modified"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime))
        ref["sha256"] = compute_file_hash(str(path))
        # Also store partial hash for quick checks
        sha_partial = hashlib.sha256()
        with open(path, "rb") as f:
            sha_partial.update(f.read(1024 * 1024))
        ref["sha256_1mb"] = sha_partial.hexdigest()

    ref_path = meta / "input_ref.json"
    ref_path.write_text(
        json.dumps(ref, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return ref


def verify_input_hash(mini_repo_dir: str, input_path: Optional[str] = None) -> Dict[str, Any]:
    """Verify that the input file hasn't changed since the mini-repo was built.

    Parameters
    ----------
    mini_repo_dir : str
        Path to the mini-repo root.
    input_path : str, optional
        Override input path. If None, reads from meta/input_ref.json.

    Returns
    -------
    Dict with verification result: {valid, message, details}.
    """
    repo_root = Path(mini_repo_dir)
    meta_path = repo_root / "plan" / "input_ref.json"
    if not meta_path.exists():
        meta_path = repo_root / "meta" / "input_ref.json"
    if not meta_path.exists():
        return {"valid": False, "message": "No input_ref.json found in plan/ or meta/"}

    try:
        ref = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"valid": False, "message": f"Failed to read input_ref.json: {exc}"}

    # Determine input file path
    data_path = input_path or ref.get("path", "")
    if not data_path or not Path(data_path).exists():
        return {
            "valid": False,
            "message": f"Input file not found: {data_path}",
            "stored_path": ref.get("path"),
        }

    # Verify size first (fast check)
    actual_size = Path(data_path).stat().st_size
    expected_size = ref.get("size_bytes")
    if expected_size is not None and actual_size != expected_size:
        return {
            "valid": False,
            "message": (
                f"File size mismatch: expected {expected_size} bytes, "
                f"got {actual_size} bytes. Input data has changed."
            ),
        }

    # Verify hash
    stored_hash = ref.get("sha256") or ref.get("sha256_1mb")
    if not stored_hash:
        return {"valid": True, "message": "No hash stored for comparison (legacy format)"}

    if ref.get("sha256"):
        actual_hash = compute_file_hash(data_path)
        hash_type = "full"
    else:
        sha = hashlib.sha256()
        with open(data_path, "rb") as f:
            sha.update(f.read(1024 * 1024))
        actual_hash = sha.hexdigest()
        hash_type = "1mb"

    if actual_hash == stored_hash:
        return {
            "valid": True,
            "message": f"Input file verified ({hash_type} SHA256 match).",
            "hash_type": hash_type,
        }
    else:
        return {
            "valid": False,
            "message": (
                f"Hash mismatch ({hash_type}): input data has been modified since "
                f"this pipeline was exported."
            ),
            "expected": stored_hash[:16] + "...",
            "actual": actual_hash[:16] + "...",
        }


def smoke_test_pipeline(
    mini_repo_dir: str,
    timeout_seconds: int = 300,
    verify_output: bool = True,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the exported pipeline.py as a smoke test and verify output.

    Executes code/run.py (or code/pipeline.py directly) in a subprocess,
    optionally comparing output hash with existing results/.

    Parameters
    ----------
    mini_repo_dir : str
        Path to the mini-repo root directory.
    timeout_seconds : int
        Maximum execution time (default 5 minutes).
    verify_output : bool
        If True, compare output with existing results/.
    python_executable : str, optional
        Python binary to use. Default: same as current interpreter.

    Returns
    -------
    Dict with: success, stdout, stderr, execution_time_s, output_verified, details.
    """
    repo = Path(mini_repo_dir)
    code_dir = _code_dir(repo)
    results_dir = repo / "results"

    # Find the script to execute
    run_script = code_dir / "run.py"
    pipeline_script = code_dir / "pipeline.py"
    config_path = repo / "plan" / "config.yaml"

    if not pipeline_script.exists():
        return {"success": False, "error": f"{_rel_code(repo, 'pipeline.py')} not found in mini-repo"}

    python = python_executable or sys.executable

    # Determine command
    if run_script.exists() and config_path.exists():
        cmd = [python, str(run_script), "--config", str(config_path)]
    else:
        cmd = [python, str(pipeline_script)]

    # Capture existing output files and hashes for numerical verification
    existing_hashes: Dict[str, str] = {}
    existing_files: Dict[str, Path] = {}
    search_roots = [repo / "preprocessed_output", results_dir]
    if verify_output:
        for root in search_roots:
            if not root.exists():
                continue
            for f in sorted(root.rglob("*")):
                if f.is_file() and f.suffix in (".pkl", ".npz", ".hdf5", ".h5", ".npy", ".nwb"):
                    existing_hashes[f.name] = compute_file_hash(str(f))
                    existing_files[f.name] = f

    # Use a temp directory for smoke test output to avoid overwriting
    with tempfile.TemporaryDirectory(prefix="easybci_smoke_") as tmp_out:
        env_override = {
            "EASYBCI_SMOKE_TEST": "1",
            "EASYBCI_OUTPUT_DIR": tmp_out,
        }
        import os
        env = {**os.environ, **env_override}

        start_time = time.time()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=str(code_dir),
                env=env,
            )
            execution_time = time.time() - start_time
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Pipeline execution timed out after {timeout_seconds}s",
                "execution_time_s": timeout_seconds,
            }
        except OSError as exc:
            return {"success": False, "error": f"Failed to execute pipeline: {exc}"}

        result: Dict[str, Any] = {
            "success": proc.returncode == 0,
            "returncode": proc.returncode,
            "execution_time_s": round(execution_time, 2),
            "stdout": proc.stdout[-2000:] if proc.stdout else "",
            "stderr": proc.stderr[-2000:] if proc.stderr else "",
        }

        if proc.returncode != 0:
            result["error"] = f"Pipeline exited with code {proc.returncode}"
            return result

        # Verify output consistency (numerical array comparison when reference files exist)
        if verify_output and existing_hashes:
            output_verified = _verify_output_consistency(
                tmp_out, existing_hashes, ref_files=existing_files
            )
            result["output_verified"] = output_verified["verified"]
            result["output_verdict"] = output_verified.get("verdict")
            result["output_details"] = output_verified.get("details", "")
            result["comparisons"] = output_verified.get("comparisons", [])
        else:
            result["output_verified"] = None
            result["output_details"] = "No previous output to compare against."

        return result


def _extract_numeric_payload(path: Path) -> Dict[str, Any]:
    """Load arrays + optional labels/trials from NWB, HDF5, NPZ, NPY, or PKL."""
    import numpy as np

    ext = path.suffix.lower()
    if ext == ".nwb":
        from pynwb import NWBHDF5IO

        with NWBHDF5IO(str(path), "r") as io:
            nwb = io.read()
            series = None
            if "ecephys" in nwb.processing:
                mod = nwb.processing["ecephys"]
                if "preprocessed" in mod.data_interfaces:
                    series = mod.data_interfaces["preprocessed"]
                elif mod.data_interfaces:
                    first = next(iter(mod.data_interfaces.values()))
                    if hasattr(first, "electrical_series") and first.electrical_series:
                        series = next(iter(first.electrical_series.values()))
                    elif hasattr(first, "data"):
                        series = first
            if series is None:
                for mod in nwb.processing.values():
                    if "preprocessed" in mod.data_interfaces:
                        series = mod.data_interfaces["preprocessed"]
                        break
                    for iface in mod.data_interfaces.values():
                        if hasattr(iface, "data"):
                            series = iface
                            break
                    if series is not None:
                        break
            if series is None and nwb.acquisition:
                key = "preprocessed" if "preprocessed" in nwb.acquisition else next(iter(nwb.acquisition))
                series = nwb.acquisition[key]
            if series is None:
                raise ValueError(f"no continuous data series found in NWB {path}")
            arr = np.asarray(series.data[:], dtype=np.float64)
            trials_df = None
            if nwb.trials is not None and len(nwb.trials) > 0:
                df = nwb.trials.to_dataframe()
                trials_df = {
                    col: [str(v) for v in df[col].tolist()]
                    for col in df.columns
                }
            return {"arrays": {"data": arr}, "labels": None, "trials": trials_df}

    if ext in (".h5", ".hdf5"):
        import h5py

        arrays: Dict[str, Any] = {}
        labels = None
        with h5py.File(str(path), "r") as f:
            def _visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    if obj.dtype.kind in ("i", "u", "f"):
                        arrays[name] = np.asarray(obj[:], dtype=np.float64)
                    elif name.endswith("labels"):
                        nonlocal labels
                        labels = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in obj[:]]
            f.visititems(_visit)
        return {"arrays": arrays, "labels": labels, "trials": None}

    if ext == ".npz":
        z = np.load(str(path), allow_pickle=False)
        arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files if z[k].dtype.kind in ("i", "u", "f")}
        labels = [str(v) for v in z["labels"].tolist()] if "labels" in z.files else None
        return {"arrays": arrays, "labels": labels, "trials": None}

    if ext == ".npy":
        return {"arrays": {"data": np.asarray(np.load(str(path), allow_pickle=False), dtype=np.float64)},
                "labels": None, "trials": None}

    if ext == ".pkl":
        import pickle

        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if isinstance(obj, dict):
            arrays = {}
            for k in ("data", "epochs", "X"):
                if k in obj and obj[k] is not None:
                    arrays[k] = np.asarray(obj[k], dtype=np.float64)
            labels = [str(v) for v in np.asarray(obj["labels"]).tolist()] if "labels" in obj and obj["labels"] is not None else None
            return {"arrays": arrays, "labels": labels, "trials": None}
        return {"arrays": {"data": np.asarray(obj, dtype=np.float64)}, "labels": None, "trials": None}

    raise ValueError(f"unsupported numeric comparison extension: {ext}")


def compare_numeric_outputs(
    ref_path: Path | str,
    cand_path: Path | str,
    *,
    rtol_std: float = 1e-5,
    min_corr: float = 0.99999,
) -> Dict[str, Any]:
    """Compare two neural output files array-by-array and issue a reproducibility verdict.

    Verdicts:
    - ``BIT_EXACT``: identical shapes, zero max_abs_diff, identical labels & trials.
    - ``NUMERICALLY_EQUIVALENT``: max_abs_diff <= rtol_std * std, min_channel_corr >= min_corr,
      and identical labels & trials.
    - ``DIVERGED``: shape/key mismatch, NaN divergence, numerical drift, or label mismatch.
    """
    import numpy as np

    rp, cp = Path(ref_path), Path(cand_path)
    try:
        ref = _extract_numeric_payload(rp)
        cand = _extract_numeric_payload(cp)
    except Exception as exc:
        return {
            "file": rp.name,
            "verdict": "DIVERGED",
            "verified": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if set(ref["arrays"]) != set(cand["arrays"]):
        return {
            "file": rp.name,
            "verdict": "DIVERGED",
            "verified": False,
            "error": f"array key mismatch: ref={sorted(ref['arrays'])} cand={sorted(cand['arrays'])}",
        }

    labels_exact = ref["labels"] == cand["labels"]
    trials_exact = ref["trials"] == cand["trials"]

    worst_max = 0.0
    worst_med = 0.0
    worst_corr = 1.0
    worst_tol = 0.0
    all_bit_exact = labels_exact and trials_exact
    all_num_equiv = labels_exact and trials_exact
    shapes: Dict[str, List[int]] = {}

    for key in sorted(ref["arrays"]):
        a = ref["arrays"][key]
        b = cand["arrays"][key]
        shapes[key] = list(a.shape)
        if a.shape != b.shape:
            return {
                "file": rp.name,
                "verdict": "DIVERGED",
                "verified": False,
                "error": f"shape mismatch for {key}: {a.shape} vs {b.shape}",
            }
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if not np.array_equal(nan_a, nan_b):
            return {
                "file": rp.name,
                "verdict": "DIVERGED",
                "verified": False,
                "error": f"NaN mask mismatch for {key}",
            }
        valid = ~nan_a
        if not valid.any():
            continue
        diff = np.abs(a[valid] - b[valid])
        max_diff = float(np.max(diff))
        med_diff = float(np.median(diff))
        std_ref = float(np.std(a[valid]))
        tol = max(rtol_std * std_ref, 1e-12)
        worst_max = max(worst_max, max_diff)
        worst_med = max(worst_med, med_diff)
        worst_tol = max(worst_tol, tol)

        # Channel-wise Pearson correlation (for 2-D/3-D signals; flat 1-D otherwise).
        a2 = a.reshape(-1, a.shape[-1]) if a.ndim >= 2 else a.reshape(1, -1)
        b2 = b.reshape(-1, b.shape[-1]) if b.ndim >= 2 else b.reshape(1, -1)
        for row_a, row_b in zip(a2, b2):
            mask = np.isfinite(row_a) & np.isfinite(row_b)
            if mask.sum() < 2:
                continue
            ra = row_a[mask] - np.mean(row_a[mask])
            rb = row_b[mask] - np.mean(row_b[mask])
            na, nb = float(np.linalg.norm(ra)), float(np.linalg.norm(rb))
            if na > 1e-30 and nb > 1e-30:
                c = float(np.dot(ra, rb) / (na * nb))
                worst_corr = min(worst_corr, c)

        if max_diff > 0.0:
            all_bit_exact = False
        if max_diff > tol or worst_corr < min_corr:
            all_num_equiv = False

    if all_bit_exact:
        verdict = "BIT_EXACT"
    elif all_num_equiv:
        verdict = "NUMERICALLY_EQUIVALENT"
    else:
        verdict = "DIVERGED"

    return {
        "file": rp.name,
        "verdict": verdict,
        "verified": verdict in ("BIT_EXACT", "NUMERICALLY_EQUIVALENT"),
        "shapes": shapes,
        "max_abs_diff": worst_max,
        "median_abs_diff": worst_med,
        "tolerance": worst_tol,
        "min_channel_corr": round(worst_corr, 8),
        "labels_exact": labels_exact,
        "trials_exact": trials_exact,
    }


def write_reproducibility_certificate(
    work_dir: Path | str,
    comparisons: List[Dict[str, Any]],
    *,
    chunk_invariance: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist ``QC_out/reproducibility_certificate.json`` with aggregate verdict."""
    wd = Path(work_dir)
    qc_dir = wd / "preprocessed_output" / "QC_out"
    qc_dir.mkdir(parents=True, exist_ok=True)
    verdicts = [c.get("verdict") for c in comparisons]
    if not verdicts or any(v == "DIVERGED" for v in verdicts):
        overall = "DIVERGED" if verdicts else "UNVERIFIED"
    elif all(v == "BIT_EXACT" for v in verdicts):
        overall = "BIT_EXACT"
    else:
        overall = "NUMERICALLY_EQUIVALENT"

    cert = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": overall,
        "verified": overall in ("BIT_EXACT", "NUMERICALLY_EQUIVALENT"),
        "n_files_compared": len(comparisons),
        "comparisons": comparisons,
    }
    if chunk_invariance is not None:
        cert["chunk_invariance"] = chunk_invariance
    out = qc_dir / "reproducibility_certificate.json"
    out.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _clone_workdir_for_replay(repo: Path, dst: Path) -> None:
    """Create a lightweight isolated replay copy of a mini-repo (no raw data copied)."""
    import shutil

    for sub in ("plan", "code"):
        src_sub = repo / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, dst / sub, dirs_exist_ok=True)
    mp_src = repo / "middle_process"
    if mp_src.is_dir():
        mp_dst = dst / "middle_process"
        mp_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("inputs_routing.json", "proposal.confirmed", "deep_inspect_report.json"):
            fp = mp_src / fname
            if fp.is_file():
                shutil.copy2(fp, mp_dst / fname)
    (dst / "preprocessed_output").mkdir(parents=True, exist_ok=True)


def verify_chunk_invariance(
    work_dir: Path | str,
    *,
    chunks: tuple[int, ...] = (32, 64, 128),
    interrupt_resume: bool = False,
    python_executable: Optional[str] = None,
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    """Verify numerical equivalence across streaming filter chunk sizes and interrupt-resume."""
    import os

    repo = Path(work_dir)
    cdir = _code_dir(repo)
    pipeline_script = cdir / "pipeline.py"
    if not pipeline_script.is_file():
        return {"verified": False, "verdict": "DIVERGED", "error": f"{pipeline_script} not found"}

    py = python_executable or sys.executable
    ref_files = {
        f.name: f
        for f in sorted((repo / "preprocessed_output").rglob("*"))
        if f.is_file() and f.suffix in (".nwb", ".pkl", ".h5", ".npz")
    }
    if not ref_files:
        return {"verified": False, "verdict": "DIVERGED", "error": "no reference outputs in preprocessed_output/"}

    def _compare_dir(tmp_repo: Path) -> List[Dict[str, Any]]:
        cand_map = {
            f.name: f
            for f in (tmp_repo / "preprocessed_output").rglob("*")
            if f.is_file() and f.suffix in (".nwb", ".pkl", ".h5", ".npz")
        }
        comps: List[Dict[str, Any]] = []
        for name, rp in ref_files.items():
            cp = cand_map.get(name)
            if cp is None:
                comps.append({"file": name, "verdict": "DIVERGED", "verified": False, "error": "missing"})
            else:
                comps.append(compare_numeric_outputs(rp, cp))
        return comps

    chunk_results: List[Dict[str, Any]] = []
    for ch in chunks:
        with tempfile.TemporaryDirectory(prefix=f"easybci_chunk_{ch}_") as tmp_dir:
            tmp_repo = Path(tmp_dir)
            _clone_workdir_for_replay(repo, tmp_repo)
            tmp_cdir = _code_dir(tmp_repo)
            tmp_pipe = tmp_cdir / "pipeline.py"
            env = {
                **os.environ,
                "EASYBCI_FILTER_CHUNK_S": str(ch),
                "EASYBCI_BATCH_CHUNK": str(ch),
                "PYTHONHASHSEED": "42",
            }
            t0 = time.monotonic()
            proc = subprocess.run(
                [py, str(tmp_pipe), str(tmp_repo)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                cwd=str(tmp_cdir),
                env=env,
            )
            elapsed = round(time.monotonic() - t0, 3)
            if proc.returncode != 0:
                chunk_results.append({
                    "chunk": ch,
                    "verified": False,
                    "verdict": "DIVERGED",
                    "elapsed_s": elapsed,
                    "error": (proc.stderr or proc.stdout or "")[-500:],
                })
                continue
            comps = _compare_dir(tmp_repo)
            ok = all(c["verified"] for c in comps)
            verdict = "BIT_EXACT" if ok and all(c["verdict"] == "BIT_EXACT" for c in comps) else (
                "NUMERICALLY_EQUIVALENT" if ok else "DIVERGED"
            )
            chunk_results.append({
                "chunk": ch,
                "verified": ok,
                "verdict": verdict,
                "elapsed_s": elapsed,
                "comparisons": comps,
            })

    resume_result: Optional[Dict[str, Any]] = None
    if interrupt_resume:
        with tempfile.TemporaryDirectory(prefix="easybci_resume_") as tmp_dir:
            tmp_repo = Path(tmp_dir)
            _clone_workdir_for_replay(repo, tmp_repo)
            tmp_cdir = _code_dir(tmp_repo)
            tmp_pipe = tmp_cdir / "pipeline.py"
            routing_p = tmp_repo / "middle_process" / "inputs_routing.json"
            file_ids: List[str] = []
            if routing_p.is_file():
                try:
                    rt = json.loads(routing_p.read_text(encoding="utf-8"))
                    file_ids = [
                        str(e.get("file_id"))
                        for e in (rt.get("inputs") or [])
                        if isinstance(e, dict) and e.get("file_id")
                    ]
                except (OSError, ValueError):
                    file_ids = []

            # Split into two sequential passes (simulated interrupt after first half + resume).
            batches = [file_ids[: max(1, len(file_ids) // 2)], file_ids[max(1, len(file_ids) // 2):]] if len(file_ids) >= 2 else [[]]
            batches = [b for b in batches if b] or [[]]
            t0 = time.monotonic()
            failed_err = None
            for batch in batches:
                env = {**os.environ, "PYTHONHASHSEED": "42"}
                if batch:
                    env["EASYBCI_FILE_IDS"] = ",".join(batch)
                proc = subprocess.run(
                    [py, str(tmp_pipe), str(tmp_repo)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    cwd=str(tmp_cdir),
                    env=env,
                )
                if proc.returncode != 0:
                    failed_err = (proc.stderr or proc.stdout or "")[-500:]
                    break
            elapsed = round(time.monotonic() - t0, 3)
            if failed_err is not None:
                resume_result = {
                    "verified": False,
                    "verdict": "DIVERGED",
                    "n_passes": len(batches),
                    "elapsed_s": elapsed,
                    "error": failed_err,
                }
            else:
                comps = _compare_dir(tmp_repo)
                ok = all(c["verified"] for c in comps)
                verdict = "BIT_EXACT" if ok and all(c["verdict"] == "BIT_EXACT" for c in comps) else (
                    "NUMERICALLY_EQUIVALENT" if ok else "DIVERGED"
                )
                resume_result = {
                    "verified": ok,
                    "verdict": verdict,
                    "n_passes": len(batches),
                    "elapsed_s": elapsed,
                    "comparisons": comps,
                }

    all_checks = list(chunk_results) + ([resume_result] if resume_result is not None else [])
    all_ok = bool(all_checks) and all(r["verified"] for r in all_checks)
    overall = (
        "BIT_EXACT"
        if all_ok and all(r["verdict"] == "BIT_EXACT" for r in all_checks)
        else ("NUMERICALLY_EQUIVALENT" if all_ok else "DIVERGED")
    )
    summary: Dict[str, Any] = {
        "verified": all_ok,
        "verdict": overall,
        "chunks_tested": list(chunks),
        "interrupt_resume_requested": bool(interrupt_resume),
        "runs": chunk_results,
    }
    if resume_result is not None:
        summary["interrupt_resume"] = resume_result
    all_comps = [c for r in all_checks for c in (r.get("comparisons") or [])]
    cert_path = write_reproducibility_certificate(repo, all_comps, chunk_invariance=summary)
    summary["certificate_path"] = str(cert_path)
    return summary


def _verify_output_consistency(
    output_dir: str,
    expected_hashes: Dict[str, str],
    *,
    ref_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Compare smoke test outputs against expected references using numerical equivalence.

    Never returns ``verified=True`` silently when hashes differ and reference
    arrays cannot be numerically verified.
    """
    out = Path(output_dir)
    found_files = (
        list(out.rglob("*.pkl"))
        + list(out.rglob("*.npz"))
        + list(out.rglob("*.npy"))
        + list(out.rglob("*.nwb"))
        + list(out.rglob("*.h5"))
        + list(out.rglob("*.hdf5"))
    )

    if not found_files and expected_hashes:
        return {
            "verified": False,
            "verdict": "DIVERGED",
            "details": "Smoke test produced no output files.",
            "comparisons": [],
        }

    if not expected_hashes:
        return {
            "verified": True,
            "verdict": "UNVERIFIED",
            "details": "Smoke test completed; no reference output for comparison.",
            "comparisons": [],
        }

    details: List[str] = []
    comparisons: List[Dict[str, Any]] = []
    all_verified = True

    for name, expected_hash in expected_hashes.items():
        matching = [f for f in found_files if f.name == name]
        if not matching:
            all_verified = False
            details.append(f"{name}: NOT produced")
            comparisons.append({"file": name, "verdict": "DIVERGED", "verified": False, "error": "missing"})
            continue

        cand = matching[0]
        actual_hash = compute_file_hash(str(cand))
        if actual_hash == expected_hash:
            details.append(f"{name}: BIT_EXACT (byte-identical)")
            comparisons.append({"file": name, "verdict": "BIT_EXACT", "verified": True, "max_abs_diff": 0.0})
            continue

        ref_path = (ref_files or {}).get(name)
        if ref_path is not None and ref_path.is_file():
            comp = compare_numeric_outputs(ref_path, cand)
            comparisons.append(comp)
            if not comp["verified"]:
                all_verified = False
            details.append(
                f"{name}: {comp['verdict']} (max_abs_diff={comp.get('max_abs_diff')})"
            )
        else:
            all_verified = False
            details.append(f"{name}: DIVERGED (hash differs and no reference file provided for numerical verification)")
            comparisons.append({"file": name, "verdict": "DIVERGED", "verified": False, "error": "hash_mismatch_unverified"})

    verdict = (
        "BIT_EXACT"
        if all_verified and all(c.get("verdict") == "BIT_EXACT" for c in comparisons)
        else ("NUMERICALLY_EQUIVALENT" if all_verified else "DIVERGED")
    )
    return {
        "verified": all_verified,
        "verdict": verdict,
        "details": "; ".join(details),
        "comparisons": comparisons,
    }


def generate_dockerfile(
    mini_repo_dir: str,
    python_version: str = "3.11",
    base_image: str = "python",
    include_gpu: bool = False,
) -> str:
    """Generate a Dockerfile for the mini-repo.

    Parameters
    ----------
    mini_repo_dir : str
        Path to the mini-repo root.
    python_version : str
        Python version for the base image.
    base_image : str
        Base image name (default: "python", or "nvidia/cuda" for GPU).
    include_gpu : bool
        If True, use NVIDIA CUDA base image.

    Returns
    -------
    Dockerfile content as string.
    """
    repo = Path(mini_repo_dir)

    # Read requirements
    reqs_path = _code_dir(repo) / "requirements.txt"
    requirements = ""
    if reqs_path.exists():
        requirements = reqs_path.read_text(encoding="utf-8").strip()

    # Determine base image
    if include_gpu:
        base = f"nvidia/cuda:12.1.0-runtime-ubuntu22.04"
        python_install = f"""
RUN apt-get update && apt-get install -y python{python_version} python3-pip && \\
    ln -sf /usr/bin/python{python_version} /usr/bin/python && \\
    apt-get clean && rm -rf /var/lib/apt/lists/*
"""
    else:
        base = f"{base_image}:{python_version}-slim"
        python_install = ""

    # Check if config.yaml exists
    has_config = (repo / "plan" / "config.yaml").exists()
    reqs_rel = _rel_code(repo, "requirements.txt")
    run_cmd = (
        f'CMD ["python", "{_rel_code(repo, "run.py")}", "--config", "plan/config.yaml"]'
        if has_config
        else f'CMD ["python", "{_rel_code(repo, "pipeline.py")}"]'
    )

    dockerfile = f"""# Auto-generated Dockerfile for EasyBCI reproducible pipeline
# Built from mini-repo: {repo.name}
FROM {base}
{python_install}
WORKDIR /pipeline

# Install dependencies
COPY {reqs_rel} /pipeline/{reqs_rel}
RUN pip install --no-cache-dir -r {reqs_rel}

# Copy pipeline code and configuration (includes plan/input_ref.json)
COPY code/ /pipeline/code/
COPY plan/ /pipeline/plan/

# Create output directory
RUN mkdir -p /pipeline/preprocessed_output

# Run the pipeline
{run_cmd}
"""

    return dockerfile


def write_dockerfile(mini_repo_dir: str, include_gpu: bool = False) -> str:
    """Generate and write Dockerfile to the mini-repo.

    Returns the path to the written Dockerfile.
    """
    content = generate_dockerfile(mini_repo_dir, include_gpu=include_gpu)
    dockerfile_path = Path(mini_repo_dir) / "Dockerfile"
    dockerfile_path.write_text(content, encoding="utf-8")
    return str(dockerfile_path)


def generate_docker_compose(mini_repo_dir: str, input_path: str = "") -> str:
    """Generate a docker-compose.yml for easy execution.

    Parameters
    ----------
    mini_repo_dir : str
        Path to the mini-repo.
    input_path : str
        Path to input data file (mounted as volume).

    Returns
    -------
    docker-compose.yml content as string.
    """
    repo_name = Path(mini_repo_dir).name.lower().replace(" ", "_")

    volumes = ["./results:/pipeline/results"]
    if input_path:
        volumes.append(f"{input_path}:/pipeline/data/input:ro")

    volumes_str = "\n".join(f"      - {v}" for v in volumes)

    compose = f"""# Auto-generated docker-compose for reproducible pipeline execution
version: "3.8"

services:
  pipeline:
    build: .
    container_name: {repo_name}
    volumes:
{volumes_str}
    environment:
      - PYTHONUNBUFFERED=1
"""

    return compose


def full_reproducibility_check(
    mini_repo_dir: str,
    input_path: Optional[str] = None,
    run_smoke_test: bool = True,
    generate_docker: bool = True,
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    """Run a complete reproducibility verification suite on a mini-repo.

    Steps:
    1. Verify input data hash (hasn't changed)
    2. Run smoke test (pipeline.py executes without error)
    3. Verify output consistency (results match previous run)
    4. Optionally generate Dockerfile for container reproducibility

    Parameters
    ----------
    mini_repo_dir : str
        Path to the mini-repo root.
    input_path : str, optional
        Override input data path.
    run_smoke_test : bool
        Whether to execute the pipeline smoke test.
    generate_docker : bool
        Whether to generate Dockerfile.
    timeout_seconds : int
        Smoke test timeout.

    Returns
    -------
    Dict with comprehensive verification report.
    """
    report: Dict[str, Any] = {
        "mini_repo": mini_repo_dir,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checks": {},
    }

    # 1. Input hash verification
    hash_result = verify_input_hash(mini_repo_dir, input_path)
    report["checks"]["input_hash"] = hash_result

    # 2. Structure check (required files exist)
    structure_result = _check_repo_structure(mini_repo_dir)
    report["checks"]["structure"] = structure_result

    # 3. Smoke test
    if run_smoke_test and structure_result.get("valid"):
        smoke_result = smoke_test_pipeline(
            mini_repo_dir,
            timeout_seconds=timeout_seconds,
        )
        report["checks"]["smoke_test"] = smoke_result
    else:
        report["checks"]["smoke_test"] = {
            "skipped": True,
            "reason": "Structure check failed" if not structure_result.get("valid") else "Disabled",
        }

    # 4. Generate Dockerfile
    if generate_docker:
        try:
            dockerfile_path = write_dockerfile(mini_repo_dir)
            compose_content = generate_docker_compose(mini_repo_dir, input_path or "")
            compose_path = Path(mini_repo_dir) / "docker-compose.yml"
            compose_path.write_text(compose_content, encoding="utf-8")
            report["checks"]["docker"] = {
                "success": True,
                "dockerfile": dockerfile_path,
                "compose": str(compose_path),
            }
        except Exception as exc:
            report["checks"]["docker"] = {"success": False, "error": str(exc)}

    # Overall verdict
    all_valid = all(
        c.get("valid", c.get("success", True))
        for c in report["checks"].values()
        if not c.get("skipped")
    )
    report["reproducible"] = all_valid
    report["summary"] = (
        "All reproducibility checks passed."
        if all_valid
        else "Some checks failed — see details."
    )

    return report


def _check_repo_structure(mini_repo_dir: str) -> Dict[str, Any]:
    """Verify the mini-repo has all required files."""
    repo = Path(mini_repo_dir)
    required = [
        _rel_code(repo, "pipeline.py"),
        _rel_code(repo, "requirements.txt"),
        "plan/config.yaml",
        "meta/input_ref.json",
    ]
    optional = [
        _rel_code(repo, "run.py"),
        "results/",
        "figures/",
        "README.md",
        "plan/reasoning.md",
        "meta/pipeline_record.json",
    ]

    missing = [f for f in required if not (repo / f).exists()]
    present_optional = [f for f in optional if (repo / f).exists()]

    return {
        "valid": len(missing) == 0,
        "missing_required": missing,
        "present_optional": present_optional,
        "message": (
            "All required files present."
            if not missing
            else f"Missing: {', '.join(missing)}"
        ),
    }
