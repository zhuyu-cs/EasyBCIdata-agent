"""Headroom kept free while EasyBCI runs scripts: CPU threads, priority, memory.

``runtime.resource_reserve`` (0–0.9, default 0.25) is the share of CPU and
memory left to the rest of the machine; ``runtime.subprocess_nice`` lowers the
priority of every script subprocess. 0 disables either.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any, Dict, Optional

try:
    import psutil as _psutil
except Exception:  # noqa: BLE001 — psutil is a base dependency; degrade if a wheel is broken
    _psutil = None

DEFAULT_RESERVE = 0.25
DEFAULT_NICE = 10
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# BLAS threads of everything a reported decoder score depends on (generated preprocessing,
# decoder fits in the search, validate.py). BLAS sums in a thread-count-dependent order; on a
# few dozen trials that last-bit difference flips predictions, so the score would follow the
# machine's core count. Single-threaded costs no measurable time here (the search runs
# candidates side by side instead).
SCORING_THREADS = 1


def scoring_thread_env() -> Dict[str, str]:
    """Thread variables pinned to ``SCORING_THREADS`` (overrides the user's: the score must not move)."""
    return {v: str(SCORING_THREADS) for v in THREAD_VARS}


def blas_lock_source(os_name: str = "os") -> str:
    """Lines a generated script runs before importing numpy, pinning its BLAS threads.

    Only when run as a program: imported (tests, in-process use) it leaves the caller's environment alone.
    """
    return (f"# BLAS threads fixed before numpy loads: the sums then run in one order, so the output\n"
            f"# does not depend on the machine's core count.\n"
            f"if __name__ == \"__main__\":\n"
            f"    for _v in {THREAD_VARS!r}:\n"
            f"        {os_name}.environ[_v] = \"{SCORING_THREADS}\"\n")


def _runtime_cfg() -> Dict[str, Any]:
    try:
        from easybci_cli.config import load_config
        return dict(load_config().get("runtime") or {})
    except Exception:  # noqa: BLE001 — config must never break a script run
        return {}


def _cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def reserve() -> float:
    try:
        r = float(_runtime_cfg().get("resource_reserve", DEFAULT_RESERVE))
    except (TypeError, ValueError):
        return DEFAULT_RESERVE
    return min(max(r, 0.0), 0.9)


def nice_level() -> int:
    try:
        return max(0, min(19, int(_runtime_cfg().get("subprocess_nice", DEFAULT_NICE))))
    except (TypeError, ValueError):
        return DEFAULT_NICE


def cpu_slots(parallel: int = 1) -> int:
    """Threads one of ``parallel`` concurrent jobs may use."""
    usable = int(_cpu_count() * (1.0 - reserve()))
    return max(1, usable // max(1, int(parallel)))


def max_parallel() -> int:
    return max(1, int(_cpu_count() * (1.0 - reserve())))


def memory_budget_mb() -> Optional[float]:
    """Available memory minus the reserve; None when it cannot be read."""
    try:
        from easybci_lib.tools.neural_processing.preprocess.memory_strategy import _get_available_memory_mb
        avail = float(_get_available_memory_mb())
    except Exception:  # noqa: BLE001
        return None
    return avail * (1.0 - reserve()) if avail > 0 else None


def thread_env(parallel: int = 1) -> Dict[str, str]:
    """Thread caps for a subprocess; variables the user already set are left alone."""
    n = str(cpu_slots(parallel))
    return {v: n for v in THREAD_VARS if v not in os.environ}


def preexec():
    """``preexec_fn`` that lowers the child's priority (POSIX only)."""
    level = nice_level()
    if sys.platform == "win32" or level <= 0:
        return None

    def _lower() -> None:
        try:
            os.nice(level)
        except OSError:
            pass
    return _lower


class PeakRss:
    """Poll a child process tree's resident memory; ``peak_mb`` after ``stop()``."""

    def __init__(self, pid: int, interval: float = 0.2):
        self.peak_mb: Optional[float] = None
        self._stop = threading.Event()
        self._proc = None
        if _psutil is not None:
            try:
                self._proc = _psutil.Process(pid)
            except Exception:  # noqa: BLE001
                self._proc = None
        self._t = threading.Thread(target=self._run, args=(interval,), daemon=True)
        if self._proc is not None:
            self._t.start()

    def _run(self, interval: float) -> None:
        proc = self._proc
        if proc is None:
            return
        while not self._stop.is_set():
            try:
                procs = [proc] + proc.children(recursive=True)
                mb = sum(p.memory_info().rss for p in procs) / 1e6
                self.peak_mb = mb if self.peak_mb is None else max(self.peak_mb, mb)
            except Exception:  # noqa: BLE001 — the child may exit between calls
                pass
            self._stop.wait(interval)

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=1.0)
        return None if self.peak_mb is None else round(self.peak_mb, 1)
