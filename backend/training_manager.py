"""
Training manager: starts / monitors / stops APPFL experiments.

Each experiment runs in its own Python subprocess (``backend/appfl_runner.py``)
so the Streamlit UI never blocks and a crash in training cannot take the UI
down.  State is kept on disk (``outputs/runs/<id>``), so the UI can be
refreshed or reopened while training continues.

Windows notes: the subprocess is started with ``sys.executable`` (the Python of
the active virtual environment), without a console window, with UTF-8 output
(APPFL's log lines contain emoji that would crash the default cp1252 console
encoding) and in its own process group so it can be stopped cleanly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, Optional

import psutil

from backend.config_manager import ExperimentSettings
from backend.paths import (
    EXAMPLES_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    RUNNER_SCRIPT,
    MPI_RUNNER_SCRIPT,
    ensure_output_dirs,
)
from backend import mpi_utils
from backend import metrics_manager

_PROCS: Dict[str, subprocess.Popen] = {}  # keeps handles so exits are reaped


def _new_id(s: ExperimentSettings) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "_mpi" if s.execution_mode == "mpi" else ""
    return f"{ts}_{s.dataset}_{s.algorithm.lower()}_{s.num_clients}c{suffix}"


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        p = psutil.Process(int(pid))
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def start_experiment(settings: ExperimentSettings) -> str:
    """Create the run folder and launch the APPFL runner subprocess."""
    ensure_output_dirs()
    active = get_active_experiment()
    if active:
        raise RuntimeError(f"Experiment {active} is still running. Stop it first.")
    if settings.execution_mode == "mpi" and mpi_utils.find_mpiexec() is None:
        raise RuntimeError("MPI mode selected but mpiexec was not found. Install Microsoft MPI "
                           "or set APPFL_MPIEXEC to the full path of mpiexec.exe.")
    exp_id = _new_id(settings)
    run_dir = RUNS_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "settings.json").write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
    # initial status so the UI shows the run immediately
    (run_dir / "status.json").write_text(json.dumps({
        "experiment_id": exp_id, "status": "starting", "phase": "Launching APPFL process",
        "current_round": 0, "total_rounds": settings.num_rounds,
        "num_clients": settings.num_clients, "clients": {}, "global": {},
        "started_at": datetime.now().isoformat(timespec="seconds"), "elapsed_sec": 0,
    }, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["WANDB_MODE"] = env.get("WANDB_MODE", "disabled")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        kwargs["start_new_session"] = True

    log_file = open(metrics_manager.log_path(exp_id), "w", encoding="utf-8")
    if settings.execution_mode == "mpi":
        # 1 server rank + N client ranks, each a separate OS process
        cmd = mpi_utils.mpi_launch_command(
            settings.num_clients + 1, str(MPI_RUNNER_SCRIPT), ["--run-dir", str(run_dir)]
        )
    else:
        cmd = [sys.executable, str(RUNNER_SCRIPT), "--run-dir", str(run_dir)]
    log_file.write("[STUDIO] Launching: " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n")
    log_file.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(EXAMPLES_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        **kwargs,
    )
    log_file.close()  # the child keeps its own handle
    (run_dir / "pid.txt").write_text(str(proc.pid), encoding="utf-8")
    _PROCS[exp_id] = proc
    return exp_id


def _pid(exp_id: str) -> Optional[int]:
    try:
        return int((RUNS_DIR / exp_id / "pid.txt").read_text().strip())
    except Exception:
        return None


def is_running(exp_id: str) -> bool:
    proc = _PROCS.get(exp_id)
    if proc is not None and proc.poll() is not None:
        _PROCS.pop(exp_id, None)
        return False
    return _pid_alive(_pid(exp_id))


def get_status(exp_id: str) -> Dict:
    """Status from disk, corrected if the process died without reporting."""
    st = metrics_manager.read_status(exp_id) or {}
    if st.get("status") in ("running", "starting") and not is_running(exp_id):
        # give a just-launched process a moment to appear
        started = st.get("started_at")
        young = False
        try:
            young = (datetime.now() - datetime.fromisoformat(started)).total_seconds() < 5
        except Exception:
            pass
        if not young:
            st["status"] = "failed"
            st["phase"] = "Process exited unexpectedly"
            st["error"] = st.get("error") or "Training process is no longer running; see the log."
            try:
                with open(RUNS_DIR / exp_id / "status.json", "w", encoding="utf-8") as f:
                    json.dump(st, f, indent=2)
            except Exception:
                pass
    return st


def get_active_experiment() -> Optional[str]:
    for exp_id in metrics_manager.list_experiments()[:20]:
        st = metrics_manager.read_status(exp_id) or {}
        if st.get("status") in ("running", "starting") and is_running(exp_id):
            return exp_id
    return None


def request_stop(exp_id: str) -> None:
    """Graceful stop: the runner checks for this file between client steps."""
    (RUNS_DIR / exp_id / "STOP").write_text("stop requested", encoding="utf-8")


def force_stop(exp_id: str, timeout: float = 5.0) -> bool:
    """Terminate the runner process (and children) if a graceful stop is not enough."""
    pid = _pid(exp_id)
    st0 = metrics_manager.read_status(exp_id) or {}
    rank_pids = [st0.get("pid")] + [c.get("pid") for c in (st0.get("clients") or {}).values()]
    extra = []
    for rp in rank_pids:  # MPI ranks may not be children of mpiexec (e.g. MS-MPI smpd)
        if rp and _pid_alive(rp) and rp != pid:
            try:
                extra.append(psutil.Process(int(rp)))
            except psutil.NoSuchProcess:
                pass
    if not _pid_alive(pid) and not extra:
        return True
    try:
        parent = psutil.Process(pid) if _pid_alive(pid) else None
        procs = (parent.children(recursive=True) + [parent] if parent else []) + extra
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        gone, alive = psutil.wait_procs(procs, timeout=timeout)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    time.sleep(0.2)
    st = metrics_manager.read_status(exp_id) or {}
    if st.get("status") in ("running", "starting"):
        st.update(status="stopped", phase="Force-stopped by user",
                  finished_at=datetime.now().isoformat(timespec="seconds"))
        with open(RUNS_DIR / exp_id / "status.json", "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2)
    try:
        metrics_manager.write_summary(exp_id)
    except Exception:
        pass
    return not _pid_alive(pid)
