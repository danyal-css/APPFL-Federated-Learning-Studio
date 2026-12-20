"""
Locate the MPI launcher and probe the MPI installation.

Windows (Microsoft MPI): ``mpiexec.exe`` is installed in
``C:\\Program Files\\Microsoft MPI\\Bin`` and the installer sets the
``MSMPI_BIN`` environment variable.  Linux/macOS: ``mpiexec`` from MPICH or
Open MPI on the PATH.  ``APPFL_MPIEXEC`` overrides everything.

mpi4py is never imported inside the Streamlit process (that would initialise
MPI in the GUI); it is probed in a short subprocess instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

_WINDOWS_DEFAULTS = [
    r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe",
    r"C:\Program Files (x86)\Microsoft MPI\Bin\mpiexec.exe",
]


def find_mpiexec() -> Optional[str]:
    override = os.environ.get("APPFL_MPIEXEC")
    if override and Path(override).exists():
        return override
    msmpi_bin = os.environ.get("MSMPI_BIN")
    if msmpi_bin:
        cand = Path(msmpi_bin) / "mpiexec.exe"
        if cand.exists():
            return str(cand)
    found = shutil.which("mpiexec") or shutil.which("mpiexec.exe") or shutil.which("mpirun")
    if found:
        return found
    if os.name == "nt":
        for c in _WINDOWS_DEFAULTS:
            if Path(c).exists():
                return c
    return None


def mpi_launch_command(num_processes: int, script: str, args: List[str]) -> List[str]:
    """``mpiexec -n <N> <python> <script> <args>`` for MS-MPI, MPICH and Open MPI."""
    mpiexec = find_mpiexec()
    if mpiexec is None:
        raise RuntimeError(
            "mpiexec was not found. Install Microsoft MPI (Windows) or MPICH/Open MPI, "
            "or set APPFL_MPIEXEC to the full path of mpiexec."
        )
    cmd = [mpiexec, "-n", str(int(num_processes))]
    if "open" in Path(mpiexec).name.lower() or _is_openmpi(mpiexec):
        cmd.append("--oversubscribe")  # Open MPI refuses more ranks than cores otherwise
    return cmd + [sys.executable, script] + list(args)


def _is_openmpi(mpiexec: str) -> bool:
    try:
        out = subprocess.run([mpiexec, "--version"], capture_output=True, text=True, timeout=10)
        return "Open MPI" in (out.stdout + out.stderr)
    except Exception:
        return False


def probe_mpi(timeout: float = 30.0) -> Dict:
    """Return availability information about mpi4py and mpiexec."""
    info = {"mpiexec": find_mpiexec(), "mpi4py": False, "library_version": None,
            "mpi4py_version": None, "error": None}
    code = (
        "import mpi4py; from mpi4py import MPI; "
        "print(mpi4py.__version__); print(MPI.Get_library_version().strip().splitlines()[0])"
    )
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=timeout)
        if out.returncode == 0:
            lines = out.stdout.strip().splitlines()
            info["mpi4py"] = True
            info["mpi4py_version"] = lines[0] if lines else None
            info["library_version"] = lines[1] if len(lines) > 1 else None
        else:
            info["error"] = (out.stderr or out.stdout).strip().splitlines()[-1:] or ["mpi4py import failed"]
            info["error"] = info["error"][0]
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    info["ready"] = bool(info["mpi4py"] and info["mpiexec"])
    return info
