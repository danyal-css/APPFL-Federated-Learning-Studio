"""
Central, OS-independent path definitions for APPFL Federated Learning Studio.

All paths are built with ``pathlib`` so they work unchanged on Windows and Linux.
"""

from pathlib import Path

# Project root = folder containing app.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The original APPFL examples folder. Every APPFL example config uses paths
# relative to this folder (e.g. "./resources/model/cnn.py"), so the training
# subprocess always runs with this folder as its working directory.
EXAMPLES_DIR = PROJECT_ROOT / "examples"
RESOURCES_DIR = EXAMPLES_DIR / "resources"
CONFIGS_DIR = RESOURCES_DIR / "configs"

# The APPFL dataset loaders download to "<cwd>/datasets/RawData"
DATASET_ROOT = EXAMPLES_DIR / "datasets" / "RawData"

# Studio outputs
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"  # per-experiment state (status, events, configs)
LOGS_DIR = OUTPUTS_DIR / "logs"  # full training logs
METRICS_DIR = OUTPUTS_DIR / "metrics"  # CSV metrics
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"  # saved global models
REPORTS_DIR = OUTPUTS_DIR / "reports"  # PDF reports

RUNNER_SCRIPT = PROJECT_ROOT / "backend" / "appfl_runner.py"
MPI_RUNNER_SCRIPT = PROJECT_ROOT / "backend" / "mpi_runner.py"


def ensure_output_dirs() -> None:
    for d in (RUNS_DIR, LOGS_DIR, METRICS_DIR, CHECKPOINTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
