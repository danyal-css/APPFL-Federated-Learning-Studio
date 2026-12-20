"""
Tests for APPFL Federated Learning Studio.

Fast tests (configuration, imports) run by default:

    python -m pytest tests_studio -q

The end-to-end test runs a real 2-client / 2-round APPFL experiment on MNIST
(downloads MNIST on first use, ~1-2 minutes on CPU):

    set APPFL_STUDIO_E2E=1          (Windows CMD)
    export APPFL_STUDIO_E2E=1       (Linux/macOS)
    python -m pytest tests_studio -q
"""

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config_manager import (  # noqa: E402
    ALGORITHMS, DATASETS, ExperimentSettings, algorithm_support,
    build_appfl_configs, default_settings,
)


def test_core_imports():
    import appfl  # noqa: F401
    import torch  # noqa: F401
    import streamlit  # noqa: F401
    import plotly  # noqa: F401
    from appfl.agent import ClientAgent, ServerAgent  # noqa: F401


def test_mpi_import_optional():
    """mpi4py is optional for the Studio (serial runner); just report it."""
    try:
        from mpi4py import MPI

        assert MPI.Get_library_version()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"mpi4py not usable here: {exc}")


def test_required_algorithms_supported():
    sup = algorithm_support()
    for name in ("FedAvg", "FedAdam", "FedProx"):
        assert sup[name]["supported"], sup[name]


def test_defaults_come_from_yaml():
    s = default_settings("mnist", "FedAvg")
    assert s.num_rounds == 10 and s.mode == "step" and s.local_steps == 100
    assert s.batch_size == 64 and s.learning_rate == pytest.approx(0.001)
    assert default_settings("mnist", "FedAdam").server_learning_rate == pytest.approx(0.1)
    assert default_settings("mnist", "FedProx").fedprox_mu == pytest.approx(0.01)


@pytest.mark.parametrize("dataset", list(DATASETS))
@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
@pytest.mark.parametrize("n", [2, 3, 5])
def test_build_configs(dataset, algorithm, n, tmp_path):
    s = default_settings(dataset, algorithm)
    s.num_clients = n
    server, clients = build_appfl_configs(s, str(tmp_path))
    assert server.server_configs.num_clients == n
    assert server.server_configs.aggregator == ALGORITHMS[algorithm]["aggregator"]
    assert server.client_configs.train_configs.trainer == ALGORITHMS[algorithm]["trainer"]
    assert server.server_configs.device == "cpu"
    assert len(clients) == n
    assert [c.client_id for c in clients] == [f"Client{i + 1}" for i in range(n)]
    assert all(c.data_configs.dataset_kwargs.num_clients == n for c in clients)
    assert all(c.train_configs.device == "cpu" for c in clients)
    for rel in (server.client_configs.model_configs.model_path,
                server.client_configs.train_configs.loss_fn_path,
                server.client_configs.train_configs.metric_path,
                clients[0].data_configs.dataset_path):
        assert (ROOT / "examples" / rel).exists(), rel


def test_epoch_mode_config(tmp_path):
    s = default_settings()
    s.mode, s.local_epochs = "epoch", 2
    server, _ = build_appfl_configs(s, str(tmp_path))
    tc = server.client_configs.train_configs
    assert tc.mode == "epoch" and tc.num_local_epochs == 2 and "num_local_steps" not in tc


def test_settings_roundtrip():
    s = ExperimentSettings(num_clients=5, algorithm="FedAdam")
    assert ExperimentSettings.from_dict(s.to_dict()) == s


@pytest.mark.skipif(os.environ.get("APPFL_STUDIO_E2E") != "1", reason="set APPFL_STUDIO_E2E=1")
def test_real_training_end_to_end():
    from backend import metrics_manager as mm
    from backend import training_manager as tm

    s = default_settings("mnist", "FedAvg")
    s.num_rounds, s.local_steps, s.experiment_name = 2, 20, "pytest e2e"
    eid = tm.start_experiment(s)
    t0 = time.time()
    while tm.is_running(eid) and time.time() - t0 < 900:
        time.sleep(2)
    summ = mm.experiment_summary(eid)
    assert summ["status"] == "completed", summ
    gdf, cdf = mm.load_global_df(eid), mm.load_client_df(eid)
    assert list(gdf["round"]) == [0, 1, 2]
    assert gdf["global_accuracy"].notna().all()
    assert sorted(cdf["client"].unique()) == ["Client1", "Client2"]
    assert len(cdf) == 4  # 2 clients x 2 rounds
    assert mm.checkpoint_files(eid)
    pdf = mm.generate_pdf_report(eid)
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# MPI distributed training
# ---------------------------------------------------------------------------
def test_mpi_launcher_and_probe():
    from backend import mpi_utils

    info = mpi_utils.probe_mpi()
    if not info["ready"]:
        pytest.skip(f"MPI not available here: {info}")
    cmd = mpi_utils.mpi_launch_command(4, "backend/mpi_runner.py", ["--rounds", "2"])
    assert cmd[1:3] == ["-n", "4"] and cmd[3] == sys.executable


def test_mpi_settings_roundtrip(tmp_path):
    s = default_settings()
    s.execution_mode, s.num_clients = "mpi", 3
    assert ExperimentSettings.from_dict(s.to_dict()).execution_mode == "mpi"
    _, clients = build_appfl_configs(s, str(tmp_path))
    # each client process logs to its own file and gets its own partition index
    assert [c.train_configs.logging_output_filename for c in clients] == ["client_1", "client_2", "client_3"]
    assert [c.data_configs.dataset_kwargs.client_id for c in clients] == [0, 1, 2]


@pytest.mark.skipif(os.environ.get("APPFL_STUDIO_E2E") != "1", reason="set APPFL_STUDIO_E2E=1")
def test_real_mpi_training_1_server_3_clients():
    from backend import metrics_manager as mm
    from backend import mpi_utils
    from backend import training_manager as tm

    if not mpi_utils.probe_mpi()["ready"]:
        pytest.skip("MPI not available")
    s = default_settings("mnist", "FedAvg")
    s.execution_mode, s.num_clients, s.num_rounds, s.local_steps = "mpi", 3, 2, 20
    s.experiment_name = "pytest mpi e2e"
    eid = tm.start_experiment(s)
    t0 = time.time()
    while tm.is_running(eid) and time.time() - t0 < 900:
        time.sleep(2)
    st = tm.get_status(eid)
    assert st["status"] == "completed", st.get("error")
    mpi = st["mpi"]
    assert mpi["world_size"] == 4
    pids = {mpi["server"]["pid"]} | {c["pid"] for c in st["clients"].values()}
    assert len(pids) == 4, "server and 3 clients must be separate OS processes"
    assert sorted(c["rank"] for c in st["clients"].values()) == [1, 2, 3]
    cdf, gdf = mm.load_client_df(eid), mm.load_global_df(eid)
    assert len(cdf) == 6 and sorted(cdf["rank"].unique()) == [1, 2, 3]
    assert cdf["mpi_source_verified"].all()
    assert (cdf["bytes_sent"] > 0).all() and cdf["upload_time_sec"].notna().all()
    assert list(gdf["round"]) == [0, 1, 2] and gdf["global_accuracy"].notna().all()
    assert gdf.loc[gdf["round"] > 0, "broadcast_time_sec"].notna().all()
    events = [e["type"] for e in mm.read_events(eid)]
    assert events.count("aggregation_done") == 2 and "mpi_ranks_verified" in events
    assert mm.generate_pdf_report(eid).exists()
