"""
Configuration manager.

Builds APPFL ``ServerAgent`` / ``ClientAgent`` configurations from the
*original* YAML files shipped in ``examples/resources/configs`` and applies the
settings chosen in the GUI.  Only keys that already exist in those YAML files
(or are documented APPFL options such as ``num_local_epochs`` and
``server_configs.val_data_configs``) are written.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from omegaconf import OmegaConf, DictConfig

from backend.paths import CONFIGS_DIR, PROJECT_ROOT


# ---------------------------------------------------------------------------
# Dataset registry (facts taken from the dataset loaders and torchvision)
# ---------------------------------------------------------------------------
DATASETS: Dict[str, Dict] = {
    "mnist": {
        "label": "MNIST",
        "config_dir": "mnist",
        "loader_path": "./resources/dataset/mnist_dataset.py",
        "loader_fn": "get_mnist",
        "torchvision_class": "MNIST",
        "num_classes": 10,
        "input_shape": (1, 28, 28),
        "class_names": [str(i) for i in range(10)],
        "description": (
            "Handwritten digits 0-9 (LeCun et al.). 28x28 grayscale images. "
            "Loaded by examples/resources/dataset/mnist_dataset.py through "
            "torchvision and partitioned with APPFL's partition utilities."
        ),
        "models": {
            "CNN": {
                "model_path": "./resources/model/cnn.py",
                "model_name": "CNN",
                "model_kwargs": {"num_channel": 1, "num_classes": 10, "num_pixel": 28},
            },
        },
        "default_model": "CNN",
    },
    "cifar10": {
        "label": "CIFAR-10",
        "config_dir": "cifar10",
        "loader_path": "./resources/dataset/cifar10_dataset.py",
        "loader_fn": "get_cifar10",
        "torchvision_class": "CIFAR10",
        "num_classes": 10,
        "input_shape": (3, 32, 32),
        "class_names": [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        "description": (
            "60,000 32x32 colour images in 10 object classes (Krizhevsky, 2009). "
            "Loaded by examples/resources/dataset/cifar10_dataset.py through "
            "torchvision. Considerably slower than MNIST on CPU."
        ),
        "models": {
            # The repository CNN is generic in channels/pixels.
            "CNN": {
                "model_path": "./resources/model/cnn.py",
                "model_name": "CNN",
                "model_kwargs": {"num_channel": 3, "num_classes": 10, "num_pixel": 32},
            },
            # Model used by the original cifar10 YAML configs (slow on CPU).
            "ResNet18": {
                "model_path": "./resources/model/resnet.py",
                "model_name": "ResNet18",
                "model_kwargs": {},
            },
        },
        "default_model": "CNN",
    },
}


# ---------------------------------------------------------------------------
# Algorithm registry -> original server YAML + APPFL classes it relies on
# ---------------------------------------------------------------------------
ALGORITHMS: Dict[str, Dict] = {
    "FedAvg": {
        "server_yaml": "server_fedavg.yaml",
        "aggregator": "FedAvgAggregator",
        "trainer": "VanillaTrainer",
        "description": "Federated Averaging (McMahan et al., 2017): the server "
        "averages the local models of all clients every round.",
        "core": True,
    },
    "FedAdam": {
        "server_yaml": "server_fedadam.yaml",
        "aggregator": "FedAdamAggregator",
        "trainer": "VanillaTrainer",
        "description": "Adaptive federated optimisation (Reddi et al., 2021): the "
        "averaged client update is applied with a server-side Adam optimiser.",
        "core": True,
    },
    "FedProx": {
        # mnist has server_fedprox.yaml; for other datasets FedProx is FedAvg
        # aggregation + FedProxTrainer on the clients (exactly what the mnist
        # fedprox YAML does).
        "server_yaml": "server_fedprox.yaml",
        "server_yaml_fallback": "server_fedavg.yaml",
        "aggregator": "FedAvgAggregator",
        "trainer": "FedProxTrainer",
        "description": "FedProx (Li et al., 2020): FedAvg aggregation with a "
        "proximal term mu/2*||w - w_global||^2 added to each client's loss.",
        "core": True,
    },
    "FedAvgM": {
        "server_yaml": "server_fedavgm.yaml",
        "aggregator": "FedAvgMAggregator",
        "trainer": "VanillaTrainer",
        "description": "FedAvg with server momentum (Hsu et al., 2019).",
        "core": False,
    },
    "FedYogi": {
        "server_yaml": "server_fedyogi.yaml",
        "aggregator": "FedYogiAggregator",
        "trainer": "VanillaTrainer",
        "description": "Adaptive federated optimisation with a server-side Yogi "
        "optimiser (Reddi et al., 2021).",
        "core": False,
    },
    "FedAdagrad": {
        "server_yaml": "server_fedadagrad.yaml",
        "aggregator": "FedAdagradAggregator",
        "trainer": "VanillaTrainer",
        "description": "Adaptive federated optimisation with a server-side "
        "Adagrad optimiser (Reddi et al., 2021).",
        "core": False,
    },
}

PARTITION_STRATEGIES = {
    "iid": "IID - random equal split",
    "class_noniid": "Class non-IID - each client sees a subset of classes",
    "dirichlet_noniid": "Dirichlet non-IID - class proportions ~ Dir(alpha)",
}

CLIENT_COUNTS = [2, 3, 5]
EXECUTION_MODES = {
    "serial": "APPFL Serial Simulation",
    "mpi": "MPI Distributed Training",
}
OPTIMIZERS = ["Adam", "SGD"]


def algorithm_support() -> Dict[str, Dict]:
    """
    Check which algorithms are *actually* available in the installed APPFL
    package (aggregator and trainer classes must both exist).
    """
    result = {}
    try:
        import appfl.algorithm.aggregator as agg_mod
        import appfl.algorithm.trainer as tr_mod
    except Exception as exc:  # pragma: no cover - reported in GUI
        return {
            name: {"supported": False, "reason": f"APPFL import failed: {exc}"}
            for name in ALGORITHMS
        }
    for name, info in ALGORITHMS.items():
        missing = [
            c
            for c, mod in ((info["aggregator"], agg_mod), (info["trainer"], tr_mod))
            if not hasattr(mod, c)
        ]
        result[name] = {
            "supported": not missing,
            "reason": "" if not missing else f"missing in APPFL: {', '.join(missing)}",
        }
    return result


@dataclass
class ExperimentSettings:
    """Every value the user can set in the GUI."""

    dataset: str = "mnist"
    model: str = "CNN"
    algorithm: str = "FedAvg"
    num_clients: int = 2
    num_rounds: int = 10
    mode: str = "step"  # "step" or "epoch" (APPFL VanillaTrainer modes)
    local_steps: int = 100
    local_epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.001
    optimizer: str = "Adam"
    partition_strategy: str = "class_noniid"
    dirichlet_alpha: float = 0.5
    client_weights_mode: str = "equal"
    # algorithm-specific
    server_learning_rate: Optional[float] = None
    server_momentum: Optional[float] = None
    fedprox_mu: float = 0.01
    # evaluation / misc
    client_validation: bool = True
    seed: int = 42
    device: str = "cpu"
    save_checkpoint: bool = True
    experiment_name: str = ""
    # "serial" = APPFL serial simulation (one process)
    # "mpi"    = MPI distributed training (1 server rank + N client ranks)
    execution_mode: str = "serial"
    extras: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ExperimentSettings":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def _yaml_path(dataset: str, filename: str):
    return CONFIGS_DIR / DATASETS[dataset]["config_dir"] / filename


def _server_yaml(dataset: str, algorithm: str):
    info = ALGORITHMS[algorithm]
    path = _yaml_path(dataset, info["server_yaml"])
    if not path.exists() and "server_yaml_fallback" in info:
        path = _yaml_path(dataset, info["server_yaml_fallback"])
    return path


def _client_yaml(dataset: str):
    return _yaml_path(dataset, "client_1.yaml")


def load_base_configs(dataset: str, algorithm: str):
    """Load the untouched original YAML files for a dataset/algorithm pair."""
    server = OmegaConf.load(str(_server_yaml(dataset, algorithm)))
    client = OmegaConf.load(str(_client_yaml(dataset)))
    return server, client


def default_settings(dataset: str = "mnist", algorithm: str = "FedAvg") -> ExperimentSettings:
    """Defaults read from the original YAML files."""
    server, _ = load_base_configs(dataset, algorithm)
    tc = server.client_configs.train_configs
    agg_kwargs = server.server_configs.get("aggregator_kwargs", {})
    s = ExperimentSettings(
        dataset=dataset,
        model=DATASETS[dataset]["default_model"],
        algorithm=algorithm,
        num_clients=2,
        num_rounds=int(server.server_configs.num_global_epochs),
        mode=str(tc.get("mode", "step")),
        local_steps=int(tc.get("num_local_steps", 100)),
        local_epochs=int(tc.get("num_local_epochs", 1)),
        batch_size=int(tc.get("train_batch_size", 64)),
        learning_rate=float(tc.optim_args.get("lr", 0.001)),
        optimizer=str(tc.get("optim", "Adam")),
        client_weights_mode=str(agg_kwargs.get("client_weights_mode", "equal")),
        server_learning_rate=(
            float(agg_kwargs["server_learning_rate"])
            if "server_learning_rate" in agg_kwargs
            else None
        ),
        server_momentum=(
            float(agg_kwargs["server_momentum_param_1"])
            if "server_momentum_param_1" in agg_kwargs
            else None
        ),
        fedprox_mu=float(tc.get("mu", 0.01)),
    )
    return s


def build_appfl_configs(settings: ExperimentSettings, run_dir: str):
    """
    Return ``(server_agent_config, [client_agent_config, ...])`` ready for
    ``appfl.agent.ServerAgent`` / ``ClientAgent``, mirroring
    ``examples/serial/run_serial.py``.
    """
    s = settings
    if s.dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {s.dataset}")
    if s.algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {s.algorithm}")
    ds = DATASETS[s.dataset]
    algo = ALGORITHMS[s.algorithm]
    server_cfg, client_base = load_base_configs(s.dataset, s.algorithm)

    # ---------------- client_configs shared via the server ----------------
    tc = server_cfg.client_configs.train_configs
    tc.trainer = algo["trainer"]
    tc.mode = s.mode
    if s.mode == "epoch":
        tc.num_local_epochs = int(s.local_epochs)
        if "num_local_steps" in tc:
            del tc["num_local_steps"]
    else:
        tc.num_local_steps = int(s.local_steps)
    tc.optim = s.optimizer
    tc.optim_args = OmegaConf.create({"lr": float(s.learning_rate)})
    tc.train_batch_size = int(s.batch_size)
    tc.val_batch_size = max(int(s.batch_size), 64)
    tc.do_validation = bool(s.client_validation)
    # The global model is evaluated by the server every round (see
    # val_data_configs below), so per-client pre-validation is redundant.
    tc.do_pre_validation = False
    if algo["trainer"] == "FedProxTrainer":
        tc.mu = float(s.fedprox_mu)
    elif "mu" in tc:
        del tc["mu"]

    model = ds["models"][s.model]
    server_cfg.client_configs.model_configs = OmegaConf.create(
        {
            "model_path": model["model_path"],
            "model_name": model["model_name"],
            "model_kwargs": model["model_kwargs"],
            "seed": int(s.seed),
        }
    )
    if not model["model_kwargs"]:
        del server_cfg.client_configs.model_configs["model_kwargs"]

    # ---------------- server_configs ----------------
    sc = server_cfg.server_configs
    sc.num_clients = int(s.num_clients)
    sc.num_global_epochs = int(s.num_rounds)
    sc.device = s.device
    sc.logging_output_dirname = str(run_dir)
    sc.logging_output_filename = "server"
    agg_kwargs = sc.aggregator_kwargs
    agg_kwargs.client_weights_mode = s.client_weights_mode
    if s.server_learning_rate is not None and "server_learning_rate" in agg_kwargs:
        agg_kwargs.server_learning_rate = float(s.server_learning_rate)
    if s.server_momentum is not None and "server_momentum_param_1" in agg_kwargs:
        agg_kwargs.server_momentum_param_1 = float(s.server_momentum)
    # Documented ServerAgent option: evaluate the global model on the test set.
    sc.val_data_configs = OmegaConf.create(
        {
            "dataset_path": str(PROJECT_ROOT / "backend" / "studio_val_data.py"),
            "dataset_name": "get_test_dataset",
            "dataset_kwargs": {"dataset": s.dataset},
            "batch_size": 256,
            "shuffle": False,
            "num_workers": 0,
        }
    )

    # ---------------- per-client configs (as in run_serial.py) ----------------
    client_cfgs: List[DictConfig] = []
    for i in range(s.num_clients):
        c = copy.deepcopy(client_base)
        c.client_id = f"Client{i + 1}"
        c.train_configs.device = s.device
        c.train_configs.logging_output_dirname = str(run_dir)
        # one APPFL log file per client (MPI clients are separate processes)
        c.train_configs.logging_output_filename = f"client_{i + 1}"
        c.data_configs.dataset_path = ds["loader_path"]
        c.data_configs.dataset_name = ds["loader_fn"]
        dk = c.data_configs.dataset_kwargs
        dk.num_clients = int(s.num_clients)
        dk.client_id = i
        dk.partition_strategy = s.partition_strategy
        dk.seed = int(s.seed)
        if s.partition_strategy == "dirichlet_noniid":
            # alpha2 = Dirichlet concentration of the class mix per client
            dk.alpha2 = float(s.dirichlet_alpha)
        dk.visualization = i == 0
        dk.output_dirname = str(run_dir)
        dk.output_filename = "data_distribution.pdf"
        client_cfgs.append(c)
    return server_cfg, client_cfgs


def describe_settings(settings: ExperimentSettings) -> Dict[str, str]:
    """Human readable summary for cards/reports."""
    s = settings
    local = (
        f"{s.local_epochs} epoch(s)" if s.mode == "epoch" else f"{s.local_steps} step(s)"
    )
    d = {
        "Execution mode": EXECUTION_MODES.get(s.execution_mode, s.execution_mode)
        + (f" ({s.num_clients + 1} MPI processes)" if s.execution_mode == "mpi" else ""),
        "Dataset": DATASETS[s.dataset]["label"],
        "Model": s.model,
        "Algorithm": s.algorithm,
        "Clients": str(s.num_clients),
        "Communication rounds": str(s.num_rounds),
        "Local training": local,
        "Batch size": str(s.batch_size),
        "Optimizer / LR": f"{s.optimizer} / {s.learning_rate:g}",
        "Data partition": s.partition_strategy,
        "Client weighting": s.client_weights_mode,
        "Device": s.device,
        "Seed": str(s.seed),
    }
    if s.algorithm == "FedProx":
        d["FedProx mu"] = f"{s.fedprox_mu:g}"
    if s.server_learning_rate is not None and s.algorithm in (
        "FedAdam", "FedYogi", "FedAdagrad",
    ):
        d["Server LR"] = f"{s.server_learning_rate:g}"
    if s.server_momentum is not None and s.algorithm == "FedAvgM":
        d["Server momentum"] = f"{s.server_momentum:g}"
    return d
