"""
Dataset information, download and partition preview.

Uses the same folder (``examples/datasets/RawData``), the same torchvision
classes and the same APPFL partition functions as the example loaders in
``examples/resources/dataset``.  Every number shown in the GUI comes from the
files on disk.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from backend.config_manager import DATASETS
from backend.paths import DATASET_ROOT

# Files torchvision needs for each dataset (see torchvision.datasets.MNIST/CIFAR10)
_REQUIRED = {
    "mnist": [
        "MNIST/raw/train-images-idx3-ubyte",
        "MNIST/raw/train-labels-idx1-ubyte",
        "MNIST/raw/t10k-images-idx3-ubyte",
        "MNIST/raw/t10k-labels-idx1-ubyte",
    ],
    "cifar10": [
        "cifar-10-batches-py/data_batch_1",
        "cifar-10-batches-py/data_batch_2",
        "cifar-10-batches-py/data_batch_3",
        "cifar-10-batches-py/data_batch_4",
        "cifar-10-batches-py/data_batch_5",
        "cifar-10-batches-py/test_batch",
    ],
}


def is_downloaded(name: str) -> bool:
    return all((DATASET_ROOT / f).exists() for f in _REQUIRED[name])


def disk_size_mb(name: str) -> Optional[float]:
    folder = DATASET_ROOT / _REQUIRED[name][0].split("/")[0]
    if not folder.exists():
        return None
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2**20


def _tv_class(name: str):
    import torchvision

    return getattr(torchvision.datasets, DATASETS[name]["torchvision_class"])


def download(name: str) -> None:
    """Download with torchvision exactly as the APPFL loaders do (download=True)."""
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    cls = _tv_class(name)
    cls(str(DATASET_ROOT), train=True, download=True)
    cls(str(DATASET_ROOT), train=False, download=True)


def stats(name: str) -> Dict:
    """Real statistics read from the downloaded files."""
    import numpy as np

    cls = _tv_class(name)
    train = cls(str(DATASET_ROOT), train=True, download=False)
    test = cls(str(DATASET_ROOT), train=False, download=False)
    tr_labels = np.asarray(train.targets)
    te_labels = np.asarray(test.targets)
    k = DATASETS[name]["num_classes"]
    img0 = np.asarray(train.data[0])
    return {
        "train_samples": int(len(train)),
        "test_samples": int(len(test)),
        "num_classes": int(len(getattr(train, "classes", range(k)))),
        "classes": [str(c) for c in getattr(train, "classes", range(k))],
        "raw_image_shape": tuple(int(x) for x in img0.shape),
        "train_label_counts": np.bincount(tr_labels, minlength=k).tolist(),
        "test_label_counts": np.bincount(te_labels, minlength=k).tolist(),
    }


def sample_images(name: str, n: int = 12, seed: int = 0):
    """Return ``n`` (image array HxW[xC] uint8, label) pairs from the train set."""
    import numpy as np

    cls = _tv_class(name)
    train = cls(str(DATASET_ROOT), train=True, download=False)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train), size=n, replace=False)
    out = []
    for i in idx:
        img = np.asarray(train.data[int(i)])
        out.append((img, int(np.asarray(train.targets)[int(i)])))
    return out


def partition_preview(
    name: str, num_clients: int, strategy: str, seed: int = 42, alpha: float = 0.5
) -> List[List[int]]:
    """
    Run the real APPFL partition function on the training set and return the
    per-client label counts (the same partition the clients will receive).
    """
    import torch
    import torchvision.transforms as transforms
    from appfl.misc.data import (
        iid_partition, class_noniid_partition, dirichlet_noniid_partition,
    )

    cls = _tv_class(name)
    train = cls(str(DATASET_ROOT), train=True, download=False, transform=transforms.ToTensor())
    if strategy == "iid":
        parts = iid_partition(train, num_clients)
    elif strategy == "class_noniid":
        parts = class_noniid_partition(train, num_clients, seed=seed)
    elif strategy == "dirichlet_noniid":
        parts = dirichlet_noniid_partition(train, num_clients, seed=seed, alpha2=alpha)
    else:
        raise ValueError(strategy)
    k = DATASETS[name]["num_classes"]
    return [
        torch.bincount(torch.as_tensor(p.data_label).long(), minlength=k).tolist()
        for p in parts
    ]
