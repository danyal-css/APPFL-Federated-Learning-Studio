"""
Server-side validation dataset for APPFL ServerAgent.
"""

import os
import importlib.util


_LOADERS = {
    "mnist": "resources/dataset/mnist_dataset.py",
    "cifar10": "resources/dataset/cifar10_dataset.py",
}


def _load_module(path: str):
    spec = importlib.util.spec_from_file_location(
        "_studio_loader_module", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dataset module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_test_dataset(dataset: str = "mnist", **kwargs):
    """Return the held-out test dataset."""

    if dataset not in _LOADERS:
        raise ValueError(
            f"Unsupported server validation dataset: {dataset}"
        )

    loader_path = os.path.join(
        os.getcwd(), _LOADERS[dataset]
    )

    loader = _load_module(loader_path)

    data_dir = os.path.join(
        os.getcwd(), "datasets", "RawData"
    )

    test_dataset = loader.load_test_dataset(dir=data_dir)

    if test_dataset is None:
        raise RuntimeError(
            f"Test dataset loader returned None for {dataset}"
        )

    return test_dataset
