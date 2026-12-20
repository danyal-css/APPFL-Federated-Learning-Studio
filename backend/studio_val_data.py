"""
Server-side validation dataset for APPFL's ``ServerAgent.server_validate()``.

``ServerAgent`` supports an optional ``server_configs.val_data_configs`` entry
(``dataset_path`` / ``dataset_name`` / ``dataset_kwargs``) that must point to a
function returning a single torch ``Dataset``.  The original example loaders
(``examples/resources/dataset/<name>_dataset.py``) return ``(train, test)`` for a
client, so this thin adapter re-uses *their own* ``load_test_dataset`` function
and APPFL's per-process cache (``appfl.misc.data.cache_per_process``) with the
same cache key.  The test split is therefore converted only once per process and
is exactly the same data the clients validate on.

This file is loaded by APPFL through ``run_function_from_file``; it must not
depend on the Studio package being importable.
"""

import os
import importlib.util

from appfl.misc.data import cache_per_process

# dataset name -> (loader file relative to the examples folder, cache key)
_LOADERS = {
    "mnist": ("resources/dataset/mnist_dataset.py", "mnist_dataset.test"),
    "cifar10": ("resources/dataset/cifar10_dataset.py", "cifar10_dataset.test"),
}


def _load_module(path: str):
    spec = importlib.util.spec_from_file_location("_studio_loader_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_test_dataset(dataset: str = "mnist", **kwargs):
    """Return the held-out test split used to evaluate the *global* model."""
    if dataset not in _LOADERS:
        raise ValueError(f"Unsupported dataset for server validation: {dataset}")
    rel_path, cache_key = _LOADERS[dataset]
    # The training subprocess runs inside the examples folder (same as the
    # original run_serial.py), so the loader path and the dataset folder are
    # resolved exactly like the APPFL clients resolve them.
    loader = _load_module(os.path.join(os.getcwd(), rel_path))
    data_dir = os.getcwd() + "/datasets/RawData"
    return cache_per_process(cache_key, loader.load_test_dataset, dir=data_dir)
