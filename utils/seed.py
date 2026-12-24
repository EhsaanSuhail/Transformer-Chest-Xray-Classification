"""Reproducible seeding for Python, NumPy, PyTorch and DataLoader workers."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG used in training.

    ``deterministic=True`` additionally forces deterministic cuDNN/cuBLAS kernels,
    which makes GPU runs repeatable at a noticeable speed cost. With the default
    ``False``, cuDNN autotuning is enabled and GPU results can differ slightly
    between runs even with the same seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive NumPy/random seeds from the worker's torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Generator for DataLoader shuffling and per-worker base seeds."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
