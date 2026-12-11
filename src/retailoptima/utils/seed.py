"""Seeding helpers for reproducible runs."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python's and NumPy's global RNGs and return a fresh seeded ``Generator``.

    Parameters
    ----------
    seed
        Seed value, normally ``cfg.seed``.

    Returns
    -------
    numpy.random.Generator
        Generator seeded with ``seed``; prefer passing this around over global state.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global seed for libraries that still use it
    return np.random.default_rng(seed)
