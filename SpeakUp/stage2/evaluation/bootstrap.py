from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike


def cluster_bootstrap(groups: ArrayLike, seed: int, draws: int) -> tuple[Callable[[ArrayLike], list[float]], int]:
    labels, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    selected = np.random.default_rng(seed).integers(len(labels), size=(draws, len(labels)))
    counts = sizes[selected].sum(axis=1)

    def interval(gains: ArrayLike) -> list[float]:
        totals = np.bincount(indices, weights=gains)[selected].sum(axis=1)
        return np.quantile(totals / counts, [0.025, 0.975]).tolist()

    return interval, len(labels)
