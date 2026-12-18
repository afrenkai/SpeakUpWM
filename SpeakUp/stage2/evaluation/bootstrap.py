from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray


def resample_indices(units: int, seed: int, draws: int) -> NDArray[np.int64]:
    return np.random.default_rng(seed).integers(units, size=(draws, units))


def cluster_bootstrap(groups: ArrayLike, seed: int, draws: int) -> tuple[Callable[[ArrayLike], list[float]], int]:
    labels, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    selected = resample_indices(len(labels), seed, draws)
    counts = sizes[selected].sum(axis=1)

    def interval(gains: ArrayLike) -> list[float]:
        totals = np.bincount(indices, weights=gains)[selected].sum(axis=1)
        return np.quantile(totals / counts, [0.025, 0.975]).tolist()

    return interval, len(labels)
