from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike


def cluster_bootstrap(groups: ArrayLike, seed: int, draws: int) -> tuple[Callable[[ArrayLike], list[float]], int]:
    """
    boostrap CIs for evals

    @param groups: groups to perform bootstrap cross-validation across
    @param seed: seed to seed np's rng with
    @param draws: how many draws to do in the rng

    Returns:
        CI, how many unique values in the labels
    """
    labels, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    selected = np.random.default_rng(seed).integers(len(labels), size=(draws, len(labels)))
    counts = sizes[selected].sum(axis=1)

    def interval(gains: ArrayLike) -> list[float]:
        totals = np.bincount(indices, weights=gains)[selected].sum(axis=1)
        return np.quantile(totals / counts, [0.025, 0.975]).tolist()

    return interval, len(labels)
