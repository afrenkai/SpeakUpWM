"""Estimate uncertainty across rooms while keeping observations from the same room together."""

from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike


def cluster_bootstrap(groups: ArrayLike, seed: int, draws: int) -> tuple[Callable[[ArrayLike], list[float]], int]:
    """
    Resample whole groups and reuse the draws across metrics.

    Pass gains to the returned function in the same order as the group labels. All cases in a sampled
    room travel together. The mean still weights each case equally.

    @param: groups - Group label for each observation. (ArrayLike)
    @param: seed - Seed for the shared resampling draws. (int)
    @param: draws - Number of bootstrap replicates. (int)

    Returns:
        tuple[Callable[[ArrayLike], list[float]], int] - Function computing a 95% interval and the number
        of distinct groups.
    """
    labels, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    selected = np.random.default_rng(seed).integers(len(labels), size=(draws, len(labels)))
    # Rooms contribute different numbers of cases, so each resample needs its own denominator.
    counts = sizes[selected].sum(axis=1)

    def interval(gains: ArrayLike) -> list[float]:
        """
        Middle 95% of the resampled means.

        @param: gains - Per-case gains in the original group order. (ArrayLike)

        Returns:
            list[float] - Lower and upper percentile bounds.
        """
        totals = np.bincount(indices, weights=gains)[selected].sum(axis=1)
        return np.quantile(totals / counts, [0.025, 0.975]).tolist()

    return interval, len(labels)
