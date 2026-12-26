from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from scipy import stats

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class RobustRankAggregator(PositionalAggregator, method=AggregationMethod.ROBUST_RANK):
    """
    Robust rank aggregation (RRA): how unlikely an item's positions are by chance.

    Each position is divided by the number of items its ranking places, and an
    item's normalized positions are sorted. Under the null hypothesis that the
    rankings are random, the k-th smallest of m normalized positions follows
    Beta(k, m - k + 1). The score, rho, is the smallest of the resulting
    probabilities (Kolde et al., 2012). It rewards items that several rankings
    place near the top, even if the others place them low, and suits noisy
    rankings such as gene lists. Rho is not a p-value: it is not corrected for
    taking the minimum. With `MissingItems.IGNORED` an item's rho takes the
    minimum over as many probabilities as rankings place it, so items placed by
    more rankings get lower rho by chance more easily.

    Raises
    ------
    ValueError
        When aggregating, if the rankings have unequal weights.
    """

    measure = "rho"
    direction = ScoreDirection.LOWER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        if np.any(weights != weights[0]):
            raise ValueError("RobustRankAggregator does not support unequal weights")
        num_placed: Float64Array = np.sum(~np.isnan(positions), axis=1).astype(np.float64)
        normalized: Float64Array = np.sort(positions / num_placed[:, np.newaxis], axis=0)
        num_rankings: Int64Array = np.sum(~np.isnan(positions), axis=0)
        orders: Int64Array = np.arange(1, positions.shape[0] + 1, dtype=np.int64)[:, np.newaxis]
        is_valid: BoolArray = orders <= num_rankings[np.newaxis, :]
        probabilities: Float64Array = np.asarray(
            stats.beta.cdf(
                np.where(is_valid, normalized, 0.0),
                orders,
                np.where(is_valid, num_rankings[np.newaxis, :] - orders + 1, 1),
            ),
            dtype=np.float64,
        )
        return np.min(np.where(is_valid, probabilities, np.inf), axis=0)
