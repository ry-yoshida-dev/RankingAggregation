from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from scipy.optimize import linear_sum_assignment

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class FootruleAggregator(PositionalAggregator, method=AggregationMethod.FOOTRULE):
    """
    Footrule-optimal aggregation: the order with the least total position change.

    Assigns the items to places so that the weighted sum of the Spearman footrule
    distances to the rankings is minimal, which is a linear assignment problem.
    It is exact in polynomial time and, for complete rankings, its total Kendall
    tau distance is at most twice that of the Kemeny-optimal order (Dwork et al.,
    2001). Positions are compared as fractions of the number of items that their
    ranking places, which gives the scaled footrule with `MissingItems.IGNORED`.
    The scores are the assigned places.
    """

    measure = "assigned place"
    direction = ScoreDirection.LOWER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        num_items: int = positions.shape[1]
        places: Float64Array = np.arange(1, num_items + 1, dtype=np.float64)
        costs: Float64Array = np.zeros((num_items, num_items), dtype=np.float64)
        # One ranking at a time bounds memory at n_items squared.
        for row, weight in zip(positions, weights, strict=True):
            is_placed: BoolArray = ~np.isnan(row)
            fractions: Float64Array = row[is_placed] / np.sum(is_placed)
            costs[is_placed] += weight * np.abs(
                fractions[:, np.newaxis] - places[np.newaxis, :] / num_items
            )
        items: Int64Array
        assigned: Int64Array
        items, assigned = linear_sum_assignment(costs)
        scores: Float64Array = np.empty(num_items, dtype=np.float64)
        scores[items] = places[assigned]
        return scores
