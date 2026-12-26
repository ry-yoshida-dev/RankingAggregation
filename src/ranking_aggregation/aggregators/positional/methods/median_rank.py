from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class MedianRankAggregator(PositionalAggregator, method=AggregationMethod.MEDIAN_RANK):
    """
    Weighted median of the positions of each item, over the rankings that place it.

    Robust to a few rankings that place an item far from the others. When the
    weight splits evenly between two positions, the median is their midpoint.
    With `MissingItems.IGNORED` positions are not scaled by the length of their
    ranking, so items that appear only in short rankings get low positions.
    """

    measure = "median position"
    direction = ScoreDirection.LOWER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        is_missing: BoolArray = np.isnan(positions)
        # Missing positions sort last with no weight, so they never reach the median.
        order: Int64Array = np.argsort(np.where(is_missing, np.inf, positions), axis=0)
        sorted_positions: Float64Array = np.take_along_axis(positions, order, axis=0)
        sorted_weights: Float64Array = np.take_along_axis(
            np.where(is_missing, 0.0, weights[:, np.newaxis]), order, axis=0
        )
        cumulative: Float64Array = np.cumsum(sorted_weights, axis=0)
        half: Float64Array = cumulative[-1] / 2
        slack: Float64Array = cumulative[-1] * 1e-12
        lower: Int64Array = np.argmax(cumulative >= half - slack, axis=0)
        upper: Int64Array = np.argmax(cumulative > half + slack, axis=0)
        columns: Int64Array = np.arange(positions.shape[1], dtype=np.int64)
        return (sorted_positions[lower, columns] + sorted_positions[upper, columns]) / 2
