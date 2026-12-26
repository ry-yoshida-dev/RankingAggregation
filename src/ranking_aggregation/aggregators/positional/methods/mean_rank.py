from dataclasses import dataclass
from typing import override

from array_type import Float64Array

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class MeanRankAggregator(PositionalAggregator, method=AggregationMethod.MEAN_RANK):
    """
    Weighted mean of the positions of each item, over the rankings that place it.

    The usual summary of methods ranked across several benchmarks. With
    `MissingItems.BOTTOM` it orders items like the Borda count. With
    `MissingItems.IGNORED` positions are not scaled by the length of their
    ranking, so items that appear only in short rankings get low positions.
    """

    measure = "mean position"
    direction = ScoreDirection.LOWER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        return self._compute_weighted_mean(positions, weights)
