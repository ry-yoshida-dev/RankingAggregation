from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class GeometricMeanRankAggregator(
    PositionalAggregator, method=AggregationMethod.GEOMETRIC_MEAN_RANK
):
    """
    Weighted geometric mean of the positions of each item.

    Differences near the top count more than the same differences further down,
    so one high placement outweighs several mediocre ones (as in RankProd).
    With `MissingItems.IGNORED` positions are not scaled by the length of their
    ranking, so items that appear only in short rankings get low positions.
    """

    measure = "geometric mean position"
    direction = ScoreDirection.LOWER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        return np.exp(self._compute_weighted_mean(np.log(positions), weights))
