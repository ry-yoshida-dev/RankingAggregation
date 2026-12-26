from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class BordaAggregator(PositionalAggregator, method=AggregationMethod.BORDA):
    """
    Borda count: the weighted sum of the points that each ranking gives an item.

    A ranking gives each item as many points as the items it places below it,
    with ties splitting the points of the places they span. With
    `MissingItems.IGNORED` a ranking gives points only to the items it places,
    so items in longer rankings can collect more points.
    """

    measure = "Borda points"
    direction = ScoreDirection.HIGHER_IS_BETTER

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        num_placed: Float64Array = np.sum(~np.isnan(positions), axis=1).astype(np.float64)
        points: Float64Array = num_placed[:, np.newaxis] - positions
        return np.nansum(weights[:, np.newaxis] * points, axis=0)
