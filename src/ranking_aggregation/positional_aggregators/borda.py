from dataclasses import dataclass
from typing import override

import numpy as np

from ..array_types import FloatArray
from ..options import ScoreDirection
from ..positional_aggregator import PositionalAggregator


@dataclass(frozen=True)
class BordaAggregator(PositionalAggregator):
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
    def _score_positions(self, positions: FloatArray, weights: FloatArray) -> FloatArray:
        num_placed: FloatArray = np.sum(~np.isnan(positions), axis=1).astype(np.float64)
        points: FloatArray = num_placed[:, np.newaxis] - positions
        return np.nansum(weights[:, np.newaxis] * points, axis=0)
