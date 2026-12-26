from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PairwiseAggregator
from ..defeat_strength import DefeatStrength


@dataclass(frozen=True)
class SchulzeAggregator(PairwiseAggregator, method=AggregationMethod.SCHULZE):
    """
    Schulze's method: majority defeats resolved through the strongest paths.

    The strength of a path of defeats is that of its weakest defeat. Item i beats
    item j when the strongest path from i to j is stronger than the strongest path
    back, which is a transitive relation (Schulze, 2011). The score is the number
    of items an item beats this way. Ranks a Condorcet winner first, and is
    widely used for elections.

    Attributes
    ----------
    strength : DefeatStrength
        How strong a single defeat is.

    Raises
    ------
    TypeError
        If strength is not a DefeatStrength.
    """

    strength: DefeatStrength = DefeatStrength.WINNING_VOTES

    measure = "items beaten"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(DefeatStrength, strength=self.strength)

    @override
    def _score_preferences(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        paths: Float64Array = self.strength.compute(preferences)
        # Floyd-Warshall for widest paths: allow each item in turn as an intermediate.
        for intermediate in range(paths.shape[0]):
            paths = np.maximum(
                paths,
                np.minimum(paths[:, intermediate, np.newaxis], paths[np.newaxis, intermediate, :]),
            )
        return np.sum(paths > paths.T, axis=1).astype(np.float64)
