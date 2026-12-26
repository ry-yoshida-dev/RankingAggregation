from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PairwiseAggregator


@dataclass(frozen=True)
class CopelandAggregator(PairwiseAggregator, method=AggregationMethod.COPELAND):
    """
    Copeland's method: the number of other items that an item beats by majority.

    Simple and always ranks a Condorcet winner first, but often leaves ties.
    Pairs that no ranking orders, such as pairs never compared, count as ties.

    Attributes
    ----------
    tie_points : float
        The points each item of a tied pair gets, between 0 and 1.

    Raises
    ------
    TypeError
        If tie_points is not a real number.
    ValueError
        If tie_points is outside [0, 1].
    """

    tie_points: float = 0.5

    measure = "Copeland points"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(tie_points=self.tie_points)
        if not 0 <= self.tie_points <= 1:
            raise ValueError("tie_points must be in [0, 1]")

    @override
    def _score_preferences(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        wins: Float64Array = np.sum(preferences > preferences.T, axis=1).astype(np.float64)
        # The diagonal ties each item with itself.
        ties: Float64Array = (np.sum(np.equal(preferences, preferences.T), axis=1) - 1).astype(
            np.float64
        )
        return wins + self.tie_points * ties
