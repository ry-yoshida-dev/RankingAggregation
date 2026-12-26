from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PositionalAggregator


@dataclass(frozen=True)
class ReciprocalRankFusionAggregator(
    PositionalAggregator, method=AggregationMethod.RECIPROCAL_RANK_FUSION
):
    """
    Reciprocal rank fusion (RRF): the weighted sum of ``1 / (offset + position)``.

    The standard fusion of search results (Cormack et al., 2009). The top places
    dominate, and the offset damps the advantage of the very first places; an
    offset of 0 gives the Dowdall system. With `MissingItems.IGNORED`, as in the
    original method, a ranking adds nothing for the items it leaves out.

    Attributes
    ----------
    offset : float
        The constant added to every position; 60 is the published default.

    Raises
    ------
    TypeError
        If offset is not a real number.
    ValueError
        If offset is negative or not finite.
    """

    offset: float = 60.0

    measure = "reciprocal rank score"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(offset=self.offset)
        if self.offset < 0:
            raise ValueError("offset must not be negative")

    @override
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        return np.nansum(weights[:, np.newaxis] / (self.offset + positions), axis=0)
