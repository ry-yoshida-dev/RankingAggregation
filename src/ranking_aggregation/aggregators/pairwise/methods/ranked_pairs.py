from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from parameter_validator import ParameterValidator

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PairwiseAggregator
from ..defeat_strength import DefeatStrength


@dataclass(frozen=True)
class RankedPairsAggregator(PairwiseAggregator, method=AggregationMethod.RANKED_PAIRS):
    """
    Ranked pairs (Tideman's method): lock in majority defeats, strongest first.

    Each defeat is locked in unless it would close a cycle with those already
    locked in. The score is the number of items an item reaches through locked-in
    defeats. Ranks a Condorcet winner first. Defeats of equal strength are taken
    in order of weaker opposition, then of the profile order of the winner and
    the loser.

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
        strengths: Float64Array = self.strength.compute(preferences)
        winners: Int64Array
        losers: Int64Array
        winners, losers = np.nonzero(strengths > 0)
        order: Int64Array = np.lexsort(
            (losers, winners, preferences[losers, winners], -strengths[winners, losers])
        )
        # is_reachable[a, b]: a reaches b through locked-in defeats, or a is b.
        is_reachable: BoolArray = np.eye(preferences.shape[0], dtype=np.bool_)
        for winner, loser in zip(winners[order].tolist(), losers[order].tolist(), strict=True):
            if is_reachable[loser, winner]:
                continue
            is_reachable |= is_reachable[:, winner, np.newaxis] & is_reachable[np.newaxis, loser, :]
        return (np.sum(is_reachable, axis=1) - 1).astype(np.float64)
