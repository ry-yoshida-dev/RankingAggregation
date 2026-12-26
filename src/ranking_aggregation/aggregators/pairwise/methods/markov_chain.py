from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PairwiseAggregator
from ..markov_chain_transition import MarkovChainTransition


@dataclass(frozen=True)
class MarkovChainAggregator(PairwiseAggregator, method=AggregationMethod.MARKOV_CHAIN):
    """
    Markov chain aggregation: the long-run share of a random walk toward better items.

    The walk proposes items and moves toward those the rankings prefer; the score
    is its stationary probability of being at each item (Dwork et al., 2001).
    Robust to sparse and partial rankings. With probability ``1 - damping`` the
    walk jumps to a uniformly random item instead, as in PageRank, which makes the
    stationary distribution unique and keeps every item's score positive.

    Attributes
    ----------
    transition : MarkovChainTransition
        How the walk moves between items.
    damping : float
        The probability of following the transition rather than jumping, in
        (0, 1]. At 1, the rankings must connect the items well enough for the
        stationary distribution to be unique.

    Raises
    ------
    TypeError
        If transition is not a MarkovChainTransition or damping is not a real
        number.
    ValueError
        If damping is outside (0, 1]; when aggregating, if the stationary
        distribution is not unique.
    """

    transition: MarkovChainTransition = MarkovChainTransition.MAJORITY
    damping: float = 0.85

    measure = "stationary probability"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(MarkovChainTransition, transition=self.transition)
        ParameterValidator.require_finite_numbers(damping=self.damping)
        if not 0 < self.damping <= 1:
            raise ValueError("damping must be in (0, 1]")

    @override
    def _score_preferences(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        num_items: int = preferences.shape[0]
        moves: Float64Array = self.transition.compute_moves(preferences, total_weight)
        transitions: Float64Array = moves + np.diag(1.0 - np.sum(moves, axis=1))
        chain: Float64Array = self.damping * transitions + (1.0 - self.damping) / num_items
        # Solve pi (I - chain) = 0 with one equation replaced by sum(pi) = 1.
        system: Float64Array = (np.eye(num_items) - chain).T
        system[-1] = 1.0
        if np.linalg.matrix_rank(system) < num_items:
            raise ValueError("the stationary distribution is not unique; lower damping below 1")
        target: Float64Array = np.zeros(num_items, dtype=np.float64)
        target[-1] = 1.0
        return np.clip(np.linalg.solve(system, target), 0.0, None)
