from enum import Enum

import numpy as np
from array_type import BoolArray, Float64Array


class MarkovChainTransition(Enum):
    """
    Rule by which a random walk over the items moves toward preferred items.

    From the current item, the walk proposes another item and moves to it with a
    probability that grows with how much the rankings prefer it; otherwise it stays.

    Attributes
    ----------
    PROPORTIONAL
        Moves with the weight share of the rankings that prefer the proposed item
        (MC3 of Dwork et al., 2001).
    MAJORITY
        Moves when a strict majority of the rankings that compare the two items
        prefers the proposed item (MC4 of Dwork et al., 2001).
    RANK_CENTRALITY
        Moves with the share of comparisons that the proposed item wins, scaled by
        the largest number of compared items (Negahban et al., 2017).
    """

    PROPORTIONAL = "proportional"
    MAJORITY = "majority"
    RANK_CENTRALITY = "rank_centrality"

    def compute_moves(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        """
        Compute the probabilities of moving from one item to another.

        Parameters
        ----------
        preferences : Float64Array
            The square matrix whose entry (i, j) is the weight of the rankings that
            prefer item i to item j.
        total_weight : float
            The total weight of the rankings.

        Returns
        -------
        Float64Array
            The square matrix whose entry (i, j) is the probability of moving from
            item i to item j, with a zero diagonal; each row sums to at most 1.
        """
        num_items: int = preferences.shape[0]
        moves: Float64Array
        match self:
            case MarkovChainTransition.PROPORTIONAL:
                moves = preferences.T / (num_items * total_weight)
            case MarkovChainTransition.MAJORITY:
                moves = (preferences < preferences.T).astype(np.float64) / num_items
            case MarkovChainTransition.RANK_CENTRALITY:
                comparisons: Float64Array = preferences + preferences.T
                is_compared: BoolArray = comparisons > 0
                win_shares: Float64Array = np.divide(
                    preferences.T,
                    comparisons,
                    out=np.zeros_like(comparisons),
                    where=is_compared,
                )
                max_degree: int = max(int(np.max(np.sum(is_compared, axis=1))), 1)
                moves = win_shares / max_degree
        np.fill_diagonal(moves, 0.0)
        return moves
