from enum import Enum

import numpy as np
from array_type import BoolArray, Float64Array


class DefeatStrength(Enum):
    """
    Strength of a pairwise defeat, for methods that resolve majority cycles.

    Attributes
    ----------
    WINNING_VOTES
        The weight of the rankings that prefer the winner.
    MARGIN
        The weight preferring the winner minus the weight preferring the loser.
    """

    WINNING_VOTES = "winning_votes"
    MARGIN = "margin"

    def compute(self, preferences: Float64Array) -> Float64Array:
        """
        Compute the strength of every defeat.

        Parameters
        ----------
        preferences : Float64Array
            The square matrix whose entry (i, j) is the weight of the rankings that
            prefer item i to item j.

        Returns
        -------
        Float64Array
            The square matrix whose entry (i, j) is the strength by which item i
            defeats item j, and 0 where it does not.
        """
        is_defeat: BoolArray = preferences > preferences.T
        match self:
            case DefeatStrength.WINNING_VOTES:
                return np.where(is_defeat, preferences, 0.0)
            case DefeatStrength.MARGIN:
                return np.where(is_defeat, preferences - preferences.T, 0.0)
