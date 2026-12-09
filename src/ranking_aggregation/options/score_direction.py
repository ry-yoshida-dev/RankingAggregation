from enum import Enum

import numpy as np

from ..array_types import FloatArray, IntArray


class ScoreDirection(Enum):
    """
    Which end of an aggregated score is better.

    Attributes
    ----------
    HIGHER_IS_BETTER
        Higher scores rank first, such as points or strengths.
    LOWER_IS_BETTER
        Lower scores rank first, such as positions.
    """

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"

    def order(self, scores: FloatArray) -> IntArray:
        """
        Order scores from best to worst.

        Parameters
        ----------
        scores : FloatArray
            The one-dimensional scores.

        Returns
        -------
        IntArray
            The indices of the scores, best first; equal scores keep their order.
        """
        match self:
            case ScoreDirection.HIGHER_IS_BETTER:
                return np.argsort(-scores, kind="stable").astype(np.int64)
            case ScoreDirection.LOWER_IS_BETTER:
                return np.argsort(scores, kind="stable").astype(np.int64)
