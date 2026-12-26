from abc import abstractmethod
from collections.abc import Hashable
from typing import override

from array_type import Float64Array

from ...rankings import RankingProfile
from ..aggregator import RankingAggregator


class PairwiseAggregator(RankingAggregator):
    """
    Aggregation of how often the rankings prefer each item to each other item.

    These methods follow pairwise majorities, and differ in how they resolve the
    cycles that majorities can form.
    """

    @override
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> Float64Array:
        return self._score_preferences(profile.preferences, profile.total_weight)

    @abstractmethod
    def _score_preferences(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        """
        Score each item from the pairwise preferences.

        Parameters
        ----------
        preferences : Float64Array
            The square matrix whose entry (i, j) is the weight of the rankings that
            place item i strictly above item j.
        total_weight : float
            The total weight of the rankings.

        Returns
        -------
        Float64Array
            The score of each item with shape (n_items,).
        """
