from abc import abstractmethod
from collections.abc import Hashable
from typing import override

from .aggregator import RankingAggregator
from .array_types import FloatArray
from .profile import RankingProfile


class PairwiseAggregator(RankingAggregator):
    """
    Aggregation of how often the rankings prefer each item to each other item.

    These methods follow pairwise majorities, and differ in how they resolve the
    cycles that majorities can form.
    """

    @override
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> FloatArray:
        return self._score_preferences(profile.preferences, profile.total_weight)

    @abstractmethod
    def _score_preferences(self, preferences: FloatArray, total_weight: float) -> FloatArray:
        """
        Score each item from the pairwise preferences.

        Parameters
        ----------
        preferences : FloatArray
            The square matrix whose entry (i, j) is the weight of the rankings that
            place item i strictly above item j.
        total_weight : float
            The total weight of the rankings.

        Returns
        -------
        FloatArray
            The score of each item with shape (n_items,).
        """
