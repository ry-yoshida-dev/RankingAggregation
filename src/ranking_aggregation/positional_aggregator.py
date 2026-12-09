from abc import abstractmethod
from collections.abc import Hashable
from typing import override

import numpy as np

from .aggregator import RankingAggregator
from .array_types import FloatArray
from .profile import RankingProfile


class PositionalAggregator(RankingAggregator):
    """
    Aggregation of the positions that the rankings give each item.

    These methods are fast and simple, but do not respect pairwise majorities: an
    item that most rankings prefer to every other item may still lose.
    """

    @override
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> FloatArray:
        return self._score_positions(profile.positions, profile.weights)

    @abstractmethod
    def _score_positions(self, positions: FloatArray, weights: FloatArray) -> FloatArray:
        """
        Score each item from its positions.

        Parameters
        ----------
        positions : FloatArray
            The positions with shape (n_rankings, n_items), counted from 1; NaN
            marks an item that a ranking does not place. Every item has a position
            in at least one ranking.
        weights : FloatArray
            The positive weight of each ranking with shape (n_rankings,).

        Returns
        -------
        FloatArray
            The score of each item with shape (n_items,).
        """

    @staticmethod
    def _compute_weighted_mean(values: FloatArray, weights: FloatArray) -> FloatArray:
        # The mean of each column over the rankings that place the item.
        column_weights: FloatArray = np.where(np.isnan(values), 0.0, weights[:, np.newaxis])
        return np.sum(column_weights * np.nan_to_num(values), axis=0) / np.sum(
            column_weights, axis=0
        )
