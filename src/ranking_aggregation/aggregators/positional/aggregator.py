from abc import abstractmethod
from collections.abc import Hashable
from typing import override

import numpy as np
from array_type import Float64Array

from ...rankings import RankingProfile
from ..aggregator import RankingAggregator


class PositionalAggregator(RankingAggregator):
    """
    Aggregation of the positions that the rankings give each item.

    These methods are fast and simple, but do not respect pairwise majorities: an
    item that most rankings prefer to every other item may still lose.
    """

    @override
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> Float64Array:
        return self._score_positions(profile.positions, profile.weights)

    @abstractmethod
    def _score_positions(self, positions: Float64Array, weights: Float64Array) -> Float64Array:
        """
        Score each item from its positions.

        Parameters
        ----------
        positions : Float64Array
            The positions with shape (n_rankings, n_items), counted from 1; NaN
            marks an item that a ranking does not place. Every item has a position
            in at least one ranking.
        weights : Float64Array
            The positive weight of each ranking with shape (n_rankings,).

        Returns
        -------
        Float64Array
            The score of each item with shape (n_items,).
        """

    @staticmethod
    def _compute_weighted_mean(values: Float64Array, weights: Float64Array) -> Float64Array:
        # The mean of each column over the rankings that place the item.
        column_weights: Float64Array = np.where(np.isnan(values), 0.0, weights[:, np.newaxis])
        return np.sum(column_weights * np.nan_to_num(values), axis=0) / np.sum(
            column_weights, axis=0
        )
