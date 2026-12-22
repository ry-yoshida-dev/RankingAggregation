from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import ClassVar

from array_type import Float64Array

from .aggregated_ranking import AggregatedRanking
from .options import ScoreDirection
from .profile import RankingProfile


class RankingAggregator(ABC):
    """
    Method that combines several rankings into one consensus ranking.

    Concrete aggregators are frozen dataclasses of their options. They compute a
    score per item; this class sorts the items by it.

    Attributes
    ----------
    measure : str
        What the scores of the aggregator quantify.
    direction : ScoreDirection
        Which end of the scores is better.
    """

    measure: ClassVar[str]
    direction: ClassVar[ScoreDirection]

    def aggregate[T: Hashable](self, profile: RankingProfile[T]) -> AggregatedRanking[T]:
        """
        Aggregate the rankings of a profile.

        Parameters
        ----------
        profile : RankingProfile[T]
            The rankings, their weights, and the treatment of missing items.

        Returns
        -------
        AggregatedRanking[T]
            The consensus ranking; items with equal scores keep the profile order.
        """
        return AggregatedRanking.from_scores(
            items=profile.items,
            scores=self._score(profile),
            measure=self.measure,
            direction=self.direction,
        )

    @abstractmethod
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> Float64Array:
        """
        Score each item of a profile.

        Parameters
        ----------
        profile : RankingProfile[T]
            The rankings.

        Returns
        -------
        Float64Array
            The score of each item, in the order of the profile items.
        """
