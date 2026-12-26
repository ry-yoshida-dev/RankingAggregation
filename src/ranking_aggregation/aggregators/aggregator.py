from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import ClassVar

from array_type import Float64Array

from ..rankings import AggregatedRanking, RankingProfile, ScoreDirection
from .method import AggregationMethod


class RankingAggregator(ABC):
    """
    Method that combines several rankings into one consensus ranking.

    Concrete aggregators are frozen dataclasses of their options. They compute a
    score per item; this class sorts the items by it. The rankings are data, so
    they are passed to ``aggregate`` rather than held by the aggregator.

    A concrete aggregator names its method in the class statement, such as
    ``class BordaAggregator(PositionalAggregator, method=AggregationMethod.BORDA)``,
    which registers it so that ``AggregationMethodConfig`` can build it from a
    config section. Aggregators without a method, such as the abstract family
    classes or one-off subclasses, are not registered.

    Attributes
    ----------
    method : AggregationMethod
        The method of a registered aggregator.
    measure : str
        What the scores of the aggregator quantify.
    direction : ScoreDirection
        Which end of the scores is better.
    """

    method: ClassVar[AggregationMethod]
    measure: ClassVar[str]
    direction: ClassVar[ScoreDirection]
    _types: ClassVar[dict[AggregationMethod, type[RankingAggregator]]] = {}

    def __init_subclass__(cls, *, method: AggregationMethod | None = None) -> None:
        super().__init_subclass__()
        if method is None:
            return
        if method in RankingAggregator._types:
            raise TypeError(f"{method.value} already has an aggregator")
        cls.method = method
        RankingAggregator._types[method] = cls

    @staticmethod
    def type_of(method: AggregationMethod) -> type[RankingAggregator]:
        """
        Get the aggregator registered for a method.

        Parameters
        ----------
        method : AggregationMethod
            The method.

        Returns
        -------
        type[RankingAggregator]
            The registered aggregator.

        Raises
        ------
        KeyError
            If no aggregator is registered for the method.
        """
        return RankingAggregator._types[method]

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
