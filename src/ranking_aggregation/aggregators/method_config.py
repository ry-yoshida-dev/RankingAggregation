from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .aggregator import RankingAggregator
from .method import AggregationMethod


@dataclass(frozen=True, eq=False)
class AggregationMethodConfig:
    """
    A ranking aggregation method and its options, as written in a config section.

    Builds from a section such as ``{method: ReciprocalRankFusion, parameters: {offset: 60.0}}``
    through DataclassInitializer or DictConfigHandler. The options are validated on
    construction, and two configs are equal when they build equal aggregators.

    Attributes
    ----------
    method : AggregationMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's aggregator dataclass; missing fields take their defaults.
    """

    method: AggregationMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_aggregator()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AggregationMethodConfig):
            return NotImplemented
        return self.build_aggregator() == other.build_aggregator()

    def build_aggregator(self) -> RankingAggregator:
        """
        Build the aggregator of the method.

        Returns
        -------
        RankingAggregator
            The aggregator.
        """
        return DataclassInitializer.build(RankingAggregator.type_of(self.method), self.parameters)
