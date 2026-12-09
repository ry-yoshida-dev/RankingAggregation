import numpy as np
import pytest

from ranking_aggregation import (
    BordaAggregator,
    BradleyTerryAggregator,
    CopelandAggregator,
    FootruleAggregator,
    GeometricMeanRankAggregator,
    KemenyAggregator,
    MarkovChainAggregator,
    MarkovChainTransition,
    MeanRankAggregator,
    MedianRankAggregator,
    MissingItems,
    PlackettLuceAggregator,
    ProbabilisticAggregator,
    RankedPairsAggregator,
    RankingAggregator,
    RankingProfile,
    ReciprocalRankFusionAggregator,
    RobustRankAggregator,
    SchulzeAggregator,
)

ALL_AGGREGATORS: list[RankingAggregator] = [
    BordaAggregator(),
    MeanRankAggregator(),
    MedianRankAggregator(),
    GeometricMeanRankAggregator(),
    ReciprocalRankFusionAggregator(),
    RobustRankAggregator(),
    FootruleAggregator(),
    CopelandAggregator(),
    SchulzeAggregator(),
    RankedPairsAggregator(),
    KemenyAggregator(),
    MarkovChainAggregator(),
    MarkovChainAggregator(transition=MarkovChainTransition.PROPORTIONAL),
    MarkovChainAggregator(transition=MarkovChainTransition.RANK_CENTRALITY),
    BradleyTerryAggregator(),
    PlackettLuceAggregator(),
]
WEIGHTED_AGGREGATORS: list[RankingAggregator] = [
    aggregator for aggregator in ALL_AGGREGATORS if not isinstance(aggregator, RobustRankAggregator)
]
# A prior counts as fixed data, so only without one is the scale of the weights irrelevant.
SCALE_FREE_AGGREGATORS: list[RankingAggregator] = [
    aggregator
    for aggregator in ALL_AGGREGATORS
    if not isinstance(aggregator, ProbabilisticAggregator)
] + [BradleyTerryAggregator(prior_count=0.0), PlackettLuceAggregator(prior_count=0.0)]
ORDERS: list[list[str]] = [
    ["a", "b", "c", "d", "e"],
    ["b", "a", "c", "e", "d"],
    ["a", "c", "b", "d", "e"],
    ["e", "d", "c", "b", "a"],
]


@pytest.mark.parametrize("missing_items", list(MissingItems))
@pytest.mark.parametrize("aggregator", ALL_AGGREGATORS, ids=str)
def test_unanimous_rankings_give_their_order(
    aggregator: RankingAggregator, missing_items: MissingItems
) -> None:
    profile = RankingProfile.from_orders([ORDERS[0]] * 3, missing_items=missing_items)
    assert aggregator.aggregate(profile).items == tuple(ORDERS[0])


@pytest.mark.parametrize("aggregator", WEIGHTED_AGGREGATORS, ids=str)
def test_a_weight_counts_like_repeated_rankings(aggregator: RankingAggregator) -> None:
    repeated = aggregator.aggregate(RankingProfile.from_orders([ORDERS[0], *ORDERS]))
    weighted = aggregator.aggregate(RankingProfile.from_orders(ORDERS, weights=[2, 1, 1, 1]))
    assert weighted.items == repeated.items
    np.testing.assert_allclose(weighted.scores, repeated.scores, rtol=1e-6)


@pytest.mark.parametrize("aggregator", SCALE_FREE_AGGREGATORS, ids=str)
def test_scaling_all_weights_keeps_the_order(aggregator: RankingAggregator) -> None:
    unit = aggregator.aggregate(RankingProfile.from_orders(ORDERS))
    scaled = aggregator.aggregate(RankingProfile.from_orders(ORDERS, weights=[10.0] * 4))
    assert scaled.to_ranking() == unit.to_ranking()


@pytest.mark.parametrize("missing_items", list(MissingItems))
@pytest.mark.parametrize("aggregator", ALL_AGGREGATORS, ids=str)
def test_partial_rankings_with_ties_score_every_item(
    aggregator: RankingAggregator, missing_items: MissingItems
) -> None:
    profile = RankingProfile.from_orders(
        [["a", "b"], ["c", "a", "d"], ["b", "d", "e", "a"]], missing_items=missing_items
    )
    result = aggregator.aggregate(profile)
    assert sorted(result.items) == ["a", "b", "c", "d", "e"]
    assert np.all(np.isfinite(result.scores))


@pytest.mark.parametrize("aggregator", ALL_AGGREGATORS, ids=str)
def test_a_single_item_is_ranked_alone(aggregator: RankingAggregator) -> None:
    result = aggregator.aggregate(RankingProfile.from_orders([["a"], ["a"]]))
    assert result.items == ("a",)
    assert result.measure == aggregator.measure
