from typing import cast

import numpy as np
import pytest

from ranking_aggregation import (
    CopelandAggregator,
    DefeatStrength,
    KemenyAggregator,
    MarkovChainAggregator,
    MarkovChainTransition,
    MissingItems,
    RankedPairsAggregator,
    RankingDistance,
    RankingProfile,
    SchulzeAggregator,
)
from ranking_aggregation.pairwise_aggregator import PairwiseAggregator

from .helpers import (
    CHATTANOOGA,
    KNOXVILLE,
    MEMPHIS,
    NASHVILLE,
    compute_minimum_distance,
    compute_total_distance,
    make_schulze_profile,
    make_tennessee_profile,
)

CONDORCET_AGGREGATORS: list[PairwiseAggregator] = [
    CopelandAggregator(),
    SchulzeAggregator(),
    SchulzeAggregator(strength=DefeatStrength.MARGIN),
    RankedPairsAggregator(),
    RankedPairsAggregator(strength=DefeatStrength.MARGIN),
    KemenyAggregator(),
]


@pytest.mark.parametrize("aggregator", CONDORCET_AGGREGATORS, ids=str)
def test_majority_methods_follow_the_tennessee_majorities(aggregator: PairwiseAggregator) -> None:
    result = aggregator.aggregate(make_tennessee_profile())
    assert result.items == (NASHVILLE, CHATTANOOGA, KNOXVILLE, MEMPHIS)
    np.testing.assert_array_equal(result.scores, [3.0, 2.0, 1.0, 0.0])


def test_schulze_matches_the_published_example() -> None:
    assert SchulzeAggregator().aggregate(make_schulze_profile()).items == tuple("EACBD")


def test_ranked_pairs_skips_defeats_that_close_cycles() -> None:
    assert RankedPairsAggregator().aggregate(make_schulze_profile()).items == tuple("ACEBD")


def test_defeat_strength_counts_winning_votes_or_margins() -> None:
    preferences = np.array([[0.0, 5.0], [3.0, 0.0]])
    np.testing.assert_array_equal(
        DefeatStrength.WINNING_VOTES.compute(preferences), [[0.0, 5.0], [0.0, 0.0]]
    )
    np.testing.assert_array_equal(
        DefeatStrength.MARGIN.compute(preferences), [[0.0, 2.0], [0.0, 0.0]]
    )


def test_copeland_gives_tie_points_to_both_items() -> None:
    profile = RankingProfile.from_orders([["a", "b", "c"], ["b", "a", "c"]])
    result = CopelandAggregator(tie_points=1.0).aggregate(profile)
    assert [result.get_score(item) for item in "abc"] == [2.0, 2.0, 0.0]


@pytest.mark.parametrize("seed", range(5))
def test_kemeny_minimizes_the_total_kendall_tau_distance(seed: int) -> None:
    generator = np.random.default_rng(seed)
    items: list[str] = list("abcdef")
    profile = RankingProfile.from_orders(
        [list(generator.permutation(items)[: generator.integers(3, 7)]) for _ in range(7)],
        weights=generator.uniform(0.5, 2.0, size=7),
    )
    result = KemenyAggregator().aggregate(profile)
    assert compute_total_distance(
        profile, result.to_ranking(), RankingDistance.KENDALL_TAU
    ) == pytest.approx(compute_minimum_distance(profile, RankingDistance.KENDALL_TAU))


@pytest.mark.parametrize("damping", [0.5, 0.85, 1.0])
@pytest.mark.parametrize("transition", list(MarkovChainTransition))
def test_markov_chain_scores_are_stationary(
    transition: MarkovChainTransition, damping: float
) -> None:
    profile = make_tennessee_profile()
    result = MarkovChainAggregator(transition=transition, damping=damping).aggregate(profile)
    moves = transition.compute_moves(np.array(profile.preferences), profile.total_weight)
    chain = damping * (moves + np.diag(1.0 - moves.sum(axis=1))) + (1.0 - damping) / 4
    stationary = np.array([result.get_score(item) for item in profile.items])
    np.testing.assert_allclose(stationary @ chain, stationary, atol=1e-12)
    assert stationary.sum() == pytest.approx(1.0)
    assert result.items[0] == NASHVILLE


def test_proportional_moves_follow_the_share_of_preferring_rankings() -> None:
    preferences = np.array([[0.0, 3.0], [1.0, 0.0]])
    moves = MarkovChainTransition.PROPORTIONAL.compute_moves(preferences, total_weight=4.0)
    np.testing.assert_allclose(moves, [[0.0, 1.0 / 8], [3.0 / 8, 0.0]])


def test_markov_chain_without_damping_rejects_disconnected_items() -> None:
    profile = RankingProfile.from_orders(
        [["a", "b"], ["c", "d"]], missing_items=MissingItems.IGNORED
    )
    aggregator = MarkovChainAggregator(transition=MarkovChainTransition.PROPORTIONAL, damping=1.0)
    with pytest.raises(ValueError, match="not unique"):
        aggregator.aggregate(profile)


def test_invalid_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="tie_points"):
        CopelandAggregator(tie_points=1.5)
    with pytest.raises(ValueError, match="damping"):
        MarkovChainAggregator(damping=0.0)
    with pytest.raises(ValueError, match="time_limit"):
        KemenyAggregator(time_limit=0.0)


def test_options_of_the_wrong_type_are_rejected() -> None:
    with pytest.raises(TypeError, match="strength"):
        SchulzeAggregator(strength=cast(DefeatStrength, "margin"))
    with pytest.raises(TypeError, match="strength"):
        RankedPairsAggregator(strength=cast(DefeatStrength, "margin"))
    with pytest.raises(TypeError, match="transition"):
        MarkovChainAggregator(transition=cast(MarkovChainTransition, "majority"))
    with pytest.raises(TypeError, match="tie_points"):
        CopelandAggregator(tie_points=cast(float, True))
