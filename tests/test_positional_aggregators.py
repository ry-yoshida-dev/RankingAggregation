import numpy as np
import pytest
from scipy import stats

from ranking_aggregation import (
    BordaAggregator,
    FootruleAggregator,
    GeometricMeanRankAggregator,
    MeanRankAggregator,
    MedianRankAggregator,
    MissingItems,
    RankingDistance,
    RankingProfile,
    ReciprocalRankFusionAggregator,
    RobustRankAggregator,
)

from .helpers import (
    CHATTANOOGA,
    KNOXVILLE,
    MEMPHIS,
    NASHVILLE,
    compute_minimum_distance,
    compute_total_distance,
    make_tennessee_profile,
)


def test_borda_gives_each_item_the_number_of_items_below_it() -> None:
    result = BordaAggregator().aggregate(make_tennessee_profile())
    assert result.items == (NASHVILLE, CHATTANOOGA, MEMPHIS, KNOXVILLE)
    np.testing.assert_array_equal(result.scores, [194.0, 173.0, 126.0, 107.0])


def test_borda_with_ignored_items_counts_points_within_each_ranking() -> None:
    profile = RankingProfile.from_orders(
        [["a", "b", "c"], ["b", "a"]], missing_items=MissingItems.IGNORED
    )
    result = BordaAggregator().aggregate(profile)
    assert [result.get_score(item) for item in "abc"] == [2.0, 2.0, 0.0]


def test_mean_rank_weighs_the_positions() -> None:
    profile = RankingProfile.from_orders([["a", "b"], ["b", "a"]], weights=[3, 1])
    result = MeanRankAggregator().aggregate(profile)
    assert result.items == ("a", "b")
    np.testing.assert_allclose(result.scores, [1.25, 1.75])


def test_median_rank_takes_the_weighted_median() -> None:
    profile = RankingProfile.from_orders(
        [["a", "b", "c"], ["b", "a", "c"], ["c", "b", "a"]], weights=[1, 1, 3]
    )
    result = MedianRankAggregator().aggregate(profile)
    assert [result.get_score(item) for item in "abc"] == [3.0, 2.0, 1.0]


def test_median_rank_takes_the_midpoint_of_an_even_split() -> None:
    profile = RankingProfile.from_orders([["a", "b"], ["b", "a"]])
    np.testing.assert_array_equal(MedianRankAggregator().aggregate(profile).scores, [1.5, 1.5])


def test_geometric_mean_rank_multiplies_positions() -> None:
    profile = RankingProfile.from_orders([["a", "b", "c", "d"], ["d", "b", "c", "a"]])
    result = GeometricMeanRankAggregator().aggregate(profile)
    assert result.get_score("a") == pytest.approx(2.0)
    assert result.get_score("b") == pytest.approx(2.0)


@pytest.mark.parametrize("offset", [0.0, 60.0])
def test_reciprocal_rank_fusion_sums_reciprocal_positions(offset: float) -> None:
    profile = RankingProfile.from_orders(
        [["a", "b"], ["b", "c"]], weights=[1, 2], missing_items=MissingItems.IGNORED
    )
    result = ReciprocalRankFusionAggregator(offset=offset).aggregate(profile)
    expected: dict[str, float] = {
        "a": 1 / (offset + 1),
        "b": 1 / (offset + 2) + 2 / (offset + 1),
        "c": 2 / (offset + 2),
    }
    for item, score in expected.items():
        assert result.get_score(item) == pytest.approx(score)


@pytest.mark.parametrize("missing_items", list(MissingItems))
def test_robust_rank_takes_the_smallest_order_statistic_probability(
    missing_items: MissingItems,
) -> None:
    profile = RankingProfile.from_orders(
        [["a", "b", "c", "d"], ["b", "a"], ["d", "c", "a", "b"]], missing_items=missing_items
    )
    result = RobustRankAggregator().aggregate(profile)
    for index, item in enumerate(profile.items):
        column = profile.positions[:, index]
        is_placed = ~np.isnan(profile.positions)
        normalized: list[float] = np.sort(
            (column / np.sum(is_placed, axis=1))[~np.isnan(column)]
        ).tolist()
        count = len(normalized)
        expected = min(
            float(stats.beta.cdf(value, order, count - order + 1))
            for order, value in enumerate(normalized, start=1)
        )
        assert result.get_score(item) == pytest.approx(expected)


def test_robust_rank_rejects_unequal_weights() -> None:
    profile = RankingProfile.from_orders([["a", "b"], ["b", "a"]], weights=[1, 2])
    with pytest.raises(ValueError, match="unequal weights"):
        RobustRankAggregator().aggregate(profile)


@pytest.mark.parametrize("seed", range(5))
def test_footrule_minimizes_the_total_footrule_distance(seed: int) -> None:
    generator = np.random.default_rng(seed)
    items: list[str] = list("abcde")
    profile = RankingProfile.from_orders(
        [list(generator.permutation(items)) for _ in range(6)],
        weights=generator.uniform(0.5, 2.0, size=6),
    )
    result = FootruleAggregator().aggregate(profile)
    assert compute_total_distance(
        profile, result.to_ranking(), RankingDistance.SPEARMAN_FOOTRULE
    ) == pytest.approx(compute_minimum_distance(profile, RankingDistance.SPEARMAN_FOOTRULE))


def test_invalid_offset_is_rejected() -> None:
    with pytest.raises(ValueError, match="offset"):
        ReciprocalRankFusionAggregator(offset=-1.0)
    with pytest.raises(TypeError):
        ReciprocalRankFusionAggregator(offset=True)
