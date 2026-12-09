import numpy as np
import pytest

from ranking_aggregation import MissingItems, Ranking, RankingDistance, RankingProfile

RANKINGS: list[Ranking[str]] = [
    Ranking(groups=(("a",), ("b", "c"), ("d",))),
    Ranking.from_order(["c", "a"]),
]


def test_items_follow_first_appearance_and_ties_share_the_mean_position() -> None:
    profile = RankingProfile(RANKINGS)
    assert profile.items == ("a", "b", "c", "d")
    np.testing.assert_array_equal(profile.positions[0], [1.0, 2.5, 2.5, 4.0])
    np.testing.assert_array_equal(profile.is_ranked[1], [True, False, True, False])


def test_bottom_ties_missing_items_below_the_ranked_ones() -> None:
    profile = RankingProfile(RANKINGS, missing_items=MissingItems.BOTTOM)
    np.testing.assert_array_equal(profile.positions[1], [2.0, 3.5, 1.0, 3.5])


def test_ignored_leaves_missing_items_without_position() -> None:
    profile = RankingProfile(RANKINGS, missing_items=MissingItems.IGNORED)
    np.testing.assert_array_equal(profile.positions[1], [2.0, np.nan, 1.0, np.nan])


def test_explicit_items_set_the_order_and_add_unranked_items() -> None:
    profile = RankingProfile(RANKINGS, items=["e", "d", "c", "b", "a"])
    assert profile.items == ("e", "d", "c", "b", "a")
    np.testing.assert_array_equal(profile.positions[1], [4.0, 4.0, 1.0, 4.0, 2.0])


def test_preferences_sum_the_weights_of_strict_preferences() -> None:
    profile = RankingProfile(RANKINGS, weights=[2.0, 3.0])
    expected = np.array(
        [
            [0.0, 5.0, 2.0, 5.0],
            [0.0, 0.0, 0.0, 2.0],
            [3.0, 3.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(profile.preferences, expected)
    ignored = RankingProfile(RANKINGS, weights=[2.0, 3.0], missing_items=MissingItems.IGNORED)
    expected[2] = [3.0, 0.0, 0.0, 2.0]
    expected[0, [1, 3]] = 2.0
    np.testing.assert_array_equal(ignored.preferences, expected)


def test_matrices_are_read_only() -> None:
    profile = RankingProfile(RANKINGS)
    for array in (profile.positions, profile.is_ranked, profile.weights, profile.preferences):
        assert not array.flags.writeable


def test_kendall_tau_counts_discordant_pairs_and_half_ties() -> None:
    profile = RankingProfile.from_orders([["a", "b", "c", "d"], ["d", "c", "b", "a"]])
    reference = Ranking(groups=(("a", "b"), ("c",), ("d",)))
    np.testing.assert_array_equal(
        profile.compute_distances(reference, RankingDistance.KENDALL_TAU), [0.5, 5.5]
    )


def test_footrule_sums_position_differences_over_shared_items() -> None:
    profile = RankingProfile.from_orders(
        [["a", "b", "c"], ["c", "a"]], missing_items=MissingItems.IGNORED
    )
    reference = Ranking.from_order(["b", "a", "c"])
    np.testing.assert_array_equal(
        profile.compute_distances(reference, RankingDistance.SPEARMAN_FOOTRULE), [2.0, 2.0]
    )


def test_distance_to_an_unknown_item_is_rejected() -> None:
    profile = RankingProfile(RANKINGS)
    with pytest.raises(ValueError, match="not among"):
        profile.compute_distances(Ranking.from_order(["x"]), RankingDistance.KENDALL_TAU)


@pytest.mark.parametrize(
    "weights",
    [[1.0], [1.0, 0.0], [1.0, -1.0], [1.0, np.inf], [[1.0, 1.0]]],
    ids=["wrong length", "zero", "negative", "infinite", "2-D"],
)
def test_invalid_weights_are_rejected(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="weights"):
        RankingProfile(RANKINGS, weights=weights)


def test_non_numeric_weights_are_rejected() -> None:
    with pytest.raises(TypeError):
        RankingProfile(RANKINGS, weights=["1", "2"])


def test_invalid_profiles_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one ranking"):
        RankingProfile[str]([])
    with pytest.raises(ValueError, match="repeat"):
        RankingProfile(RANKINGS, items=["a", "a", "b", "c", "d"])
    with pytest.raises(ValueError, match="missing from items"):
        RankingProfile(RANKINGS, items=["a", "b", "c"])
    with pytest.raises(ValueError, match="ranked at least once"):
        RankingProfile(
            RANKINGS, missing_items=MissingItems.IGNORED, items=["a", "b", "c", "d", "e"]
        )
