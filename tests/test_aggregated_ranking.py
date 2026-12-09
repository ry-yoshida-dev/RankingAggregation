import numpy as np
import pytest

from ranking_aggregation import AggregatedRanking, ScoreDirection


def make_result() -> AggregatedRanking[str]:
    return AggregatedRanking.from_scores(
        items=["a", "b", "c", "d"],
        scores=np.array([2.0, 3.0, 2.0 + 1e-12, 1.0]),
        measure="points",
        direction=ScoreDirection.HIGHER_IS_BETTER,
    )


def test_from_scores_sorts_best_first_and_keeps_order_on_ties() -> None:
    result = make_result()
    assert result.items == ("b", "c", "a", "d")
    assert result.get_score("a") == 2.0
    assert not result.scores.flags.writeable


def test_lower_is_better_sorts_ascending() -> None:
    result = AggregatedRanking.from_scores(
        ["a", "b"], np.array([2.0, 1.0]), "position", ScoreDirection.LOWER_IS_BETTER
    )
    assert result.items == ("b", "a")


def test_to_ranking_ties_scores_within_the_tolerance() -> None:
    result = make_result()
    assert result.to_ranking().groups == (("b",), ("c", "a"), ("d",))
    assert result.to_ranking(relative_tolerance=0.0).groups == (("b",), ("c",), ("a",), ("d",))


def test_format_table_shares_places_between_ties() -> None:
    lines = make_result().format_table(limit=3).splitlines()
    assert lines[0].split() == ["place", "item", "points"]
    assert [line.split()[:2] for line in lines[2:]] == [["1", "b"], ["2", "c"], ["2", "a"]]


def test_unknown_item_raises_key_error() -> None:
    with pytest.raises(KeyError):
        make_result().get_score("x")


def test_invalid_results_are_rejected() -> None:
    with pytest.raises(ValueError, match="sorted"):
        AggregatedRanking(
            ("a", "b"), np.array([1.0, 2.0]), "points", ScoreDirection.HIGHER_IS_BETTER
        )
    with pytest.raises(ValueError, match="finite"):
        AggregatedRanking(("a",), np.array([np.nan]), "points", ScoreDirection.HIGHER_IS_BETTER)
    with pytest.raises(ValueError, match="shape"):
        AggregatedRanking.from_scores(
            ["a"], np.array([1.0, 2.0]), "points", ScoreDirection.HIGHER_IS_BETTER
        )
    with pytest.raises(ValueError, match="limit"):
        make_result().format_table(limit=0)


def test_to_ranking_compares_with_the_first_score_of_each_place() -> None:
    scores: list[float] = [1.0 - index * 0.6e-9 for index in range(5)]
    result = AggregatedRanking.from_scores(
        list("abcde"), np.array(scores), "points", ScoreDirection.HIGHER_IS_BETTER
    )
    assert result.to_ranking().groups == (("a", "b"), ("c", "d"), ("e",))


def test_to_ranking_ties_scores_near_zero_only_with_an_absolute_tolerance() -> None:
    result = AggregatedRanking.from_scores(
        ["a", "b"], np.array([1e-17, 0.0]), "points", ScoreDirection.HIGHER_IS_BETTER
    )
    assert result.to_ranking().groups == (("a",), ("b",))
    assert result.to_ranking(absolute_tolerance=1e-12).groups == (("a", "b"),)


def test_invalid_tolerances_are_rejected() -> None:
    with pytest.raises(ValueError, match="negative"):
        make_result().to_ranking(absolute_tolerance=-1.0)
    with pytest.raises(TypeError):
        make_result().to_ranking(relative_tolerance=True)
