import pytest

from ranking_aggregation import Ranking, ScoreDirection


def test_from_order_places_one_item_per_group() -> None:
    ranking = Ranking.from_order(["a", "b", "c"])
    assert ranking.groups == (("a",), ("b",), ("c",))
    assert ranking.items == ("a", "b", "c")


def test_from_scores_ties_equal_scores_and_follows_the_direction() -> None:
    scores: dict[str, float] = {"a": 0.5, "b": 0.9, "c": 0.5, "d": 0.1}
    assert Ranking.from_scores(scores).groups == (("b",), ("a", "c"), ("d",))
    assert Ranking.from_scores(scores, ScoreDirection.LOWER_IS_BETTER).groups == (
        ("d",),
        ("a", "c"),
        ("b",),
    )


@pytest.mark.parametrize(
    "groups",
    [(), (("a",), ()), (("a", "b"), ("a",))],
    ids=["no groups", "empty group", "repeated item"],
)
def test_invalid_groups_are_rejected(groups: tuple[tuple[str, ...], ...]) -> None:
    with pytest.raises(ValueError):
        Ranking(groups=groups)


def test_from_scores_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        Ranking.from_scores({"a": float("nan")})
