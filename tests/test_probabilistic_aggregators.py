import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize, special

from ranking_aggregation import (
    BradleyTerryAggregator,
    MissingItems,
    PlackettLuceAggregator,
    Ranking,
    RankingProfile,
)

RANKINGS: list[Ranking[str]] = [
    Ranking(groups=(("a",), ("b", "c"), ("d",))),
    Ranking.from_order(["c", "a"]),
    Ranking.from_order(["d", "b", "a", "e"]),
]
WEIGHTS: list[float] = [2.0, 1.0, 1.5]


class Objective:
    """The log posterior of log-strengths, computed from the definition of a model."""

    def __init__(self, profile: RankingProfile[str], prior_count: float, is_listwise: bool) -> None:
        self.profile = profile
        self.prior_count = prior_count
        self.is_listwise = is_listwise

    def __call__(self, theta: NDArray[np.float64]) -> float:
        prior = float(np.sum(self.prior_count * theta - self.prior_count * np.exp(theta)))
        if self.is_listwise:
            return prior + self._plackett_luce(theta)
        return prior + self._bradley_terry(theta)

    def _plackett_luce(self, theta: NDArray[np.float64]) -> float:
        indices = {item: index for index, item in enumerate(self.profile.items)}
        total = 0.0
        for ranking, weight in zip(self.profile.rankings, self.profile.weights, strict=True):
            remaining = (
                set(range(len(indices)))
                if self.profile.missing_items is MissingItems.BOTTOM
                else {indices[item] for item in ranking.items}
            )
            for group in ranking.groups:
                picked = {indices[item] for item in group}
                if picked != remaining:
                    normalizer = float(special.logsumexp(theta[sorted(remaining)]))
                    total += weight * sum(float(theta[index]) - normalizer for index in picked)
                remaining -= picked
        return total

    def _bradley_terry(self, theta: NDArray[np.float64]) -> float:
        preferences = self.profile.preferences
        pair_normalizers = np.logaddexp(theta[:, np.newaxis], theta[np.newaxis, :])
        return float(np.sum(preferences * (theta[:, np.newaxis] - pair_normalizers)))


def maximize(objective: Objective, num_items: int) -> NDArray[np.float64]:
    def negate(theta: NDArray[np.float64]) -> float:
        return -objective(theta)

    solution = optimize.minimize(
        negate, np.zeros(num_items), method="BFGS", options={"gtol": 1e-10}
    )
    strengths: NDArray[np.float64] = np.exp(np.asarray(solution.x, dtype=np.float64))
    return strengths / strengths.sum()


@pytest.mark.parametrize("prior_count", [0.5, 2.0])
@pytest.mark.parametrize("missing_items", list(MissingItems))
def test_plackett_luce_maximizes_the_posterior(
    missing_items: MissingItems, prior_count: float
) -> None:
    profile = RankingProfile(RANKINGS, weights=WEIGHTS, missing_items=missing_items)
    result = PlackettLuceAggregator(prior_count=prior_count, tolerance=1e-12).aggregate(profile)
    expected = maximize(Objective(profile, prior_count, is_listwise=True), len(profile.items))
    actual = np.array([result.get_score(item) for item in profile.items])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("prior_count", [0.5, 2.0])
@pytest.mark.parametrize("missing_items", list(MissingItems))
def test_bradley_terry_maximizes_the_posterior(
    missing_items: MissingItems, prior_count: float
) -> None:
    profile = RankingProfile(RANKINGS, weights=WEIGHTS, missing_items=missing_items)
    result = BradleyTerryAggregator(prior_count=prior_count, tolerance=1e-12).aggregate(profile)
    expected = maximize(Objective(profile, prior_count, is_listwise=False), len(profile.items))
    actual = np.array([result.get_score(item) for item in profile.items])
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("aggregator", [BradleyTerryAggregator, PlackettLuceAggregator])
def test_maximum_likelihood_of_a_symmetric_cycle_is_uniform(
    aggregator: type[BradleyTerryAggregator | PlackettLuceAggregator],
) -> None:
    profile = RankingProfile.from_orders([["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]])
    result = aggregator(prior_count=0.0).aggregate(profile)
    np.testing.assert_allclose(result.scores, [1 / 3] * 3)


@pytest.mark.parametrize("aggregator", [BradleyTerryAggregator, PlackettLuceAggregator])
def test_maximum_likelihood_needs_every_item_compared(
    aggregator: type[BradleyTerryAggregator | PlackettLuceAggregator],
) -> None:
    profile = RankingProfile.from_orders([["a", "b"], ["c"]], missing_items=MissingItems.IGNORED)
    with pytest.raises(ValueError, match="prior_count"):
        aggregator(prior_count=0.0).aggregate(profile)


def test_running_out_of_iterations_warns() -> None:
    profile = RankingProfile(RANKINGS, weights=WEIGHTS)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        PlackettLuceAggregator(max_iterations=1).aggregate(profile)


@pytest.mark.parametrize(
    "options",
    [
        {"prior_count": -1.0, "max_iterations": 10, "tolerance": 1e-9},
        {"prior_count": 1.0, "max_iterations": 0, "tolerance": 1e-9},
        {"prior_count": 1.0, "max_iterations": 10, "tolerance": 0.0},
    ],
    ids=["prior_count", "max_iterations", "tolerance"],
)
def test_invalid_options_are_rejected(options: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PlackettLuceAggregator(
            prior_count=options["prior_count"],
            max_iterations=int(options["max_iterations"]),
            tolerance=options["tolerance"],
        )


def test_non_integer_iterations_are_rejected() -> None:
    with pytest.raises(TypeError):
        PlackettLuceAggregator(max_iterations=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
