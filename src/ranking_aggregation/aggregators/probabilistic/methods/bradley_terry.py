from collections.abc import Hashable
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import special

from ....rankings import RankingProfile
from ...method import AggregationMethod
from ..aggregator import ProbabilisticAggregator
from ..strength_likelihood import StrengthLikelihood


@dataclass(frozen=True)
class BradleyTerryAggregator(ProbabilisticAggregator, method=AggregationMethod.BRADLEY_TERRY):
    """
    Bradley-Terry model: item i beats item j with probability s_i / (s_i + s_j).

    Fits the strengths s to the pairwise preferences of the rankings, treating
    every ordered pair in a ranking as an independent comparison; tied pairs are
    left out. Suits data that is pairwise by nature, and gives strengths whose
    ratios are odds of winning.
    """

    @override
    def _build_likelihood[T: Hashable](self, profile: RankingProfile[T]) -> StrengthLikelihood:
        preferences: Float64Array = profile.preferences
        comparisons: Float64Array = preferences + preferences.T

        def compute_log_normalizer(log_strengths: Float64Array) -> tuple[float, Float64Array]:
            differences: Float64Array = log_strengths[:, np.newaxis] - log_strengths[np.newaxis, :]
            pair_normalizers: Float64Array = np.logaddexp(
                log_strengths[:, np.newaxis], log_strengths[np.newaxis, :]
            )
            # Each unordered pair appears twice in the symmetric comparisons.
            log_normalizer: float = float(np.sum(comparisons * pair_normalizers)) / 2
            expected_wins: Float64Array = np.sum(comparisons * special.expit(differences), axis=1)
            return log_normalizer, expected_wins

        return StrengthLikelihood(
            wins=np.sum(preferences, axis=1), compute_log_normalizer=compute_log_normalizer
        )
