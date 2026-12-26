from collections.abc import Hashable
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ....rankings import RankingProfile
from ...method import AggregationMethod
from ..aggregator import ProbabilisticAggregator
from ..strength_likelihood import StrengthLikelihood


@dataclass(frozen=True)
class PlackettLuceAggregator(ProbabilisticAggregator, method=AggregationMethod.PLACKETT_LUCE):
    """
    Plackett-Luce model: a ranking picks items best first, in proportion to strength.

    Each pick chooses among the items not yet picked. Fits the strengths s to
    whole rankings, so that it uses the order of every ranking rather than its
    pairs one at a time. With `MissingItems.BOTTOM` a
    ranking's picks are among all items, and the missing ones are never picked;
    with `MissingItems.IGNORED` they are among the ranked items only. Items tied
    at a place are each picked from the same remaining items, which is Breslow's
    approximation for ties.
    """

    @override
    def _build_likelihood[T: Hashable](self, profile: RankingProfile[T]) -> StrengthLikelihood:
        positions: Float64Array = profile.positions
        num_rankings: int
        num_items: int
        num_rankings, num_items = positions.shape
        places: Int64Array = self._compute_places(positions)
        # Stage s of a ranking picks place s among the items at places s and below.
        is_candidate: BoolArray = places >= 0
        is_pick: BoolArray = is_candidate & profile.is_ranked
        num_stages: int = int(np.max(places)) + 1
        ranking_indices: Int64Array = np.broadcast_to(
            np.arange(num_rankings)[:, np.newaxis], places.shape
        )
        item_indices: Int64Array = np.broadcast_to(
            np.arange(num_items)[np.newaxis, :], places.shape
        )
        cells: Int64Array = (ranking_indices * num_stages + places)[is_candidate]
        candidate_rankings: Int64Array = ranking_indices[is_candidate]
        candidate_places: Int64Array = places[is_candidate]
        candidate_items: Int64Array = item_indices[is_candidate]
        place_sizes: Float64Array = self._sum_by_stage(
            cells, np.ones(cells.size), num_rankings, num_stages
        )
        num_picked: Float64Array = self._sum_by_stage(
            cells, is_pick[is_candidate].astype(np.float64), num_rankings, num_stages
        )
        num_candidates: Float64Array = np.cumsum(place_sizes[:, ::-1], axis=1)[:, ::-1]
        # A stage whose candidates are all picked, such as the last place, carries no information.
        is_informative: BoolArray = (num_picked > 0) & (num_candidates > num_picked)
        stage_weights: Float64Array = np.where(
            is_informative, profile.weights[:, np.newaxis] * num_picked, 0.0
        )
        win_weights: Float64Array = np.where(
            is_pick & is_informative[ranking_indices, np.maximum(places, 0)],
            profile.weights[:, np.newaxis],
            0.0,
        )

        def compute_log_normalizer(log_strengths: Float64Array) -> tuple[float, Float64Array]:
            # Shifting by the largest log-strength keeps the exponentials finite.
            shift: float = float(np.max(log_strengths))
            strengths: Float64Array = np.exp(log_strengths - shift)
            place_strengths: Float64Array = self._sum_by_stage(
                cells, strengths[candidate_items], num_rankings, num_stages
            )
            candidate_strengths: Float64Array = np.cumsum(place_strengths[:, ::-1], axis=1)[:, ::-1]
            log_candidate_strengths: Float64Array = np.log(
                candidate_strengths, out=np.zeros_like(candidate_strengths), where=is_informative
            )
            log_normalizer: float = float(np.sum(stage_weights * (log_candidate_strengths + shift)))
            stage_terms: Float64Array = np.divide(
                stage_weights,
                candidate_strengths,
                out=np.zeros_like(stage_weights),
                where=is_informative,
            )
            # An item is a candidate at every stage up to its own place.
            cumulative_terms: Float64Array = np.cumsum(stage_terms, axis=1)
            expected_wins: Float64Array = strengths * np.bincount(
                candidate_items,
                weights=cumulative_terms[candidate_rankings, candidate_places],
                minlength=num_items,
            )
            return log_normalizer, expected_wins

        return StrengthLikelihood(
            wins=np.sum(win_weights, axis=0), compute_log_normalizer=compute_log_normalizer
        )

    @staticmethod
    def _compute_places(positions: Float64Array) -> Int64Array:
        # The index of each item's place within its ranking, or -1 where it has none.
        is_missing: BoolArray = np.isnan(positions)
        filled: Float64Array = np.where(is_missing, np.inf, positions)
        order: Int64Array = np.argsort(filled, axis=1, kind="stable")
        sorted_positions: Float64Array = np.take_along_axis(filled, order, axis=1)
        is_new_place: BoolArray = np.concatenate(
            (
                np.ones((positions.shape[0], 1), dtype=np.bool_),
                sorted_positions[:, 1:] != sorted_positions[:, :-1],
            ),
            axis=1,
        )
        places: Int64Array = np.empty(positions.shape, dtype=np.int64)
        np.put_along_axis(places, order, np.cumsum(is_new_place, axis=1) - 1, axis=1)
        return np.where(is_missing, -1, places)

    @staticmethod
    def _sum_by_stage(
        cells: Int64Array, values: Float64Array, num_rankings: int, num_stages: int
    ) -> Float64Array:
        return np.bincount(cells, weights=values, minlength=num_rankings * num_stages).reshape(
            num_rankings, num_stages
        )
