from collections.abc import Hashable
from dataclasses import dataclass
from typing import override

import numpy as np

from ..array_types import BoolArray, FloatArray, IntArray
from ..probabilistic_aggregator import ProbabilisticAggregator
from ..profile import RankingProfile
from ..strength_likelihood import StrengthLikelihood


@dataclass(frozen=True)
class PlackettLuceAggregator(ProbabilisticAggregator):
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
        positions: FloatArray = profile.positions
        num_rankings: int
        num_items: int
        num_rankings, num_items = positions.shape
        places: IntArray = self._compute_places(positions)
        # Stage s of a ranking picks place s among the items at places s and below.
        is_candidate: BoolArray = places >= 0
        is_pick: BoolArray = is_candidate & profile.is_ranked
        num_stages: int = int(np.max(places)) + 1
        ranking_indices: IntArray = np.broadcast_to(
            np.arange(num_rankings)[:, np.newaxis], places.shape
        )
        item_indices: IntArray = np.broadcast_to(np.arange(num_items)[np.newaxis, :], places.shape)
        cells: IntArray = (ranking_indices * num_stages + places)[is_candidate]
        candidate_rankings: IntArray = ranking_indices[is_candidate]
        candidate_places: IntArray = places[is_candidate]
        candidate_items: IntArray = item_indices[is_candidate]
        place_sizes: FloatArray = self._sum_by_stage(
            cells, np.ones(cells.size), num_rankings, num_stages
        )
        num_picked: FloatArray = self._sum_by_stage(
            cells, is_pick[is_candidate].astype(np.float64), num_rankings, num_stages
        )
        num_candidates: FloatArray = np.cumsum(place_sizes[:, ::-1], axis=1)[:, ::-1]
        # A stage whose candidates are all picked, such as the last place, carries no information.
        is_informative: BoolArray = (num_picked > 0) & (num_candidates > num_picked)
        stage_weights: FloatArray = np.where(
            is_informative, profile.weights[:, np.newaxis] * num_picked, 0.0
        )
        win_weights: FloatArray = np.where(
            is_pick & is_informative[ranking_indices, np.maximum(places, 0)],
            profile.weights[:, np.newaxis],
            0.0,
        )

        def compute_log_normalizer(log_strengths: FloatArray) -> tuple[float, FloatArray]:
            # Shifting by the largest log-strength keeps the exponentials finite.
            shift: float = float(np.max(log_strengths))
            strengths: FloatArray = np.exp(log_strengths - shift)
            place_strengths: FloatArray = self._sum_by_stage(
                cells, strengths[candidate_items], num_rankings, num_stages
            )
            candidate_strengths: FloatArray = np.cumsum(place_strengths[:, ::-1], axis=1)[:, ::-1]
            log_candidate_strengths: FloatArray = np.log(
                candidate_strengths, out=np.zeros_like(candidate_strengths), where=is_informative
            )
            log_normalizer: float = float(np.sum(stage_weights * (log_candidate_strengths + shift)))
            stage_terms: FloatArray = np.divide(
                stage_weights,
                candidate_strengths,
                out=np.zeros_like(stage_weights),
                where=is_informative,
            )
            # An item is a candidate at every stage up to its own place.
            cumulative_terms: FloatArray = np.cumsum(stage_terms, axis=1)
            expected_wins: FloatArray = strengths * np.bincount(
                candidate_items,
                weights=cumulative_terms[candidate_rankings, candidate_places],
                minlength=num_items,
            )
            return log_normalizer, expected_wins

        return StrengthLikelihood(
            wins=np.sum(win_weights, axis=0), compute_log_normalizer=compute_log_normalizer
        )

    @staticmethod
    def _compute_places(positions: FloatArray) -> IntArray:
        # The index of each item's place within its ranking, or -1 where it has none.
        is_missing: BoolArray = np.isnan(positions)
        filled: FloatArray = np.where(is_missing, np.inf, positions)
        order: IntArray = np.argsort(filled, axis=1, kind="stable")
        sorted_positions: FloatArray = np.take_along_axis(filled, order, axis=1)
        is_new_place: BoolArray = np.concatenate(
            (
                np.ones((positions.shape[0], 1), dtype=np.bool_),
                sorted_positions[:, 1:] != sorted_positions[:, :-1],
            ),
            axis=1,
        )
        places: IntArray = np.empty(positions.shape, dtype=np.int64)
        np.put_along_axis(places, order, np.cumsum(is_new_place, axis=1) - 1, axis=1)
        return np.where(is_missing, -1, places)

    @staticmethod
    def _sum_by_stage(
        cells: IntArray, values: FloatArray, num_rankings: int, num_stages: int
    ) -> FloatArray:
        return np.bincount(cells, weights=values, minlength=num_rankings * num_stages).reshape(
            num_rankings, num_stages
        )
