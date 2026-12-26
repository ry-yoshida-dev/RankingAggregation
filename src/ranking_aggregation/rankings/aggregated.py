from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import Float64Array, Int64Array
from parameter_validator import ParameterValidator

from .ranking import Ranking
from .score_direction import ScoreDirection
from .text_table import TextTable


@dataclass(frozen=True, eq=False)
class AggregatedRanking[T: Hashable]:
    """
    Consensus of several rankings, with the score that each item got.

    Attributes
    ----------
    items : tuple[T, ...]
        The items from best to worst.
    scores : Float64Array
        The read-only score of each item, aligned with items.
    measure : str
        What the scores quantify, such as "Borda points".
    direction : ScoreDirection
        Which end of the scores is better.

    Raises
    ------
    ValueError
        If the items repeat, the scores are not finite and aligned with the items,
        or the items are not sorted from best to worst score.
    """

    items: tuple[T, ...]
    scores: Float64Array
    measure: str
    direction: ScoreDirection

    def __post_init__(self) -> None:
        items: tuple[T, ...] = tuple(self.items)
        scores: Float64Array = np.array(self.scores, dtype=np.float64)
        if len(set(items)) != len(items):
            raise ValueError("items must not repeat")
        if scores.shape != (len(items),):
            raise ValueError(
                f"scores must have shape ({len(items)},) to match the items, got {scores.shape}"
            )
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must be finite")
        if not np.array_equal(self.direction.order(scores), np.arange(len(items))):
            raise ValueError("items must be sorted from best to worst score")
        scores.setflags(write=False)
        object.__setattr__(self, "items", items)
        object.__setattr__(self, "scores", scores)

    @staticmethod
    def from_scores[U: Hashable](
        items: Sequence[U],
        scores: Float64Array,
        measure: str,
        direction: ScoreDirection,
    ) -> "AggregatedRanking[U]":
        """
        Create the result by sorting items by their scores.

        Parameters
        ----------
        items : Sequence[U]
            The distinct items in any order.
        scores : Float64Array
            The score of each item, aligned with items.
        measure : str
            What the scores quantify.
        direction : ScoreDirection
            Which end of the scores is better.

        Returns
        -------
        AggregatedRanking[U]
            The result; equal scores keep the order of items.

        Raises
        ------
        ValueError
            If the items repeat, or the scores are not finite and aligned with them.
        """
        values: Float64Array = np.asarray(scores, dtype=np.float64)
        if values.shape != (len(items),):
            raise ValueError(
                f"scores must have shape ({len(items)},) to match the items, got {values.shape}"
            )
        order: Int64Array = direction.order(values)
        indices: list[int] = order.tolist()
        return AggregatedRanking(
            items=tuple(items[index] for index in indices),
            scores=values[order],
            measure=measure,
            direction=direction,
        )

    def get_score(self, item: T) -> float:
        """
        Get the score of one item.

        Parameters
        ----------
        item : T
            The item.

        Returns
        -------
        float
            The score.

        Raises
        ------
        KeyError
            If the item is unknown.
        """
        if item not in self._indices:
            raise KeyError(item)
        return float(self.scores[self._indices[item]])

    def to_ranking(
        self, relative_tolerance: float = 1e-9, absolute_tolerance: float = 0.0
    ) -> Ranking[T]:
        """
        Convert the result into a ranking in which equal scores tie.

        An item ties with the place above it when its score is within tolerance of
        the first score at that place, so that small differences cannot chain a
        long run of distinct scores into one place.

        Parameters
        ----------
        relative_tolerance : float
            The difference, relative to the larger of the two scores in absolute
            value, below which two scores count as equal, which absorbs
            floating-point error in the aggregation.
        absolute_tolerance : float
            The difference below which two scores count as equal regardless of
            their size. The relative tolerance alone never ties a score of 0 with
            a nonzero one, so set this when scores near 0 carry rounding error.

        Returns
        -------
        Ranking[T]
            The ranking of the items.

        Raises
        ------
        TypeError
            If a tolerance is not a real number.
        ValueError
            If a tolerance is negative or not finite.
        """
        ParameterValidator.require_finite_numbers(
            relative_tolerance=relative_tolerance, absolute_tolerance=absolute_tolerance
        )
        if relative_tolerance < 0 or absolute_tolerance < 0:
            raise ValueError("relative_tolerance and absolute_tolerance must not be negative")
        scores: list[float] = self.scores.tolist()
        groups: list[list[T]] = []
        leader: float = 0.0
        # Each score depends on the place before it, so the places are found in one pass.
        for item, score in zip(self.items, scores, strict=True):
            tolerance: float = max(
                relative_tolerance * max(abs(score), abs(leader)), absolute_tolerance
            )
            if len(groups) == 0 or abs(score - leader) > tolerance:
                groups.append([])
                leader = score
            groups[-1].append(item)
        return Ranking(groups=tuple(tuple(group) for group in groups))

    @cached_property
    def _indices(self) -> dict[T, int]:
        return {item: index for index, item in enumerate(self.items)}

    def format_table(self, limit: int | None = None) -> str:
        """
        Format the result as a plain text table, best item first.

        Parameters
        ----------
        limit : int | None
            The maximum number of items to list; None to list all.

        Returns
        -------
        str
            The table of place, item, and score; tied items share a place.

        Raises
        ------
        TypeError
            If limit is neither None nor an integer.
        ValueError
            If limit is not positive.
        """
        ParameterValidator.require_integers(limit=limit)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than 0 when set")
        places: list[int] = []
        start: int = 1
        for group in self.to_ranking().groups:
            places.extend([start] * len(group))
            start += len(group)
        scores: list[float] = self.scores.tolist()
        rows: tuple[tuple[str, str, str], ...] = tuple(
            (str(place), str(item), f"{score:.6g}")
            for place, item, score in zip(places, self.items, scores, strict=True)
        )
        return TextTable(header=("place", "item", self.measure), rows=rows[:limit]).render()
