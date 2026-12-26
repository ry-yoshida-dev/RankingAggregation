from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array

from .score_direction import ScoreDirection


@dataclass(frozen=True)
class Ranking[T: Hashable]:
    """
    Order of items from best to worst, where several items may share a place.

    Attributes
    ----------
    groups : tuple[tuple[T, ...], ...]
        The places from best to worst, each holding the items tied at it. Any
        sequences are stored as tuples.

    Raises
    ------
    ValueError
        If there are no groups, a group is empty, or an item appears twice.
    """

    groups: tuple[tuple[T, ...], ...]

    def __post_init__(self) -> None:
        groups: tuple[tuple[T, ...], ...] = tuple(tuple(group) for group in self.groups)
        if len(groups) == 0:
            raise ValueError("a ranking must have at least one group")
        if any(len(group) == 0 for group in groups):
            raise ValueError("groups must not be empty")
        items: list[T] = [item for group in groups for item in group]
        if len(set(items)) != len(items):
            raise ValueError("an item must appear in a ranking at most once")
        object.__setattr__(self, "groups", groups)

    @staticmethod
    def from_order[U: Hashable](items: Sequence[U]) -> "Ranking[U]":
        """
        Create a ranking without ties.

        Parameters
        ----------
        items : Sequence[U]
            The distinct items from best to worst.

        Returns
        -------
        Ranking[U]
            The ranking with one item per place.

        Raises
        ------
        ValueError
            If there are no items, or an item appears twice.
        """
        return Ranking(groups=tuple((item,) for item in items))

    @staticmethod
    def from_scores[U: Hashable](
        scores: Mapping[U, float],
        direction: ScoreDirection = ScoreDirection.HIGHER_IS_BETTER,
    ) -> "Ranking[U]":
        """
        Create a ranking by sorting scored items; equal scores tie.

        Parameters
        ----------
        scores : Mapping[U, float]
            The score of each item.
        direction : ScoreDirection
            Which end of the scores is better.

        Returns
        -------
        Ranking[U]
            The ranking of the scored items.

        Raises
        ------
        ValueError
            If there are no scores, or a score is NaN.
        """
        items: list[U] = list(scores)
        values: Float64Array = np.array([scores[item] for item in items], dtype=np.float64)
        if np.any(np.isnan(values)):
            raise ValueError("scores must not be NaN")
        order: Int64Array = direction.order(values)
        groups: list[list[U]] = []
        previous: float | None = None
        indices: list[int] = order.tolist()
        for position in indices:
            value: float = float(values[position])
            if previous is None or value != previous:
                groups.append([])
            groups[-1].append(items[position])
            previous = value
        return Ranking(groups=tuple(tuple(group) for group in groups))

    @property
    def items(self) -> tuple[T, ...]:
        """
        Get the ranked items from best to worst.

        Returns
        -------
        tuple[T, ...]
            The items; tied items keep their order within the group.
        """
        return tuple(item for group in self.groups for item in group)
