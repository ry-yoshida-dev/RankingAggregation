from collections.abc import Hashable, Sequence
from functools import cached_property

import numpy as np
from array_type import BoolArray, Float64Array
from numpy.typing import ArrayLike, NDArray

from .options import MissingItems
from .ranking import Ranking
from .ranking_distance import RankingDistance


class RankingProfile[T: Hashable]:
    """
    Rankings of a common set of items to aggregate, with a weight per ranking.

    Positions count from 1 at the best place. Tied items share the mean of the
    positions they span, so that every ranking spreads the same total over its
    items. How a ranking's missing items enter depends on `missing_items`.

    Parameters
    ----------
    rankings : Sequence[Ranking[T]]
        The rankings, such as the results of several judges, metrics, or models.
    weights : ArrayLike | None
        The positive weight of each ranking, such as the number of judges who
        submitted it; None weighs every ranking 1.
    missing_items : MissingItems
        What a ranking says about the items it leaves out.
    items : Sequence[T] | None
        The distinct items to aggregate, in the order results list them when
        scores tie; None takes the ranked items in order of first appearance.
        Items that no ranking ranks are allowed only with `MissingItems.BOTTOM`.

    Raises
    ------
    TypeError
        If the weights are not numeric.
    ValueError
        If there are no rankings, the weights do not match them or are not
        positive and finite, the given items repeat or miss a ranked item, or an
        item is ranked nowhere while missing items are ignored.
    """

    def __init__(
        self,
        rankings: Sequence[Ranking[T]],
        weights: ArrayLike | None = None,
        missing_items: MissingItems = MissingItems.BOTTOM,
        items: Sequence[T] | None = None,
    ) -> None:
        if len(rankings) == 0:
            raise ValueError("a profile must have at least one ranking")
        ranked_items: dict[T, None] = dict.fromkeys(
            item for ranking in rankings for item in ranking.items
        )
        resolved_items: tuple[T, ...] = (
            tuple(ranked_items) if items is None else self._validate_items(items, ranked_items)
        )
        if missing_items is MissingItems.IGNORED and len(resolved_items) != len(ranked_items):
            raise ValueError(
                "every item must be ranked at least once when missing items are ignored"
            )
        self._rankings: tuple[Ranking[T], ...] = tuple(rankings)
        self._items: tuple[T, ...] = resolved_items
        self._indices: dict[T, int] = {item: index for index, item in enumerate(resolved_items)}
        self._weights: Float64Array = self._validate_weights(weights, len(rankings))
        self._missing_items: MissingItems = missing_items
        rows: list[tuple[Float64Array, BoolArray]] = [
            self._locate(ranking) for ranking in self._rankings
        ]
        self._positions: Float64Array = np.vstack([positions for positions, _ in rows])
        self._is_ranked: BoolArray = np.vstack([is_ranked for _, is_ranked in rows])
        for array in (self._weights, self._positions, self._is_ranked):
            array.setflags(write=False)

    @staticmethod
    def from_orders[U: Hashable](
        orders: Sequence[Sequence[U]],
        weights: ArrayLike | None = None,
        missing_items: MissingItems = MissingItems.BOTTOM,
        items: Sequence[U] | None = None,
    ) -> "RankingProfile[U]":
        """
        Create a profile of rankings without ties.

        Parameters
        ----------
        orders : Sequence[Sequence[U]]
            The items of each ranking from best to worst.
        weights : ArrayLike | None
            The positive weight of each ranking; None weighs every ranking 1.
        missing_items : MissingItems
            What a ranking says about the items it leaves out.
        items : Sequence[U] | None
            The distinct items to aggregate; None takes the ranked items.

        Returns
        -------
        RankingProfile[U]
            The profile.

        Raises
        ------
        TypeError
            If the weights are not numeric.
        ValueError
            If an order is empty or repeats an item, or as for the constructor.
        """
        return RankingProfile(
            rankings=[Ranking.from_order(order) for order in orders],
            weights=weights,
            missing_items=missing_items,
            items=items,
        )

    @property
    def rankings(self) -> tuple[Ranking[T], ...]:
        """
        Get the rankings.

        Returns
        -------
        tuple[Ranking[T], ...]
            The rankings, in the order of the rows of the position matrix.
        """
        return self._rankings

    @property
    def items(self) -> tuple[T, ...]:
        """
        Get the items.

        Returns
        -------
        tuple[T, ...]
            The items, in the order of the columns of the matrices.
        """
        return self._items

    @property
    def weights(self) -> Float64Array:
        """
        Get the weight of each ranking.

        Returns
        -------
        Float64Array
            The read-only weights with shape (n_rankings,).
        """
        return self._weights

    @property
    def total_weight(self) -> float:
        """
        Get the total weight of the rankings.

        Returns
        -------
        float
            The sum of the weights.
        """
        return float(np.sum(self._weights))

    @property
    def missing_items(self) -> MissingItems:
        """
        Get what a ranking says about the items it leaves out.

        Returns
        -------
        MissingItems
            The treatment of missing items.
        """
        return self._missing_items

    @property
    def positions(self) -> Float64Array:
        """
        Get the position of each item in each ranking.

        Returns
        -------
        Float64Array
            The read-only positions with shape (n_rankings, n_items). Missing items
            share the positions below the ranked ones with `MissingItems.BOTTOM`,
            and are NaN with `MissingItems.IGNORED`.
        """
        return self._positions

    @property
    def is_ranked(self) -> BoolArray:
        """
        Get whether each ranking ranks each item.

        Returns
        -------
        BoolArray
            The read-only mask with shape (n_rankings, n_items).
        """
        return self._is_ranked

    @cached_property
    def preferences(self) -> Float64Array:
        """
        Get the weight of the rankings that prefer one item to another.

        Returns
        -------
        Float64Array
            The read-only square matrix whose entry (i, j) is the total weight of
            the rankings that place item i strictly above item j.
        """
        num_items: int = len(self._items)
        preferences: Float64Array = np.zeros((num_items, num_items), dtype=np.float64)
        # One ranking at a time bounds memory at n_items squared.
        for positions, weight in zip(self._positions, self._weights, strict=True):
            preferences += weight * (positions[:, np.newaxis] < positions[np.newaxis, :])
        preferences.setflags(write=False)
        return preferences

    def compute_distances(self, ranking: Ranking[T], distance: RankingDistance) -> Float64Array:
        """
        Measure how far a ranking, such as an aggregated one, is from each ranking.

        Parameters
        ----------
        ranking : Ranking[T]
            The ranking to measure; its missing items are treated like those of
            the profile's rankings.
        distance : RankingDistance
            The distance between rankings.

        Returns
        -------
        Float64Array
            The distance to each ranking, with shape (n_rankings,). Weighting by
            `weights` and summing gives the total disagreement with the profile.

        Raises
        ------
        ValueError
            If the ranking has an item that the profile does not.
        """
        reference, _ = self._locate(ranking)
        return distance.compute(self._positions, reference)

    def _locate(self, ranking: Ranking[T]) -> tuple[Float64Array, BoolArray]:
        unknown: list[T] = [item for item in ranking.items if item not in self._indices]
        if len(unknown) > 0:
            raise ValueError(f"items {unknown!r} are not among the profile items")
        num_items: int = len(self._items)
        positions: Float64Array = np.full(num_items, np.nan, dtype=np.float64)
        is_ranked: BoolArray = np.zeros(num_items, dtype=np.bool_)
        start: int = 1
        for group in ranking.groups:
            indices: list[int] = [self._indices[item] for item in group]
            positions[indices] = start + (len(group) - 1) / 2
            is_ranked[indices] = True
            start += len(group)
        if self._missing_items is MissingItems.BOTTOM:
            num_missing: int = num_items - (start - 1)
            positions[~is_ranked] = start + (num_missing - 1) / 2
        return positions, is_ranked

    @staticmethod
    def _validate_items(items: Sequence[T], ranked_items: dict[T, None]) -> tuple[T, ...]:
        resolved: tuple[T, ...] = tuple(items)
        distinct: set[T] = set(resolved)
        if len(distinct) != len(resolved):
            raise ValueError("items must not repeat")
        unknown: list[T] = [item for item in ranked_items if item not in distinct]
        if len(unknown) > 0:
            raise ValueError(f"ranked items {unknown!r} are missing from items")
        return resolved

    @staticmethod
    def _validate_weights(weights: ArrayLike | None, num_rankings: int) -> Float64Array:
        if weights is None:
            return np.ones(num_rankings, dtype=np.float64)
        array: NDArray[np.generic] = np.asarray(weights)
        if array.dtype.kind not in "iuf":
            raise TypeError(f"weights must be numeric, got dtype {array.dtype}")
        if array.shape != (num_rankings,):
            raise ValueError(
                f"weights must have shape ({num_rankings},) to match the rankings, got {array.shape}"
            )
        values: Float64Array = array.astype(np.float64)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("weights must be positive and finite")
        return values
