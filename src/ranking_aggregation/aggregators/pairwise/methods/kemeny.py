import warnings
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from parameter_validator import ParameterValidator
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import coo_array

from ....rankings import ScoreDirection
from ...method import AggregationMethod
from ..aggregator import PairwiseAggregator


@dataclass(frozen=True)
class KemenyAggregator(PairwiseAggregator, method=AggregationMethod.KEMENY):
    """
    Kemeny-Young method: the order that disagrees least with the rankings.

    Minimizes the weighted sum of Kendall tau distances to the rankings, which
    makes it the maximum likelihood order under the Mallows model. It is the only
    neutral and consistent rule that ranks a Condorcet winner first (Young and
    Levenglick, 1978). The problem is NP-hard: it is solved exactly as an integer
    program with a variable per item pair and a constraint per item triple, which
    takes seconds for a few dozen items and grows quickly beyond. The scores are
    the numbers of items placed below each item.

    Attributes
    ----------
    time_limit : float | None
        The most seconds the solver may take; None for no limit. When the limit
        stops the solver, the best order found so far is returned with a warning.

    Raises
    ------
    TypeError
        If time_limit is not a real number.
    ValueError
        If time_limit is not positive.
    """

    time_limit: float | None = None

    measure = "items placed below"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        if self.time_limit is not None:
            ParameterValidator.require_finite_numbers(time_limit=self.time_limit)
            if self.time_limit <= 0:
                raise ValueError("time_limit must be greater than 0 when set")

    @override
    def _score_preferences(self, preferences: Float64Array, total_weight: float) -> Float64Array:
        num_items: int = preferences.shape[0]
        if num_items < 2:
            return np.zeros(num_items, dtype=np.float64)
        # One variable per pair i < j, equal to 1 when i is placed above j.
        firsts: Int64Array
        seconds: Int64Array
        firsts, seconds = np.triu_indices(num_items, k=1)
        variables: Int64Array = np.full((num_items, num_items), -1, dtype=np.int64)
        variables[firsts, seconds] = np.arange(firsts.size)
        costs: Float64Array = preferences[seconds, firsts] - preferences[firsts, seconds]
        is_before: BoolArray = self._solve(costs, variables, num_items).astype(np.bool_)
        is_above: BoolArray = np.zeros((num_items, num_items), dtype=np.bool_)
        is_above[firsts, seconds] = is_before
        is_above[seconds, firsts] = ~is_before
        return np.sum(is_above, axis=1).astype(np.float64)

    def _solve(self, costs: Float64Array, variables: Int64Array, num_items: int) -> Float64Array:
        if num_items < 3:
            return (costs < 0).astype(np.float64)
        # Transitivity on every triple i < j < k: 0 <= x_ij + x_jk - x_ik <= 1.
        grid: Int64Array = np.arange(num_items)
        is_triple: BoolArray = (grid[:, None, None] < grid[None, :, None]) & (
            grid[None, :, None] < grid[None, None, :]
        )
        first: Int64Array
        second: Int64Array
        third: Int64Array
        first, second, third = np.nonzero(is_triple)
        num_triples: int = first.size
        rows: Int64Array = np.repeat(np.arange(num_triples), 3)
        columns: Int64Array = np.stack(
            (variables[first, second], variables[second, third], variables[first, third]), axis=1
        ).ravel()
        values: Float64Array = np.tile(np.array([1.0, 1.0, -1.0]), num_triples)
        matrix: coo_array = coo_array((values, (rows, columns)), shape=(num_triples, costs.size))
        result: OptimizeResult[object] = milp(
            costs,
            constraints=LinearConstraint(matrix.tocsr(), 0.0, 1.0),
            integrality=np.ones(costs.size, dtype=np.int64),
            bounds=Bounds(0.0, 1.0),
            options=None if self.time_limit is None else {"time_limit": self.time_limit},
        )
        if result.x is None:
            raise RuntimeError(f"the Kemeny integer program found no order: {result.message}")
        if result.status != 0:
            warnings.warn(
                f"the Kemeny order is not proven optimal: {result.message}",
                RuntimeWarning,
                stacklevel=5,
            )
        return np.round(np.asarray(result.x, dtype=np.float64))
