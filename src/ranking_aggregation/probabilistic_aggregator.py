import warnings
from abc import abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import optimize
from scipy.optimize import OptimizeResult

from .aggregator import RankingAggregator
from .options import ScoreDirection
from .parameter_validator import ParameterValidator
from .profile import RankingProfile
from .strength_likelihood import StrengthLikelihood


@dataclass(frozen=True)
class ProbabilisticAggregator(RankingAggregator):
    """
    Estimation of item strengths in a model where stronger items win more often.

    The strengths maximize the posterior under a Gamma prior with shape
    ``1 + prior_count`` and rate ``prior_count``, whose mode is a strength of 1.
    The prior acts like `prior_count` extra wins per item. It keeps the
    estimate finite when an item never wins or never loses, and shrinks items
    with little data toward the average. Weights count as numbers of rankings,
    so the prior matters less as they grow. With `prior_count` 0 the estimate is
    the maximum likelihood one, which pushes items that never lose or never win
    to extreme strengths. The posterior is maximized over log-strengths by
    L-BFGS. The scores are the strengths scaled to sum to 1.

    Attributes
    ----------
    prior_count : float
        The strength of the prior, as a number of pseudo-wins per item.
    max_iterations : int
        The most optimizer iterations before giving up.
    tolerance : float
        The relative change of the log posterior, and the largest gradient entry
        relative to the total number of wins, at which the optimizer stops.

    Raises
    ------
    TypeError
        If an option has the wrong type.
    ValueError
        If prior_count is negative, or max_iterations or tolerance is not positive.
    """

    prior_count: float = 1.0
    max_iterations: int = 10_000
    tolerance: float = 1e-10

    measure = "strength"
    direction = ScoreDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(
            prior_count=self.prior_count, tolerance=self.tolerance
        )
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        if self.prior_count < 0:
            raise ValueError("prior_count must not be negative")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0")
        if self.tolerance <= 0:
            raise ValueError("tolerance must be greater than 0")

    @override
    def _score[T: Hashable](self, profile: RankingProfile[T]) -> Float64Array:
        likelihood: StrengthLikelihood = self._build_likelihood(profile)
        initial: Float64Array = np.zeros(len(profile.items), dtype=np.float64)
        expected_wins: Float64Array = likelihood.compute_log_normalizer(initial)[1]
        if self.prior_count == 0 and (np.sum(likelihood.wins) == 0 or np.any(expected_wins == 0)):
            raise ValueError(
                "the maximum likelihood estimate needs a won choice and a comparison of every item; set prior_count > 0"
            )
        # Scaling by the total wins makes the tolerance relative to the amount of data.
        scale: float = float(np.sum(likelihood.wins)) + self.prior_count * initial.size
        observed: Float64Array = likelihood.wins + self.prior_count

        def compute_loss(log_strengths: Float64Array) -> tuple[float, Float64Array]:
            log_normalizer: float
            gradient: Float64Array
            log_normalizer, gradient = likelihood.compute_log_normalizer(log_strengths)
            prior_mass: Float64Array = self.prior_count * np.exp(log_strengths)
            log_posterior: float = (
                float(observed @ log_strengths) - log_normalizer - float(np.sum(prior_mass))
            )
            return -log_posterior / scale, (gradient + prior_mass - observed) / scale

        result: OptimizeResult[object] = optimize.minimize(
            compute_loss,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": self.max_iterations,
                "ftol": self.tolerance,
                "gtol": self.tolerance,
            },
        )
        if not result.success:
            warnings.warn(
                f"{type(self).__name__} did not converge: {result.message}",
                RuntimeWarning,
                stacklevel=3,
            )
        log_strengths: Float64Array = np.asarray(result.x, dtype=np.float64)
        strengths: Float64Array = np.exp(log_strengths - np.max(log_strengths))
        return strengths / np.sum(strengths)

    @abstractmethod
    def _build_likelihood[T: Hashable](self, profile: RankingProfile[T]) -> StrengthLikelihood:
        """
        Build the log-likelihood of log-strengths from a profile.

        Parameters
        ----------
        profile : RankingProfile[T]
            The rankings.

        Returns
        -------
        StrengthLikelihood
            The wins and the log normalizer.
        """
