from collections.abc import Callable
from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class StrengthLikelihood:
    """
    Log-likelihood of item log-strengths in a model of choices among items.

    A choice picks an item with probability ``strength[picked] /
    sum(strength[candidates])``, so the log-likelihood of log-strengths theta is
    ``wins @ theta - log_normalizer(theta)``, where the log normalizer sums the
    weighted logs of the candidates' total strengths.

    Attributes
    ----------
    wins : Float64Array
        The weighted number of choices each item won, with shape (n_items,).
    compute_log_normalizer : Callable[[Float64Array], tuple[float, Float64Array]]
        Maps log-strengths to the log normalizer and its gradient, which is the
        expected number of wins of each item.
    """

    wins: Float64Array
    compute_log_normalizer: Callable[[Float64Array], tuple[float, Float64Array]]
