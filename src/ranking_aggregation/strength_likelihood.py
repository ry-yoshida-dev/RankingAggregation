from collections.abc import Callable
from dataclasses import dataclass

from .array_types import FloatArray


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
    wins : FloatArray
        The weighted number of choices each item won, with shape (n_items,).
    compute_log_normalizer : Callable[[FloatArray], tuple[float, FloatArray]]
        Maps log-strengths to the log normalizer and its gradient, which is the
        expected number of wins of each item.
    """

    wins: FloatArray
    compute_log_normalizer: Callable[[FloatArray], tuple[float, FloatArray]]
