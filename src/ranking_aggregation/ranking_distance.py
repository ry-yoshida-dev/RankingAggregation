from enum import Enum

import numpy as np

from .array_types import BoolArray, FloatArray


class RankingDistance(Enum):
    """
    Distance between two rankings of the same items, given as positions.

    Only items that both rankings place count, so that NaN positions drop out.

    Attributes
    ----------
    KENDALL_TAU
        The number of item pairs that the rankings order oppositely, plus half
        the number of pairs that exactly one of them ties. Kemeny aggregation
        minimizes its weighted sum.
    SPEARMAN_FOOTRULE
        The sum of the absolute differences between the positions of each item.
        Footrule aggregation minimizes its weighted sum.
    """

    KENDALL_TAU = "kendall_tau"
    SPEARMAN_FOOTRULE = "spearman_footrule"

    def compute(self, positions: FloatArray, reference: FloatArray) -> FloatArray:
        """
        Compute the distance from each ranking to a reference ranking.

        Parameters
        ----------
        positions : FloatArray
            The positions with shape (n_rankings, n_items); NaN marks an item that
            a ranking does not place.
        reference : FloatArray
            The positions of the reference ranking with shape (n_items,).

        Returns
        -------
        FloatArray
            The distance of each ranking with shape (n_rankings,).

        Raises
        ------
        ValueError
            If the shapes do not match.
        """
        if positions.ndim != 2 or reference.shape != (positions.shape[1],):
            raise ValueError(
                f"positions must have shape (n_rankings, n_items) and reference (n_items,), got {positions.shape} and {reference.shape}"
            )
        match self:
            case RankingDistance.KENDALL_TAU:
                return self._compute_kendall_tau(positions, reference)
            case RankingDistance.SPEARMAN_FOOTRULE:
                return np.nansum(np.abs(positions - reference), axis=1)

    @staticmethod
    def _compute_kendall_tau(positions: FloatArray, reference: FloatArray) -> FloatArray:
        reference_signs: FloatArray = np.sign(reference[:, np.newaxis] - reference[np.newaxis, :])
        distances: FloatArray = np.zeros(positions.shape[0], dtype=np.float64)
        # One ranking at a time bounds memory at n_items squared.
        for index, row in enumerate(positions):
            signs: FloatArray = np.sign(row[:, np.newaxis] - row[np.newaxis, :])
            is_valid: BoolArray = ~np.isnan(signs) & ~np.isnan(reference_signs)
            is_discordant: BoolArray = is_valid & (signs * reference_signs < 0)
            is_half_tied: BoolArray = is_valid & ((signs == 0) != (reference_signs == 0))
            # Each pair appears twice in the symmetric matrices.
            distances[index] = (np.sum(is_discordant) + 0.5 * np.sum(is_half_tied)) / 2
        return distances
