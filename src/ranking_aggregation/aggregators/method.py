from enum import Enum


class AggregationMethod(Enum):
    """
    Ranking aggregation method, written by value in a config section.

    Attributes
    ----------
    BORDA
        Borda count.
    MEAN_RANK
        Weighted mean position.
    MEDIAN_RANK
        Weighted median position.
    GEOMETRIC_MEAN_RANK
        Weighted geometric mean position.
    RECIPROCAL_RANK_FUSION
        Reciprocal rank fusion.
    ROBUST_RANK
        Robust rank aggregation.
    FOOTRULE
        Footrule-optimal aggregation.
    COPELAND
        Copeland's method.
    SCHULZE
        Schulze's method.
    RANKED_PAIRS
        Ranked pairs.
    KEMENY
        Kemeny-Young method.
    MARKOV_CHAIN
        Markov chain aggregation.
    BRADLEY_TERRY
        Bradley-Terry model.
    PLACKETT_LUCE
        Plackett-Luce model.
    """

    BORDA = "Borda"
    MEAN_RANK = "MeanRank"
    MEDIAN_RANK = "MedianRank"
    GEOMETRIC_MEAN_RANK = "GeometricMeanRank"
    RECIPROCAL_RANK_FUSION = "ReciprocalRankFusion"
    ROBUST_RANK = "RobustRank"
    FOOTRULE = "Footrule"
    COPELAND = "Copeland"
    SCHULZE = "Schulze"
    RANKED_PAIRS = "RankedPairs"
    KEMENY = "Kemeny"
    MARKOV_CHAIN = "MarkovChain"
    BRADLEY_TERRY = "BradleyTerry"
    PLACKETT_LUCE = "PlackettLuce"
