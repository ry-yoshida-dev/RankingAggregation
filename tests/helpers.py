import itertools

from ranking_aggregation import Ranking, RankingDistance, RankingProfile

MEMPHIS = "Memphis"
NASHVILLE = "Nashville"
CHATTANOOGA = "Chattanooga"
KNOXVILLE = "Knoxville"


def make_tennessee_profile() -> RankingProfile[str]:
    """The capital election in which Nashville is the Condorcet winner."""
    return RankingProfile.from_orders(
        [
            [MEMPHIS, NASHVILLE, CHATTANOOGA, KNOXVILLE],
            [NASHVILLE, CHATTANOOGA, KNOXVILLE, MEMPHIS],
            [CHATTANOOGA, KNOXVILLE, NASHVILLE, MEMPHIS],
            [KNOXVILLE, CHATTANOOGA, NASHVILLE, MEMPHIS],
        ],
        weights=[42, 26, 15, 17],
    )


def make_schulze_profile() -> RankingProfile[str]:
    """The example of the Schulze method article on Wikipedia."""
    votes: list[tuple[int, str]] = [
        (5, "ACBED"),
        (5, "ADECB"),
        (8, "BEDAC"),
        (3, "CABED"),
        (7, "CAEBD"),
        (2, "CBADE"),
        (7, "DCEBA"),
        (8, "EBADC"),
    ]
    return RankingProfile.from_orders(
        [list(order) for _, order in votes], weights=[count for count, _ in votes]
    )


def compute_total_distance(
    profile: RankingProfile[str], ranking: Ranking[str], distance: RankingDistance
) -> float:
    return float(profile.compute_distances(ranking, distance) @ profile.weights)


def compute_minimum_distance(profile: RankingProfile[str], distance: RankingDistance) -> float:
    return min(
        compute_total_distance(profile, Ranking.from_order(order), distance)
        for order in itertools.permutations(profile.items)
    )
