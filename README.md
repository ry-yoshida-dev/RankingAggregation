# RankingAggregation

## Overview

RankingAggregation (`ranking_aggregation`) combines several rankings of the same items, such as the results of judges, metrics, benchmarks, or retrieval systems, into one consensus ranking. Rankings may tie items and may leave items out, and each ranking can carry a weight. Every aggregator returns the consensus order with the score behind it, and the total Kendall tau or Spearman footrule distance to the rankings measures how well a consensus fits.

| Family | Basis | Methods |
| --- | --- | --- |
| [Positional](src/ranking_aggregation/aggregators/positional/methods/README.md) | The positions each ranking gives an item | Borda count, mean rank, median rank, geometric mean rank, reciprocal rank fusion, robust rank aggregation, footrule-optimal aggregation |
| [Pairwise](src/ranking_aggregation/aggregators/pairwise/methods/README.md) | How often the rankings prefer one item to another | Copeland, Schulze, ranked pairs, Kemeny-Young, Markov chain |
| [Probabilistic](src/ranking_aggregation/aggregators/probabilistic/methods/README.md) | Item strengths fitted to a model of the rankings | Bradley-Terry, Plackett-Luce |

## Installation

```bash
uv add git+https://github.com/ry-yoshida-dev/RankingAggregation
```

## Usage

Aggregate weighted rankings:

```python
from ranking_aggregation import KemenyAggregator, RankingProfile

profile = RankingProfile.from_orders(
    [["a", "b", "c", "d"], ["b", "c", "d", "a"], ["c", "d", "b", "a"]],
    weights=[4, 3, 2],
)
result = KemenyAggregator().aggregate(profile)
print(result.items)
print(result.format_table())
```

Rank by scores, with ties and with items that some rankings leave out:

```python
from ranking_aggregation import (
    MissingItems,
    Ranking,
    RankingProfile,
    ReciprocalRankFusionAggregator,
    ScoreDirection,
)

rankings = [
    Ranking.from_scores({"x": 0.91, "y": 0.85, "z": 0.85}),
    Ranking.from_scores({"y": 12.0, "w": 30.0}, ScoreDirection.LOWER_IS_BETTER),
]
profile = RankingProfile(rankings, missing_items=MissingItems.IGNORED)
print(ReciprocalRankFusionAggregator(offset=60).aggregate(profile).to_ranking())
```

Compare how far several consensus rankings are from the rankings:

```python
from ranking_aggregation import (
    BordaAggregator,
    KemenyAggregator,
    RankingDistance,
    RankingProfile,
    SchulzeAggregator,
)

profile = RankingProfile.from_orders(
    [["a", "b", "c", "d"], ["b", "c", "d", "a"], ["c", "d", "b", "a"]],
    weights=[4, 3, 2],
)
for aggregator in (BordaAggregator(), SchulzeAggregator(), KemenyAggregator()):
    consensus = aggregator.aggregate(profile).to_ranking()
    distances = profile.compute_distances(consensus, RankingDistance.KENDALL_TAU)
    print(aggregator, distances @ profile.weights)
```

Build an aggregator for the profile above from a config section, such as one copied from the presets in [config/](src/ranking_aggregation/config/README.md):

```python
from dataclass_initializer import DataclassInitializer
from ranking_aggregation import AggregationMethodConfig

config = DataclassInitializer.build(
    AggregationMethodConfig, {"method": "Schulze", "parameters": {"strength": "margin"}}
)
print(config.build_aggregator().aggregate(profile).items)
```
