# positional_aggregators

## Overview

Concrete `PositionalAggregator`s, which score each item from the positions that the rankings give it. They are fast, but an item that a majority prefers to every other item can still lose.

## Components

| Component | Description |
|-----------|-------------|
| [borda.py](./borda.py) | `BordaAggregator`, the sum of the number of items placed below an item. |
| [mean_rank.py](./mean_rank.py) | `MeanRankAggregator`, the mean position, as when summarizing benchmarks. |
| [median_rank.py](./median_rank.py) | `MedianRankAggregator`, the median position, robust to outlying rankings. |
| [geometric_mean_rank.py](./geometric_mean_rank.py) | `GeometricMeanRankAggregator`, the geometric mean position, which favors top placements. |
| [reciprocal_rank_fusion.py](./reciprocal_rank_fusion.py) | `ReciprocalRankFusionAggregator`, the sum of reciprocal positions, standard for search results. |
| [robust_rank.py](./robust_rank.py) | `RobustRankAggregator`, how unlikely the positions are under random rankings, for noisy lists. |
| [footrule.py](./footrule.py) | `FootruleAggregator`, the order with the least total position change, by linear assignment. |

## Examples

```python
from ranking_aggregation import MissingItems, RankingProfile, RobustRankAggregator

profile = RankingProfile.from_orders(gene_lists, missing_items=MissingItems.BOTTOM)
print(RobustRankAggregator().aggregate(profile).format_table(limit=20))
```
