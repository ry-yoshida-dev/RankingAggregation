# pairwise_aggregators

## Overview

Concrete `PairwiseAggregator`s, which score each item from how often the rankings prefer it to each other item. They follow pairwise majorities, and differ in how they resolve majority cycles.

## Components

| Component | Description |
|-----------|-------------|
| [copeland.py](./copeland.py) | `CopelandAggregator`, the number of items beaten by majority. |
| [schulze.py](./schulze.py) | `SchulzeAggregator`, majority defeats resolved through the strongest paths. |
| [ranked_pairs.py](./ranked_pairs.py) | `RankedPairsAggregator`, majority defeats locked in strongest first, skipping cycles. |
| [kemeny.py](./kemeny.py) | `KemenyAggregator`, the order with the least total Kendall tau distance, solved exactly. |
| [markov_chain.py](./markov_chain.py) | `MarkovChainAggregator`, the stationary distribution of a random walk toward preferred items. |

## Examples

```python
from ranking_aggregation import DefeatStrength, KemenyAggregator, SchulzeAggregator

print(SchulzeAggregator(strength=DefeatStrength.MARGIN).aggregate(profile).items)
print(KemenyAggregator(time_limit=10.0).aggregate(profile).items)
```
