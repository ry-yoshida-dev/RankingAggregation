# config

## Overview

YAML presets holding every option of each aggregator at its default, one folder per family in [aggregators/](../aggregators/README.md). Each preset names the method and its parameters and builds through `AggregationMethodConfig`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [positional/](./positional) | `borda`, `mean_rank`, `median_rank`, `geometric_mean_rank`, `reciprocal_rank_fusion`, `robust_rank`, `footrule` |
| [pairwise/](./pairwise) | `copeland`, `schulze`, `ranked_pairs`, `kemeny`, `markov_chain` |
| [probabilistic/](./probabilistic) | `bradley_terry`, `plackett_luce` |

## Examples

```yaml
aggregator:
  method: Schulze
  parameters:
    strength: margin
```

```python
from dataclass_initializer import DataclassInitializer
from ranking_aggregation import AggregationMethodConfig

config = DataclassInitializer.build(AggregationMethodConfig, cfg_dict["aggregator"])
result = config.build_aggregator().aggregate(profile)
```
