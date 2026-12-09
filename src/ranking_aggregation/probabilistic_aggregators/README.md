# probabilistic_aggregators

## Overview

Concrete `ProbabilisticAggregator`s, which fit a strength per item to a model in which stronger items win more often. The strengths are comparable on a ratio scale, and a prior keeps them finite with sparse data.

## Components

| Component | Description |
|-----------|-------------|
| [bradley_terry.py](./bradley_terry.py) | `BradleyTerryAggregator`, a model of independent pairwise comparisons. |
| [plackett_luce.py](./plackett_luce.py) | `PlackettLuceAggregator`, a model of whole rankings as successive picks. |

## Examples

```python
from ranking_aggregation import PlackettLuceAggregator

result = PlackettLuceAggregator(prior_count=0.5).aggregate(profile)
print(result.get_score("a") / result.get_score("b"))  # odds that a is picked before b
```
