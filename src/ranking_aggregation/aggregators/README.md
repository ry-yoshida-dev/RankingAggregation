# aggregators

## Overview

Methods that combine the rankings of a profile into one consensus ranking, grouped by family. Every aggregator is a frozen dataclass of its options.

## Components

| Component | Description |
|-----------|-------------|
| [aggregator.py](./aggregator.py) | `RankingAggregator`, the abstract aggregator. |
| [positional/](./positional/README.md) | Aggregators of the positions that the rankings give each item. |
| [pairwise/](./pairwise/README.md) | Aggregators of how often the rankings prefer one item to another. |
| [probabilistic/](./probabilistic/README.md) | Estimators of item strengths in a model of the rankings. |
