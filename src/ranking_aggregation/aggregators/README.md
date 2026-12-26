# aggregators

## Overview

Methods that combine the rankings of a profile into one consensus ranking, grouped by family. Every aggregator is a frozen dataclass of its options.

## Components

| Component | Description |
|-----------|-------------|
| [aggregator.py](./aggregator.py) | `RankingAggregator`, the abstract aggregator, which registers each concrete one under its method. |
| [method.py](./method.py) | `AggregationMethod`, the name of each aggregator in a config section. |
| [method_config.py](./method_config.py) | `AggregationMethodConfig`, a method and its options that build an aggregator. |
| [positional/](./positional/README.md) | Aggregators of the positions that the rankings give each item. |
| [pairwise/](./pairwise/README.md) | Aggregators of how often the rankings prefer one item to another. |
| [probabilistic/](./probabilistic/README.md) | Estimators of item strengths in a model of the rankings. |
