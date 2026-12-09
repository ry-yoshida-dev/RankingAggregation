# ranking_aggregation

## Overview

Rankings, the weighted profile that aggregators take, the aggregated result, and an abstract aggregator per family of methods with its concrete aggregators.

## Components

| Component | Description |
|-----------|-------------|
| [array_types.py](./array_types.py) | Type aliases of the arrays that aggregators compute on. |
| [parameter_validator.py](./parameter_validator.py) | `ParameterValidator`, runtime checks of aggregator options. |
| [text_table.py](./text_table.py) | `TextTable`, plain text rendering of results. |
| [options/](./options/README.md) | Enumerations that profiles, results, and aggregators take as options. |
| [ranking.py](./ranking.py) | `Ranking`, an order of items with ties. |
| [ranking_distance.py](./ranking_distance.py) | `RankingDistance`, the Kendall tau and Spearman footrule distances. |
| [profile.py](./profile.py) | `RankingProfile`, weighted rankings as position and pairwise preference matrices. |
| [aggregated_ranking.py](./aggregated_ranking.py) | `AggregatedRanking`, the consensus order and the score of each item. |
| [aggregator.py](./aggregator.py) | `RankingAggregator`, the abstract aggregator. |
| [positional_aggregator.py](./positional_aggregator.py) | `PositionalAggregator`, the abstract aggregator of positions. |
| [positional_aggregators/](./positional_aggregators/README.md) | Concrete positional aggregators. |
| [pairwise_aggregator.py](./pairwise_aggregator.py) | `PairwiseAggregator`, the abstract aggregator of pairwise preferences. |
| [pairwise_aggregators/](./pairwise_aggregators/README.md) | Concrete pairwise aggregators. |
| [strength_likelihood.py](./strength_likelihood.py) | `StrengthLikelihood`, the log-likelihood of item strengths in a choice model. |
| [probabilistic_aggregator.py](./probabilistic_aggregator.py) | `ProbabilisticAggregator`, the abstract estimator of item strengths. |
| [probabilistic_aggregators/](./probabilistic_aggregators/README.md) | Concrete probabilistic aggregators. |
