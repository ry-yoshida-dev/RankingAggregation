# Tests

## Overview

Unit tests for the `ranking_aggregation` package: published election examples, optimality against brute force and independent optimizers, properties that every aggregator shares, and input validation.

## Components

| Component | Description |
| --- | --- |
| [helpers.py](helpers.py) | Example profiles and brute-force distance minimization. |
| [test_ranking.py](test_ranking.py) | Tests for `Ranking`. |
| [test_profile.py](test_profile.py) | Tests for `RankingProfile` and `RankingDistance`. |
| [test_aggregated_ranking.py](test_aggregated_ranking.py) | Tests for `AggregatedRanking`. |
| [test_parameter_validator.py](test_parameter_validator.py) | Tests for `ParameterValidator`. |
| [test_aggregators.py](test_aggregators.py) | Properties that every aggregator shares. |
| [test_positional_aggregators.py](test_positional_aggregators.py) | Tests for `positional_aggregators`. |
| [test_pairwise_aggregators.py](test_pairwise_aggregators.py) | Tests for `pairwise_aggregators`. |
| [test_probabilistic_aggregators.py](test_probabilistic_aggregators.py) | Tests for `probabilistic_aggregators`. |
