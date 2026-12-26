# probabilistic

## Overview

Aggregators that fit a strength per item to a model in which stronger items win more often.

## Components

| Component | Description |
|-----------|-------------|
| [aggregator.py](./aggregator.py) | `ProbabilisticAggregator`, the abstract estimator of item strengths. |
| [strength_likelihood.py](./strength_likelihood.py) | `StrengthLikelihood`, the log-likelihood of item strengths in a choice model. |
| [methods/](./methods/README.md) | Concrete probabilistic aggregators. |
