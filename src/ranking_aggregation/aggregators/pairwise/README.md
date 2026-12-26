# pairwise

## Overview

Aggregators that score each item from how often the rankings prefer it to each other item, and the options they take.

## Components

| Component | Description |
|-----------|-------------|
| [aggregator.py](./aggregator.py) | `PairwiseAggregator`, the abstract aggregator of pairwise preferences. |
| [defeat_strength.py](./defeat_strength.py) | `DefeatStrength`, winning votes or margins as the strength of a pairwise defeat. |
| [markov_chain_transition.py](./markov_chain_transition.py) | `MarkovChainTransition`, how a random walk moves toward preferred items. |
| [methods/](./methods/README.md) | Concrete pairwise aggregators. |
