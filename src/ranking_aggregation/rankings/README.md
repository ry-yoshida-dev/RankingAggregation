# rankings

## Overview

Rankings and the data built from them: the rankings to aggregate, the weighted profile that aggregators take, the aggregated result, and the distance between rankings.

## Components

| Component | Description |
|-----------|-------------|
| [ranking.py](./ranking.py) | `Ranking`, an order of items with ties. |
| [score_direction.py](./score_direction.py) | `ScoreDirection`, whether higher or lower scores are better. |
| [missing_items.py](./missing_items.py) | `MissingItems`, whether items a ranking leaves out sit at its bottom or are unknown. |
| [distance.py](./distance.py) | `RankingDistance`, the Kendall tau and Spearman footrule distances. |
| [profile.py](./profile.py) | `RankingProfile`, weighted rankings as position and pairwise preference matrices. |
| [aggregated.py](./aggregated.py) | `AggregatedRanking`, the consensus order and the score of each item. |
| [text_table.py](./text_table.py) | `TextTable`, the plain text rendering of an aggregated ranking. |
