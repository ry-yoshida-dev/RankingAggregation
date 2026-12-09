from .copeland import CopelandAggregator
from .kemeny import KemenyAggregator
from .markov_chain import MarkovChainAggregator
from .ranked_pairs import RankedPairsAggregator
from .schulze import SchulzeAggregator

__all__ = [
    "CopelandAggregator",
    "KemenyAggregator",
    "MarkovChainAggregator",
    "RankedPairsAggregator",
    "SchulzeAggregator",
]
