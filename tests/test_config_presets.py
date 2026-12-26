from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from ranking_aggregation import (
    AggregationMethod,
    AggregationMethodConfig,
    BordaAggregator,
    DefeatStrength,
    KemenyAggregator,
    MarkovChainAggregator,
    MarkovChainTransition,
    RankingAggregator,
    ReciprocalRankFusionAggregator,
    SchulzeAggregator,
)

CONFIG: Traversable = files("ranking_aggregation") / "config"


def build_config(text: str) -> AggregationMethodConfig:
    cfg = OmegaConf.create({"aggregator": OmegaConf.create(text)})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg).build_dataclass(AggregationMethodConfig, "aggregator")


def find_presets() -> dict[str, Traversable]:
    return {
        f"{family.name}/{entry.name.removesuffix('.yaml')}": entry
        for family in CONFIG.iterdir()
        if family.is_dir()
        for entry in family.iterdir()
        if entry.name.endswith(".yaml")
    }


def name_preset(method: AggregationMethod) -> str:
    """Name the preset after the module of the aggregator, such as ``pairwise/kemeny``."""
    module: list[str] = RankingAggregator.type_of(method).__module__.split(".")
    return f"{module[-3]}/{module[-1]}"


@pytest.mark.parametrize("method", list(AggregationMethod), ids=lambda method: method.value)
def test_every_method_has_a_preset_of_its_defaults(method: AggregationMethod) -> None:
    config = build_config(find_presets()[name_preset(method)].read_text())
    assert config.method is method
    assert config == AggregationMethodConfig(method)
    assert config.build_aggregator() == RankingAggregator.type_of(method)()


@pytest.mark.parametrize("name", sorted(find_presets()))
def test_every_preset_builds_the_aggregator_of_its_folder(name: str) -> None:
    config = build_config(find_presets()[name].read_text())
    assert name == name_preset(config.method)


def test_builds_the_named_aggregator_with_its_parameters() -> None:
    config = build_config("{method: Schulze, parameters: {strength: margin}}")
    assert config.build_aggregator() == SchulzeAggregator(strength=DefeatStrength.MARGIN)


def test_missing_parameters_take_defaults() -> None:
    assert build_config("{method: Borda}").build_aggregator() == BordaAggregator()


def test_builds_through_dataclass_initializer() -> None:
    config = DataclassInitializer.build(
        AggregationMethodConfig,
        {"method": "MarkovChain", "parameters": {"transition": "rank_centrality"}},
    )
    assert config.build_aggregator() == MarkovChainAggregator(
        transition=MarkovChainTransition.RANK_CENTRALITY
    )


def test_optional_parameters_accept_a_value() -> None:
    config = build_config("{method: Kemeny, parameters: {time_limit: 10.0}}")
    assert config.build_aggregator() == KemenyAggregator(time_limit=10.0)


def test_invalid_parameters_raise_on_construction() -> None:
    with pytest.raises(ValueError, match="offset"):
        AggregationMethodConfig(AggregationMethod.RECIPROCAL_RANK_FUSION, {"offset": -1.0})
    with pytest.raises(ValueError):
        AggregationMethodConfig(AggregationMethod.BORDA, {"offset": 60.0})


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError):
        build_config("{method: Dowdall}")


def test_equality_compares_built_aggregators() -> None:
    default = AggregationMethodConfig(AggregationMethod.RECIPROCAL_RANK_FUSION)
    assert default == AggregationMethodConfig(
        AggregationMethod.RECIPROCAL_RANK_FUSION, {"offset": 60.0}
    )
    assert default != AggregationMethodConfig(
        AggregationMethod.RECIPROCAL_RANK_FUSION, {"offset": 0.0}
    )
    assert default.build_aggregator() == ReciprocalRankFusionAggregator()


def test_a_method_registers_only_one_aggregator() -> None:
    with pytest.raises(TypeError, match="Borda"):

        @dataclass(frozen=True)
        class DuplicateAggregator(BordaAggregator, method=AggregationMethod.BORDA):
            pass
