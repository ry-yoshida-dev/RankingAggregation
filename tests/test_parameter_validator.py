import numpy as np
import pytest

from ranking_aggregation.parameter_validator import ParameterValidator


@pytest.mark.parametrize("value", [1, 1.5, np.int64(60), np.float32(1.0), np.float64(2.0)])
def test_real_numbers_including_numpy_scalars_are_accepted(value: object) -> None:
    ParameterValidator.require_finite_numbers(value=value)


@pytest.mark.parametrize("value", [True, "1", None, 1j])
def test_non_real_values_are_rejected(value: object) -> None:
    with pytest.raises(TypeError):
        ParameterValidator.require_finite_numbers(value=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), np.float64(np.inf)])
def test_non_finite_values_are_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="finite"):
        ParameterValidator.require_finite_numbers(value=value)


@pytest.mark.parametrize("value", [1, np.int64(3)])
def test_integers_including_numpy_scalars_are_accepted(value: object) -> None:
    ParameterValidator.require_integers(value=value)


@pytest.mark.parametrize("value", [True, 1.0, np.float64(1.0)])
def test_non_integers_are_rejected(value: object) -> None:
    with pytest.raises(TypeError):
        ParameterValidator.require_integers(value=value)
