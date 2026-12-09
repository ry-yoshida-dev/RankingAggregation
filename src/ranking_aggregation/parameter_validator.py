import math
from numbers import Integral, Real


class ParameterValidator:
    """
    Runtime checks of aggregator options that their types do not guarantee.
    """

    @staticmethod
    def require_integers(**values: object) -> None:
        """
        Check that values are integers.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not an integer; booleans are rejected.
        """
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer, got {value!r}")

    @staticmethod
    def require_finite_numbers(**values: object) -> None:
        """
        Check that values are finite real numbers.

        Parameters
        ----------
        **values : object
            The values by parameter name.

        Raises
        ------
        TypeError
            If a value is not a real number; booleans are rejected.
        ValueError
            If a value is NaN or infinite.
        """
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value!r}")
