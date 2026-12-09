from math import isfinite
from numbers import Real

from .base import BaseAdapter
from .schedulers import ConstantAdapter, PotentialAdapter


def _validate_probability(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a probability in the interval [0, 1], got {value!r}")


def validate_adapter(adapter, name="adapter", check_probabilities=True):
    """Validate a schedule or a constant probability without creating optimizer state.

    With ``check_probabilities=False`` only the adapter type is checked; the
    caller is then responsible for the probability ranges (non-DEAP engines
    report those with backend-specific errors).
    """
    if not isinstance(adapter, BaseAdapter) and (
        not isinstance(adapter, (int, float)) or isinstance(adapter, bool)
    ):
        raise ValueError(
            "adapter should be either a class with inheritance from "
            "schedulers.base.BaseAdapter (for example ConstantAdapter, "
            "ExponentialAdapter, InverseAdapter, or PotentialAdapter) or a real "
            f"number, but got {type(adapter).__name__!r}."
        )

    if not check_probabilities:
        return

    if not isinstance(adapter, BaseAdapter):
        _validate_probability(adapter, name)
        return

    _validate_probability(adapter.initial_value, f"{name}.initial_value")
    _validate_probability(adapter.end_value, f"{name}.end_value")

    rate = adapter.adaptive_rate
    if isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate) or rate < 0:
        raise ValueError(
            f"{name}.adaptive_rate must be a finite number greater than or equal to 0, "
            f"got {rate!r}"
        )
    if isinstance(adapter, PotentialAdapter) and rate > 1:
        # (1 - rate) ** step alternates in sign above 1, so the scheduled
        # probability leaves the interval between initial_value and end_value.
        raise ValueError(
            f"{name}.adaptive_rate must be in the interval [0, 1] for PotentialAdapter, "
            f"got {rate!r}"
        )


def check_adapter(adapter, name="adapter"):
    validate_adapter(adapter, name)
    if isinstance(adapter, BaseAdapter):
        return adapter
    return ConstantAdapter(initial_value=adapter, end_value=adapter, adaptive_rate=0)
