from .base import BaseAdapter
from .schedulers import ConstantAdapter


def validate_adapter(adapter):
    """Validate a schedule or a constant probability without creating optimizer state."""
    if not isinstance(adapter, BaseAdapter) and (
        not isinstance(adapter, (int, float)) or isinstance(adapter, bool)
    ):
        raise ValueError(
            "adapter should be either a class with inheritance from "
            "schedulers.base.BaseAdapter (for example ConstantAdapter, "
            "ExponentialAdapter, InverseAdapter, or PotentialAdapter) or a real "
            f"number, but got {type(adapter).__name__!r}."
        )


def check_adapter(adapter):
    validate_adapter(adapter)
    if isinstance(adapter, BaseAdapter):
        return adapter
    return ConstantAdapter(initial_value=adapter, end_value=adapter, adaptive_rate=0)
