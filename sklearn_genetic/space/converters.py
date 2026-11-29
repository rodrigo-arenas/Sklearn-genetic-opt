from collections.abc import Mapping

import numpy as np

from .base import BaseDimension
from .space import Categorical, Continuous, Integer


def from_sklearn_space(param_distributions):
    """Convert sklearn/scipy-style parameter distributions to genetic search spaces.

    Parameters
    ----------
    param_distributions : dict
        Dictionary using the style accepted by ``RandomizedSearchCV``:
        list-like values for categorical choices and scipy frozen distributions
        for sampled numeric values.

    Returns
    -------
    dict
        Dictionary whose values are ``Integer``, ``Continuous``, or ``Categorical``
        dimensions.
    """
    if not isinstance(param_distributions, Mapping) or not param_distributions:
        raise ValueError("param_distributions must be a non-empty mapping")

    return {
        parameter: _convert_dimension(parameter, distribution)
        for parameter, distribution in param_distributions.items()
    }


def _convert_dimension(parameter, distribution):
    if isinstance(distribution, BaseDimension):
        return distribution

    if _is_list_like(distribution):
        choices = list(distribution)
        if len(choices) == 0:
            raise ValueError(f"{parameter} has no categorical choices")
        return Categorical(choices)

    scipy_dimension = _convert_scipy_distribution(parameter, distribution)
    if scipy_dimension is not None:
        return scipy_dimension

    raise ValueError(
        f"{parameter} must be a list-like value, scipy frozen distribution, "
        "or sklearn_genetic space dimension"
    )


def _is_list_like(value):
    return isinstance(value, (list, tuple, set, range, np.ndarray))


def _convert_scipy_distribution(parameter, distribution):
    scipy_dist = getattr(distribution, "dist", None)
    if scipy_dist is None:
        return None

    name = getattr(scipy_dist, "name", None)
    args = getattr(distribution, "args", ())
    kwds = getattr(distribution, "kwds", {})

    if name == "randint":
        low, high = _bounds_from_args(parameter, args, kwds, ("low", "high"))
        loc = kwds.get("loc", args[2] if len(args) > 2 else 0)
        if not np.isfinite(loc) or loc != int(loc):
            raise ValueError(f"{parameter} needs an integer loc to convert scipy.stats.randint")
        return Integer(int(low) + int(loc), int(high) - 1 + int(loc))

    if name == "uniform":
        loc = kwds.get("loc", args[0] if len(args) >= 1 else 0)
        scale = kwds.get("scale", args[1] if len(args) >= 2 else 1)
        return Continuous(float(loc), float(loc) + float(scale))

    if name in {"loguniform", "reciprocal"}:
        lower, upper = _bounds_from_args(parameter, args, kwds, ("a", "b"))
        loc = kwds.get("loc", args[2] if len(args) > 2 else 0)
        if loc != 0:
            raise ValueError(
                f"{parameter} uses scipy.stats.{name} with nonzero loc. "
                "A shifted log-uniform distribution cannot be represented by a native "
                "log-uniform dimension. Supply explicit candidate values instead."
            )
        scale = float(kwds.get("scale", args[3] if len(args) > 3 else 1))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{parameter} needs a finite positive scale for scipy.stats.{name}")
        return Continuous(float(lower) * scale, float(upper) * scale, distribution="log-uniform")

    raise ValueError(
        f"{parameter} uses scipy.stats.{name}, which cannot be converted automatically. "
        "Supported scipy distributions are randint, uniform, loguniform, and reciprocal. "
        "For other distributions, define the search space manually: use "
        "Continuous(lower, upper) or Integer(lower, upper) for numeric ranges, or a "
        "plain list / Categorical([...]) for a small set of choices."
    )


def _bounds_from_args(parameter, args, kwds, names):
    if any(index >= len(args) and name not in kwds for index, name in enumerate(names)):
        raise ValueError(f"{parameter} distribution must define {names[0]} and {names[1]} bounds")
    return tuple(kwds[name] if name in kwds else args[index] for index, name in enumerate(names))
