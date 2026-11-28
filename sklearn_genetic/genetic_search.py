from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from functools import wraps
import inspect
from itertools import chain
from math import isnan
from numbers import Integral
import random
import time
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse
from sklearn import get_config
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GridSearchCV,
    GroupKFold,
    KFold,
    TunedThresholdClassifierCV,
    ParameterGrid,
    PredefinedSplit,
    RandomizedSearchCV,
    StratifiedKFold,
    check_cv,
    cross_validate,
)
from sklearn.base import is_classifier, BaseEstimator, MetaEstimatorMixin
from sklearn.multiclass import OneVsRestClassifier, OutputCodeClassifier
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    from sklearn.base import is_outlier_detector
except ImportError:
    # Fallback for older sklearn versions
    def is_outlier_detector(estimator):
        return hasattr(estimator, "fit_predict") and hasattr(estimator, "decision_function")


try:
    from sklearn.utils.validation import _check_feature_names
except ImportError:

    def _check_feature_names(estimator, X, *, reset):
        estimator._check_feature_names(X, reset=reset)


def _safe_estimator_check(check, estimator):
    try:
        return check(estimator)
    except AttributeError:
        return False


def _is_classifier(estimator):
    return _safe_estimator_check(is_classifier, estimator)


def _check_estimator_instance(estimator):
    if isinstance(estimator, type) or not callable(getattr(estimator, "fit", None)):
        raise ValueError("Expected an estimator instance with a callable fit method.")


def _is_outlier_detector(estimator):
    return _safe_estimator_check(is_outlier_detector, estimator)


_CONTINUOUS_OUTLIER_RESPONSES = ("score_samples", "decision_function")


def _outlier_response(estimator):
    for name in (*_CONTINUOUS_OUTLIER_RESPONSES, "predict"):
        response = getattr(estimator, name, None)
        if callable(response):
            return name, response
    raise ValueError(
        f"Default outlier scoring requires {type(estimator).__name__} to expose "
        "score_samples, decision_function, or predict for unseen data. "
        "For LocalOutlierFactor, set novelty=True. You can also supply a "
        "scoring callable that evaluates the fitted detector."
    )


def _default_outlier_scorer(estimator, X, y=None, sample_weight=None):
    name, response = _outlier_response(estimator)
    scores = response(X)
    if name == "predict":
        scores = np.asarray(scores) == 1
    return np.mean(scores) if sample_weight is None else np.average(scores, weights=sample_weight)


from sklearn.feature_selection import SelectorMixin
from sklearn.utils import _safe_indexing, check_array, check_X_y, check_random_state
from sklearn.utils.multiclass import is_multilabel
from sklearn.utils._set_output import _get_output_config
from sklearn.utils.metadata_routing import (
    MetadataRequest,
    MetadataRouter,
    MethodMapping,
    WARN,
    _raise_for_params,
    _routing_enabled,
    get_routing_for_object,
    process_routing,
)
from sklearn.utils.metaestimators import _safe_split, available_if
from sklearn.utils.validation import (
    _check_y,
    _check_method_params,
    _check_sample_weight,
    _num_samples,
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
)
from sklearn.metrics import check_scoring
from sklearn.exceptions import FitFailedWarning, NotFittedError, UnsetMetadataPassedError
from sklearn.metrics._scorer import _MultimetricScorer, _check_multimetric_scoring
from sklearn.model_selection._search import BaseSearchCV

# Access the implementations without enabling experimental APIs for the caller.
from sklearn.model_selection._search_successive_halving import (
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
)

try:
    from sklearn.model_selection._search import _search_estimator_has
except ImportError:  # scikit-learn 1.5
    from sklearn.model_selection._search import _estimator_has as _search_estimator_has

try:
    from sklearn.utils import InputTags, _tags, get_tags
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn 1.5
    from sklearn.utils._tags import _safe_tags

    validate_data = None
    _FINITE_CHECK = "force_all_finite"
else:
    _FINITE_CHECK = "ensure_all_finite"

from .parameters import Criteria
from .space import Categorical, Continuous, Integer, Space
from ._base import (
    GeneticEstimatorMixin,
    _RuntimeAttribute,
    _with_sklearn_fit_callbacks,
    generation_history,
    reset_adapters as _reset_adapters,
)
from .backends import _validate_search_counts
from .callbacks.validations import check_callback
from .utils.cv_scores import (
    create_gasearch_cv_results_,
    create_feature_selection_cv_results_,
)
from .utils._score_statistics import score_mean
from .evaluation import (
    candidate_parameters,
    candidate_records,
    create_fit_stats as _create_fit_stats,
    evaluate_population as _evaluate_population_batch,
    parameter_record_conflicts,
    preserve_candidate_parameters,
    record_candidate,
    record_fit_stats as _record_fit_stats,
    validate_error_score as _validate_error_score,
    validate_parallel_backend as _validate_parallel_backend,
)
from .population import (
    initialize_feature_population,
    initialize_search_population,
    validate_population_initializer as _validate_population_initializer,
)
from .optimizer_control import (
    mutable_dimensions,
    validate_optimizer_control as _validate_optimizer_control,
)

from .config import EvolutionConfig, OptimizationConfig, PopulationConfig, RuntimeConfig

# The override receives scikit-learn's output wrapper as well. Delegate to
# the inherited implementation underneath that wrapper to apply it once.
_SELECTOR_TRANSFORM = getattr(SelectorMixin.transform, "__wrapped__", SelectorMixin.transform)
_CSC_TRANSFORM_MIN_ENTRIES = 16_384
_FEATURE_ENSEMBLES = (VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor)
_RANDOMIZED_SEARCHES = (RandomizedSearchCV, HalvingRandomSearchCV)


def _feature_input_tags(estimator):
    # scikit-learn 1.6 can also read the legacy tag protocol. Newer versions
    # require modern tags for inspection even when Pipeline can fit the step.
    if hasattr(estimator, "__sklearn_tags__") or hasattr(_tags, "_safe_tags"):
        return get_tags(estimator).input_tags
    return InputTags()


def _allows_nan(estimator):
    if validate_data is None:
        return _safe_tags(estimator, key="allow_nan")
    return _feature_input_tags(estimator).allow_nan


def _pipeline_layout_requires_target(steps, grid):
    if not _has_named_steps(steps):
        return False
    for name, step in steps:
        choices = _feature_choices(grid, name, step)
        if choices is not None:
            nested = _component_grid(grid, name)
            if all(_requires_target(choice, nested) for choice in choices):
                return True
    return False


def _requires_target(estimator, grid=None):
    # Standard pipelines pass y to every active step. Check each candidate
    # layout before rejecting an unlabeled fit. Subclasses own their tags.
    if _native_feature_type(estimator) is Pipeline:
        grid = {} if grid is None else grid
        layouts = _feature_choices(grid, "steps", estimator.steps)
        return layouts is not None and all(
            _pipeline_layout_requires_target(steps, grid) for steps in layouts
        )
    if estimator is None or isinstance(estimator, str):
        return False
    if validate_data is None:
        return _safe_tags(estimator, key="requires_y")
    return hasattr(estimator, "__sklearn_tags__") and get_tags(estimator).target_tags.required


def _check_required_target(estimator, y, grid=None):
    if y is None and _requires_target(estimator, grid):
        raise ValueError(
            f"{type(estimator).__name__} requires y to be passed, but the target y is None."
        )


def _feature_target_estimator(estimator):
    # Standard pipelines forward y to the final estimator. Older versions
    # omit some or all of its target shape tags on the pipeline itself.
    last = _feature_pipeline_step(estimator, last=True)
    return estimator if last is None else last


def _set_search_target_tags(search, tags, grid=None):
    final = _feature_target_estimator(search.estimator)
    if validate_data is None:
        target = _safe_tags(final)
        for name in ("multioutput", "multioutput_only", "requires_positive_y"):
            tags[name] = target[name]
        tags["requires_y"] = _requires_target(search.estimator, grid)
        if search.refit or getattr(search, "_estimator_type", None) == "classifier":
            tags["multilabel"] = target["multilabel"]
    else:
        if hasattr(final, "__sklearn_tags__"):
            tags.target_tags = copy(get_tags(final).target_tags)
        tags.target_tags.required = _requires_target(search.estimator, grid)
    return tags


class _SparseTargetRows:
    """An indexable target for cross_validate that yields sparse rows for each fold."""

    def __init__(self, y):
        self.rows = y
        self.shape = y.shape

    def __getitem__(self, index):
        return self.rows[index]


def _feature_target_format(estimator, y):
    estimator = _feature_target_estimator(estimator)
    if type(estimator) in _FEATURE_SEARCHES:
        # Each inner candidate and scorer receives its fold of the original target matrix.
        return True, True
    if type(estimator) is BaggingRegressor:
        # Bagging flattens a single target column but forwards multiple columns to each regressor.
        return True, False
    if type(estimator) is StackingClassifier and not issparse(y) and is_multilabel(y):
        # The stack encodes each label separately before it fits the base and final classifiers.
        return True, False
    if type(estimator) is TransformedTargetRegressor:
        # The target transformer can reduce the output count. The wrapper
        # restores the original rank, even for a single-column target.
        return True, True
    if validate_data is None:
        tags = _safe_tags(estimator)
        family = getattr(estimator, "_estimator_type", None)
        matrix_required = tags["multioutput_only"]
        accepts_matrix = matrix_required or tags["multioutput"] or tags["multilabel"]
    else:
        tags = get_tags(estimator)
        family = tags.estimator_type
        target = tags.target_tags
        matrix_required = not target.single_output or target.two_d_labels
        multilabel = tags.classifier_tags is not None and tags.classifier_tags.multi_label
        accepts_matrix = matrix_required or target.multi_output or multilabel
    if family not in ("classifier", "regressor", "outlier_detector"):
        # A transformer or clusterer may ignore y while a CV scorer uses all
        # its outputs. Pass column vectors and matrices through to both.
        return True, True
    return accepts_matrix, matrix_required


def _is_feature_identity(step):
    return (
        type(step) is FunctionTransformer
        and step.func is None
        and isinstance(step.validate, (bool, np.bool_))
        and not step.validate
    )


def _has_named_steps(steps):
    return isinstance(steps, (tuple, list)) and all(
        isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], str)
        for entry in steps
    )


def _raw_estimator_parameter(estimator):
    if type(estimator) is TransformedTargetRegressor:
        return "regressor"
    if type(estimator) in (
        BaggingClassifier,
        BaggingRegressor,
        CalibratedClassifierCV,
        FixedThresholdClassifier,
        MultiOutputClassifier,
        MultiOutputRegressor,
        OneVsRestClassifier,
        OutputCodeClassifier,
        TunedThresholdClassifierCV,
    ):
        return "estimator"
    return None


def _feature_pipeline_step(estimator, *, last=False):
    """Find the raw feature consumer or the estimator that handles the target."""
    if not last:
        parameter = _raw_estimator_parameter(estimator)
        if parameter is not None and (base := getattr(estimator, parameter)) is not None:
            return _feature_pipeline_step(base)
    if _native_feature_type(estimator) is not Pipeline or not _has_named_steps(estimator.steps):
        return estimator
    steps = reversed(estimator.steps) if last else estimator.steps
    identity = None
    for _, step in steps:
        if step is None or isinstance(step, str):
            continue
        active = _feature_pipeline_step(step, last=last)
        if active is not None:
            if last or not _is_feature_identity(active):
                return active
            identity = active
    return identity


def _ensemble_members(estimator):
    # An unfitted ensemble can be inspected or cloned before set_params supplies
    # its learners. Let sklearn report an invalid configuration during fit.
    if not isinstance(estimator.estimators, list) or not _has_named_steps(estimator.estimators):
        return []
    active = []
    for _, member in estimator.estimators:
        if isinstance(member, str) and member == "drop":
            continue
        if not hasattr(member, "fit"):
            return []
        active.append(member)
    return active


def _check_feature_selection_input(estimator):
    first = _feature_pipeline_step(estimator)
    if first is None:
        return
    if type(first) in _FEATURE_ENSEMBLES:
        for member in _ensemble_members(first):
            _check_feature_selection_input(member)
        return
    if validate_data is None:
        pairwise = _safe_tags(first, key="pairwise")
    else:
        pairwise = _feature_input_tags(first).pairwise
    if pairwise:
        raise ValueError(
            "GAFeatureSelectionCV requires original feature columns. "
            f"{type(first).__name__} expects a precomputed pairwise matrix "
            "whose columns represent samples."
        )


def _feature_choices(grid, name, default):
    values = grid.get(name, (default,))
    if isinstance(values, Categorical):
        return values.choices
    if isinstance(values, (tuple, list)) or (isinstance(values, np.ndarray) and values.ndim == 1):
        return values
    # An arbitrary distribution belongs to RandomizedSearchCV. Never draw it to inspect tags.
    return None


def _function_transformer_options(step, grid):
    """Return whether a configured step can be an identity or a validating/custom transform."""
    funcs = _feature_choices(grid, "func", step.func)
    checks = _feature_choices(grid, "validate", step.validate)
    if funcs is None or checks is None:
        return None
    identity = any(func is None for func in funcs) and any(
        isinstance(flag, (bool, np.bool_)) and not flag for flag in checks
    )
    other = any(func is not None for func in funcs) or any(
        isinstance(flag, (bool, np.bool_)) and flag for flag in checks
    )
    return identity, other


def _component_grid(grid, name):
    prefix = name + "__"
    return {key[len(prefix) :]: value for key, value in grid.items() if key.startswith(prefix)}


def _component_support(name, default, grid, supports, *, allow_drop=False, default_model=None):
    choices = _feature_choices(grid, name, default)
    if choices is None:
        return True
    nested = _component_grid(grid, name)
    for choice in choices:
        if choice is None and default_model is not None:
            choice = default_model()
        if isinstance(choice, str) and choice == "drop":
            if allow_drop:
                return True
        elif choice is not None and _candidate_feature_support(choice, nested, supports):
            return True
    return False


def _ensemble_candidate_support(estimator, grid, supports):
    layouts = _feature_choices(grid, "estimators", estimator.estimators)
    if layouts is None:
        return True
    if type(estimator) in (StackingClassifier, StackingRegressor):
        flags = _feature_choices(grid, "passthrough", estimator.passthrough)
        could_pass = flags is None or any(isinstance(v, (bool, np.bool_)) and v for v in flags)
        if could_pass and supports is _concatenates_stack_predictions:
            return True
        if (
            could_pass
            and supports is not _feature_step_allows_nan
            and _component_support("final_estimator", estimator.final_estimator, grid, supports)
        ):
            return True
    require_all = supports is _feature_step_allows_nan
    for members in layouts:
        if not _has_named_steps(members) or not members:
            continue
        capabilities = (
            _component_support(name, member, grid, supports, allow_drop=require_all)
            for name, member in members
        )
        if (all if require_all else any)(capabilities):
            return True
    return False


def _pipeline_candidate_support(estimator, grid, supports):
    """Return whether an input consumer supports X or a layout passes X through unchanged."""
    layouts = _feature_choices(grid, "steps", estimator.steps)
    if layouts is None:
        return True, False
    can_bypass = False
    for steps in layouts:
        if not _has_named_steps(steps):
            continue
        for name, step in steps:
            choices = _feature_choices(grid, name, step)
            if choices is None:
                return True, False
            nested = _component_grid(grid, name)
            bypass = False
            for choice in choices:
                if choice is None or isinstance(choice, str):
                    bypass = True
                elif type(choice) is Pipeline:
                    matched, passthrough = _pipeline_candidate_support(choice, nested, supports)
                    if matched:
                        return True, False
                    bypass |= passthrough
                elif type(choice) is FunctionTransformer:
                    options = _function_transformer_options(choice, nested)
                    if options is None:
                        return True, False
                    identity, other = options
                    bypass |= identity
                    if other and _candidate_feature_support(choice, nested, supports):
                        return True, False
                elif _candidate_feature_support(choice, nested, supports):
                    return True, False
            if not bypass:
                break
        else:
            can_bypass = True
    return False, can_bypass


def _candidate_feature_support(estimator, grid, supports):
    if not hasattr(estimator, "fit"):
        # An invalid candidate is diagnosed by the inner search during fitting.
        return True
    if not grid:
        return supports(estimator)
    if type(estimator) is FunctionTransformer and "validate" in grid:
        flags = _feature_choices(grid, "validate", estimator.validate)
        if flags is None:
            return True
        return any(
            supports(copy(estimator).set_params(validate=flag))
            for flag in flags
            if isinstance(flag, (bool, np.bool_))
        )
    if type(estimator) is Pipeline:
        matched, passthrough = _pipeline_candidate_support(estimator, grid, supports)
        return matched or (passthrough and supports(None))
    if type(estimator) in _FEATURE_ENSEMBLES:
        return _ensemble_candidate_support(estimator, grid, supports)
    if type(estimator) is AdaBoostRegressor and supports not in (
        _feature_step_allows_nan,
        _preprocesses_before_boosting,
    ):
        # AdaBoost checks finite values before it resamples rows for the base regressor.
        return _component_support("estimator", estimator.estimator, grid, supports)
    parameter = _raw_estimator_parameter(estimator)
    if parameter is not None:
        default = getattr(estimator, parameter)
        if default is not None or parameter in grid:
            default_model = (
                type(estimator)
                if type(estimator)
                in (
                    BaggingClassifier,
                    BaggingRegressor,
                    CalibratedClassifierCV,
                    TransformedTargetRegressor,
                )
                else None
            )
            return _component_support(
                parameter, default, grid, supports, default_model=default_model
            )
    # Missing-value conventions can be supplied by a candidate or a distribution.
    if "missing_values" in grid and supports is _feature_step_allows_nan:
        return True
    return supports(estimator)


def _search_grids(search):
    space = (
        search.param_distributions
        if isinstance(search, _RANDOMIZED_SEARCHES)
        else search.param_grid
    )
    return space if isinstance(space, (tuple, list)) else (space,)


def _search_feature_support(search, supports, *, concrete_only=False):
    # Read input-facing parameter paths without expanding the grid or mutating a fitted estimator.
    for grid in _search_grids(search):
        if not isinstance(grid, dict) or not all(isinstance(name, str) for name in grid):
            grid = {}
        elif concrete_only:
            grid = {name: value for name, value in grid.items() if not hasattr(value, "rvs")}
        if _candidate_feature_support(search.estimator, grid, supports):
            return True
    return False


def _configured_nan_tag(estimator, grid, *names):
    settings = {
        name: _feature_choices(grid, name, getattr(estimator, name))
        for name in names
        if name in grid
    }
    if not settings:
        return _allows_nan(estimator)
    if any(choices is None for choices in settings.values()):
        return False
    return any(
        _allows_nan(copy(estimator).set_params(**params)) for params in ParameterGrid(settings)
    )


def _search_allows_nan(estimator, grid, downstream=True):
    """Whether a candidate can pass missing values through the complete pipeline."""
    if estimator is None or isinstance(estimator, str):
        return downstream and (estimator is None or estimator == "passthrough")
    if type(estimator) is Pipeline:
        layouts = _feature_choices(grid, "steps", estimator.steps)
        if layouts is None:
            return False
        for steps in layouts:
            if not _has_named_steps(steps):
                continue
            accepts = downstream
            for name, step in reversed(steps):
                choices = _feature_choices(grid, name, step)
                nested = _component_grid(grid, name)
                accepts = choices is not None and any(
                    _search_allows_nan(choice, nested, accepts) for choice in choices
                )
            if accepts:
                return True
        return False
    if type(estimator) is FunctionTransformer:
        options = _function_transformer_options(estimator, grid)
        return downstream and options is not None and options[0]
    if not hasattr(estimator, "fit") or (
        validate_data is not None and not hasattr(estimator, "__sklearn_tags__")
    ):
        return False
    if type(estimator) in (SimpleImputer, KNNImputer):
        return _configured_nan_tag(estimator, grid, "missing_values")
    if isinstance(estimator, (DecisionTreeClassifier, DecisionTreeRegressor)):
        return downstream and _configured_nan_tag(estimator, grid, "criterion", "splitter")
    if not downstream or not _allows_nan(estimator):
        return False
    if type(estimator) in (StackingClassifier, StackingRegressor):
        flags = _feature_choices(grid, "passthrough", estimator.passthrough)
        if flags is None:
            return False
        if not any(isinstance(flag, (bool, np.bool_)) and not flag for flag in flags):
            # With passthrough the final estimator also receives the original columns.
            choices = _feature_choices(grid, "final_estimator", estimator.final_estimator)
            nested = _component_grid(grid, "final_estimator")
            return choices is not None and any(
                choice is not None and _search_allows_nan(choice, nested) for choice in choices
            )
    return True


def _feature_step_allows_nan(estimator, *, in_union=False):
    first = _feature_pipeline_step(estimator)
    if isinstance(first, str):
        return first in ("drop", "passthrough")
    if type(first) in _FEATURE_SEARCHES:
        return _search_feature_support(first, _feature_step_allows_nan)
    if first is None or type(first) is ColumnTransformer:
        return True
    if type(first) in _FEATURE_ENSEMBLES:
        members = _ensemble_members(first)
        return bool(members) and all(_feature_step_allows_nan(member) for member in members)
    if type(first) is FeatureUnion:
        # Each active branch receives the same feature matrix.
        return all(
            _feature_step_allows_nan(branch, in_union=True) for _, branch in first.transformer_list
        )
    if in_union and _is_feature_identity(first):
        return True
    return _allows_nan(first)


def _feature_input_capabilities(estimator):
    """Read support for categorical columns and missing values from either tag API."""
    if validate_data is None:
        tags = _safe_tags(estimator)
        kinds = tags["X_types"]
        return (
            "2darray" in kinds and ("categorical" in kinds or "string" in kinds),
            tags["allow_nan"],
        )
    inputs = _feature_input_tags(estimator)
    return inputs.two_d_array and (inputs.categorical or inputs.string), inputs.allow_nan


def _stack_passthrough(estimator):
    if type(estimator) not in (StackingClassifier, StackingRegressor):
        return False
    flag = estimator.passthrough
    return isinstance(flag, (bool, np.bool_)) and flag


def _concatenates_stack_predictions(estimator):
    first = _feature_pipeline_step(estimator)
    if type(first) in _FEATURE_SEARCHES:
        return _search_feature_support(first, _concatenates_stack_predictions)
    return _stack_passthrough(first) or (
        type(first) in _FEATURE_ENSEMBLES
        and any(_concatenates_stack_predictions(member) for member in _ensemble_members(first))
    )


def _has_parallel_preprocessing(estimator, *, ensemble_member=False):
    first = _feature_pipeline_step(estimator)
    if type(first) is AdaBoostRegressor:
        return hasattr(first.estimator, "fit") and _has_parallel_preprocessing(
            first.estimator, ensemble_member=True
        )
    if type(first) in _FEATURE_ENSEMBLES:
        members = _ensemble_members(first)
        # A stacking final estimator normally sees only out-of-fold predictions.
        # With passthrough it also receives the original selected values.
        final = getattr(first, "final_estimator", None)
        if members and _stack_passthrough(first) and hasattr(final, "fit"):
            members.append(final)
        return any(_has_parallel_preprocessing(member, ensemble_member=True) for member in members)
    if type(first) in _FEATURE_SEARCHES:
        return _search_feature_support(
            first, lambda model: _has_parallel_preprocessing(model, ensemble_member=True)
        )
    return type(first) in (ColumnTransformer, FeatureUnion) or (
        ensemble_member and first is not None and _feature_input_capabilities(first)[0]
    )


def _mixed_nullable_frame(X):
    if not isinstance(X, pd.DataFrame):
        return False
    dtypes = X.dtypes
    return any(getattr(dtype, "na_value", None) is pd.NA for dtype in dtypes) and not all(
        pd.api.types.is_numeric_dtype(dtype) for dtype in dtypes
    )


def _nullable_frame_values(frame):
    values = frame.to_numpy(dtype=object, copy=True)
    for col, (_, series) in enumerate(frame.items()):
        if getattr(series.dtype, "na_value", None) is pd.NA:
            values[series.isna().to_numpy(), col] = np.nan
    return values


def _integer_values_round(values, float_dtype):
    limit = 1 << (np.finfo(float_dtype).nmant + 1)
    large = values[(values > limit) | (values < -limit)]
    return any(int(value) != int(float_dtype.type(value)) for value in large)


def _frame_rounds_integers(frame):
    dtypes = frame.dtypes.unique()
    if (
        not any(dtype.kind in "iu" for dtype in dtypes)
        or not all(dtype.kind in "biuf" for dtype in dtypes)
        or all(isinstance(dtype, pd.SparseDtype) for dtype in dtypes)
    ):
        return False
    # Mixed sparse/dense columns become a dense array during sklearn validation.
    dtypes = [getattr(dtype, "subtype", dtype) for dtype in dtypes]
    # sklearn can convert nullable numeric columns to float64 to represent NaN.
    common = (
        np.result_type(*dtypes)
        if all(isinstance(d, np.dtype) for d in dtypes)
        else np.dtype("float64")
    )
    if common.kind != "f":
        return False
    precision = np.finfo(common).nmant + 1
    for _, series in frame.items():
        dtype = getattr(series.dtype, "subtype", series.dtype)
        if dtype.kind in "iu" and dtype.itemsize * 8 > precision:
            if _integer_values_round(series, common):
                return True
    return False


def _raw_feature_input(X, *, finite, stack_passthrough):
    if isinstance(X, pd.DataFrame):
        mixed_nullable = _mixed_nullable_frame(X)
        if mixed_nullable or _frame_rounds_integers(X):
            # Keep names for schema checks without promoting all columns to float.
            if not mixed_nullable and any(isinstance(dtype, pd.SparseDtype) for dtype in X.dtypes):
                # Match sklearn's warning before materializing a partly sparse numeric frame.
                warnings.warn(
                    "pandas.DataFrame with sparse columns found."
                    "It will be converted to a dense numpy array.",
                    stacklevel=2,
                )
            raw = _nullable_frame_values(X)
            if finite and not mixed_nullable:
                _check_object_infinity(raw)
            return pd.DataFrame(raw, index=X.index, columns=X.columns, dtype=object)
    if isinstance(X, (list, tuple)):
        array = np.asarray(X)
        if array.dtype.kind in ("U", "S"):
            raw = np.asarray(X, dtype=object)
            # A stack concatenates predictions with X using hstack. For a list
            # of strings this makes its prediction columns strings as well.
            if stack_passthrough and pd.api.types.infer_dtype(raw.ravel(), skipna=False) in (
                "string",
                "bytes",
            ):
                return array
            return raw
        if array.dtype.kind == "f":
            limit = 1 << (np.finfo(array.dtype).nmant + 1)
            large = np.abs(array) >= array.dtype.type(limit)
            if large.any():
                raw = np.asarray(X, dtype=object)
                for value, converted in zip(raw[large], array[large], strict=True):
                    if isinstance(value, Integral) and (
                        not np.isfinite(converted) or int(value) != int(converted)
                    ):
                        if finite:
                            _check_object_infinity(raw)
                        return raw
        return array
    return X


def _numeric_search_input(X, estimator, *, raw, finite, fitted_dtype=None):
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.dtype.kind != "O":
        return None
    search = _feature_pipeline_step(estimator)
    if type(search) not in _FEATURE_SEARCHES or (raw and type(search) not in _RANDOMIZED_SEARCHES):
        return None
    kind = pd.api.types.infer_dtype(X.ravel(), skipna=False)
    if kind not in ("integer", "floating", "mixed-integer-float", "boolean"):
        return None
    if raw and _search_feature_support(
        search,
        lambda model: _has_parallel_preprocessing(model, ensemble_member=True),
        concrete_only=True,
    ):
        return None
    if fitted_dtype is not None and fitted_dtype.kind == "f":
        # A new row must not change the arithmetic a fitted numeric pipeline uses for other rows.
        return X.astype(fitted_dtype)
    if kind == "integer":
        integers = _raw_feature_input(X.tolist(), finite=finite, stack_passthrough=False)
        if (
            integers.dtype.kind == "O"
            or (fitted_dtype is not None and fitted_dtype.kind in "iu")
            or _integer_values_round(integers, np.dtype("float64"))
        ):
            return integers
    # Retain sklearn's float conversion for numeric object arrays.
    return X.astype(np.float64)


def _metadata_feature_matrix(value, width):
    matrix = np.asarray(value, dtype=object) if isinstance(value, list) else value
    shape = getattr(matrix, "shape", ())
    return matrix if len(shape) == 2 and shape[1] == width else None


def _select_metadata_columns(value, mask):
    # Pipeline accepts a tuple of separate validation matrices.
    if isinstance(value, tuple):
        return tuple(_select_metadata_columns(item, mask) for item in value)
    matrix = _metadata_feature_matrix(value, mask.size)
    if matrix is None:
        return value
    if isinstance(value, list):
        return matrix[:, mask].tolist()
    if issparse(matrix) and matrix.format not in ("csr", "csc"):
        matrix = matrix.tocsr()
    return _safe_indexing(matrix, mask, axis=1)


class _FeatureMaskOnClone:

    _feature_mask = None
    _column_selection = None

    def __sklearn_clone__(self):
        candidate = super().__sklearn_clone__()
        candidate._feature_mask = self._feature_mask
        candidate._column_selection = self._column_selection
        return candidate


class _FeatureMetadataPipeline(_FeatureMaskOnClone, Pipeline):
    """Apply the candidate's feature selection to raw columns and routed metadata."""

    def _fit(self, *args, **kwargs):
        if self._column_selection is not None:
            self.steps = _project_named_columns(self, *self._column_selection).steps
        return super()._fit(*args, **kwargs)

    def _check_method_params(self, method, props, **kwargs):
        routed = super()._check_method_params(method, props, **kwargs)
        if (props or kwargs) and self._feature_mask is not None and self.transform_input:
            # fit_predict can pass the final step its routed metadata directly.
            # Project each recipient's declared matrices before any preprocessing.
            for methods in routed.values():
                for requested in methods.values():
                    for name in self.transform_input:
                        if name in requested:
                            requested[name] = _select_metadata_columns(
                                requested[name], self._feature_mask
                            )
        return routed


class _FeatureColumnTransformer(_FeatureMaskOnClone, ColumnTransformer):
    def _validate_column_callables(self, X):
        self.transformers = _project_named_columns(self, *self._column_selection).transformers
        return super()._validate_column_callables(X)


class _FeatureUnionCandidate(_FeatureMaskOnClone, FeatureUnion):
    def _parallel_func(self, *args, **kwargs):
        self.transformer_list = _project_named_columns(
            self, *self._column_selection
        ).transformer_list
        return super()._parallel_func(*args, **kwargs)


class _FeatureTargetRegressor(_FeatureMaskOnClone, TransformedTargetRegressor):
    def fit(self, X, y, **fit_params):
        self.regressor = _project_named_columns(self.regressor, *self._column_selection)
        return super().fit(X, y, **fit_params)


def _native_feature_type(estimator):
    cls = type(estimator)
    return _NATIVE_FEATURE_TYPES.get(cls, cls)


def _copy_estimator_as(estimator, cls):
    candidate = cls(**estimator.get_params(deep=False))
    # Preserve per-instance configuration, including metadata requests and callbacks.
    vars(candidate).update(vars(estimator))
    return candidate


def _receiver_options(search):
    # Only paths through nested searches can configure the receiving pipeline.
    for grid in _search_grids(search):
        if not isinstance(grid, dict):
            continue
        for key in grid:
            if isinstance(key, str):
                *parents, name = key.split("__")
                if all(parent == "estimator" for parent in parents):
                    yield name, _feature_choices(grid, key, None)


_SEARCH_RECEIVER_SETTINGS = {"estimator", "param_grid", "param_distributions"}


def _masked_search_receiver(search, mask, can_declare=False):
    settings = {name for name, _ in _receiver_options(search)}
    return _masked_metadata_estimator(
        search.estimator,
        mask,
        can_reconfigure=bool(settings & _SEARCH_RECEIVER_SETTINGS),
        can_declare=can_declare or "transform_input" in settings,
    )


def _masked_metadata_estimator(estimator, mask, *, can_reconfigure=False, can_declare=False):
    native = _native_feature_type(estimator)
    if native is Pipeline:
        if not can_declare and not (
            isinstance(estimator.transform_input, list) and estimator.transform_input
        ):
            return estimator
        candidate = _copy_estimator_as(estimator, _FeatureMetadataPipeline)
        candidate._feature_mask = mask
        return candidate
    if native in _FEATURE_SEARCHES:
        if can_reconfigure:
            candidate = _copy_estimator_as(estimator, _MASKED_SEARCH_TYPES[native])
            candidate._feature_mask = mask
        else:
            candidate = copy(estimator)
        candidate.estimator = _masked_search_receiver(estimator, mask, can_declare)
        return candidate
    return estimator


def _restore_feature_estimator(estimator):
    """Remove training-only mask adapters before exposing the fitted search."""
    native_cls = _NATIVE_FEATURE_TYPES.get(type(estimator))
    if native_cls is not None:
        estimator = _copy_estimator_as(estimator, native_cls)
        vars(estimator).pop("_feature_mask", None)
        vars(estimator).pop("_column_selection", None)
    if type(estimator) in (Pipeline, FeatureUnion):
        attribute = "steps" if type(estimator) is Pipeline else "transformer_list"
        steps = getattr(estimator, attribute)
        if _has_named_steps(steps):
            restored = [(name, _restore_feature_estimator(step)) for name, step in steps]
            if any(new is not old for (_, new), (_, old) in zip(restored, steps)):
                setattr(estimator, attribute, restored)
    elif type(estimator) is TransformedTargetRegressor or type(estimator) in _FEATURE_SEARCHES:
        template, fitted = (
            ("regressor", "regressor_")
            if type(estimator) is TransformedTargetRegressor
            else ("estimator", "best_estimator_")
        )
        setattr(estimator, template, _restore_feature_estimator(getattr(estimator, template)))
        if hasattr(estimator, fitted):
            winner = _restore_feature_estimator(getattr(estimator, fitted))
            setattr(estimator, fitted, winner)
            if type(estimator) is GASearchCV:
                estimator.estimator_ = winner
    return estimator


def _check_object_infinity(X):
    # sklearn checks infinity in numeric arrays but skips it for object arrays.
    # Object columns can also contain the literal category "inf".
    if isinstance(X, np.ndarray) and X.dtype.kind == "O" and not get_config()["assume_finite"]:
        if pd.Series(X.ravel(order="K"), dtype=object, copy=False).isin([np.inf, -np.inf]).any():
            raise ValueError("Input X contains infinity.")


def _preprocesses_before_boosting(estimator):
    first = _feature_pipeline_step(estimator)
    if type(first) in _FEATURE_SEARCHES:
        return _search_feature_support(first, _preprocesses_before_boosting)
    return type(first) is not AdaBoostRegressor


class _SelectionInput(NamedTuple):
    """How a fitted feature mask validates and projects new rows."""

    raw: bool
    allow_nan: bool
    parallel: bool
    stack_passthrough: bool
    native_array = False

    @classmethod
    def from_selector(cls, selector):
        categories, allow_nan = _feature_input_capabilities(selector)
        parallel = _has_parallel_preprocessing(selector.estimator)
        policy = (
            _BoostingSelectionInput
            if parallel and not _preprocesses_before_boosting(selector.estimator)
            else cls
        )
        return policy(
            raw=categories or parallel,
            allow_nan=allow_nan,
            parallel=parallel,
            stack_passthrough=_concatenates_stack_predictions(selector.estimator),
        )


class _BoostingSelectionInput(_SelectionInput):
    # Other selectors retain the four-field representation hashed in saved checkpoints.
    __slots__ = ()
    native_array = True


def _retained_column_names(columns, names, omitted):
    if isinstance(columns, slice):
        bounds = [bound for bound in (columns.start, columns.stop) if bound is not None]
        unit_step = columns.step is None or (
            isinstance(columns.step, (int, np.integer)) and columns.step == 1
        )
        if (
            unit_step
            and names.is_unique
            and all(type(bound) is str and bound in names for bound in bounds)
            and any(bound in omitted for bound in bounds)
        ):
            interval = names[names.slice_indexer(columns.start, columns.stop)]
            return interval[~interval.isin(omitted)].to_numpy()
        return columns
    # sklearn checks exact scalar types in Python sequences, but uses dtype for arrays.
    if type(columns) is str:
        return [] if columns in omitted else columns
    if isinstance(columns, (list, tuple)):
        if all(type(name) is str for name in columns):
            kept = [name for name in columns if name not in omitted]
            if len(kept) != len(columns):
                return kept
    elif isinstance(columns, (np.ndarray, pd.Index, pd.Series)) and columns.ndim == 1:
        if all(isinstance(name, str) for name in columns):
            keep = [name not in omitted for name in columns]
            if not all(keep):
                return columns[keep]
    return columns


def _preserves_input_columns(step):
    if step is None or isinstance(step, str):
        return step is None or step == "passthrough"
    if _native_feature_type(step) is Pipeline and _has_named_steps(step.steps):
        return all(_preserves_input_columns(child) for _, child in step.steps)
    return _is_feature_identity(step) and (
        step.feature_names_out is None
        or (isinstance(step.feature_names_out, str) and step.feature_names_out == "one-to-one")
    )


def _raw_column_steps(steps, sequential):
    if _has_named_steps(steps):
        for index, (name, step) in enumerate(steps):
            yield index, name, step
            if sequential and not _preserves_input_columns(step):
                break


def _replaces_column_layout(estimator, key):
    name, separator, nested = key.partition("__")
    native = _native_feature_type(estimator)
    if native is TransformedTargetRegressor:
        return name == "regressor" and (
            not separator or _replaces_column_layout(estimator.regressor, nested)
        )
    if native in _FEATURE_SEARCHES:
        if name == "estimator" and separator:
            return _replaces_column_layout(estimator.estimator, nested)
        return name in _SEARCH_RECEIVER_SETTINGS
    if native is FunctionTransformer:
        return name in ("func", "validate", "feature_names_out")
    if native is ColumnTransformer:
        return name == "transformers"
    if native not in (Pipeline, FeatureUnion):
        return False
    sequential = native is Pipeline
    attribute = "steps" if sequential else "transformer_list"
    if name == attribute:
        return True
    for _, step_name, step in _raw_column_steps(getattr(estimator, attribute), sequential):
        if name == step_name:
            return not separator or _replaces_column_layout(step, nested)
    return False


def _can_select_named_columns(estimator):
    first = _feature_pipeline_step(estimator)
    native = _native_feature_type(first)
    return native in (ColumnTransformer, FeatureUnion) or native in _FEATURE_SEARCHES


def _named_search_candidate(estimator, names, mask):
    # SearchCV applies its sampled parameters to a fresh clone. Keep the full
    # declarations until fit, since those parameters can replace an entire pipeline.
    native = _native_feature_type(estimator)
    cls = _COLUMN_CANDIDATE_TYPES.get(native)
    if cls is None:
        return estimator
    candidate = _copy_estimator_as(estimator, cls)
    candidate._column_selection = (names, mask)
    if native in _FEATURE_SEARCHES:
        candidate.estimator = _named_search_candidate(estimator.estimator, names, mask)
    return candidate


def _project_named_columns(estimator, names, mask):
    """Adapt fixed names only where the estimator consumes the original DataFrame."""
    native = _native_feature_type(estimator)
    if native is TransformedTargetRegressor or native in _FEATURE_SEARCHES:
        attribute = "regressor" if native is TransformedTargetRegressor else "estimator"
        original = getattr(estimator, attribute)
        changes_layout = native in _FEATURE_SEARCHES and any(
            _replaces_column_layout(original, key)
            for grid in _search_grids(estimator)
            if isinstance(grid, dict)
            for key in grid
            if isinstance(key, str)
        )
        if not changes_layout:
            receiver = _project_named_columns(original, names, mask)
        elif _search_feature_support(estimator, _can_select_named_columns):
            receiver = _named_search_candidate(original, names, mask)
        else:
            return estimator
        if receiver is not original:
            estimator = copy(estimator)
            setattr(estimator, attribute, receiver)
    elif native in (Pipeline, FeatureUnion):
        sequential = native is Pipeline
        attribute = "steps" if sequential else "transformer_list"
        steps = getattr(estimator, attribute)
        updated = None
        for index, name, step in _raw_column_steps(steps, sequential):
            projected = _project_named_columns(step, names, mask)
            if projected is not step:
                if updated is None:
                    updated = list(steps)
                updated[index] = (name, projected)
        if updated is not None:
            estimator = copy(estimator)
            setattr(estimator, attribute, updated)
    elif native is ColumnTransformer and isinstance(estimator.transformers, (list, tuple)):
        omitted = set(names[~mask]).difference(names[mask])
        branches = []
        changed = False
        for branch in estimator.transformers:
            if not isinstance(branch, (tuple, list)) or len(branch) != 3:
                return estimator
            name, transformer, columns = branch
            kept = _retained_column_names(columns, names, omitted)
            changed |= kept is not columns
            branches.append((name, transformer, kept))
        if changed:
            estimator = copy(estimator)
            estimator.transformers = branches
    return estimator


def _check_feature_dataframe(X):
    if not isinstance(X, pd.DataFrame):
        raise TypeError("preserve_dataframe requires X to be a pandas DataFrame")
    if not all(X.shape):
        raise ValueError("X must contain at least one sample and one feature")


def _get_criteria_sign(criteria):
    if criteria not in Criteria.list():
        raise ValueError(f"Criteria must be one of {Criteria.list()}, got {criteria} instead")
    return 1.0 if criteria == Criteria.max.value else -1.0


def _restore_search_rngs(state):
    if state is not None:
        python_state, numpy_state = state
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _seed_global_rngs(random_state):
    """Seed the global ``random`` and NumPy RNGs from a single ``random_state``.

    A genetic search draws on several sources of randomness — population
    initialization, DEAP's mutation/crossover operators (which use the global
    ``random`` module), random immigrants, and NumPy sampling. Seeding them all
    from one estimator-level ``random_state`` at the start of ``fit`` gives
    reproducible runs without callers having to seed the global RNGs by hand.

    ``random_state=None`` keeps the default non-deterministic behaviour, matching
    scikit-learn's convention.
    """
    if random_state is None:
        return
    seed = int(check_random_state(random_state).randint(0, 2**31 - 1))
    random.seed(seed)
    np.random.seed(seed)


def _resolve_config_value(config, field_name, fallback):
    if config is None:
        return fallback

    return getattr(config, field_name, fallback)


_IMMUTABLE_PARAMETER_TYPES = {type(None), bool, int, float, complex, str, bytes}


def _clone_mutable_candidate_params(params):
    # Keyword expansion copies the mapping. Only exact immutable scalars can
    # safely bypass the copy of each value.
    if type(params) is not dict or any(
        type(value) not in _IMMUTABLE_PARAMETER_TYPES for value in params.values()
    ):
        return clone(params, safe=False)
    return params


def _evolution_score(score, criteria_sign):
    # DEAP does not order NaN reliably, and infinite scores do not describe
    # usable fitness. Keep raw CV scores visible, but rank these candidates last.
    if not np.isfinite(score):
        return -np.inf if criteria_sign > 0 else np.inf
    return score


def _reported_score(score):
    # NumPy returns its own scalar when a Python float would narrow it.
    return score.item() if isinstance(score, np.floating) else float(score)


def _normalize_cached_fitness(cache, criteria_sign):
    # Checkpoints made before non-finite fitness was penalized can still hold
    # raw NaN/Inf values. Convert only the evolutionary fitness on restore;
    # their recorded CV scores remain available in the candidate logbook.
    for result in cache.values():
        fitness = result["fitness"]
        if not np.isfinite(fitness[0]):
            normalized = _evolution_score(fitness[0], criteria_sign)
            result["fitness"] = type(fitness)((normalized, *fitness[1:]))
    return cache


def _restore_legacy_checkpoint(estimator, checkpoint):
    if checkpoint is None:
        return {}
    # Older DEAP files contain only the constructor state and generation log.
    runtime = checkpoint.get("runtime_state") or {}
    requested_metric = (
        estimator.refit if isinstance(estimator.refit, str) else estimator.objective_metric
    )
    if (
        "refit_metric" in runtime
        and isinstance(requested_metric, str)
        and requested_metric != runtime["refit_metric"]
    ):
        raise ValueError("Checkpoint optimization metric differs from this fit")
    state = checkpoint["estimator_state"]
    if state.get("ensemble_sample_weight", False) != estimator.ensemble_sample_weight:
        raise ValueError("Checkpoint uses a different ensemble_sample_weight setting")
    # A constructor-only snapshot carries no scores from the current fit.
    estimator.fitness_cache = {}
    estimator._update_saved_attributes(state)
    if "final_selection_cv" in state:
        estimator._explicit_finalist_cv = state["final_selection_cv"]
    if runtime.get("fitness_cache") is not None:
        estimator.fitness_cache = _normalize_cached_fitness(
            runtime["fitness_cache"], _get_criteria_sign(estimator.criteria)
        )
    return runtime


def _fit_signature(estimator):
    try:
        return inspect.signature(getattr(estimator, "fit", None))
    except (TypeError, ValueError):
        # Some extension methods have no inspectable Python signature.
        return None


class _FitWithEstimatorWeights:
    """Expose sample_weight to signature-based ensembles when the template supports it."""

    def __init__(self, fit):
        self.fit = fit

        @wraps(fit)
        def weighted_fit(*args, **kwargs):
            return fit(*args, **kwargs)

        # fit already forwards arbitrary fit_params. Only the signature used by
        # has_fit_parameter differs, leaving metadata requests and forwarding intact.
        signature = inspect.signature(fit)
        parameters = list(signature.parameters.values())
        parameters.insert(
            -1, inspect.Parameter("sample_weight", inspect.Parameter.KEYWORD_ONLY, default=None)
        )
        weighted_fit.__signature__ = signature.replace(parameters=parameters)
        self.weighted_fit = weighted_fit

    def __get__(self, instance, owner=None):
        if instance is None or not instance.ensemble_sample_weight:
            return self.fit.__get__(instance, owner)
        signature = _fit_signature(instance.estimator)
        weight = signature.parameters.get("sample_weight") if signature is not None else None
        supports_weights = weight is not None and weight.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        method = self.weighted_fit if supports_weights else self.fit
        return method.__get__(instance, owner)


def _check_fit_params_supported(estimator, fit_params):
    """Validate keyword arguments forwarded directly to fit without routing.

    ``fit_params`` (e.g. ``sample_weight``) are forwarded to the estimator's
    ``fit`` during cross-validation and refit. If the estimator doesn't accept a
    given key it would otherwise blow up mid-search with scikit-learn's generic
    "unexpected keyword argument" error, so we check up front and name the
    offending parameter and estimator instead.

    The check is intentionally conservative: if ``fit`` takes ``**kwargs`` (as
    Pipeline and many meta-estimators do) we can't tell statically which keys are
    valid, so we skip it and let the estimator decide at fit time. That keeps
    valid routed usage like ``clf__sample_weight`` working untouched.
    """
    if not fit_params or _routing_enabled():
        return

    signature = _fit_signature(estimator)
    if signature is None:
        return
    parameters = signature.parameters.values()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters):
        return

    accepted = {
        p.name
        for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    unsupported = sorted(name for name in fit_params if name not in accepted)
    if unsupported:
        raise TypeError(
            f"{type(estimator).__name__}.fit does not accept the metadata "
            f"{unsupported}; it was passed to fit() but the wrapped estimator "
            f"cannot use it. Remove it or use an estimator whose fit accepts it."
        )


def _split_accepts_groups(split):
    """Return whether the callable accepts groups as a keyword, or None if unknown."""
    if not callable(split):
        return False
    try:
        signature = inspect.signature(split)
    except (TypeError, ValueError):
        return None
    try:
        signature.bind_partial(groups=None)
    except TypeError:
        return False
    return True


def _split_groups_undeclared(request):
    if not isinstance(request, MetadataRequest):
        return False
    requests = request.split.requests
    return "groups" not in requests and "groups" not in requests.values()


def _custom_split_accepts_groups(cv):
    if _split_accepts_groups(getattr(cv, "split", None)) is False:
        return False
    # Some group-aware splitters predate metadata routing. They implement
    # split directly or override a fold generator inherited from sklearn.
    native = next((cls for cls in type(cv).__mro__ if cls.__module__ == KFold.__module__), None)
    return native is None or any(
        getattr(getattr(cv, name, None), "__func__", None) is not getattr(native, name, None)
        for name in ("split", "_iter_test_indices", "_iter_test_masks", "_iter_indices")
    )


def _training_metadata_names(request, method):
    # Follow the explicit route for a combined method. Newer sklearn routers
    # also advertise plain fit keys for fit_predict, even when a nested router
    # deliberately sends them only to candidate fits. Keep unset keys so sklearn
    # still diagnoses a recipient that did not choose whether to accept one.
    if isinstance(request, MetadataRouter):
        return {
            key
            for _, child in request
            for caller, callee in child.mapping
            if caller == method
            for key in _training_metadata_names(child.router, callee)
        }
    return {
        name if alias in (None, True, WARN) else alias
        for name, alias in getattr(request, method).requests.items()
        if alias is not False
    }


def _exclude_owned_metadata(request, method, key, *, exclude_score_aliases=False):
    # Keep child requests independent of the argument owned by the search.
    components = method.split("_") if method in ("fit_transform", "fit_predict") else (method,)
    if isinstance(request, MetadataRouter):
        for _, child in request:
            for caller, callee in child.mapping:
                if caller == method or caller in components:
                    _exclude_owned_metadata(
                        child.router, callee, key, exclude_score_aliases=exclude_score_aliases
                    )
    else:
        for name in components:
            method_request = getattr(request, name)
            for param, alias in tuple(method_request.requests.items()):
                if alias == key or (
                    param == key
                    and (alias in (True, None, WARN) or (exclude_score_aliases and name == "score"))
                ):
                    method_request.add_request(param=param, alias=False)


_FINALIST_PREFIX_MIN_ROWS = 1024


def _can_combine_fold_scores(values):
    # Combining arrays can promote large integers to float. A NaN already
    # represents an undefined score and can be carried over.
    return all(abs(value) < 2**53 or isnan(value) for value in map(float, values))


def _has_fold_dtype_evidence(dtype, fresh, saved):
    if dtype.kind != "f" or (len(fresh) and fresh.dtype == dtype):
        return True
    # A discarded fold can be the only reason the stored array used floats
    # or extended precision. Small retained values must prove the promotion.
    if dtype.itemsize <= np.dtype(float).itemsize:
        return any(not float(score).is_integer() for score in saved)
    return any(np.isfinite(score) and score != float(score) for score in saved)


_NATIVE_CV_SPLIT_METHODS = tuple(
    (splitter, splitter.split) for splitter in (KFold, StratifiedKFold, GroupKFold)
)


def _cv_split_count(splits, parameter):
    count = len(splits)
    if count == 0:
        raise ValueError(f"{parameter} must provide at least one train/test split.")
    return count


def _validate_explicit_folds(folds, n_samples, *, parameter):
    """Check materialized folds and their ordinary row selectors."""
    for number, fold in enumerate(folds, start=1):
        if type(fold) not in (list, tuple, np.ndarray):
            continue
        label = f"{parameter} fold {number}"
        size = 0 if type(fold) is np.ndarray and fold.ndim == 0 else len(fold)
        if size != 2:
            raise ValueError(
                f"{label} must contain exactly two selectors (training and validation), got {size}"
            )
        for partition, rows in zip(("training", "validation"), fold, strict=True):
            if type(rows) not in (list, tuple, np.ndarray):
                continue
            if type(rows) is np.ndarray and rows.dtype.kind not in "biu":
                raise ValueError(
                    f"{label} {partition} selector must use an integer or Boolean dtype, "
                    f"got {rows.dtype}"
                )
            try:
                rows = np.asarray(rows)
            except (TypeError, ValueError):
                continue
            if rows.ndim != 1:
                continue
            if rows.dtype.kind == "b" and rows.size != n_samples:
                raise IndexError(
                    f"{label} {partition} mask must have {n_samples} entries, got {rows.size}"
                )
            if (
                rows.dtype.kind in "iu"
                and rows.size
                and (int(rows.min()) < -n_samples or int(rows.max()) >= n_samples)
            ):
                raise IndexError(
                    f"{label} {partition} indices must be between {-n_samples} and {n_samples - 1}"
                )


def _is_plain_fold_selector(rows):
    row_type = type(rows)
    return row_type is np.ndarray or row_type is list or row_type is tuple


def _matching_row_indices(indices, n_samples):
    if indices.ndim != 1 or n_samples is None:
        return indices
    if indices.dtype.kind == "b":
        return np.flatnonzero(indices) if indices.size == n_samples else indices
    if indices.dtype.kind == "i" and indices.size:
        smallest = int(indices.min())
        if -n_samples <= smallest < 0 and int(indices.max()) < n_samples:
            # Widen before adding the row count to narrow signed indices.
            indices = indices.astype(np.intp, copy=True)
            indices[indices < 0] += n_samples
    return indices


def _distinct_mask_rows(features, indices):
    """Yield the first row for each shared Boolean mask in this scan."""
    seen = {}
    for index in indices:
        mask = features[index]
        identity = id(mask)
        if identity in seen:
            continue
        if type(mask) is np.ndarray and mask.dtype == bool:
            # Keep the array alive even if an indexed container returns a view.
            seen[identity] = mask
        yield index


class _FinalSelectionMixin:
    """Shared finalist ranking, validation and selection for both search types."""

    # Resolve the default when the active splitters are known. Explicit True,
    # False, None and aliases keep their scikit-learn meanings.
    __metadata_request__fit = {"groups": WARN}
    ensemble_sample_weight = False  # Default for estimators serialized before this option.

    def _configured_scorer(self, *, allow_none=False):
        if callable(self.scoring):
            return self.scoring, False
        if self.scoring is None and _is_outlier_detector(self.estimator):
            return _default_outlier_scorer, False
        if self.scoring is None or isinstance(self.scoring, str):
            return check_scoring(self.estimator, self.scoring, allow_none=allow_none), False
        return _check_multimetric_scoring(self.estimator, self.scoring), True

    def _set_search_scoring(self, checkpoint):
        self.scorer_, self.multimetric_ = self._configured_scorer()
        self._uses_estimator_score = (
            self.scoring is None and self.scorer_ is not _default_outlier_scorer
        )
        if self.multimetric_:
            self.metrics_list = list(self.scorer_)
            self.refit_metric = self._multimetric_objective()
        else:
            if self.objective_metric is not None:
                raise ValueError(
                    "objective_metric requires multiple-metric scoring. "
                    "Pass a dictionary of named scorers to scoring."
                )
            self.refit_metric = "score"
            self.metrics_list = [self.refit_metric]
            if self.scoring is None and self.scorer_ is _default_outlier_scorer:
                if not hasattr(self, "space"):
                    _outlier_response(self.estimator)
                self._check_outlier_checkpoint(checkpoint)

    def _score_receiver(self, scorer):
        # The fitted objective stays active when set_params prepares the next fit.
        default_score = self.scoring is None and scorer is not _default_outlier_scorer
        if getattr(self, "_uses_estimator_score", default_score):
            return getattr(self, "best_estimator_", self.estimator)
        return scorer

    def _set_search_history(self, log):
        self.history = generation_history(log)
        failed = self.cv_results_["all_fits_failed"]
        skipped = self.cv_results_.get("skipped_invalid_mask")
        if skipped is not None:
            if skipped.all():
                raise ValueError(
                    "Every feature mask was skipped. Inspect skipped_invalid_mask in cv_results_."
                )
            failed = failed[~skipped]
        if failed.all():
            raise ValueError(
                "All search candidates failed to fit. Set error_score='raise' to debug."
            )
        scores = self.cv_results_[f"mean_test_{self.refit_metric}"]
        if not any(map(np.isfinite, scores)):
            metric = self.scoring if isinstance(self.scoring, str) else self.refit_metric
            warnings.warn(
                "No candidate has a finite mean CV score for the objective metric "
                f"{metric!r}. Inspect the split scores in cv_results_.",
                UserWarning,
                stacklevel=3,
            )

    def _check_outlier_checkpoint(self, checkpoint):
        if checkpoint is None or checkpoint.get("outlier_scoring_uses_fitted_detector"):
            return

        def used_fitted_detector(estimator):
            return any(
                callable(getattr(estimator, method, None))
                for method in _CONTINUOUS_OUTLIER_RESPONSES
            )

        if hasattr(self, "space"):
            records = checkpoint.get("candidate_records")
            if records is None:
                runtime = checkpoint.get("runtime_state") or {}
                book = runtime.get("candidate_logbook")
                records = book.chapters["parameters"] if book is not None else ()
            names = self.space.parameters

            def historical_candidate(row):
                values = candidate_parameters(row)
                params = {name: values[name] for name in names}
                return clone(self.estimator).set_params(**_clone_mutable_candidate_params(params))

            compatible = records and all(
                used_fitted_detector(historical_candidate(row)) for row in records
            )
        else:
            compatible = used_fitted_detector(self.estimator)
        if not compatible:
            raise ValueError(
                "This checkpoint may contain outlier scores computed by fitting "
                "validation rows. Use a new checkpoint path to start a fresh search."
            )

    def _multimetric_objective(self):
        if self.refit is False or callable(self.refit):
            metric = self.objective_metric
            if isinstance(metric, str) and metric in self.scorer_:
                return metric
            mode = "callable refit" if callable(self.refit) else "refit=False"
            raise ValueError(
                f"With multiple-metric scoring and {mode}, set objective_metric "
                f"to one of {self.metrics_list!r}"
            )
        if isinstance(self.refit, str) and self.refit in self.scorer_:
            metric = self.objective_metric
            if metric is not None and (not isinstance(metric, str) or metric != self.refit):
                raise ValueError("objective_metric must match the named refit metric")
            return self.refit
        raise ValueError(
            "With multiple-metric scoring, use a scorer name for refit, or set "
            "objective_metric with callable refit or refit=False"
        )

    def _validate_final_selection_top_k(self):
        if isinstance(self.final_selection_top_k, (bool, np.bool_)) or not isinstance(
            self.final_selection_top_k, Integral
        ):
            raise ValueError("final_selection_top_k must be a positive integer")
        if self.final_selection_top_k < 1:
            raise ValueError("final_selection_top_k must be greater than or equal to 1")

    def _candidate_params_from_index(self, index):
        if hasattr(self, "space"):
            return self.cv_results_["params"][index]
        return {"features": tuple(bool(value) for value in self.cv_results_["features"][index])}

    def _best_ranked_index(self):
        return int(np.asarray(self.cv_results_[f"rank_test_{self.refit_metric}"]).argmin())

    def _finalist_key(self, index):
        if hasattr(self, "space"):
            params = self.cv_results_["params"][index]
            return self._individual_key(params[name] for name in self.space.parameters)
        mask = np.asarray(self.cv_results_["features"][index], dtype=bool)
        return mask.size, np.packbits(mask).tobytes()

    def _mask_finalist_keys(self, indices):
        if (
            len(indices) < 128
            or hasattr(self, "space")
            or getattr(self._finalist_key, "__func__", None)
            is not _FinalSelectionMixin._finalist_key
        ):
            yield from ((index, self._finalist_key(index)) for index in indices)
            return

        features = self.cv_results_["features"]
        unique = getattr(self, "fit_stats_", {}).get("unique_candidates", len(indices))
        if 4 * unique <= len(indices):
            # Cached rows can share a Boolean array. Its first row is the only
            # one that can add a new key when scanning the tied rank.
            indices = list(_distinct_mask_rows(features, indices))
        first = features[indices[0]]
        # Wider masks leave too few rows per batch to amortize the copy.
        if (
            len(indices) < 128
            or type(first) is not np.ndarray
            or first.ndim != 1
            or first.dtype != bool
            or not 0 < first.size <= 4096
        ):
            yield from ((index, self._finalist_key(index)) for index in indices)
            return
        block_size = 262144 // first.size
        for start in range(0, len(indices), block_size):
            block = indices[start : start + block_size]
            masks = [features[index] for index in block]
            if all(
                type(mask) is np.ndarray and mask.dtype == bool and mask.shape == first.shape
                for mask in masks
            ):
                packed = np.packbits(masks, axis=1)
                yield from (
                    (index, (first.size, bits.tobytes()))
                    for index, bits in zip(block, packed, strict=True)
                )
            else:
                yield from ((index, self._finalist_key(index)) for index in block)

    def _top_candidate_indices(self):
        ranks = np.asarray(self.cv_results_[f"rank_test_{self.refit_metric}"])
        counts = self.cv_results_.get("n_features")
        limit = int(self.final_selection_top_k)
        skipped = self.cv_results_.get("skipped_invalid_mask")
        full_rows = np.flatnonzero(~skipped) if skipped is not None else None
        rows = full_rows
        flat = False
        if rows is None and ranks.size >= _FINALIST_PREFIX_MIN_ROWS:
            flat = ranks[0] == ranks[-1] and np.all(ranks == ranks[0])
        if (
            rows is None
            and not flat
            and ranks.size >= _FINALIST_PREFIX_MIN_ROWS
            and 8 * limit < ranks.size
        ):
            unique = getattr(self, "fit_stats_", {}).get("unique_candidates", ranks.size)
            if 2 * unique >= ranks.size:
                # Keep the complete cutoff rank, including ties. A short prefix
                # often contains enough distinct candidates to avoid a full sort.
                eligible = ranks <= 4 * limit
                if limit <= np.count_nonzero(eligible) <= ranks.size // 2:
                    rows = np.flatnonzero(eligible)
        indices = []
        seen = set()
        start = 0
        while True:
            eligible_ranks = ranks if rows is None else ranks[rows]
            if flat:
                order = range(ranks.size) if counts is None else np.argsort(counts, kind="stable")
            elif counts is None:
                order = np.argsort(eligible_ranks, kind="stable")
            else:
                eligible_counts = counts if rows is None else np.asarray(counts)[rows]
                order = np.lexsort((eligible_counts, eligible_ranks))
            candidates = order if rows is None else rows[order]
            window = candidates[start:]
            if (
                counts is not None
                and len(window) >= 128
                and 4 * getattr(self, "fit_stats_", {}).get("unique_candidates", len(window))
                <= len(window)
                and not hasattr(self, "space")
                and getattr(self._finalist_key, "__func__", None)
                is _FinalSelectionMixin._finalist_key
            ):
                # Stop scanning as soon as the shortlist is full. Independent
                # arrays still go through the value comparison below.
                window = _distinct_mask_rows(self.cv_results_["features"], window)
            for index in window:
                key = self._finalist_key(index)
                if key not in seen:
                    seen.add(key)
                    indices.append(index)
                    if len(indices) == limit:
                        break
            if rows is full_rows or len(indices) == limit:
                break
            # Every prefix rank is complete. A full sort can resume after it
            # with the same selected indices and duplicate keys.
            start = len(rows)
            rows = full_rows
        if counts is not None and len(indices) > 1 and ranks[indices[-2]] == ranks[indices[-1]]:
            # A flat proxy must not reserve every tied slot for sparse masks.
            # Keep the smallest finalist and include a denser mask at the same
            # cutoff rank, without displacing a better score or adding CV calls.
            cutoff = indices[-1]
            if flat:
                tied = candidates
            else:
                start = eligible_ranks.searchsorted(ranks[cutoff], side="left", sorter=order)
                end = eligible_ranks.searchsorted(ranks[cutoff], side="right", sorter=order)
                tied = candidates[start:end]
            if len(tied) >= 128:
                sizes = np.asarray(counts)
                tied_sizes = sizes[tied]
                largest_size = tied_sizes[-1]
                cutoff_size = sizes[cutoff]
                denser = tied[tied_sizes > cutoff_size]
                widest_start = tied_sizes.searchsorted(largest_size, side="left")
                # Check mask types only when this can save substantial packing.
                if (
                    largest_size > cutoff_size
                    and 2 * (len(tied) - widest_start) <= len(denser)
                    and 4 * getattr(self, "fit_stats_", {}).get("unique_candidates", len(denser))
                    > len(denser)
                    and sizes[indices].max() <= cutoff_size
                    and not hasattr(self, "space")
                    and getattr(self._finalist_key, "__func__", None)
                    is _FinalSelectionMixin._finalist_key
                    and getattr(self._mask_finalist_keys, "__func__", None)
                    is _FinalSelectionMixin._mask_finalist_keys
                ):
                    features = self.cv_results_["features"]
                    if all(
                        type(mask) is np.ndarray and mask.dtype == bool
                        for mask in map(features.__getitem__, chain(indices, denser))
                    ):
                        # A Boolean mask's exact key determines its size.
                        # The largest group supplies the replacement here.
                        denser = tied[widest_start:]
            else:
                denser = [index for index in tied if counts[index] > counts[cutoff]]
            for index, key in self._mask_finalist_keys(denser):
                if key not in seen:
                    # A repeated row must not displace a distinct mask first
                    # observed later at the same density and score.
                    seen.add(key)
                    indices[-1] = index
        return indices

    def _final_selection_splits(self):
        cv = self.final_selection_cv
        if cv is None:
            return self._cv_splits

        splits = self._materialize_cv_splits(
            cv, classifier=_is_classifier(self.estimator), other_cv=self.cv
        )
        _cv_split_count(splits, "final_selection_cv")
        if not isinstance(cv, Integral) and type(cv) not in (list, tuple):
            _validate_explicit_folds(splits, _num_samples(self.X_), parameter="final_selection_cv")
        return splits

    def _routed_split_params(self, cv, groups, other_cv):
        request = get_routing_for_object(cv)
        params = getattr(self, "_fit_params", {})
        if groups is not None:
            params = {**params, "groups": groups}
        router = MetadataRouter(owner=type(self).__name__).add(
            splitter=request, method_mapping=MethodMapping().add(caller="fit", callee="split")
        )
        routed = router.route_params(caller="fit", params=params).splitter.split
        if groups is not None and _split_groups_undeclared(request):
            if _custom_split_accepts_groups(cv):
                routed["groups"] = groups
            elif (
                _split_accepts_groups(getattr(cv, "split", None)) is False
                and _split_accepts_groups(getattr(other_cv, "split", None)) is not True
                and not self.get_metadata_routing().consumes("fit", ["groups"])
            ):
                # Keep an unsupported direct groups argument visible to the
                # caller when no active component can use it.
                routed["groups"] = groups
        return routed

    def _ensemble_cv_mask(self):
        if not isinstance(self.ensemble_sample_weight, (bool, np.bool_)):
            raise ValueError("ensemble_sample_weight must be a boolean")
        weights = getattr(self, "_fit_params", {}).get("sample_weight")
        if not self.ensemble_sample_weight or weights is None:
            return None
        weights = _check_sample_weight(weights, self.X_)
        if np.any(weights < 0):
            raise ValueError("Weighted ensembles require nonnegative sample_weight")
        included = weights > 0
        if not included.any():
            raise ValueError("Weighted ensembles require at least one positive sample_weight")
        return None if included.all() else included

    def _materialize_cv_splits(self, cv, *, classifier, copy_indices=True, other_cv=None):
        explicit = cv is not None and not isinstance(cv, Integral)
        iterable = (
            explicit
            and isinstance(cv, Iterable)
            and not isinstance(cv, str)
            and not hasattr(cv, "split")
        )
        fixed = (
            iterable
            or getattr(getattr(cv, "split", None), "__func__", None) is PredefinedSplit.split
        )
        included = self._ensemble_cv_mask()
        X, y = self.X_, self.y_
        if included is not None and not fixed:
            active = np.flatnonzero(included)
            X, y = _safe_split(self.estimator, X, y, active)
        if copy_indices and iterable:
            # check_cv consumes a raw fold iterable before its wrapper can yield it.
            folds = cv
        else:
            split = check_cv(cv, y, classifier=classifier).split
            groups = getattr(self, "groups_", None)
            groups_kwargs = {"groups": groups} if explicit and groups is not None else {}
            if (
                explicit
                and _routing_enabled()
                and getattr(self, "_route_candidate_groups", True)
                and (groups is not None or getattr(self, "_fit_params", None))
            ):
                groups_kwargs = self._routed_split_params(cv, groups, other_cv)
            elif (
                groups_kwargs
                and other_cv is not None
                and _split_accepts_groups(split) is False
                and _split_accepts_groups(getattr(other_cv, "split", None)) is True
            ):
                groups_kwargs = {}
            if included is not None and not fixed:
                groups_kwargs = _check_method_params(self.X_, groups_kwargs, indices=active)
            folds = split(X, y, **groups_kwargs)
            if (
                included is None
                and copy_indices
                and explicit
                and any(
                    type(cv) is splitter and getattr(split, "__func__", None) is method
                    for splitter, method in _NATIVE_CV_SPLIT_METHODS
                )
            ):
                # These splitters yield independent training and validation arrays.
                return list(folds)
        if included is not None:
            # Fixed selectors address the original data. Dynamic splitters return
            # indices into the in-bag subset. Map both back for native CV slicing.
            rows = np.arange(len(included)) if fixed else active

            def in_bag(selector):
                selected = _safe_indexing(rows, selector)
                return selected[included[selected]] if fixed else selected

            mapped = [(in_bag(train), in_bag(test)) for train, test in folds]
            if any(not train.size or not test.size for train, test in mapped):
                raise ValueError("Each CV fold needs positive-weight training and validation rows")
            return mapped
        # A caller-provided splitter can overwrite the previous split on next().
        # The splitters created from int/None already yield independent arrays.
        return list(map(deepcopy, folds)) if copy_indices and explicit else list(folds)

    def _score_final_candidate(self, params, cv_splits):
        local_estimator = self.estimator
        if hasattr(self, "space"):
            local_estimator = self._candidate_estimator(params)
            X = self.X_
        else:
            # As in feature search, cross_validate clones the template for each fold.
            mask = np.asarray(params["features"], dtype=bool)
            local_estimator = self._feature_estimator(local_estimator, mask)
            X = self._select_feature_columns(mask)

        self.fit_counts_["finalist_cv_calls"] += 1
        cv_results = self._cross_validate_candidate(
            local_estimator,
            X,
            cv_splits,
            n_jobs=self.n_jobs,
            return_train_score=False,
        )
        # An exception can interrupt dispatch, leaving the fold count unknown.
        self.fit_counts_["finalist_fold_fits"] += len(cv_splits)
        cv_scores = cv_results[f"test_{self.refit_metric}"]
        return _reported_score(score_mean(cv_scores)), cv_scores

    def _constant_cv_scores(self, score, n_splits, return_train_score):
        subsets = ("test", "train") if return_train_score else ("test",)
        return {
            f"{subset}_{metric}": np.full(n_splits, score)
            for metric in self.metrics_list
            for subset in subsets
        }

    def _cross_validate_candidate(self, estimator, X, splits, *, n_jobs, return_train_score):
        scorer, params = self._candidate_scoring_and_metadata(estimator)
        # cross_validate accepts an array-like y but excludes SciPy sparse objects
        # at its public boundary. Splitters and the final refit receive the sparse target.
        y = _SparseTargetRows(self.y_) if issparse(self.y_) else self.y_
        try:
            cv_results = cross_validate(
                estimator,
                X,
                y,
                cv=splits,
                scoring=scorer,
                n_jobs=n_jobs,
                pre_dispatch=self.pre_dispatch,
                error_score=self.error_score,
                return_train_score=return_train_score,
                params=params or None,
            )
        except ValueError as error:
            # cross_validate raises an aggregate error when every fold fails to fit.
            # Leave other errors (e.g. invalid metadata routing) to the caller.
            n_splits = len(splits)
            prefix = (
                f"\nAll the {n_splits} fits failed.\n"
                "It is very likely that your model is misconfigured.\n"
            )
            if self.error_score == "raise" or not str(error).startswith(prefix):
                raise
            warnings.warn(str(error).strip(), FitFailedWarning, stacklevel=2)
            return {
                "fit_time": None,
                "score_time": np.zeros(n_splits),
                **self._constant_cv_scores(np.nan, n_splits, return_train_score),
            }
        if callable(self.scoring):
            test_columns = {column for column in cv_results if column.startswith("test_")}
            if test_columns != {"test_score"}:
                raise ValueError(
                    "A callable passed as scoring must return a single numeric score per fold. "
                    "Pass a dictionary of named scorers to scoring for multiple metrics."
                )
        return cv_results

    def _group_metadata_request(self, *splitters):
        request = self._get_metadata_request()
        if request.fit.requests.get("groups") == WARN:
            if self.refit and self.final_selection:
                splitters += (self.final_selection_cv,)
            requested = False
            for cv in splitters:
                route = get_routing_for_object(cv)
                if route.consumes("split", ("groups",)) or (
                    _split_groups_undeclared(route) and _custom_split_accepts_groups(cv)
                ):
                    requested = True
                    break
            request.fit.add_request(param="groups", alias=requested)
        return request

    @property
    def _training_estimator(self):
        if getattr(self, "_training_template_changed", False):
            return self.estimator
        return getattr(self, "best_estimator_", self.estimator)

    def _supports_training(self, method):
        return self.refit and callable(getattr(self._training_estimator, method, None))

    @available_if(lambda self: self._supports_training("fit_predict"))
    @_with_sklearn_fit_callbacks
    def fit_predict(self, X, y=None, callbacks=None, groups=None, **params):
        """Search and return the winning estimator's predictions on its training data."""
        return self._fit_and_respond("fit_predict", X, y, callbacks, groups, params)

    def _fit_and_respond(self, method, X, y, callbacks, groups, params):
        fit_params = params
        if _routing_enabled() and (params or groups is not None):
            router = self.get_metadata_routing()
            if params:
                fit_params = process_routing(router, method, **params).candidate_cv.fit
            if (
                groups is not None
                and not self._group_metadata_request(self.cv).fit.requests.get("groups")
                and not router.consumes("fit", ["groups"])
                and router.consumes(method, ["groups"])
            ):
                # Only the winner's combined training method requested the groups.
                params = {**params, "groups": groups}
                groups = None
        return self._fit_search(
            X, y, callbacks, groups, fit_params, method=method, winner_params=params
        )

    @staticmethod
    def _add_training_winner(router, estimator, methods):
        mapping = MethodMapping()
        for method in methods:
            if method == "fit_transform" and not callable(getattr(estimator, method, None)):
                mapping.add(caller=method, callee="fit").add(caller=method, callee="transform")
            else:
                mapping.add(caller=method, callee=method)
        return router.add(winner=estimator, method_mapping=mapping)

    def _fit_winner_response(self, method, estimator, X, targets, params):
        if _routing_enabled() and (params or self.groups_ is not None):
            router = self._add_training_winner(
                MetadataRouter(owner=type(self).__name__), estimator, (method,)
            )
            # CV-only metadata was consumed during evaluation. Validate the
            # remaining keys against the actual winner, which can differ from the template.
            winner_only = {
                key: value for key, value in params.items() if key not in self._fit_params
            }
            router.validate_metadata(method=method, params=winner_only)
            if self.groups_ is not None and self._route_candidate_groups:
                params = {**params, "groups": self.groups_}
            requested = _training_metadata_names(router, method)
            params = {
                key: value
                for key, value in params.items()
                if key in requested or key in winner_only
            }
            routed = router.route_params(caller=method, params=params).winner
        else:
            routed = {method: params, "fit": params, "transform": {}}
        if method == "fit_transform" and not callable(getattr(estimator, method, None)):
            estimator.fit(X, *targets, **routed["fit"])
            return estimator.transform(X, **routed["transform"])
        return getattr(estimator, method)(X, *targets, **routed[method])

    def _add_training_routing(self, router, methods):
        methods = [method for method in methods if hasattr(self, method)]
        if methods:
            # Candidates always use ordinary fit and score, even when the final
            # full-data refit requests training-specific predictions or transforms.
            mapping = MethodMapping()
            for method in methods:
                mapping.add(caller=method, callee="fit")
            router = get_routing_for_object(router).add(candidate_cv=router, method_mapping=mapping)
            self._add_training_winner(router, self._training_estimator, methods)
        return router

    def _fit_metadata_router(self, estimator, scorer):
        if isinstance(scorer, dict):
            scorer = _MultimetricScorer(scorers=scorer)
        return (
            MetadataRouter(owner=type(self).__name__)
            .add(
                estimator=estimator,
                method_mapping=MethodMapping()
                .add(caller="fit", callee="fit")
                .add(caller="fit_transform", callee="fit"),
            )
            .add(
                scorer=scorer,
                method_mapping=MethodMapping()
                .add(caller="fit", callee="score")
                .add(caller="fit_transform", callee="score"),
            )
        )

    def _add_split_metadata(self, router):
        splitters = {"search_cv": self.cv}
        if self.refit and self.final_selection:
            splitters["finalist_cv"] = self.final_selection_cv
        mapping = MethodMapping().add(caller="fit", callee="split")
        if hasattr(self, "fit_transform"):
            mapping.add(caller="fit_transform", callee="split")
        for name, cv in splitters.items():
            if not hasattr(cv, "get_metadata_routing"):
                continue
            request = get_routing_for_object(cv)
            _exclude_owned_metadata(request, "split", "groups")
            router.add(method_mapping=mapping, **{name: request})
        return router

    def _candidate_scoring_and_metadata(self, estimator, *, refit=False):
        scorer = self.scorer_
        params = getattr(self, "_fit_params", {})
        groups = getattr(self, "groups_", None)
        route_groups = getattr(self, "_route_candidate_groups", True)
        if not route_groups:
            groups = None
        if not _routing_enabled() or (groups is None and not params):
            return scorer, params
        if self.ensemble_sample_weight and params.get("sample_weight") is not None:
            # Bagging sends the full dataset when any child requests weights.
            # A scorer-only request would otherwise refit on out-of-bag rows.
            receiver = self._fit_metadata_router(estimator, None)
            weights = {"sample_weight": params["sample_weight"]}
            if not receiver.route_params(caller="fit", params=weights).estimator.fit:
                raise ValueError(
                    "ensemble_sample_weight=True requires the estimator's fit to request "
                    "sample_weight when metadata routing is enabled."
                )
        split_router = None
        if route_groups and params:
            splits = self._add_split_metadata(MetadataRouter(owner=type(self).__name__))
            if splits.consumes("fit", params):
                split_router = splits
        if groups is None and split_router is None and not refit:
            return scorer, params
        if (
            (groups is not None or split_router is not None)
            and self.scoring is None
            and scorer is not _default_outlier_scorer
        ):
            # The default scorer gets its metadata requests from the estimator.
            # A candidate can replace a pipeline step that owns those requests.
            candidate_scorer = check_scoring(estimator, allow_none=True)
            if candidate_scorer is not None:
                scorer = candidate_scorer
        router = self._fit_metadata_router(estimator, scorer)
        if split_router is not None:
            split_router.add(
                candidate=router, method_mapping=MethodMapping().add(caller="fit", callee="fit")
            )
            params = process_routing(split_router, "fit", **params).candidate.fit
        if groups is not None:
            # The search also consumes groups for its own splitters. Forward them
            # to cross_validate only when a candidate or scorer needs them.
            routed = router.route_params(caller="fit", params={"groups": groups})
            if routed.estimator.fit or routed.scorer.score:
                check_consistent_length(self.X_, groups)
                params = {**params, "groups": groups}
        if refit and params:
            params = process_routing(router, "fit", **params).estimator.fit
        return scorer, params

    def _add_response_routing(self, router, *, transform=False):
        if not self.refit:
            return router
        estimator = getattr(self, "best_estimator_", self.estimator)
        routes = {
            "predictor": ("predict", "predict_proba", "predict_log_proba", "decision_function")
        }
        if transform:
            routes["transformer"] = ("transform", "inverse_transform")
        for receiver, methods in routes.items():
            mapping = MethodMapping()
            for method in methods:
                if callable(getattr(estimator, method, None)):
                    mapping.add(caller=method, callee=method)
            router.add(method_mapping=mapping, **{receiver: estimator})
        return router

    def _call_refitted_estimator(self, method, receiver, X, params):
        if params and _routing_enabled():
            params = process_routing(self, method, **params)[receiver][method]
        return getattr(self.best_estimator_, method)(X, **params)

    @contextmanager
    def _measure_refit(self):
        started = time.perf_counter()
        try:
            yield
        except (Exception, KeyboardInterrupt):
            self.refit_failure_time_ = time.perf_counter() - started
            raise
        else:
            self.refit_time_ = time.perf_counter() - started
            self.fit_counts_["refit_fits"] = 1

    def _target_args(self, y):
        if y is None and getattr(self, "y_", ()) is None:
            return ()
        return (y,)

    def _set_search_splits(self, checkpoint, optimizer, runtime):
        if issparse(self.y_):
            # Match GridSearchCV's row-indexable target for splits, fits and scorers.
            self.y_ = self.y_.tocsr()
        outlier = _is_outlier_detector(self.estimator)
        self._copy_cv_indices = checkpoint is None or runtime.get("copy_cv_indices", False)
        self._save_outlier_cv_splits = (
            outlier and self.cv is not None and not isinstance(self.cv, int)
        )
        parameter = "cv"
        if checkpoint is not None and optimizer is not None:
            splits = checkpoint["cv_splits"]
            parameter = "checkpoint cv_splits"
        elif "search_cv_splits" in runtime:
            splits = runtime["search_cv_splits"]
            parameter = "checkpoint search_cv_splits"
        elif "outlier_cv_splits" in runtime:
            splits = runtime["outlier_cv_splits"]
            parameter = "checkpoint outlier_cv_splits"
        else:
            cv = self.cv
            if checkpoint is not None and self._save_outlier_cv_splits:
                # Historical DEAP outlier searches used five-fold KFold for
                # explicit CV. Continue with the folds that produced the scores.
                cv = None
            splits = self._materialize_cv_splits(
                cv,
                classifier=not outlier and _is_classifier(self.estimator),
                copy_indices=self._copy_cv_indices,
                other_cv=self.final_selection_cv if self.refit and self.final_selection else None,
            )
            if cv is not None and not isinstance(cv, Integral):
                _validate_explicit_folds(splits, _num_samples(self.X_), parameter="cv")
            # Keep the historical fold materialization for old DEAP checkpoints,
            # whose rows may already contain scores from aliased indices.
            if not self._copy_cv_indices and self.final_selection == "reuse_folds":
                splits = deepcopy(splits)
        if parameter != "cv":
            if not isinstance(splits, (list, tuple)):
                raise ValueError(f"{parameter} must contain materialized train/test splits.")
            _validate_explicit_folds(splits, _num_samples(self.X_), parameter=parameter)
        self.n_splits_ = _cv_split_count(splits, parameter)
        self._cv_splits = splits

    @staticmethod
    def _same_fold(final, search, n_samples):
        final_train, final_test = final
        search_train, search_test = search
        for final_rows, search_rows in ((final_train, search_train), (final_test, search_test)):
            if not (_is_plain_fold_selector(final_rows) and _is_plain_fold_selector(search_rows)):
                # Array coercion can hide a custom container's actual indexing behavior.
                return False
            shared_selector = final_rows is search_rows
            first = np.asarray(final_rows)
            second = first if shared_selector else np.asarray(search_rows)
            if (
                first.ndim != 1
                or second.ndim != 1
                or first.dtype.kind not in "biu"
                or second.dtype.kind not in "biu"
            ):
                return False
            if not shared_selector:
                for rows, indices in ((final_rows, first), (search_rows, second)):
                    if (
                        type(rows) in (list, tuple)
                        and indices.dtype.kind in "iu"
                        and any(
                            type(rows[index]) in (bool, np.bool_)
                            for index in np.flatnonzero((indices == 0) | (indices == 1))
                        )
                    ):
                        # sklearn may index a mixed sequence differently from its array.
                        return False
            first_is_mask = first.dtype.kind == "b"
            if first_is_mask == (second.dtype.kind == "b"):
                if first is second or np.array_equal(first, second):
                    continue
                if first_is_mask:
                    return False
            if n_samples is None:
                return False
            first = _matching_row_indices(first, n_samples)
            second = _matching_row_indices(second, n_samples)
            if (first.dtype.kind == "b") != (second.dtype.kind == "b") or not np.array_equal(
                first, second
            ):
                return False
        return True

    @staticmethod
    def _test_indices_key(fold, n_samples):
        _, test = fold
        if not _is_plain_fold_selector(test):
            return None
        test = np.asarray(test)
        if test.ndim != 1 or test.dtype.kind not in "biu":
            return None
        if test.dtype.kind == "b":
            test = _matching_row_indices(test, n_samples)
        key = (test.dtype.kind == "b", test.size)
        if not test.size:
            return key
        first, last = int(test[0]), int(test[-1])
        if n_samples is not None:
            if -n_samples <= first < 0:
                first += n_samples
            if -n_samples <= last < 0:
                last += n_samples
        return (*key, first, last)

    def _matching_search_folds(self, final_splits):
        search_splits = self._cv_splits
        if final_splits is search_splits:
            return {
                index: index
                for index, fold in enumerate(search_splits)
                if self._same_fold(fold, fold, None)
            }

        # If the fold sequence is unchanged, retain each score at its original
        # position. Identical selectors can occur more than once in a sequence.
        n_samples = _num_samples(self.X_)
        if len(final_splits) == len(search_splits) and all(
            self._same_fold(final, search, n_samples)
            for final, search in zip(final_splits, search_splits, strict=True)
        ):
            return {index: index for index in range(len(search_splits))}

        # Across different sequences, the key narrows the candidates. Verify
        # the ordered training and validation indices before reusing a score.
        sources = {}
        for index, fold in enumerate(search_splits):
            key = self._test_indices_key(fold, n_samples)
            if key is not None:
                sources.setdefault(key, {})[index] = None

        reused = {}
        for position, fold in enumerate(final_splits):
            key = self._test_indices_key(fold, n_samples)
            candidates = sources.get(key, ())
            for source in candidates:
                if self._same_fold(fold, search_splits[source], n_samples):
                    break
            else:
                continue
            reused[position] = source
            if len(candidates) > 1:
                # Cycle through matching occurrences in their search order.
                candidates[source] = candidates.pop(source)
        return reused

    def _score_final_folds(self, index, params, splits, reused, missing, *, full_order=None):
        if full_order is not None:
            # A complete set of matches retains the folds that determined the
            # score dtype, including mixed integers promoted to floats.
            values = np.asarray(candidate_records(self)[index][f"test_{self.refit_metric}"])
            values = values[full_order]
            return _reported_score(score_mean(values)), values, len(splits)

        scores = [None] * len(splits)
        for position, source in reused.items():
            scores[position] = self.cv_results_[f"split{source}_test_{self.refit_metric}"][index]

        fresh = ()
        recover_matches = False
        safe_to_combine = bool(reused) and _can_combine_fold_scores(scores[i] for i in reused)
        if safe_to_combine:
            fresh = self._score_final_candidate(params, missing)[1] if missing else ()
            small_fresh = _can_combine_fold_scores(fresh)
            combine_fresh = small_fresh
            double = np.dtype(float)
            if (
                not combine_fresh
                and fresh.dtype.kind == "f"
                and fresh.dtype.itemsize >= double.itemsize
            ):
                # Small integers and values stored as double or wider are
                # exact. Reuse them if they cannot widen the type established
                # by the new folds.
                search_scores = candidate_records(self)[index][f"test_{self.refit_metric}"]
                search_dtype = np.asarray(search_scores).dtype
                combine_fresh = search_dtype.kind in "biu" or search_dtype in (double, fresh.dtype)
            # A saved fractional value (or NaN) requires floating-point
            # aggregation. Large new integers round as they would in fresh CV.
            if combine_fresh or (
                fresh.dtype.kind in "iu"
                and any(
                    type(score) in (float, np.float64) and not score.is_integer()
                    for score in scores
                )
            ):
                remaining = iter(fresh)
                ordered = np.asarray(
                    [next(remaining) if score is None else score for score in scores]
                )
                if _has_fold_dtype_evidence(ordered.dtype, fresh, (scores[i] for i in reused)):
                    return _reported_score(score_mean(ordered)), ordered, len(reused)
            # A multi-fold unsigned group can hide Boolean scores. A double
            # group can hide rounded integers unless all values are small.
            recover_matches = bool(missing) and (
                fresh.dtype.kind in "bi"
                or (fresh.dtype.kind == "u" and len(fresh) == 1)
                or (fresh.dtype == double and small_fresh)
            )
        if reused and (
            not missing
            or not safe_to_combine
            or recover_matches
            or np.asarray(fresh).dtype.kind in "biu"
        ):
            values = np.asarray(candidate_records(self)[index][f"test_{self.refit_metric}"])
            if not missing and values.dtype.kind == "f":
                saved = values[[reused[i] for i in range(len(splits))]]
                # Integer scores cannot have produced a finite value strictly
                # beyond the uint64 range in a floating-point NumPy array.
                # For extended precision, require a retained value that
                # also cannot have come from a double promoted during search.
                if any(
                    np.isfinite(score)
                    and abs(score) > 2.0**64
                    and (saved.dtype == np.dtype(float) or score != float(score))
                    for score in saved
                ):
                    return _reported_score(score_mean(saved)), saved, len(splits)
            if values.dtype.kind in "iu":
                # The search array retains exact integers. Infer the result dtype
                # with the fresh scores just as CV does when gathering all folds.
                if missing and not safe_to_combine:
                    fresh = self._score_final_candidate(params, missing)[1]
                fresh = np.asarray(fresh)
                # Object results can expose scalar types lost in the search array.
                if fresh.dtype.kind in "biuf":
                    remaining = iter(fresh.tolist())
                    ordered = np.asarray(
                        [
                            int(values[reused[i]]) if i in reused else next(remaining)
                            for i in range(len(splits))
                        ]
                    )
                    return _reported_score(score_mean(ordered)), ordered, len(reused)
            if recover_matches and values.dtype.kind == "f":
                # The new fold scores are exact. Refit only the matching
                # folds to recover the types hidden by promotion during search.
                matched_splits = [fold for i, fold in enumerate(splits) if i in reused]
                recovered = self._score_final_candidate(params, matched_splits)[1]
                if recovered.dtype.kind in "biuf" and _can_combine_fold_scores(recovered):
                    # Infer the common dtype from scalars in finalist order,
                    # as cross_validate does when gathering the scores.
                    matched_scores = iter(recovered.tolist())
                    new_scores = iter(fresh.tolist())
                    ordered = np.asarray(
                        [
                            next(matched_scores) if i in reused else next(new_scores)
                            for i in range(len(splits))
                        ]
                    )
                    if ordered.dtype.kind in "biuf":
                        return _reported_score(score_mean(ordered)), ordered, 0
        score, values = self._score_final_candidate(params, splits)
        return score, values, 0

    def _validate_optimization_settings(self):
        _validate_optimizer_control(
            self.local_search_top_k,
            self.local_search_steps,
            self.local_search_radius,
            self.diversity_threshold,
            self.diversity_stagnation_generations,
            self.diversity_mutation_boost,
            self.random_immigrants_fraction,
            self.sharing_radius,
            self.sharing_alpha,
            self.selection_pressure_min,
            self.selection_pressure_max,
            self.offspring_diversity_retries,
        )

    def _validate_final_selection_mode(self):
        self._validate_final_selection_top_k()
        if callable(self.refit) and self.final_selection:
            raise ValueError("Callable refit requires final_selection=False")
        if isinstance(self.final_selection, str):
            if self.final_selection != "reuse_folds":
                raise ValueError("final_selection must be False, True, or 'reuse_folds'")
            if self.error_score != "raise":
                raise ValueError("final_selection='reuse_folds' requires error_score='raise'")

        cv = self.final_selection_cv
        if not self.refit or not self.final_selection or cv is None:
            return
        if isinstance(cv, Integral):
            if not 2 <= int(cv) <= _num_samples(self.X_):
                raise ValueError("final_selection_cv must be between 2 and the number of samples")
        elif isinstance(cv, (str, bytes)) or (
            not callable(getattr(cv, "split", None)) and not isinstance(cv, Iterable)
        ):
            raise ValueError(
                "final_selection_cv must be an integer, a splitter, or a fold iterable"
            )
        elif type(cv) in (list, tuple):
            _cv_split_count(cv, "final_selection_cv")
            _validate_explicit_folds(cv, _num_samples(self.X_), parameter="final_selection_cv")

    def _select_final_candidate(self, *, allow_fold_reuse=True, original_best_index=None):
        indices = self._top_candidate_indices() if self.final_selection else None
        if indices is not None:
            original_best_index = int(indices[0])
        elif original_best_index is None:
            original_best_index = self._best_ranked_index()
        original_best_score = _reported_score(
            self.cv_results_[f"mean_test_{self.refit_metric}"][original_best_index]
        )
        original_best_params = self._candidate_params_from_index(original_best_index)

        self.final_selection_results_ = {
            "enabled": bool(self.final_selection),
            "top_k": 1,
            "cv": self.final_selection_cv,
            "original_best_index": original_best_index,
            "original_best_score": original_best_score,
            "original_best_params": original_best_params,
            "selected_index": original_best_index,
            "selected_score": original_best_score,
            "selected_params": original_best_params,
            "changed": False,
            "candidates": [],
            "time_seconds": 0.0,
        }

        if callable(self.refit):
            selected_index = self.refit(self.cv_results_)
            if isinstance(selected_index, (bool, np.bool_)) or not isinstance(
                selected_index, Integral
            ):
                raise TypeError("refit callable must return an integer index into cv_results_")
            if not 0 <= selected_index < len(self.cv_results_[f"rank_test_{self.refit_metric}"]):
                raise IndexError("refit callable returned an index outside cv_results_")
            selected_index = int(selected_index)
            skipped = self.cv_results_.get("skipped_invalid_mask")
            if skipped is not None and skipped[selected_index]:
                raise ValueError("refit callable selected a skipped feature mask")
            selected_params = self._candidate_params_from_index(selected_index)
            self.final_selection_results_.update(
                selected_index=selected_index,
                selected_score=_reported_score(
                    self.cv_results_[f"mean_test_{self.refit_metric}"][selected_index]
                ),
                selected_params=selected_params,
                changed=selected_index != original_best_index,
            )
            return selected_index, None, selected_params

        if not self.final_selection:
            return original_best_index, original_best_score, original_best_params

        candidate_results = []
        selection = self.final_selection_results_
        selection.update(
            top_k=self.final_selection_top_k,
            selected_index=None,
            selected_score=None,
            selected_params=None,
            candidates=candidate_results,
        )
        started_at = time.perf_counter()
        try:
            cv_splits = self._final_selection_splits()
            reused = (
                self._matching_search_folds(cv_splits)
                if self.final_selection == "reuse_folds" and allow_fold_reuse
                else {}
            )
            missing = [fold for position, fold in enumerate(cv_splits) if position not in reused]
            full_order = None
            if reused and len(reused) == len(self._cv_splits) == len(cv_splits):
                if all(position == source for position, source in reused.items()):
                    full_order = slice(None)
                elif len(set(reused.values())) == len(cv_splits):
                    full_order = np.fromiter(
                        (reused[position] for position in range(len(cv_splits))),
                        dtype=np.intp,
                        count=len(cv_splits),
                    )
            counts = self.fit_counts_
            for index in indices:
                params = self._candidate_params_from_index(index)
                previous_calls = counts["finalist_cv_calls"]
                previous_fits = counts["finalist_fold_fits"]
                try:
                    score, cv_scores, reuse_count = self._score_final_folds(
                        index, params, cv_splits, reused, missing, full_order=full_order
                    )
                except (Exception, KeyboardInterrupt):
                    selection["failed_candidate"] = {
                        "index": int(index),
                        "cv_calls": counts["finalist_cv_calls"] - previous_calls,
                        "fold_fits": counts["finalist_fold_fits"] - previous_fits,
                        "params": params,
                    }
                    raise
                counts["finalist_reused_folds"] += reuse_count
                candidate_results.append(
                    {
                        "index": int(index),
                        "original_score": _reported_score(
                            self.cv_results_[f"mean_test_{self.refit_metric}"][index]
                        ),
                        "score": score,
                        "cv_scores": cv_scores.tolist(),
                        "cv_calls": counts["finalist_cv_calls"] - previous_calls,
                        "fold_fits": counts["finalist_fold_fits"] - previous_fits,
                        "reused_folds": reuse_count,
                        "params": params,
                    }
                )
            valid_results = [item for item in candidate_results if np.isfinite(item["score"])]
            if not valid_results:
                raise ValueError("All final-selection candidates produced non-finite scores")
            direction = -1 if self.criteria == "min" else 1
            selected = max(
                valid_results,
                key=lambda item: (
                    direction * item["score"],
                    -sum(item["params"]["features"]) if not hasattr(self, "space") else 0,
                ),
            )
        except (Exception, KeyboardInterrupt):
            selection["failed"] = True
            raise
        finally:
            selection["time_seconds"] = time.perf_counter() - started_at

        selected_index = selected["index"]
        selected_score = selected["score"]
        selected_params = selected["params"]

        selection.update(
            selected_index=selected_index,
            selected_score=selected_score,
            selected_params=selected_params,
            changed=selected_index != original_best_index,
        )

        return selected_index, selected_score, selected_params


class GASearchCV(_FinalSelectionMixin, GeneticEstimatorMixin, BaseSearchCV):
    """
    Evolutionary optimization over hyperparameters.

    GASearchCV implements a "fit" and a "score" method.
    After refitting, prediction and transformation methods are available
    when the selected estimator implements them.
    The parameters of the estimator used to apply these methods are optimized
    by cross-validated search over parameter settings.

    Parameters
    ----------
    estimator : estimator object, default=None
        A cloneable estimator implementing ``fit``. Transformers and clusterers
        can be optimized using their own score or an explicit scoring callable.
        Template to clone for candidate evaluation and final refit. The supplied
        object is not fitted or modified; the fitted winner is ``best_estimator_``.

    cv : int, cross-validation generator or an iterable, default=None
        Determines the cross-validation splitting strategy.
        Possible inputs for cv are:

        - None, to use the default 5-fold cross validation,
        - int, to specify the number of folds in a `(Stratified)KFold`,
        - CV splitter,
        - An iterable yielding at least one (train, test) split as arrays of indices.

        For int/None inputs, if the estimator is a classifier and ``y`` is
        either binary or multiclass, :class:`StratifiedKFold` is used. In all
        other cases, :class:`KFold` is used. These splitters are instantiated
        with `shuffle=False` so the splits will be the same across calls.

    param_grid : dict, default=None
        Grid with the parameters to tune, expects keys a valid name
        of hyperparameter based on the estimator selected and as values
        one of :class:`~sklearn_genetic.space.Integer` ,
        :class:`~sklearn_genetic.space.Categorical`
        :class:`~sklearn_genetic.space.Continuous` classes.
        At least two parameters are advised to be provided in order to successfully make
        an optimization routine.

    population_size : int, default=10
        Size of the initial population to sample generated individuals.

    evolution_config : :class:`~sklearn_genetic.config.EvolutionConfig`, default=None
        Optional grouped configuration for core genetic algorithm controls such
        as population size, generation count, crossover, mutation, tournament
        size, elitism, hall-of-fame size, criteria, and algorithm.

    population_config : :class:`~sklearn_genetic.config.PopulationConfig`, default=None
        Optional grouped configuration for initial population behavior,
        including ``initializer`` and ``warm_start_configs``.

    runtime_config : :class:`~sklearn_genetic.config.RuntimeConfig`, default=None
        Optional grouped configuration for parallelism, caching, train-score
        collection, error handling, and verbose output.

    optimization_config : :class:`~sklearn_genetic.config.OptimizationConfig`, default=None
        Optional grouped configuration for local refinement, diversity control,
        adaptive selection, fitness sharing, and robust final selection.

    population_initializer : {'smart', 'random'}, default='smart'
        Strategy used to generate the initial population. ``'smart'`` combines
        valid warm-start configurations, valid estimator defaults, Latin
        hypercube sampling for numeric dimensions, independently shuffled
        categorical strata across the full domain, and duplicate avoidance.
        ``'random'`` uses the previous random
        sampling behavior.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the search. When set, it seeds every
        stochastic step from a single place at ``fit`` time — population
        initialization (including the Latin hypercube sampler), mutation,
        crossover, and random immigrants — so repeated fits give identical
        results without manually seeding the global ``random`` / ``numpy`` RNGs.
        ``None`` keeps the default non-deterministic behaviour.

    generations : int, default=40
        Maximum number of generations. With caching enabled, evolution can
        stop earlier once every configuration in a finite space has been
        observed by the current run.

    crossover_probability : float or a Scheduler, default=0.8
        Probability of crossover operation between two individuals.

    mutation_probability : float or a Scheduler, default=0.1
        Probability of child mutation.

    tournament_size : int, default=3
        Number of individuals to perform tournament selection.

    elitism : bool, default=True
        If True takes the *tournament_size* best solution to the next generation.

    scoring : str, callable, list, tuple or dict, default=None
        Strategy to evaluate the performance of the cross-validated model on
        the test set.
        If `scoring` represents a single score, one can use:

        - a single string;
        - a callable that returns a single value.

        If `scoring` represents multiple scores, one can use:

        - a list or tuple of unique strings;
        - a dictionary mapping metric names to scorer strings or callables.

    n_jobs : int, default=None
        Number of jobs to run in parallel. Candidate evaluations in each
        generation are parallelized when possible; each candidate then runs
        cross-validation sequentially to avoid nested parallelism.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. ``0`` raises an error at fit time.

    parallel_backend : {'auto', 'population', 'cv'}, default='auto'
        Controls where ``n_jobs`` parallelism is applied during ``fit``.
        ``'auto'`` and ``'population'`` evaluate unique candidates in each
        generation in parallel when possible. ``'cv'`` keeps candidate
        evaluation serial and passes ``n_jobs`` to each candidate's
        cross-validation call.

    local_search : bool, default=False
        If ``True``, run a short local refinement phase around the current
        hall-of-fame individuals after the genetic search finishes.

    local_search_top_k : int, default=1
        Number of hall-of-fame individuals used as local-search seeds.

    local_search_steps : int, default=1
        Number of sequential refinement steps. Each step evaluates one
        neighbor per current elite and uses accepted improvements in the next
        step. Independent elites can be evaluated in parallel within a step.

    local_search_radius : float, default=0.1
        Fraction of the search range used to sample local numeric neighbors.
        For categorical parameters, a different category is sampled.

    diversity_control : bool, default=True
        If ``True``, monitor diversity and stagnation to boost mutation,
        replace duplicate candidates, and inject random immigrants.

    adaptive_selection : bool, default=False
        If ``True``, adapt tournament size from generation telemetry. Selection
        pressure is reduced when diversity is low or the search is stagnant,
        and slightly increased when the population is improving with enough
        diversity.

    selection_pressure_min : int, default=2
        Minimum tournament size used by adaptive selection.

    selection_pressure_max : int, default=None
        Maximum tournament size used by adaptive selection. If ``None``, the
        maximum is one larger than ``tournament_size``.

    offspring_diversity_retries : int, default=0
        Number of retries used when replacing duplicate or parent-matching
        offspring with new random candidates. DEAP hyperparameter mutation can also
        retry on other variable dimensions after a parent copy or cache hit. With
        caching and a multi-parameter space, mu/lambda algorithms can retain the
        unscored crossover sibling when the first child is already cached.

    diversity_threshold : float, default=0.25
        Diversity value below which diversity control can trigger.

    diversity_stagnation_generations : int, default=5
        Number of stagnant generations after which diversity control can
        inject random immigrants.

    diversity_mutation_boost : float, default=2.0
        Multiplicative boost applied to mutation probability when diversity
        control triggers. The boosted value is capped to DEAP's valid range.

    random_immigrants_fraction : float, default=0.1
        Fraction of offspring replaced by random immigrants when diversity
        control triggers.

    fitness_sharing : bool, default=False
        If ``True``, temporarily penalize candidates in crowded niches during
        selection. Raw cross-validation scores and ``cv_results_`` are not
        modified.

    sharing_radius : float, default=0.2
        Normalized distance below which two individuals are considered part of
        the same niche for fitness sharing.

    sharing_alpha : float, default=1.0
        Shape parameter that controls how quickly sharing pressure decreases
        with distance inside ``sharing_radius``.

    final_selection : bool or {"reuse_folds"}, default=False
        If ``True``, re-evaluate the top ``final_selection_top_k`` candidates
        after the GA finishes and select ``best_params_`` from those robust
        final scores before refitting.

        For deterministic estimators and scoring, set to ``"reuse_folds"`` with
        ``error_score="raise"`` to reuse identical training and validation splits
        from the same search. Resumed searches evaluate finalists afresh.

    final_selection_top_k : int, default=3
        Number of top candidates from the original GA ``cv_results_`` to
        re-evaluate during final selection.

    final_selection_cv : int, cross-validation splitter or iterable, default=None
        Cross-validation strategy used for final selection. If ``None``, the
        same CV splits used during the GA are reused. An explicit non-None
        value takes precedence over ``optimization_config.final_selection_cv``.

    verbose : bool, default=True
        If ``True``, shows the metrics on the optimization routine.

    keep_top_k : int, default=1
        Number of best solutions to keep in the hof object. If a callback stops the algorithm before k iterations,
        it will return only one set of parameters per iteration.

    criteria : {'max', 'min'} , default='max'
        ``max`` if a higher scoring metric is better, ``min`` otherwise.

    optimizer_backend : str or callable, default="deap"
        Keyword-only engine selector. Use ``"deap"`` (default), ``"scipy"``,
        ``"nevergrad"``, ``"cmaes"``, ``"pymoo"``, an installed optimizer entry
        point or a callable implementing ``sklearn_genetic.backends.Optimizer``.
        Install the corresponding extra for each alternative engine. The
        estimator owns CV, caching and refit. ``parallel_backend`` controls
        evaluation parallelism. DEAP-specific variation controls require DEAP.

    algorithm : str, default='eaMuPlusLambda'
        One of ``eaMuPlusLambda``, ``eaMuCommaLambda``, ``eaSimple``, or
        ``eaDifferentialEvolution``. Differential evolution uses deferred
        rand/1/bin trials with scale 0.8 and requires population_size >= 4.
        Each generation proposes one trial per parent and retains the better
        weighted fitness (the parent on ties). Numeric differences respect
        logarithmic spaces; categorical values come from donors, and feature
        masks use binary decoding followed by feature-count repair.
        crossover_probability controls trial coordinates; mutation_probability
        adds the existing mutation operator. Tournament selection, elitism,
        adaptive_selection and fitness_sharing apply only to the other three
        algorithms. Local refinement and diversity recovery remain available.

    refit : bool, str or callable, default=True
        Refit the selected candidate on the whole dataset. For multi-metric
        scoring, a scorer name guides the search and ranks candidates.
        Use ``False`` to skip finalist validation and the full-data fit.
        The selected search row and its score remain available.
        With ``final_selection=False``, a callable can select the candidate
        by returning an integer row index from ``cv_results_``. For multiple
        metrics and a callable refit, set ``objective_metric`` to guide the
        search and to choose the metric returned by ``score``.

    objective_metric : str or None, default=None
        Keyword-only name of the scorer that guides a multi-metric search
        with ``refit=False`` or callable ``refit``. With a named ``refit``,
        either omit this option or use the same scorer name.

    ensemble_sample_weight : bool, default=False
        Expose the wrapped estimator's weighted fit to AdaBoost and bagging.
        With bare ``sample_weight``, candidate and finalist folds exclude
        zero-weight observations. The final refit receives all rows and weights.

    pre_dispatch : int or str, default='2*n_jobs'
        Controls the number of jobs that get dispatched during parallel
        execution. Reducing this number can be useful to avoid an
        explosion of memory consumption when more jobs get dispatched
        than CPUs can process. This parameter can be ``None`` to dispatch all
        jobs immediately, an integer number of total jobs to spawn, or a string
        expression as a function of ``n_jobs``, such as ``'2*n_jobs'``.

    error_score : 'raise' or numeric, default=np.nan
        Replacement score when estimator fitting fails on a CV fold. With a
        numeric value, a candidate that fails every fold emits
        ``FitFailedWarning`` and ranks last with ``NaN`` scores.
        Set to ``'raise'`` to propagate the original exception.

    return_train_score: bool, default=False
        If ``False``, the ``cv_results_`` attribute will not include training
        scores.
        Computing training scores is used to get insights on how different
        parameter settings impact the overfitting/underfitting trade-off.
        However computing the scores on the training set can be computationally
        expensive and is not strictly required to select the parameters that
        yield the best generalization performance.

    log_config : :class:`~sklearn_genetic.mlflow.MLflowConfig`, default = None
        Configuration to log metrics and models to mlflow, of None,
        no mlflow logging will be performed

    use_cache: bool, default=True
        If set to true it will avoid to re-evaluating solutions that have already seen,
        otherwise it will always evaluate the solutions to get the performance metrics

    Attributes
    ----------
    fit_counts_ : dict
        Search CV calls and fold fits, finalist CV calls and fresh or reused
        folds, and full-data refits in the most recent fit. On checkpoint resume
        the fresh work excludes evaluations restored from the checkpoint.

    search_time_ : float
        Elapsed seconds of the optimizer run in the most recent fit, including
        initial population setup, candidate evaluation, and callbacks. Available
        after the optimizer returns or raises.

    search_space_exhausted_ : bool
        Whether the search covered a finite search space at a generation
        boundary. Requires ``use_cache=True``. SciPy, Nevergrad, CatCMAwM and
        pymoo count completed generations of an exact resume and check
        coverage when finalist selection is off or ``refit=False``.

    logbook : :class:`DEAP.tools.Logbook`
        Compatibility view of per-candidate evaluation records. Shared-runtime
        engines construct the DEAP view when this attribute is accessed.
    history : dict
        Dictionary with one list per generation. It includes ``gen``,
        ``fitness``, ``fitness_std``, ``fitness_best``, ``fitness_max``, ``fitness_min``,
        population diversity fields, stagnation fields, optimizer-control
        telemetry, and local-refinement telemetry.

    cv_results_ : dict of numpy (masked) ndarrays
        A dict with keys as column headers and values as columns, that can be
        imported into a pandas ``DataFrame``.
    best_estimator_ : estimator
        Estimator that was chosen by the search, i.e. estimator
        which gave highest score
        on the left out data. Not available if ``refit=False``.
    best_params_ : dict
        Parameters from the selected row of ``cv_results_``.
    best_index_ : int
        Row in ``cv_results_`` for the selected candidate, including with
        ``refit=False``.
    best_score_ : float or numpy.floating
        Mean objective score of the selected candidate. Uses the finalist
        score when finalist validation runs. With callable refit, read the
        objective score from the selected row of ``cv_results_``.
    scorer_ : function or a dict
        Scorer function used on the held out data to choose the best
        parameters for the model.
    n_splits_ : int
        The number of cross-validation splits (folds/iterations).
    refit_time_ : float
        Elapsed seconds of a successful full-data refit.
    refit_failure_time_ : float
        Elapsed seconds of the full-data refit phase when it raises.
    fit_stats_ : dict
        Counters collected during the last ``fit`` call. Includes evaluated
        candidates, unique candidates, cross-validation calls, cache hits,
        duplicate candidates, skipped invalid candidates, and population-level
        parallel/serial batch counts.
    """

    space = _RuntimeAttribute("_space")

    def __init__(
        self,
        estimator,
        cv=3,
        param_grid=None,
        scoring=None,
        population_size=50,
        generations=80,
        crossover_probability=0.8,
        mutation_probability=0.1,
        tournament_size=3,
        elitism=True,
        verbose=True,
        keep_top_k=1,
        criteria="max",
        algorithm="eaMuPlusLambda",
        refit=True,
        n_jobs=None,
        pre_dispatch="2*n_jobs",
        error_score=np.nan,
        return_train_score=False,
        log_config=None,
        use_cache=True,
        warm_start_configs=None,
        evolution_config=None,
        population_config=None,
        runtime_config=None,
        optimization_config=None,
        parallel_backend="auto",
        population_initializer="smart",
        random_state=None,
        local_search=False,
        local_search_top_k=1,
        local_search_steps=1,
        local_search_radius=0.1,
        diversity_control=True,
        diversity_threshold=0.25,
        diversity_stagnation_generations=5,
        diversity_mutation_boost=2.0,
        random_immigrants_fraction=0.1,
        adaptive_selection=False,
        selection_pressure_min=2,
        selection_pressure_max=None,
        offspring_diversity_retries=0,
        fitness_sharing=False,
        sharing_radius=0.2,
        sharing_alpha=1.0,
        final_selection=False,
        final_selection_top_k=3,
        final_selection_cv=None,
        *,
        optimizer_backend="deap",
        objective_metric=None,
        ensemble_sample_weight=False,
    ):
        legacy_warm_start_configs = warm_start_configs

        population_size = _resolve_config_value(
            evolution_config, "population_size", population_size
        )
        generations = _resolve_config_value(evolution_config, "generations", generations)
        crossover_probability = _resolve_config_value(
            evolution_config, "crossover_probability", crossover_probability
        )
        mutation_probability = _resolve_config_value(
            evolution_config, "mutation_probability", mutation_probability
        )
        tournament_size = _resolve_config_value(
            evolution_config, "tournament_size", tournament_size
        )
        elitism = _resolve_config_value(evolution_config, "elitism", elitism)
        keep_top_k = _resolve_config_value(evolution_config, "keep_top_k", keep_top_k)
        criteria = _resolve_config_value(evolution_config, "criteria", criteria)
        algorithm = _resolve_config_value(evolution_config, "algorithm", algorithm)

        population_initializer = _resolve_config_value(
            population_config, "initializer", population_initializer
        )
        warm_start_configs = _resolve_config_value(
            population_config, "warm_start_configs", warm_start_configs
        )

        n_jobs = _resolve_config_value(runtime_config, "n_jobs", n_jobs)
        pre_dispatch = _resolve_config_value(runtime_config, "pre_dispatch", pre_dispatch)
        error_score = _resolve_config_value(runtime_config, "error_score", error_score)
        return_train_score = _resolve_config_value(
            runtime_config, "return_train_score", return_train_score
        )
        use_cache = _resolve_config_value(runtime_config, "use_cache", use_cache)
        parallel_backend = _resolve_config_value(
            runtime_config, "parallel_backend", parallel_backend
        )
        verbose = _resolve_config_value(runtime_config, "verbose", verbose)

        local_search = _resolve_config_value(optimization_config, "local_search", local_search)
        local_search_top_k = _resolve_config_value(
            optimization_config, "local_search_top_k", local_search_top_k
        )
        local_search_steps = _resolve_config_value(
            optimization_config, "local_search_steps", local_search_steps
        )
        local_search_radius = _resolve_config_value(
            optimization_config, "local_search_radius", local_search_radius
        )
        diversity_control = _resolve_config_value(
            optimization_config, "diversity_control", diversity_control
        )
        diversity_threshold = _resolve_config_value(
            optimization_config, "diversity_threshold", diversity_threshold
        )
        diversity_stagnation_generations = _resolve_config_value(
            optimization_config,
            "diversity_stagnation_generations",
            diversity_stagnation_generations,
        )
        diversity_mutation_boost = _resolve_config_value(
            optimization_config, "diversity_mutation_boost", diversity_mutation_boost
        )
        random_immigrants_fraction = _resolve_config_value(
            optimization_config, "random_immigrants_fraction", random_immigrants_fraction
        )
        adaptive_selection = _resolve_config_value(
            optimization_config, "adaptive_selection", adaptive_selection
        )
        selection_pressure_min = _resolve_config_value(
            optimization_config, "selection_pressure_min", selection_pressure_min
        )
        selection_pressure_max = _resolve_config_value(
            optimization_config, "selection_pressure_max", selection_pressure_max
        )
        offspring_diversity_retries = _resolve_config_value(
            optimization_config, "offspring_diversity_retries", offspring_diversity_retries
        )
        fitness_sharing = _resolve_config_value(
            optimization_config, "fitness_sharing", fitness_sharing
        )
        sharing_radius = _resolve_config_value(
            optimization_config, "sharing_radius", sharing_radius
        )
        sharing_alpha = _resolve_config_value(optimization_config, "sharing_alpha", sharing_alpha)
        final_selection = _resolve_config_value(
            optimization_config, "final_selection", final_selection
        )
        final_selection_top_k = _resolve_config_value(
            optimization_config, "final_selection_top_k", final_selection_top_k
        )
        self._explicit_finalist_cv = final_selection_cv
        if final_selection_cv is None:
            final_selection_cv = _resolve_config_value(
                optimization_config, "final_selection_cv", final_selection_cv
            )

        self.evolution_config = evolution_config
        self.population_config = population_config
        self.runtime_config = runtime_config
        self.optimization_config = optimization_config
        self.estimator = estimator
        self.cv = cv
        self.scoring = scoring
        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self._prepare_evolution()
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.verbose = verbose
        self.keep_top_k = keep_top_k
        self.criteria = criteria
        self.param_grid = param_grid
        self.optimizer_backend = optimizer_backend
        self.algorithm = algorithm
        self.refit = refit
        self.objective_metric = objective_metric
        self.ensemble_sample_weight = ensemble_sample_weight
        self.n_jobs = n_jobs
        self.pre_dispatch = pre_dispatch
        self.error_score = error_score
        self.return_train_score = return_train_score
        self.log_config = log_config
        self.use_cache = use_cache
        self.warm_start_configs = legacy_warm_start_configs
        self._warm_start_configs = warm_start_configs
        self.parallel_backend = parallel_backend
        self.population_initializer = population_initializer
        self.random_state = random_state
        self.local_search = local_search
        self.local_search_top_k = local_search_top_k
        self.local_search_steps = local_search_steps
        self.local_search_radius = local_search_radius
        self.diversity_control = diversity_control
        self.diversity_threshold = diversity_threshold
        self.diversity_stagnation_generations = diversity_stagnation_generations
        self.diversity_mutation_boost = diversity_mutation_boost
        self.random_immigrants_fraction = random_immigrants_fraction
        self.adaptive_selection = adaptive_selection
        self.selection_pressure_min = selection_pressure_min
        self.selection_pressure_max = selection_pressure_max
        self.offspring_diversity_retries = offspring_diversity_retries
        self.fitness_sharing = fitness_sharing
        self.sharing_radius = sharing_radius
        self.sharing_alpha = sharing_alpha
        self.final_selection = final_selection
        self.final_selection_top_k = final_selection_top_k
        self.final_selection_cv = final_selection_cv

        _validate_parallel_backend(self.parallel_backend)
        _validate_error_score(self.error_score)
        _validate_population_initializer(self.population_initializer)
        self._validate_final_selection_top_k()
        self._validate_optimization_settings()

        _check_estimator_instance(self.estimator)

        self._initial_evolution["criteria_sign"] = _get_criteria_sign(self.criteria)

        # Saves the param_grid and computes some extra properties in the same object
        self._initial_evolution["space"] = Space(param_grid)

        super(GASearchCV, self).__init__(
            estimator=estimator,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=refit,
            cv=cv,
            verbose=verbose,
            pre_dispatch=pre_dispatch,
            error_score=error_score,
            return_train_score=return_train_score,
        )

    def _register(self):
        from ._deap_backend import register_parameters

        self.criteria_sign = _get_criteria_sign(self.criteria)
        register_parameters(self)

    def _initialize_population(self):
        """
        Initialize the population, using warm-start configurations if provided.
        """
        from ._deap_backend import initialize_population

        return initialize_population(self, initialize_search_population)

    def select(self, population, k):
        from ._deap_backend import select_tournament

        return select_tournament(self, population, k)

    _repair_value = staticmethod(Space._repair_value)

    def _repair_individual(self, individual):
        if not hasattr(self, "space"):
            return individual

        for index, dimension in enumerate(self.space.param_grid.values()):
            individual[index] = self._repair_value(dimension, individual[index])

        return individual

    def mate(self, individual_1, individual_2):
        offspring_1, offspring_2 = self.toolbox.mate_raw(individual_1, individual_2)
        self._repair_individual(offspring_1)
        self._repair_individual(offspring_2)
        # varOr discards the second child even when only that child is new.
        if (
            getattr(self, "offspring_diversity_retries", 0)
            and self.use_cache
            and len(offspring_1) > 1
            and self.algorithm in ("eaMuPlusLambda", "eaMuCommaLambda")
            and (cache := getattr(self, "fitness_cache", None))
            and self._individual_key(offspring_1) in cache
            and self._individual_key(offspring_2) not in cache
        ):
            offspring_1[:], offspring_2[:] = offspring_2[:], offspring_1[:]
        return offspring_1, offspring_2

    def mutate(self, individual):
        """
        This function is responsible for change a randomly selected parameter from an individual
        Parameters
        ----------
        individual: Individual object
            The individual (set of hyperparameters) that is being generated

        Returns
        -------
            Mutated individual
        """

        mutable = mutable_dimensions(self.space.param_grid.values())
        retries = getattr(self, "offspring_diversity_retries", 0)
        if retries and len(mutable) > 1:
            self._mutate_with_retries(individual, mutable, retries)
        else:
            if mutable:
                index, dimension = random.choice(mutable)
                individual[index] = dimension.sample()
            self._repair_individual(individual)

        return [individual]

    def _mutate_with_retries(self, individual, mutable, retries):
        parent = {self._individual_key(individual)}
        cache = getattr(self, "fitness_cache", {}) if self.use_cache else {}
        fallback = None
        for _ in range(min(1 + retries, len(mutable))):
            index, dimension = mutable.pop(random.randrange(len(mutable)))
            value = dimension.sample()
            if value is individual[index]:
                continue
            trial = copy(individual)
            trial[index] = value
            self._repair_individual(trial)
            key = self._individual_key(trial)
            if key in parent:
                continue
            if key not in cache:
                individual[:] = trial
                return
            if fallback is None:
                fallback = trial
        # A known neighbor can still take part in crossover in the next generation.
        if fallback is not None:
            individual[:] = fallback
        else:
            self._repair_individual(individual)

    def _same_individual(self, left, right):
        return self._individual_key(left) == self._individual_key(right)

    def _individual_key(self, individual):
        return self.space._candidate_key(individual)

    def evaluate_population(self, individuals):
        for individual in individuals:
            self._repair_individual(individual)
        if _uses_prepared_integer_evaluation(self):
            return _evaluate_population_batch(
                self,
                individuals,
                "current_generation_params",
                evaluate=self._evaluate_prepared_individual,
            )
        return _evaluate_population_batch(self, individuals, "current_generation_params")

    def _evaluate_individual(self, individual, n_jobs=None):
        self._repair_individual(individual)
        return self._evaluate_prepared_individual(individual, n_jobs=n_jobs)

    def _evaluate_prepared_individual(self, individual, n_jobs=None):
        current_generation_params = {
            name: individual[index] for index, name in enumerate(self.space.param_grid.keys())
        }

        local_estimator = self._candidate_estimator(current_generation_params)
        if self.scorer_ is _default_outlier_scorer:
            _outlier_response(local_estimator)

        cv_results = self._cross_validate_candidate(
            local_estimator,
            self.X_,
            self._cv_splits,
            n_jobs=n_jobs,
            return_train_score=self.return_train_score,
        )

        cv_scores = cv_results[f"test_{self.refit_metric}"]
        score = score_mean(cv_scores)

        # Uses the log config to save in remote log server (e.g MLflow)
        if self.log_config is not None and cv_results["fit_time"] is not None:
            self.log_config.create_run(
                parameters=current_generation_params,
                score=score,
                estimator=local_estimator,
            )

        conflicts = getattr(self, "_candidate_parameter_conflicts", None)
        if conflicts is None:
            conflicts = parameter_record_conflicts(
                current_generation_params, self.metrics_list, self.return_train_score
            )
        if conflicts:
            current_generation_params = preserve_candidate_parameters(
                current_generation_params, conflicts
            )

        # These values are used to compute cv_results_ property
        current_generation_params["score"] = score
        current_generation_params["cv_scores"] = cv_scores
        current_generation_params["fit_time"] = cv_results["fit_time"]
        current_generation_params["score_time"] = cv_results["score_time"]

        for metric in self.metrics_list:
            current_generation_params[f"test_{metric}"] = cv_results[f"test_{metric}"]

            if self.return_train_score:
                current_generation_params[f"train_{metric}"] = cv_results[f"train_{metric}"]

        fitness_result = (_evolution_score(score, self.criteria_sign),)

        return fitness_result, current_generation_params, True, False

    def evaluate(self, individual):
        """
        Compute the cross-validation scores and record the logbook and mlflow (if specified)
        Parameters
        ----------
        individual: Individual object
            The individual (set of hyperparameters) that is being evaluated
        Returns
        -------
            The fitness value of the estimator candidate, corresponding to the cv-score

        """

        # Convert hyperparameters to a tuple to use as a key in the cache
        self._repair_individual(individual)
        individual_key = self._individual_key(individual) if self.use_cache else None

        # Check if the individual has already been evaluated
        if self.use_cache and individual_key in self.fitness_cache:
            # Retrieve cached result
            cached_result = self.fitness_cache[individual_key]
            # Ensure the logbook is updated even if the individual is cached
            record_candidate(self, cached_result["current_generation_params"])
            _record_fit_stats(self, evaluated=1, cache_hits=1)
            return cached_result["fitness"]

        candidate_n_jobs = self.n_jobs if self.parallel_backend == "cv" else 1
        (
            fitness_result,
            current_generation_params,
            used_cv,
            skipped_invalid,
        ) = self._evaluate_individual(
            individual,
            n_jobs=candidate_n_jobs,
        )
        current_generation_params = record_candidate(
            self,
            current_generation_params,
        )

        if self.use_cache:
            # Store the fitness result and the current generation parameters in the cache
            self.fitness_cache[individual_key] = {
                "fitness": fitness_result,
                "current_generation_params": current_generation_params,
            }

        _record_fit_stats(
            self,
            evaluated=1,
            unique=1,
            cv_calls=int(used_cv),
            skipped=int(skipped_invalid),
        )

        return fitness_result

    @_FitWithEstimatorWeights
    @_with_sklearn_fit_callbacks
    def fit(self, X, y=None, callbacks=None, groups=None, **fit_params):
        """
        Main method of GASearchCV, starts the optimization
        procedure with the hyperparameters of the given estimator

        Parameters
        ----------

        X : array-like of shape (n_samples, n_features)
            The data to fit. Can be for example a list, or an array.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), \
            default=None
            Pass the target for supervised estimators or pipeline steps
            that need it. Omit y for unsupervised estimators.
        callbacks: list or callable
            One or a list of the callbacks methods available in
            :class:`~sklearn_genetic.callbacks`.
            The callback is evaluated after fitting the estimators from the generation 1.
        groups : array-like of shape (n_samples,), default=None
            Group labels for splitters such as :class:`~sklearn.model_selection.GroupKFold`.
            With metadata routing enabled, candidates and scorers that request
            these labels receive the groups for their training or scoring rows.
        **fit_params : dict of str -> object
            Parameters for candidate and finalist cross-validation and final
            refit, such as ``sample_weight``. With metadata routing enabled,
            scikit-learn routes them to the estimator and scorers according
            to their requests. Sample-aligned parameters are sliced per CV
            fold. The final refit receives the estimator's fit parameters.
        """
        return self._fit_search(X, y, callbacks, groups, fit_params)

    @available_if(lambda self: self._supports_training("transform"))
    @_with_sklearn_fit_callbacks
    def fit_transform(self, X, y=None, callbacks=None, groups=None, **params):
        """Search and return the refitted transformer's training representation."""
        return self._fit_and_respond("fit_transform", X, y, callbacks, groups, params)

    def _fit_search(self, X, y, callbacks, groups, fit_params, *, method="fit", winner_params=None):
        self._clear_fit_details()
        self.X_ = X
        self.y_ = y
        self.groups_ = groups
        self._fit_params = fit_params
        self._warm_start_configs = _resolve_config_value(
            self.population_config, "warm_start_configs", self.warm_start_configs
        )
        _check_fit_params_supported(self.estimator, fit_params)

        # Make sure the callbacks are valid
        self.callbacks = check_callback(callbacks)
        optimizer = self._validate_backend()

        checkpoint, context = self._prepare_checkpoint(optimizer)
        legacy_checkpoint = checkpoint if optimizer is None else None
        runtime = _restore_legacy_checkpoint(self, legacy_checkpoint)
        _check_required_target(self.estimator, self.y_, self._tag_param_grid())
        if method != "fit" and not self.refit:
            raise ValueError(f"{method} requires refitting the winning estimator")
        restored_adapter_state = runtime.get("adapter_state")
        if optimizer is None:
            _validate_search_counts(self, "DEAP")
        self._n_iterations = int(self.generations) + 1

        _validate_parallel_backend(self.parallel_backend, n_jobs=self.n_jobs)
        _validate_error_score(self.error_score)
        _validate_population_initializer(self.population_initializer)
        # ``set_params(param_grid=...)`` updates the public parameter but not
        # the Space built at construction. Rebuild after any checkpoint load,
        # which may restore its own param_grid for a resumed search.
        self.space = Space(self.param_grid)
        if (
            checkpoint is not None
            and not checkpoint.get("typed_categorical_identity")
            and self.space._typed_categories
        ):
            raise ValueError(
                "This checkpoint may contain merged categorical scores for "
                "equal values of different types. Use a new checkpoint path."
            )
        # Seed after the checkpoint (if any) is loaded: ``self.__dict__.update()``
        # above may have just replaced ``self.random_state`` with the value from
        # a resumed run's checkpoint, and seeding before that point would use the
        # pre-resume value instead (see #299).
        _seed_global_rngs(self.random_state)

        self._validate_optimization_settings()
        self._validate_final_selection_mode()
        self._configure_adapters()
        if restored_adapter_state is not None:
            # Restore the crossover/mutation adapter step counters so the
            # schedule continues from where the previous run left off
            # instead of restarting from step 0 (see adapter checkpoint).
            self.crossover_adapter.load_state_dict(restored_adapter_state["crossover"])
            self.mutation_adapter.load_state_dict(restored_adapter_state["mutation"])
        elif legacy_checkpoint is None:
            self.fitness_cache = {}
            _reset_adapters(self)

        # Preserve cumulative counters across a resume instead of zeroing them,
        # so e.g. ``cache_hits``/``evaluated_candidates`` reflect the whole run.
        self.fit_stats_ = runtime.get("fit_stats_") or _create_fit_stats()
        self._resume_generation_log = (
            legacy_checkpoint.get("logbook") if legacy_checkpoint else None
        )

        self._set_search_scoring(checkpoint)
        conflicts = parameter_record_conflicts(
            self.space.parameters, self.metrics_list, self.return_train_score
        )
        self._candidate_parameter_conflicts = conflicts
        if checkpoint is not None and conflicts - {"index"}:
            records = checkpoint.get("candidate_records")
            if records is None:
                book = runtime.get("candidate_logbook")
                records = book.chapters["parameters"] if book is not None else ()
            if any(candidate_parameters(row) is row for row in records):
                raise ValueError(
                    "Checkpoint did not preserve candidate parameters that overlap CV fields. "
                    "Use a new checkpoint path."
                )
        if legacy_checkpoint is not None and not legacy_checkpoint.get("stable_nan_categories"):
            self.fitness_cache = self.space._rekey_nan_cache(self.fitness_cache)

        self._set_search_splits(checkpoint, optimizer, runtime)

        _restore_search_rngs(runtime.get("rng_state"))
        self.criteria_sign = _get_criteria_sign(self.criteria)
        vars(self).pop("_initial_evolution", None)
        with self._fit_callback_task("search"):
            log, n_gen = self._run_optimizer(optimizer, runtime, checkpoint, context)

        # Update the _n_iterations value as the algorithm could stop earlier due a callback
        self._n_iterations = n_gen

        self.cv_results_ = create_gasearch_cv_results_(
            records=candidate_records(self),
            space=self.space,
            return_train_score=self.return_train_score,
            metrics=self.metrics_list,
            greater_is_better=self.criteria == "max",
            unique_candidates=self.fit_stats_.get("unique_candidates"),
        )

        self._set_search_history(log)

        # Imitate the logic of scikit-learn refit parameter
        if self.refit:
            self.best_index_, best_score, self.best_params_ = self._select_final_candidate(
                allow_fold_reuse=legacy_checkpoint is None
                or (context is not None and self._copy_cv_indices)
            )
            if best_score is not None:
                self.best_score_ = best_score

            best_estimator = self._candidate_estimator(self.best_params_)

            targets = self._target_args(self.y_)
            if method == "fit":
                _, refit_params = self._candidate_scoring_and_metadata(best_estimator, refit=True)
            with self._fit_callback_task(
                "refit-with-best-params", best_estimator, params=winner_params
            ):
                with self._measure_refit():
                    if method == "fit":
                        best_estimator.fit(self.X_, *targets, **refit_params)
                    else:
                        response = self._fit_winner_response(
                            method, best_estimator, self.X_, targets, winner_params
                        )
                self.best_estimator_ = self.estimator_ = best_estimator
        else:
            self.best_index_ = self._best_ranked_index()
            self.best_params_ = self._candidate_params_from_index(self.best_index_)
            self.best_score_ = _reported_score(
                self.cv_results_[f"mean_test_{self.refit_metric}"][self.best_index_]
            )

        hof_candidates = list(self._hof)
        if self.refit:
            # Put the selected winner first without duplicating an existing elite.
            best = [self.best_params_[name] for name in self.space.parameters]
            hof_candidates = [best] + [
                candidate
                for candidate in hof_candidates
                if not self._same_individual(best, candidate)
            ]
        self.hof = {
            k: dict(zip(self.space.parameters, candidate))
            for k, candidate in enumerate(hof_candidates[: self.keep_top_k])
        }

        return self if method == "fit" else response

    @property
    def feature_names_in_(self):
        """Names of the input features recorded by the refitted estimator."""
        return self.best_estimator_.feature_names_in_

    @property
    def _candidate_transform_output(self):
        return getattr(self, "_sklearn_output_config", {}).get("transform")

    def _candidate_estimator(self, params):
        candidate = clone(self.estimator).set_params(**_clone_mutable_candidate_params(params))
        output = self._candidate_transform_output
        if output is not None:
            configure = getattr(candidate, "set_output", None)
            if callable(configure):
                configure(transform=output)
            elif hasattr(candidate, "transform") or hasattr(candidate, "fit_transform"):
                raise ValueError(f"{type(candidate).__name__} does not support set_output")
        return candidate

    def _can_set_output(self):
        estimator = getattr(self, "best_estimator_", self.estimator)
        return self.refit and callable(getattr(estimator, "set_output", None))

    @available_if(_can_set_output)
    def set_output(self, *, transform=None):
        """Configure transformer output for candidate fits and the refitted winner."""
        if transform is not None:
            estimator = getattr(self, "best_estimator_", None)
            if estimator is None:
                # Validate nested steps without configuring a caller's shared template.
                estimator = clone(self.estimator)
            estimator.set_output(transform=transform)
            self._sklearn_output_config = {"transform": transform}
        return self

    def _can_get_feature_names_out(self):
        estimator = getattr(self, "best_estimator_", self.estimator)
        return self.refit and callable(getattr(estimator, "get_feature_names_out", None))

    @available_if(_can_get_feature_names_out)
    def get_feature_names_out(self, input_features=None):
        """Return the refitted estimator's output feature names for the input columns."""
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.get_feature_names_out(input_features)

    def _get_scorers(self):
        # BaseSearchCV consults this hook when a parent pipeline routes metadata.
        if self.scoring is None:
            scorer, _ = self._configured_scorer()
            return scorer, "score"
        return super()._get_scorers()

    def _add_score_routing(self, router, scorer):
        if scorer is _default_outlier_scorer:
            scorer = MetadataRequest(owner=type(self).__name__)
            scorer.score.add_request(param="sample_weight", alias=True)
        return router.add(
            scorer=scorer, method_mapping=MethodMapping().add(caller="score", callee="score")
        )

    def _tag_param_grid(self):
        grid = self.param_grid
        if not isinstance(grid, Mapping) or not all(isinstance(name, str) for name in grid):
            return {}
        return grid

    if validate_data is None:

        def _more_tags(self):
            tags = super()._more_tags()
            grid = self._tag_param_grid()
            tags["allow_nan"] = _search_allows_nan(self.estimator, grid)
            return _set_search_target_tags(self, tags, grid)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        grid = self._tag_param_grid()
        tags.input_tags.allow_nan = _search_allows_nan(self.estimator, grid)
        return _set_search_target_tags(self, tags, grid)

    def get_metadata_routing(self):
        """Expose fit, scoring and prediction requests to parent estimators."""
        # BaseSearchCV already advertises the search splitter's requests.
        request = self._group_metadata_request()
        router = super().get_metadata_routing()
        if self.refit:
            # CV evaluates all configured metrics on candidates. Public score uses
            # the selected metric, or the winner's own score if no metric was given.
            scorer, multimetric = self._configured_scorer()
            router.add(
                cv_scorer=_MultimetricScorer(scorers=scorer) if multimetric else scorer,
                method_mapping=MethodMapping().add(caller="fit", callee="score"),
            )
            if hasattr(self, "best_estimator_"):
                receiver = self.scorer_
                if self.multimetric_:
                    metric = self.refit if isinstance(self.refit, str) else self.refit_metric
                    receiver = receiver.get(metric)
                else:
                    receiver = self._score_receiver(receiver)
            else:
                metric = self.objective_metric if callable(self.refit) else self.refit
                receiver = scorer.get(metric) if multimetric else scorer
            self._add_score_routing(router, receiver)
        if isinstance(request.fit.requests.get("groups"), str):
            # fit passes the aliased groups to both splitters. A concurrent
            # request from cv would also claim the outer splitter's groups.
            router.add(splitter=None, method_mapping=MethodMapping())
        self._add_split_metadata(router)
        router = self._add_training_routing(router, ("fit_transform", "fit_predict"))
        return self._add_response_routing(router.add_self_request(request), transform=True)

    def _refitted_response(self, method, X, params, receiver="predictor"):
        if not params:
            return getattr(super(), method)(X)
        check_is_fitted(self, "best_estimator_")
        return self._call_refitted_estimator(method, receiver, X, params)

    @available_if(_search_estimator_has("predict"))
    def predict(self, X, **params):
        """Predict with the refitted estimator, forwarding its prediction parameters."""
        return self._refitted_response("predict", X, params)

    @available_if(_search_estimator_has("predict_proba"))
    def predict_proba(self, X, **params):
        """Predict class probabilities with the refitted classifier."""
        return self._refitted_response("predict_proba", X, params)

    @available_if(_search_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X, **params):
        """Predict class log-probabilities with the refitted classifier."""
        return self._refitted_response("predict_log_proba", X, params)

    @available_if(_search_estimator_has("decision_function"))
    def decision_function(self, X, **params):
        """Compute decision scores with the refitted classifier."""
        return self._refitted_response("decision_function", X, params)

    @available_if(_search_estimator_has("transform"))
    def transform(self, X, **params):
        """Transform new rows with the refitted estimator and its transformation parameters."""
        return self._refitted_response("transform", X, params, receiver="transformer")

    if "Xt" in inspect.signature(BaseSearchCV.inverse_transform).parameters:
        # scikit-learn 1.5 and 1.6 accept the deprecated second positional argument.
        @available_if(_search_estimator_has("inverse_transform"))
        def inverse_transform(self, X=None, Xt=None, **params):
            """Reconstruct inputs with the refitted estimator."""
            from sklearn.utils.deprecation import _deprecate_Xt_in_inverse_transform

            X = _deprecate_Xt_in_inverse_transform(X, Xt)
            return self._refitted_response("inverse_transform", X, params, receiver="transformer")

    else:

        @available_if(_search_estimator_has("inverse_transform"))
        def inverse_transform(self, X, **params):
            """Reconstruct inputs with the refitted estimator."""
            return self._refitted_response("inverse_transform", X, params, receiver="transformer")

    def score(self, X, y=None, **params):
        """Score the refitted estimator using the selected metric."""
        targets = self._target_args(y)
        callable_refit = callable(self.refit) and getattr(self, "multimetric_", False)
        if not self.refit or (targets and not callable_refit):
            return super().score(X, y, **params)

        check_is_fitted(self, "best_estimator_")
        metric = self.refit if isinstance(self.refit, str) else self.refit_metric
        scorer = self.scorer_[metric] if self.multimetric_ else self.scorer_
        if params:
            _raise_for_params(params, self, "score")
            params = process_routing(self, "score", **params).scorer.score
        return scorer(self.best_estimator_, X, *targets, **params)


class _MaskConfiguredSearch(_FeatureMaskOnClone):
    def set_params(self, **params):
        super().set_params(**params)
        # A candidate can replace the estimator, its search space, or a nested declaration.
        if self._column_selection is not None and params:
            self.estimator = _named_search_candidate(self.estimator, *self._column_selection)
        if self._feature_mask is not None and params:
            self.estimator = _masked_search_receiver(self, self._feature_mask)
        return self


class _FeatureMetadataGridSearch(_MaskConfiguredSearch, GridSearchCV):
    pass


class _FeatureMetadataRandomizedSearch(_MaskConfiguredSearch, RandomizedSearchCV):
    pass


class _FeatureMetadataHalvingGridSearch(_MaskConfiguredSearch, HalvingGridSearchCV):
    pass


class _FeatureMetadataHalvingRandomSearch(_MaskConfiguredSearch, HalvingRandomSearchCV):
    pass


class _FeatureMetadataGeneticSearch(_MaskConfiguredSearch, GASearchCV):
    pass


_MASKED_SEARCH_TYPES = {
    GridSearchCV: _FeatureMetadataGridSearch,
    RandomizedSearchCV: _FeatureMetadataRandomizedSearch,
    HalvingGridSearchCV: _FeatureMetadataHalvingGridSearch,
    HalvingRandomSearchCV: _FeatureMetadataHalvingRandomSearch,
    GASearchCV: _FeatureMetadataGeneticSearch,
}
_FEATURE_SEARCHES = tuple(_MASKED_SEARCH_TYPES)
_COLUMN_CANDIDATE_TYPES = {
    **_MASKED_SEARCH_TYPES,
    Pipeline: _FeatureMetadataPipeline,
    ColumnTransformer: _FeatureColumnTransformer,
    TransformedTargetRegressor: _FeatureTargetRegressor,
    FeatureUnion: _FeatureUnionCandidate,
}
_NATIVE_FEATURE_TYPES = {adapted: native for native, adapted in _COLUMN_CANDIDATE_TYPES.items()}


class GAFeatureSelectionCV(
    _FinalSelectionMixin, GeneticEstimatorMixin, MetaEstimatorMixin, SelectorMixin, BaseEstimator
):
    """
    Evolutionary optimization for feature selection.

    GAFeatureSelectionCV implements a "fit" and a "score" method.
    It also implements "predict", "predict_proba", "decision_function",
    "predict_log_proba" if they are implemented in the
    estimator used.
    The features (variables) used by the estimator are found by optimizing
    the cv-scores and by minimizing the number of features

    Parameters
    ----------
    estimator : estimator object, default=None
        A cloneable estimator implementing ``fit``. A clusterer or transformer
        can evaluate feature subsets using its own ``score`` method or an
        explicit scorer. ``transform`` returns the selected input columns.
        Template to clone for candidate evaluation and final refit. The supplied
        object is not fitted or modified; the fitted winner is ``best_estimator_``.

    cv : int, cross-validation generator or an iterable, default=None
        Determines the cross-validation splitting strategy.
        Possible inputs for cv are:

        - None, to use the default 5-fold cross validation,
        - int, to specify the number of folds in a `(Stratified)KFold`,
        - CV splitter,
        - An iterable yielding at least one (train, test) split as arrays of indices.

        For int/None inputs, if the estimator is a classifier and ``y`` is
        either binary or multiclass, :class:`StratifiedKFold` is used. In all
        other cases, :class:`KFold` is used. These splitters are instantiated
        with `shuffle=False` so the splits will be the same across calls.

    population_size : int, default=10
        Size of the initial population to sample generated individuals.

    evolution_config : :class:`~sklearn_genetic.config.EvolutionConfig`, default=None
        Optional grouped configuration for core genetic algorithm controls such
        as population size, generation count, crossover, mutation, tournament
        size, elitism, hall-of-fame size, criteria, and algorithm.

    population_config : :class:`~sklearn_genetic.config.PopulationConfig`, default=None
        Optional grouped configuration for the initial feature-mask population.
        Pass ``warm_start_masks`` in input column order to evaluate known subsets
        before newly generated masks.

    runtime_config : :class:`~sklearn_genetic.config.RuntimeConfig`, default=None
        Optional grouped configuration for parallelism, caching, train-score
        collection, error handling, and verbose output.

    optimization_config : :class:`~sklearn_genetic.config.OptimizationConfig`, default=None
        Optional grouped configuration for local refinement, diversity control,
        adaptive selection, fitness sharing, and finalist selection.

    population_initializer : {'smart', 'random', 'spread'}, default='smart'
        Strategy used to generate the initial population. ``'smart'`` creates
        duplicate-aware feature masks with a range of selected-feature counts.
        ``'random'`` uses the previous weighted random feature-mask sampling.
        ``'spread'`` orders the smart masks so that early evaluations cover
        a wider range of counts, starting near the midpoint.

    local_search : bool, default=False
        If ``True``, run a short local refinement phase around the current
        hall-of-fame feature masks after the genetic search finishes.

    local_search_top_k : int, default=1
        Number of hall-of-fame feature masks used as local-search seeds.

    local_search_steps : int, default=1
        Number of sequential refinement steps. Each step evaluates one
        neighbor per current elite mask and uses accepted improvements in the
        next step. Independent masks can be evaluated in parallel within a step.

    local_search_radius : float, default=0.1
        Fraction of features to flip when sampling a local neighbor.

    diversity_control : bool, default=True
        If ``True``, monitor diversity and stagnation to boost mutation,
        replace duplicate candidates, and inject random immigrants.

    diversity_threshold : float, default=0.25
        Diversity value below which diversity control can trigger.

    diversity_stagnation_generations : int, default=5
        Number of stagnant generations after which diversity control can
        inject random immigrants.

    diversity_mutation_boost : float, default=2.0
        Multiplicative boost applied to mutation probability when diversity
        control triggers. The boosted value is capped to DEAP's valid range.

    random_immigrants_fraction : float, default=0.1
        Fraction of offspring replaced by random immigrants when diversity
        control triggers.

    adaptive_selection : bool, default=False
        If ``True``, adapt tournament size from generation telemetry. Selection
        pressure is reduced when diversity is low or the search is stagnant,
        and slightly increased when the population is improving with enough
        diversity.

    selection_pressure_min : int, default=2
        Minimum tournament size used by adaptive selection.

    selection_pressure_max : int, default=None
        Maximum tournament size used by adaptive selection. If ``None``, the
        maximum is one larger than ``tournament_size``.

    offspring_diversity_retries : int, default=0
        Number of retries used when replacing duplicate or parent-matching
        offspring with new random feature masks.

    fitness_sharing : bool, default=False
        If ``True``, temporarily penalize candidates in crowded niches during
        selection. Raw cross-validation scores and ``cv_results_`` are not
        modified.

    sharing_radius : float, default=0.2
        Normalized distance below which two individuals are considered part of
        the same niche for fitness sharing.

    sharing_alpha : float, default=1.0
        Shape parameter that controls how quickly sharing pressure decreases
        with distance inside ``sharing_radius``.

    generations : int, default=40
        Maximum number of generations. With caching enabled, evolution can
        stop earlier once every configuration in a finite space has been
        observed by the current run.

    crossover_probability : float or a Scheduler, default=0.8
        Probability of crossover operation between two individuals.

    mutation_probability : float or a Scheduler, default=0.1
        Probability of child mutation.

    tournament_size : int, default=3
        Number of individuals to perform tournament selection.

    elitism : bool, default=True
        If True takes the *tournament_size* best solution to the next generation.

    final_selection : bool or {"reuse_folds"}, default=False
        With ``refit=True``, re-evaluate the best distinct feature masks after
        evolution and choose the refitted winner using these final scores.
        Equal final scores prefer fewer features. Search scores in
        ``cv_results_`` and ``history`` remain unchanged; final scores are
        available in ``final_selection_results_`` and ``best_score_``.

        For deterministic estimators and scoring, set to ``"reuse_folds"`` with
        ``error_score="raise"`` to reuse identical training and validation splits
        from the same search. Resumed searches evaluate finalists afresh.

    final_selection_top_k : int, default=3
        Positive number of distinct masks to re-evaluate. This bounds extra
        cross-validation calls independently of ``keep_top_k``. If multiple
        finalist slots share the cutoff search score, include both a sparse
        and a dense mask from that tie. Better search scores retain priority;
        equal final scores still prefer fewer features.

    final_selection_cv : int, cross-validation splitter or iterable, default=None
        Validation used to choose among finalists. None reuses the search
        folds. Supply the original full-training folds when searching with
        :func:`subsample_cv`. An explicit non-None value takes precedence
        over ``optimization_config.final_selection_cv``.

    max_features : int, default=None
        The upper bound number of features to be selected. Must be None or an
        integer between 1 and the number of input features (validated at fit).

    scoring : str, callable, list, tuple or dict, default=None
        Strategy to evaluate the performance of the cross-validated model on
        the test set.
        If `scoring` represents a single score, one can use:

        - a single string;
        - a callable that returns a single value.

        If `scoring` represents multiple scores, one can use:

        - a list or tuple of unique strings;
        - a dictionary mapping metric names to scorer strings or callables.

    n_jobs : int, default=None
        Number of jobs to run in parallel. Candidate evaluations in each
        generation are parallelized when possible; each candidate then runs
        cross-validation sequentially to avoid nested parallelism.
        ``None`` means 1 unless in a :obj:`joblib.parallel_backend` context.
        ``-1`` means using all processors. ``0`` raises an error at fit time.

    verbose : bool, default=True
        If ``True``, shows the metrics on the optimization routine.

    keep_top_k : int, default=1
        Number of best solutions to keep in the hof object. If a callback stops the algorithm before k iterations,
        it will return only one set of parameters per iteration.

    criteria : {'max', 'min'} , default='max'
        ``max`` if a higher scoring metric is better, ``min`` otherwise.

    optimizer_backend : str or callable, default="deap"
        Keyword-only engine selector. Use ``"deap"`` (default), ``"scipy"``,
        ``"nevergrad"``, ``"cmaes"``, ``"pymoo"``, an installed optimizer entry
        point or a callable implementing ``sklearn_genetic.backends.Optimizer``.
        Install the corresponding extra for each alternative engine. The
        estimator owns CV, caching and refit. ``parallel_backend`` controls
        evaluation parallelism. DEAP-specific variation controls require DEAP.

    algorithm : str, default='eaMuPlusLambda'
        One of ``eaMuPlusLambda``, ``eaMuCommaLambda``, ``eaSimple``, or
        ``eaDifferentialEvolution``. Differential evolution uses deferred
        rand/1/bin trials with scale 0.8 and requires population_size >= 4.
        Each generation proposes one trial per parent and retains the better
        weighted fitness (the parent on ties). Numeric differences respect
        logarithmic spaces; categorical values come from donors, and feature
        masks use binary decoding followed by feature-count repair.
        crossover_probability controls trial coordinates; mutation_probability
        adds the existing mutation operator. Tournament selection, elitism,
        adaptive_selection and fitness_sharing apply only to the other three
        algorithms. Local refinement and diversity recovery remain available.

    refit : bool, str or callable, default=True
        Refit the selected candidate on the whole dataset. For multi-metric
        scoring, a scorer name guides the search and ranks candidates.
        Use ``False`` to skip finalist validation and the full-data fit.
        The selected search mask and its score remain available.
        With ``final_selection=False``, a callable can select the candidate
        by returning an integer row index from ``cv_results_``. For multiple
        metrics and a callable refit, set ``objective_metric`` to guide the
        search and to choose the metric returned by ``score``.

    objective_metric : str or None, default=None
        Keyword-only name of the scorer that guides a multi-metric search
        with ``refit=False`` or callable ``refit``. With a named ``refit``,
        either omit this option or use the same scorer name.

    preserve_dataframe : bool or 'align_named_columns', default=False
        Pass selected pandas DataFrame columns, including their names and
        dtypes, to the wrapped estimator during validation, refit and
        prediction. Both enabled modes require a DataFrame. With True,
        fixed column names are required. With 'align_named_columns', an input
        ColumnTransformer keeps the surviving columns from a fixed name, list
        of names or inclusive named slice. Alignment also applies after pipeline
        steps that preserve input labels, in input FeatureUnion branches and after an inner
        search configures its candidate preprocessor.
        Use ``set_output`` to control the container returned by ``transform``.

    ensemble_sample_weight : bool, default=False
        Expose the wrapped estimator's weighted fit to AdaBoost and bagging.
        With bare ``sample_weight``, candidate and finalist folds exclude
        zero-weight observations. The final refit receives all rows and weights.

    pre_dispatch : int or str, default='2*n_jobs'
        Controls the number of jobs that get dispatched during parallel
        execution. Reducing this number can be useful to avoid an
        explosion of memory consumption when more jobs get dispatched
        than CPUs can process. This parameter can be ``None`` to dispatch all
        jobs immediately, an integer number of total jobs to spawn, or a string
        expression as a function of ``n_jobs``, such as ``'2*n_jobs'``.

    error_score : 'raise' or numeric, default=np.nan
        Replacement score when estimator fitting fails on a CV fold. With a
        numeric value, a mask that fails every fold emits ``FitFailedWarning``
        and ranks last with ``NaN`` scores.
        Set to ``'raise'`` to propagate the original exception.

    return_train_score: bool, default=False
        If ``False``, the ``cv_results_`` attribute will not include training
        scores.
        Computing training scores is used to get insights on how different
        parameter settings impact the overfitting/underfitting trade-off.
        However computing the scores on the training set can be computationally
        expensive and is not strictly required to select the parameters that
        yield the best generalization performance.

    log_config : :class:`~sklearn_genetic.mlflow.MLflowConfig`, default = None
        Configuration to log metrics and models to mlflow, of None,
        no mlflow logging will be performed

    use_cache: bool, default=True
        If set to true it will avoid to re-evaluating solutions that have already seen,
        otherwise it will always evaluate the solutions to get the performance metrics

    Attributes
    ----------
    fit_counts_ : dict
        Search CV calls and fold fits, finalist CV calls and fresh or reused
        folds, and full-data refits in the most recent fit. On checkpoint resume
        the fresh work excludes evaluations restored from the checkpoint.

    search_time_ : float
        Elapsed seconds of the optimizer run in the most recent fit, including
        initial population setup, candidate evaluation, and callbacks. Available
        after the optimizer returns or raises.

    search_space_exhausted_ : bool
        Whether the search covered a finite search space at a generation
        boundary. Requires ``use_cache=True``. SciPy, Nevergrad, CatCMAwM and
        pymoo count completed generations of an exact resume and check
        coverage when finalist selection is off or ``refit=False``.

    logbook : :class:`DEAP.tools.Logbook`
        Compatibility view of per-candidate evaluation records. Shared-runtime
        engines construct the DEAP view when this attribute is accessed.
    history : dict
        Dictionary with one list per generation. It includes ``gen``,
        ``fitness``, ``fitness_std``, ``fitness_best``, ``fitness_max``, ``fitness_min``,
        population diversity fields, stagnation fields, optimizer-control
        telemetry, and local-refinement telemetry.

    cv_results_ : dict of numpy (masked) ndarrays
        A dict with keys as column headers and values as columns, that can be
        imported into a pandas ``DataFrame``.
    best_estimator_ : estimator
        Estimator fitted on the training data with the selected features.
        Available when refitting is enabled.
    best_features_ : ndarray of bool
        Selected feature mask in the original column order.
    support_ : ndarray of bool
        The same mask of selected features.
    n_features_ : int
        Number of selected features in ``support_``, including after a search
        with ``refit=False``.
    best_score_ : float or numpy.floating
        Mean search CV score for the selected mask, or its finalist CV score
        when finalist validation runs. Callable refit exposes the selected
        row instead of a separate best score.
    best_index_ : int
        Row in ``cv_results_`` corresponding to the selected mask. With
        standard refit or ``refit=False``, prefer the row that supplied the
        archived search score, when available.
    final_selection_results_ : dict
        Candidate masks, original scores, final fold scores, selected winner
        and elapsed validation time. Each finalist includes actual CV calls,
        fresh fold fits and reused scores. Callable refit records the selected row.
    scorer_ : function or a dict
        Scorer function used on the held out data to choose the best
        parameters for the model.
    n_splits_ : int
        The number of cross-validation splits (folds/iterations).
    n_features_in_ : int
        Number of input features seen during fit, before selection.
    refit_time_ : float
        Elapsed seconds of a successful full-data refit.
    refit_failure_time_ : float
        Elapsed seconds of the full-data refit phase when it raises.
    fit_stats_ : dict
        Counters collected during the last ``fit`` call. Includes evaluated
        candidates, unique candidates, cross-validation calls, cache hits,
        duplicate candidates, skipped invalid candidates, and population-level
        parallel/serial batch counts.
    """

    # Older fitted instances do not store this constructor parameter.
    preserve_dataframe = False

    n_features = _RuntimeAttribute("_n_features")
    features_proportion = _RuntimeAttribute("_features_proportion")

    def __init__(
        self,
        estimator,
        cv=3,
        scoring=None,
        population_size=50,
        generations=80,
        crossover_probability=0.8,
        mutation_probability=0.1,
        tournament_size=3,
        elitism=True,
        max_features=None,
        verbose=True,
        keep_top_k=1,
        criteria="max",
        algorithm="eaMuPlusLambda",
        refit=True,
        n_jobs=None,
        pre_dispatch="2*n_jobs",
        error_score=np.nan,
        return_train_score=False,
        log_config=None,
        use_cache=True,
        evolution_config=None,
        population_config=None,
        runtime_config=None,
        optimization_config=None,
        parallel_backend="auto",
        population_initializer="smart",
        random_state=None,
        local_search=False,
        local_search_top_k=1,
        local_search_steps=1,
        local_search_radius=0.1,
        diversity_control=True,
        diversity_threshold=0.25,
        diversity_stagnation_generations=5,
        diversity_mutation_boost=2.0,
        random_immigrants_fraction=0.1,
        adaptive_selection=False,
        selection_pressure_min=2,
        selection_pressure_max=None,
        offspring_diversity_retries=0,
        fitness_sharing=False,
        sharing_radius=0.2,
        sharing_alpha=1.0,
        final_selection=False,
        final_selection_top_k=3,
        final_selection_cv=None,
        *,
        optimizer_backend="deap",
        objective_metric=None,
        preserve_dataframe=False,
        ensemble_sample_weight=False,
    ):
        population_size = _resolve_config_value(
            evolution_config, "population_size", population_size
        )
        generations = _resolve_config_value(evolution_config, "generations", generations)
        crossover_probability = _resolve_config_value(
            evolution_config, "crossover_probability", crossover_probability
        )
        mutation_probability = _resolve_config_value(
            evolution_config, "mutation_probability", mutation_probability
        )
        tournament_size = _resolve_config_value(
            evolution_config, "tournament_size", tournament_size
        )
        elitism = _resolve_config_value(evolution_config, "elitism", elitism)
        keep_top_k = _resolve_config_value(evolution_config, "keep_top_k", keep_top_k)
        criteria = _resolve_config_value(evolution_config, "criteria", criteria)
        algorithm = _resolve_config_value(evolution_config, "algorithm", algorithm)

        population_initializer = _resolve_config_value(
            population_config, "initializer", population_initializer
        )

        n_jobs = _resolve_config_value(runtime_config, "n_jobs", n_jobs)
        pre_dispatch = _resolve_config_value(runtime_config, "pre_dispatch", pre_dispatch)
        error_score = _resolve_config_value(runtime_config, "error_score", error_score)
        return_train_score = _resolve_config_value(
            runtime_config, "return_train_score", return_train_score
        )
        use_cache = _resolve_config_value(runtime_config, "use_cache", use_cache)
        parallel_backend = _resolve_config_value(
            runtime_config, "parallel_backend", parallel_backend
        )
        verbose = _resolve_config_value(runtime_config, "verbose", verbose)

        local_search = _resolve_config_value(optimization_config, "local_search", local_search)
        local_search_top_k = _resolve_config_value(
            optimization_config, "local_search_top_k", local_search_top_k
        )
        local_search_steps = _resolve_config_value(
            optimization_config, "local_search_steps", local_search_steps
        )
        local_search_radius = _resolve_config_value(
            optimization_config, "local_search_radius", local_search_radius
        )
        diversity_control = _resolve_config_value(
            optimization_config, "diversity_control", diversity_control
        )
        diversity_threshold = _resolve_config_value(
            optimization_config, "diversity_threshold", diversity_threshold
        )
        diversity_stagnation_generations = _resolve_config_value(
            optimization_config,
            "diversity_stagnation_generations",
            diversity_stagnation_generations,
        )
        diversity_mutation_boost = _resolve_config_value(
            optimization_config, "diversity_mutation_boost", diversity_mutation_boost
        )
        random_immigrants_fraction = _resolve_config_value(
            optimization_config, "random_immigrants_fraction", random_immigrants_fraction
        )
        adaptive_selection = _resolve_config_value(
            optimization_config, "adaptive_selection", adaptive_selection
        )
        selection_pressure_min = _resolve_config_value(
            optimization_config, "selection_pressure_min", selection_pressure_min
        )
        selection_pressure_max = _resolve_config_value(
            optimization_config, "selection_pressure_max", selection_pressure_max
        )
        offspring_diversity_retries = _resolve_config_value(
            optimization_config, "offspring_diversity_retries", offspring_diversity_retries
        )
        fitness_sharing = _resolve_config_value(
            optimization_config, "fitness_sharing", fitness_sharing
        )
        sharing_radius = _resolve_config_value(
            optimization_config, "sharing_radius", sharing_radius
        )
        sharing_alpha = _resolve_config_value(optimization_config, "sharing_alpha", sharing_alpha)
        final_selection = _resolve_config_value(
            optimization_config, "final_selection", final_selection
        )
        final_selection_top_k = _resolve_config_value(
            optimization_config, "final_selection_top_k", final_selection_top_k
        )
        self._explicit_finalist_cv = final_selection_cv
        if final_selection_cv is None:
            final_selection_cv = _resolve_config_value(
                optimization_config, "final_selection_cv", final_selection_cv
            )

        self.evolution_config = evolution_config
        self.population_config = population_config
        self.runtime_config = runtime_config
        self.optimization_config = optimization_config
        self.estimator = estimator
        self.cv = cv
        self.scoring = scoring
        self.population_size = population_size
        self.generations = generations
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self._prepare_evolution()
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.max_features = max_features
        self.preserve_dataframe = preserve_dataframe
        self.verbose = verbose
        self.keep_top_k = keep_top_k
        self.criteria = criteria
        self.optimizer_backend = optimizer_backend
        self.algorithm = algorithm
        self.refit = refit
        self.objective_metric = objective_metric
        self.ensemble_sample_weight = ensemble_sample_weight
        self.n_jobs = n_jobs
        self.pre_dispatch = pre_dispatch
        self.error_score = error_score
        self.return_train_score = return_train_score
        self.log_config = log_config
        self.use_cache = use_cache
        self.parallel_backend = parallel_backend
        self.population_initializer = population_initializer
        self.random_state = random_state
        self.local_search = local_search
        self.local_search_top_k = local_search_top_k
        self.local_search_steps = local_search_steps
        self.local_search_radius = local_search_radius
        self.diversity_control = diversity_control
        self.diversity_threshold = diversity_threshold
        self.diversity_stagnation_generations = diversity_stagnation_generations
        self.diversity_mutation_boost = diversity_mutation_boost
        self.random_immigrants_fraction = random_immigrants_fraction
        self.adaptive_selection = adaptive_selection
        self.selection_pressure_min = selection_pressure_min
        self.selection_pressure_max = selection_pressure_max
        self.offspring_diversity_retries = offspring_diversity_retries
        self.fitness_sharing = fitness_sharing
        self.sharing_radius = sharing_radius
        self.sharing_alpha = sharing_alpha
        self.final_selection = final_selection
        self.final_selection_top_k = final_selection_top_k
        self.final_selection_cv = final_selection_cv
        self._validate_final_selection_top_k()

        _validate_parallel_backend(self.parallel_backend)
        _validate_error_score(self.error_score)
        _validate_population_initializer(self.population_initializer, feature_selection=True)
        self._validate_optimization_settings()

        _check_estimator_instance(self.estimator)

        self._initial_evolution["criteria_sign"] = _get_criteria_sign(self.criteria)

    def _register(self):
        from ._deap_backend import register_features

        self.criteria_sign = _get_criteria_sign(self.criteria)
        register_features(self)

    def _initialize_population(self):
        from ._deap_backend import initialize_population

        return initialize_population(self, initialize_feature_population)

    def select(self, population, k):
        from ._deap_backend import select_tournament

        return select_tournament(self, population, k)

    def _repair_individual(self, individual):
        mask_type = type(individual)
        if mask_type.__setitem__ is list.__setitem__ and mask_type.__iter__ is list.__iter__:
            # Ordinary lists and DEAP masks can replace their integer genes in bulk.
            individual[:] = [1 if value else 0 for value in individual]
        else:
            for index, value in enumerate(individual):
                individual[index] = 1 if value else 0

        count = sum(individual)
        max_features = getattr(self, "max_features", None)
        if max_features and count > max_features:
            selected = [index for index, value in enumerate(individual) if value]
            random.shuffle(selected)
            for index in selected[max_features:]:
                individual[index] = 0
        elif count == 0:
            individual[random.randrange(0, len(individual))] = 1

        return individual

    def _new_feature_individual(self):
        return self._repair_individual(self.toolbox.individual_raw())

    def mate(self, individual_1, individual_2):
        offspring_1, offspring_2 = self.toolbox.mate_raw(individual_1, individual_2)
        self._repair_individual(offspring_1)
        self._repair_individual(offspring_2)
        return offspring_1, offspring_2

    def mutate(self, individual):
        (mutated,) = self.toolbox.mutate_raw(individual)
        self._repair_individual(mutated)
        return (mutated,)

    def _individual_key(self, individual):
        return tuple(individual)

    def evaluate_population(self, individuals):
        for individual in individuals:
            self._repair_individual(individual)
        return _evaluate_population_batch(self, individuals, "current_generation_features")

    def _build_feature_evaluation_record(self, current_generation_params, cv_results):
        cv_scores = cv_results[f"test_{self.refit_metric}"]
        score = score_mean(cv_scores)

        current_generation_params["score"] = score
        current_generation_params["cv_scores"] = cv_scores
        current_generation_params["fit_time"] = cv_results["fit_time"]
        current_generation_params["score_time"] = cv_results["score_time"]

        for metric in self.metrics_list:
            current_generation_params[f"test_{metric}"] = cv_results[f"test_{metric}"]

            if self.return_train_score:
                current_generation_params[f"train_{metric}"] = cv_results[f"train_{metric}"]

        return score, current_generation_params

    def _skipped_feature_cv_results(self):
        return {
            "fit_time": np.zeros(self.n_splits_),
            "score_time": np.zeros(self.n_splits_),
            **self._constant_cv_scores(np.nan, self.n_splits_, self.return_train_score),
        }

    def _has_feature_metadata(self, method, metadata):
        if not _routing_enabled() or (not metadata and self.groups_ is None):
            return False
        estimator = self.estimator
        nested = type(estimator) in _FEATURE_SEARCHES
        unknown_receiver = False
        declarations = set()
        settings = set()
        while type(estimator) in _FEATURE_SEARCHES:
            for name, choices in _receiver_options(estimator):
                settings.add(name)
                if name != "transform_input":
                    continue
                if choices is None:
                    # A distribution cannot be inspected without drawing it.
                    unknown_receiver = True
                else:
                    for names in choices:
                        if isinstance(names, list):
                            declarations.update(key for key in names if isinstance(key, str))
            estimator = estimator.estimator
        unknown_receiver |= bool(settings & _SEARCH_RECEIVER_SETTINGS)
        if type(estimator) is Pipeline:
            if not hasattr(estimator, "transform_input"):
                return False
            if isinstance(estimator.transform_input, list):
                declarations.update(
                    name for name in estimator.transform_input if isinstance(name, str)
                )
            if not (declarations or unknown_receiver):
                return False
            if declarations and settings and _has_named_steps(estimator.steps):
                unknown_receiver |= "steps" in settings or any(
                    name in settings for name, _ in estimator.steps
                )
        elif (
            not unknown_receiver or "transform_input" not in inspect.signature(Pipeline).parameters
        ):
            return False
        if self.groups_ is not None and getattr(self, "_route_candidate_groups", True):
            metadata = {**metadata, "groups": self.groups_}
        matrices = {}
        for name, value in metadata.items():
            parts = value if isinstance(value, tuple) else (value,)
            if any(_metadata_feature_matrix(part, self.n_features) is not None for part in parts):
                matrices[name] = value
        if not matrices or unknown_receiver:
            return bool(matrices)
        router = estimator.get_metadata_routing()
        # An inner search also runs candidate fits before using its winner's fit_predict.
        for caller in ("fit", method) if nested and method != "fit" else (method,):
            consumed = {key: matrices[key] for key in router.consumes(caller, matrices)}
            if not consumed:
                continue
            try:
                routed = router.route_params(caller=caller, params=consumed)
            except UnsetMetadataPassedError:
                # Native fold fitting applies error_score to a pipeline with an unset request.
                continue
            if any(
                name in declarations
                for methods in routed.values()
                for inputs in methods.values()
                for name in inputs
            ):
                return True
        return False

    def _feature_estimator(self, estimator, mask):
        align_names = self.preserve_dataframe == "align_named_columns"
        mask_metadata = getattr(self, "_mask_fit_metadata", False)
        if not (align_names or mask_metadata) or mask.all():
            return estimator
        if align_names:
            estimator = _project_named_columns(estimator, self.X_.columns, mask)
        if mask_metadata:
            estimator = _masked_metadata_estimator(estimator, mask)
        return estimator

    def _select_feature_columns(self, mask):
        if self.preserve_dataframe:
            return self.X_.iloc[:, mask]
        return self.X_[:, mask]

    def _evaluate_individual(self, individual, n_jobs=None, *, from_cache_key=False):
        # Both evaluation entry points repair the mask before cache lookup.
        if from_cache_key:
            bool_individual = np.frombuffer(bytearray(individual), dtype=bool).copy()
        else:
            bool_individual = np.array(individual, dtype=bool)

        current_generation_params = {"features": bool_individual}

        n_selected_features = np.count_nonzero(bool_individual)

        max_features = getattr(self, "max_features", None)

        if not n_selected_features or (
            max_features is not None and n_selected_features > max_features
        ):
            current_generation_params["skipped_invalid_mask"] = True
            cv_results = self._skipped_feature_cv_results()
            _, current_generation_params = self._build_feature_evaluation_record(
                current_generation_params, cv_results
            )

            # Invalid masks also lose ties with valid masks whose CV is non-finite.
            fitness_result = [_evolution_score(np.nan, self.criteria_sign), np.inf]

            return fitness_result, current_generation_params, False, True

        # cross_validate clones the estimator for each fold. Logging still needs
        # its own candidate estimator.
        local_estimator = self.estimator if self.log_config is None else clone(self.estimator)

        cv_results = self._cross_validate_candidate(
            self._feature_estimator(local_estimator, bool_individual),
            self._select_feature_columns(bool_individual),
            self._cv_splits,
            n_jobs=n_jobs,
            return_train_score=self.return_train_score,
        )

        score, current_generation_params = self._build_feature_evaluation_record(
            current_generation_params, cv_results
        )

        # Uses the log config to save in remote log server (e.g MLflow)
        if self.log_config is not None and cv_results["fit_time"] is not None:
            self.log_config.create_run(
                parameters=current_generation_params,
                score=score,
                estimator=local_estimator,
            )

        fitness_result = [_evolution_score(score, self.criteria_sign), n_selected_features]

        return fitness_result, current_generation_params, True, False

    def evaluate(self, individual):
        """
        Compute the cross-validation scores and record the logbook and mlflow (if specified)
        Parameters
        ----------
        individual: Individual object
            The individual (set of features) that is being evaluated

        Returns
        -------
        fitness: List
            Returns a list with two values.
            The first one is the corresponding to the cv-score
            The second one is the number of features selected

        """

        # Convert the individual to a tuple to use as a key in the cache
        self._repair_individual(individual)
        individual_key = self._individual_key(individual) if self.use_cache else None

        # Check if the individual has already been evaluated
        if self.use_cache and individual_key in self.fitness_cache:
            cached_result = self.fitness_cache[individual_key]
            # Ensure the logbook is updated even if the individual is cached
            record_candidate(self, cached_result["current_generation_features"])
            _record_fit_stats(self, evaluated=1, cache_hits=1)
            return cached_result["fitness"]

        candidate_n_jobs = self.n_jobs if self.parallel_backend == "cv" else 1
        (
            fitness_result,
            current_generation_params,
            used_cv,
            skipped_invalid,
        ) = self._evaluate_individual(
            individual,
            n_jobs=candidate_n_jobs,
        )
        current_generation_params = record_candidate(
            self,
            current_generation_params,
        )

        if self.use_cache:
            # Store the fitness result and the current generation features in the cache
            self.fitness_cache[individual_key] = {
                "fitness": fitness_result,
                "current_generation_features": current_generation_params,
            }

        _record_fit_stats(
            self,
            evaluated=1,
            unique=1,
            cv_calls=int(used_cv),
            skipped=int(skipped_invalid),
        )

        return fitness_result

    def _archived_feature_row(self, records, archived_score, mask):
        means = self.cv_results_[f"mean_test_{self.refit_metric}"]
        finite = np.isfinite(archived_score)
        checked = None
        n_records = len(records)
        if (
            n_records >= 128
            and 4 * self.fit_stats_.get("unique_candidates", n_records) <= n_records
        ):
            checked = set()
        for index, row in enumerate(records):
            score = row.get("score", means[index])
            # The archive treats every non-finite score as the same worst fitness.
            if score == archived_score or (not finite and not np.isfinite(score)):
                features = row["features"]
                if checked is not None and type(features) is np.ndarray and features.dtype == bool:
                    # Retain each score match's first row among shared cached masks.
                    identity = id(features)
                    if identity in checked:
                        continue
                    checked.add(identity)
                if np.array_equal(features, mask):
                    return index

        # Older checkpoints can have an archived score without its exact row.
        # Keep the selected mask and use its best available search result.
        ranks = self.cv_results_[f"rank_test_{self.refit_metric}"]
        matching = (
            index for index, row in enumerate(records) if np.array_equal(row["features"], mask)
        )
        return min(matching, key=ranks.__getitem__, default=None)

    @_FitWithEstimatorWeights
    @_with_sklearn_fit_callbacks
    def fit(self, X, y=None, callbacks=None, groups=None, **fit_params):
        """
        Main method of GAFeatureSelectionCV, starts the optimization
        procedure with to find the best features set

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data to fit, such as a list, array, or DataFrame.
            Use a compatible estimator or encoder for categorical columns.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs), \
            default=None
            Pass a target matrix for an estimator that supports multi-output
            or multilabel targets, or when a scorer uses multiple outputs.
            Omit y for an unsupervised estimator and scorer.
        callbacks: list or callable
            One or a list of the callbacks methods available in
            :class:`~sklearn_genetic.callbacks`.
            The callback is evaluated after fitting the estimators from the generation 1.
        groups : array-like of shape (n_samples,), default=None
            Group labels for splitters such as :class:`~sklearn.model_selection.GroupKFold`.
            With metadata routing enabled, candidates and scorers that request
            these labels receive the groups for their training or scoring rows.
        **fit_params : dict of str -> object
            Parameters for candidate and finalist cross-validation and final
            refit, such as ``sample_weight``. With metadata routing enabled,
            scikit-learn routes them to the estimator and scorers according
            to their requests. For a pipeline with ``transform_input``,
            full-width validation matrices requested under the listed names
            receive the candidate's feature mask before preprocessing.
            Scikit-learn slices sample-aligned parameters by fold. The final
            refit applies the winning mask.
        """

        return self._fit_search(X, y, callbacks, groups, fit_params)

    def _fit_search(self, X, y, callbacks, groups, fit_params, *, method="fit", winner_params=None):
        self._clear_fit_details()
        _check_required_target(self.estimator, y)

        _check_feature_selection_input(self.estimator)
        preserve_frame = self.preserve_dataframe
        if not isinstance(preserve_frame, (bool, np.bool_)) and not (
            isinstance(preserve_frame, str) and preserve_frame == "align_named_columns"
        ):
            raise ValueError("preserve_dataframe must be a boolean or 'align_named_columns'")
        if preserve_frame:
            _check_feature_dataframe(X)
        _check_feature_names(self, X, reset=True)
        input_format = _SelectionInput.from_selector(self)
        checks = {
            "dtype": None if input_format.raw else "numeric",
            _FINITE_CHECK: "allow-nan" if input_format.allow_nan else True,
        }
        if y is None and _is_outlier_detector(self.estimator):
            # Let the wrapped detector decide whether non-finite values are valid.
            checks[_FINITE_CHECK] = False
        if not preserve_frame:
            numeric = _numeric_search_input(
                X, self.estimator, raw=input_format.raw, finite=checks[_FINITE_CHECK]
            )
            if numeric is not None:
                X = numeric
                checks["dtype"] = None
            elif input_format.raw and not input_format.native_array:
                X = _raw_feature_input(
                    X,
                    finite=checks[_FINITE_CHECK],
                    stack_passthrough=input_format.stack_passthrough,
                )
        # Keep compressed inputs in place; other sparse formats need column slicing.
        sparse_formats = ("csc", "csr")
        if y is None:
            self.X_, self.y_ = X, None
        else:
            accepts_matrix, matrix_required = _feature_target_format(self.estimator, y)
            if preserve_frame:
                self.X_, self.y_ = X, _check_y(y, multi_output=accepts_matrix, estimator=self)
                check_consistent_length(self.X_, self.y_)
            else:
                self.X_, self.y_ = check_X_y(
                    X,
                    y,
                    accept_sparse=sparse_formats,
                    multi_output=accepts_matrix,
                    **checks,
                )
            # Preserve the usual column-vector conversion for single-output fits.
            if (
                accepts_matrix
                and not matrix_required
                and self.y_.ndim == 2
                and self.y_.shape[1] == 1
                and not issparse(self.y_)
            ):
                self.y_ = column_or_1d(self.y_, warn=True)
        self.groups_ = groups
        self._fit_params = fit_params
        _check_fit_params_supported(self.estimator, fit_params)

        if not preserve_frame and y is None:
            self.X_ = check_array(X, accept_sparse=sparse_formats, **checks)

        if not preserve_frame and input_format.parallel and checks[_FINITE_CHECK]:
            _check_object_infinity(self.X_)

        self.n_features = self.X_.shape[1]

        # Make sure the callbacks are valid
        self.callbacks = check_callback(callbacks)
        optimizer = self._validate_backend()

        checkpoint, context = self._prepare_checkpoint(optimizer)
        legacy_checkpoint = checkpoint if optimizer is None else None
        if (
            legacy_checkpoint is not None
            and legacy_checkpoint["estimator_state"].get("preserve_dataframe", False)
            != preserve_frame
        ):
            raise ValueError(
                "Checkpoint uses a different preserve_dataframe setting. Use a new checkpoint path."
            )
        runtime = _restore_legacy_checkpoint(self, legacy_checkpoint)
        if method != "fit" and not self.refit:
            raise ValueError(f"{method} requires refitting the winning estimator")
        if legacy_checkpoint is not None:
            _check_feature_selection_input(self.estimator)
            input_format = _SelectionInput.from_selector(self)
        restored_adapter_state = runtime.get("adapter_state")
        if optimizer is None:
            _validate_search_counts(self, "DEAP")
        self._n_iterations = int(self.generations) + 1

        _validate_parallel_backend(self.parallel_backend, n_jobs=self.n_jobs)
        _validate_error_score(self.error_score)
        _validate_population_initializer(self.population_initializer, feature_selection=True)
        self.features_proportion = None
        max_features = getattr(self, "max_features", None)
        if max_features is not None:
            if (
                isinstance(max_features, (bool, np.bool_))
                or not isinstance(max_features, Integral)
                or not 1 <= max_features <= self.n_features
            ):
                raise ValueError("max_features must be an integer between 1 and n_features or None")
            self.features_proportion = max_features / self.n_features

        # Seed after the checkpoint (if any) is loaded: ``self.__dict__.update()``
        # above may have just replaced ``self.random_state`` with the value from
        # a resumed run's checkpoint, and seeding before that point would use the
        # pre-resume value instead (see #299).
        _seed_global_rngs(self.random_state)

        self._validate_optimization_settings()
        self._validate_final_selection_mode()
        self._configure_adapters()
        if restored_adapter_state is not None:
            # Restore the crossover/mutation adapter step counters so the
            # schedule continues from where the previous run left off
            # instead of restarting from step 0 (see adapter checkpoint).
            self.crossover_adapter.load_state_dict(restored_adapter_state["crossover"])
            self.mutation_adapter.load_state_dict(restored_adapter_state["mutation"])
        elif legacy_checkpoint is None:
            self.fitness_cache = {}
            _reset_adapters(self)

        # Preserve cumulative counters across a resume instead of zeroing them,
        # so e.g. ``cache_hits``/``evaluated_candidates`` reflect the whole run.
        self.fit_stats_ = runtime.get("fit_stats_") or _create_fit_stats()
        self._resume_generation_log = (
            legacy_checkpoint.get("logbook") if legacy_checkpoint else None
        )

        self._set_search_scoring(checkpoint)

        self._set_search_splits(checkpoint, optimizer, runtime)
        if self._has_feature_metadata("fit", self._fit_params):
            self._mask_fit_metadata = True

        _restore_search_rngs(runtime.get("rng_state"))
        self.criteria_sign = _get_criteria_sign(self.criteria)
        vars(self).pop("_initial_evolution", None)
        with self._fit_callback_task("search"):
            log, n_gen = self._run_optimizer(optimizer, runtime, checkpoint, context)

        # Update the _n_iterations value as the algorithm could stop earlier due a callback
        self._n_iterations = n_gen

        records = candidate_records(self)
        check_masks = legacy_checkpoint is not None or self.fit_stats_.get(
            "skipped_invalid_candidates"
        )
        self.cv_results_ = create_feature_selection_cv_results_(
            records=records,
            return_train_score=self.return_train_score,
            metrics=self.metrics_list,
            greater_is_better=self.criteria == "max",
            unique_candidates=self.fit_stats_.get("unique_candidates"),
            mask_limit=(self.max_features or self.n_features) if check_masks else None,
        )

        self._set_search_history(log)

        best_features = np.array(self._hof[0], dtype=bool)
        run_finalists = self.refit and self.final_selection
        index = None
        if not run_finalists:
            archived_score = (
                self._hof[0].fitness.values[0]
                if optimizer is None
                else self._feature_elites[0][0][1][0]
            )
            index = self._archived_feature_row(records, archived_score, best_features)
            skipped = self.cv_results_.get("skipped_invalid_mask")
            if index is not None and (
                records[index]["fit_time"] is None or (skipped is not None and skipped[index])
            ):
                index = int(self._top_candidate_indices()[0])
                best_features = np.array(self.cv_results_["features"][index], dtype=bool)

        if run_finalists or callable(self.refit):
            self.best_index_, best_score, selected = self._select_final_candidate(
                allow_fold_reuse=legacy_checkpoint is None
                or (context is not None and self._copy_cv_indices),
                original_best_index=index,
            )
            if best_score is not None:
                self.best_score_ = best_score
            best_features = np.asarray(selected["features"], dtype=bool)
        elif index is not None:
            self.best_index_ = index
            self.best_score_ = _reported_score(
                self.cv_results_[f"mean_test_{self.refit_metric}"][index]
            )

        with ExitStack() as refit_events:
            if self.refit:
                best_estimator = clone(self.estimator)
                if method == "fit":
                    _, refit_params = self._candidate_scoring_and_metadata(
                        best_estimator, refit=True
                    )
                else:
                    self._mask_fit_metadata = self._has_feature_metadata(method, winner_params)
                targets = self._target_args(self.y_)
                trainer = self._feature_estimator(best_estimator, best_features)
                refit_events.enter_context(
                    self._fit_callback_task("refit-with-best-params", trainer, params=winner_params)
                )
                with self._measure_refit():
                    columns = self._select_feature_columns(best_features)
                    if method == "fit":
                        trainer.fit(columns, *targets, **refit_params)
                    else:
                        response = self._fit_winner_response(
                            method, trainer, columns, targets, winner_params
                        )
                if trainer is not best_estimator:
                    best_estimator = _restore_feature_estimator(trainer)
                self.best_estimator_ = self.estimator_ = best_estimator

            if optimizer is None:
                self.hof = self._hof
            self.best_features_ = self.support_ = best_features
            self._preserved_dataframe_ = bool(preserve_frame)
            self._selection_input_ = input_format
            if (
                input_format.raw and isinstance(self.X_, np.ndarray) and self.X_.dtype.kind == "O"
            ) or (
                preserve_frame
                and (_mixed_nullable_frame(self.X_) or _frame_rounds_integers(self.X_))
            ):
                self._object_feature_values_ = True
        return self if method == "fit" else response

    def _more_tags(self):
        tags = {"allow_nan": _allows_nan(self.estimator)}
        if validate_data is None:
            first = _feature_pipeline_step(self.estimator)
            if first is not None:
                inputs = _safe_tags(first)
                tags["allow_nan"] = tags["allow_nan"] or _feature_step_allows_nan(first)
                input_types = inputs["X_types"]
                if "2darray" in input_types:
                    text_types = [kind for kind in ("categorical", "string") if kind in input_types]
                    tags["X_types"] = ["2darray", *text_types]
            return _set_search_target_tags(self, tags)
        return tags

    def _add_held_out_metric(self, router, scorer):
        if isinstance(scorer, dict):
            objective = self.objective_metric if callable(self.refit) else self.refit
            scorer = scorer.get(getattr(self, "refit_metric", objective))
        else:
            scorer = self._score_receiver(scorer)
        request = get_routing_for_object(scorer)
        # The selector's set_score_request owns held-out weights. A scorer can
        # already use an independent sample_weight alias for the inner folds.
        _exclude_owned_metadata(request, "score", "sample_weight", exclude_score_aliases=True)
        return router.add(
            metric=request, method_mapping=MethodMapping().add(caller="score", callee="score")
        )

    def get_metadata_routing(self):
        """Expose metadata requests for fitting, feature selection and scoring."""
        scorer, _ = self._configured_scorer(allow_none=True)
        request = self._group_metadata_request(self.cv)
        if not self.refit:
            request.score.add_request(param="sample_weight", alias=False)
        router = self._fit_metadata_router(self.estimator, scorer)
        if self.refit:
            self._add_held_out_metric(router, getattr(self, "scorer_", scorer))
        router = self._add_training_routing(self._add_split_metadata(router), ("fit_predict",))
        return self._add_response_routing(router.add_self_request(request))

    @property
    def _estimator_type(self):
        if not self.refit:
            return None
        if validate_data is None:
            return getattr(self.estimator, "_estimator_type", None)
        return get_tags(self.estimator).estimator_type

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        wrapped = get_tags(self.estimator)
        first = _feature_pipeline_step(self.estimator)
        inputs = (
            wrapped.input_tags
            if first is None or first is self.estimator
            else _feature_input_tags(first)
        )
        # The first pipeline step receives the selected raw values and can
        # impute them before they reach a downstream estimator.
        # A ColumnTransformer validates values in the branches that receive them.
        tags.input_tags.allow_nan = wrapped.input_tags.allow_nan or (
            first is not None and _feature_step_allows_nan(first)
        )
        tags.input_tags.sparse = wrapped.input_tags.sparse and not self.preserve_dataframe
        tags.input_tags.categorical = inputs.two_d_array and inputs.categorical
        tags.input_tags.string = inputs.two_d_array and inputs.string
        if self.refit:
            tags.estimator_type = wrapped.estimator_type
            tags.classifier_tags = deepcopy(wrapped.classifier_tags)
            tags.regressor_tags = deepcopy(wrapped.regressor_tags)
        return _set_search_target_tags(self, tags)

    def __sklearn_is_fitted__(self):
        return "best_features_" in vars(self)

    def _supports_response(self, name):
        if name == "score" and (
            hasattr(self, "scorer_")
            or self.scoring is not None
            or _is_outlier_detector(self.estimator)
        ):
            return True
        return hasattr(getattr(self, "best_estimator_", self.estimator), name)

    def __getattr__(self, name):
        # NotFittedError is also an AttributeError: direct callers keep the refit
        # diagnostic, while sklearn's capability checks see a transformer.
        if (
            name
            in {
                "predict",
                "predict_proba",
                "predict_log_proba",
                "decision_function",
                "score",
                "score_samples",
            }
            and not vars(self).get("refit", True)
            and self._supports_response(name)
        ):
            raise NotFittedError(
                f"This GAFeatureSelectionCV instance is not fitted for {name} because refit=False. "
                "Set refit=True and call fit to use this method."
            )
        return super().__getattr__(name)

    @property
    def n_features_(self):
        """Number of selected features in the support mask."""
        return int(np.count_nonzero(self.support_))

    @property
    def classes_(self):
        """Class labels of the refitted classifier."""
        if not self.refit:
            raise AttributeError("classes_ requires refit=True")
        return self.best_estimator_.classes_

    @property
    def n_features_in_(self):
        """Number of features seen during `fit`."""
        # For consistency with other estimators we raise a AttributeError so
        # that hasattr() fails if the estimator isn't fitted.
        if not self.__sklearn_is_fitted__():
            raise AttributeError(
                "{} object has no n_features_in_ attribute.".format(self.__class__.__name__)
            )

        return self.n_features

    def _get_support_mask(self):
        if not self.__sklearn_is_fitted__():
            raise NotFittedError(
                "This GAFeatureSelectionCV instance is not fitted yet. "
                "Call 'fit' before using this estimator."
            )
        return self.best_features_

    def __getstate__(self):
        state = super().__getstate__()
        if state.pop("_recovered_selection_input", False):
            # A nested selector contributes its saved state to the outer checkpoint's
            # fingerprint. Preserve the legacy representation while it is recoverable.
            saved = state["_selection_input_"]
            recoverable = (
                saved if "best_estimator_" in state else _SelectionInput.from_selector(self)
            )
            if type(saved) is type(recoverable) and saved == recoverable:
                del state["_selection_input_"]
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if "best_features_" in state and "_selection_input_" not in state:
            # Older files kept the winner even if set_params later replaced its template.
            template = self.estimator
            try:
                self.estimator = getattr(self, "best_estimator_", template)
                self._selection_input_ = _SelectionInput.from_selector(self)
                self._recovered_selection_input = True
            finally:
                self.estimator = template

    def _fitted_selection_input(self):
        # Before fit, sklearn's validation still uses the configured estimator.
        saved = getattr(self, "_selection_input_", None)
        return _SelectionInput.from_selector(self) if saved is None else saved

    def transform(self, X):
        """Keep the selected features, returning CSR for sparse input."""
        named_frame = (
            isinstance(X, pd.DataFrame)
            and _get_output_config("transform", estimator=self)["dense"] != "default"
        )
        if (
            getattr(self, "_preserved_dataframe_", False)
            and not named_frame
            and _mixed_nullable_frame(X)
        ):
            return _nullable_frame_values(self._transform_dataframe(X))
        if named_frame:
            return _SELECTOR_TRANSFORM(self, X)
        input_format = self._fitted_selection_input()
        finite = (
            "allow-nan"
            if input_format.parallel and input_format.allow_nan
            else not input_format.allow_nan
        )
        if (
            type(X) in (csc_matrix, csc_array)
            and X.nnz >= _CSC_TRANSFORM_MIN_ENTRIES
            and type(self) is GAFeatureSelectionCV
        ):
            support = getattr(self, "best_features_", None)
            if (
                support is not None
                and getattr(self._transform, "__func__", None) is SelectorMixin._transform
                and 2 * np.count_nonzero(support) <= support.size
            ):
                # Validate all columns and convert only the selected CSC slice to CSR.
                reduced = self._transform_validated(X, "csc", finite, input_format)
                return reduced.tocsr() if issparse(reduced) else reduced

        return self._transform_validated(X, "csr", finite, input_format)

    def inverse_transform(self, X):
        """Restore original column positions, filling removed columns with zeros.

        Dense inputs can contain NaN when the wrapped estimator supports it.
        """
        if issparse(X):
            interface = get_config().get("sparse_interface")
            if (
                type(self) is not GAFeatureSelectionCV
                or type(X) not in (csc_matrix, csc_array, csr_matrix, csr_array)
                or X.ndim != 2
                or X.shape[1] == 0
                or interface not in (None, "spmatrix", "sparray")
            ):
                return super().inverse_transform(X)

            support = self.get_support()
            if type(support) is not np.ndarray or support.dtype != bool or support.ndim != 1:
                return super().inverse_transform(X)
            if X.shape[1] != support.sum():
                raise ValueError("X has a different shape than during fitting.")

            X = X.tocsc()
            # Scatter stored column lengths into the output pointer buffer,
            # then accumulate in place. Removed columns have length zero.
            indptr = np.zeros(support.size + 1, dtype=np.result_type(X.indptr.dtype, np.int_))
            indptr[1:][support] = np.diff(X.indptr)
            np.cumsum(indptr, out=indptr)
            storage = (X.data, X.indices, indptr)
            shape = (X.shape[0], support.size)
            if interface is None:
                return csc_matrix(storage, shape=shape, dtype=X.dtype)
            restored = csc_array(storage, shape=shape, dtype=X.dtype)
            return csc_matrix(restored) if interface == "spmatrix" else restored

        if not self._fitted_selection_input().allow_nan:
            return super().inverse_transform(X)

        support = self.get_support()
        selected = check_array(X, dtype=None, **{_FINITE_CHECK: "allow-nan"})
        if selected.shape[1] != support.sum():
            raise ValueError("X has a different shape than during fitting.")
        restored = np.zeros((selected.shape[0], support.size), dtype=selected.dtype)
        restored[:, support] = selected
        return restored

    def _transform_dataframe(self, X):
        _check_feature_dataframe(X)
        if validate_data is None:
            self._validate_data(X, reset=False, cast_to_ndarray=False)
        else:
            validate_data(self, X, reset=False, skip_check_array=True)
        return self._transform(X)

    def _transform_for_prediction(self, X):
        if not self._fitted:
            raise NotFittedError(
                f"This GAFeatureSelectionCV instance is not fitted yet "
                f"or used refit=False. Call 'fit' with appropriate "
                f"arguments before using this estimator."
            )
        if getattr(self, "_preserved_dataframe_", False):
            return self._transform_dataframe(X)
        # Keep compressed inputs in their existing format for the wrapped estimator.
        input_format = self._fitted_selection_input()
        finite = "allow-nan" if input_format.allow_nan else True
        numeric = _numeric_search_input(
            X,
            self.best_estimator_,
            raw=input_format.raw,
            finite=finite,
            fitted_dtype=getattr(getattr(self, "X_", None), "dtype", None),
        )
        if numeric is not None:
            X = numeric
        return self._transform_validated(X, ("csr", "csc"), finite, input_format)

    def _transform_validated(self, X, accept_sparse, finite, input_format):
        force_object = not input_format.native_array and getattr(
            self, "_object_feature_values_", False
        )
        if (
            not input_format.native_array
            and isinstance(X, (list, tuple, pd.DataFrame))
            and (force_object or getattr(self, "_preserved_dataframe_", False) or input_format.raw)
        ):
            X = _raw_feature_input(
                X, finite=finite, stack_passthrough=input_format.stack_passthrough
            )
        options = {
            "reset": False,
            "dtype": None,
            "accept_sparse": accept_sparse,
            _FINITE_CHECK: finite,
        }
        if validate_data is None:
            X = self._validate_data(X, **options)
        else:
            X = validate_data(self, X, **options)
        if finite and input_format.parallel:
            _check_object_infinity(X)
        if force_object and isinstance(X, np.ndarray) and X.dtype.kind in "biufUS":
            # Encoders fitted on object categories also need object values at prediction.
            X = X.astype(object)
        return self._transform(X)

    @available_if(_search_estimator_has("decision_function"))
    def decision_function(self, X, **params):
        """Call decision_function on the estimator with the best found features.
       Only available if ``refit=True`` and the underlying estimator supports
       ``decision_function``.

       Parameters
       ----------
       X : indexable, length n_samples
           Must fulfill the input assumptions of the
           underlying estimator.

       Returns
       -------
       y_score : ndarray of shape (n_samples,) or (n_samples, n_classes) \
               or (n_samples, n_classes * (n_classes-1) / 2)
           Result of the decision function for `X` based on the estimator with
           the best found parameters.
       """
        X = self._transform_for_prediction(X)
        return self._call_refitted_estimator("decision_function", "predictor", X, params)

    @available_if(_search_estimator_has("predict"))
    def predict(self, X, **params):
        """Call predict on the estimator with the best found features.
        Only available if ``refit=True`` and the underlying estimator supports
        ``predict``.

        Parameters
        ----------
        X : indexable, length n_samples
            Must fulfill the input assumptions of the
            underlying estimator.
        **params : dict
            Prediction parameters for the refitted estimator, such as
            ``return_std=True`` for a regressor that estimates uncertainty.

        Returns
        -------
        y_pred : estimator-specific output
            The wrapped estimator's predictions, including any requested uncertainty.
        """
        X = self._transform_for_prediction(X)
        return self._call_refitted_estimator("predict", "predictor", X, params)

    @available_if(_search_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X, **params):
        """Call predict_log_proba on the estimator with the best found features.
        Only available if ``refit=True`` and the underlying estimator supports
        ``predict_log_proba``.

        Parameters
        ----------
        X : indexable, length n_samples
            Must fulfill the input assumptions of the
            underlying estimator.

        Returns
        -------
        y_pred : ndarray or list of ndarray
            Predicted class log-probabilities for `X` based on the estimator
            with the best found parameters, in the fitted `classes_` order.
            Multi-output classifiers can return one array per output.
        """
        X = self._transform_for_prediction(X)
        return self._call_refitted_estimator("predict_log_proba", "predictor", X, params)

    @available_if(_search_estimator_has("predict_proba"))
    def predict_proba(self, X, **params):
        """Call predict_proba on the estimator with the best found features.
        Only available if ``refit=True`` and the underlying estimator supports
        ``predict_proba``.

        Parameters
        ----------
        X : indexable, length n_samples
            Must fulfill the input assumptions of the
            underlying estimator.

        Returns
        -------
        y_pred : ndarray or list of ndarray
            Predicted class probabilities for `X` based on the estimator with
            the best found parameters, in the fitted `classes_` order.
            Multi-output classifiers can return one array per output.
        """
        X = self._transform_for_prediction(X)
        return self._call_refitted_estimator("predict_proba", "predictor", X, params)

    def _can_score(self):
        return self.refit and self._supports_response("score")

    @available_if(_search_estimator_has("score_samples"))
    def score_samples(self, X):
        """Return per-sample scores from the refitted estimator on selected features."""
        X = self._transform_for_prediction(X)
        return self.best_estimator_.score_samples(X)

    @available_if(_can_score)
    def score(self, X, y=None, *, sample_weight=None, **params):
        """Return the score on the given data, if the estimator has been refit.
        This uses the configured scorer, including the default anomaly scorer
        for an outlier detector with ``scoring=None``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data, where `n_samples` is the number of samples and
            `n_features` is the number of features.
        y : array-like of shape (n_samples, n_output) \
            or (n_samples,), default=None
            Target relative to X for classification or regression;
            None for unsupervised learning.
        sample_weight : array-like of shape (n_samples,), default=None
            Weights for the samples being scored. Passed to the selected
            scorer when supplied.
        **params : dict
            Additional metadata requested by the selected scorer when
            scikit-learn metadata routing is enabled.

        Returns
        -------
        score : float
            The score for the selected features.
        """
        X = self._transform_for_prediction(X)
        scorer = self.scorer_[self.refit_metric] if isinstance(self.scorer_, dict) else self.scorer_
        targets = self._target_args(y)
        if params:
            _raise_for_params(params, self, "score")
            router = self._add_held_out_metric(
                MetadataRouter(owner=type(self).__name__), self.scorer_
            )
            params = process_routing(router, "score", **params).metric.score
        if sample_weight is not None:
            params["sample_weight"] = sample_weight
        return scorer(self.best_estimator_, X, *targets, **params)


# helpers

_NATIVE_PARAMETER_EVALUATOR = GASearchCV._evaluate_individual
_NATIVE_PARAMETER_REPAIR = GASearchCV._repair_individual
_NATIVE_PARAMETER_REPAIR_VALUE = GASearchCV._repair_value
_NATIVE_INTEGER_CLIP = Integer._round_and_clip
_NATIVE_INTEGER_SAMPLE = Integer.sample


def _uses_prepared_integer_evaluation(estimator):
    # Native integer repair always returns an in-range Python integer.
    return (
        type(estimator) is GASearchCV
        and getattr(estimator._evaluate_individual, "__func__", None) is _NATIVE_PARAMETER_EVALUATOR
        and getattr(estimator._repair_individual, "__func__", None) is _NATIVE_PARAMETER_REPAIR
        and estimator._repair_value is _NATIVE_PARAMETER_REPAIR_VALUE
        and all(
            type(dimension) is Integer
            and type(dimension.lower) is type(dimension.upper) is int
            and getattr(dimension._round_and_clip, "__func__", None) is _NATIVE_INTEGER_CLIP
            and getattr(dimension.sample, "__func__", None) is _NATIVE_INTEGER_SAMPLE
            for dimension in estimator.space.param_grid.values()
        )
    )


# Preserve class and instance overrides when dispatching validated backend rows.
_NATIVE_FEATURE_EVALUATION = GAFeatureSelectionCV.evaluate_population
_NATIVE_FEATURE_INDIVIDUAL_EVALUATOR = GAFeatureSelectionCV._evaluate_individual
_NATIVE_FEATURE_KEY = GAFeatureSelectionCV._individual_key
_NATIVE_FEATURE_REPAIR = GAFeatureSelectionCV._repair_individual
_NATIVE_FEATURE_INITIALIZER = initialize_feature_population
_NATIVE_FEATURE_SAMPLE = GAFeatureSelectionCV._new_feature_individual


def _uses_native_feature_evaluation(estimator):
    return (
        type(estimator) is GAFeatureSelectionCV
        and getattr(estimator.evaluate_population, "__func__", None) is _NATIVE_FEATURE_EVALUATION
        and getattr(estimator._repair_individual, "__func__", None) is _NATIVE_FEATURE_REPAIR
    )


def _uses_cached_feature_mask(estimator, evaluate):
    return (
        _uses_native_feature_evaluation(estimator)
        and getattr(evaluate, "__func__", None) is _NATIVE_FEATURE_INDIVIDUAL_EVALUATOR
        and getattr(estimator._individual_key, "__func__", None) is _NATIVE_FEATURE_KEY
        and issparse(estimator.X_)
    )


def _uses_native_feature_initialization(estimator, initializer):
    # Smart, spread and warm-start masks are built within the feature bounds.
    # Random initialization uses a sampler that repairs each mask on creation.
    return (
        initializer is _NATIVE_FEATURE_INITIALIZER
        and _uses_native_feature_evaluation(estimator)
        and (
            estimator.population_initializer != "random"
            or getattr(estimator._new_feature_individual, "__func__", None)
            is _NATIVE_FEATURE_SAMPLE
        )
    )


def ind_fitness_values(ind):
    return ind.fitness.values
