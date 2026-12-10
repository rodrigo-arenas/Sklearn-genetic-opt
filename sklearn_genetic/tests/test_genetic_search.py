import inspect
from types import SimpleNamespace

import pytest
from deap import tools
from sklearn.base import clone
from sklearn.datasets import load_digits, load_diabetes
from sklearn.ensemble import IsolationForest, StackingRegressor
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    BaseCrossValidator,
    KFold,
    ParameterGrid,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import make_scorer

import numpy as np
import pandas as pd

from .. import (
    EvolutionConfig,
    GAFeatureSelectionCV,
    GASearchCV,
    OptimizationConfig,
    PopulationConfig,
    RuntimeConfig,
)
from ..space import Integer, Categorical, Continuous
from .. import genetic_search
from .. import evaluation
from ..optimizer_control import replace_duplicate_candidates
from ..callbacks import (
    ThresholdStopping,
    DeltaThreshold,
    ConsecutiveStopping,
    TimerStopping,
    ProgressBar,
    ModelCheckpoint,
)

from ..schedules import ExponentialAdapter, InverseAdapter

data = load_digits()
label_names = data["target_names"]
y = data["target"]
X = data["data"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)


class _UngroupedCV:
    def __init__(self, n_splits=2):
        self.n_splits = n_splits

    def split(self, X, y=None):
        yield from KFold(self.n_splits).split(X, y)


def _small_search(search_type, estimator, **options):
    return search_type(
        estimator,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
        **options,
    )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_unfitted_searches_follow_sklearn_constructor_attribute_contract(search_type):
    from sklearn.utils.estimator_checks import check_no_attributes_set_in_init

    params = {"param_grid": {"max_depth": Integer(1, 3)}} if search_type is GASearchCV else {}
    search = _small_search(search_type, DecisionTreeClassifier(random_state=17), **params)
    check_no_attributes_set_in_init(search_type.__name__, search)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_fitted_searches_follow_sklearn_runtime_attribute_contract(search_type):
    from sklearn.utils.estimator_checks import check_dont_overwrite_parameters

    params = {"param_grid": {"max_depth": Integer(1, 3)}} if search_type is GASearchCV else {}
    search = _small_search(search_type, DecisionTreeClassifier(random_state=17), cv=2, **params)
    check_dont_overwrite_parameters(search_type.__name__, search)


@pytest.mark.parametrize(
    "estimator", [DecisionTreeClassifier(random_state=17), DecisionTreeRegressor(random_state=17)]
)
def test_search_reports_tree_support_for_column_targets(estimator):
    from sklearn.utils.estimator_checks import check_supervised_y_2d

    pipeline = make_pipeline(StandardScaler(), estimator)
    search = _small_search(
        GASearchCV,
        pipeline,
        cv=2,
        param_grid={"standardscaler__with_mean": Categorical([True, False])},
    )
    check_supervised_y_2d("GASearchCV", search)


def test_multilabel_classifier_search_exposes_its_cv_capabilities_without_refit():
    from sklearn.base import is_classifier

    features, target = load_diabetes(return_X_y=True)
    labels = np.column_stack((target > 110, target > 180))
    tree = DecisionTreeClassifier(random_state=17)
    search = _small_search(
        GASearchCV, tree, cv=2, param_grid={"max_depth": Categorical([2])}, refit=False
    ).fit(features[:60], labels[:60])

    expected = cross_val_score(
        clone(tree).set_params(max_depth=2), features[:60], labels[:60], cv=2
    )
    assert search.best_score_ == pytest.approx(expected.mean())
    assert is_classifier(search) and not hasattr(search, "predict")
    if genetic_search.validate_data is None:
        assert search._get_tags()["multilabel"]
    else:
        assert genetic_search.get_tags(search).classifier_tags.multi_label


@pytest.mark.parametrize(
    "search_type, kind",
    [(GASearchCV, "matrix_only"), (GASearchCV, "positive"), (GAFeatureSelectionCV, "positive")],
)
def test_sklearn_repeated_fit_uses_the_pipeline_target_domain(search_type, kind):
    from sklearn.linear_model import GammaRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.utils.estimator_checks import check_fit_idempotent

    model = GammaRegressor() if kind == "positive" else MultiOutputRegressor(Ridge())
    pipeline = make_pipeline(StandardScaler(), model)
    params = (
        {"param_grid": {"standardscaler__with_mean": Categorical([True, False])}}
        if search_type is GASearchCV
        else {}
    )
    search = _small_search(search_type, pipeline, cv=2, **params)
    check_fit_idempotent(search_type.__name__, search)


@pytest.mark.parametrize("selector_type", [RFE, SelectFromModel])
@pytest.mark.parametrize(
    "steps, grid",
    [
        (None, {"max_depth": Integer(1, 3)}),
        ([("impute", SimpleImputer())], {"ridge__alpha": Integer(1, 3)}),
        ([("impute", "passthrough")], {"impute": Categorical([KNNImputer()])}),
        (
            [
                ("identity", FunctionTransformer(validate=True)),
                ("impute", SimpleImputer(missing_values=0)),
            ],
            {
                "identity__validate": Categorical([False]),
                "impute__missing_values": Categorical([np.nan]),
            },
        ),
    ],
    ids=["tree", "imputed", "configured_imputer", "configured_identity"],
)
def test_sklearn_selectors_preserve_missing_features_with_search(selector_type, steps, grid):
    features, target = load_diabetes(return_X_y=True)
    held_out = features[60:63, :4].copy()
    features = features[:60, :4].copy()
    features[::5, 1] = np.nan
    if steps is None:
        estimator = DecisionTreeRegressor(random_state=17)
        importance = "best_estimator_.feature_importances_"
    else:
        estimator = Pipeline([*steps, ("ridge", Ridge())])
        importance = "best_estimator_.named_steps.ridge.coef_"
    search = _small_search(GASearchCV, estimator, cv=2, param_grid=grid)
    if selector_type is RFE:
        selector = RFE(search, n_features_to_select=2, step=2, importance_getter=importance)
    else:
        selector = SelectFromModel(search, threshold="median", importance_getter=importance)
    selector.fit(features, target[: len(features)])
    held_out[0, :] = np.nan
    np.testing.assert_array_equal(selector.transform(held_out), held_out[:, selector.get_support()])


@pytest.mark.parametrize(
    "estimator, grid, importance",
    [
        (
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": Integer(1, 3)},
            "named_steps.ridge.coef_",
        ),
        (
            StackingRegressor(
                [("tree", DecisionTreeRegressor(random_state=17))], cv=2, passthrough=True
            ),
            {"final_estimator": Categorical([Ridge()])},
            "named_estimators_.tree.feature_importances_",
        ),
    ],
    ids=["scaler", "stack_passthrough"],
)
def test_outer_selector_rejects_nan_when_it_reaches_a_strict_estimator(estimator, grid, importance):
    features, target = load_diabetes(return_X_y=True)
    search = _small_search(GASearchCV, estimator, cv=2, param_grid=grid)
    selector = SelectFromModel(search, importance_getter="best_estimator_." + importance)
    selector.fit(features[:60], target[:60])
    held_out = features[60:63].copy()
    held_out[0, :] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        selector.transform(held_out)


@pytest.mark.parametrize(
    "original, candidate",
    [("absolute_error", "squared_error"), ("squared_error", "absolute_error")],
)
def test_outer_selector_observes_configured_tree_missing_value_support(original, candidate):
    features, target = load_diabetes(return_X_y=True)
    held_out = features[60:63].copy()
    held_out[0, :] = np.nan
    tree = DecisionTreeRegressor(criterion=original, max_depth=2, random_state=17)
    search = _small_search(
        GASearchCV, tree, cv=2, param_grid={"criterion": Categorical([candidate])}
    )
    selector = SelectFromModel(search, importance_getter="best_estimator_.feature_importances_")
    selector.fit(features[:60], target[:60])
    native = clone(tree).set_params(criterion=candidate).fit(features[:60], target[:60])
    try:
        native.predict(held_out)
    except ValueError as exc:
        assert "NaN" in str(exc)
        with pytest.raises(ValueError, match="NaN"):
            selector.transform(held_out)
    else:
        np.testing.assert_array_equal(
            selector.transform(held_out), held_out[:, selector.get_support()]
        )


try:
    from sklearn.callback import FitCallback
except ImportError:  # scikit-learn < 1.9 has no callbacks; their tests skip.
    FitCallback = object
try:
    from sklearn.callback import AutoPropagatedCallbackMixin
except ImportError:  # scikit-learn < 1.10 propagates callbacks with max_propagation_depth.

    class AutoPropagatedCallbackMixin:
        pass


# scikit-learn 1.9 passes `metadata` to the hooks. From 1.10 each hook receives
# only the metadata it accepts, as keyword arguments.
_HOOKS_TAKE_METADATA = (
    FitCallback is not object
    and "metadata" in inspect.signature(FitCallback.on_fit_task_begin).parameters
)


class _FitEvents(FitCallback):
    def __init__(self):
        self.events = []

    def setup(self, estimator, context):
        self.events.append(("setup", context.task_name))

    def teardown(self, estimator, context):
        self.events.append(("teardown", context.task_name))

    if _HOOKS_TAKE_METADATA:

        def on_fit_task_begin(self, estimator, context, *, X, y, metadata):
            self.events.append(("begin", context.task_name, X, y, metadata))

    else:

        def on_fit_task_begin(self, estimator, context, *, X, y, sample_weight=None):
            metadata = None if sample_weight is None else {"sample_weight": sample_weight}
            self.events.append(("begin", context.task_name, X, y, metadata))

        def _accept_sample_weight(self, hook_name):
            # Without metadata routing, scikit-learn forwards weights to hooks that accept them.
            return hook_name == "on_fit_task_begin"

    def on_fit_task_end(self, estimator, context, *, X):
        if context.task_name == "refit-with-best-params" and hasattr(estimator, "predict"):
            self.refit_predictions = estimator.predict(X)
        self.events.append(("end", context.task_name))


class _PropagatedFitEvents(AutoPropagatedCallbackMixin, _FitEvents):
    def __init__(self, max_propagation_depth):
        super().__init__()
        self.max_propagation_depth = max_propagation_depth


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("refit", [False, True])
def test_sklearn_fit_callbacks_receive_search_and_refit(search_type, refit):
    pytest.importorskip("sklearn.callback")
    params = {"param_grid": {"max_depth": Categorical([1, 2])}} if search_type is GASearchCV else {}
    estimator = DecisionTreeClassifier(random_state=17)
    search = _small_search(search_type, estimator, cv=2, refit=refit, **params)
    features, labels = X[:64], y[:64]
    weights = np.linspace(1, 2, len(labels))
    observer = _FitEvents()
    fitted = clone(search.set_callbacks(observer)).fit(features, labels, sample_weight=weights)
    events = [event[:2] for event in observer.events]
    expected = [("setup", "fit"), ("begin", "fit"), ("begin", "search"), ("end", "search")]
    if refit:
        expected.extend([("begin", "refit-with-best-params"), ("end", "refit-with-best-params")])
    assert events == expected + [("end", "fit"), ("teardown", "fit")]
    for event in observer.events:
        if event[0] == "begin":
            np.testing.assert_array_equal(event[2], features)
            np.testing.assert_array_equal(event[3], labels)
            np.testing.assert_array_equal(event[4]["sample_weight"], weights)
    if refit:
        np.testing.assert_array_equal(observer.refit_predictions, fitted.predict(features))


@pytest.mark.skipif(
    FitCallback is object or _HOOKS_TAKE_METADATA,
    reason="callbacks are a metadata routing child from scikit-learn 1.10",
)
@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("request_weights", [None, False, True])
def test_routed_sklearn_callbacks_receive_only_requested_weights(search_type, request_weights):
    from sklearn import config_context
    from sklearn.exceptions import UnsetMetadataPassedError

    params = {"param_grid": {"max_depth": Categorical([1, 2])}} if search_type is GASearchCV else {}
    weights = np.linspace(1, 2, 64)
    observer = _FitEvents()
    tasks = ["fit", "search", "refit-with-best-params"]
    with config_context(enable_metadata_routing=True):
        estimator = DecisionTreeClassifier(random_state=17).set_fit_request(sample_weight=True)
        search = _small_search(search_type, estimator, cv=2, **params).set_callbacks(observer)
        if request_weights is None:
            # As in scikit-learn's estimators, an unset callback request is an error.
            with pytest.raises(UnsetMetadataPassedError, match="_FitEvents.on_fit_task_begin"):
                search.fit(X[:64], y[:64], sample_weight=weights)
            tasks = []
        else:
            # Only the begin hook accepts weights; the end hook must not receive them.
            observer.set_on_fit_task_begin_request(sample_weight=request_weights)
            search.fit(X[:64], y[:64], sample_weight=weights)
    begins = [event for event in observer.events if event[0] == "begin"]
    assert [event[1] for event in begins] == tasks
    assert observer.events[-1] == ("teardown", "fit")
    for event in begins:
        if request_weights:
            np.testing.assert_array_equal(event[4]["sample_weight"], weights)
        else:
            assert event[4] is None


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_pipeline_propagates_native_fit_callbacks_through_the_winner(search_type):
    pytest.importorskip("sklearn.callback")
    from sklearn.decomposition import PCA

    observer = _PropagatedFitEvents(max_propagation_depth=2)
    estimator = make_pipeline(StandardScaler(), PCA())
    options = (
        {"param_grid": {"pca__n_components": Integer(1, 2)}}
        if search_type is GASearchCV
        else {"max_features": 2}
    )
    search = _small_search(search_type, estimator, cv=2, **options)
    pipeline = make_pipeline(search).set_callbacks(observer)
    features = np.random.default_rng(17).normal(size=(64, 8))
    transformed = pipeline.fit_transform(features)
    np.testing.assert_allclose(transformed, search.transform(features), atol=1e-10)
    selected = features if search_type is GASearchCV else features[:, search.get_support()]
    training_data = [
        event[2]
        for event in observer.events
        if event[:2] == ("begin", "fit-transform-standardscaler")
    ]
    assert len(training_data) == 1
    np.testing.assert_array_equal(training_data[0], selected)
    assert [event[0] for event in observer.events].count("setup") == 1
    assert [event[0] for event in observer.events].count("teardown") == 1


def test_fit_transform_refit_callback_receives_training_only_weights():
    pytest.importorskip("sklearn.callback")
    from sklearn import config_context
    from sklearn.base import BaseEstimator

    class WeightedRows(BaseEstimator):
        def __init__(self, scale=1):
            self.scale = scale

        def fit(self, X, y=None):
            return self

        def transform(self, X, sample_weight=None):
            values = X * self.scale
            return values if sample_weight is None else values * sample_weight[:, None]

    rows = np.arange(24.0).reshape(-1, 2)
    weights = np.arange(len(rows)) + 1
    observer = _FitEvents()
    with config_context(enable_metadata_routing=True):
        if not _HOOKS_TAKE_METADATA:
            observer.set_on_fit_task_begin_request(sample_weight=True)
        estimator = WeightedRows().set_transform_request(sample_weight=True)
        search = _small_search(
            GASearchCV,
            estimator,
            cv=2,
            param_grid={"scale": Categorical([1])},
            scoring=lambda model, X: model.transform(X).mean(),
        ).set_callbacks(observer)
        np.testing.assert_allclose(
            search.fit_transform(rows, sample_weight=weights), rows * weights[:, None]
        )
    phases = {event[1]: event[4] for event in observer.events if event[0] == "begin"}
    assert phases["search"] is None
    np.testing.assert_array_equal(phases["refit-with-best-params"]["sample_weight"], weights)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_winner_local_sklearn_callback_can_run_without_a_search_observer(search_type):
    pytest.importorskip("sklearn.callback")
    observer = _PropagatedFitEvents(max_propagation_depth=0)
    estimator = make_pipeline(DecisionTreeClassifier(random_state=17)).set_callbacks(observer)
    params = (
        {"param_grid": {"decisiontreeclassifier__max_depth": Categorical([1, 2])}}
        if search_type is GASearchCV
        else {}
    )
    search = _small_search(search_type, estimator, cv=2, **params)
    make_pipeline(search).fit(X[:64], y[:64])
    observed = [event[2] for event in observer.events if event[:2] == ("begin", "fit")]
    assert any(len(data) == 32 for data in observed)
    assert len(observed[-1]) == 64


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_sklearn_scoring_monitor_records_the_refitted_training_score(search_type):
    ScoringMonitor = pytest.importorskip("sklearn.callback").ScoringMonitor
    # scikit-learn 1.10 renamed `scoring` to `scoring_train` and the log `data` to `train_scores`.
    scoring, log = (
        ("scoring", "data") if _HOOKS_TAKE_METADATA else ("scoring_train", "train_scores")
    )
    monitor = ScoringMonitor(**{scoring: "accuracy"})
    params = {"param_grid": {"max_depth": Categorical([1, 2])}} if search_type is GASearchCV else {}
    search = _small_search(search_type, DecisionTreeClassifier(random_state=17), cv=2, **params)
    features, labels = X[:64], y[:64]
    weights = np.linspace(1, 2, len(labels))
    search.set_callbacks(monitor).fit(features, labels, sample_weight=weights)
    expected = accuracy_score(labels, search.predict(features), sample_weight=weights)
    rows = getattr(monitor.get_logs(), log)
    assert [(row["task_name"], row["accuracy"]) for row in rows] == [
        ("fit", pytest.approx(expected))
    ]


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_sklearn_fit_callbacks_tear_down_after_failure(search_type):
    pytest.importorskip("sklearn.callback")
    params = (
        {"param_grid": {"criterion": Categorical(["gini"])}} if search_type is GASearchCV else {}
    )
    invalid = DecisionTreeClassifier(max_depth=0)
    search = _small_search(search_type, invalid, cv=2, **params)
    observer = _FitEvents()
    search.set_callbacks(observer)
    with pytest.raises(ValueError, match="max_depth"):
        search.fit(X[:64], y[:64])
    assert [event[:2] for event in observer.events] == [
        ("setup", "fit"),
        ("begin", "fit"),
        ("begin", "search"),
        ("teardown", "fit"),
    ]
    observer.events.clear()
    search.set_params(estimator__max_depth=2).fit(X[:64], y[:64])
    assert observer.events[-2:] == [("end", "fit"), ("teardown", "fit")]


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_weighted_ensemble_fit_follows_the_base_estimator(search_type):
    from sklearn.datasets import make_classification
    from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.utils.validation import has_fit_parameter

    X, y = make_classification(
        n_samples=96, n_features=5, n_informative=4, n_redundant=1, random_state=21
    )
    X, y = X[:80], y[:80]
    weights = 1 + np.arange(len(y)) % 3
    weighted = DecisionTreeClassifier(max_depth=1, random_state=17)
    options = {"param_grid": {"max_depth": Categorical([1])}} if search_type is GASearchCV else {}
    search = _small_search(search_type, weighted, cv=2, ensemble_sample_weight=True, **options)
    assert not has_fit_parameter(
        clone(search).set_params(ensemble_sample_weight=False), "sample_weight"
    )
    boosted = AdaBoostClassifier(estimator=search, n_estimators=2, random_state=32)
    boosted.fit(X, y, sample_weight=weights)
    root = boosted.estimators_[0].best_estimator_.tree_.value[0, 0]
    np.testing.assert_allclose(root / root.sum(), np.bincount(y, weights=weights) / weights.sum())

    class PositionalWeightNeighbors(KNeighborsClassifier):
        def fit(self, X, y, sample_weight=None, /):
            return super().fit(X, y)

    search.set_params(estimator=PositionalWeightNeighbors())
    if search_type is GASearchCV:
        search.set_params(param_grid={"n_neighbors": Categorical([3])})
    assert not has_fit_parameter(search, "sample_weight")
    bagged = BaggingClassifier(estimator=search, n_estimators=2, max_samples=0.75, random_state=32)
    bagged.fit(X, y)
    for fitted, sampled in zip(bagged.estimators_, bagged.estimators_samples_, strict=True):
        assert fitted.best_estimator_.n_samples_fit_ == len(sampled)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_weighted_bagging_cv_only_sees_in_bag_rows(search_type):
    from sklearn.ensemble import BaggingClassifier

    ids = np.arange(48)
    X = np.tile(ids[:, None], (1, 3))
    y = ids % 2
    scored = []
    fitted_folds = []

    class WeightedTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, **params):
            fitted_folds.append((X[:, 0].copy(), np.array(sample_weight)))
            return super().fit(X, y, sample_weight=sample_weight, **params)

    def accuracy(estimator, X, y):
        scored.append(X[:, 0].copy())
        return accuracy_score(y, estimator.predict(X))

    options = {"param_grid": {"max_depth": Categorical([2])}} if search_type is GASearchCV else {}
    search = _small_search(
        search_type,
        WeightedTree(max_depth=2, random_state=17),
        cv=2,
        scoring=accuracy,
        ensemble_sample_weight=True,
        final_selection=True,
        final_selection_top_k=1,
        final_selection_cv=3,
        **options,
    )
    bag = BaggingClassifier(estimator=search, n_estimators=1, max_samples=0.75, random_state=32)
    bag.fit(X, y)
    counts = np.bincount(bag.estimators_samples_[0], minlength=len(y))
    np.testing.assert_array_equal(np.unique(np.concatenate(scored)), np.flatnonzero(counts))
    for rows, weights in fitted_folds:
        np.testing.assert_array_equal(weights, counts[rows])
        if len(rows) < len(y):
            assert np.all(weights > 0)


@pytest.mark.parametrize("fixed", ["predefined", "indices", "groups"])
def test_ensemble_weights_respect_original_folds_and_split_metadata(fixed):
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold, PredefinedSplit

    ids = np.arange(27)
    X = np.column_stack([ids, 2 * ids])
    y = ids % 2
    weights = (ids % 3).astype(float)
    active = np.flatnonzero(weights)
    sites = ids % 5

    class SiteFolds(PredefinedSplit):
        pass

    predefined = SiteFolds(ids % 3 == 1)
    if fixed == "groups":
        expected = [
            active[test] for _, test in GroupKFold(2).split(X[active], y[active], sites[active])
        ]
    else:
        expected = [test[weights[test] > 0] for _, test in predefined.split()]
    with config_context(enable_metadata_routing=True):
        if fixed == "groups":
            cv = GroupKFold(2).set_split_request(groups="sites")
        elif fixed == "predefined":
            cv = predefined
        else:
            cv = [(np.isin(ids, train), np.isin(ids, test)) for train, test in predefined.split()]
        search = _small_search(
            GASearchCV,
            DecisionTreeClassifier(random_state=17).set_fit_request(sample_weight=True),
            param_grid={"max_depth": Categorical([2])},
            cv=cv,
            ensemble_sample_weight=True,
            scoring=lambda estimator, X, y: np.sum(X[:, 0]),
        )
        search.fit(X, y, sample_weight=weights, **({"sites": sites} if fixed == "groups" else {}))
        for fold, test in enumerate(expected):
            assert (
                search.cv_results_[f"split{fold}_test_score"][search.best_index_] == ids[test].sum()
            )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_routed_bagging_weights_must_reach_the_estimator_fit(search_type):
    from sklearn import config_context
    from sklearn.ensemble import BaggingClassifier
    from sklearn.neighbors import KNeighborsClassifier

    X = np.arange(96).reshape(-1, 2)
    y = np.arange(len(X)) % 2
    with config_context(enable_metadata_routing=True):
        metric = make_scorer(accuracy_score).set_score_request(sample_weight=True)
        options = (
            {"param_grid": {"n_neighbors": Categorical([1])}} if search_type is GASearchCV else {}
        )
        search = _small_search(
            search_type,
            KNeighborsClassifier(),
            scoring=metric,
            cv=2,
            ensemble_sample_weight=True,
            **options,
        )
        with pytest.raises(ValueError, match="ensemble_sample_weight.*fit"):
            BaggingClassifier(
                estimator=search, n_estimators=1, max_samples=0.75, random_state=32
            ).fit(X, y)


def test_ensemble_weights_keep_pairwise_prediction_columns():
    from sklearn.kernel_ridge import KernelRidge

    rows = np.linspace(-1, 1, 20)
    kernel = np.exp(-((rows[:, None] - rows) ** 2))
    weights = np.arange(20) % 3
    active = np.flatnonzero(weights)

    class KernelFolds(KFold):
        def split(self, X, y=None, groups=None):
            np.testing.assert_array_equal(X, kernel[np.ix_(active, active)])
            yield from super().split(X, y, groups)

    regressor = KernelRidge(kernel="precomputed")
    search = _small_search(
        GASearchCV,
        regressor,
        cv=KernelFolds(2),
        param_grid={"alpha": Categorical([1.0])},
        ensemble_sample_weight=True,
    ).fit(kernel, rows, sample_weight=weights)
    reference = clone(regressor).fit(kernel, rows, sample_weight=weights)
    np.testing.assert_allclose(search.predict(kernel[:4]), reference.predict(kernel[:4]))


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("sparse_format", ["csr", "csc", "coo"])
def test_sparse_multilabel_targets_in_search_and_refit(search_type, sparse_format):
    from scipy.sparse import csr_matrix, issparse
    from sklearn.datasets import make_multilabel_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.multiclass import OneVsRestClassifier

    class SparseLabelClassifier(OneVsRestClassifier):
        def fit(self, X, y):
            assert issparse(y)
            assert y.format == "csr"
            return super().fit(X, y)

    def sparse_accuracy(estimator, X, y):
        assert issparse(y)
        return accuracy_score(y, estimator.predict(X))

    X, y = make_multilabel_classification(n_samples=72, n_features=5, n_classes=3, random_state=14)
    y_train = csr_matrix(y[:-12]).asformat(sparse_format)
    y_test = csr_matrix(y[-12:])
    classifier = SparseLabelClassifier(LogisticRegression(solver="liblinear", random_state=17))
    options = (
        {"param_grid": {"estimator__C": Categorical([1.0])}} if search_type is GASearchCV else {}
    )
    search = _small_search(
        search_type,
        classifier,
        cv=2,
        scoring=sparse_accuracy,
        return_train_score=True,
        final_selection=True,
        final_selection_cv=3,
        final_selection_top_k=1,
        **options,
    ).fit(X[:-12], y_train)
    inputs = X if search_type is GASearchCV else search.transform(X)
    reference = GridSearchCV(
        classifier, {}, cv=2, scoring=sparse_accuracy, return_train_score=True, error_score="raise"
    ).fit(inputs[:-12], y_train)
    for subset in ("train", "test"):
        for fold in range(2):
            key = f"split{fold}_{subset}_score"
            assert search.cv_results_[key][search.best_index_] == reference.cv_results_[key][0]
    np.testing.assert_array_equal(
        search.predict(X[-12:]).toarray(), reference.predict(inputs[-12:]).toarray()
    )
    assert search.score(X[-12:], y_test) == reference.score(inputs[-12:], y_test)
    reference.set_params(cv=3).fit(inputs[:-12], y_train)
    np.testing.assert_allclose(
        search.final_selection_results_["candidates"][0]["cv_scores"],
        [reference.cv_results_[f"split{fold}_test_score"][0] for fold in range(3)],
    )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("multimetric", [False, True])
def test_cv_results_dataframe(search_type, multimetric):
    from copy import deepcopy
    from sklearn.datasets import make_classification
    from sklearn.exceptions import NotFittedError

    samples, targets = make_classification(n_samples=48, n_features=6, random_state=0)
    options = {}
    if search_type is GASearchCV:
        options["param_grid"] = {"max_depth": Integer(1, 10), "min_samples_leaf": Integer(1, 2)}

    # Score the candidate configuration directly so ranks are deterministic,
    # have ties, and point in opposite directions for the two metrics.
    def size_score(estimator, X, y):
        size = estimator.max_depth or estimator.n_features_in_
        return float(min(size, 2))

    def inverse_size_score(estimator, X, y):
        return -size_score(estimator, X, y)

    search = search_type(
        DecisionTreeClassifier(random_state=0),
        scoring={"size": size_score, "inverse": inverse_size_score} if multimetric else size_score,
        refit="inverse" if multimetric else False,
        cv=2,
        population_size=20,
        generations=0,
        n_jobs=1,
        random_state=3,
        verbose=False,
        **options,
    )
    if not multimetric:
        with pytest.raises(NotFittedError):
            search.cv_results_dataframe()

    search.fit(samples, targets)
    before = pd.DataFrame(deepcopy(search.cv_results_))
    metric = "inverse" if multimetric else "score"
    ranks = before[f"rank_test_{metric}"]
    assert 1 < ranks.nunique() < len(ranks)
    if multimetric:
        assert not before["rank_test_size"].equals(ranks)
    assert np.isfinite(before[f"mean_test_{metric}"]).all()
    assert np.isfinite(before[f"std_test_{metric}"]).all()

    expected = before.iloc[sorted(range(len(before)), key=ranks.iloc.__getitem__)].copy()
    if search_type is GAFeatureSelectionCV:
        assert "params" not in before
        expected["params"] = [{"features": list(mask)} for mask in expected["features"]]

    pd.testing.assert_frame_equal(search.cv_results_dataframe(), expected.reset_index(drop=True))
    pd.testing.assert_frame_equal(
        search.cv_results_dataframe(preserve_index=True), expected.rename_axis("candidate_index")
    )
    columns = [
        f"std_test_{metric}",
        "n_features" if search_type is GAFeatureSelectionCV else "params",
    ]
    pd.testing.assert_frame_equal(
        search.cv_results_dataframe(columns=columns),
        expected.loc[:, columns].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        search.cv_results_dataframe(columns=("params", *columns), preserve_index=True),
        expected.loc[:, ["params", *columns]].rename_axis("candidate_index"),
    )
    pd.testing.assert_frame_equal(
        search.cv_results_dataframe(columns=f"rank_test_{metric}"),
        expected.loc[:, [f"rank_test_{metric}"]].reset_index(drop=True),
    )
    shortlist_columns = [f"mean_test_{metric}", "params"]
    for limit in (np.int64(3), len(expected) + 1):
        shortlist = search.cv_results_dataframe(
            columns=shortlist_columns, top_k=limit, preserve_index=True
        )
        pd.testing.assert_frame_equal(
            shortlist, expected.loc[:, shortlist_columns].head(limit).rename_axis("candidate_index")
        )
        shortlist.iloc[0, 0] = -999.0
    pd.testing.assert_frame_equal(
        search.cv_results_dataframe(top_k=4), expected.head(4).reset_index(drop=True)
    )
    for limit in (0, -1, True, 1.5, "3"):
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            search.cv_results_dataframe(top_k=limit)
    with pytest.raises(KeyError, match="unknown"):
        search.cv_results_dataframe(columns=["unknown"])
    pd.testing.assert_frame_equal(pd.DataFrame(search.cv_results_), before)


@pytest.mark.parametrize("top_k", [None, 64])
@pytest.mark.parametrize("stored_as_array", [False, True])
def test_cv_results_dataframe_reuses_mask_conversion_with_independent_lists(
    top_k, stored_as_array, monkeypatch
):
    from .. import _base

    first = (1, 0, 0, 0)
    second = (0, 1, 0, 0)

    def optimize(problem, evaluate, report):
        results = evaluate([first, second] * 40)
        report([handle for _, handle in results[:2]])

    search = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=17),
        cv=2,
        population_size=8,
        generations=9,
        optimizer_backend=optimize,
        random_state=17,
        use_cache=True,
        n_jobs=1,
        verbose=False,
    ).fit(X_train[:48, :4], y_train[:48])
    masks = search.cv_results_["features"]
    assert len(masks) == 80 and len({id(mask) for mask in masks}) == 2
    if stored_as_array:
        masks = search.cv_results_["features"] = np.stack(masks)

    conversions = []
    original_list = list

    def counted_list(values):
        if type(values) is np.ndarray and values.dtype == bool:
            conversions.append(id(values))
        return original_list(values)

    monkeypatch.setattr(_base, "list", counted_list, raising=False)
    result = search.cv_results_dataframe(columns="params", top_k=top_k, preserve_index=True)
    lists = [row["features"] for row in result["params"]]
    assert len(lists) == (top_k or 80)
    expected_conversions = len(lists) if stored_as_array else 2
    assert len(conversions) == len(set(conversions)) == expected_conversions
    assert len({id(values) for values in lists}) == len(lists)
    for i, values in zip(result.index, lists, strict=True):
        assert values == list(masks[i])
        assert all(type(value) is np.bool_ for value in values)
    expected = list(masks[result.index[0]])
    lists[0][0] = not lists[0][0]
    for index, values in zip(result.index[1:], lists[1:], strict=True):
        assert values == list(masks[index])
    assert list(masks[result.index[0]]) == expected


@pytest.mark.parametrize("ordered", [False, True])
def test_short_cv_list_selects_stable_rows_without_sorting_the_entire_history(monkeypatch, ordered):
    rng = np.random.default_rng(17)
    ranks = rng.integers(8, 100, size=4096)
    ranks[::19] = 4
    ranks[[133, 500, 2511]] = 1
    if ordered:
        ranks.sort()
    search = GASearchCV(DecisionTreeClassifier(), param_grid={"max_depth": Integer(1, 8)})
    search.refit_metric = "score"
    search.cv_results_ = {
        "rank_test_score": ranks,
        "params": [{"max_depth": index % 8 + 1} for index in range(len(ranks))],
    }
    expected = search.cv_results_dataframe(preserve_index=True, columns="params").head(7)
    sort = pd.Series.sort_values

    def bounded_sort(series, *args, **kwargs):
        assert len(series) < len(ranks)
        return sort(series, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "sort_values", bounded_sort)
    actual = search.cv_results_dataframe(top_k=7, preserve_index=True, columns="params")

    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("model", ["classifier", "regressor", "pipeline"])
@pytest.mark.parametrize("as_list", [False, True])
def test_fit_requires_supervised_target_before_search(search_type, model, as_list):
    samples = np.random.default_rng(0).normal(size=(24, 4))
    estimator = (
        DecisionTreeClassifier(random_state=0)
        if model == "classifier"
        else DecisionTreeRegressor(random_state=0)
    )
    prefix = ""
    if model == "pipeline":
        estimator = make_pipeline(StandardScaler(), estimator)
        prefix = "decisiontreeregressor__"
    options = {}
    if search_type is GASearchCV:
        options["param_grid"] = {
            f"{prefix}max_depth": Integer(1, 4),
            f"{prefix}min_samples_leaf": Integer(1, 3),
        }
    search = search_type(
        estimator,
        cv=2,
        population_size=2,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
        **options,
    )

    with pytest.raises(ValueError, match=rf"{type(estimator).__name__} requires y to be passed"):
        search.fit(samples.tolist() if as_list else samples)

    assert not hasattr(search, "fit_counts_")


@pytest.mark.parametrize("layout", ["final", "nested_step", "whole_pipeline"])
def test_unlabeled_search_uses_configured_pipeline_steps_in_each_fold(layout):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    features = np.random.default_rng(17).normal(size=(36, 4))
    native = make_pipeline(StandardScaler(), PCA(n_components=2))
    if layout == "nested_step":
        preprocessing = Pipeline(
            [("supervised", LinearDiscriminantAnalysis()), ("scale", StandardScaler())]
        )
        template = Pipeline([("prep", preprocessing), ("pca", PCA(n_components=2))])
        grid = {"prep__supervised": Categorical(["passthrough"])}
    else:
        template = make_pipeline(StandardScaler(), Ridge())
        grid = (
            {"ridge": Categorical([PCA(n_components=2)])}
            if layout == "final"
            else {"steps": Categorical([native.steps])}
        )
    search = _small_search(GASearchCV, template, cv=2, param_grid=grid).fit(features[:30])

    reference = cross_val_score(native, features[:30], cv=2)
    for fold, score in enumerate(reference):
        np.testing.assert_allclose(search.cv_results_[f"split{fold}_test_score"], score)
    np.testing.assert_allclose(
        search.transform(features[30:]), native.fit(features[:30]).transform(features[30:])
    )
    assert search.score(features[30:]) == pytest.approx(native.score(features[30:]))


def test_unlabeled_search_can_score_mixed_supervised_and_unsupervised_candidates():
    from sklearn.decomposition import PCA
    from sklearn.exceptions import FitFailedWarning

    features = np.random.default_rng(17).normal(size=(32, 4))
    supervised, unsupervised = Ridge(), PCA(n_components=2)
    template = Pipeline([("scale", StandardScaler()), ("model", supervised)])
    search = _small_search(
        GASearchCV,
        template,
        cv=2,
        refit=False,
        param_grid={"model": Categorical([supervised, unsupervised])},
        warm_start_configs=[{"model": supervised}, {"model": unsupervised}],
    ).set_params(error_score=np.nan)
    with pytest.warns(FitFailedWarning, match="fits failed"):
        search.fit(features)

    expected = cross_val_score(make_pipeline(StandardScaler(), unsupervised), features, cv=2).mean()
    assert isinstance(search.best_params_["model"], PCA)
    assert search.best_score_ == pytest.approx(expected)
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        if isinstance(params["model"], Ridge):
            assert np.isnan(score)
        else:
            assert score == pytest.approx(expected)


def test_search_requires_labels_when_all_configured_pipeline_steps_are_supervised():
    from sklearn.decomposition import PCA

    template = make_pipeline(StandardScaler(), PCA())
    search = _small_search(
        GASearchCV,
        template,
        cv=2,
        param_grid={"pca": Categorical([Ridge(), DecisionTreeRegressor(random_state=17)])},
    )
    with pytest.raises(ValueError, match="Pipeline requires y to be passed"):
        search.fit(np.ones((20, 4)))
    assert not hasattr(search, "fit_counts_")


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("layout", ["array", "list", "dataframe"])
def test_fit_accepts_estimator_with_optional_target(search_type, layout):
    class OptionalTargetTree(DecisionTreeRegressor):
        def _more_tags(self):
            return {**super()._more_tags(), "requires_y": False}

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.target_tags.required = False
            return tags

        def fit(self, X):
            return super().fit(X, np.zeros(len(X)))

    def score(estimator, X):
        return estimator.predict(X).mean()

    samples = np.random.default_rng(0).normal(size=(24, 4))
    if layout == "list":
        samples = samples.tolist()
    elif layout == "dataframe":
        samples = pd.DataFrame(samples, columns=["a", "b", "c", "d"])
    options = {}
    if search_type is GASearchCV:
        options["param_grid"] = {"max_depth": Integer(1, 4), "min_samples_leaf": Integer(1, 3)}
    search = search_type(
        OptionalTargetTree(random_state=0),
        scoring=score,
        cv=2,
        population_size=2,
        generations=0,
        final_selection=True,
        final_selection_cv=3,
        final_selection_top_k=1,
        verbose=False,
        n_jobs=1,
        random_state=0,
        **options,
    ).fit(samples)

    assert search.fit_counts_["search_cv_calls"] > 0
    assert search.fit_counts_["finalist_cv_calls"] == 1
    assert search.y_ is None
    assert search.best_score_ == 0.0
    assert search.score(samples) == 0.0


def test_outlier_search_accepts_list_without_target():
    samples = np.random.default_rng(0).normal(size=(30, 4)).tolist()
    search = GASearchCV(
        IsolationForest(n_estimators=5, random_state=0, n_jobs=1),
        param_grid={
            "contamination": Categorical(["auto", 0.1]),
            "max_samples": Categorical([0.5, 1.0]),
        },
        cv=2,
        population_size=2,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
    )

    search.fit(samples)

    assert search.best_estimator_.n_features_in_ == 4


@pytest.mark.parametrize("population_initializer", ["smart", "random"])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("final_selection", [False, True])
def test_dictionary_class_weight_categories(population_initializer, use_cache, final_selection):
    from sklearn.datasets import load_breast_cancer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV

    samples, targets = load_breast_cancer(return_X_y=True)
    samples, targets = samples[::5], targets[::5]
    weights = [None, {0: 1.0, 1: 3.0}, {0: 3.0, 1: 1.0}]
    model = RandomForestClassifier(n_estimators=3, random_state=0)
    control = GridSearchCV(model, {"class_weight": weights, "max_depth": [1, 2]}, cv=2)
    control.fit(samples, targets)
    search = GASearchCV(
        model,
        param_grid={"class_weight": Categorical(weights), "max_depth": Integer(1, 2)},
        warm_start_configs=[{"class_weight": weight, "max_depth": 1} for weight in weights],
        population_initializer=population_initializer,
        use_cache=use_cache,
        final_selection=final_selection,
        final_selection_top_k=2,
        population_size=6,
        generations=1,
        cv=2,
        n_jobs=1,
        verbose=False,
        random_state=0,
    )

    search.fit(samples, targets)

    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        index = control.cv_results_["params"].index(params)
        assert score == pytest.approx(control.cv_results_["mean_test_score"][index])
    assert search.best_estimator_.class_weight == search.best_params_["class_weight"]
    assert search.predict(samples).shape == targets.shape
    assert weights == [None, {0: 1.0, 1: 3.0}, {0: 3.0, 1: 1.0}]
    if final_selection:
        assert len(search.final_selection_results_["candidates"]) == 2


def _parameter_grid_mean_scores(model, param_grid, X, y):
    # GridSearchCV in scikit-learn 1.5 can error when formatting dictionary
    # parameters as result columns. Score each candidate independently instead.
    return [
        (
            params,
            np.mean(
                cross_val_score(clone(model).set_params(**params), X, y, cv=2, error_score="raise")
            ),
        )
        for params in ParameterGrid(param_grid)
    ]


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize(
    "callback_location", ["sibling", "dictionary", "set", "frozenset", "array"]
)
def test_dictionary_categories_preserve_local_callbacks(use_cache, callback_location):
    from sklearn.datasets import load_iris
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    samples, targets = load_iris(return_X_y=True)
    callback = lambda values: values + 0.1

    def transform(values, offset=None):
        if offset is not None:
            for operation in [offset] if callable(offset) else offset:
                values = operation(values)
        return values

    if callback_location != "sibling":
        offset = callback
        if callback_location == "set":
            offset = {callback}
        elif callback_location == "frozenset":
            offset = frozenset([callback])
        elif callback_location == "array":
            offset = np.array([callback], dtype=object)
        kwargs = [None, {"offset": offset}]
    else:
        transform = lambda values, shift=0: values + shift
        kwargs = [None, {"shift": 0.1}]
    model = Pipeline(
        [("transform", FunctionTransformer()), ("model", DecisionTreeClassifier(random_state=0))]
    )
    control = _parameter_grid_mean_scores(
        model,
        {"transform__func": [transform], "transform__kw_args": kwargs, "model__max_depth": [1, 2]},
        samples,
        targets,
    )
    search = GASearchCV(
        model,
        param_grid={
            "transform__func": Categorical([transform]),
            "transform__kw_args": Categorical(kwargs),
            "model__max_depth": Integer(1, 2),
        },
        warm_start_configs=[
            {"transform__func": transform, "transform__kw_args": option, "model__max_depth": depth}
            for option in kwargs
            for depth in [1, 2]
        ],
        use_cache=use_cache,
        final_selection=True,
        population_size=4,
        generations=1,
        cv=2,
        n_jobs=1,
        verbose=False,
        random_state=0,
    ).fit(samples, targets)

    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        expected_score = next(
            expected_score
            for expected, expected_score in control
            if expected["model__max_depth"] == params["model__max_depth"]
            and (expected["transform__kw_args"] is None) == (params["transform__kw_args"] is None)
        )
        assert score == pytest.approx(expected_score)
    assert search.best_estimator_["transform"].func is transform
    assert search.predict(samples).shape == targets.shape


@pytest.mark.parametrize("population_initializer", ["smart", "random"])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize(
    "optimizer_controls", ["disabled", "local_search", "fitness_sharing", "both"]
)
def test_dictionary_array_categories(population_initializer, use_cache, optimizer_controls):
    from copy import deepcopy
    from sklearn.datasets import load_iris
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    samples, targets = load_iris(return_X_y=True)
    transform = lambda values, columns: values[:, np.atleast_1d(columns)]

    def columns_key(option):
        value = option["columns"]
        return type(value), getattr(value, "dtype", None), tuple(np.atleast_1d(value))

    kwargs = [
        {"columns": np.array([0, 1], dtype=np.int64)},
        {"columns": np.array([2, 3], dtype=np.int64)},
        {"columns": np.array([2, 3], dtype=np.int32)},
        {"columns": 2},
    ]
    model = Pipeline(
        [
            ("transform", FunctionTransformer(transform)),
            ("model", DecisionTreeClassifier(random_state=0)),
        ]
    )
    control = _parameter_grid_mean_scores(
        model, {"transform__kw_args": kwargs, "model__max_depth": [1, 2]}, samples, targets
    )
    # Different array contents choose different features and produce distinct fitness.
    grid_scores = {
        columns_key(params["transform__kw_args"]): score
        for params, score in control
        if params["model__max_depth"] == 2
    }
    assert grid_scores[columns_key(kwargs[0])] != grid_scores[columns_key(kwargs[1])]
    search = GASearchCV(
        model,
        param_grid={"transform__kw_args": Categorical(kwargs), "model__max_depth": Integer(1, 2)},
        warm_start_configs=[
            {"transform__kw_args": deepcopy(option), "model__max_depth": 1} for option in kwargs
        ],
        population_initializer=population_initializer,
        use_cache=use_cache,
        local_search=optimizer_controls in ("local_search", "both"),
        local_search_top_k=1,
        local_search_steps=1,
        fitness_sharing=optimizer_controls in ("fitness_sharing", "both"),
        final_selection=True,
        population_size=4,
        generations=2,
        cv=2,
        n_jobs=1,
        verbose=False,
        random_state=0,
    ).fit(samples, targets)

    # Check the seeded population before later mutation/final selection can restore lost choices.
    assert {
        columns_key(params["transform__kw_args"])
        for params in search.cv_results_["params"][: len(kwargs)]
    } == {columns_key(option) for option in kwargs}
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        expected_score = next(
            expected_score
            for expected, expected_score in control
            if expected["model__max_depth"] == params["model__max_depth"]
            and columns_key(expected["transform__kw_args"])
            == columns_key(params["transform__kw_args"])
        )
        assert score == pytest.approx(expected_score)
    assert search.predict(samples).shape == targets.shape


@pytest.mark.parametrize("population_initializer", ["smart", "random"])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("category_kind", ["plain", "mixed"])
def test_dictionary_category_order(population_initializer, use_cache, category_kind):
    from collections import OrderedDict
    from copy import deepcopy
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    def transform(values, **operations):
        for operation, value in operations.items():
            values = values + value if operation == "shift" else values**value
        return values

    samples, targets = load_diabetes(return_X_y=True)
    samples, targets = samples[:60], targets[:60]
    kwargs = [{"shift": 1.0, "power": 2}, {"power": 2, "shift": 1.0}]
    if category_kind == "mixed":
        kwargs = [kwargs[0], OrderedDict(kwargs[0]), OrderedDict(kwargs[1])]
    model = Pipeline([("transform", FunctionTransformer(transform)), ("model", Ridge())])
    control = _parameter_grid_mean_scores(
        model, {"transform__kw_args": kwargs, "model__alpha": [1, 2]}, samples, targets
    )
    grid_scores = {
        (tuple(params["transform__kw_args"].items()), params["model__alpha"]): score
        for params, score in control
    }
    assert grid_scores[(tuple(kwargs[0].items()), 1)] != grid_scores[(tuple(kwargs[-1].items()), 1)]
    search = GASearchCV(
        model,
        param_grid={"transform__kw_args": Categorical(kwargs), "model__alpha": Integer(1, 2)},
        warm_start_configs=[
            {"transform__kw_args": deepcopy(option), "model__alpha": alpha}
            for option in kwargs
            for alpha in [1, 2]
        ],
        population_initializer=population_initializer,
        use_cache=use_cache,
        final_selection=True,
        final_selection_top_k=len(kwargs) * 2,
        population_size=len(kwargs) * 2,
        generations=2,
        cv=2,
        n_jobs=1,
        verbose=False,
        random_state=0,
    ).fit(samples, targets)

    assert {
        (
            type(params["transform__kw_args"]),
            tuple(params["transform__kw_args"].items()),
            params["model__alpha"],
        )
        for params in search.cv_results_["params"][: len(kwargs) * 2]
    } == {(type(option), tuple(option.items()), alpha) for option in kwargs for alpha in [1, 2]}
    assert len(search.final_selection_results_["candidates"]) == len(kwargs) * 2
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        matches = [
            expected_score
            for expected, expected_score in control
            if expected["model__alpha"] == params["model__alpha"]
            and type(expected["transform__kw_args"]) is type(params["transform__kw_args"])
            and tuple(expected["transform__kw_args"].items())
            == tuple(params["transform__kw_args"].items())
        ]
        assert len(matches) == 1
        assert score == pytest.approx(matches[0])


def test_default_n_jobs_is_none():
    estimator = GASearchCV(
        SGDClassifier(loss="modified_huber", fit_intercept=True),
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
        },
        generations=1,
        population_size=2,
        verbose=False,
    )

    assert estimator.n_jobs is None
    assert estimator.get_params()["n_jobs"] is None
    assert estimator.parallel_backend == "auto"
    assert estimator.get_params()["parallel_backend"] == "auto"
    assert estimator.population_initializer == "smart"
    assert estimator.get_params()["population_initializer"] == "smart"


def test_search_default_omits_train_cv_scores():
    scored_rows = []

    def score(model, X, y):
        scored_rows.append(len(X))
        return model.score(X, y)

    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "max_depth": Integer(2, 5),
            "criterion": Categorical(["gini", "entropy"]),
        },
        cv=3,
        population_size=2,
        generations=0,
        scoring=score,
        verbose=False,
        n_jobs=1,
        random_state=0,
    )

    search.fit(X_train[:90], y_train[:90])

    assert search.return_train_score is False
    assert "mean_train_score" not in search.cv_results_
    assert scored_rows and set(scored_rows) == {30}


@pytest.mark.parametrize("slots", [4, 10])
def test_uniform_categorical_priors_match_uniform_initialization(slots):
    choices = list(range(2, 18, 2))
    dimensions = [
        Categorical(choices),
        Categorical(choices, priors=[0.125] * 8),
        Categorical(list(range(1, 17)), priors=[0, 0.125] * 8),
    ]
    candidates = []
    for dimension in dimensions:
        search = GASearchCV(
            DecisionTreeClassifier(random_state=0),
            param_grid={"min_samples_leaf": dimension, "ccp_alpha": Continuous(0.001, 0.01)},
            cv=2,
            population_size=slots,
            generations=0,
            random_state=42,
            n_jobs=1,
            verbose=False,
        ).fit(X_train[:40], y_train[:40])
        candidates.append(search.cv_results_["params"])
    assert candidates[0] == candidates[1] == candidates[2]


def test_smart_initialization_stratifies_nearly_equal_categorical_priors():
    delta = 2**-24
    priors = [0.125 + delta, 0.125 - delta] + [0.125] * 6
    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "min_samples_leaf": Categorical(list(range(2, 10)), priors=priors),
            "ccp_alpha": Continuous(0.001, 0.01),
        },
        cv=2,
        population_size=4,
        generations=0,
        random_state=42,
        n_jobs=1,
        verbose=False,
    ).fit(X_train[:40], y_train[:40])
    # Each adjacent pair accounts for exactly one quarter of the total weight.
    assert {(p["min_samples_leaf"] - 2) // 2 for p in search.cv_results_["params"]} == set(range(4))


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize("criteria", ["max", "min"])
def test_differential_evolution_search_improves_with_bounded_evaluations(kind, criteria):
    sign = 1 if criteria == "max" else -1
    X_small = np.tile(np.arange(1, 9, dtype=float), (40, 1))
    y_small = np.tile([0, 1], 20)

    def score(model, X, y):
        if kind == "features":
            return sign * float(X[0].sum())
        loss = (np.log10(model.ccp_alpha) + 2.3) ** 2 + (model.max_depth - 6) ** 2
        return -sign * loss

    common = dict(
        algorithm="eaDifferentialEvolution",
        population_size=8,
        generations=8,
        random_state=12,
        verbose=False,
        cv=2,
        scoring=score,
        criteria=criteria,
        n_jobs=1,
        diversity_control=False,
    )
    if kind == "parameters":
        search = GASearchCV(
            DecisionTreeClassifier(random_state=12),
            param_grid={
                "ccp_alpha": Continuous(1e-4, 1e-1, distribution="log-uniform"),
                "max_depth": Integer(1, 10),
                "criterion": Categorical(["gini", "entropy"]),
            },
            **common,
        )
    else:
        search = genetic_search.GAFeatureSelectionCV(
            DecisionTreeClassifier(random_state=12), max_features=4, **common
        )
    search.fit(X_small, y_small)
    best = np.array(search.history["fitness_best"]) * sign
    assert best[-1] > best[0]
    assert np.all(np.diff(best) >= 0)
    assert search.fit_stats_["cross_validate_calls"] <= 8 * 9
    assert search.fit_stats_["evaluated_candidates"] == 8 * 9
    assert search.predict(X_small).shape == y_small.shape
    if kind == "features":
        assert 1 <= search.support_.sum() <= 4
    else:
        assert 1 <= search.best_params_["max_depth"] <= 10
        assert 1e-4 <= search.best_params_["ccp_alpha"] <= 1e-1


@pytest.mark.parametrize("kind", ["parameters", "features"])
def test_differential_evolution_rejects_small_population_before_evaluation(kind):
    def unexpected_score(*args):
        pytest.fail("Invalid population must be rejected before model evaluation")

    common = dict(
        population_size=3,
        generations=1,
        algorithm="eaDifferentialEvolution",
        scoring=unexpected_score,
        verbose=False,
        cv=2,
    )
    model = DecisionTreeClassifier()
    search = (
        GASearchCV(model, param_grid={"max_depth": Integer(1, 4)}, **common)
        if kind == "parameters"
        else genetic_search.GAFeatureSelectionCV(model, **common)
    )
    with pytest.raises(ValueError, match="population_size >= 4"):
        search.fit(X_train[:40], y_train[:40])


@pytest.mark.parametrize("fixed_position", [None, "first", "last"])
def test_local_search_preserves_adjacent_large_integer_candidates(fixed_position):
    from sklearn.dummy import DummyClassifier

    lower = 2**53
    majority = lower + 1
    labels = np.array([majority, majority, lower] * 8, dtype=np.int64)
    grid = {"constant": Integer(lower, majority)}
    fixed = {"strategy": Categorical(["constant"])}
    if fixed_position is not None:
        grid = fixed | grid if fixed_position == "first" else grid | fixed
    search = GASearchCV(
        DummyClassifier(strategy="constant"),
        param_grid=grid,
        warm_start_configs=[{"constant": np.int64(majority)}] * 2,
        population_initializer="random",
        population_size=2,
        generations=0,
        local_search=True,
        local_search_steps=1,
        random_state=2,
        scoring="accuracy",
        cv=2,
        n_jobs=1,
        verbose=False,
    ).fit(np.arange(len(labels)).reshape(-1, 1), labels)

    assert [p["constant"] for p in search.cv_results_["params"]] == [majority, majority, lower]
    assert search.fit_stats_["cross_validate_calls"] == 2
    assert search.best_params_ == (
        {"strategy": "constant", "constant": majority}
        if fixed_position is not None
        else {"constant": majority}
    )
    assert search.best_score_ == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "lower, upper, incumbent, allowed",
    [(1, 999_999, 9, range(2, 38)), (2**53, 2**53 + 1, 2**53 + 1, (2**53,))],
    ids=["log-radius", "minimum-integer-step"],
)
def test_local_search_refines_log_uniform_integers(lower, upper, incumbent, allowed):
    from sklearn.dummy import DummyClassifier

    model = GASearchCV(
        DummyClassifier(),
        param_grid={"constant": Integer(lower, upper, distribution="log-uniform")},
        warm_start_configs=[{"constant": incumbent}] * 2,
        population_initializer="random",
        population_size=2,
        generations=0,
        local_search=True,
        local_search_steps=1,
        local_search_radius=0.1,
        random_state=2,
        scoring="accuracy",
        cv=2,
        n_jobs=1,
        verbose=False,
    ).fit(X_train[:40], y_train[:40])

    first, second, refined = [row["constant"] for row in model.cv_results_["params"]]
    assert first == second == incumbent
    assert refined in allowed and refined != incumbent


def test_deap_crosses_log_uniform_integers_beyond_float_range():
    from sklearn.dummy import DummyClassifier

    lower, count = 10**400 + 1, 4096
    upper = lower + count - 1
    starts = [lower + offset for offset in (0, 1, 7, 63, 1023, count - 1)]
    model = GASearchCV(
        DummyClassifier(),
        param_grid={"constant": Integer(lower, upper, distribution="log-uniform")},
        warm_start_configs=[{"constant": value} for value in starts],
        population_size=len(starts),
        generations=1,
        crossover_probability=1.0,
        mutation_probability=0.0,
        use_cache=False,
        random_state=4,
        cv=2,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    ).fit(X_train[:40], y_train[:40])

    proposals = [row["constant"] for row in model.cv_results_["params"]]
    assert proposals[: len(starts)] == starts
    children = proposals[len(starts) :]
    assert len(children) == 2 * len(starts)
    assert all(type(value) is int and lower <= value <= upper for value in children)
    assert set(children) - set(starts)


def test_local_search_changes_category_between_fixed_numeric_bounds():
    search = GASearchCV(
        DecisionTreeClassifier(random_state=1),
        param_grid={
            "max_depth": Integer(3, 3),
            "criterion": Categorical(["gini", "entropy"]),
            "ccp_alpha": Continuous(0.1, 0.1),
        },
        warm_start_configs=[{"criterion": "gini"}] * 2,
        population_initializer="random",
        population_size=2,
        generations=0,
        local_search=True,
        local_search_steps=8,
        random_state=1,
        scoring=lambda model, X, y: float(model.criterion == "gini"),
        cv=2,
        n_jobs=1,
        verbose=False,
    ).fit(X_train[:40], y_train[:40])
    criteria = [p["criterion"] for p in search.cv_results_["params"]]
    assert criteria == ["gini"] * 2 + ["entropy"] * 8


def test_fixed_log_dimension_preserves_distinct_smart_candidates():
    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "criterion": Categorical(["gini", "entropy"], priors=[0.75, 0.25]),
            "ccp_alpha": Continuous(0.01, 0.01, distribution="log-uniform"),
        },
        warm_start_configs=[{"criterion": "gini", "ccp_alpha": 0.01}],
        population_size=2,
        generations=0,
        random_state=2,
        cv=2,
        n_jobs=1,
        verbose=False,
    ).fit(X_train[:40], y_train[:40])
    assert {(p["criterion"], p["ccp_alpha"]) for p in search.cv_results_["params"]} == {
        ("gini", 0.01),
        ("entropy", 0.01),
    }
    assert search.search_space_exhausted_


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize(
    "algorithm", ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda", "eaDifferentialEvolution"]
)
@pytest.mark.parametrize(
    "refit, final_selection, proposals",
    [(False, False, 1), (False, True, 1), (True, False, 5), (True, True, 5)],
)
def test_local_refinement_reports_finite_coverage(
    kind, algorithm, refit, final_selection, proposals, monkeypatch
):
    from .. import algorithms

    def next_neighbor(estimator, parent, cls):
        if kind == "parameters":
            return cls([5, "gini"])
        masks = [tuple(row) for row in np.eye(5, dtype=int)]
        return cls(next((row for row in masks if row not in estimator.fitness_cache), masks[0]))

    monkeypatch.setattr(algorithms, "local_neighbor", next_neighbor)
    model = DecisionTreeClassifier(random_state=17)
    common = dict(
        population_size=4,
        generations=0,
        cv=2,
        scoring="accuracy",
        n_jobs=1,
        random_state=17,
        verbose=False,
        algorithm=algorithm,
        use_cache=True,
        local_search=True,
        local_search_steps=5,
        refit=refit,
        final_selection=final_selection,
        error_score="raise",
    )
    search = (
        GASearchCV(
            model,
            param_grid={"max_depth": Integer(1, 5), "criterion": Categorical(["gini"])},
            warm_start_configs=[{"max_depth": depth, "criterion": "gini"} for depth in range(1, 5)],
            **common,
        )
        if kind == "parameters"
        else genetic_search.GAFeatureSelectionCV(model, max_features=1, **common)
    )
    X = np.tile(np.arange(5), (40, 1)).astype(float)
    y = np.tile([0, 1], 20)
    search.fit(X, y)
    assert search.search_space_exhausted_
    assert search.fit_counts_["search_cv_calls"] == 5
    assert search.fit_stats_["local_refinement_candidates"] == proposals
    assert search.history["local_refinements"][-1] == proposals


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize(
    "algorithm", ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda", "eaDifferentialEvolution"]
)
@pytest.mark.parametrize("use_cache", [True, False])
def test_search_stops_after_evaluating_entire_finite_space(kind, algorithm, use_cache):
    from ..callbacks.base import BaseCallback

    class Lifecycle(BaseCallback):
        def __init__(self):
            self.events = []

        def on_start(self, estimator=None):
            self.events.append("start")

        def on_end(self, logbook=None, estimator=None):
            self.events.append("end")

    def score(model, X, y):
        return (
            model.max_depth + (model.criterion == "entropy")
            if kind == "parameters"
            else float(X[0].sum())
        )

    common = dict(
        population_size=12,
        use_cache=use_cache,
        generations=4,
        algorithm=algorithm,
        random_state=17,
        scoring=score,
        cv=2,
        n_jobs=1,
        verbose=False,
    )
    model = DecisionTreeClassifier(random_state=17)
    search = (
        GASearchCV(
            model,
            param_grid={
                "max_depth": Integer(1, 2),
                "criterion": Categorical(["gini", "entropy", "entropy"]),
                "ccp_alpha": Continuous(0, 0),
                "min_impurity_decrease": Continuous(0.01, 0.01, distribution="log-uniform"),
            },
            **common,
        )
        if kind == "parameters"
        else genetic_search.GAFeatureSelectionCV(model, max_features=1, **common)
    )
    X_small = np.tile([1.0, 2.0], (40, 1))
    y_small = np.tile([0, 1], 20)
    callback = Lifecycle()
    search.fit(X_small, y_small, callbacks=[callback])
    assert len(search.history["gen"]) == (1 if use_cache else 5)
    cv_calls = search.history["cross_validate_calls"]
    assert cv_calls == sorted(cv_calls)
    assert cv_calls[-1] == search.fit_stats_["cross_validate_calls"]
    assert search.search_space_exhausted_ is use_cache
    space_size = 4 if kind == "parameters" else 2
    assert cv_calls[0] == (space_size if use_cache else 12)
    if use_cache:
        assert search.fit_stats_["cross_validate_calls"] == space_size
    else:
        assert search.fit_stats_["cross_validate_calls"] > space_size
    assert search.history["fitness_best"][-1] == (3 if kind == "parameters" else 2)
    assert callback.events == ["start", "end"]
    assert search.predict(X_small).shape == y_small.shape


def test_gasearch_accepts_grouped_config_objects():
    evolution_config = EvolutionConfig(
        population_size=4,
        generations=2,
        tournament_size=2,
        algorithm="eaMuPlusLambda",
    )
    population_config = PopulationConfig(
        initializer="smart",
        warm_start_configs=[{"max_depth": 2, "criterion": "entropy"}],
    )
    runtime_config = RuntimeConfig(
        n_jobs=1,
        parallel_backend="auto",
        verbose=False,
        use_cache=True,
    )
    optimization_config = OptimizationConfig(
        diversity_control=True,
        adaptive_selection=True,
        offspring_diversity_retries=2,
        final_selection=True,
        final_selection_top_k=2,
    )

    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        param_grid={
            "max_depth": Integer(1, 4),
            "criterion": Categorical(["gini", "entropy"]),
        },
        evolution_config=evolution_config,
        population_config=population_config,
        runtime_config=runtime_config,
        optimization_config=optimization_config,
    )

    assert estimator.population_size == 4
    assert estimator.generations == 2
    assert estimator.tournament_size == 2
    assert estimator.population_initializer == "smart"
    assert estimator.warm_start_configs is None
    assert estimator._warm_start_configs == [{"max_depth": 2, "criterion": "entropy"}]
    assert estimator.n_jobs == 1
    assert estimator.verbose is False
    assert estimator.diversity_control is True
    assert estimator.adaptive_selection is True
    assert estimator.offspring_diversity_retries == 2
    assert estimator.final_selection is True
    assert estimator.final_selection_top_k == 2
    assert estimator.get_params()["evolution_config"] is evolution_config
    assert estimator.get_params()["optimization_config"] is optimization_config


def test_gasearch_grouped_config_is_sklearn_clone_compatible():
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        param_grid={"max_depth": Integer(1, 3)},
        evolution_config=EvolutionConfig(population_size=4, generations=1),
        population_config=PopulationConfig(initializer="smart"),
        runtime_config=RuntimeConfig(verbose=False),
    )

    cloned = clone(estimator)

    assert cloned.population_size == 4
    assert cloned.generations == 1
    assert cloned.population_initializer == "smart"
    assert cloned.verbose is False
    assert "evolution_config" in cloned.get_params()


def _warm_start_search(initializer, **options):
    return GASearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"max_depth": Integer(1, 8)},
        population_initializer=initializer,
        population_size=4,
        generations=0,
        cv=2,
        random_state=42,
        verbose=False,
        **options,
    )


@pytest.mark.parametrize("initializer", ["smart", "random"])
@pytest.mark.parametrize("setting", ["warm_start_configs", "population_config"])
def test_set_params_updates_warm_start_for_next_fit(initializer, setting):
    first = {"max_depth": 1}
    replacement = {"max_depth": 7}
    options = (
        {"warm_start_configs": [first]}
        if setting == "warm_start_configs"
        else {"population_config": PopulationConfig(initializer, [first])}
    )
    search = _warm_start_search(initializer, **options)
    search.fit(X_train[:100], y_train[:100])
    assert search.cv_results_["params"][0] == first

    update = (
        {"warm_start_configs": [replacement]}
        if setting == "warm_start_configs"
        else {"population_config": PopulationConfig(initializer, [replacement])}
    )
    search.set_params(**update).fit(X_train[:100], y_train[:100])

    assert search.cv_results_["params"][0] == replacement


@pytest.mark.parametrize("initializer", ["smart", "random"])
def test_set_params_validates_replaced_warm_start(initializer):
    search = _warm_start_search(initializer, warm_start_configs=[{"max_depth": 1}])
    search.set_params(warm_start_configs=[{"max_depth": 99}])

    with pytest.raises(ValueError, match="99.*outside"):
        search.fit(X_train[:100], y_train[:100])


@pytest.mark.parametrize("initializer", ["smart", "random"])
def test_set_params_can_remove_warm_start_before_fit(initializer):
    search = _warm_start_search(initializer, warm_start_configs=[{"max_depth": 99}])
    search.set_params(warm_start_configs=None).fit(X_train[:100], y_train[:100])

    assert len(search.cv_results_["params"]) == 4


@pytest.mark.parametrize("initializer", ["smart", "random"])
def test_set_params_can_remove_grouped_warm_start_without_reviving_direct_seed(initializer):
    invalid = {"max_depth": 99}
    search = _warm_start_search(
        initializer,
        warm_start_configs=[invalid],
        population_config=PopulationConfig(initializer, [invalid]),
    )
    search.set_params(population_config=PopulationConfig(initializer, [])).fit(
        X_train[:100], y_train[:100]
    )

    assert len(search.cv_results_["params"]) == 4


@pytest.mark.parametrize("initializer", ["smart", "random"])
def test_set_params_validates_replaced_grouped_warm_start(initializer):
    search = _warm_start_search(
        initializer,
        warm_start_configs=[{"max_depth": 2}],
        population_config=PopulationConfig(initializer, [{"max_depth": 1}]),
    )
    search.set_params(population_config=PopulationConfig(initializer, [{"max_depth": 99}]))

    with pytest.raises(ValueError, match="99.*outside"):
        search.fit(X_train[:100], y_train[:100])


@pytest.mark.parametrize("fit_before_update", [False, True])
def test_set_params_uses_replaced_search_space_on_next_fit(fit_before_update):
    search = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"max_depth": Integer(1, 2), "min_samples_leaf": Integer(1, 2)},
        population_size=4,
        generations=0,
        cv=2,
        random_state=42,
        verbose=False,
    )
    if fit_before_update:
        search.fit(X_train[:100], y_train[:100])

    search.set_params(
        param_grid={"max_depth": Integer(5, 6), "min_samples_leaf": Integer(3, 4)}
    ).fit(X_train[:100], y_train[:100])

    assert all(
        params["max_depth"] in {5, 6} and params["min_samples_leaf"] in {3, 4}
        for params in search.cv_results_["params"]
    )
    assert search.best_params_["max_depth"] in {5, 6}
    assert search.best_params_["min_samples_leaf"] in {3, 4}


def test_set_params_validates_replaced_search_space_on_next_fit():
    search = _warm_start_search("smart")
    search.set_params(param_grid={"max_depth": [1, 2]})

    with pytest.raises(ValueError, match="Invalid param_grid entry for 'max_depth'"):
        search.fit(X_train[:100], y_train[:100])


def test_set_params_can_replace_search_space_parameter_names():
    search = _warm_start_search("smart")
    search.set_params(param_grid={"min_samples_leaf": Integer(2, 3)})
    search.fit(X_train[:100], y_train[:100])

    assert all(
        set(params) == {"min_samples_leaf"} and params["min_samples_leaf"] in {2, 3}
        for params in search.cv_results_["params"]
    )
    assert set(search.best_params_) == {"min_samples_leaf"}


def test_checkpoint_resume_rebuilds_saved_space_after_different_constructor_grid(tmp_path):
    checkpoint = ModelCheckpoint(checkpoint_path=str(tmp_path / "space-checkpoint.pkl"))
    settings = dict(
        estimator=DecisionTreeClassifier(random_state=42),
        population_size=4,
        generations=1,
        cv=2,
        random_state=42,
        verbose=False,
    )
    saved = GASearchCV(
        **settings,
        param_grid={"max_depth": Integer(1, 2), "min_samples_leaf": Integer(1, 2)},
    )
    saved.fit(X_train[:100], y_train[:100], callbacks=[checkpoint])

    resumed = GASearchCV(
        **settings,
        param_grid={
            "min_samples_split": Integer(5, 6),
            "criterion": Categorical(["gini", "entropy"]),
        },
    )
    resumed.fit(X_train[:100], y_train[:100], callbacks=[checkpoint])

    assert set(resumed.best_params_) == {"max_depth", "min_samples_leaf"}
    assert all(
        set(params) == {"max_depth", "min_samples_leaf"}
        and params["max_depth"] in {1, 2}
        and params["min_samples_leaf"] in {1, 2}
        for params in resumed.cv_results_["params"]
    )


def test_checkpoint_resume_validates_missing_target_against_restored_pipeline_grid(tmp_path):
    from sklearn.decomposition import PCA

    checkpoint = ModelCheckpoint(checkpoint_path=str(tmp_path / "unlabeled.pkl"))
    features = np.random.default_rng(17).normal(size=(30, 4))
    template = Pipeline([("scale", StandardScaler()), ("model", PCA())])
    saved = (
        _small_search(
            GASearchCV, template, cv=2, param_grid={"model__n_components": Categorical([2])}
        )
        .set_params(generations=1)
        .fit(features, callbacks=[checkpoint])
    )
    resumed = _small_search(
        GASearchCV, template, cv=2, param_grid={"model": Categorical([Ridge()])}
    ).fit(features, callbacks=[checkpoint])

    assert resumed.best_params_ == saved.best_params_
    np.testing.assert_allclose(resumed.transform(features), saved.transform(features))


def test_wrong_parallel_backend():
    with pytest.raises(ValueError) as excinfo:
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            parallel_backend="workers",
        )

    assert (
        str(excinfo.value)
        == "parallel_backend must be one of ['auto', 'cv', 'population'], got workers instead"
    )


def test_gasearch_rejects_invalid_error_score():
    with pytest.raises(ValueError) as excinfo:
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            error_score="warn",
        )

    assert str(excinfo.value) == "error_score must be numeric or 'raise', got 'warn' instead"


@pytest.mark.parametrize("error_score", ["raise", np.nan, 0.0])
def test_gasearch_accepts_valid_error_score(error_score):
    estimator = GASearchCV(
        DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 3)},
        error_score=error_score,
    )

    if isinstance(error_score, float) and np.isnan(error_score):
        assert np.isnan(estimator.error_score)
    else:
        assert estimator.error_score == error_score


@pytest.mark.parametrize("fitness_sharing", [False, True])
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
@pytest.mark.parametrize("criteria", ["max", "min"])
def test_nonfinite_scoring_candidate_cannot_displace_valid_hpo_elite(
    criteria, nonfinite, fitness_sharing
):
    iris = load_digits()
    direction = 1 if criteria == "max" else -1
    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "max_depth": Categorical([1, 2, 3]),
            "min_samples_leaf": Integer(1, 10),
        },
        scoring=lambda estimator, X, y: (
            direction * nonfinite if estimator.max_depth == 1 else direction * estimator.max_depth
        ),
        cv=2,
        population_size=6,
        generations=1,
        criteria=criteria,
        fitness_sharing=fitness_sharing,
        random_state=3,
        verbose=False,
        n_jobs=1,
    ).fit(iris.data[:60], iris.target[:60])

    assert search.best_params_["max_depth"] == 3
    assert search.history["fitness_best"][-1] == direction * 3
    invalid_indices = [
        index
        for index, params in enumerate(search.cv_results_["params"])
        if params["max_depth"] == 1
    ]
    assert invalid_indices
    for index in invalid_indices:
        for score in (
            search.cv_results_["mean_test_score"][index],
            *(search.cv_results_[f"split{split}_test_score"][index] for split in range(2)),
        ):
            if np.isnan(nonfinite):
                assert np.isnan(score)
            else:
                assert score == direction * nonfinite


def test_fit_param_check_skips_uninspectable_fit():
    class UninspectableEstimator:
        fit = object()

    # Some third-party/C-extension estimators do not expose an inspectable fit
    # signature; their own fit implementation should validate the parameters.
    genetic_search._check_fit_params_supported(
        UninspectableEstimator(), {"sample_weight": np.ones(3)}
    )


def test_fit_param_check_skips_estimators_accepting_kwargs():
    class KwargsEstimator:
        def fit(self, X, y, **kwargs):
            return self

    # **kwargs may contain metadata routed by a meta-estimator, so static
    # validation must leave those keys for the estimator to handle.
    genetic_search._check_fit_params_supported(
        KwargsEstimator(), {"not_a_real_fit_param": np.ones(3)}
    )


def test_wrong_population_initializer():
    with pytest.raises(ValueError) as excinfo:
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            population_initializer="lhs",
        )

    assert (
        str(excinfo.value)
        == "population_initializer must be one of ['random', 'smart'], got lhs instead"
    )


def test_wrong_final_selection_top_k():
    with pytest.raises(ValueError) as excinfo:
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            final_selection_top_k=0,
        )

    assert str(excinfo.value) == "final_selection_top_k must be greater than or equal to 1"


@pytest.mark.parametrize("duplicates", [False, True])
def test_final_selection_can_replace_original_best_candidate(monkeypatch, duplicates):
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"max_depth": Integer(1, 3)},
        final_selection=True,
        final_selection_top_k=2,
        verbose=False,
    )
    estimator.refit_metric = "score"
    estimator.fit_counts_ = {
        "finalist_cv_calls": 0,
        "finalist_fold_fits": 0,
        "finalist_reused_folds": 0,
    }
    estimator.cv_results_ = {
        "rank_test_score": np.array([1, 2, 3]),
        "mean_test_score": np.array([0.90, 0.89, 0.70]),
        "params": [{"max_depth": 1}, {"max_depth": 2}, {"max_depth": 3}],
    }

    if duplicates:
        estimator.cv_results_["rank_test_score"] = np.array([1, 1, 2, 3])
        estimator.cv_results_["mean_test_score"] = np.array([0.90, 0.90, 0.89, 0.70])
        estimator.cv_results_["params"].insert(0, {"max_depth": 1})
        for key, values in estimator.cv_results_.items():
            estimator.cv_results_[key] = [values[i] for i in [2, 0, 1, 3]]
        estimator.cv_results_["rank_test_score"] = np.array(
            estimator.cv_results_["rank_test_score"]
        )

    monkeypatch.setattr(estimator, "_final_selection_splits", lambda: ["split-1", "split-2"])

    def score_candidate(candidate, X, cv_splits, **kwargs):
        scores = [0.94, 0.96] if candidate.max_depth == 2 else [0.79, 0.81]
        return {"test_score": np.array(scores)}

    estimator.X_ = X_train
    monkeypatch.setattr(estimator, "_cross_validate_candidate", score_candidate)

    best_index, best_score, best_params = estimator._select_final_candidate()

    assert best_index == (0 if duplicates else 1)
    assert best_score == pytest.approx(0.95)
    assert best_params == {"max_depth": 2}
    assert estimator.final_selection_results_["changed"] is True
    assert [
        item["params"]["max_depth"] for item in estimator.final_selection_results_["candidates"]
    ] == [1, 2]


def test_final_selection_respects_criteria_min(monkeypatch):
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={"max_depth": Integer(1, 3)},
        final_selection=True,
        final_selection_top_k=3,
        criteria="min",
        verbose=False,
    )
    estimator.refit_metric = "score"
    estimator.fit_counts_ = {
        "finalist_cv_calls": 0,
        "finalist_fold_fits": 0,
        "finalist_reused_folds": 0,
    }
    estimator.cv_results_ = {
        "rank_test_score": np.array([2, 3, 1]),
        "mean_test_score": np.array([0.85, 0.70, 0.90]),
        "params": [{"max_depth": 1}, {"max_depth": 2}, {"max_depth": 3}],
    }

    monkeypatch.setattr(estimator, "_final_selection_splits", lambda: ["split-1", "split-2"])

    def score_candidate(candidate, X, cv_splits, **kwargs):
        scores = [0.64, 0.66] if candidate.max_depth == 2 else [0.94, 0.96]
        return {"test_score": np.array(scores)}

    estimator.X_ = X_train
    monkeypatch.setattr(estimator, "_cross_validate_candidate", score_candidate)

    best_index, best_score, best_params = estimator._select_final_candidate()

    assert best_index == 1
    assert best_score == pytest.approx(0.65)
    assert best_params == {"max_depth": 2}
    assert estimator.final_selection_results_["changed"] is True


def test_wrong_optimizer_control_parameters():
    with pytest.raises(ValueError, match="diversity_threshold must be in the interval"):
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            diversity_threshold=1.5,
        )

    with pytest.raises(ValueError, match="sharing_radius must be in the interval"):
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            sharing_radius=0,
        )

    with pytest.raises(ValueError, match="selection_pressure_max"):
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            selection_pressure_min=4,
            selection_pressure_max=3,
        )

    with pytest.raises(ValueError, match="offspring_diversity_retries"):
        GASearchCV(
            DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3)},
            offspring_diversity_retries=-1,
        )


def test_adaptive_selection_reduces_pressure_when_diversity_is_low():
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=5,
        generations=1,
        param_grid={
            "max_depth": Integer(1, 5),
            "criterion": Categorical(["gini", "entropy"]),
        },
        tournament_size=4,
        adaptive_selection=True,
        selection_pressure_min=2,
        selection_pressure_max=5,
        diversity_control=True,
        diversity_threshold=0.5,
        verbose=False,
    )
    estimator._register()

    estimator._last_generation_record = {
        "unique_individual_ratio": 0.2,
        "genotype_diversity": 0.2,
        "stagnation_generations": 0,
        "fitness_improved": False,
    }
    estimator.select(estimator._pop, 3)

    assert estimator._selection_pressure_ == 2


def test_offspring_generation_replaces_parent_duplicates():
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={
            "max_depth": Integer(1, 6),
            "criterion": Categorical(["gini", "entropy"]),
        },
        diversity_control=True,
        offspring_diversity_retries=10,
        verbose=False,
    )
    estimator._register()

    individual_type = type(estimator._pop[0])
    parent = individual_type([1, "gini"])
    offspring = [
        individual_type([1, "gini"]),
        individual_type([1, "gini"]),
    ]

    replacements = replace_duplicate_candidates(
        offspring,
        estimator.toolbox,
        estimator,
        reference_population=[parent],
    )

    assert replacements == 2
    assert all(
        estimator._individual_key(individual) != estimator._individual_key(parent)
        for individual in offspring
    )
    assert len({estimator._individual_key(individual) for individual in offspring}) == 2


def test_smart_population_initializer_seeds_defaults_warm_starts_and_diversity():
    estimator = GASearchCV(
        DecisionTreeClassifier(max_depth=2, criterion="entropy", random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=6,
        generations=1,
        param_grid={
            "max_depth": Integer(1, 6),
            "criterion": Categorical(["gini", "entropy"]),
        },
        warm_start_configs=[{"max_depth": 3, "criterion": "gini"}],
        verbose=False,
    )

    estimator._register()
    population = [list(individual) for individual in estimator._pop]

    assert [3, "gini"] in population
    assert [2, "entropy"] in population
    assert len({tuple(individual) for individual in population}) == len(population)
    assert {individual[1] for individual in population} == {"gini", "entropy"}


@pytest.mark.parametrize(
    "algorithm,retries,use_cache,cached_depth,prefer_second",
    [
        ("eaMuPlusLambda", 1, True, 3, True),
        ("eaMuCommaLambda", 1, True, 3, True),
        ("eaMuPlusLambda", 1, True, 2, False),
        ("eaMuPlusLambda", 1, True, None, False),
        ("eaMuPlusLambda", 1, False, 3, False),
        ("eaMuPlusLambda", 0, True, 3, False),
        ("eaSimple", 1, True, 3, False),
    ],
)
def test_uniform_crossover_order_for_algorithms_that_keep_one_child(
    monkeypatch, algorithm, retries, use_cache, cached_depth, prefer_second
):
    import random

    warm = [{"criterion": "gini", "max_depth": 2}, {"criterion": "entropy", "max_depth": 3}]
    warm.extend(
        {"criterion": criterion, "max_depth": depth}
        for criterion, depth in (("gini", 3), ("entropy", 2))
        if cached_depth in (None, depth)
    )
    search = GASearchCV(
        DecisionTreeClassifier(random_state=7),
        random_state=17,
        generations=0,
        n_jobs=1,
        verbose=False,
        error_score="raise",
        use_cache=use_cache,
        algorithm=algorithm,
        warm_start_configs=warm,
        population_size=len(warm),
        cv=2,
        param_grid={"criterion": Categorical(["gini", "entropy"]), "max_depth": Integer(2, 3)},
        offspring_diversity_retries=retries,
    ).fit(X_train[:40], y_train[:40])
    # This seed swaps only the depth, so the raw first child is ["gini", 3].
    monkeypatch.setattr("deap.tools.crossover.random", random.Random(10))
    a, b = ["gini", 2], ["entropy", 3]
    first, second = search.mate(a, b)
    assert first is a and second is b
    pair = (["gini", 3], ["entropy", 2])
    assert (first, second) == (pair[::-1] if prefer_second else pair)


def test_integer_search_space_is_repaired_after_single_dimension_crossover():
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(1, 3)},
        verbose=False,
    )
    estimator._register()

    individual_type = type(estimator._pop[0])
    first = individual_type([1])
    second = individual_type([3])

    for _ in range(25):
        child_1, child_2 = estimator.mate(
            individual_type(first),
            individual_type(second),
        )

        assert isinstance(child_1[0], int)
        assert isinstance(child_2[0], int)
        assert 1 <= child_1[0] <= 3
        assert 1 <= child_2[0] <= 3


def test_integer_search_space_fit_never_passes_float_to_estimator():
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=3,
        generations=2,
        param_grid={"max_depth": Integer(1, 3)},
        error_score="raise",
        verbose=False,
    )

    estimator.fit(X_train, y_train)

    assert isinstance(estimator.best_params_["max_depth"], int)

    for value in (1.5, 2.5, 0, 4):
        estimator.evaluate([value])
    assert estimator.logbook.chapters["parameters"].select("max_depth")[-4:] == [2, 2, 1, 3]


@pytest.mark.parametrize("algorithm", ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda"])
def test_optimizer_telemetry_is_recorded_for_each_generation(algorithm):
    generations = 2
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring=lambda estimator, X, y: 1.0,
        population_size=4,
        generations=generations,
        param_grid={
            "max_depth": Integer(1, 30),  # Larger than the budget: exercise every generation.
            "criterion": Categorical(["gini", "entropy"]),
        },
        algorithm=algorithm,
        verbose=False,
        n_jobs=1,
    )

    estimator.fit(X_train, y_train)

    telemetry_fields = [
        "population_size",
        "fitness_best",
        "unique_individuals",
        "unique_individual_ratio",
        "genotype_diversity",
        "fitness_improvement",
        "fitness_improved",
        "stagnation_generations",
        "best_generation",
        "selection_pressure",
    ]

    for field in telemetry_fields:
        assert field in estimator.history
        assert field in estimator[0]
        assert len(estimator.history[field]) == generations + 1

    assert estimator.history["population_size"][-1] == estimator.population_size
    assert 0 <= estimator.history["unique_individual_ratio"][-1] <= 1
    assert 0 <= estimator.history["genotype_diversity"][-1] <= 1
    assert estimator.history["best_generation"][-1] == 0
    assert estimator.history["stagnation_generations"][-1] == generations


def test_schedulers_reset_on_fresh_fit():
    generations = 2
    mutation_scheduler = ExponentialAdapter(initial_value=0.8, end_value=0.2, adaptive_rate=0.1)
    crossover_scheduler = ExponentialAdapter(initial_value=0.1, end_value=0.3, adaptive_rate=0.1)
    estimator = GASearchCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=generations,
        param_grid={
            "max_depth": Integer(1, 30),  # Larger than the budget: exercise every generation.
            "criterion": Categorical(["gini", "entropy"]),
        },
        mutation_probability=mutation_scheduler,
        crossover_probability=crossover_scheduler,
        verbose=False,
        n_jobs=1,
    )

    estimator.fit(X_train, y_train)
    first_mutation_value = mutation_scheduler.current_value
    assert mutation_scheduler.current_step == generations
    assert crossover_scheduler.current_step == generations

    estimator.fit(X_train, y_train)
    assert mutation_scheduler.current_step == generations
    assert crossover_scheduler.current_step == generations
    assert mutation_scheduler.current_value == first_mutation_value


@pytest.mark.parametrize("container", [list, tuple])
def test_evaluate_population_reuses_duplicate_individual_cache(monkeypatch, container):
    calls = []
    cv_splits = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]

    def fake_cross_validate(*args, **kwargs):
        calls.append(kwargs)
        assert kwargs["cv"] is cv_splits
        return {
            "test_score": np.array([0.8, 0.9]),
            "train_score": np.array([0.9, 1.0]),
            "fit_time": np.array([0.0, 0.0]),
            "score_time": np.array([0.0, 0.0]),
        }

    monkeypatch.setattr(genetic_search, "cross_validate", fake_cross_validate)

    estimator = GASearchCV(
        DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=2,
        generations=1,
        param_grid={"max_depth": Integer(1, 3)},
        verbose=False,
    )
    estimator.X_ = X_train[:4]
    estimator.y_ = y_train[:4]
    estimator._cv_splits = cv_splits
    estimator.refit_metric = "score"
    estimator.metrics_list = ["score"]
    estimator.scorer_ = "accuracy"
    estimator.logbook = tools.Logbook()
    estimator._pop = []
    estimator.fit_stats_ = genetic_search._create_fit_stats()

    fitnesses = estimator.evaluate_population(container([[2], [2]]))

    assert len(calls) == 1
    assert fitnesses[0] == fitnesses[1]
    assert len(estimator.logbook.chapters["parameters"]) == 2
    assert estimator.fit_stats_["evaluated_candidates"] == 2
    assert estimator.fit_stats_["unique_candidates"] == 1
    assert estimator.fit_stats_["cross_validate_calls"] == 1
    assert estimator.fit_stats_["duplicate_candidates"] == 1


def test_evaluate_population_re_evaluates_duplicates_without_cache(monkeypatch):
    calls = []
    constraints = [0] * X_train.shape[1]

    def fake_cross_validate(*args, **kwargs):
        calls.append(kwargs)
        score = 0.8 + (len(calls) * 0.01)
        return {
            "test_score": np.array([score, score]),
            "train_score": np.array([score, score]),
            "fit_time": np.array([0.0, 0.0]),
            "score_time": np.array([0.0, 0.0]),
        }

    monkeypatch.setattr(genetic_search, "cross_validate", fake_cross_validate)

    estimator = GASearchCV(
        DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=2,
        generations=1,
        param_grid={"monotonic_cst": Categorical([constraints])},
        verbose=False,
        use_cache=False,
    )
    estimator.X_ = X_train[:4]
    estimator.y_ = y_train[:4]
    estimator._cv_splits = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]
    estimator.refit_metric = "score"
    estimator.metrics_list = ["score"]
    estimator.scorer_ = "accuracy"
    estimator.logbook = tools.Logbook()
    estimator._pop = []
    estimator.fit_stats_ = genetic_search._create_fit_stats()

    fitnesses = estimator.evaluate_population([[constraints], [constraints]])

    assert len(calls) == 2
    assert fitnesses[0] != fitnesses[1]
    assert estimator.fit_stats_["cross_validate_calls"] == 2
    assert estimator.fit_stats_["duplicate_candidates"] == 0


def test_evaluate_population_parallelizes_unique_individuals_without_nested_cv(monkeypatch):
    observed_cv_n_jobs = []
    observed_parallel_n_jobs = []
    cv_splits = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]

    class FakeParallel:
        def __init__(self, n_jobs, prefer=None):
            observed_parallel_n_jobs.append(n_jobs)
            assert prefer == "threads"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __call__(self, jobs):
            results = []
            for func, args, kwargs in jobs:
                results.append(func(*args, **kwargs))
            return results

    def fake_cross_validate(*args, **kwargs):
        observed_cv_n_jobs.append(kwargs["n_jobs"])
        return {
            "test_score": np.array([0.8, 0.9]),
            "train_score": np.array([0.9, 1.0]),
            "fit_time": np.array([0.0, 0.0]),
            "score_time": np.array([0.0, 0.0]),
        }

    monkeypatch.setattr(evaluation, "Parallel", FakeParallel)
    monkeypatch.setattr(evaluation, "is_parallel_enabled", lambda n_jobs, n_tasks: True)
    monkeypatch.setattr(genetic_search, "cross_validate", fake_cross_validate)

    estimator = GASearchCV(
        DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=2,
        generations=1,
        param_grid={"max_depth": Integer(1, 3)},
        verbose=False,
        n_jobs=2,
    )
    estimator.X_ = X_train[:4]
    estimator.y_ = y_train[:4]
    estimator._cv_splits = cv_splits
    estimator.refit_metric = "score"
    estimator.metrics_list = ["score"]
    estimator.scorer_ = "accuracy"
    estimator.logbook = tools.Logbook()
    estimator._pop = []
    estimator.fit_stats_ = genetic_search._create_fit_stats()

    fitnesses = estimator.evaluate_population([[1], [2]])

    assert observed_parallel_n_jobs == [2]
    assert observed_cv_n_jobs == [1, 1]
    assert len(fitnesses) == 2
    assert len(estimator.logbook.chapters["parameters"]) == 2
    assert estimator.fit_stats_["population_parallel_batches"] == 1


def test_evaluate_population_cv_backend_uses_inner_cv_parallelism(monkeypatch):
    observed_cv_n_jobs = []

    def fail_parallel(*args, **kwargs):
        raise AssertionError("population-level parallelism should not be used")

    def fake_cross_validate(*args, **kwargs):
        observed_cv_n_jobs.append(kwargs["n_jobs"])
        return {
            "test_score": np.array([0.8, 0.9]),
            "train_score": np.array([0.9, 1.0]),
            "fit_time": np.array([0.0, 0.0]),
            "score_time": np.array([0.0, 0.0]),
        }

    monkeypatch.setattr(evaluation, "Parallel", fail_parallel)
    monkeypatch.setattr(evaluation, "is_parallel_enabled", lambda n_jobs, n_tasks: True)
    monkeypatch.setattr(genetic_search, "cross_validate", fake_cross_validate)

    estimator = GASearchCV(
        DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=2,
        generations=1,
        param_grid={"max_depth": Integer(1, 3)},
        verbose=False,
        n_jobs=2,
        parallel_backend="cv",
    )
    estimator.X_ = X_train[:4]
    estimator.y_ = y_train[:4]
    estimator._cv_splits = [
        (np.array([0, 1]), np.array([2, 3])),
        (np.array([2, 3]), np.array([0, 1])),
    ]
    estimator.refit_metric = "score"
    estimator.metrics_list = ["score"]
    estimator.scorer_ = "accuracy"
    estimator.logbook = tools.Logbook()
    estimator._pop = []
    estimator.fit_stats_ = genetic_search._create_fit_stats()

    estimator.evaluate_population([[1], [2]])

    assert observed_cv_n_jobs == [2, 2]
    assert estimator.fit_stats_["population_serial_batches"] == 1


def test_expected_ga_results():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
            "average": Categorical([True, False]),
            "max_iter": Integer(700, 1000),
        },
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
    )

    evolved_estimator.fit(X_train, y_train)

    assert check_is_fitted(evolved_estimator) is None
    assert "l1_ratio" in evolved_estimator.best_params_
    assert "alpha" in evolved_estimator.best_params_
    assert "average" in evolved_estimator.best_params_
    assert len(evolved_estimator) == generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_test)) == len(X_test)
    assert evolved_estimator.score(X_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_proba(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_log_proba(X_test)) == len(X_test)
    assert evolved_estimator.score(X_test, y_test) == accuracy_score(
        y_test, evolved_estimator.predict(X_test)
    )
    assert bool(evolved_estimator.get_params())
    assert len(evolved_estimator.hof) == evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]

    cv_results_ = evolved_estimator.cv_results_
    cv_result_keys = set(cv_results_.keys())

    assert "param_l1_ratio" in cv_result_keys
    assert "param_alpha" in cv_result_keys
    assert "param_average" in cv_result_keys
    assert "split0_test_score" in cv_result_keys
    assert "split1_test_score" in cv_result_keys
    assert "split2_test_score" in cv_result_keys
    assert "split0_train_score" in cv_result_keys
    assert "split1_train_score" in cv_result_keys
    assert "split2_train_score" in cv_result_keys
    assert "mean_test_score" in cv_result_keys
    assert "std_test_score" in cv_result_keys
    assert "rank_test_score" in cv_result_keys
    assert "mean_train_score" in cv_result_keys
    assert "std_train_score" in cv_result_keys
    assert "rank_train_score" in cv_result_keys
    assert "std_fit_time" in cv_result_keys
    assert "mean_score_time" in cv_result_keys
    assert "params" in cv_result_keys


@pytest.mark.parametrize(
    "algorithm, callback",
    [
        ("eaSimple", ThresholdStopping(threshold=0.01)),
        ("eaMuPlusLambda", ThresholdStopping(threshold=0.01)),
        ("eaMuCommaLambda", ThresholdStopping(threshold=0.01)),
        ("eaSimple", TimerStopping(total_seconds=0.5)),
        ("eaMuPlusLambda", TimerStopping(total_seconds=2)),
        ("eaMuCommaLambda", TimerStopping(total_seconds=5)),
        ("eaSimple", ConsecutiveStopping(generations=3, metric="fitness")),
        ("eaMuPlusLambda", ConsecutiveStopping(generations=3, metric="fitness")),
        ("eaMuCommaLambda", ConsecutiveStopping(generations=3, metric="fitness")),
        ("eaSimple", DeltaThreshold(threshold=0.001, metric="fitness")),
        ("eaMuPlusLambda", DeltaThreshold(threshold=0.001, metric="fitness")),
        ("eaMuCommaLambda", DeltaThreshold(threshold=0.001, metric="fitness")),
        ("eaSimple", ProgressBar()),
        (
            "eaMuPlusLambda",
            ProgressBar(**{"desc": "my_custom_desc", "mininterval": 0.5}),
        ),
        ("eaMuCommaLambda", ProgressBar()),
        (
            "eaSimple",
            [
                ThresholdStopping(threshold=0.01),
                ConsecutiveStopping(generations=5, metric="fitness"),
                DeltaThreshold(threshold=0.001, metric="fitness"),
            ],
        ),
        (
            "eaMuPlusLambda",
            [
                ThresholdStopping(threshold=0.01),
                ConsecutiveStopping(generations=5, metric="fitness"),
                DeltaThreshold(threshold=0.001, metric="fitness"),
            ],
        ),
        (
            "eaMuCommaLambda",
            [
                ThresholdStopping(threshold=0.01),
                ConsecutiveStopping(generations=5, metric="fitness"),
                DeltaThreshold(threshold=0.001, metric="fitness"),
            ],
        ),
    ],
)
def test_expected_algorithms_callbacks(algorithm, callback):
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    evolved_estimator = GASearchCV(
        clf,
        cv=2,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
            "average": Categorical([True, False]),
            "max_iter": Integer(700, 1000),
        },
        verbose=True,
        algorithm=algorithm,
        n_jobs=-1,
    )

    evolved_estimator.fit(X_train, y_train, callbacks=callback)

    assert check_is_fitted(evolved_estimator) is None
    assert "l1_ratio" in evolved_estimator.best_params_
    assert "alpha" in evolved_estimator.best_params_
    assert "average" in evolved_estimator.best_params_
    assert len(evolved_estimator) <= generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_test)) == len(X_test)
    assert evolved_estimator.score(X_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_proba(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_log_proba(X_test)) == len(X_test)
    assert evolved_estimator.score(X_test, y_test) == accuracy_score(
        y_test, evolved_estimator.predict(X_test)
    )
    assert bool(evolved_estimator.get_params())
    assert len(evolved_estimator.hof) <= evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]


@pytest.mark.parametrize(
    "param_grid",
    [
        (
            {
                "criterion": Categorical(["gini", "entropy"]),
                "max_depth": Integer(2, 20),
                "max_leaf_nodes": Integer(2, 30),
            }
        ),
        ({"ccp_alpha": Continuous(0.01, 0.5), "max_depth": Integer(2, 20)}),
        (
            {
                "ccp_alpha": Continuous(0.01, 0.5),
                "criterion": Categorical(["gini", "entropy"]),
            }
        ),
        (
            {
                "max_depth": Integer(2, 20),
                "max_leaf_nodes": Integer(2, 30),
            }
        ),
    ],
)
def test_missing_data_types(param_grid):
    clf = DecisionTreeClassifier()
    generations = 6
    evolved_estimator = GASearchCV(
        clf,
        cv=2,
        scoring="accuracy",
        population_size=3,
        generations=generations,
        tournament_size=3,
        elitism=True,
        param_grid=param_grid,
        verbose=False,
        n_jobs=-1,
    )

    evolved_estimator.fit(X_train, y_train)

    assert check_is_fitted(evolved_estimator) is None
    assert set(param_grid.keys()) == set(evolved_estimator.best_params_.keys())


def test_negative_criteria():
    data_boston = load_diabetes()

    y_diabetes = data_boston["target"]
    X_diabetes = data_boston["data"]

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_diabetes, y_diabetes, test_size=0.33, random_state=42
    )

    clf = DecisionTreeRegressor()
    generations = 6
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="neg_mean_squared_error",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=True,
        crossover_probability=0.9,
        mutation_probability=0.05,
        param_grid={
            "ccp_alpha": Continuous(0, 1),
            "criterion": Categorical(["squared_error", "absolute_error"]),
            "max_depth": Integer(2, 20),
            "min_samples_split": Integer(2, 30),
        },
        criteria="min",
        n_jobs=-1,
    )

    evolved_estimator.fit(X_train_b, y_train_b)

    assert check_is_fitted(evolved_estimator) is None
    assert "ccp_alpha" in evolved_estimator.best_params_
    assert "criterion" in evolved_estimator.best_params_
    assert "max_depth" in evolved_estimator.best_params_
    assert "min_samples_split" in evolved_estimator.best_params_
    assert len(evolved_estimator.predict(X_test_b)) == len(X_test_b)
    assert evolved_estimator.score(X_train_b, y_train_b) <= 0


def test_wrong_criteria():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    with pytest.raises(Exception) as excinfo:
        evolved_estimator = GASearchCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=5,
            generations=generations,
            tournament_size=3,
            elitism=False,
            param_grid={
                "l1_ratio": Continuous(0, 1),
                "alpha": Continuous(1e-4, 1),
                "average": Categorical([True, False]),
            },
            verbose=False,
            criteria="maximization",
        )
    assert str(excinfo.value) == "Criteria must be one of ['max', 'min'], got maximization instead"


@pytest.mark.parametrize("invalid", [None, SimpleNamespace(fit=None), StandardScaler])
@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_wrong_estimator(invalid, search_type):
    params = (
        {"param_grid": {"scale": Categorical([True, False])}} if search_type is GASearchCV else {}
    )
    with pytest.raises(ValueError, match="estimator instance.*fit"):
        search_type(invalid, **params)


@pytest.mark.parametrize("with_scorer", [False, True])
def test_search_can_optimize_a_transformer_inside_a_regression_pipeline(with_scorer):
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV

    def reconstruction_score(transformer, X, y):
        restored = transformer.inverse_transform(transformer.transform(X))
        return -np.mean((X - restored) ** 2)

    X, y = load_diabetes(return_X_y=True)
    transformer = TruncatedSVD(random_state=17) if with_scorer else PCA()
    scoring = reconstruction_score if with_scorer else None
    search = GASearchCV(
        transformer,
        param_grid={"n_components": Categorical([1, 3])},
        warm_start_configs=[{"n_components": 1}, {"n_components": 3}],
        scoring=scoring,
        cv=3,
        population_size=2,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    control = GridSearchCV(clone(transformer), {"n_components": [1, 3]}, scoring=scoring, cv=3)
    pipeline = make_pipeline(search, Ridge()).fit(X[:72], y[:72])
    reference = make_pipeline(control, Ridge()).fit(X[:72], y[:72])

    assert search.best_params_ == control.best_params_
    assert {row["n_components"] for row in search.cv_results_["params"]} == {1, 3}
    for row, params in enumerate(search.cv_results_["params"]):
        index = control.cv_results_["params"].index(params)
        for fold in range(3):
            key = f"split{fold}_test_score"
            assert search.cv_results_[key][row] == pytest.approx(control.cv_results_[key][index])
    reduced = search.transform(X[72:80])
    np.testing.assert_allclose(reduced, control.transform(X[72:80]))
    np.testing.assert_allclose(
        search.inverse_transform(reduced), control.inverse_transform(reduced)
    )
    np.testing.assert_allclose(pipeline.predict(X[72:80]), reference.predict(X[72:80]))
    search.set_params(refit=False).fit(X[:72], y[:72])
    assert not hasattr(search, "transform")
    assert not hasattr(search, "inverse_transform")
    assert not hasattr(search, "fit_transform")
    assert not hasattr(search, "get_feature_names_out")
    assert not hasattr(search, "set_output")


@pytest.mark.parametrize("as_frame", [False, True])
def test_column_transformer_names_match_the_searched_encoding(as_frame):
    from scipy.sparse import issparse
    from sklearn import config_context
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    names = ["colour", "amount"]
    frame = pd.DataFrame({"colour": ["red", "blue", "green"] * 8, "amount": np.arange(24)})
    X = frame if as_frame else frame.to_numpy()
    encode = GASearchCV(
        OneHotEncoder(drop="first", handle_unknown="ignore"),
        param_grid={"drop": Categorical([None, "first"])},
        warm_start_configs=[{"drop": None}, {"drop": "first"}],
        scoring=lambda estimator, X: estimator.transform(X).shape[1],
        cv=2,
        population_size=2,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    branch = ["colour"] if as_frame else [0]
    columns = ColumnTransformer(
        [("encoded", encode, branch)], remainder="passthrough", sparse_threshold=1
    )
    transformed = columns.fit_transform(X)
    expected = [
        "encoded__colour_blue",
        "encoded__colour_green",
        "encoded__colour_red",
        "remainder__amount",
    ]
    assert issparse(transformed)
    assert transformed.shape == (len(frame), len(expected))
    np.testing.assert_array_equal(columns.get_feature_names_out(names), expected)
    fitted = columns.named_transformers_["encoded"]
    if as_frame:
        np.testing.assert_array_equal(
            fitted.get_feature_names_out(), ["colour_blue", "colour_green", "colour_red"]
        )
        with pytest.raises(ValueError, match="input_features"):
            fitted.get_feature_names_out(["other"])
    columns.set_output(transform="pandas")
    with pytest.raises(ValueError, match="sparse"):
        columns.transform(X)
    with config_context(transform_output="pandas"):
        assert issparse(columns.set_output(transform="default").transform(X))


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_pipeline_fit_predict_searches_then_labels_training_rows_once(routing, search_type):
    from sklearn import config_context
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.model_selection import GroupKFold

    X = np.array([[0.0], [4.0], [0.1], [4.1], [0.2], [4.2], [10.0], [4.3]])
    X = np.column_stack((X, X[:, 0] / 2))
    weights = np.array([1, 1, 1, 1, 1, 1, 2, 1])
    full_fits = []

    class CountedDBSCAN(DBSCAN):
        def fit(self, X, y=None, sample_weight=None):
            if len(X) == len(weights):
                full_fits.append(len(X))
            return super().fit(X, y, sample_weight=sample_weight)

    def score(estimator, X):
        return -pairwise_distances_argmin_min(X, estimator.components_)[1].mean()

    cv = GroupKFold(2)
    groups = np.repeat([0, 1], 4)
    with config_context(enable_metadata_routing=routing):
        model = CountedDBSCAN(min_samples=2)
        if routing:
            model.set_fit_request(sample_weight="density_weight")
        options = (
            {
                "param_grid": {"eps": Categorical([0.2, 0.5])},
                "warm_start_configs": [{"eps": 0.2}, {"eps": 0.5}],
            }
            if search_type is GASearchCV
            else {"max_features": 1}
        )
        search = _small_search(search_type, model, cv=cv, scoring=score, **options)
        if routing:
            search.set_fit_request(groups="batch")
        pipeline = make_pipeline(search)
        params = {
            "density_weight" if routing else f"{pipeline.steps[0][0]}__sample_weight": weights
        }
        params["batch" if routing else f"{pipeline.steps[0][0]}__groups"] = groups
        labels = pipeline.fit_predict(X, **params)
        if search_type is GASearchCV:
            candidates = [(params, X) for params in search.cv_results_["params"]]
            winning_params, selected = search.best_params_, X
        else:
            candidates = [({}, X[:, mask]) for mask in search.cv_results_["features"]]
            winning_params, selected = {}, X[:, search.get_support()]
            np.testing.assert_array_equal(search.transform(X), selected)
        for row, (candidate, columns) in enumerate(candidates):
            native = DBSCAN(min_samples=2, **candidate)
            for fold, (train, test) in enumerate(cv.split(X, groups=groups)):
                native.fit(columns[train], sample_weight=weights[train])
                assert search.cv_results_[f"split{fold}_test_score"][row] == pytest.approx(
                    score(native, columns[test])
                )
        expected = DBSCAN(min_samples=2, **winning_params).fit_predict(
            selected, sample_weight=weights
        )
        np.testing.assert_array_equal(labels, expected)
        np.testing.assert_array_equal(search.best_estimator_.labels_, expected)
        assert full_fits == [len(X)]
        assert not hasattr(pipeline, "predict")
        search.set_params(refit=False)
        assert not hasattr(pipeline, "fit_predict")


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("replace_step", [False, True])
def test_replacing_the_learner_updates_pipeline_training_methods(search_type, replace_step):
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    X, y = load_digits(return_X_y=True)
    X, y = X[:48, :12], y[:48] % 2
    classifier = LogisticRegression(max_iter=500, random_state=17)
    clusterer = KMeans(n_clusters=3, n_init=1, random_state=17)
    initial, replacement = (clusterer, classifier) if replace_step else (classifier, clusterer)
    template = Pipeline([("model", initial)])
    options = {"param_grid": {"verbose": Categorical([False])}} if search_type is GASearchCV else {}
    search = _small_search(search_type, template, scoring=lambda est, X, y: len(X), cv=2, **options)
    pipeline = make_pipeline(search).fit(X, y)
    previous_predictions = pipeline.predict(X)
    if replace_step:
        search.set_params(estimator__model=replacement)
    else:
        # sklearn applies the valid top-level parameter before rejecting the next key.
        with pytest.raises(ValueError, match="invalid_parameter"):
            search.set_params(estimator=Pipeline([("model", replacement)]), invalid_parameter=True)

    np.testing.assert_array_equal(pipeline.predict(X), previous_predictions)
    assert hasattr(pipeline, "fit_predict") == (replacement is clusterer)
    assert hasattr(search, "fit_transform") == (
        replacement is clusterer or search_type is GAFeatureSelectionCV
    )
    if replacement is clusterer:
        labels = pipeline.fit_predict(X, y)
        selected = search.transform(X) if search_type is GAFeatureSelectionCV else X
        np.testing.assert_array_equal(labels, clone(clusterer).fit_predict(selected))
    else:
        pipeline.fit(X, y)
        selected = search.transform(X) if search_type is GAFeatureSelectionCV else X
        np.testing.assert_array_equal(
            pipeline.predict(X), clone(classifier).fit(selected, y).predict(selected)
        )


def test_training_pipeline_uses_cross_fitted_target_encodings_once():
    from sklearn.preprocessing import FunctionTransformer, TargetEncoder

    y = np.arange(30) % 2
    X = np.array([[f"id-{row}"] for row in range(len(y))])
    full_calls = []

    class CountingEncoder(TargetEncoder):
        def fit(self, X, y):
            if len(X) == 30:
                full_calls.append("fit")
            return super().fit(X, y)

        def fit_transform(self, X, y):
            if len(X) == 30:
                full_calls.append("fit_transform")
            return super().fit_transform(X, y)

    encoder = CountingEncoder(cv=3, target_type="binary", smooth=0.0)
    search = _small_search(
        GASearchCV,
        encoder,
        param_grid={"smooth": Categorical([0.0])},
        cv=2,
        scoring=lambda fitted, X, y: fitted.transform(X).shape[1],
    )
    pipeline = make_pipeline(search, FunctionTransformer())
    training = pipeline.fit_transform(X, y)
    reference = TargetEncoder(cv=3, target_type="binary", smooth=0.0)
    np.testing.assert_allclose(training, reference.fit_transform(X, y))
    np.testing.assert_allclose(pipeline.transform(X), reference.transform(X))
    assert full_calls == ["fit_transform"]
    search.fit(X, y)
    assert full_calls == ["fit_transform", "fit"]


@pytest.mark.parametrize(
    "combined_method, column_branch", [(False, False), (True, False), (True, True)]
)
def test_fit_transform_routes_cv_and_training_metadata(combined_method, column_branch):
    from sklearn import config_context
    from sklearn.base import BaseEstimator
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import GroupKFold

    class Center(BaseEstimator):
        def __init__(self, scale=1):
            self.scale = scale

        def fit(self, X, y=None, sample_weight=None):
            np.testing.assert_array_equal(sample_weight, X[:, 0] + 1)
            self.center_ = np.average(X[:, 0], weights=sample_weight)
            return self

        def transform(self, X, offset=None):
            return self.scale * (X - self.center_) + (0 if offset is None else offset[:, None])

        def score(self, X, y=None, weights=None):
            np.testing.assert_array_equal(weights, 100 - X[:, 0])
            return float(np.mean(weights))

    class CombinedCenter(Center):
        def fit_transform(self, X, y=None, sample_weight=None, offset=None):
            return self.fit(X, y, sample_weight).transform(X, offset)

    X = np.arange(24).reshape(-1, 1)
    weights = X[:, 0] + 1
    offsets = 3 * weights
    with config_context(enable_metadata_routing=True):
        model = CombinedCenter() if combined_method else Center()
        model.set_fit_request(sample_weight="training_weight")
        model.set_transform_request(offset="training_offset")
        model.set_score_request(weights="validation_weight")
        search = _small_search(
            GASearchCV, model, param_grid={"scale": Categorical([1])}, cv=GroupKFold(2)
        ).set_fit_request(groups="batch")
        pipeline = make_pipeline(
            ColumnTransformer([("center", search, [0])]) if column_branch else search
        )
        training = pipeline.fit_transform(
            X,
            X[:, 0],
            batch=weights % 4,
            training_weight=weights,
            training_offset=offsets,
            validation_weight=100 - X[:, 0],
        )
        center = np.average(X[:, 0], weights=weights)
        expected = X - center
        np.testing.assert_allclose(training, expected + offsets[:, None])
        np.testing.assert_allclose(pipeline.transform(X), expected)
        X_new = np.arange(30, 34).reshape(-1, 1)
        np.testing.assert_allclose(
            pipeline.transform(X_new, training_offset=offsets[-4:]),
            X_new - center + offsets[-4:, None],
        )
        fitted = pipeline.steps[0][1].named_transformers_["center"] if column_branch else search
        assert fitted.best_score_ == pytest.approx(np.mean(100 - X[:, 0]))


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_search_forwards_copy_to_the_refitted_scaler(routing, method):
    from sklearn import config_context

    X = np.arange(24, dtype=float).reshape(-1, 2)
    with config_context(enable_metadata_routing=routing):
        estimator = StandardScaler()
        grid = {"with_mean": Categorical([True])}
        if routing:
            request = f"set_{method}_request"
            estimator = make_pipeline(getattr(estimator, request)(copy="template_copy"))
            winner = getattr(StandardScaler(), request)(copy="winner_copy")
            grid = {"standardscaler": Categorical([winner])}
        search = _small_search(
            GASearchCV, estimator, param_grid=grid, cv=2, scoring=lambda fitted, X: len(X)
        )
        transformer = make_pipeline(search) if routing else search
        transformer.fit(X)
        held_out = np.arange(30, 36, dtype=float).reshape(-1, 2)
        expected = getattr(StandardScaler().fit(X), method)(held_out)
        transform = getattr(transformer, method)
        result = transform(held_out, **{"winner_copy" if routing else "copy": False})
        np.testing.assert_allclose(result, expected)
        assert np.shares_memory(result, held_out)
        if routing:
            with pytest.raises(TypeError, match="template_copy"):
                transform(held_out, template_copy=True)


def test_pipeline_inverse_transform_availability_follows_the_winner():
    from sklearn.preprocessing import Normalizer

    search = _small_search(
        GASearchCV,
        make_pipeline(StandardScaler()),
        cv=2,
        param_grid={"standardscaler": Categorical([Normalizer()])},
        scoring=lambda fitted, X: len(X),
    )
    pipeline = make_pipeline(search)
    assert hasattr(pipeline, "inverse_transform")
    pipeline.fit(np.arange(24, dtype=float).reshape(-1, 2))
    assert not hasattr(pipeline, "inverse_transform")


def test_inverse_transform_preserves_the_installed_sklearn_Xt_contract():
    import inspect
    from sklearn import config_context
    from sklearn.model_selection import GridSearchCV

    X = np.arange(24, dtype=float).reshape(-1, 2)
    legacy = "Xt" in inspect.signature(GridSearchCV.inverse_transform).parameters
    with config_context(enable_metadata_routing=True):
        scaler = StandardScaler().set_inverse_transform_request(
            copy="copy_rows" if legacy else "Xt"
        )
        search = _small_search(
            GASearchCV,
            scaler,
            param_grid={"with_mean": Categorical([True])},
            cv=2,
            scoring=lambda fitted, X: len(X),
        ).fit(X)
        values = search.transform(X)
        if legacy:
            with pytest.warns(FutureWarning, match="Xt"):
                result = search.inverse_transform(Xt=values, copy_rows=False)
            with pytest.raises(TypeError, match="both X and Xt"):
                search.inverse_transform(values, values, copy_rows=False)
        else:
            result = search.inverse_transform(values, Xt=False)
        np.testing.assert_allclose(result, X, atol=1e-12)
        assert np.shares_memory(result, values)


@pytest.mark.parametrize("method", ["fit_transform", "fit_predict"])
@pytest.mark.parametrize(
    "winner_requests_groups, fitted, legacy_stage",
    [
        (True, False, None),
        (False, False, None),
        (True, True, None),
        (True, False, "search"),
        (True, False, "finalists"),
    ],
)
def test_training_only_groups_are_validated_against_the_winner(
    method, winner_requests_groups, fitted, legacy_stage
):
    from sklearn import config_context
    from sklearn.base import BaseEstimator
    from sklearn.model_selection import GroupKFold

    class LegacyGroups:
        def split(self, X, y=None, groups=None):
            return GroupKFold(2).split(X, y, groups)

    class GroupColumn(BaseEstimator):
        def fit(self, X, y=None):
            self.n_features_in_ = X.shape[1]
            return self

        def transform(self, X, batch=None):
            return X if batch is None else batch[:, None]

        def fit_transform(self, X, y=None, batch=None):
            return self.fit(X, y).transform(X, batch)

        def predict(self, X, batch=None):
            return X[:, 0] if batch is None else batch

        def fit_predict(self, X, y=None, batch=None):
            return self.fit(X, y).predict(X, batch)

    X = np.arange(20).reshape(-1, 1)
    groups = X[:, 0] % 4
    with config_context(enable_metadata_routing=True):
        request = "set_transform_request" if method == "fit_transform" else "set_predict_request"
        template = StandardScaler() if fitted else getattr(GroupColumn(), request)(batch="groups")
        winner = getattr(GroupColumn(), request)(
            batch="groups" if winner_requests_groups else False
        )
        search = _small_search(
            GASearchCV,
            make_pipeline(template),
            param_grid={type(template).__name__.lower(): Categorical([winner])},
            cv=LegacyGroups() if legacy_stage == "search" else _UngroupedCV(),
            final_selection=legacy_stage == "finalists",
            final_selection_cv=LegacyGroups(),
            final_selection_top_k=1,
            scoring=lambda estimator, X: 1.0,
        )
        if fitted:
            search.fit(X)
            search.set_params(estimator=search.estimator)
            search.set_params(estimator__standardscaler=template)
            aliases = ["groups", "new_batch"]
            assert search.get_metadata_routing().consumes(method, aliases) == {"groups"}
            search.set_params(
                estimator__standardscaler=getattr(GroupColumn(), request)(batch="new_batch")
            )
            assert search.get_metadata_routing().consumes(method, aliases) == {"new_batch"}
            search.fit(X)
            assert search.get_metadata_routing().consumes(method, aliases) == {"groups"}
        pipeline = make_pipeline(search)
        train = getattr(pipeline, method)
        if winner_requests_groups:
            expected = groups[:, None] if method == "fit_transform" else groups
            np.testing.assert_array_equal(train(X, groups=groups), expected)
        else:
            with pytest.raises(TypeError, match=rf"{method}.*groups"):
                train(X, groups=groups)


def test_column_transformer_clones_search_output_config_and_preserves_row_index():
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA

    frame = pd.DataFrame(
        load_diabetes(return_X_y=True)[0][:24, :3],
        columns=["height", "width", "mass"],
        index=np.arange(24) * 3,
    )
    held_out = frame.iloc[[7, 2, 11]]
    template = PCA(n_components=2)
    search = _small_search(
        GASearchCV,
        template,
        param_grid={"n_components": Categorical([1])},
        cv=2,
    )
    columns = ColumnTransformer(
        [("reduced", search, ["height", "width"])], remainder="passthrough"
    ).set_output(transform="pandas")
    fitted = clone(columns).fit(frame)
    actual = fitted.transform(held_out)
    assert actual.columns.tolist() == ["reduced__pca0", "remainder__mass"]
    pd.testing.assert_index_equal(actual.index, held_out.index)
    np.testing.assert_allclose(actual["remainder__mass"], held_out["mass"])

    branch = fitted.named_transformers_["reduced"]
    inputs = held_out[["height", "width"]]
    projected = branch.set_output(transform=None).transform(inputs)
    assert projected.columns.tolist() == ["pca0"]
    pd.testing.assert_index_equal(projected.index, held_out.index)
    np.testing.assert_allclose(projected["pca0"], actual["reduced__pca0"])
    pd.testing.assert_frame_equal(branch.best_estimator_.transform(inputs), projected)
    raw = branch.set_output(transform="default").transform(inputs)
    assert isinstance(raw, np.ndarray)
    np.testing.assert_allclose(raw, projected)
    assert isinstance(clone(template).fit_transform(inputs), np.ndarray)


def test_search_configures_replaced_preprocessing_before_candidate_and_finalist_fits():
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.pipeline import Pipeline

    frame = pd.DataFrame(X_train[:36, :2], columns=["height", "width"])
    scaler = StandardScaler()
    template = Pipeline(
        [
            ("scale", "passthrough"),
            ("choose", ColumnTransformer([("height", "passthrough", ["height"])])),
        ]
    )

    def objective(estimator, X):
        output = estimator.transform(X)
        assert output.columns.tolist() == ["height__height"]
        return float(len(output))

    search = _small_search(
        GASearchCV,
        template,
        param_grid={"scale": Categorical([scaler])},
        scoring=objective,
        cv=3,
        final_selection=True,
        final_selection_top_k=1,
        final_selection_cv=2,
    ).set_output(transform="pandas")
    search.fit(frame)
    np.testing.assert_array_equal(search.cv_results_["mean_test_score"], 12)
    np.testing.assert_array_equal(
        search.final_selection_results_["candidates"][0]["cv_scores"], [18, 18]
    )
    assert search.transform(frame).columns.tolist() == ["height__height"]
    assert isinstance(clone(scaler).fit_transform(frame), np.ndarray)
    search.set_params(param_grid={"scale": Categorical([FeatureHasher()])})
    with pytest.raises(ValueError, match="set_output"):
        search.fit(frame)


@pytest.mark.parametrize("saved_frame", [False, True])
def test_loading_search_restores_its_transform_output(tmp_path, saved_frame):
    from sklearn.decomposition import PCA

    model = _small_search(
        GASearchCV,
        PCA(),
        param_grid={"n_components": Categorical([1])},
        cv=2,
    )
    saved = clone(model)
    if saved_frame:
        saved.set_output(transform="pandas")
    path = tmp_path / "transformer.pkl"
    saved.save(path)
    model.set_output(transform="default" if saved_frame else "pandas").load(path)
    X = load_diabetes(return_X_y=True)[0][:24, :2]
    result = clone(model).fit(X).transform(X)
    assert isinstance(result, pd.DataFrame) == saved_frame


def test_search_passes_dataframe_columns_to_a_pipeline_classifier():
    from sklearn.datasets import load_iris

    frame, labels = load_iris(return_X_y=True, as_frame=True)
    template = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=17))
    search = (
        _small_search(
            GASearchCV,
            template,
            param_grid={"decisiontreeclassifier__max_depth": Categorical([2])},
            cv=2,
        )
        .set_output(transform="pandas")
        .fit(frame, labels)
    )
    assert not hasattr(search, "transform")
    np.testing.assert_array_equal(search.best_estimator_[-1].feature_names_in_, frame.columns)
    native = clone(template).set_params(decisiontreeclassifier__max_depth=2)
    native.set_output(transform="pandas").fit(frame, labels)
    np.testing.assert_array_equal(search.predict(frame), native.predict(frame))
    search.set_params(
        estimator=DecisionTreeClassifier(random_state=17),
        param_grid={"max_depth": Categorical([2])},
    ).fit(frame, labels)
    assert not hasattr(search, "set_output")
    expected = DecisionTreeClassifier(random_state=17, max_depth=2).fit(frame, labels)
    np.testing.assert_array_equal(search.predict(frame), expected.predict(frame))


@pytest.mark.parametrize("named_template", [False, True])
def test_search_feature_name_availability_follows_the_winner(named_template):
    from sklearn.exceptions import NotFittedError
    from sklearn.preprocessing import FunctionTransformer

    search = GASearchCV(
        FunctionTransformer(feature_names_out="one-to-one" if named_template else None),
        param_grid={"feature_names_out": Categorical([None if named_template else "one-to-one"])},
        scoring=lambda estimator, X: 1.0,
        cv=2,
        population_size=2,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
    )
    assert hasattr(search, "get_feature_names_out") == named_template
    if named_template:
        with pytest.raises(NotFittedError):
            search.get_feature_names_out()
    search.fit(X_train[:16, :2])
    assert hasattr(search, "get_feature_names_out") != named_template


def test_search_requires_scorer_for_transformer_without_score():
    search = GASearchCV(StandardScaler(), param_grid={"with_mean": Categorical([False, True])})
    with pytest.raises(TypeError, match="score.*method"):
        search.fit(X_train[:16])


def test_search_hides_noncallable_output_naming_method():
    class UnnamedScaler(StandardScaler):
        get_feature_names_out = None

    search = GASearchCV(UnnamedScaler(), param_grid={"with_mean": Categorical([False, True])})
    assert not hasattr(search, "get_feature_names_out")


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("routed", [False, True])
def test_pipeline_predict_forwards_regression_uncertainty(search_type, routed):
    from sklearn import config_context
    from sklearn.exceptions import UnsetMetadataPassedError
    from sklearn.linear_model import BayesianRidge

    X, y = load_diabetes(return_X_y=True)
    options = (
        {"param_grid": {"fit_intercept": Categorical([True, False])}}
        if search_type is GASearchCV
        else {"max_features": 2}
    )
    with config_context(enable_metadata_routing=routed):
        estimator = BayesianRidge()
        if routed:
            estimator.set_predict_request(return_std="uncertainty")
        search = search_type(
            estimator,
            cv=2,
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=17,
            verbose=False,
            **options,
        )
        if routed:
            assert search.get_metadata_routing().consumes("predict", ["uncertainty"])
        pipeline = make_pipeline(StandardScaler(), search).fit(X[:64], y[:64])
        held_out = X[64:72]
        inputs = pipeline[0].transform(held_out)
        if search_type is GAFeatureSelectionCV:
            inputs = inputs[:, search.get_support()]
        mean, std = search.best_estimator_.predict(inputs, return_std=True)
        if routed:
            # Prediction requests can change on the fitted winner independently of the template.
            search.best_estimator_.set_predict_request(return_std=None)
            with pytest.raises(UnsetMetadataPassedError, match="return_std"):
                search.predict(pipeline[0].transform(held_out), return_std=True)
            search.best_estimator_.set_predict_request(return_std="held_out_std")
        predict_options = {"held_out_std": True} if routed else {"return_std": True}
        actual_mean, actual_std = pipeline.predict(held_out, **predict_options)
        np.testing.assert_allclose(actual_mean, mean)
        np.testing.assert_allclose(actual_std, std)
        with pytest.raises(TypeError, match="unexpected"):
            pipeline.predict(held_out, unexpected=True)
        if routed:
            search.set_params(refit=False)
            assert not search.get_metadata_routing().consumes(
                "predict", ["held_out_std", "uncertainty"]
            )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize(
    "method", ["predict_proba", "predict_log_proba", "decision_function", "score"]
)
def test_classifier_pipeline_routes_held_out_offsets(search_type, method):
    from sklearn import config_context
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    class Offset(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.n_features_in_ = X.shape[1]
            return self

        def transform(self, X, sample_weight=None):
            return X if sample_weight is None else X + sample_weight[:, None]

    X, y = make_classification(
        n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=8
    )
    options = (
        {"param_grid": {"logisticregression__C": Categorical([1.0])}}
        if search_type is GASearchCV
        else {}
    )
    with config_context(enable_metadata_routing=True):
        classifier = make_pipeline(
            Offset().set_transform_request(sample_weight="batch"),
            LogisticRegression(solver="liblinear", random_state=17).set_score_request(
                sample_weight=True
            ),
        )
        search = _small_search(search_type, classifier, cv=2, **options)
        if search_type is GAFeatureSelectionCV:
            search.set_score_request(sample_weight=True)
        pipeline = make_pipeline(search).fit(X[:-8], y[:-8])
        held_out = X[-8:]
        inputs = search.transform(held_out) if search_type is GAFeatureSelectionCV else held_out
        batch = np.linspace(10.0, 20.0, len(held_out))
        targets = (y[-8:],) if method == "score" else ()
        response = getattr(search.best_estimator_, method)
        expected = response(inputs, *targets, batch=batch)
        assert not np.allclose(expected, response(inputs, *targets))
        np.testing.assert_allclose(
            getattr(pipeline, method)(held_out, *targets, batch=batch), expected
        )


def test_wrong_get_item():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=False,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1),
            "average": Categorical([True, False]),
        },
        verbose=False,
        criteria="max",
    )
    with pytest.raises(Exception) as excinfo:
        value = evolved_estimator[0]
    assert (
        str(excinfo.value) == "This GASearchCV instance is not fitted yet. Call 'fit' with "
        "appropriate arguments before using this estimator."
    )


def test_iterator():
    clf = DecisionTreeClassifier()
    generations = 4
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=3,
        generations=generations,
        tournament_size=3,
        elitism=True,
        param_grid={
            "min_weight_fraction_leaf": Continuous(0, 0.5),
            "max_depth": Integer(2, 20),
            "max_leaf_nodes": Integer(2, 30),
        },
        verbose=False,
        n_jobs=-1,
    )
    evolved_estimator.fit(X_train, y_train)

    i = iter(evolved_estimator)
    assert next(i) == evolved_estimator[0]
    assert next(i) == evolved_estimator[1]


def test_wrong_algorithm():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=False,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1),
            "average": Categorical([True, False]),
        },
        verbose=False,
        criteria="max",
        algorithm="genetic",
    )
    with pytest.raises(Exception) as excinfo:
        evolved_estimator.fit(X_train, y_train)
    assert (
        str(excinfo.value)
        == "The algorithm genetic is not supported, please select one from ['eaSimple', 'eaMuPlusLambda', 'eaMuCommaLambda', 'eaDifferentialEvolution']"
    )


def test_no_param_grid():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    with pytest.raises(Exception) as excinfo:
        evolved_estimator = GASearchCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=12,
            generations=generations,
            tournament_size=3,
            elitism=False,
            verbose=False,
            criteria="max",
        )

    assert str(excinfo.value) == "param_grid can not be empty"


def test_invalid_param_grid_type():
    """An invalid param_grid value raises a clear, actionable error (issue #210)."""
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    with pytest.raises(ValueError, match=r"Invalid param_grid entry for 'alpha'"):
        GASearchCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=12,
            generations=8,
            tournament_size=3,
            elitism=False,
            verbose=False,
            criteria="max",
            param_grid={"alpha": [1e-4, 1]},  # should be Continuous(1e-4, 1)
        )


def test_expected_ga_multimetric():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }

    generations = 6
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring=scoring,
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=True,
        keep_top_k=4,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
            "average": Categorical([True, False]),
            "max_iter": Integer(700, 1000),
        },
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
        refit="accuracy",
    )

    evolved_estimator.fit(X_train, y_train)

    assert check_is_fitted(evolved_estimator) is None
    assert "l1_ratio" in evolved_estimator.best_params_
    assert "alpha" in evolved_estimator.best_params_
    assert "average" in evolved_estimator.best_params_
    assert len(evolved_estimator) == generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_test)) == len(X_test)
    assert evolved_estimator.score(X_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_proba(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_log_proba(X_test)) == len(X_test)
    assert evolved_estimator.score(X_test, y_test) == accuracy_score(
        y_test, evolved_estimator.predict(X_test)
    )
    assert bool(evolved_estimator.get_params())
    assert len(evolved_estimator.hof) == evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]

    cv_results_ = evolved_estimator.cv_results_
    cv_result_keys = set(cv_results_.keys())

    assert "param_l1_ratio" in cv_result_keys
    assert "param_alpha" in cv_result_keys
    assert "param_average" in cv_result_keys
    assert "std_fit_time" in cv_result_keys
    assert "mean_score_time" in cv_result_keys
    assert "params" in cv_result_keys

    for metric in scoring.keys():
        assert f"split0_test_{metric}" in cv_result_keys
        assert f"split1_test_{metric}" in cv_result_keys
        assert f"split2_test_{metric}" in cv_result_keys
        assert f"split0_train_{metric}" in cv_result_keys
        assert f"split1_train_{metric}" in cv_result_keys
        assert f"split2_train_{metric}" in cv_result_keys
        assert f"mean_test_{metric}" in cv_result_keys
        assert f"std_test_{metric}" in cv_result_keys
        assert f"rank_test_{metric}" in cv_result_keys
        assert f"mean_train_{metric}" in cv_result_keys
        assert f"std_train_{metric}" in cv_result_keys
        assert f"rank_train_{metric}" in cv_result_keys


def test_expected_ga_callable_score():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6
    scoring = make_scorer(accuracy_score)
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring=scoring,
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
            "average": Categorical([True, False]),
            "max_iter": Integer(700, 1000),
        },
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
    )

    evolved_estimator.fit(X_train, y_train)

    assert check_is_fitted(evolved_estimator) is None
    assert "l1_ratio" in evolved_estimator.best_params_
    assert "alpha" in evolved_estimator.best_params_
    assert "average" in evolved_estimator.best_params_
    assert len(evolved_estimator) == generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_test)) == len(X_test)
    assert evolved_estimator.score(X_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_proba(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_log_proba(X_test)) == len(X_test)
    assert evolved_estimator.score(X_test, y_test) == accuracy_score(
        y_test, evolved_estimator.predict(X_test)
    )
    assert bool(evolved_estimator.get_params())
    assert len(evolved_estimator.hof) == evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]

    cv_results_ = evolved_estimator.cv_results_
    cv_result_keys = set(cv_results_.keys())

    assert "param_l1_ratio" in cv_result_keys
    assert "param_alpha" in cv_result_keys
    assert "param_average" in cv_result_keys
    assert "split0_test_score" in cv_result_keys
    assert "split1_test_score" in cv_result_keys
    assert "split2_test_score" in cv_result_keys
    assert "split0_train_score" in cv_result_keys
    assert "split1_train_score" in cv_result_keys
    assert "split2_train_score" in cv_result_keys
    assert "mean_test_score" in cv_result_keys
    assert "std_test_score" in cv_result_keys
    assert "rank_test_score" in cv_result_keys
    assert "mean_train_score" in cv_result_keys
    assert "std_train_score" in cv_result_keys
    assert "rank_train_score" in cv_result_keys
    assert "std_fit_time" in cv_result_keys
    assert "mean_score_time" in cv_result_keys
    assert "params" in cv_result_keys


def test_expected_ga_schedulers():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6

    mutation_scheduler = ExponentialAdapter(initial_value=0.6, adaptive_rate=0.01, end_value=0.2)
    crossover_scheduler = InverseAdapter(initial_value=0.4, adaptive_rate=0.01, end_value=0.3)

    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        tournament_size=3,
        mutation_probability=mutation_scheduler,
        crossover_probability=crossover_scheduler,
        elitism=False,
        keep_top_k=4,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1, distribution="log-uniform"),
            "average": Categorical([True, False]),
            "max_iter": Integer(700, 1000),
        },
        warm_start_configs=[
            {"l1_ratio": 0.5, "alpha": 0.5, "average": False, "max_iter": 800},
            {"l1_ratio": 0.2, "alpha": 0.8, "average": True, "max_iter": 800},
        ],
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
    )

    evolved_estimator.fit(X_train, y_train)

    assert check_is_fitted(evolved_estimator) is None
    assert "l1_ratio" in evolved_estimator.best_params_
    assert "alpha" in evolved_estimator.best_params_
    assert "average" in evolved_estimator.best_params_
    assert len(evolved_estimator) == generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_test)) == len(X_test)
    assert evolved_estimator.score(X_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_proba(X_test)) == len(X_test)
    assert len(evolved_estimator.predict_log_proba(X_test)) == len(X_test)
    assert evolved_estimator.score(X_test, y_test) == accuracy_score(
        y_test, evolved_estimator.predict(X_test)
    )
    assert bool(evolved_estimator.get_params())
    assert len(evolved_estimator.hof) == evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]

    cv_results_ = evolved_estimator.cv_results_
    cv_result_keys = set(cv_results_.keys())

    assert "param_l1_ratio" in cv_result_keys
    assert "param_alpha" in cv_result_keys
    assert "param_average" in cv_result_keys
    assert "split0_test_score" in cv_result_keys
    assert "split1_test_score" in cv_result_keys
    assert "split2_test_score" in cv_result_keys
    assert "split0_train_score" in cv_result_keys
    assert "split1_train_score" in cv_result_keys
    assert "split2_train_score" in cv_result_keys
    assert "mean_test_score" in cv_result_keys
    assert "std_test_score" in cv_result_keys
    assert "rank_test_score" in cv_result_keys
    assert "mean_train_score" in cv_result_keys
    assert "std_train_score" in cv_result_keys
    assert "rank_train_score" in cv_result_keys
    assert "std_fit_time" in cv_result_keys
    assert "mean_score_time" in cv_result_keys
    assert "params" in cv_result_keys

    assert crossover_scheduler.current_value + mutation_scheduler.current_value <= 1


def test_checkpoint_functionality(tmp_path):
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    gen = 5
    evolved_estimator = GASearchCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=6,
        generations=gen,
        tournament_size=3,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-4, 1),
            "average": Categorical([True, False]),
        },
    )
    checkpoint_path = tmp_path / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(checkpoint_path=checkpoint_path)
    evolved_estimator.fit(X_train, y_train, callbacks=checkpoint)

    checkpoint_data = checkpoint.load()

    assert "estimator" in checkpoint_data["estimator_state"]
    assert "algorithm" in checkpoint_data["estimator_state"]
    assert "logbook" in checkpoint_data

    restored_estimator = GASearchCV(**checkpoint_data["estimator_state"])

    assert restored_estimator.algorithm == checkpoint_data["estimator_state"]["algorithm"]  # noqa

    assert len(checkpoint_data["logbook"]) == gen + 1

    restored_estimator.save(checkpoint_path)

    test_estimator = GASearchCV(
        clf,
        param_grid={
            "l1_ratio": Continuous(0, 1),
            "alpha": Continuous(1e-1, 1),
            "average": Categorical([False, True]),
        },
    )

    test_estimator.load(checkpoint_path)

    assert restored_estimator.algorithm == test_estimator.algorithm  # noqa
    assert restored_estimator.scoring == test_estimator.scoring  # noqa
    assert restored_estimator.generations == test_estimator.generations  # noqa


def test_checkpoint_resume_restores_fitness_cache(tmp_path):
    """Resuming from a checkpoint restores the fitness cache (#299).

    The cache lives under a separate ``runtime_state`` key (kept out of the
    constructor-compatible ``estimator_state``) so a resumed run reuses
    already-evaluated candidates instead of re-evaluating them.
    """
    import pickle

    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    checkpoint_path = str(tmp_path / "resume_checkpoint.pkl")

    def build():
        return GASearchCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=6,
            generations=3,
            param_grid={"alpha": Continuous(1e-4, 1)},
        )

    build().fit(X_train, y_train, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    with open(checkpoint_path, "rb") as f:
        checkpoint_data = pickle.load(f)
    assert "runtime_state" in checkpoint_data
    saved_cache = checkpoint_data["runtime_state"]["fitness_cache"]
    saved_counts = checkpoint_data["logbook"].select("cross_validate_calls")
    assert (
        saved_counts[-1] == checkpoint_data["runtime_state"]["fit_stats_"]["cross_validate_calls"]
    )
    assert isinstance(saved_cache, dict) and len(saved_cache) > 0

    # Inject a sentinel entry, then confirm a resumed run restores it. The
    # sentinel is never regenerated during fit, so its presence proves the
    # saved cache was reloaded onto the resumed estimator.
    sentinel_key = ("__resume_sentinel__",)
    saved_cache[sentinel_key] = {"fitness": (0.5,)}
    with open(checkpoint_path, "wb") as f:
        pickle.dump(checkpoint_data, f)

    resumed = build()
    resumed.fit(X_train, y_train, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    assert sentinel_key in resumed.fitness_cache
    counts = resumed.history["cross_validate_calls"]
    assert counts[: len(saved_counts)] == saved_counts
    assert counts == sorted(counts)
    assert counts[-1] == resumed.fit_stats_["cross_validate_calls"]


def test_checkpoint_resume_without_runtime_state_is_backward_compatible(tmp_path):
    """A pre-#299 checkpoint (no ``runtime_state``) still resumes cleanly (#299)."""
    import pickle

    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    checkpoint_path = str(tmp_path / "old_checkpoint.pkl")

    def build():
        return GASearchCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=6,
            generations=2,
            param_grid={"alpha": Continuous(1e-4, 1)},
        )

    build().fit(X_train, y_train, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    # Simulate an old checkpoint by dropping the runtime_state key.
    with open(checkpoint_path, "rb") as f:
        checkpoint_data = pickle.load(f)
    checkpoint_data.pop("runtime_state", None)
    for record in checkpoint_data["logbook"]:
        del record["cross_validate_calls"]
    with open(checkpoint_path, "wb") as f:
        pickle.dump(checkpoint_data, f)

    resumed = build()
    resumed.fit(X_train, y_train, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    # Resume must not crash and the estimator remains fitted/usable.
    assert isinstance(resumed.fitness_cache, dict)
    assert resumed.best_params_ is not None
    counts = resumed.history["cross_validate_calls"]
    assert counts[: len(checkpoint_data["logbook"])] == [None] * len(checkpoint_data["logbook"])
    assert counts[-1] == resumed.fit_stats_["cross_validate_calls"]


def test_random_state_makes_gasearch_reproducible():
    """A single random_state on the estimator should fully drive reproducibility,
    without callers seeding the global random / numpy RNGs themselves."""

    def run():
        search = GASearchCV(
            estimator=DecisionTreeClassifier(),
            cv=3,
            scoring="accuracy",
            random_state=42,
            param_grid={
                "max_depth": Integer(2, 15),
                "min_samples_leaf": Integer(1, 20),
                "max_features": Continuous(0.2, 1.0),
            },
            evolution_config=EvolutionConfig(population_size=8, generations=3),
            population_config=PopulationConfig(initializer="smart"),
            runtime_config=RuntimeConfig(n_jobs=1, verbose=False),
        )
        search.fit(X[:300], y[:300])
        return search.best_score_, search.best_params_

    first_score, first_params = run()
    second_score, second_params = run()

    assert first_score == second_score
    assert first_params == second_params


def test_gasearch_fit_with_groups_supports_group_kfold():
    """#338: fit(..., groups=...) enables group-aware CV splitters.

    Before groups support, materializing splits raised "The 'groups'
    parameter should not be None." for GroupKFold. Besides not crashing,
    every materialized split must keep train and test groups disjoint.
    """
    from sklearn.model_selection import GroupKFold

    groups = np.arange(X_train.shape[0]) % 5
    evolved_estimator = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        cv=GroupKFold(n_splits=3),
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 10), "min_samples_split": Integer(2, 10)},
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train, groups=groups)

    assert evolved_estimator.best_params_
    assert len(evolved_estimator._cv_splits) == 3
    for train_idx, test_idx in evolved_estimator._cv_splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))


def test_gasearch_final_selection_splits_use_groups():
    """#338: an explicit group-aware final_selection_cv receives groups too."""
    from sklearn.model_selection import GroupKFold

    groups = np.arange(X_train.shape[0]) % 4
    evolved_estimator = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        cv=GroupKFold(n_splits=2),
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 10), "min_samples_split": Integer(2, 10)},
        final_selection=True,
        final_selection_top_k=2,
        final_selection_cv=GroupKFold(n_splits=4),
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train, groups=groups)

    final_splits = evolved_estimator._final_selection_splits()
    assert len(final_splits) == 4
    for train_idx, test_idx in final_splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("grouped_search, aliased", [(False, True), (True, True), (False, False)])
def test_gasearch_routes_groups_within_outer_validation(backend, grouped_search, aliased):
    import warnings

    from sklearn import config_context
    from sklearn.model_selection import GroupKFold, cross_validate
    from sklearn.pipeline import make_pipeline

    if backend != "deap":
        pytest.importorskip(backend)
    outer_groups = np.repeat(np.arange(6), 6)
    rows = np.arange(len(outer_groups))
    inner_groups = rows % 6 if aliased else outer_groups
    samples = np.column_stack((rows, rows % 3))
    targets = rows % 2

    with config_context(enable_metadata_routing=True):
        search = GASearchCV(
            DecisionTreeClassifier(random_state=31),
            param_grid={"max_depth": Integer(1, 4), "min_samples_split": Integer(2, 4)},
            cv=GroupKFold(2) if grouped_search else 2,
            final_selection=True,
            final_selection_top_k=2,
            final_selection_cv=GroupKFold(3),
            optimizer_backend=backend,
            population_size=6,
            generations=0,
            random_state=31,
            n_jobs=1,
            verbose=False,
            error_score="raise",
        )
        params = {"groups": outer_groups}
        search.set_fit_request(callbacks=False)
        if aliased:
            search.set_fit_request(groups="inner_groups")
            params["inner_groups"] = inner_groups
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            result = cross_validate(
                make_pipeline(search),
                samples,
                targets,
                cv=GroupKFold(3),
                params=params,
                return_estimator=True,
                return_indices=True,
                error_score="raise",
            )

    assert not any("groups parameter is ignored" in str(item.message) for item in observed)
    for pipeline, train, test in zip(
        result["estimator"], result["indices"]["train"], result["indices"]["test"], strict=True
    ):
        fitted = pipeline.steps[-1][1]
        assert set(outer_groups[train]).isdisjoint(outer_groups[test])
        np.testing.assert_array_equal(fitted.groups_, inner_groups[train])
        if grouped_search:
            for search_train, search_test in fitted._cv_splits:
                assert set(inner_groups[train[search_train]]).isdisjoint(
                    inner_groups[train[search_test]]
                )
        assert fitted.fit_counts_["finalist_fold_fits"] == 6
        candidate = fitted.final_selection_results_["candidates"][0]
        expected = cross_val_score(
            clone(fitted.estimator).set_params(**candidate["params"]),
            samples[train],
            targets[train],
            cv=GroupKFold(3),
            groups=inner_groups[train],
            error_score="raise",
        )
        np.testing.assert_array_equal(candidate["cv_scores"], expected)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("grouped_stages", [True, False])
def test_nested_grid_search_receives_training_groups_at_each_stage(search_type, grouped_stages):
    from sklearn import config_context
    from sklearn.model_selection import GridSearchCV, GroupKFold

    rows = np.arange(48)
    groups = rows // 4
    X = np.column_stack([rows, rows + len(rows), rows + 2 * len(rows)])
    seen_sizes = set()

    class PatientGroupKFold(GroupKFold):
        def split(self, X, y=None, groups=None):
            np.testing.assert_array_equal(groups, (X[:, 0] % len(rows)) // 4)
            seen_sizes.add(len(X))
            yield from super().split(X, y, groups)

    inner = GridSearchCV(
        DecisionTreeClassifier(random_state=17),
        {"max_depth": [1, 2]},
        cv=PatientGroupKFold(2),
        n_jobs=1,
    )
    estimator = inner
    params = {}
    if search_type is GASearchCV:
        if grouped_stages:
            # Only the candidate replacing the original pipeline step requests groups.
            estimator = make_pipeline(DecisionTreeClassifier(random_state=17))
            params["param_grid"] = {"decisiontreeclassifier": Categorical([inner])}
        else:
            params["param_grid"] = {"estimator__max_depth": Integer(1, 2)}
    with config_context(enable_metadata_routing=True):
        search = _small_search(
            search_type,
            estimator,
            cv=GroupKFold(3) if grouped_stages else _UngroupedCV(3),
            final_selection=True,
            final_selection_top_k=1,
            final_selection_cv=GroupKFold(2) if grouped_stages else _UngroupedCV(),
            **params,
        )
        make_pipeline(search).fit(X, rows % 2, groups=groups)

    assert seen_sizes == {24, 32, 48}


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("splitter_kind", ["grouped", "opt_out", "inherited"])
def test_candidate_scorer_can_request_held_out_groups(search_type, splitter_kind):
    import warnings

    from sklearn import config_context
    from sklearn.metrics import make_scorer
    from sklearn.model_selection import GroupKFold

    groups = np.arange(48) // 4

    class OptionalGroupsCV(GroupKFold):
        def split(self, X, y=None, groups=None):
            if groups is None:
                yield from KFold(self.n_splits).split(X, y)
            else:
                yield from super().split(X, y, groups)

    class PatientKFold(KFold):
        pass

    def patient_range(y_true, y_pred, *, patients=None):
        np.testing.assert_array_equal(patients, y_true)
        return np.ptp(patients)

    with config_context(enable_metadata_routing=True):
        scorer = make_scorer(patient_range).set_score_request(patients="groups")
        cv = {
            "grouped": GroupKFold(3),
            "opt_out": OptionalGroupsCV(3).set_split_request(groups=False),
            "inherited": PatientKFold(3),
        }[splitter_kind]
        search = _small_search(
            search_type,
            DecisionTreeClassifier(random_state=17),
            scoring=scorer,
            cv=cv,
            **({"param_grid": {"max_depth": Integer(1, 3)}} if search_type is GASearchCV else {}),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="The groups parameter is ignored")
            make_pipeline(search).fit(X_train[:48], groups, groups=groups)
    expected_folds = (
        GroupKFold(3).split(groups, groups=groups)
        if splitter_kind == "grouped"
        else KFold(3).split(groups)
    )
    assert search.best_score_ == np.mean([np.ptp(groups[test]) for _, test in expected_folds])


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("splitter_base", [BaseCrossValidator, KFold])
def test_custom_group_aware_cv_preserves_its_training_boundaries(search_type, splitter_base):
    from functools import wraps

    from sklearn import config_context
    from sklearn.model_selection import GroupKFold

    class PatientCV(splitter_base):
        def get_n_splits(self, X=None, y=None, groups=None):
            return 3

        @wraps(splitter_base._iter_test_indices)
        def _iter_test_indices(self, X=None, y=None, groups=None):
            folds = KFold(3).split(X, y) if groups is None else GroupKFold(3).split(X, y, groups)
            for _, test in folds:
                yield test

    groups = np.tile(np.arange(6), 8)

    def count_patients(y_true, y_pred):
        return len(np.unique(y_true))

    with config_context(enable_metadata_routing=True):
        model = _small_search(
            search_type,
            DecisionTreeClassifier(random_state=17),
            scoring=make_scorer(count_patients),
            cv=PatientCV(),
            **({"param_grid": {"max_depth": Integer(1, 2)}} if search_type is GASearchCV else {}),
        ).fit(X_train[:48], groups, groups=groups)
    assert model.best_score_ == 2


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_search_and_finalists_can_request_separate_group_aliases(search_type):
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold

    rows = np.arange(48)
    X = np.column_stack([rows, rows + 48, rows + 96])
    patients = rows // 4
    visits = rows % 6

    def patient_score(y_true, y_pred, *, groups=None):
        np.testing.assert_array_equal(groups, patients[y_true])
        return np.mean(y_true**2)

    with config_context(enable_metadata_routing=True):
        search = _small_search(
            search_type,
            DecisionTreeClassifier(random_state=17),
            scoring=make_scorer(patient_score).set_score_request(groups="patients"),
            cv=GroupKFold(3).set_split_request(groups="patients"),
            final_selection=True,
            final_selection_top_k=1,
            final_selection_cv=GroupKFold(2).set_split_request(groups="visits"),
            **({"param_grid": {"max_depth": Integer(1, 2)}} if search_type is GASearchCV else {}),
        )
        make_pipeline(search).fit(X, rows, patients=patients, visits=visits)

    for fold, (_, test) in enumerate(GroupKFold(3).split(X, groups=patients)):
        np.testing.assert_allclose(
            search.cv_results_[f"split{fold}_test_score"], np.mean(rows[test] ** 2)
        )
    expected = [np.mean(rows[test] ** 2) for _, test in GroupKFold(2).split(X, groups=visits)]
    np.testing.assert_allclose(
        search.final_selection_results_["candidates"][0]["cv_scores"], expected
    )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("nested", [True, False])
def test_splitter_metadata_follows_training_rows_in_an_outer_pipeline(search_type, nested):
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold, cross_validate
    from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, process_routing

    class VisitCV(GroupKFold):
        def split(self, X, y=None, groups=None, *, visits=None):
            np.testing.assert_array_equal(visits, y % 6)
            if nested:
                np.testing.assert_array_equal(groups, y % 8)
            yield from super().split(X, y, groups=visits)

    class NestedCV:
        def __init__(self, splitter):
            self.splitter = splitter

        def get_metadata_routing(self):
            return MetadataRouter(owner="NestedCV").add(
                splitter=self.splitter,
                method_mapping=MethodMapping().add(caller="split", callee="split"),
            )

        def split(self, X, y=None, **params):
            routed = process_routing(self, "split", **params)
            yield from self.splitter.split(X, y, **routed.splitter.split)

    rows = np.arange(48)
    X = np.column_stack([rows, 2 * rows, 3 * rows])
    with config_context(enable_metadata_routing=True):
        cv = VisitCV(2).set_split_request(visits="visit_ids", groups=nested)
        search = _small_search(
            search_type,
            (
                StandardScaler()
                if search_type is GASearchCV
                else DecisionTreeRegressor(random_state=17)
            ),
            scoring=lambda estimator, X, y: float(len(y)),
            cv=NestedCV(cv) if nested else cv,
            **(
                {"param_grid": {"with_std": Categorical([True])}}
                if search_type is GASearchCV
                else {}
            ),
        )
        metadata = {"groups": rows // 4, "visit_ids": rows % 6}
        if nested:
            search.set_fit_request(groups="inner_groups")
            metadata["inner_groups"] = rows % 8
        result = cross_validate(
            make_pipeline(search, DecisionTreeRegressor(random_state=17)),
            X,
            rows,
            cv=GroupKFold(3),
            params=metadata,
            scoring="neg_mean_absolute_error",
            error_score="raise",
        )
    assert np.isfinite(result["test_score"]).all()


def test_replaced_pipeline_step_uses_native_default_score_requests():
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold

    class GroupScoreTree(DecisionTreeClassifier):
        def score(self, X, y, sample_weight=None, groups=None):
            if groups is None:
                return 0.0
            np.testing.assert_array_equal(groups, X[:, 0] // 4)
            return 1.0

    rows = np.arange(48)
    X, y, groups = rows[:, None], rows % 2, rows // 4
    with config_context(enable_metadata_routing=True):
        candidate = GroupScoreTree(random_state=17).set_score_request(groups=True)
        template = make_pipeline(DecisionTreeClassifier(random_state=17))
        search = _small_search(
            GASearchCV,
            template,
            param_grid={"decisiontreeclassifier": Categorical([candidate])},
            cv=GroupKFold(3),
        ).fit(X, y, groups=groups)
        expected = cross_val_score(
            clone(template).set_params(decisiontreeclassifier=candidate),
            X,
            y,
            cv=GroupKFold(3),
            params={"groups": groups},
            error_score="raise",
        )
    assert search.best_score_ == expected.mean()


def test_refitted_pipeline_routes_default_score_to_the_replacement_regressor():
    from sklearn import config_context
    from sklearn.dummy import DummyRegressor

    X = np.arange(24).reshape(-1, 1)
    y = X[:, 0] ** 2
    X_test, y_test = X[-5:], y[-5:]
    weights = np.arange(1, 6)
    with config_context(enable_metadata_routing=True):
        template = DummyRegressor().set_score_request(sample_weight="template_weight")
        winner = DummyRegressor(strategy="median").set_score_request(sample_weight=True)
        search = _small_search(
            GASearchCV,
            make_pipeline(template),
            param_grid={"dummyregressor": Categorical([winner])},
            cv=2,
        )
        pipeline = make_pipeline(search).fit(X[:-5], y[:-5])
        search.set_params(scoring="r2")
        expected = (
            make_pipeline(clone(winner))
            .fit(X[:-5], y[:-5])
            .score(X_test, y_test, sample_weight=weights)
        )
        assert pipeline.score(X_test, y_test, sample_weight=weights) == pytest.approx(expected)
        with pytest.raises(TypeError, match="template_weight"):
            pipeline.score(X_test, y_test, template_weight=weights)

        # The next fit can have a different template with its own CV score request.
        new_regressor = DummyRegressor().set_score_request(sample_weight="cv_weight")
        search.set_params(
            estimator=new_regressor, scoring=None, param_grid={"strategy": Categorical(["mean"])}
        )
        cv_weight = np.arange(1, len(X) + 1)
        pipeline.fit(X, y, cv_weight=cv_weight)
        expected_folds = cross_val_score(new_regressor, X, y, cv=2, params={"cv_weight": cv_weight})
        assert search.best_score_ == pytest.approx(expected_folds.mean())


def test_default_anomaly_score_keeps_its_weights_after_changing_the_template():
    from sklearn import config_context
    from sklearn.cluster import KMeans

    X = np.arange(32).reshape(-1, 1)
    held_out = np.array([[3.5], [21.5], [26.0], [10.5]])
    weights = np.arange(1, 5)
    with config_context(enable_metadata_routing=True):
        search = _small_search(
            GASearchCV,
            IsolationForest(random_state=17),
            param_grid={"n_estimators": Categorical([3])},
            cv=2,
        ).fit(X[:-8])
        search.set_params(
            estimator=KMeans(n_clusters=2), param_grid={"n_clusters": Categorical([2])}
        )
        predictions = search.best_estimator_.score_samples(held_out)
        expected = np.average(predictions, weights=weights)
        assert expected != pytest.approx(predictions.mean())
        assert make_pipeline(search).score(held_out, sample_weight=weights) == pytest.approx(
            expected
        )


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_nested_search_rejects_group_labels_matching_only_one_fold(search_type):
    from sklearn import config_context
    from sklearn.model_selection import GridSearchCV, GroupKFold

    inner = GridSearchCV(DecisionTreeClassifier(), {"max_depth": [1]}, cv=GroupKFold(2))
    search = _small_search(
        search_type,
        inner,
        cv=2,
        refit=False,
        **(
            {"param_grid": {"estimator__max_depth": Integer(1, 2)}}
            if search_type is GASearchCV
            else {}
        ),
    )
    with (
        config_context(enable_metadata_routing=True),
        pytest.raises(ValueError, match="inconsistent"),
    ):
        make_pipeline(search).fit(X_train[:48], y_train[:48], groups=np.arange(24))


def test_gasearch_pipeline_keeps_implicit_group_splitter_request():
    from sklearn import config_context
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline

    groups = np.arange(48) % 6
    samples = X_train[: len(groups)]
    targets = y_train[: len(groups)]
    search = GASearchCV(
        DecisionTreeClassifier(random_state=31),
        param_grid={"max_depth": Integer(1, 4), "min_samples_split": Integer(2, 4)},
        cv=GroupKFold(2),
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    )
    with config_context(enable_metadata_routing=True):
        make_pipeline(search).fit(samples, targets, groups=groups)
    for train, test in search._cv_splits:
        assert set(groups[train]).isdisjoint(groups[test])


@pytest.mark.parametrize("grouped_stage", ["search", "finalists", "outer"])
@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_search_respects_explicit_unset_groups_in_pipeline(grouped_stage, search_type):
    from sklearn import config_context
    from sklearn.exceptions import UnsetMetadataPassedError
    from sklearn.model_selection import GroupKFold, cross_validate

    groups = np.arange(48) % 6
    search = search_type(
        DecisionTreeClassifier(random_state=31),
        cv=GroupKFold(2) if grouped_stage == "search" else 2,
        final_selection=grouped_stage == "finalists",
        final_selection_cv=GroupKFold(3),
        population_size=2,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
        **({"param_grid": {"max_depth": Integer(1, 2)}} if search_type is GASearchCV else {}),
    )
    with config_context(enable_metadata_routing=True):
        search.set_fit_request(groups=None)
        with pytest.raises(UnsetMetadataPassedError, match="groups"):
            cross_validate(
                make_pipeline(search),
                X_train[:48],
                y_train[:48],
                cv=GroupKFold(2),
                params={"groups": groups},
                error_score="raise",
            )


def test_fit_without_groups_keeps_old_style_custom_cv_working():
    """A custom splitter written without a groups argument must keep working
    when no groups are passed (groups is only forwarded when given).
    """

    class OldStyleCV:
        def split(self, X, y=None):
            n = len(X)
            half = n // 2
            yield np.arange(half), np.arange(half, n)
            yield np.arange(half, n), np.arange(half)

        def get_n_splits(self, X=None, y=None):
            return 2

    evolved_estimator = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        cv=OldStyleCV(),
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 8), "min_samples_split": Integer(2, 8)},
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train)

    assert evolved_estimator.n_splits_ == 2
    assert len(evolved_estimator._cv_splits) == 2


def test_final_selection_cv_without_groups_still_splits():
    """An explicit final_selection_cv with no groups uses the plain split path."""
    evolved_estimator = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 8), "min_samples_split": Integer(2, 8)},
        final_selection=True,
        final_selection_top_k=2,
        final_selection_cv=3,
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train)

    final_splits = evolved_estimator._final_selection_splits()
    assert len(final_splits) == 3
    assert evolved_estimator.best_params_


def test_gasearch_forwards_sample_weight_to_candidate_cv_and_refit():
    """#339: fit(..., sample_weight=...) reaches candidate CV fits and the refit.

    A recording estimator captures the sample_weight length of every fit call:
    candidate CV fits must receive per-fold slices (smaller than n_samples),
    and the final refit must receive the full weight vector.
    """
    recorded = []

    class WeightRecordingTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            recorded.append(None if sample_weight is None else len(sample_weight))
            return super().fit(X, y, sample_weight=sample_weight)

    n_samples = X_train.shape[0]
    weights = np.linspace(0.5, 1.5, n_samples)
    evolved_estimator = GASearchCV(
        WeightRecordingTree(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 10), "min_samples_split": Integer(2, 10)},
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train, sample_weight=weights)

    assert recorded, "no fit calls were recorded"
    # Every single fit (candidate folds and refit) received weights.
    assert all(length is not None for length in recorded)
    # Candidate CV fits get per-fold slices, strictly smaller than n_samples.
    assert all(length < n_samples for length in recorded[:-1])
    # The final refit gets the full, unsliced weight vector.
    assert recorded[-1] == n_samples


def test_gasearch_final_selection_scoring_receives_fit_params():
    """#339: final-selection candidate re-scoring forwards fit params too."""
    recorded = []

    class WeightRecordingTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            recorded.append(sample_weight is not None)
            return super().fit(X, y, sample_weight=sample_weight)

    weights = np.ones(X_train.shape[0])
    evolved_estimator = GASearchCV(
        WeightRecordingTree(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 10), "min_samples_split": Integer(2, 10)},
        final_selection=True,
        final_selection_top_k=2,
        final_selection_cv=3,
        verbose=False,
    )

    evolved_estimator.fit(X_train, y_train, sample_weight=weights)

    # Search CV fits + final-selection re-scoring fits + refit: all weighted.
    assert recorded and all(recorded)


def test_gasearch_unsupported_fit_param_raises_clearly():
    """#364: an unsupported fit param must fail up front with a clear message.

    The message names the offending metadata and the wrapped estimator, and the
    error is raised before the search runs (not deep inside cross-validation).
    """
    evolved_estimator = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"max_depth": Integer(2, 10), "min_samples_split": Integer(2, 10)},
        error_score="raise",
        verbose=False,
    )

    with pytest.raises(TypeError) as excinfo:
        evolved_estimator.fit(X_train, y_train, not_a_real_fit_param=np.ones(X_train.shape[0]))

    message = str(excinfo.value)
    assert "not_a_real_fit_param" in message
    assert "DecisionTreeClassifier" in message
    # Failed up front, so the search never populated a logbook.
    assert not hasattr(evolved_estimator, "logbook")


def test_gasearch_pipeline_feature_names_follow_the_refitted_estimator():
    frame = pd.DataFrame(X_train[:48, :2], columns=["right", "left"])
    target = y_train[:48]
    pipeline = make_pipeline(StandardScaler(), DecisionTreeRegressor(random_state=0))
    search = GASearchCV(
        pipeline,
        param_grid={"decisiontreeregressor__max_depth": Integer(1, 2)},
        cv=2,
        population_size=2,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
    )

    search.fit(frame, target)
    np.testing.assert_array_equal(search.feature_names_in_, frame.columns)
    search.fit(frame.to_numpy(), target)
    assert not hasattr(search, "feature_names_in_")
    search.set_params(estimator__standardscaler="passthrough").fit(frame, target)
    assert not hasattr(search.best_estimator_, "feature_names_in_")
    assert not hasattr(search, "feature_names_in_")
    search.set_params(
        estimator=DecisionTreeRegressor(random_state=0), param_grid={"max_depth": Integer(1, 2)}
    )
    search.fit(frame, target)
    np.testing.assert_array_equal(search.feature_names_in_, frame.columns)
    search.set_params(refit=False).fit(frame, target)
    assert not hasattr(search, "feature_names_in_")


def test_gasearch_pipeline_routed_fit_param_is_not_falsely_rejected():
    """#364: a Pipeline forwards ``step__param``; the up-front check must not
    reject it, since Pipeline.fit takes ``**params`` and validates at fit time."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=0))])
    evolved_estimator = GASearchCV(
        pipe,
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        param_grid={"clf__max_depth": Integer(2, 10)},
        verbose=False,
    )

    # Should run cleanly: clf__sample_weight is a valid routed metadata key.
    evolved_estimator.fit(X_train, y_train, clf__sample_weight=np.ones(X_train.shape[0]))
    assert hasattr(evolved_estimator, "best_estimator_")


def test_custom_dimension_does_not_trigger_finite_exhaustion():
    from ..space.base import BaseDimension

    class CustomDepth(BaseDimension):
        def sample(self):
            return 2

    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={"max_depth": CustomDepth()},
        cv=2,
        n_jobs=1,
        population_size=4,
        generations=1,
        crossover_probability=0.0,
        mutation_probability=0.0,
        verbose=False,
        random_state=0,
    ).fit(np.arange(48).reshape(24, 2), np.tile([0, 1], 12))
    assert search.best_params_ == {"max_depth": 2}
    assert len(search.history["gen"]) == 2
    assert not search.search_space_exhausted_


@pytest.mark.parametrize("weighted", [False, True])
def test_smart_initialization_explores_independent_categories(weighted):
    def interaction_score(model, X, y):
        return float(model.criterion == "gini" and model.splitter == "random")

    search = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "criterion": (
                Categorical(["gini", "entropy", "log_loss"], priors=[0.75, 0.25, 0])
                if weighted
                else Categorical(["gini", "entropy"])
            ),
            "splitter": Categorical(["best", "random"], priors=[0.25, 0.75] if weighted else None),
            "ccp_alpha": Continuous(0.001, 0.01),
        },
        scoring=interaction_score,
        cv=2,
        population_size=24,
        generations=0,
        random_state=42,
        n_jobs=1,
        verbose=False,
    )
    repeated = clone(search)
    search.fit(X_train[:40], y_train[:40])
    params = search.cv_results_["params"]
    assert search.best_score_ == 1
    assert {(p["criterion"], p["splitter"]) for p in params} == {
        (criterion, splitter)
        for criterion in ("gini", "entropy")
        for splitter in ("best", "random")
    }
    assert sum(p["criterion"] == "gini" for p in params) == (18 if weighted else 12)
    assert sum(p["splitter"] == "random" for p in params) == (18 if weighted else 12)
    repeated.fit(X_train[:40], y_train[:40])
    assert repeated.cv_results_["params"] == params


@pytest.mark.parametrize(
    "priors",
    [None, [0] * 16 + [0.25] * 4, [0.0625] * 16 + [0] * 4, [0.0625] * 8 + [0] * 11 + [0.5]],
)
def test_smart_initialization_samples_beyond_category_prefix(priors):
    template = GASearchCV(
        DecisionTreeClassifier(random_state=0),
        param_grid={
            "max_features": Categorical(list(range(1, 21)), priors=priors),
            "ccp_alpha": Continuous(0.001, 0.01),
        },
        scoring=lambda model, X, y: float(model.max_features),
        cv=2,
        population_size=4,
        generations=0,
        random_state=42,
        n_jobs=1,
        verbose=False,
    )
    from collections import Counter

    counts = Counter()
    for seed in range(20):
        search = clone(template).set_params(random_state=seed).fit(X_train[:40], y_train[:40])
        selected = [p["max_features"] for p in search.cv_results_["params"]]
        assert search.best_score_ > 4
        if priors and priors[-1] == 0.5:
            assert selected.count(20) == 2
            assert len(set(selected)) == 3
        else:
            assert len(set(selected)) == 4
        counts.update(selected)
    expected = {i for i, weight in enumerate(priors, 1) if weight} if priors else set(range(1, 21))
    assert set(counts) == expected


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize("size", [1, 2])
def test_saturated_initial_population_avoids_impossible_unique_sampling(monkeypatch, kind, size):
    import random

    calls = 0
    original = Integer.sample if kind == "parameters" else random.sample

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(Integer if kind == "parameters" else random, "sample", counted_sample)
    common = dict(
        population_size=12,
        generations=0,
        random_state=17,
        cv=2,
        n_jobs=1,
        verbose=False,
        scoring="accuracy",
    )
    model = DecisionTreeClassifier(random_state=17)
    search = (
        GASearchCV(model, param_grid={"max_depth": Integer(1, size)}, **common)
        if kind == "parameters"
        else genetic_search.GAFeatureSelectionCV(model, max_features=1, **common)
    )
    data = X_train[:40, :size]
    search.fit(data, y_train[:40])
    assert search.fit_stats_["cross_validate_calls"] == size
    assert search.history["population_size"] == [12]
    assert calls <= 12
    assert search.predict(data).shape == (40,)


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize(
    "choices,warm_start",
    [
        ({"criterion": ["gini", "entropy", "log_loss"]}, {}),
        ({"criterion": ["gini", "entropy", "log_loss"]}, {"criterion": "entropy"}),
        (
            {"criterion": ["gini", "entropy", "log_loss"], "splitter": ["best", "random"]},
            {"criterion": "entropy", "splitter": "random"},
        ),
        ({"imputer__missing_values": [pd.NA, -99]}, {}),
    ],
    ids=["no-seed", "one-zero-weight-axis", "two-zero-weight-axes", "pandas-missing-marker"],
)
def test_zero_prior_categories_do_not_trigger_impossible_draws(
    monkeypatch, use_cache, choices, warm_start
):
    calls = 0
    sample = Categorical.sample

    def counted_sample(dimension):
        nonlocal calls
        calls += 1
        return sample(dimension)

    monkeypatch.setattr(Categorical, "sample", counted_sample)
    grid = {
        name: Categorical(values, priors=[1] + [0] * (len(values) - 1))
        for name, values in choices.items()
    }
    default = {name: values[0] for name, values in choices.items()}
    tree = DecisionTreeClassifier(random_state=17)
    estimator = (
        Pipeline([("imputer", SimpleImputer(missing_values=pd.NA)), ("tree", tree)])
        if "imputer__missing_values" in choices
        else tree
    )
    search = GASearchCV(
        estimator,
        param_grid=grid,
        warm_start_configs=[warm_start] * 2 if warm_start else [],
        population_size=12,
        generations=0,
        random_state=17,
        cv=2,
        n_jobs=1,
        verbose=False,
        use_cache=use_cache,
        error_score="raise",
    ).fit(X_train[:40], y_train[:40])
    prefix = [warm_start, default] if warm_start else [default]
    assert search.cv_results_["params"] == prefix + [default] * (12 - len(prefix))
    assert search.fit_stats_["cross_validate_calls"] == (len(prefix) if use_cache else 12)
    assert not search.search_space_exhausted_
    assert calls == (12 - len(prefix)) * len(grid)


def test_zero_weight_seeds_do_not_hide_reachable_categorical_combinations():
    search = GASearchCV(
        DecisionTreeClassifier(criterion="log_loss", splitter="random", random_state=17),
        param_grid={
            "criterion": Categorical(["gini", "entropy", "log_loss"], priors=[0.5, 0.5, 0]),
            "splitter": Categorical(["best", "random"]),
        },
        warm_start_configs=[{"criterion": "log_loss", "splitter": "best"}],
        population_size=8,
        generations=0,
        random_state=17,
        cv=2,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    ).fit(X_train[:40], y_train[:40])
    pairs = [(row["criterion"], row["splitter"]) for row in search.cv_results_["params"]]
    assert pairs[:2] == [("log_loss", "best"), ("log_loss", "random")]
    assert set(pairs[2:6]) == {
        (criterion, splitter)
        for criterion in ("gini", "entropy")
        for splitter in ("best", "random")
    }


def test_feature_population_stays_full_when_retries_only_draw_one_mask(monkeypatch):
    import random

    monkeypatch.setattr(random, "sample", lambda values, k: list(values)[:k])
    search = genetic_search.GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        population_size=12,
        max_features=1,
        generations=0,
        cv=2,
        n_jobs=1,
        random_state=17,
        verbose=False,
    ).fit(X_train[:40, :2], y_train[:40])
    assert search.fit_stats_["cross_validate_calls"] == 1
    assert search.history["population_size"] == [12]
    assert search.history["unique_individuals"] == [1]


@pytest.mark.parametrize("kind,seed", [("parameters", 1), ("features", 3)])
def test_initial_population_keeps_sampling_until_finite_coverage(kind, seed):
    from sklearn.datasets import load_iris

    data, target = load_iris(return_X_y=True)
    common = dict(
        population_size=8, generations=0, random_state=seed, cv=2, n_jobs=1, verbose=False
    )
    model = DecisionTreeClassifier(random_state=0)
    search = (
        GASearchCV(
            model,
            param_grid={"max_depth": Integer(1, 3), "min_samples_leaf": Integer(1, 2)},
            **common,
        )
        if kind == "parameters"
        else genetic_search.GAFeatureSelectionCV(model, max_features=2, **common)
    )
    search.fit(data[:, :3], target)
    assert search.fit_stats_["cross_validate_calls"] == 6
    assert search.search_space_exhausted_
    assert search.history["population_size"] == [8]


@pytest.mark.parametrize("kind", ["parameters", "features", "custom", "continuous"])
def test_initial_population_retains_retries_without_proven_capacity(monkeypatch, kind):
    import random
    from ..space.base import BaseDimension

    calls = 0

    class CustomDepth(BaseDimension):
        def sample(self):
            return 1

    dimension = (
        CustomDepth()
        if kind == "custom"
        else Continuous(0.0, np.nextafter(0.0, 1.0)) if kind == "continuous" else Integer(1, 1)
    )
    owner = random if kind == "features" else type(dimension)
    original = owner.sample

    def counted_sample(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, "sample", counted_sample)
    common = dict(
        population_size=12,
        generations=0,
        random_state=17,
        cv=2,
        n_jobs=1,
        verbose=False,
        use_cache=kind in ("custom", "continuous"),
    )
    model = DecisionTreeClassifier(random_state=17)
    search = (
        genetic_search.GAFeatureSelectionCV(model, max_features=1, **common)
        if kind == "features"
        else GASearchCV(
            model,
            param_grid={"ccp_alpha" if kind == "continuous" else "max_depth": dimension},
            **common,
        )
    )
    search.fit(X_train[:40, :1], y_train[:40])
    assert calls >= 240
    assert search.history["population_size"] == [12]
    assert not search.search_space_exhausted_


@pytest.mark.parametrize("kind", ["parameters", "integer", "features"])
def test_refit_preserves_constructor_estimator_and_postfit_clone(kind, tmp_path):
    from sklearn.datasets import load_iris
    from sklearn.exceptions import NotFittedError
    from sklearn.linear_model import LogisticRegression

    data, target = load_iris(return_X_y=True)
    model = LogisticRegression(C=1, max_iter=200, random_state=0)
    original_params = model.get_params(deep=True)
    common = dict(population_size=4, generations=1, cv=2, random_state=17, n_jobs=1, verbose=False)
    search = (
        GASearchCV(
            model,
            param_grid=(
                {"C": Continuous(0.01, 0.1)}
                if kind == "parameters"
                else {"max_iter": Integer(250, 500)}
            ),
            **common,
        )
        if kind != "features"
        else genetic_search.GAFeatureSelectionCV(model, max_features=2, **common)
    )
    search.fit(data, target)
    assert search.estimator is model
    assert model.get_params(deep=True) == original_params
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    assert search.best_estimator_ is not model
    selected = data if kind != "features" else search.transform(data)
    for method in ["predict", "predict_proba", "predict_log_proba", "decision_function"]:
        np.testing.assert_allclose(
            getattr(search, method)(data), getattr(search.best_estimator_, method)(selected)
        )
    assert search.score(data, target) == search.best_estimator_.score(selected, target)
    assert search[0]["gen"] == 0
    repeated = clone(search).fit(data, target)
    np.testing.assert_allclose(
        repeated.cv_results_["mean_test_score"], search.cv_results_["mean_test_score"]
    )
    if kind != "features":
        assert repeated.cv_results_["params"] == search.cv_results_["params"]
    else:
        np.testing.assert_array_equal(repeated.support_, search.support_)
    saved = tmp_path / "search.pkl"
    search.save(saved)
    restored = clone(search)
    restored.load(saved)
    np.testing.assert_array_equal(restored.predict(data), search.predict(data))


@pytest.mark.parametrize("final_selection", [False, True])
def test_refit_clones_estimator_valued_hyperparameters(final_selection):
    from sklearn.pipeline import Pipeline
    from sklearn.exceptions import NotFittedError

    choices = [DecisionTreeClassifier(max_depth=depth, random_state=0) for depth in (2, 3)]

    def depth_score(estimator, X, y):
        # The explicit finalist folds reverse the ranking, exercising winner insertion.
        return estimator["model"].max_depth * (1 if len(X) == 10 else -1)

    search = GASearchCV(
        Pipeline([("model", DecisionTreeClassifier(random_state=1))]),
        param_grid={
            "model": Categorical(choices),
            "model__min_samples_split": Integer(3, 4),
        },
        warm_start_configs=[
            {"model": choice, "model__min_samples_split": value}
            for choice in choices
            for value in (3, 4)
        ],
        final_selection=final_selection,
        final_selection_top_k=4,
        final_selection_cv=4,
        keep_top_k=4,
        population_size=4,
        generations=0,
        cv=2,
        scoring=depth_score,
        n_jobs=1,
        verbose=False,
        random_state=17,
    ).fit(X_train[:40], y_train[:40])
    assert search.best_params_["model"] is choices[int(final_selection)]
    for candidate in choices:
        assert candidate.min_samples_split == 2
        with pytest.raises(NotFittedError):
            check_is_fitted(candidate)
    assert (
        search.best_estimator_["model"].min_samples_split
        == search.best_params_["model__min_samples_split"]
    )
    assert all(search.best_estimator_["model"] is not choice for choice in choices)
    archive = [
        (params["model"].max_depth, params["model__min_samples_split"])
        for params in search.hof.values()
    ]
    assert set(archive) == {(2, 3), (2, 4), (3, 3), (3, 4)}
    assert len(archive) == 4
    assert archive[0] == (
        search.best_params_["model"].max_depth,
        search.best_params_["model__min_samples_split"],
    )
    if final_selection:
        assert search.final_selection_results_["changed"]
    assert search.predict(X_train[:40]).shape == (40,)


@pytest.mark.parametrize(
    "algorithm", ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda", "eaDifferentialEvolution"]
)
@pytest.mark.parametrize("cloned", [False, True])
def test_estimator_categories_preserve_parent_inheritance(algorithm, cloned, monkeypatch):
    from sklearn.datasets import load_iris
    from sklearn.pipeline import Pipeline

    data, target = load_iris(return_X_y=True)
    cv_calls = []
    original_cross_validate = genetic_search.cross_validate

    def tracked_cross_validate(*args, **kwargs):
        cv_calls.append(args[0].get_params())
        return original_cross_validate(*args, **kwargs)

    monkeypatch.setattr(genetic_search, "cross_validate", tracked_cross_validate)

    class LocalTree(DecisionTreeClassifier):
        pass

    tree_class = LocalTree if cloned else DecisionTreeClassifier
    parent = tree_class(max_depth=1, random_state=0)
    other = tree_class(max_depth=3, random_state=0)
    search = GASearchCV(
        Pipeline([("model", DecisionTreeClassifier(random_state=0))]),
        param_grid={
            "model": Categorical([parent, other]),
            "model__min_samples_split": Integer(2, 100),
        },
        warm_start_configs=[
            {"model": parent, "model__min_samples_split": value} for value in range(2, 6)
        ],
        population_size=4,
        keep_top_k=4,
        generations=2,
        cv=2,
        n_jobs=1,
        verbose=False,
        random_state=0,
        algorithm=algorithm,
        diversity_control=False,
        crossover_probability=1,
        mutation_probability=0,
    )
    if cloned:
        search = clone(search)
    search.fit(data, target)
    assert {params["model"].max_depth for params in search.cv_results_["params"]} == {1}
    assert all(choice.min_samples_split == 2 for choice in search.param_grid["model"].choices)
    # Crossover alone cannot invent a new numeric allele; cached parents suffice.
    if algorithm != "eaDifferentialEvolution":
        assert len(cv_calls) == 4
        assert search.fit_stats_["cross_validate_calls"] == 4
    retained = [
        (params["model"].max_depth, params["model__min_samples_split"])
        for params in search.hof.values()
    ]
    assert len(set(retained)) == len(retained)
    assert search.predict(data).shape == target.shape


@pytest.mark.parametrize("kind", ["gasearch", "features"])
@pytest.mark.parametrize(
    "algorithm,n_jobs,backend,phase,use_cache",
    [
        (algorithm, n_jobs, "population", phase, use_cache)
        for algorithm, n_jobs in [
            ("eaSimple", 1),
            ("eaMuPlusLambda", 1),
            ("eaMuCommaLambda", 1),
            ("eaDifferentialEvolution", 1),
            ("eaMuPlusLambda", 2),
        ]
        for phase in ("initial", "later")
        for use_cache in (False, True)
    ]
    + [("eaMuPlusLambda", n_jobs, "population", "refinement", False) for n_jobs in (1, 2)]
    + [("eaMuPlusLambda", 2, "cv", phase, True) for phase in ("initial", "later")]
    + [("eaMuPlusLambda", n_jobs, "population", "setup", True) for n_jobs in (1, 2)],
)
def test_timer_stops_candidate_batches_with_valid_results(
    kind, phase, use_cache, algorithm, n_jobs, backend, monkeypatch
):
    from threading import Lock
    from sklearn.datasets import load_iris
    from sklearn_genetic import GAFeatureSelectionCV
    from sklearn_genetic.callbacks import early_stoppers

    data, target = load_iris(return_X_y=True)
    ticks = [0]
    observed = []
    lock = Lock()
    seconds_per_candidate = 6 if phase == "initial" else 2

    original_cv = genetic_search.cross_validate

    def timed_cv(*args, **kwargs):
        result = original_cv(*args, **kwargs)
        with lock:
            ticks[0] += seconds_per_candidate
            observed.append(float(np.mean(result["test_score"])))
        return result

    monkeypatch.setattr(early_stoppers, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(genetic_search, "cross_validate", timed_cv)
    settings = dict(
        population_size=4,
        generations=0 if phase == "refinement" else 5,
        cv=2,
        n_jobs=n_jobs,
        parallel_backend=backend,
        random_state=31,
        verbose=False,
        algorithm=algorithm,
        use_cache=use_cache,
        error_score="raise",
        local_search=True,
        local_search_steps=3,
        local_search_top_k=2 if phase == "refinement" else 1,
        keep_top_k=2 if phase == "refinement" else 1,
    )
    model = DecisionTreeClassifier(random_state=0)
    search = (
        GASearchCV(model, param_grid={"max_depth": Integer(1, 20)}, **settings)
        if kind == "gasearch"
        else GAFeatureSelectionCV(model, **settings)
    )

    class SetupDelayTimer(TimerStopping):
        def on_start(self, *args, **kwargs):
            super().on_start(*args, **kwargs)
            ticks[0] += 20

    timer = SetupDelayTimer(10) if phase == "setup" else TimerStopping(10)
    search.fit(data, target, callbacks=[timer])
    expected = (
        n_jobs
        if phase == "setup"
        else (2 if phase == "initial" else (6 if n_jobs == 2 and backend == "population" else 5))
    )
    assert len(observed) == expected
    assert search.history["cross_validate_calls"][-1] == expected
    assert search.fit_stats_["cross_validate_calls"] == expected
    assert search.fit_stats_["unique_candidates"] == expected
    assert search.fit_stats_["evaluated_candidates"] == len(search.cv_results_["mean_test_score"])
    assert search.fit_stats_["evaluated_candidates"] == sum(
        search.fit_stats_[key]
        for key in ("unique_candidates", "cache_hits", "duplicate_candidates")
    )
    assert search.fit_stats_["local_refinement_candidates"] == (
        expected - 4 if phase == "refinement" else 0
    )
    if phase == "refinement":
        assert "partial" not in search.history
    else:
        expected_partial = True
        if phase == "later":
            # Cached proposals can complete the generation at the deadline.
            class NoDeadline(TimerStopping):
                def _time_exceeded(self):
                    return False

            with monkeypatch.context() as scoped:
                scoped.setattr(genetic_search, "cross_validate", original_cv)
                complete = (
                    clone(search)
                    .set_params(generations=search.history["gen"][-1], local_search=False)
                    .fit(data, target, callbacks=NoDeadline(10))
                )
            calls_to_complete = complete.history["cross_validate_calls"][-1]
            assert expected <= calls_to_complete
            expected_partial = expected < calls_to_complete
        partial = search.history.get("partial", [False])[-1]
        assert partial is expected_partial
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    assert set(search.cv_results_["mean_test_score"]) <= set(observed)
    assert max(search.cv_results_["mean_test_score"]) == max(observed)
    assert search.predict(data).shape == target.shape
    if kind == "features":
        assert search.support_.any()
        assert any(
            np.array_equal(search.support_, mask) and score == max(observed)
            for mask, score in zip(
                search.cv_results_["features"], search.cv_results_["mean_test_score"]
            )
        )
    else:
        assert search.best_score_ == max(observed)

    # A subsequent fit without a timer must evaluate the complete initial population.
    observed.clear()
    search.set_params(generations=0, local_search=False)
    search.fit(data, target)
    assert len(observed) == 4
    assert search.fit_stats_["cross_validate_calls"] == 4

    # Reusing the callback starts a fresh deadline for the next fit.
    observed.clear()
    search.fit(data, target, callbacks=[timer])
    expected_reuse = n_jobs if phase == "setup" else (2 if phase == "initial" else 4)
    assert len(observed) == expected_reuse
    assert search.fit_stats_["cross_validate_calls"] == expected_reuse


def test_mutation_targets_variable_dimensions_in_a_mixed_grid(monkeypatch):
    import random
    from ..space.base import BaseDimension

    class IncreasingDepth(BaseDimension):
        depth = 2

        def sample(self):
            self.depth += 1
            return self.depth

    monkeypatch.setattr(genetic_search, "random", random.Random(71))
    search = GASearchCV(
        DecisionTreeClassifier(),
        param_grid={
            "min_samples_split": Integer(3, 3),
            "ccp_alpha": Continuous(0.0, 0.1, random_state=71),
            "criterion": Categorical(["gini"]),
            "min_weight_fraction_leaf": Continuous(0.0, 0.0),
            "max_depth": IncreasingDepth(),
        },
    )
    individual = [3, 0.01, "gini", 0.0, 2]
    changed = set()
    for _ in range(12):
        previous = individual.copy()
        (individual,) = search.mutate(individual)
        (position,) = [i for i, (old, new) in enumerate(zip(previous, individual)) if old != new]
        changed.add(position)
    assert changed == {1, 4}


def test_mutation_tries_another_gene_after_copying_the_parent(monkeypatch):
    import random

    monkeypatch.setattr(genetic_search, "random", random.Random(17))
    search = GASearchCV(
        DecisionTreeClassifier(),
        offspring_diversity_retries=1,
        param_grid={
            "criterion": Categorical(["gini", "entropy"], priors=[1, 0]),
            "max_features": Categorical([1, 1.0], priors=[0, 1]),
        },
    )
    for _ in range(12):
        (child,) = search.mutate(["gini", 1])
        assert child[0] == "gini"
        assert type(child[1]) is float


def test_mutation_compares_missing_sentinels_by_their_candidate_keys(monkeypatch):
    import random

    monkeypatch.setattr(genetic_search, "random", random.Random(1))
    model = make_pipeline(SimpleImputer(), DecisionTreeClassifier())
    search = GASearchCV(
        model,
        param_grid={
            "simpleimputer__missing_values": Categorical([pd.NA, -99], priors=[0, 1]),
            "decisiontreeclassifier__max_depth": Categorical([2, 3], priors=[1, 0]),
        },
        offspring_diversity_retries=1,
    )
    assert search.mutate([pd.NA, 2]) == [[-99, 2]]


def test_mutation_retries_a_gene_that_repairs_to_the_parent(monkeypatch):
    import random

    class EvenInteger(Integer):
        def sample(self):
            return 3

        def _round_and_clip(self, value):
            return super()._round_and_clip(value) // 2 * 2

    monkeypatch.setattr(genetic_search, "random", random.Random(1))
    search = GASearchCV(
        DecisionTreeClassifier(),
        param_grid={
            "max_depth": EvenInteger(2, 4),
            "criterion": Categorical(["gini", "entropy"], priors=[0, 1]),
        },
        offspring_diversity_retries=1,
    )
    assert search.mutate([2, "gini"]) == [[2, "entropy"]]


def test_mutation_prefers_an_unevaluated_neighbor_and_can_reuse_a_cached_move(monkeypatch):
    import random

    monkeypatch.setattr(genetic_search, "random", random.Random(17))
    search = GASearchCV(
        DecisionTreeClassifier(random_state=7),
        param_grid={
            "criterion": Categorical(["gini", "entropy"], priors=[1, 0]),
            "max_depth": Categorical([2, 3], priors=[1, 0]),
        },
        warm_start_configs=[
            {"criterion": "entropy", "max_depth": 3},
            {"criterion": "gini", "max_depth": 3},
            {"criterion": "gini", "max_depth": 2},
        ],
        cv=2,
        population_size=3,
        generations=0,
        offspring_diversity_retries=1,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(X_train[:40], y_train[:40])
    for _ in range(12):
        assert search.mutate(["entropy", 3]) == [["entropy", 2]]
        # Only depth can change, and the resulting configuration is already cached.
        assert search.mutate(["gini", 3]) == [["gini", 2]]


@pytest.mark.parametrize("retries,draw_count", [(0, 1), (1, 2), (10, 3)])
def test_mutation_draws_each_axis_once_within_retry_budget(monkeypatch, retries, draw_count):
    draws = []
    sample = Categorical.sample

    def record_draw(dimension):
        draws.append(dimension)
        return sample(dimension)

    monkeypatch.setattr(Categorical, "sample", record_draw)
    search = GASearchCV(
        DecisionTreeClassifier(),
        param_grid={
            "criterion": Categorical(["gini", "entropy"], priors=[1, 0]),
            "splitter": Categorical(["best", "random"], priors=[1, 0]),
            "max_depth": Categorical([2, 3], priors=[1, 0]),
        },
        offspring_diversity_retries=retries,
    )
    assert search.mutate(["gini", "best", 2]) == [["gini", "best", 2]]
    assert len(draws) == len(set(draws)) == draw_count


def test_mutation_preserves_an_entirely_fixed_grid():
    search = GASearchCV(
        DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(3, 3), "criterion": Categorical(["entropy"])},
    )
    assert search.mutate([3, "entropy"]) == [[3, "entropy"]]
