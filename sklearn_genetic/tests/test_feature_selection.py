import pytest
from array import array
from functools import partial
import warnings
from scipy import sparse
import pandas as pd
from sklearn.base import (
    BaseEstimator,
    OutlierMixin,
    TransformerMixin,
    clone,
    is_classifier,
    is_regressor,
    is_outlier_detector,
)
from sklearn.datasets import load_iris, load_diabetes
from sklearn.exceptions import DataConversionWarning, FitFailedWarning, NotFittedError
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import IsolationForest, VotingClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics import make_scorer
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
import numpy as np

from .. import (
    EvolutionConfig,
    GAFeatureSelectionCV,
    GASearchCV,
    OptimizationConfig,
    PopulationConfig,
    RuntimeConfig,
)
from .. import genetic_search
from ..callbacks import (
    CVBudgetStopping,
    ThresholdStopping,
    DeltaThreshold,
    ConsecutiveStopping,
    TimerStopping,
    ProgressBar,
)
from ..schedules import ExponentialAdapter, InverseAdapter
from ..space import Integer

data = load_iris()
label_names = data["target_names"]
y = data["target"]
X = data["data"]

noise = np.random.uniform(1, 4, size=(X.shape[0], 10))

X = np.hstack((X, noise))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)


def _fit_feature_name_selector(X, y, refit):
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        verbose=False,
        n_jobs=1,
        random_state=42,
        refit=refit,
    )
    return selector.fit(X, y)


@pytest.mark.parametrize("copies, population, max_features", [(65, 8, 8), (5, 24, 1)])
def test_wide_mask_diversity_matches_population_pair_disagreements(
    copies, population, max_features
):
    X, y = load_iris(return_X_y=True)
    data = np.tile(X, (1, copies))
    selector = GAFeatureSelectionCV(
        DummyClassifier(),
        population_size=population,
        generations=0,
        cv=2,
        max_features=max_features,
        use_cache=False,
        random_state=31,
        n_jobs=1,
        verbose=False,
    ).fit(data, y)
    masks = np.asarray(selector.cv_results_["features"])
    n = len(masks)
    assert n == selector.population_size
    unequal = sum(
        np.not_equal(left, right) for i, left in enumerate(masks) for right in masks[i + 1 :]
    )
    expected = np.mean(1 - (n * (n - 1) - 2 * unequal) / (n * (n - 1)))
    assert selector.history["genotype_diversity"] == [expected]
    assert selector.history["unique_individuals"] == [len(set(map(tuple, masks)))]


def test_get_feature_names_out_requires_fitted_selector():
    selector = GAFeatureSelectionCV(DecisionTreeClassifier())

    with pytest.raises(NotFittedError, match="not fitted"):
        selector.get_feature_names_out()


@pytest.mark.parametrize("refit", [True, False])
def test_get_feature_names_out_generates_numpy_feature_names(refit):
    iris = load_iris()
    selector = _fit_feature_name_selector(iris.data, iris.target, refit)
    input_features = np.asarray([f"x{index}" for index in range(iris.data.shape[1])])

    assert not hasattr(selector, "feature_names_in_")
    np.testing.assert_array_equal(
        selector.get_feature_names_out(),
        input_features[selector.get_support()],
    )

    with pytest.raises(ValueError, match="input_features should have length equal"):
        selector.get_feature_names_out(["first", "second"])


@pytest.mark.parametrize("refit", [True, False])
def test_get_feature_names_out_preserves_dataframe_feature_names(refit):
    iris = load_iris()
    input_features = np.asarray(
        ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        dtype=object,
    )
    X_frame = pd.DataFrame(iris.data, columns=input_features)
    selector = _fit_feature_name_selector(X_frame, iris.target, refit)
    expected = input_features[selector.get_support()]

    np.testing.assert_array_equal(selector.feature_names_in_, input_features)
    np.testing.assert_array_equal(selector.get_feature_names_out(), expected)
    np.testing.assert_array_equal(selector.get_feature_names_out(input_features), expected)

    mismatched = input_features.copy()
    mismatched[0] = "different"
    with pytest.raises(ValueError, match="input_features is not equal to feature_names_in_"):
        selector.get_feature_names_out(mismatched)


def test_failed_fit_with_mixed_column_types_discards_previous_names():
    iris = load_iris(as_frame=True)
    selector = _fit_feature_name_selector(iris.data, iris.target, refit=False)
    invalid = iris.data.rename(columns={iris.data.columns[0]: 0})
    with pytest.raises(TypeError, match="feature names"):
        selector.fit(invalid, iris.target)
    assert not hasattr(selector, "feature_names_in_")

    updated = iris.data.add_prefix("new_")
    selector.fit(updated, iris.target)
    np.testing.assert_array_equal(selector.feature_names_in_, updated.columns)


def test_named_transform_output_preserves_prediction_input_contract():
    iris = load_iris(as_frame=True)
    selector = _fit_feature_name_selector(iris.data, iris.target, refit=True)
    positions = selector.get_support()
    expected_input = iris.data.to_numpy()[:, positions]
    selector.set_output(transform="pandas")

    pd.testing.assert_frame_equal(selector.transform(iris.data), iris.data.iloc[:, positions])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="X has feature names")
        np.testing.assert_array_equal(
            selector.predict(iris.data), selector.best_estimator_.predict(expected_input)
        )
        np.testing.assert_array_equal(
            selector.predict_proba(iris.data),
            selector.best_estimator_.predict_proba(expected_input),
        )
        assert selector.score(iris.data, iris.target) == selector.best_estimator_.score(
            expected_input, iris.target
        )
    with pytest.raises(ValueError, match="feature names should match"):
        selector.predict(iris.data.iloc[:, ::-1])


def test_sparse_prediction_remains_available_with_named_transform_output():
    X, y = load_iris(return_X_y=True)
    X = sparse.csr_matrix(X)
    selector = _fit_feature_name_selector(X, y, refit=True)
    expected = selector.predict(X)
    selector.set_output(transform="pandas")

    np.testing.assert_array_equal(selector.predict(X), expected)
    with pytest.raises(ValueError, match="features"):
        selector.predict(X[:, :-1])


@pytest.mark.parametrize(
    ("layout", "supports_sparse"),
    [("pandas", True), ("pandas", False), ("csr", True), ("csc", True)],
)
def test_selector_pipeline_preserves_columns_and_reports_sparse_support(layout, supports_sparse):
    from packaging.version import Version
    from sklearn import __version__ as sklearn_version
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import make_pipeline

    iris = load_iris(as_frame=True)
    X = iris.data
    X.index = [f"sample-{position}" for position in range(len(X))]
    if layout != "pandas":
        X = sparse.csr_matrix(X).asformat(layout)
    model = DecisionTreeClassifier(random_state=0) if supports_sparse else GaussianNB()
    selector = GAFeatureSelectionCV(
        model,
        cv=2,
        refit=False,
        max_features=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    )
    if layout == "pandas":
        selector.set_output(transform="pandas")
    pipeline = make_pipeline(selector, DecisionTreeClassifier(random_state=0))
    pipeline.fit(X, iris.target)
    fitted_selector, classifier = [step for _, step in pipeline.steps]
    columns = fitted_selector.get_support(indices=True)
    transformed = fitted_selector.transform(X)

    if layout == "pandas":
        pd.testing.assert_frame_equal(transformed, X.iloc[:, columns])
        np.testing.assert_array_equal(classifier.feature_names_in_, transformed.columns)
    else:
        assert transformed.format == "csr"
        np.testing.assert_array_equal(transformed.toarray(), X[:, columns].toarray())
        np.testing.assert_array_equal(
            fitted_selector.get_feature_names_out(), [f"x{index}" for index in columns]
        )
    np.testing.assert_array_equal(pipeline.predict(X), classifier.predict(transformed))

    if genetic_search.validate_data is not None:
        advertised = genetic_search.get_tags(model).input_tags.sparse
        assert genetic_search.get_tags(fitted_selector).input_tags.sparse is advertised
        # Pipeline gained sparse tag propagation in scikit-learn 1.6.1.
        if Version(sklearn_version) >= Version("1.6.1"):
            final_support = genetic_search.get_tags(classifier).input_tags.sparse
            assert genetic_search.get_tags(pipeline).input_tags.sparse is (
                advertised and final_support
            )


@pytest.mark.parametrize("as_dataframe", [False, True])
@pytest.mark.parametrize("encoder_name", ["onehot", "ordinal"])
@pytest.mark.parametrize("identity", [False, True])
def test_feature_selection_preserves_categories_for_pipeline_encoder(
    as_dataframe, encoder_name, identity
):
    iris = load_iris(as_frame=True)
    X = np.where(iris.data.to_numpy() < [5.8, 3.0, 3.8, 1.2], "low", "high")
    X_train, X_test, y_train, y_test = train_test_split(
        X, iris.target, test_size=0.25, random_state=0, stratify=iris.target
    )
    X_test[0] = "new"
    if as_dataframe:
        X_train = pd.DataFrame(X_train, columns=iris.feature_names)
        X_test = pd.DataFrame(X_test, columns=iris.feature_names)
    encoder = (
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if encoder_name == "onehot"
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    prefix = make_pipeline("passthrough", FunctionTransformer()) if identity else "passthrough"
    pipeline = make_pipeline(prefix, encoder, DecisionTreeClassifier(random_state=0))
    selector = GAFeatureSelectionCV(
        pipeline,
        scoring="accuracy",
        cv=2,
        population_size=4,
        generations=0,
        max_features=3,
        verbose=False,
        n_jobs=1,
        random_state=0,
        error_score="raise",
    )
    if as_dataframe:
        selector.set_output(transform="pandas")
    selector.fit(X_train, y_train)

    selected = selector.transform(X_test)
    columns = selector.get_support(indices=True)
    if as_dataframe:
        pd.testing.assert_frame_equal(selected, X_test.iloc[:, columns])
        np.testing.assert_array_equal(selector.get_feature_names_out(), X_test.columns[columns])
        selected = selected.to_numpy()
    else:
        np.testing.assert_array_equal(selected, X_test[:, columns])
    predictions = selector.predict(X_test)
    np.testing.assert_array_equal(predictions, selector.best_estimator_.predict(selected))
    assert selector.score(X_test, y_test) == accuracy_score(y_test, predictions)
    if genetic_search.validate_data is None:
        assert "categorical" in selector._get_tags()["X_types"]
    else:
        assert genetic_search.get_tags(selector).input_tags.categorical


@pytest.mark.parametrize(
    "kind",
    [
        "kernel",
        "distances",
        "pipeline",
        "identity",
        "outlier",
        "target_regressor",
        "bagging",
        "voting",
        "stacking",
    ],
)
def test_feature_selection_rejects_precomputed_pairwise_input_before_cv(kind, monkeypatch):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import BaggingClassifier, StackingClassifier, VotingClassifier
    from sklearn.kernel_ridge import KernelRidge

    X, y = load_iris(return_X_y=True)
    if kind in ("distances", "outlier"):
        pairwise = euclidean_distances(X)
        estimator = KNeighborsClassifier(metric="precomputed")
        if kind == "outlier":
            estimator = LocalOutlierFactor(metric="precomputed", novelty=True)
            y = None
    else:
        pairwise = rbf_kernel(X, gamma=0.2)
        estimator = SVC(kernel="precomputed")
        if kind in ("pipeline", "identity"):
            prefix = FunctionTransformer() if kind == "identity" else "passthrough"
            estimator = make_pipeline(prefix, estimator)
        elif kind == "target_regressor":
            estimator = TransformedTargetRegressor(regressor=KernelRidge(kernel="precomputed"))
        elif kind == "bagging":
            estimator = BaggingClassifier(estimator, n_estimators=2, random_state=11)
        elif kind in ("voting", "stacking"):
            ensemble = VotingClassifier if kind == "voting" else StackingClassifier
            estimator = ensemble([("raw", DummyClassifier()), ("kernel", estimator)])

    cv_calls = []
    original = genetic_search.cross_validate

    def count_cv(*args, **kwargs):
        cv_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(genetic_search, "cross_validate", count_cv)
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    )

    with pytest.raises(ValueError, match="GAFeatureSelectionCV requires original feature columns"):
        selector.fit(pairwise, y)
    assert not cv_calls
    assert not hasattr(selector, "fit_counts_")


def test_feature_selection_allows_kernel_computed_inside_pipeline():
    class RBFKernel(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.samples_ = X.copy()
            return self

        def transform(self, X):
            return rbf_kernel(X, self.samples_, gamma=0.2)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=0
    )
    selector = GAFeatureSelectionCV(
        make_pipeline(RBFKernel(), SVC(kernel="precomputed")),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=0,
        max_features=3,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    ).fit(X_train, y_train)

    native = SVC(gamma=0.2)
    selected_train = selector.transform(X_train)
    selected_test = selector.transform(X_test)
    reference = cross_val_score(native, selected_train, y_train, scoring="accuracy", cv=2)
    assert selector.best_score_ == pytest.approx(reference.mean())
    native.fit(selected_train, y_train)
    np.testing.assert_array_equal(selector.predict(X_test), native.predict(selected_test))
    assert selector.score(X_test, y_test) == native.score(selected_test, y_test)


def test_feature_selection_checks_pairwise_estimator_from_checkpoint(tmp_path, monkeypatch):
    import pickle

    from ..callbacks import ModelCheckpoint

    X, y = load_iris(return_X_y=True)
    kernel = rbf_kernel(X[::5], gamma=0.2)
    targets = y[::5]
    checkpoint = ModelCheckpoint(tmp_path / "pairwise.pkl")
    selector = GAFeatureSelectionCV(
        SVC(kernel="linear"),
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    )
    clone(selector).fit(kernel, targets, callbacks=checkpoint)
    snapshot = checkpoint.load()
    snapshot["estimator_state"]["estimator"].set_params(kernel="precomputed")
    checkpoint.checkpoint_path.write_bytes(pickle.dumps(snapshot))

    def unexpected_cv(*args, **kwargs):
        pytest.fail("A checkpoint using pairwise input must fail before CV")

    monkeypatch.setattr(genetic_search, "cross_validate", unexpected_cv)
    with pytest.raises(ValueError, match="GAFeatureSelectionCV requires original feature columns"):
        selector.fit(kernel, targets, callbacks=checkpoint)


@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
def test_inference_preserves_input_compressed_sparse_format(sparse_format):
    class FormatCheckingTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, check_input=True):
            self.input_format_ = X.format
            return super().fit(X, y, sample_weight=sample_weight, check_input=check_input)

        def predict(self, X, check_input=True):
            assert X.format == self.input_format_
            return super().predict(X, check_input=check_input)

        def predict_proba(self, X, check_input=True):
            assert X.format == self.input_format_
            return super().predict_proba(X, check_input=check_input)

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=0
    )
    X_train = sparse.coo_matrix(X_train).asformat(sparse_format)
    X_test = sparse.coo_matrix(X_test).asformat(sparse_format)
    selector = GAFeatureSelectionCV(
        FormatCheckingTree(random_state=0),
        population_size=4,
        generations=0,
        cv=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    ).fit(X_train, y_train)
    selected = X_test[:, selector.get_support()]
    estimator = selector.best_estimator_
    np.testing.assert_array_equal(selector.predict(X_test), estimator.predict(selected))
    np.testing.assert_array_equal(selector.predict_proba(X_test), estimator.predict_proba(selected))
    assert selector.score(X_test, y_test) == estimator.score(selected, y_test)
    assert selector.transform(X_test).format == "csr"
    if sparse_format == "csr":
        np.testing.assert_array_equal(selector.predict(X_test.tocoo()), estimator.predict(selected))


@pytest.mark.parametrize("as_dataframe", [False, True])
@pytest.mark.parametrize("encode_categories", [False, True])
def test_outlier_selection_accepts_array_like_without_target(as_dataframe, encode_categories):
    frame = pd.DataFrame(
        np.random.default_rng(0).normal(size=(30, 4)),
        columns=["first", "second", "third", "fourth"],
    )
    detector = IsolationForest(n_estimators=5, random_state=0, n_jobs=1)
    if encode_categories:
        frame = pd.DataFrame(
            np.where(frame.to_numpy() < 0, "low", "high"),
            columns=frame.columns,
        )
        detector = make_pipeline(OrdinalEncoder(), detector)
    selector = GAFeatureSelectionCV(
        detector,
        cv=2,
        population_size=2,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
    )

    X_input = frame if as_dataframe else frame.to_numpy().tolist()
    selector.fit(X_input)

    assert 1 <= selector.get_support().sum() <= frame.shape[1]
    assert selector.transform(X_input).shape == (len(frame), selector.get_support().sum())
    expected = selector.best_estimator_.score_samples(selector.transform(X_input)).mean()
    assert selector.score(X_input) == pytest.approx(expected)
    if as_dataframe:
        np.testing.assert_array_equal(selector.feature_names_in_, frame.columns.to_numpy())
        np.testing.assert_array_equal(
            selector.get_feature_names_out(), frame.columns.to_numpy()[selector.get_support()]
        )


@pytest.mark.parametrize("refit", [False, True])
def test_stacking_classifier_receives_multilabel_indicators(refit):
    from sklearn.ensemble import StackingClassifier
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.linear_model import LogisticRegression

    X, _ = load_iris(return_X_y=True)
    y = np.column_stack((X[:, 0] > 5.8, X[:, 2] > 3.8)).astype(int)
    train, test = train_test_split(np.arange(len(X)), random_state=11)
    tree = DecisionTreeClassifier(max_depth=3, random_state=11)
    stack = StackingClassifier(
        [("one_vs_rest", OneVsRestClassifier(LogisticRegression())), ("tree", tree)],
        final_estimator=tree,
        cv=2,
    )
    estimator = make_pipeline(StandardScaler(), stack)
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=11,
        verbose=False,
        error_score="raise",
        refit=refit,
    ).fit(X[train], y[train])
    for i, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(
            estimator, X[train][:, mask], y[train], cv=2, error_score="raise"
        )
        observed = [selector.cv_results_[f"split{k}_test_score"][i] for k in range(2)]
        np.testing.assert_allclose(observed, expected)
    mask = selector.get_support()
    np.testing.assert_array_equal(selector.transform(X[test]), X[test][:, mask])
    if refit:
        native = clone(estimator).fit(X[train][:, mask], y[train])
        np.testing.assert_array_equal(selector.predict(X[test]), native.predict(X[test][:, mask]))
        np.testing.assert_allclose(
            selector.predict_proba(X[test]), native.predict_proba(X[test][:, mask])
        )
    else:
        assert not hasattr(selector, "predict")


@pytest.mark.parametrize("kind", ["regression", "multilabel", "wrapped_regression"])
def test_feature_selection_preserves_multioutput_targets(kind):
    X, iris_class = load_iris(return_X_y=True)
    if kind == "multilabel":
        y = pd.DataFrame({"first": iris_class == 0, "last": iris_class == 2})
        estimator = DecisionTreeClassifier(max_depth=3, random_state=0)
        scoring = "accuracy"
    else:
        y = np.column_stack((iris_class, 2 * X[:, 2] - X[:, 0]))
        estimator = DecisionTreeRegressor(max_depth=3, random_state=0)
        scoring = "neg_mean_squared_error"
        if kind == "wrapped_regression":
            # A multi-output-only estimator needs 2D y even with one column.
            estimator = make_pipeline(StandardScaler(), MultiOutputRegressor(estimator))
            y = y[:, :1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    selector = GAFeatureSelectionCV(
        estimator,
        scoring=scoring,
        cv=2,
        max_features=3,
        population_size=4,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
        error_score="raise",
    ).fit(X_train, y_train)

    predictions = selector.predict(X_test)
    assert predictions.shape == y_test.shape
    selected = selector.transform(X_test)
    np.testing.assert_array_equal(predictions, selector.best_estimator_.predict(selected))
    expected = cross_val_score(
        estimator, selector.transform(X_train), y_train, scoring=scoring, cv=2
    )
    assert selector.best_score_ == pytest.approx(expected.mean())
    if kind == "multilabel":
        assert len(selector.predict_proba(X_test)) == y_test.shape[1]
        assert selector.score(X_test, y_test) == accuracy_score(y_test, predictions)
    if genetic_search.validate_data is not None:
        tags = genetic_search.get_tags(selector)
        assert tags.target_tags.multi_output
        assert tags.target_tags.single_output is (kind != "wrapped_regression")
        if kind == "multilabel":
            assert tags.classifier_tags.multi_label


def _halving_search(kind, estimator, candidates, **options):
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

    options.update(factor=2, min_resources=24, random_state=11, n_jobs=1)
    if kind == "halving_grid":
        return HalvingGridSearchCV(estimator, candidates, **options)
    return HalvingRandomSearchCV(estimator, candidates, n_candidates=2, **options)


@pytest.mark.parametrize(
    "wrapper",
    [
        "target",
        "multi_reg",
        "multi_clf",
        "one_vs_rest",
        "output_code",
        "calibrated",
        "fixed",
        "tuned",
        "grid",
        "randomized",
        "halving_grid",
        "halving_randomized",
        "genetic",
    ],
)
@pytest.mark.parametrize("raw", ["categories", "sparse_missing"])
def test_meta_estimators_receive_raw_features(wrapper, raw):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (
        FixedThresholdClassifier,
        RandomizedSearchCV,
        TunedThresholdClassifierCV,
    )
    from sklearn.multiclass import OneVsRestClassifier, OutputCodeClassifier
    from sklearn.multioutput import MultiOutputClassifier

    values, labels = load_iris(return_X_y=True)
    if raw == "categories":
        X = np.where(values < [5.8, 3.0, 3.8, 1.2], "low", "high")
        prep = OneHotEncoder(handle_unknown="ignore")
    else:
        values[::9, 1::2] = np.nan
        X = sparse.csr_matrix(values)
        prep = SimpleImputer()
    regressor = TransformedTargetRegressor(
        regressor=make_pipeline(prep, DecisionTreeRegressor(max_depth=3, random_state=11)),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    classifier = make_pipeline(prep, LogisticRegression())
    y = labels
    if wrapper == "target":
        estimator = regressor
    elif wrapper == "multi_reg":
        y = np.column_stack((labels, labels**2))
        estimator = MultiOutputRegressor(regressor)
    elif wrapper == "multi_clf":
        y = np.column_stack((labels, labels == 1))
        estimator = MultiOutputClassifier(classifier)
    elif wrapper == "one_vs_rest":
        estimator = OneVsRestClassifier(classifier)
    elif wrapper == "output_code":
        estimator = OutputCodeClassifier(classifier, random_state=11)
    elif wrapper in ("grid", "randomized", "halving_grid", "halving_randomized"):
        # The search supplies its first transformer through the candidate parameters.
        template = Pipeline([("prep", "passthrough"), ("model", LogisticRegression())])
        candidates = {"prep": [make_pipeline(prep)], "model__C": [0.5, 1.0]}
        if wrapper == "grid":
            estimator = GridSearchCV(template, candidates, cv=2, error_score="raise")
        elif wrapper == "randomized":
            estimator = RandomizedSearchCV(
                template, candidates, n_iter=2, cv=2, random_state=11, error_score="raise"
            )
        else:
            estimator = _halving_search(wrapper, template, candidates, cv=2, error_score="raise")
    elif wrapper == "genetic":
        estimator = GASearchCV(
            classifier,
            param_grid={"logisticregression__C": Integer(1, 2)},
            cv=2,
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=11,
            verbose=False,
            error_score="raise",
        )
    elif wrapper == "calibrated":
        estimator = CalibratedClassifierCV(classifier, cv=2)
    else:
        y = labels == 1
        if wrapper == "fixed":
            estimator = FixedThresholdClassifier(classifier, threshold=0.3)
        else:
            estimator = TunedThresholdClassifierCV(classifier, thresholds=7, cv=2)
    train, test = train_test_split(np.arange(len(y)), stratify=labels, random_state=11)
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=11,
        verbose=False,
        error_score="raise",
    ).fit(X[train], y[train])
    for row, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(
            estimator, X[train][:, mask], y[train], cv=2, error_score="raise"
        )
        actual = [selector.cv_results_[f"split{i}_test_score"][row] for i in range(2)]
        np.testing.assert_allclose(actual, expected)
    mask = selector.get_support()
    native = clone(estimator).fit(X[train][:, mask], y[train])
    np.testing.assert_allclose(selector.predict(X[test]), native.predict(X[test][:, mask]))
    if wrapper in ("calibrated", "fixed", "tuned"):
        np.testing.assert_allclose(
            selector.predict_proba(X[test]), native.predict_proba(X[test][:, mask])
        )


def _fit_small_feature_selector(estimator, X, y, *, max_features=2):
    return GAFeatureSelectionCV(
        estimator,
        population_size=4,
        generations=0,
        max_features=max_features,
        cv=2,
        random_state=11,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    ).fit(X, y)


@pytest.mark.parametrize(
    "replacement",
    [
        "skip_first",
        "impute_nan",
        "replace_parent",
        "replace_steps",
        "nested_identity",
        "unsorted_numeric_categories",
        "configured_identity",
        "reset_bagging",
    ],
)
def test_inner_grid_changes_preprocessor_input_requirements(replacement):
    from sklearn.ensemble import BaggingClassifier
    from sklearn.impute import SimpleImputer

    X, y = load_iris(return_X_y=True)
    tree = DecisionTreeClassifier(random_state=11)
    if replacement == "skip_first":
        X = np.where(X < 3, "low", "high")
        template = make_pipeline(StandardScaler(), OneHotEncoder(handle_unknown="ignore"), tree)
        params = {"standardscaler": [None]}
    elif replacement == "unsorted_numeric_categories":
        X = np.where(X < 3, 2, 1).astype(object)
        template = Pipeline([("prep", "passthrough"), ("tree", tree)])
        params = {"prep": [make_pipeline(OneHotEncoder(categories=[[2, 1]]))]}
    elif replacement == "reset_bagging":
        from sklearn.linear_model import LogisticRegression

        X[::5, :] = np.nan
        template = BaggingClassifier(LogisticRegression(), n_estimators=2, random_state=11)
        params = {"estimator": [None]}
    elif replacement == "impute_nan":
        X[::5, :] = np.nan
        template = make_pipeline(SimpleImputer(missing_values=0), tree)
        params = {"simpleimputer__missing_values": [np.nan]}
    else:
        X = np.where(X < 3, "low", "high")
        prep = make_pipeline(OneHotEncoder(handle_unknown="ignore"))
        if replacement == "replace_parent":
            template = BaggingClassifier(n_estimators=2, random_state=11)
            params = {
                "estimator": [Pipeline([("prep", "passthrough"), ("tree", tree)])],
                "estimator__prep": [prep],
            }
        elif replacement == "replace_steps":
            template = make_pipeline(StandardScaler(), tree)
            params = {"steps": [[("prep", prep), ("tree", tree)]]}
        elif replacement == "configured_identity":
            template = Pipeline(
                [("identity", FunctionTransformer()), ("prep", prep), ("tree", tree)]
            )
            params = {"identity__func": [None], "identity__validate": [False]}
        else:
            inner = Pipeline([("optional", StandardScaler())])
            template = Pipeline([("inner", inner), ("prep", prep), ("tree", tree)])
            params = {"inner__optional": [None], "tree__max_depth": [2, 3]}
    search = GridSearchCV(template, params, cv=2, error_score="raise")
    selector = _fit_small_feature_selector(search, X[:-8], y[:-8], max_features=1)
    mask = selector.get_support()
    expected = clone(selector.estimator).fit(X[:-8, mask], y[:-8])
    np.testing.assert_array_equal(selector.predict(X[-8:]), expected.predict(X[-8:, mask]))


@pytest.mark.parametrize(
    "kind",
    [
        "template",
        "grid",
        "randomized",
        "halving_grid",
        "halving_randomized",
        "genetic",
        "nested",
        "nested_template",
    ],
)
def test_nested_search_aligns_the_configured_column_transformer(kind):
    from sklearn.compose import make_column_transformer
    from sklearn.model_selection import RandomizedSearchCV
    from ..space import Categorical

    frame, target = load_iris(return_X_y=True, as_frame=True)
    train, test, y_train, _ = train_test_split(frame, target, test_size=0.2, random_state=11)
    mask = np.array([True, False, True, False])

    def native_score(estimator, X, y, *, expected_type):
        assert type(estimator) is expected_type
        return estimator.score(X, y)

    def labeled_search_score(estimator, X, y):
        if genetic_search.validate_data is None:
            assert estimator._get_tags()["requires_y"]
        else:
            assert genetic_search.get_tags(estimator).target_tags.required
        return estimator.score(X, y)

    def inner(columns):
        prep = make_column_transformer((StandardScaler(), list(columns)))
        pipeline = Pipeline(
            [("prep", "passthrough"), ("tree", DecisionTreeClassifier(random_state=11))]
        )
        options = {"cv": 2, "error_score": "raise", "scoring": "accuracy"}
        candidates = {"prep": [prep], "tree__max_depth": [1, 3]}
        if kind in {"template", "nested_template"}:
            pipeline.set_params(prep=prep)
            search = GridSearchCV(
                pipeline,
                {"tree__max_depth": [1, 3]},
                **dict(options, scoring=partial(native_score, expected_type=Pipeline)),
            )
            if kind == "nested_template":
                return GridSearchCV(
                    search,
                    {"estimator__tree__min_samples_leaf": [1]},
                    **dict(options, scoring=partial(native_score, expected_type=GridSearchCV)),
                )
            return search
        if kind == "randomized":
            return RandomizedSearchCV(pipeline, candidates, n_iter=2, random_state=11, **options)
        if kind.startswith("halving_"):
            return _halving_search(kind, pipeline, candidates, **options)
        if kind == "genetic":
            return GASearchCV(
                pipeline,
                param_grid={name: Categorical(values) for name, values in candidates.items()},
                population_size=4,
                generations=0,
                n_jobs=1,
                random_state=11,
                verbose=False,
                **options,
            )
        if kind == "nested":
            search = GridSearchCV(DecisionTreeClassifier(), candidates, **options)
            return GridSearchCV(search, {"estimator": [pipeline]}, **options)
        return GridSearchCV(pipeline, candidates, **options)

    selector = GAFeatureSelectionCV(
        inner(train.columns),
        scoring=labeled_search_score if kind == "genetic" else None,
        preserve_dataframe="align_named_columns",
        population_config=PopulationConfig(warm_start_masks=[mask]),
        population_size=4,
        generations=0,
        cv=2,
        n_jobs=1,
        random_state=11,
        verbose=False,
        error_score="raise",
    ).fit(train, y_train, callbacks=CVBudgetStopping(1))
    selected = train.loc[:, mask]
    reference = inner(selected.columns)
    expected = cross_val_score(reference, selected, y_train, cv=2)
    actual = [selector.cv_results_[f"split{fold}_test_score"][0] for fold in range(2)]
    np.testing.assert_allclose(actual, expected)
    reference.fit(selected, y_train)
    np.testing.assert_array_equal(selector.predict(test), reference.predict(test.loc[:, mask]))
    winner = selector.best_estimator_
    if kind in {"nested", "nested_template"}:
        assert type(winner.best_estimator_) is GridSearchCV
        winner = winner.best_estimator_
    assert type(winner.estimator) is Pipeline
    assert type(winner.best_estimator_) is Pipeline
    if kind not in {"template", "nested_template"}:
        assert winner.best_params_["prep"].transformers[0][2] == list(train.columns)
    assert winner.best_estimator_.named_steps["prep"].transformers[0][2] == list(selected.columns)


@pytest.mark.parametrize("layout", ["direct", "inner_search", "replace_prep", "replace_regressor"])
def test_named_columns_follow_only_the_regressor_of_a_transformed_target(layout):
    from sklearn.compose import TransformedTargetRegressor, make_column_transformer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    frame, y = load_diabetes(return_X_y=True, as_frame=True)
    frame = frame.iloc[:64, :3]
    targets = np.column_stack([y.iloc[:64], np.sqrt(y.iloc[:64])])
    train, test, target, _ = train_test_split(frame, targets, random_state=11)
    mask = np.array([True, False, True])

    def model(columns):
        prep = make_column_transformer((StandardScaler(), list(columns)))
        pipe = Pipeline([("prep", prep), ("model", Ridge())])
        options = {"cv": 2, "error_score": "raise", "scoring": "neg_mean_absolute_error"}
        if layout == "inner_search":
            regressor = GridSearchCV(pipe, {"prep": [prep]}, **options)
        else:
            regressor = pipe
        wrapped = TransformedTargetRegressor(regressor=regressor, transformer=PCA(n_components=1))
        if layout == "replace_prep":
            wrapped.set_params(regressor__prep="passthrough")
            return GridSearchCV(wrapped, {"regressor__prep": [prep]}, **options)
        if layout == "replace_regressor":
            wrapped.set_params(regressor=Ridge())
            return GridSearchCV(wrapped, {"regressor": [pipe]}, **options)
        return wrapped

    selector = GAFeatureSelectionCV(
        model(train.columns),
        preserve_dataframe="align_named_columns",
        population_config=PopulationConfig(warm_start_masks=[mask]),
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=11,
        cv=2,
        scoring="neg_mean_absolute_error",
        error_score="raise",
        verbose=False,
    ).fit(train, target, callbacks=CVBudgetStopping(1))
    selected = train.loc[:, mask]
    reference = model(selected.columns)
    expected = cross_val_score(reference, selected, target, scoring="neg_mean_absolute_error", cv=2)
    actual = [selector.cv_results_[f"split{fold}_test_score"][0] for fold in range(2)]
    np.testing.assert_allclose(actual, expected)
    reference.fit(selected, target)
    np.testing.assert_allclose(selector.predict(test), reference.predict(test.loc[:, mask]))
    winner = selector.best_estimator_
    if layout.startswith("replace_"):
        assert type(winner.estimator) is TransformedTargetRegressor
        winner = winner.best_estimator_
    assert type(winner) is TransformedTargetRegressor
    assert winner.transformer_.n_features_in_ == target.shape[1]
    fitted_regressor = winner.regressor_
    if layout == "inner_search":
        assert type(fitted_regressor.estimator) is Pipeline
        fitted_regressor = fitted_regressor.best_estimator_
    assert type(fitted_regressor) is Pipeline
    assert fitted_regressor[0].transformers[0][2] == list(selected.columns)


def test_numeric_feature_selector_predicts_from_numeric_text():
    X, y = load_iris(return_X_y=True)
    selector = _fit_small_feature_selector(DecisionTreeRegressor(random_state=11), X[:-8], y[:-8])
    native = selector.best_estimator_
    for held_out in (X[-8:].astype(str), X[-8:].astype(str).tolist()):
        np.testing.assert_array_equal(
            selector.predict(held_out),
            native.predict(np.asarray(held_out)[:, selector.get_support()]),
        )


def test_inspecting_nested_search_preserves_frozen_estimator():
    FrozenEstimator = pytest.importorskip("sklearn.frozen").FrozenEstimator

    X, y = load_iris(return_X_y=True)
    original = DecisionTreeClassifier(max_depth=1, random_state=11).fit(X, y)
    alternative = DecisionTreeClassifier(max_depth=3, random_state=11).fit(X, y)
    template = FrozenEstimator(original)
    search = GridSearchCV(
        make_pipeline(template),
        {"frozenestimator__estimator": [FrozenEstimator(alternative)]},
        cv=2,
    )
    selector = GAFeatureSelectionCV(search)
    assert is_classifier(clone(selector))
    assert template.estimator is original


@pytest.mark.parametrize("train_objects", [False, True])
def test_numeric_search_preserves_integer_feature_ids(train_objects):
    from sklearn.linear_model import Ridge

    y = np.tile([0, 1], 32)
    X = np.column_stack([y + 2**53, y + 2**53])
    model = make_pipeline(FunctionTransformer(lambda values: values % 2), Ridge())
    train = X[:-8].astype(object) if train_objects else X[:-8]
    search = GridSearchCV(model, {"ridge__alpha": [1, 2]}, cv=2, error_score="raise")
    selector = _fit_small_feature_selector(search, train, y[:-8])
    mask = selector.get_support()
    expected = clone(selector.estimator).fit(X[:-8, mask], y[:-8])
    np.testing.assert_allclose(
        selector.predict(X[-8:].astype(object)), expected.predict(X[-8:, mask])
    )


@pytest.mark.parametrize(
    "layout",
    [
        "fixed",
        "numeric_steps",
        "stack_final",
        "bagging",
        "voting",
        "stack_passthrough",
        "mixed",
        "small_int",
        "boolean",
    ],
)
def test_numeric_search_preserves_object_array_conversion(layout):
    from sklearn.ensemble import BaggingRegressor, StackingRegressor, VotingRegressor
    from sklearn.linear_model import Ridge

    X, y = load_iris(return_X_y=True)
    train = X.astype(object)
    if layout == "mixed":
        train[:, 1] = np.arange(len(y)) + 2**53
        X = train.astype(float)
    func = np.log1p
    if layout in ("small_int", "boolean"):
        values = X.astype(int) + 2 if layout == "small_int" else X > 3
        X, train = values.astype(float), values.astype(object)
        func = np.reciprocal if layout == "small_int" else np.negative
        y = func(X[:, 0])
    numeric = make_pipeline(FunctionTransformer(func), Ridge())
    stack = StackingRegressor([("base", numeric)], cv=2)
    model, grid = {
        "numeric_steps": (
            Pipeline([("prep", "passthrough"), ("model", Ridge())]),
            {"prep": [FunctionTransformer(np.log1p), FunctionTransformer(np.sqrt)]},
        ),
        "stack_final": (stack, {"final_estimator": [Ridge(alpha=1), Ridge(alpha=2)]}),
        "stack_passthrough": (stack, {"passthrough": [False, True]}),
        "bagging": (
            BaggingRegressor(numeric, n_estimators=2, random_state=11),
            {"estimator__ridge__alpha": [1, 2]},
        ),
        "voting": (VotingRegressor([("base", numeric)]), {"base__ridge__alpha": [1, 2]}),
    }.get(layout, (numeric, {"ridge__alpha": [1, 2]}))
    search = GridSearchCV(model, grid, cv=2, error_score="raise")
    selector = _fit_small_feature_selector(search, train[:-8], y[:-8])
    mask = selector.get_support()
    expected = clone(selector.estimator).fit(X[:-8, mask], y[:-8])
    np.testing.assert_allclose(selector.predict(train[-8:]), expected.predict(X[-8:, mask]))
    if layout == "small_int":
        batch = train[-8:].copy()
        batch[0] = 2**53 + 1
        np.testing.assert_allclose(selector.predict(batch)[1:], expected.predict(X[-7:, mask]))


@pytest.mark.parametrize("wrapper", ["randomized", "halving_randomized"])
def test_random_preprocessing_distribution_accepts_numeric_object_rows(wrapper):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import RandomizedSearchCV

    class NumericStep:
        def rvs(self, random_state=None):
            return make_pipeline(FunctionTransformer(np.log1p))

    X, y = load_iris(return_X_y=True)
    template = Pipeline([("prep", "passthrough"), ("model", Ridge())])
    grid = {"prep": NumericStep()}
    if wrapper == "halving_randomized":
        model = _halving_search(wrapper, template, grid, cv=2, error_score="raise")
    else:
        model = RandomizedSearchCV(
            template, grid, n_iter=1, random_state=0, cv=2, error_score="raise"
        )
    selector = _fit_small_feature_selector(model, X[:-8].astype(object), y[:-8])
    mask = selector.get_support()
    expected = clone(model).fit(X[:-8, mask], y[:-8])
    np.testing.assert_allclose(
        selector.predict(X[-8:].astype(object)), expected.predict(X[-8:, mask])
    )


@pytest.mark.parametrize(
    "columns, wrapper",
    [
        (1, None),
        (2, None),
        (2, "bagging"),
        (1, "grid"),
        (2, "grid"),
        (2, "randomized"),
        (1, "halving_grid"),
        (2, "halving_randomized"),
        (2, "genetic"),
    ],
)
def test_feature_selection_preserves_transformed_target_dimensions(columns, wrapper):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.decomposition import PCA
    from sklearn.ensemble import BaggingRegressor
    from sklearn.svm import SVR

    X, _ = load_iris(return_X_y=True)
    y = np.column_stack((X[:, 0], 2 * X[:, 0] + 3))[:, :columns]
    target_model = TransformedTargetRegressor(
        regressor=SVR(kernel="linear"), transformer=PCA(n_components=1)
    )
    if wrapper == "bagging":
        target_model = BaggingRegressor(target_model, n_estimators=3, random_state=11)
    elif wrapper == "grid":
        target_model = GridSearchCV(
            target_model, {"regressor__C": [1, 2]}, cv=2, error_score="raise"
        )
    elif wrapper == "randomized":
        from sklearn.model_selection import RandomizedSearchCV

        target_model = RandomizedSearchCV(
            target_model,
            {"regressor__C": [1, 2]},
            n_iter=2,
            random_state=11,
            cv=2,
            error_score="raise",
        )
    elif wrapper in ("halving_grid", "halving_randomized"):
        target_model = _halving_search(
            wrapper, target_model, {"regressor__C": [1, 2]}, cv=2, error_score="raise"
        )
    elif wrapper == "genetic":
        target_model = GASearchCV(
            target_model,
            param_grid={"regressor__C": Integer(1, 2)},
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=11,
            cv=2,
            verbose=False,
            error_score="raise",
        )
    estimator = make_pipeline("passthrough", target_model)
    train, test = train_test_split(np.arange(len(y)), random_state=11)
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=11,
        verbose=False,
        error_score="raise",
    ).fit(X[train], y[train])
    if wrapper is not None:
        for row, mask in enumerate(selector.cv_results_["features"]):
            expected = cross_val_score(
                estimator, X[train][:, mask], y[train], cv=2, error_score="raise"
            )
            observed = [selector.cv_results_[f"split{i}_test_score"][row] for i in range(2)]
            np.testing.assert_allclose(observed, expected)
    mask = selector.get_support()
    native = clone(estimator).fit(X[train][:, mask], y[train])
    predictions = selector.predict(X[test])
    assert predictions.shape == (len(test), columns)
    np.testing.assert_allclose(predictions, native.predict(X[test][:, mask]))
    np.testing.assert_allclose(
        selector.score(X[test], y[test]), native.score(X[test][:, mask], y[test])
    )


def test_feature_selection_preserves_single_column_target_conversion():
    X, y = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        DecisionTreeRegressor(max_depth=3, random_state=0),
        cv=2,
        population_size=4,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
        error_score="raise",
    )
    with pytest.warns(DataConversionWarning, match="column-vector y"):
        selector.fit(X, y[:, None])
    assert selector.predict(X).shape == y.shape
    assert selector.y_.ndim == 1


def test_outlier_selection_score_uses_configured_scorer_on_held_out_data():
    X, labels = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels == 2, test_size=0.25, random_state=8
    )

    def scorer(estimator, X, y):
        return np.mean(-estimator.score_samples(X)[y])

    selector = GAFeatureSelectionCV(
        IsolationForest(n_estimators=5, random_state=0),
        cv=2,
        scoring=scorer,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
    )
    with pytest.raises(NotFittedError, match="not fitted"):
        selector.score(X_test, y_test)

    selector.fit(X_train, y_train)
    expected = scorer(selector.best_estimator_, selector.transform(X_test), y_test)
    assert selector.score(X_test, y_test) == pytest.approx(expected)

    selector.set_params(refit=False).fit(X_train, y_train)
    with pytest.raises(NotFittedError, match="refit=False"):
        selector.score(X_test, y_test)


@pytest.mark.parametrize("outlier", [False, True])
@pytest.mark.parametrize("refit", [True, False])
def test_feature_selection_handles_sparse_coo(outlier, refit):
    X, y = load_iris(return_X_y=True)
    model = (
        IsolationForest(n_estimators=5, random_state=0)
        if outlier
        else DecisionTreeClassifier(random_state=0)
    )
    selector = GAFeatureSelectionCV(
        model,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
        refit=refit,
    )
    coo = sparse.coo_matrix(X)
    target = None if outlier else y
    compressed = coo.tocsc() if outlier else coo.tocsr()
    reference = clone(selector).fit(compressed, target)
    selector.fit(coo, target)
    assert selector.X_.format == "csc"
    assert reference.X_.format == compressed.format
    np.testing.assert_array_equal(selector.get_support(), reference.get_support())
    transformed = selector.transform(coo)
    assert sparse.issparse(transformed)
    np.testing.assert_array_equal(transformed.toarray(), X[:, reference.get_support()])
    if refit:
        np.testing.assert_array_equal(selector.predict(coo), reference.predict(compressed))
    expected_inverse = X * selector.support_
    np.testing.assert_array_equal(
        selector.inverse_transform(transformed).toarray(), expected_inverse
    )


@pytest.mark.parametrize(
    "layout, n_jobs, native_key", [("csr", 1, True), ("csc", 2, True), ("csr", 1, False)]
)
def test_wide_sparse_feature_evaluation_reuses_cache_keys(layout, n_jobs, native_key, monkeypatch):
    width = 4096
    _, y = load_iris(return_X_y=True)
    X = sparse.random(len(y), width, density=0.01, format=layout, random_state=17)
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(max_depth=2, random_state=17),
        cv=2,
        generations=0,
        population_size=4,
        max_features=8,
        random_state=17,
        n_jobs=n_jobs,
        verbose=False,
    )
    reference = clone(selector).set_params(use_cache=False).fit(X, y)
    if not native_key:
        selector._individual_key = lambda row: (tuple(row),)
    original = np.frombuffer
    decoded = []

    def tracked(buffer, *args, **kwargs):
        if (
            isinstance(buffer, (bytes, bytearray))
            and len(buffer) == width
            and kwargs.get("dtype") is bool
        ):
            decoded.append(buffer)
        return original(buffer, *args, **kwargs)

    monkeypatch.setattr(np, "frombuffer", tracked)
    selector.fit(X, y)
    assert len(decoded) == (4 if native_key else 0)
    assert selector.fit_counts_["search_cv_calls"] == 4
    assert selector.fit_counts_ == reference.fit_counts_
    masks = selector.cv_results_["features"]
    assert all(mask.flags.owndata and mask.flags.writeable for mask in masks)
    np.testing.assert_array_equal(masks, reference.cv_results_["features"])
    np.testing.assert_array_equal(
        selector.cv_results_["mean_test_score"], reference.cv_results_["mean_test_score"]
    )
    np.testing.assert_array_equal(selector.predict(X), reference.predict(X))


@pytest.mark.parametrize("failure", ["input", "refit"])
def test_failed_feature_selection_fit_discards_the_previous_mask(failure):
    X, y = load_iris(return_X_y=True)

    class RejectFullData(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, check_input=True):
            if len(y) == 150:
                raise ValueError("rejected full-data fit")
            return super().fit(X, y, sample_weight=sample_weight, check_input=check_input)

    selector = GAFeatureSelectionCV(
        RejectFullData(random_state=0),
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
        refit=False,
        error_score="raise",
    ).fit(X, y)
    if failure == "input":
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            selector.fit(X, y[:-1])
    else:
        selector.set_params(refit=True)
        with pytest.raises(ValueError, match="rejected full-data fit"):
            selector.fit(X, y)
    with pytest.raises(NotFittedError):
        check_is_fitted(selector)
    with pytest.raises(NotFittedError):
        selector.get_support()
    assert not hasattr(selector, "n_features_in_")


@pytest.mark.parametrize("tagged", [False, True])
def test_outlier_selection_preserves_detector_nan_policy(tagged):
    class NaNTolerantOutlier(OutlierMixin, BaseEstimator):
        def _more_tags(self):
            return {"allow_nan": tagged}

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.input_tags.allow_nan = tagged
            return tags

        def fit(self, X, y=None):
            self.n_features_in_ = X.shape[1]
            self.saw_nan_ = bool(np.isnan(X).any())
            return self

        def score_samples(self, X):
            return np.nan_to_num(X, nan=0).mean(axis=1)

    frame = pd.DataFrame(
        [[np.nan, 1.0], [2.0, np.nan], [4.0, 5.0], [6.0, 7.0]],
        columns=["first", "second"],
    )
    selector = GAFeatureSelectionCV(
        NaNTolerantOutlier(),
        cv=2,
        population_size=2,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
        error_score="raise",
    )

    selector.fit(frame)

    assert selector.get_support().any()
    assert selector.best_estimator_.saw_nan_
    if tagged:
        expected = frame.to_numpy()[:, selector.get_support()]
        np.testing.assert_array_equal(selector.transform(frame), expected)
        assert selector.score(frame) == pytest.approx(
            selector.best_estimator_.score_samples(expected).mean()
        )


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("refit", [False, True])
def test_supervised_selection_preserves_supported_nan(backend, refit):
    if backend != "deap":
        pytest.importorskip(backend)
    frame, labels = load_iris(as_frame=True, return_X_y=True)
    for column in range(frame.shape[1]):
        frame.iloc[column::17, column] = np.nan
    train, held_out, y_train, y_test = train_test_split(
        frame, labels, test_size=0.25, random_state=31, stratify=labels
    )
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=31),
        optimizer_backend=backend,
        cv=2,
        population_size=6,
        generations=1,
        max_features=2,
        random_state=31,
        n_jobs=1,
        verbose=False,
        refit=refit,
        error_score="raise",
    ).fit(train, y_train)
    support = selector.get_support()
    expected = held_out.to_numpy()[:, support]
    assert np.isnan(expected).any()
    reduced = selector.transform(held_out)
    np.testing.assert_array_equal(reduced, expected)
    inverse = np.zeros(held_out.shape, dtype=expected.dtype)
    inverse[:, support] = expected
    np.testing.assert_array_equal(
        selector.inverse_transform(sparse.csr_matrix(reduced)).toarray(), inverse
    )
    np.testing.assert_array_equal(selector.inverse_transform(reduced), inverse)
    selector.set_output(transform="pandas")
    np.testing.assert_array_equal(selector.inverse_transform(selector.transform(held_out)), inverse)
    if refit:
        np.testing.assert_array_equal(
            selector.predict(held_out), selector.best_estimator_.predict(expected)
        )
        assert selector.score(held_out, y_test) == selector.best_estimator_.score(expected, y_test)


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
@pytest.mark.parametrize("refit", [False, True])
def test_feature_selection_passes_missing_values_to_pipeline_imputer(backend, layout, refit):
    from sklearn.compose import make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline, make_pipeline

    if backend != "deap":
        pytest.importorskip(backend)
    X, y = load_iris(return_X_y=True)
    train, held_out, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=31, stratify=y
    )
    train[::11] = np.nan
    held_out[::7] = np.nan
    prepared = SimpleImputer(strategy="median")
    if not refit:
        columns = make_column_transformer((prepared, slice(0, None)), sparse_threshold=1.0)
        prepared = Pipeline([("skip", "passthrough"), ("columns", columns)])
    model = make_pipeline(prepared, LogisticRegression(max_iter=300))
    if layout != "dense":
        train = sparse.csr_matrix(train).asformat(layout)
        inputs = sparse.csr_matrix(held_out).asformat(layout)
    else:
        inputs = held_out
    selector = GAFeatureSelectionCV(
        model,
        optimizer_backend=backend,
        cv=2,
        population_size=6,
        generations=0,
        max_features=2,
        random_state=31,
        n_jobs=1,
        verbose=False,
        refit=refit,
        error_score="raise",
    ).fit(train, y_train)

    support = selector.get_support()
    expected = held_out[:, support]
    selected = selector.transform(inputs)
    restored = selector.inverse_transform(selected)
    assert np.isnan(expected).any()
    assert sparse.issparse(selected) == (layout != "dense")
    assert sparse.issparse(restored) == (layout != "dense")
    if layout != "dense":
        assert selected.format == "csr"
        selected = selected.toarray()
        restored = restored.toarray()
    np.testing.assert_array_equal(selected, expected)
    reconstructed = np.zeros_like(held_out)
    reconstructed[:, support] = expected
    np.testing.assert_array_equal(restored, reconstructed)
    if refit:
        np.testing.assert_array_equal(
            selector.predict(inputs), selector.best_estimator_.predict(inputs[:, support])
        )
        assert selector.score(inputs, y_test) == selector.best_estimator_.score(
            inputs[:, support], y_test
        )


@pytest.mark.parametrize("refit", [False, True])
def test_column_transformer_imputes_nullable_columns_inside_selector_folds(refit):
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer

    X, y = load_iris(return_X_y=True, as_frame=True)
    X.iloc[::5, 0] = np.nan
    X.iloc[2::7, 1] = np.nan
    X = X.astype({name: "Float64" for name in X.columns[:2]})
    train, held_out, y_train, _ = train_test_split(X, y, stratify=y, random_state=17)
    columns = make_column_transformer(
        (SimpleImputer(), make_column_selector(pattern="sepal")),
        (PCA(n_components=1), make_column_selector(pattern="petal")),
    )
    estimator = make_pipeline(columns, DecisionTreeClassifier(max_depth=2, random_state=17))
    selector = GAFeatureSelectionCV(
        estimator,
        scoring="accuracy",
        cv=2,
        preserve_dataframe=True,
        refit=refit,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    downstream = make_pipeline(SimpleImputer(), DecisionTreeClassifier(random_state=17))
    pipeline = make_pipeline(selector, downstream).fit(train, y_train)
    for i, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(
            estimator, train.iloc[:, mask], y_train, cv=2, error_score="raise"
        )
        actual = [selector.cv_results_[f"split{k}_test_score"][i] for k in range(2)]
        np.testing.assert_array_equal(actual, expected)
    mask = selector.get_support()
    reference = clone(downstream).fit(train.iloc[:, mask], y_train)
    np.testing.assert_array_equal(
        pipeline.predict(held_out), reference.predict(held_out.iloc[:, mask])
    )
    if refit:
        fitted = clone(estimator).fit(train.iloc[:, mask], y_train)
        np.testing.assert_array_equal(
            selector.predict(held_out), fitted.predict(held_out.iloc[:, mask])
        )


@pytest.mark.parametrize("layout", ["direct", "grid", "union", "identity"])
def test_align_named_columns_preserves_scalar_text_input_and_skips_empty_branches(layout, tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import FeatureUnion
    from sklearn.feature_extraction.text import CountVectorizer

    frame = pd.DataFrame({"amount": np.arange(40), "notes": ["red book", "green tea"] * 20})
    columns = ColumnTransformer(
        [
            ("words", CountVectorizer(), "notes"),
            ("scale", StandardScaler(), pd.Index(["amount"], dtype=object)),
        ],
        sparse_threshold=0,
    )

    def count_outputs(estimator, X):
        return estimator.transform(X).shape[1]

    model = columns
    if layout == "identity":
        identity = make_pipeline(FunctionTransformer(feature_names_out="one-to-one"))
        model = Pipeline([("identity", identity), ("columns", columns)], memory=str(tmp_path))
    elif layout == "grid":
        model = GridSearchCV(
            columns,
            {"scale__with_std": [False, True]},
            cv=2,
            scoring=count_outputs,
            error_score="raise",
        )
    elif layout == "union":
        union = FeatureUnion([("text_and_scale", "drop")])
        inner = GridSearchCV(
            union, {"text_and_scale": [columns]}, cv=2, scoring=count_outputs, error_score="raise"
        )
        model = FeatureUnion([("search", inner)])
    search = GAFeatureSelectionCV(
        model,
        scoring=count_outputs,
        preserve_dataframe="align_named_columns",
        cv=2,
        max_features=1,
        population_size=8,
        generations=0,
        random_state=17,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    ).fit(frame.iloc[:32])
    masks = search.cv_results_["features"]
    assert {tuple(mask) for mask in masks} == {(True, False), (False, True)}
    for mask, score in zip(masks, search.cv_results_["mean_test_score"]):
        assert score == (4 if mask[1] else 1)
    fitted = search.best_estimator_
    if layout == "identity":
        fitted = fitted.named_steps["columns"]
    elif layout == "grid":
        fitted = fitted.best_estimator_
    elif layout == "union":
        inner = fitted.transformer_list[0][1]
        assert type(inner.estimator) is FeatureUnion
        assert type(inner.best_estimator_) is FeatureUnion
        fitted = inner.best_estimator_.transformer_list[0][1]
    assert type(fitted) is ColumnTransformer
    assert fitted.transformers[0][2] == "notes"
    assert len(fitted.transformers[1][2]) == 0
    np.testing.assert_array_equal(
        search.best_estimator_.transform(frame.iloc[32:, search.get_support()]),
        CountVectorizer().fit(frame.notes.iloc[:32]).transform(frame.notes.iloc[32:]).toarray(),
    )
    assert list(columns.transformers[1][2]) == ["amount"]
    assert columns.transformers[0][2] == "notes"


@pytest.mark.parametrize("parameter", ["func", "feature_names_out", "validate"])
def test_inner_search_aligns_names_only_when_candidate_preserves_input_labels(parameter):
    from contextlib import nullcontext
    from sklearn.compose import ColumnTransformer

    def rename_frame(X):
        return X.rename(columns={"left": "right"})

    def rename_output(transformer, input_features):
        return ["right"]

    def width(estimator, X):
        return estimator.transform(X).shape[1]

    frame = pd.DataFrame({"left": np.arange(24), "right": np.arange(24) + 100})
    choices = {
        "func": [None, rename_frame],
        "feature_names_out": ["one-to-one", rename_output],
        "validate": [False, True],
    }[parameter]
    step = FunctionTransformer(feature_names_out="one-to-one").set_output(transform="pandas")
    if parameter == "func":
        step = FunctionTransformer(func=rename_frame)
    if parameter == "feature_names_out":
        # The grid replaces this placeholder before every fit.
        step.set_params(feature_names_out=np.array(["x", "y"]))
    if parameter == "validate":
        step.set_params(validate=np.array([False, True]))
    pipeline = Pipeline(
        [
            ("input", step),
            ("cols", ColumnTransformer([("right", "passthrough", ["right"])])),
        ]
    )
    inner = GridSearchCV(
        pipeline,
        {"cols__verbose": [False], f"input__{parameter}": choices},
        cv=2,
        scoring=width,
        error_score=np.nan if parameter == "validate" else "raise",
    )
    selector = GAFeatureSelectionCV(
        inner,
        cv=2,
        scoring=width,
        preserve_dataframe="align_named_columns",
        population_config=PopulationConfig(warm_start_masks=[[True, False]]),
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        error_score="raise",
        verbose=False,
    )
    # The validating candidate uses its own output schema and lacks "right".
    with pytest.warns(FitFailedWarning) if parameter == "validate" else nullcontext():
        selector.fit(frame.iloc[:20], callbacks=CVBudgetStopping(1))
    fitted = selector.best_estimator_
    expected_scores = [0, np.nan] if parameter == "validate" else [0, 1]
    np.testing.assert_array_equal(fitted.cv_results_["mean_test_score"], expected_scores)
    selected = frame.iloc[20:, :1]
    expected = selected.iloc[:, :0] if parameter == "validate" else selected
    np.testing.assert_array_equal(fitted.transform(selected), expected)
    assert pipeline.named_steps["cols"].transformers[0][2] == ["right"]


@pytest.mark.parametrize(
    "mode, names",
    [
        (True, ["amount", "length"]),
        ("align_named_columns", ["amount", "typo"]),
        ("align_named_columns", np.str_("amount")),
        ("align_named_columns", [np.str_("amount")]),
    ],
)
def test_fixed_column_errors_reach_the_search(mode, names):
    from sklearn.compose import ColumnTransformer

    X = pd.DataFrame({"amount": np.arange(24), "length": np.arange(24) + 2})
    estimator = make_pipeline(
        ColumnTransformer([("scale", StandardScaler(), names)], remainder="passthrough"),
        DecisionTreeRegressor(random_state=17),
    )
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        max_features=1,
        preserve_dataframe=mode,
        population_config=PopulationConfig(warm_start_masks=[[False, True]]),
        population_size=4,
        generations=0,
        n_jobs=1,
        verbose=False,
        random_state=17,
        error_score="raise",
    )
    with pytest.raises(ValueError, match="column"):
        selector.fit(X, X["amount"], callbacks=CVBudgetStopping(1))


@pytest.mark.parametrize(
    "start, stop, retained",
    [
        ("start", "end", ["middle"]),
        ("start", "middle", ["middle"]),
        (None, "end", ["before", "middle"]),
        ("start", None, ["middle", "after"]),
    ],
)
def test_aligned_label_slices_keep_the_original_column_interval(start, stop, retained):
    from sklearn.compose import make_column_transformer

    frame = pd.DataFrame(
        np.arange(120).reshape(24, 5), columns=["before", "start", "middle", "end", "after"]
    )
    mask = [True, False, True, False, True]
    prep = make_column_transformer(("passthrough", slice(start, stop)))
    pipeline = make_pipeline(prep, DecisionTreeRegressor(random_state=17))
    search = GAFeatureSelectionCV(
        pipeline,
        preserve_dataframe="align_named_columns",
        population_config=PopulationConfig(warm_start_masks=[mask]),
        population_size=4,
        generations=0,
        random_state=17,
        cv=2,
        n_jobs=1,
        error_score="raise",
        verbose=False,
    ).fit(frame.iloc[:20], frame["middle"].iloc[:20], callbacks=CVBudgetStopping(1))

    held_out = frame.iloc[20:]
    np.testing.assert_array_equal(search.get_support(), mask)
    np.testing.assert_array_equal(
        search.best_estimator_[:-1].transform(held_out.loc[:, mask]), held_out[retained]
    )


def test_feature_selection_keeps_nan_validation_inside_the_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_iris(return_X_y=True)
    X[::11] = np.nan
    selector = GAFeatureSelectionCV(
        make_pipeline(StandardScaler(with_mean=False), LogisticRegression()),
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=31,
        verbose=False,
        error_score="raise",
    )
    with pytest.raises(ValueError, match="LogisticRegression does not accept missing values"):
        selector.fit(sparse.csc_matrix(X), y)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_feature_union_combines_imputation_and_missing_indicators_inside_folds(as_sparse):
    from sklearn.impute import MissingIndicator, SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import FeatureUnion

    X, y = load_diabetes(return_X_y=True)
    X, y = X[:90], y[:90]
    X[::6, ::2] = np.nan
    X[1::5, 1::2] = np.nan
    if as_sparse:
        X = sparse.csr_matrix(X)
    union = FeatureUnion(
        [
            (
                "values",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler(with_mean=False)),
            ),
            ("missing", MissingIndicator(features="all")),
            ("unused", "drop"),
        ]
    )
    estimator = make_pipeline(union, Ridge())
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(X[:-12], y[:-12])
    for row, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(estimator, X[:-12, mask], y[:-12], cv=2, error_score="raise")
        actual = [selector.cv_results_[f"split{k}_test_score"][row] for k in range(2)]
        np.testing.assert_allclose(actual, expected)
    mask = selector.get_support()
    reference = clone(estimator).fit(X[:-12, mask], y[:-12])
    np.testing.assert_allclose(selector.predict(X[-12:]), reference.predict(X[-12:, mask]))


@pytest.mark.parametrize(
    "model",
    [
        VotingClassifier(None),
        VotingClassifier([None]),
        VotingClassifier([("pending", Pipeline(steps=None))]),
        GridSearchCV(
            make_pipeline("passthrough", DecisionTreeClassifier()),
            {"passthrough": np.array(None, dtype=object)},
            cv=2,
        ),
        GridSearchCV(
            make_pipeline("passthrough", DecisionTreeClassifier()),
            {"passthrough": [123]},
            cv=2,
            error_score="raise",
        ),
    ],
    ids=["empty_voting", "invalid_member", "pending_pipeline", "invalid_grid", "invalid_step"],
)
def test_unconfigured_feature_selector_can_be_inspected_before_fit(model):
    selector = GAFeatureSelectionCV(
        model,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    )
    assert is_classifier(clone(selector))
    X, y = load_iris(return_X_y=True)
    with pytest.raises((ValueError, TypeError)) as native:
        cross_validate(selector.estimator, X, y, cv=2, error_score="raise")
    with pytest.raises(type(native.value)) as wrapped:
        selector.fit(X, y)
    assert str(wrapped.value) == str(native.value)


@pytest.mark.parametrize("family", ["classifier", "regressor"])
@pytest.mark.parametrize("raw", ["categories", "sparse_missing"])
@pytest.mark.parametrize("ensemble", ["voting", "stacking", "bagging"])
def test_ensemble_models_share_original_selected_columns(family, raw, ensemble):
    from sklearn.ensemble import (
        BaggingClassifier,
        BaggingRegressor,
        StackingClassifier,
        StackingRegressor,
        VotingClassifier,
        VotingRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge

    y = np.tile([0, 0, 1, 1], 20)
    if raw == "categories":
        # Both representations map to the same number in the numeric branch.
        X = np.where(np.column_stack((y, np.tile([0, 1], 40))), "01", "1").astype(object)
        prep = OneHotEncoder(handle_unknown="ignore")
    else:
        X = np.column_stack((y, np.tile([0, 1], 40))).astype(float)
        X[::9, :] = np.nan
        X = sparse.csr_matrix(X)
        prep = SimpleImputer()
    model = LogisticRegression() if family == "classifier" else Ridge()
    second = SimpleImputer(strategy="median") if raw == "sparse_missing" else StandardScaler()
    learners = [
        ("a", make_pipeline(prep, model)),
        ("b", make_pipeline(second, model)),
        ("skip", "drop"),
    ]
    if ensemble == "bagging":
        bag = BaggingClassifier if family == "classifier" else BaggingRegressor
        estimator = bag(make_pipeline(prep, model), n_estimators=3, random_state=17)
    elif ensemble == "stacking":
        stack = StackingClassifier if family == "classifier" else StackingRegressor
        passthrough = raw == "sparse_missing"
        final = make_pipeline(SimpleImputer(), model) if passthrough else None
        estimator = stack(learners, cv=2, passthrough=passthrough, final_estimator=final)
    else:
        estimator = (
            VotingClassifier(learners, voting="soft")
            if family == "classifier"
            else VotingRegressor(learners)
        )
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=1,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(X[:-8], y[:-8])
    for i, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(estimator, X[:-8, mask], y[:-8], cv=2, error_score="raise")
        actual = [selector.cv_results_[f"split{k}_test_score"][i] for k in range(2)]
        np.testing.assert_allclose(actual, expected)
    mask = selector.get_support()
    reference = clone(estimator).fit(X[:-8, mask], y[:-8])
    np.testing.assert_allclose(selector.predict(X[-8:]), reference.predict(X[-8:, mask]))


@pytest.mark.parametrize("base_kind", ["pipeline", "grid", "stack"])
def test_adaboost_regression_uses_original_categories_for_each_mask(base_kind):
    from sklearn.ensemble import AdaBoostRegressor, StackingRegressor
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    y = np.tile([0, 1], 36)
    X = np.where(np.column_stack((y, 1 - y)), "01", "1").astype(object)
    encoder = OneHotEncoder(handle_unknown="ignore")
    base = make_pipeline(encoder, DecisionTreeRegressor(max_depth=2, random_state=11))
    if base_kind == "stack":
        X = X.astype(str)
        # hstack promotes the numeric prediction to a string alongside Unicode columns.
        base = StackingRegressor(
            [("prior", DummyRegressor(strategy="constant", constant=0.5))],
            passthrough=True,
            final_estimator=make_pipeline(
                OneHotEncoder(categories=[["0.5"], ["01", "1"]]), Ridge()
            ),
            cv=2,
        )
    model = AdaBoostRegressor(base, n_estimators=2, random_state=11)
    if base_kind == "grid":
        model = GridSearchCV(
            AdaBoostRegressor(n_estimators=2, random_state=11),
            {"estimator": [base]},
            cv=2,
            error_score="raise",
        )
    selector = _fit_small_feature_selector(model, X[:-8], y[:-8], max_features=1)
    mask = selector.get_support()
    native = clone(model).fit(X[:-8, mask], y[:-8])
    np.testing.assert_array_equal(
        selector.predict(X[-8:].tolist()), native.predict(X[-8:, mask].tolist())
    )
    for index, columns in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(model, X[:-8, columns], y[:-8], cv=2, error_score="raise")
        actual = [selector.cv_results_[f"split{fold}_test_score"][index] for fold in range(2)]
        np.testing.assert_allclose(actual, expected)
    missing = X[:2].astype(object)
    missing[0, :] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        native.predict(missing[:, mask])
    with pytest.raises(ValueError, match="NaN"):
        selector.predict(missing)


@pytest.mark.parametrize("wrapper", ["direct", "grid", "pipeline_grid"])
def test_adaboost_regression_validates_mixed_lists_before_encoding(wrapper):
    from sklearn.ensemble import AdaBoostRegressor

    X = [[1], ["1"], [2], ["2"]] * 16
    y = np.tile([0, 0, 1, 1], 16)
    base = make_pipeline(OneHotEncoder(), DecisionTreeRegressor(random_state=11))
    model = AdaBoostRegressor(base, n_estimators=2, random_state=11)
    if wrapper == "grid":
        model = GridSearchCV(model, {"estimator": [base]}, cv=2, error_score="raise")
    elif wrapper == "pipeline_grid":
        model = GridSearchCV(
            make_pipeline("passthrough", model),
            {"adaboostregressor__n_estimators": [2]},
            cv=2,
            error_score="raise",
        )
    native = clone(model).fit(X[:-4], y[:-4])
    selector = _fit_small_feature_selector(model, X[:-4], y[:-4], max_features=1)
    np.testing.assert_array_equal(selector.predict(X[-4:]), native.predict(X[-4:]))


def test_adaboost_numeric_pipeline_accepts_numeric_object_arrays():
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.linear_model import Ridge

    X, y = load_diabetes(return_X_y=True)
    model = AdaBoostRegressor(
        make_pipeline(FunctionTransformer(np.log1p), Ridge()), n_estimators=2, random_state=11
    )
    selector = _fit_small_feature_selector(model, X[:60].astype(object), y[:60])
    mask = selector.get_support()
    native = clone(model).fit(X[:60, mask], y[:60])
    np.testing.assert_allclose(selector.predict(X[60:65]), native.predict(X[60:65, mask]))


class _PlainScaler:
    def get_params(self, deep=True):
        return {}

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler(with_mean=False).fit(X)
        return self

    def transform(self, X):
        return self.scaler_.transform(X)


@pytest.mark.parametrize("data_format", ["dense", "csr"])
def test_cached_pipeline_accepts_a_cloneable_transformer_without_tags(tmp_path, data_format):
    features, labels = load_iris(return_X_y=True)
    train, test = train_test_split(np.arange(len(features)), stratify=labels, random_state=11)
    if data_format == "csr":
        features = sparse.csr_matrix(features)
    scaler = _PlainScaler()
    model = make_pipeline(scaler, KNeighborsClassifier(n_neighbors=3), memory=str(tmp_path))
    selector = _fit_small_feature_selector(model, features[train], labels[train])
    mask = selector.get_support()
    native = clone(model).set_params(memory=None)
    expected = cross_val_score(native, features[train][:, mask], labels[train], cv=2)
    assert selector.best_score_ == pytest.approx(expected.mean())
    native.fit(features[train][:, mask], labels[train])
    np.testing.assert_array_equal(
        selector.predict(features[test]), native.predict(features[test][:, mask])
    )
    assert not hasattr(scaler, "scaler_")


def test_adaboost_can_fit_a_custom_regressor_without_estimator_tags():
    from sklearn.ensemble import AdaBoostRegressor

    class MeanRegressor:
        def get_params(self, deep=True):
            return {}

        def set_params(self):
            return self

        def fit(self, X, y):
            self.mean_ = np.mean(y)
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    X, y = load_diabetes(return_X_y=True)
    model = AdaBoostRegressor(MeanRegressor(), n_estimators=2, random_state=11)
    selector = _fit_small_feature_selector(model, X[:60], y[:60])
    mask = selector.get_support()
    native = clone(model).fit(X[:60, mask], y[:60])
    np.testing.assert_allclose(selector.predict(X[60:65]), native.predict(X[60:65, mask]))


@pytest.mark.parametrize("passthrough", [False, True])
def test_stacking_final_encoder_sees_categories_only_with_passthrough(passthrough):
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression

    y = np.tile([0, 1], 36)
    X = np.where(np.column_stack((y, 1 - y)), "01", "1").astype(object)
    model = StackingClassifier(
        [("numeric", make_pipeline(StandardScaler(), LogisticRegression()))],
        final_estimator=make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression()),
        cv=2,
        passthrough=passthrough,
    )
    selector = GAFeatureSelectionCV(
        model,
        cv=2,
        population_size=4,
        generations=0,
        max_features=1,
        n_jobs=1,
        random_state=17,
        error_score="raise",
        verbose=False,
    ).fit(X[:-8], y[:-8])
    mask = selector.get_support()
    expected = clone(model).fit(X[:-8, mask], y[:-8])
    np.testing.assert_allclose(selector.predict_proba(X[-8:]), expected.predict_proba(X[-8:, mask]))
    if passthrough:
        np.testing.assert_array_equal(selector.transform(X[-8:]), X[-8:, mask])


def test_invalid_stacking_passthrough_reports_parameter_error():
    from sklearn.ensemble import StackingClassifier

    stack = StackingClassifier([("base", DummyClassifier())], passthrough=np.array([True, False]))
    selector = GAFeatureSelectionCV(
        stack,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        verbose=False,
        error_score="raise",
    )
    with pytest.raises(ValueError, match="passthrough"):
        selector.fit(*load_iris(return_X_y=True))


@pytest.mark.parametrize(
    "train_list, tune_passthrough", [(False, False), (True, False), (True, True)]
)
def test_stacking_passthrough_keeps_prediction_categories_with_text_lists(
    train_list, tune_passthrough
):
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression

    labels = np.tile([0, 1], 36)
    features = np.where(np.column_stack((labels, labels)), "01", "1")
    # Stacking concatenates numeric probabilities and Unicode input as text.
    encoder = OneHotEncoder(categories=[["0.5"], ["01", "1"]])
    estimator = StackingClassifier(
        [("prior", DummyClassifier())],
        final_estimator=make_pipeline(encoder, LogisticRegression()),
        passthrough=True,
        cv=2,
    )
    if tune_passthrough:
        estimator = GridSearchCV(
            estimator.set_params(passthrough=False, final_estimator=None),
            {
                "passthrough": [True],
                "final_estimator": [make_pipeline(encoder, LogisticRegression())],
            },
            cv=2,
            error_score="raise",
        )
    train = features[:-8].tolist() if train_list else features[:-8]
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        max_features=1,
        population_size=4,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=17,
        error_score="raise",
    ).fit(train, labels[:-8])
    mask = selector.get_support()
    native = clone(estimator).fit(features[:-8, mask], labels[:-8])
    for held_out in (features[-8:], features[-8:].tolist()):
        np.testing.assert_allclose(
            selector.predict_proba(held_out), native.predict_proba(features[-8:, mask])
        )

    selector.set_params(estimator=make_pipeline(OneHotEncoder(), LogisticRegression()))
    np.testing.assert_allclose(
        selector.predict_proba(features[-8:].tolist()), native.predict_proba(features[-8:, mask])
    )


@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("old_imputer", [False, True])
def test_selected_columns_keep_the_fitted_missing_value_policy(refit, old_imputer, tmp_path):
    import pickle
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    train, test, target, _ = train_test_split(X, y, stratify=y, random_state=7)
    test[::4] = np.nan
    model = LogisticRegression(max_iter=300)
    selector = GAFeatureSelectionCV(
        make_pipeline(SimpleImputer() if old_imputer else "passthrough", model),
        population_size=4,
        generations=0,
        max_features=2,
        cv=2,
        n_jobs=1,
        refit=refit,
        random_state=7,
        verbose=False,
        error_score="raise",
    ).fit(train, target)
    if old_imputer and not refit:
        # Recover the mask's original policy from a legacy file while its template is available.
        del selector._selection_input_
        selector = pickle.loads(pickle.dumps(selector))
    selector.set_params(
        estimator__steps=[
            ("prep", "passthrough" if old_imputer else SimpleImputer()),
            ("model", model),
        ]
    )
    if old_imputer and not refit:
        selector = pickle.loads(pickle.dumps(selector))
    mask = selector.get_support()
    if old_imputer:
        for X_new in (test, sparse.csc_matrix(test)):
            selected = selector.transform(X_new)
            np.testing.assert_array_equal(
                selected.toarray() if sparse.issparse(selected) else selected, test[:, mask]
            )
            if refit:
                np.testing.assert_array_equal(
                    selector.predict(X_new), selector.best_estimator_.predict(X_new[:, mask])
                )
        restored = selector.inverse_transform(test[:, mask])
        np.testing.assert_array_equal(restored[:, mask], test[:, mask])
        if refit:
            # A previous release saved the trained winner and the newly configured
            # template, without separate validation settings for the fitted mask.
            path = tmp_path / "selector.pkl"
            selector.save(path)
            snapshot = pickle.loads(path.read_bytes())
            snapshot["estimator_state"].pop("_selection_input_", None)
            path.write_bytes(pickle.dumps(snapshot))
            loaded = clone(selector)
            loaded.load(path)
            np.testing.assert_array_equal(loaded.predict(test), selector.predict(test))
    else:
        with pytest.raises(ValueError, match="NaN"):
            selector.transform(test)
        with pytest.raises(ValueError, match="NaN"):
            selector.inverse_transform(test[:, mask])
        if refit:
            discarded = np.flatnonzero(~mask)[0]
            held_out = train[:3].copy()
            held_out[:, discarded] = np.nan
            with pytest.raises(ValueError, match="NaN"):
                selector.predict(held_out)
        selector.fit(train, target)
        np.testing.assert_array_equal(selector.transform(test), test[:, selector.get_support()])


@pytest.mark.parametrize("layout", ["union", "pipeline"])
def test_feature_selection_passes_missing_values_through_identity_steps(layout):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_union

    X, y = load_iris(return_X_y=True)
    X[::6] = np.nan
    if layout == "union":
        preprocessing = make_union(FunctionTransformer(), SimpleImputer())
        identity_param = "estimator__featureunion__functiontransformer__validate"
    else:
        preprocessing = make_pipeline(FunctionTransformer(), SimpleImputer())
        identity_param = "estimator__pipeline__functiontransformer__validate"
    estimator = make_pipeline(preprocessing, DecisionTreeClassifier(random_state=17))
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(X, y)
    mask = selector.get_support()
    expected = cross_val_score(estimator, X[:, mask], y, cv=2, error_score="raise")
    assert selector.best_score_ == pytest.approx(expected.mean())
    finite = np.isfinite(X).all(axis=1)
    strict = clone(selector).set_params(**{identity_param: True})
    strict.fit(X[finite], y[finite])
    with pytest.raises(ValueError, match="Input X contains NaN"):
        strict.transform(X)


def test_parallel_feature_selection_rejects_numeric_infinity_in_object_inputs():
    from sklearn.compose import make_column_transformer

    X, y = load_iris(return_X_y=True)
    X = X.astype(object)
    estimator = make_pipeline(
        make_column_transformer((FunctionTransformer(), [0])), DummyClassifier()
    )
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    X[0, -1] = "inf"
    selector.fit(X, y)
    X[0, -1] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        selector.transform(X)
    with pytest.raises(ValueError, match="infinity"):
        selector.fit(X, y)


@pytest.mark.parametrize("preprocessing", ["union", "columns", "encoder"])
@pytest.mark.parametrize(
    "layout, code_type, base",
    [
        ("array", "category", None),
        ("list", "category", None),
        ("frame", "category", None),
        ("list", "int64", 2**53),
        ("frame", "int64", -(2**53) - 1),
        ("frame", "uint64", 2**64 - 2),
        ("frame", "Int64", 2**53),
        ("sparse_code", "int64", 2**53),
        ("sparse_visits", "uint64", 2**64 - 2),
    ],
)
def test_encoders_keep_distinct_input_categories(preprocessing, layout, code_type, base):
    from sklearn.compose import make_column_transformer
    from sklearn.pipeline import make_union

    codes = ["01", "1"] if base is None else [base, base + 1]
    frame = pd.DataFrame(
        {
            "code": pd.array([codes[0], codes[0], codes[1], codes[1]] * 16, dtype=code_type),
            "visits": pd.array([1, 2, 1, 2] * 16, dtype="Int64" if base is None else "float64"),
        }
    )
    raw = frame.to_numpy(dtype=object)
    if layout.startswith("sparse_"):
        column = layout.removeprefix("sparse_")
        fill = codes[1] if column == "code" else 1.0
        frame[column] = frame[column].astype(pd.SparseDtype(frame[column].dtype, fill))
    X = {"array": raw, "list": raw.tolist()}.get(layout, frame)
    y = np.tile([0, 1, 1, 0], 16)
    encoder = OneHotEncoder(sparse_output=False)
    if preprocessing == "columns":
        prep = make_column_transformer((encoder, [0]), remainder=StandardScaler())
    elif preprocessing == "union":
        prep = make_union(encoder, StandardScaler())
    else:
        prep = encoder
    classifier = make_pipeline(prep, DecisionTreeClassifier(random_state=17))
    selector = GAFeatureSelectionCV(
        classifier,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(X[:-8], y[:-8])
    for i, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(classifier, raw[:-8, mask], y[:-8], cv=2, error_score="raise")
        actual = [selector.cv_results_[f"split{k}_test_score"][i] for k in range(2)]
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(selector.predict(X[-8:]), y[-8:])
    if layout.startswith("sparse_"):
        with pytest.warns(UserWarning, match="converted to a dense numpy array"):
            selected = selector.transform(X[-8:])
    else:
        selected = selector.transform(X[-8:])
    np.testing.assert_array_equal(selected, raw[-8:, selector.get_support()])
    if base is not None:
        # The first two rows can be lossless in a floating array even if the
        # full training matrix contained an ID that needed object storage.
        for i in (0, 2):
            np.testing.assert_array_equal(selector.predict(X[i : i + 1]), y[i : i + 1])


@pytest.mark.parametrize("layout", ["list", "frame"])
@pytest.mark.parametrize("invalid, message", [(np.inf, "infinity"), (1j, "Complex data")])
def test_encoder_projections_validate_numeric_inputs(layout, invalid, message):
    y = np.tile([0, 1], 12)
    frame = pd.DataFrame({"code": 2**53 + y, "measurement": y.astype(float)})

    def data(df):
        return df.to_numpy(dtype=object).tolist() if layout == "list" else df

    selector = GAFeatureSelectionCV(
        make_pipeline(
            OneHotEncoder(handle_unknown="ignore"), DecisionTreeClassifier(random_state=0)
        ),
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(data(frame), y)
    frame["measurement"] = invalid
    with pytest.raises(ValueError, match=message):
        selector.predict(data(frame))
    if invalid == 1j:
        with pytest.raises(ValueError, match=message):
            selector.transform(data(frame))
    with pytest.raises(ValueError, match=message):
        selector.fit(data(frame), y)


@pytest.mark.parametrize("sparse_frame", [False, True])
def test_encoder_projection_keeps_lossless_numeric_storage_on_refit(sparse_frame):
    from sklearn.compose import make_column_transformer

    y = np.tile([0, 1], 12)
    frame = pd.DataFrame({"id": 2**53 + y, "measurement": y.astype(float)})
    estimator = make_pipeline(
        make_column_transformer((StandardScaler(with_mean=False), slice(0, None))),
        DecisionTreeClassifier(random_state=0),
    )
    selector = GAFeatureSelectionCV(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    ).fit(frame, y)
    assert selector.transform(frame).dtype == object
    frame["id"] = 2**53 + 2 * y
    if sparse_frame:
        frame = frame.astype(
            {"id": pd.SparseDtype("int64", 0), "measurement": pd.SparseDtype("float64", 0)}
        )
    selector.fit(frame, y)
    result = selector.transform(frame)
    assert sparse.issparse(result) == sparse_frame
    assert result.dtype == np.float64
    expected = frame.to_numpy()[:, selector.get_support()]
    np.testing.assert_array_equal(result.toarray() if sparse_frame else result, expected)
    np.testing.assert_array_equal(selector.predict(frame), selector.best_estimator_.predict(result))


@pytest.mark.parametrize("container", [sparse.csc_matrix, sparse.csc_array])
@pytest.mark.parametrize("custom_transform", [False, True])
def test_transform_csc_converts_only_selected_columns(container, custom_transform, monkeypatch):
    from sklearn.feature_selection import SelectorMixin

    class CSRSelector(GAFeatureSelectionCV):
        def _transform(self, X):
            assert X.format == "csr"
            return super()._transform(X)

    X, y = load_iris(return_X_y=True)
    selector_type = CSRSelector if custom_transform else GAFeatureSelectionCV
    selector = selector_type(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        refit=False,
    ).fit(X, y)
    large = np.tile(X, (80, 1))
    large[::121, :] = np.nan
    data = container(large)
    expected = SelectorMixin.transform(selector, data)
    tocsr = container.tocsr
    converted_shapes = []

    def record_conversion(matrix, *args, **kwargs):
        converted_shapes.append(matrix.shape)
        return tocsr(matrix, *args, **kwargs)

    monkeypatch.setattr(container, "tocsr", record_conversion)
    result = selector.transform(data)
    assert converted_shapes == [data.shape if custom_transform else expected.shape]
    assert type(result) is type(expected)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result.indptr, expected.indptr)
    np.testing.assert_array_equal(result.indices, expected.indices)
    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_array_equal(data.toarray(), large)


@pytest.mark.parametrize(
    "mode, invalid, message",
    [("plain", np.nan, "NaN"), ("imputer", np.inf, "infinity"), ("strict_selector", np.nan, "NaN")],
)
def test_transform_validates_discarded_columns_and_sparse_output_mode(mode, invalid, message):
    from sklearn.compose import make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression

    class StrictSelector(GAFeatureSelectionCV):
        def _more_tags(self):
            return {**super()._more_tags(), "allow_nan": False}

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.input_tags.allow_nan = False
            return tags

    X, y = load_iris(return_X_y=True)
    estimator = LogisticRegression()
    if mode != "plain":
        estimator = make_pipeline(
            make_column_transformer((SimpleImputer(), slice(0, None))), estimator
        )
    selector_type = StrictSelector if mode == "strict_selector" else GAFeatureSelectionCV
    selector = selector_type(
        estimator,
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        refit=False,
    ).fit(X, y)
    large = np.tile(X, (80, 1))
    large[0, np.flatnonzero(~selector.get_support())[0]] = invalid
    for data in (large, sparse.csr_matrix(large), sparse.csc_matrix(large)):
        with pytest.raises(ValueError, match=message):
            selector.transform(data)
    selector.set_output(transform="pandas")
    with pytest.raises(ValueError, match="scipy sparse matrix"):
        selector.transform(sparse.csc_matrix(np.tile(X, (80, 1))))


@pytest.mark.parametrize(
    "container", [sparse.csc_matrix, sparse.csc_array, sparse.csr_matrix, sparse.csr_array]
)
def test_inverse_transform_rebuilds_sparse_pointers_directly(container, monkeypatch):
    from sklearn import config_context, get_config
    from sklearn.feature_selection import SelectorMixin

    X, y = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        population_size=4,
        generations=0,
        max_features=2,
        n_jobs=1,
        random_state=0,
        verbose=False,
        refit=False,
    ).fit(X, y)
    selected = X[:20, selector.get_support()].copy()
    selected[0, 0] = np.nan
    selected[3, 0] = 0
    reduced = container(selected)
    configs = [{"sparse_interface": kind} for kind in ("spmatrix", "sparray")]
    if "sparse_interface" not in get_config():
        configs = [{}]
    check_array = genetic_search.check_array
    validated_shapes = []

    def record_validation(data, *args, **kwargs):
        validated_shapes.append(data.shape)
        return check_array(data, *args, **kwargs)

    for config in configs:
        with config_context(**config):
            expected = SelectorMixin.inverse_transform(selector, reduced)
            with monkeypatch.context() as changes:
                changes.setattr(genetic_search, "check_array", record_validation)
                actual = selector.inverse_transform(reduced)
            assert not validated_shapes
            assert type(actual) is type(expected)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            for name in ("indptr", "indices", "data"):
                observed, reference = getattr(actual, name), getattr(expected, name)
                assert observed.dtype == reference.dtype
                np.testing.assert_array_equal(observed, reference)
                source = getattr(reduced, name)
                assert np.shares_memory(observed, source) == np.shares_memory(reference, source)
            with pytest.raises(ValueError, match="different shape"):
                selector.inverse_transform(container(np.zeros((5, reduced.shape[1] + 1))))


def test_inverse_transform_keeps_dense_validation_for_strict_estimators():
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        LogisticRegression(),
        cv=2,
        population_size=4,
        generations=0,
        refit=False,
        n_jobs=1,
        random_state=31,
        verbose=False,
    ).fit(X, y)
    reduced = selector.transform(X)
    reduced[0, 0] = np.nan
    with pytest.raises(ValueError, match="Input contains NaN|Input X contains NaN"):
        selector.inverse_transform(reduced)


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("multiclass", [False, True])
def test_feature_selector_supports_external_auc_and_stratification(backend, multiclass):
    if backend != "deap":
        pytest.importorskip(backend)
    X, y = load_iris(return_X_y=True)
    if not multiclass:
        X, y = X[y < 2], y[y < 2]
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=31),
        optimizer_backend=backend,
        max_features=2,
        cv=2,
        population_size=6,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    )
    assert not hasattr(selector, "classes_")
    metric = "roc_auc_ovr" if multiclass else "roc_auc"
    result = cross_validate(
        selector,
        X,
        y,
        cv=3,
        scoring=metric,
        return_estimator=True,
        return_indices=True,
        error_score="raise",
    )
    folds = list(StratifiedKFold(3).split(X, y))
    expected = cross_val_score(selector, X, y, cv=folds, scoring=metric, error_score="raise")
    assert is_classifier(selector)
    np.testing.assert_array_equal(result["test_score"], expected)
    for actual, (_, test) in zip(result["indices"]["test"], folds, strict=True):
        np.testing.assert_array_equal(actual, test)
    for fitted in result["estimator"]:
        np.testing.assert_array_equal(fitted.classes_, np.unique(y))
    transformer = clone(selector).set_params(refit=False).fit(X, y)
    assert not is_classifier(transformer)
    assert not hasattr(transformer, "classes_")
    assert transformer.transform(X).shape[1] == transformer.n_features_


def test_refitted_feature_selector_is_a_regressor():
    X, y = load_diabetes(return_X_y=True)
    selector = GAFeatureSelectionCV(
        DecisionTreeRegressor(random_state=31),
        cv=2,
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    )
    assert is_regressor(selector)
    assert not is_regressor(clone(selector).set_params(refit=False))
    assert np.isfinite(cross_val_score(selector, X, y, cv=3, scoring="r2")).all()


def test_outlier_selector_exposes_refitted_sample_scores():
    X, _ = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        IsolationForest(n_estimators=5, random_state=31, n_jobs=1),
        cv=2,
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    ).fit(X)
    assert is_outlier_detector(selector)
    selection_only = clone(selector).set_params(refit=False)
    assert not is_outlier_detector(selection_only)
    pipeline = make_pipeline(selection_only)
    assert not hasattr(pipeline, "score_samples")
    pipeline.fit(X)
    assert not hasattr(pipeline, "score_samples")
    expected = selector.best_estimator_.score_samples(selector.transform(X))
    np.testing.assert_array_equal(selector.score_samples(X), expected)
    assert selector.score(X) == pytest.approx(expected.mean())
    weights = np.arange(1, len(X) + 1)
    assert selector.score(X, sample_weight=weights) == pytest.approx(
        np.average(expected, weights=weights)
    )


@pytest.mark.parametrize(
    "scoring, refit, objective_metric",
    [
        (None, True, None),
        ("accuracy", True, None),
        ({"acc": "accuracy", "f1": "f1_macro"}, "acc", None),
        ({"acc": "accuracy", "f1": "f1_macro"}, lambda results: 0, "acc"),
    ],
)
def test_feature_selector_weighted_score_uses_the_refitted_objective(
    scoring, refit, objective_metric
):
    X, y = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(max_depth=1, random_state=31),
        cv=2,
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
        scoring=scoring,
        refit=refit,
        objective_metric=objective_metric,
    ).fit(X, y)
    weights = np.arange(1, len(y) + 1)
    expected = accuracy_score(y, selector.predict(X), sample_weight=weights)
    assert expected != accuracy_score(y, selector.predict(X))
    assert selector.score(X, y, sample_weight=weights) == pytest.approx(expected)


@pytest.mark.parametrize("route", [False, True])
def test_feature_selector_scores_weighted_pipeline_output(route):
    from sklearn import config_context
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_iris(return_X_y=True)
    weights = np.arange(1, len(y) + 1)
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(max_depth=1, random_state=31),
        cv=2,
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    )
    with config_context(enable_metadata_routing=route):
        if route:
            selector.set_score_request(sample_weight=True)
        pipeline = make_pipeline(StandardScaler(), selector).fit(X, y)
        expected = accuracy_score(y, pipeline.predict(X), sample_weight=weights)
        assert pipeline.score(X, y, sample_weight=weights) == pytest.approx(expected)


@pytest.mark.parametrize("alias", ["sample_weight", "weights"])
def test_external_validation_routes_only_held_out_score_weights(alias):
    from sklearn import config_context

    class UnweightedFitTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, check_input=True):
            assert sample_weight is None
            return super().fit(X, y, check_input=check_input)

    X, y = load_iris(return_X_y=True)
    weights = np.arange(1, len(y) + 1)
    selector = GAFeatureSelectionCV(
        UnweightedFitTree(max_depth=1, random_state=31),
        cv=2,
        population_size=4,
        generations=0,
        random_state=31,
        n_jobs=1,
        verbose=False,
    )
    with config_context(enable_metadata_routing=True):
        selector.estimator.set_fit_request(sample_weight=False).set_score_request(
            sample_weight=False
        )
        selector.set_score_request(sample_weight=True if alias == "sample_weight" else alias)
        scores = cross_validate(
            selector,
            X,
            y,
            cv=3,
            params={alias: weights},
            return_indices=True,
            return_estimator=True,
            error_score="raise",
        )
    for fitted, indices, value in zip(
        scores["estimator"], scores["indices"]["test"], scores["test_score"], strict=True
    ):
        expected = accuracy_score(
            y[indices], fitted.predict(X[indices]), sample_weight=weights[indices]
        )
        assert value == pytest.approx(expected)


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("group_request", ["splitter", "explicit", "alias"])
def test_pipeline_routes_fit_metadata_to_a_feature_selector(backend, refit, group_request):
    from sklearn import config_context
    from sklearn.pipeline import make_pipeline

    if backend != "deap":
        pytest.importorskip(backend)
    rows = np.arange(36)
    X = np.column_stack([rows + offset * len(rows) for offset in range(4)])
    y = rows % 2
    groups = rows // 6
    training = rows + 1
    evaluation = rows[::-1] + 100
    observed = []

    class WeightCheckingTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None, check_input=True):
            np.testing.assert_array_equal(sample_weight, training[X[:, 0] % len(rows)])
            return super().fit(X, y, sample_weight=sample_weight, check_input=check_input)

    def weighted_accuracy(y_true, y_pred, sample_weight=None):
        observed.append(np.asarray(sample_weight).tolist())
        return accuracy_score(y_true, y_pred, sample_weight=sample_weight)

    with config_context(enable_metadata_routing=True):
        estimator = WeightCheckingTree(random_state=31).set_fit_request(
            sample_weight="training_weight"
        )
        scorer = make_scorer(weighted_accuracy).set_score_request(sample_weight="evaluation_weight")
        selector = GAFeatureSelectionCV(
            estimator,
            optimizer_backend=backend,
            scoring={"acc": scorer, "secondary": "balanced_accuracy"},
            refit="acc" if refit else False,
            objective_metric=None if refit else "acc",
            cv=GroupKFold(2),
            population_size=6,
            generations=0,
            max_features=2,
            random_state=31,
            n_jobs=1,
            verbose=False,
            error_score="raise",
        )
        group_name = "groups"
        if group_request == "explicit":
            selector.set_fit_request(groups=True)
        elif group_request == "alias":
            group_name = "selection_groups"
            selector.set_fit_request(groups=group_name)
        pipeline = (
            make_pipeline(selector)
            if refit
            else make_pipeline(selector, DecisionTreeClassifier(random_state=31))
        )
        pipeline.fit(
            X, y, training_weight=training, evaluation_weight=evaluation, **{group_name: groups}
        )
    fitted = pipeline.steps[0][1]
    np.testing.assert_array_equal(fitted.groups_, groups)
    folds = list(GroupKFold(2).split(X, y, groups))
    assert (
        observed
        == [evaluation[test].tolist() for _, test in folds] * fitted.fit_counts_["search_cv_calls"]
    )
    assert fitted.fit_counts_["refit_fits"] == int(refit)
    assert len(pipeline.predict(X)) == len(y)


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
@pytest.mark.parametrize("group_request", ["automatic", "alias"])
def test_nested_pipeline_routes_groups_to_feature_finalists_only(backend, group_request):
    from sklearn import config_context
    from sklearn.pipeline import make_pipeline

    if backend != "deap":
        pytest.importorskip(backend)
    rows = np.arange(48)
    X = np.column_stack([rows + offset * len(rows) for offset in range(4)])
    y = rows % 2
    outer_groups = rows // 6
    inner_groups = outer_groups if group_request == "automatic" else rows // 3
    observed = []

    class UngroupedSearchFolds:
        def split(self, X, y):
            return StratifiedKFold(2).split(X, y)

    class FinalistFolds(GroupKFold):
        def split(self, X, y=None, groups=None):
            observed.append(np.asarray(groups).copy())
            for train, test in super().split(X, y, groups):
                assert not np.intersect1d(groups[train], groups[test]).size
                yield train, test

    with config_context(enable_metadata_routing=True):
        selector = GAFeatureSelectionCV(
            DecisionTreeClassifier(random_state=17),
            cv=UngroupedSearchFolds(),
            final_selection=True,
            final_selection_cv=FinalistFolds(2),
            final_selection_top_k=2,
            optimizer_backend=backend,
            population_size=6,
            generations=0,
            max_features=2,
            n_jobs=1,
            random_state=17,
            verbose=False,
            error_score="raise",
        )
        params = {"groups": outer_groups}
        if group_request == "alias":
            selector.set_fit_request(groups="finalist_groups")
            params["finalist_groups"] = inner_groups
        pipeline = make_pipeline(selector, DecisionTreeClassifier(random_state=17))
        result = cross_validate(
            pipeline,
            X,
            y,
            cv=GroupKFold(3),
            params=params,
            return_indices=True,
            return_estimator=True,
            error_score="raise",
        )

    trains = result["indices"]["train"]
    assert len(observed) == len(trains) == 3
    for train, seen, fitted in zip(trains, observed, result["estimator"], strict=True):
        actual = fitted.steps[0][1]
        np.testing.assert_array_equal(seen, inner_groups[train])
        np.testing.assert_array_equal(actual.groups_, inner_groups[train])
        assert actual.fit_counts_["search_fold_fits"] == 2 * actual.fit_counts_["search_cv_calls"]
        assert actual.fit_counts_["finalist_fold_fits"] == 4


@pytest.mark.parametrize("inactive", ["refit", "final_selection", "explicit"])
@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
def test_pipeline_requests_no_groups_for_unused_finalists(inactive, search_type):
    from sklearn import config_context

    with config_context(enable_metadata_routing=True):
        search = search_type(
            DecisionTreeClassifier(),
            cv=2,
            refit=inactive != "refit",
            final_selection=inactive != "final_selection",
            final_selection_cv=GroupKFold(2),
            **({"param_grid": {"max_depth": Integer(1, 2)}} if search_type is GASearchCV else {}),
        )
        if inactive == "explicit":
            search.set_fit_request(groups=False)
        assert not search.get_metadata_routing().consumes("fit", ["groups"])


def test_pipeline_with_ungrouped_selector_allows_outer_group_kfold():
    from sklearn import config_context

    X, y = load_iris(return_X_y=True)
    groups = np.arange(len(y)) % 6
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=17),
        cv=2,
        refit=False,
        population_size=4,
        generations=0,
        random_state=17,
        n_jobs=1,
        verbose=False,
    )
    with config_context(enable_metadata_routing=True):
        result = cross_validate(
            make_pipeline(selector, DecisionTreeClassifier(random_state=17)),
            X,
            y,
            cv=GroupKFold(3),
            params={"groups": groups},
            return_indices=True,
            return_estimator=True,
            error_score="raise",
        )
    for fitted, train, test in zip(
        result["estimator"], result["indices"]["train"], result["indices"]["test"], strict=True
    ):
        assert fitted.steps[0][1].groups_ is None
        assert set(groups[train]).isdisjoint(groups[test])


@pytest.fixture
def validation_pipeline_options():
    from sklearn.pipeline import Pipeline

    return {"transform_input": ["X_val"]} if "transform_input" in Pipeline([]).get_params() else {}


@pytest.mark.parametrize(
    "named, nested", [(False, False), (True, False), (True, True), ("align_named_columns", True)]
)
def test_feature_masks_follow_validation_metadata_through_pipeline(
    named, nested, tmp_path, validation_pipeline_options
):
    from sklearn import config_context
    from joblib import parallel_config
    from sklearn.compose import make_column_transformer
    from sklearn.ensemble import HistGradientBoostingClassifier

    external = "X_val" in HistGradientBoostingClassifier().get_metadata_routing().fit.requests
    X, y = load_iris(return_X_y=True, as_frame=bool(named))
    train, validation, target, validation_y = train_test_split(
        X, y, test_size=0.25, random_state=11, stratify=y
    )

    def columns(data, mask):
        return data.iloc[:, mask] if named else data[:, mask]

    with config_context(enable_metadata_routing=True):
        learner = HistGradientBoostingClassifier(
            max_iter=4, early_stopping=True, min_samples_leaf=4, random_state=11
        )
        if external:
            learner = learner.set_fit_request(X_val="validation" if named else True, y_val=True)
        estimator = make_pipeline(
            StandardScaler(),
            learner,
            memory=str(tmp_path) if named else None,
            **validation_pipeline_options,
        )
        if nested:
            estimator = GridSearchCV(
                estimator,
                {"histgradientboostingclassifier__max_leaf_nodes": [3, 5]},
                cv=2,
                error_score="raise",
            )
        reference_estimator = clone(estimator)
        if named == "align_named_columns":
            estimator.estimator.set_params(
                standardscaler=make_column_transformer((StandardScaler(), list(train.columns)))
            )
        selector = GAFeatureSelectionCV(
            estimator,
            cv=2,
            population_size=4,
            generations=0,
            max_features=2,
            final_selection=True,
            final_selection_cv=3,
            final_selection_top_k=2,
            n_jobs=2 if external and not named else 1,
            parallel_backend="population",
            random_state=11,
            preserve_dataframe=named,
            verbose=False,
            error_score="raise",
        )

        def validation_params(data):
            key = "validation" if named else "X_val"
            return {key: data, "y_val": validation_y} if external else {}

        # Population workers receive a serialized selector when a process backend is active.
        with parallel_config(backend="loky", inner_max_num_threads=1, idle_worker_timeout=1):
            selector.fit(train, target, **validation_params(validation))

        def native_scores(mask, cv):
            return cross_val_score(
                reference_estimator,
                columns(train, mask),
                target,
                cv=cv,
                error_score="raise",
                params=validation_params(columns(validation, mask)),
            )

        for row, mask in enumerate(selector.cv_results_["features"]):
            actual = [selector.cv_results_[f"split{i}_test_score"][row] for i in range(2)]
            np.testing.assert_allclose(actual, native_scores(mask, 2))
        for candidate in selector.final_selection_results_["candidates"]:
            mask = np.asarray(candidate["params"]["features"], dtype=bool)
            np.testing.assert_allclose(candidate["cv_scores"], native_scores(mask, 3))
        mask = selector.get_support()
        reduced = columns(validation, mask)
        native = reference_estimator.fit(columns(train, mask), target, **validation_params(reduced))
        np.testing.assert_allclose(
            selector.predict_proba(validation), native.predict_proba(reduced)
        )
        winner = selector.best_estimator_
        if nested:
            winner, native = winner.best_estimator_, native.best_estimator_
        np.testing.assert_allclose(winner[-1].validation_score_, native[-1].validation_score_)


@pytest.mark.parametrize(
    "wrapper",
    [
        "direct",
        "grid",
        "randomized",
        "genetic",
        "tuned",
        "double",
        "replace_grid",
        "replace_randomized",
        "replace_halving_grid",
        "replace_halving_randomized",
        "replace_genetic",
        "replace_classifier",
        "replace_grid_space",
        "replace_nested_space",
        "step",
    ],
)
def test_validation_feature_mask_is_local_to_the_routed_recipient(
    validation_pipeline_options, wrapper
):
    from sklearn import config_context
    from sklearn.pipeline import Pipeline

    class ExternalDataClassifier(DummyClassifier):
        def fit(self, X, y, *, X_val, reference):
            self.projected_ = X_val
            self.reference_ = reference
            for matrix in X_val:
                if validation_pipeline_options and np.shape(matrix)[1] != X.shape[1]:
                    raise ValueError("Validation matrix must use the training features")
            return super().fit(X, y)

    def reference_width(y_true, y_pred, reference):
        return reference[0].shape[1]

    X, y = load_iris(return_X_y=True)
    reference = (sparse.coo_matrix(X[:7]), X[-8:].tolist())
    with config_context(enable_metadata_routing=True):
        classifier = ExternalDataClassifier().set_fit_request(
            X_val="external", reference="external"
        )
        pipeline = make_pipeline(FunctionTransformer(), classifier, **validation_pipeline_options)
        scorer = make_scorer(reference_width).set_score_request(reference="external")
        model = pipeline
        options = {"cv": 2, "scoring": scorer, "error_score": "raise"}
        base = wrapper.removeprefix("replace_")
        if base in ("grid", "tuned", "double", "classifier", "grid_space", "nested_space", "step"):
            if base in ("grid_space", "nested_space") and validation_pipeline_options:
                pipeline.set_params(transform_input=None)
            grid = {}
            if base == "step":
                # The candidate binds the alias to a different local argument.
                pipeline.set_params(
                    externaldataclassifier=clone(classifier).set_fit_request(X_val=False)
                )
                grid["externaldataclassifier"] = [classifier]
            if wrapper == "tuned" and validation_pipeline_options:
                # Each candidate replaces the template value before sklearn validates it.
                pipeline.set_params(transform_input=42)
                grid["transform_input"] = [["X_val"]]
            model = GridSearchCV(
                classifier if base == "classifier" else pipeline,
                grid,
                **options,
            )
        elif base == "randomized":
            from sklearn.model_selection import RandomizedSearchCV

            model = RandomizedSearchCV(pipeline, {}, n_iter=1, random_state=11, **options)
        elif base in ("halving_grid", "halving_randomized"):
            candidates = {"externaldataclassifier__strategy": ["prior", "most_frequent"]}
            model = _halving_search(base, pipeline, candidates, **options)
        elif base == "genetic":
            from ..space import Categorical

            model = GASearchCV(
                pipeline,
                param_grid={
                    "externaldataclassifier__strategy": Categorical(["prior", "most_frequent"])
                },
                **options,
                population_size=4,
                generations=0,
                n_jobs=1,
                random_state=11,
                verbose=False,
            )
        if wrapper == "double" or wrapper.startswith("replace_"):
            replacements = {}
            if base in ("grid_space", "nested_space"):
                key = "transform_input"
                if base == "nested_space":
                    model = GridSearchCV(model, {"param_grid": [{}]}, **options)
                    key = "estimator__transform_input"
                if validation_pipeline_options:
                    replacements = {"param_grid": [{key: [["X_val"]]}]}
            elif wrapper != "double":
                replacements = {"estimator": [clone(pipeline)]}
            model = GridSearchCV(model, replacements, **options)
        selector = GAFeatureSelectionCV(
            model,
            scoring=scorer,
            cv=2,
            population_size=4,
            generations=0,
            max_features=2,
            n_jobs=1,
            random_state=11,
            verbose=False,
            error_score="raise",
        ).fit(X, y, external=reference)
    assert selector.best_score_ == X.shape[1]
    winner = selector.best_estimator_
    template = model
    while hasattr(template, "estimator"):
        assert type(winner) is type(template)
        assert type(winner.estimator) is type(template.estimator)
        assert winner.best_score_ == X.shape[1]
        if type(winner) is GASearchCV:
            assert winner.estimator_ is winner.best_estimator_
        next_template = template.estimator
        if "estimator" in winner.best_params_:
            next_template = clone(next_template).set_params(**winner.best_params_)
            assert type(winner.best_params_["estimator"]) is Pipeline
            assert all(
                type(params["estimator"]) is Pipeline for params in winner.cv_results_["params"]
            )
        winner, template = winner.best_estimator_, next_template
    assert type(winner) is Pipeline
    fitted = winner[-1]
    mask = selector.get_support() if validation_pipeline_options else slice(None)
    np.testing.assert_array_equal(fitted.projected_[0].toarray(), X[:7, mask])
    np.testing.assert_array_equal(fitted.projected_[1], X[-8:, mask])
    np.testing.assert_array_equal(fitted.reference_[0].toarray(), X[:7])
    np.testing.assert_array_equal(fitted.reference_[1], X[-8:])


def _validation_label_selector(model, pipeline_options):
    return GAFeatureSelectionCV(
        make_pipeline(FunctionTransformer(), model, **pipeline_options),
        scoring="accuracy",
        max_features=2,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=11,
        verbose=False,
        error_score="raise",
    )


@pytest.mark.parametrize("grouped,nested", [(False, False), (True, False), (False, True)])
def test_fit_predict_keeps_fit_only_metadata_in_candidate_folds(
    validation_pipeline_options, grouped, nested
):
    from sklearn import config_context
    from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping

    class FitReference(DummyClassifier):
        def fit(self, X, y, *, X_val=None, groups=None):
            if grouped:
                assert len(groups) == len(X)
                return super().fit(X, y)
            expected_width = X.shape[1] if validation_pipeline_options else reference.shape[1]
            assert X_val.shape == (len(reference), expected_width)
            return super().fit(X, y)

        def fit_predict(self, X, y):
            return super().fit(X, y).predict(X)

        def get_metadata_routing(self):
            return MetadataRouter(owner=type(self).__name__).add(
                fit_only=super().get_metadata_routing(),
                method_mapping=MethodMapping().add(caller="fit", callee="fit"),
            )

    X, y = load_iris(return_X_y=True)
    reference = X[-7:]
    with config_context(enable_metadata_routing=True):
        model = FitReference().set_fit_request(**{"groups" if grouped else "X_val": True})
        selector = _validation_label_selector(model, validation_pipeline_options)
        if nested:
            from ..space import Categorical

            inner = GASearchCV(
                selector.estimator,
                param_grid={"verbose": Categorical([False])},
                scoring="accuracy",
                population_size=4,
                generations=0,
                cv=2,
                n_jobs=1,
                random_state=11,
                verbose=False,
                error_score="raise",
            )
            selector.set_params(estimator=inner)
        if grouped:
            selector.set_params(cv=GroupKFold(2))
            params = {"groups": np.arange(len(y)) % 6}
        else:
            params = {"X_val": reference}
        labels = make_pipeline(selector).fit_predict(X, y, **params)
        np.testing.assert_array_equal(labels, selector.predict(X))


def test_fit_predict_projects_only_declared_training_metadata(validation_pipeline_options):
    from sklearn import config_context

    class ReferenceClassifier(DummyClassifier):
        def predict(self, X, X_val=None, original=None):
            if X_val is None:
                return super().predict(X)
            return np.full(len(X), X_val.sum() - original.sum())

        def fit_predict(self, X, y, **params):
            return self.fit(X, y).predict(X, **params)

    X, y = load_iris(return_X_y=True)
    reference = X[-7:]
    with config_context(enable_metadata_routing=True):
        model = ReferenceClassifier().set_predict_request(X_val="external", original="external")
        selector = _validation_label_selector(model, validation_pipeline_options)
        labels = make_pipeline(selector).fit_predict(X, y, external=reference)
        mask = selector.get_support() if validation_pipeline_options else slice(None)
        np.testing.assert_allclose(
            labels, np.full(len(X), reference[:, mask].sum() - reference.sum())
        )


@pytest.mark.parametrize("preserve_dataframe", [False, "align_named_columns"])
def test_nested_search_keeps_native_pipeline_for_undeclared_validation_input(
    validation_pipeline_options,
    preserve_dataframe,
):
    from sklearn import config_context

    class ExternalReference(DummyClassifier):
        def fit(self, X, y, *, reference):
            assert reference.shape[1] == 4
            return super().fit(X, y)

    def native_score(estimator, X, y):
        assert type(estimator) is Pipeline
        return estimator.score(X, y)

    X, y = load_iris(return_X_y=True, as_frame=bool(preserve_dataframe))
    with config_context(enable_metadata_routing=True):
        model = make_pipeline(
            FunctionTransformer(), ExternalReference().set_fit_request(reference=True)
        )
        grid = {"transform_input": [None, ["unused"]]} if validation_pipeline_options else {}
        search = GridSearchCV(model, grid, cv=2, scoring=native_score, error_score="raise")
        selector = GAFeatureSelectionCV(
            search,
            preserve_dataframe=preserve_dataframe,
            cv=2,
            population_size=4,
            generations=0,
            max_features=2,
            random_state=11,
            n_jobs=1,
            verbose=False,
            error_score="raise",
        ).fit(X, y, reference=X[:7])
    assert type(selector.best_estimator_.best_estimator_) is Pipeline


@pytest.mark.parametrize("declared", ["X_val", "sample_weight"])
def test_unused_validation_input_preserves_native_pipeline_for_scoring(
    validation_pipeline_options, declared
):
    from sklearn import config_context
    from sklearn.pipeline import Pipeline

    if validation_pipeline_options:
        validation_pipeline_options = {"transform_input": [declared]}

    def score_native(estimator, X, y):
        assert type(estimator) is Pipeline
        return estimator.score(X, y)

    X, y = load_iris(return_X_y=True)
    with config_context(enable_metadata_routing=True):
        pipeline = make_pipeline(
            DummyClassifier().set_fit_request(sample_weight=True),
            **validation_pipeline_options,
        )
        search = GAFeatureSelectionCV(
            pipeline,
            scoring=score_native,
            max_features=2,
            cv=2,
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=11,
            verbose=False,
            error_score="raise",
        ).fit(X, y, sample_weight=np.ones(y.shape))
    assert np.isfinite(search.best_score_)


def test_unset_pipeline_metadata_uses_fold_error_score(validation_pipeline_options):
    from sklearn import config_context, get_config
    from sklearn.exceptions import UnsetMetadataPassedError

    X, y = load_iris(return_X_y=True)
    # scikit-learn 1.10 auto-requests sample_weight, which would set the scaler's request.
    routing = {"enable_metadata_routing": True}
    if "enable_metadata_auto_requests" in get_config():
        routing["enable_metadata_auto_requests"] = False
    with config_context(**routing):
        # The classifier requests weights, while the scaler has an unset request.
        pipeline = make_pipeline(
            StandardScaler(),
            DummyClassifier().set_fit_request(sample_weight=True),
            **validation_pipeline_options,
        )
        selector = GAFeatureSelectionCV(
            pipeline,
            cv=2,
            max_features=2,
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=11,
            refit=False,
            verbose=False,
            error_score=np.nan,
        )
        params = {"sample_weight": X.copy()}
        with pytest.raises(ValueError) as native:
            cross_validate(pipeline, X, y, cv=2, params=params)
        if isinstance(native.value, UnsetMetadataPassedError):
            with pytest.raises(UnsetMetadataPassedError, match="not explicitly set"):
                selector.fit(X, y, **params)
        else:
            with pytest.warns(FitFailedWarning, match="not explicitly set"):
                with pytest.raises(ValueError, match="All search candidates failed to fit"):
                    selector.fit(X, y, **params)


def test_external_validation_routes_feature_selector_fit_and_score_metadata():
    from sklearn import config_context

    X, y = load_iris(return_X_y=True)
    training = np.arange(1, len(y) + 1)
    evaluation = training[::-1].copy()
    outer = np.linspace(0.25, 2.0, len(y))
    with config_context(enable_metadata_routing=True):
        estimator = DecisionTreeClassifier(max_depth=1, random_state=31).set_fit_request(
            sample_weight="training_weight"
        )
        scorer = make_scorer(accuracy_score).set_score_request(sample_weight="evaluation_weight")
        selector = GAFeatureSelectionCV(
            estimator,
            scoring=scorer,
            cv=2,
            population_size=4,
            generations=0,
            random_state=31,
            n_jobs=1,
            verbose=False,
        ).set_score_request(sample_weight="outer_weight")
        selection_only = clone(selector).set_params(refit=False)
        assert not selection_only.get_metadata_routing().consumes("score", ["outer_weight"])
        result = cross_validate(
            selector,
            X,
            y,
            cv=3,
            params={
                "training_weight": training,
                "evaluation_weight": evaluation,
                "outer_weight": outer,
            },
            return_indices=True,
            return_estimator=True,
            error_score="raise",
        )
    for train, test, fitted, value in zip(
        result["indices"]["train"],
        result["indices"]["test"],
        result["estimator"],
        result["test_score"],
        strict=True,
    ):
        np.testing.assert_array_equal(fitted._fit_params["training_weight"], training[train])
        np.testing.assert_array_equal(fitted._fit_params["evaluation_weight"], evaluation[train])
        expected = accuracy_score(y[test], fitted.predict(X[test]), sample_weight=outer[test])
        assert value == pytest.approx(expected)


@pytest.mark.parametrize("multimetric", [False, True])
def test_pipeline_scores_selected_features_with_held_out_costs(multimetric):
    from sklearn import config_context

    def utility(y_true, prediction, penalty=None, sample_weight=None):
        errors = prediction != y_true
        return -np.average(errors if penalty is None else penalty * errors, weights=sample_weight)

    X, y = load_iris(return_X_y=True)
    rows = np.arange(len(y))
    train = rows % 3 != 0
    costs = (y + 1.0) ** 2
    weights = rows + 1
    with config_context(enable_metadata_routing=True):
        objective = make_scorer(utility).set_score_request(
            penalty="cost", sample_weight="inner_weight"
        )
        secondary = make_scorer(utility).set_score_request(penalty="other_cost")
        selector = GAFeatureSelectionCV(
            DecisionTreeClassifier(max_depth=1, random_state=17),
            cv=2,
            population_size=4,
            generations=0,
            n_jobs=1,
            random_state=17,
            scoring={"utility": objective, "other": secondary} if multimetric else objective,
            refit="utility" if multimetric else True,
            verbose=False,
            error_score="raise",
        ).set_score_request(sample_weight=True)
        pipeline = make_pipeline(selector).fit(
            X[train], y[train], cost=costs[train], inner_weight=weights[train]
        )
        predictions = pipeline.predict(X[~train])
        expected = utility(y[~train], predictions, costs[~train], weights[~train])
        assert expected != utility(y[~train], predictions, sample_weight=weights[~train])
        assert pipeline.score(
            X[~train], y[~train], cost=costs[~train], sample_weight=weights[~train]
        ) == pytest.approx(expected)
        for key in ("inner_weight", "other_cost"):
            with pytest.raises(TypeError, match=key):
                pipeline.score(X[~train], y[~train], **{key: weights[~train]})
        selector.set_params(scoring=None, refit=True)
        assert selector.score(
            X[~train], y[~train], cost=costs[~train], sample_weight=weights[~train]
        ) == pytest.approx(expected)
        pipeline.fit(X[train], y[train])
        with pytest.raises(TypeError, match="cost"):
            pipeline.score(X[~train], y[~train], cost=costs[~train])


def test_feature_selection_preserves_strict_finite_validation():
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="Input X contains NaN"):
        GAFeatureSelectionCV(LogisticRegression()).fit(X, y)

    X[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        GAFeatureSelectionCV(DecisionTreeClassifier()).fit(X, y)

    X[0, 0] = 0.0
    y = y.astype(float)
    y[0] = np.nan
    with pytest.raises(ValueError, match="Input y contains NaN"):
        GAFeatureSelectionCV(DecisionTreeClassifier()).fit(X, y)


def test_default_n_jobs_is_none():
    estimator = GAFeatureSelectionCV(
        SGDClassifier(loss="modified_huber", fit_intercept=True),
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


def test_feature_selection_accepts_grouped_config_objects():
    evolution_config = EvolutionConfig(population_size=5, generations=2, tournament_size=2)
    population_config = PopulationConfig(initializer="smart")
    runtime_config = RuntimeConfig(n_jobs=1, parallel_backend="auto", verbose=False)
    optimization_config = OptimizationConfig(
        local_search=True,
        local_search_top_k=2,
        diversity_control=True,
        adaptive_selection=True,
        offspring_diversity_retries=2,
        fitness_sharing=True,
    )

    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        max_features=5,
        evolution_config=evolution_config,
        population_config=population_config,
        runtime_config=runtime_config,
        optimization_config=optimization_config,
    )

    assert estimator.population_size == 5
    assert estimator.generations == 2
    assert estimator.tournament_size == 2
    assert estimator.population_initializer == "smart"
    assert estimator.n_jobs == 1
    assert estimator.verbose is False
    assert estimator.local_search is True
    assert estimator.local_search_top_k == 2
    assert estimator.diversity_control is True
    assert estimator.adaptive_selection is True
    assert estimator.offspring_diversity_retries == 2
    assert estimator.fitness_sharing is True
    assert estimator.get_params()["evolution_config"] is evolution_config
    assert estimator.get_params()["runtime_config"] is runtime_config


def test_feature_selection_grouped_config_is_sklearn_clone_compatible():
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        evolution_config=EvolutionConfig(population_size=4, generations=1),
        population_config=PopulationConfig(initializer="smart"),
        runtime_config=RuntimeConfig(verbose=False),
    )

    cloned = clone(estimator)

    assert cloned.population_size == 4
    assert cloned.generations == 1
    assert cloned.population_initializer == "smart"
    assert cloned.verbose is False
    assert "runtime_config" in cloned.get_params()


def test_feature_selection_rejects_invalid_error_score():
    with pytest.raises(ValueError) as excinfo:
        GAFeatureSelectionCV(
            DecisionTreeClassifier(),
            error_score="warn",
        )

    assert str(excinfo.value) == "error_score must be numeric or 'raise', got 'warn' instead"


@pytest.mark.parametrize("error_score", ["raise", np.nan, 0.0])
def test_feature_selection_accepts_valid_error_score(error_score):
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(),
        error_score=error_score,
    )

    if isinstance(error_score, float) and np.isnan(error_score):
        assert np.isnan(estimator.error_score)
    else:
        assert estimator.error_score == error_score


@pytest.mark.parametrize("fitness_sharing", [False, True])
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
@pytest.mark.parametrize("criteria", ["max", "min"])
def test_nonfinite_scoring_mask_cannot_displace_valid_feature_elite(
    criteria, nonfinite, fitness_sharing
):
    iris = load_iris()
    direction = 1 if criteria == "max" else -1
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        scoring=lambda estimator, X, y: (
            direction * nonfinite if X.shape[1] == 1 else direction * X.shape[1]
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

    assert selector.support_.sum() == iris.data.shape[1]
    assert selector.history["fitness_best"][-1] == direction * iris.data.shape[1]
    invalid_indices = [
        index for index, mask in enumerate(selector.cv_results_["features"]) if sum(mask) == 1
    ]
    assert invalid_indices
    for index in invalid_indices:
        for score in (
            selector.cv_results_["mean_test_score"][index],
            *(selector.cv_results_[f"split{split}_test_score"][index] for split in range(2)),
        ):
            if np.isnan(nonfinite):
                assert np.isnan(score)
            else:
                assert score == direction * nonfinite


@pytest.mark.parametrize("kind", ["hpo", "features"])
@pytest.mark.parametrize("criteria", ["max", "min"])
def test_partially_undefined_candidate_cannot_win_final_selection(kind, criteria):
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Categorical, Integer

    values = np.arange(60).reshape(30, 2)
    labels = np.arange(30) % 2
    indices = np.arange(30)
    cv = [(indices[~np.isin(indices, test)], test) for test in np.split(indices, 3)]
    direction = 1 if criteria == "max" else -1

    def scorer(estimator, X, y):
        size = estimator.max_depth if kind == "hpo" else X.shape[1]
        if size == 1:
            return np.nan if X[0, 0] < 10 else direction * 100.0
        return direction * size

    common = dict(
        cv=cv,
        scoring=scorer,
        population_size=6,
        generations=1,
        criteria=criteria,
        random_state=3,
        n_jobs=1,
        verbose=False,
        optimization_config=OptimizationConfig(final_selection=True, final_selection_top_k=1),
    )
    model = DecisionTreeClassifier(random_state=0)
    search = (
        GASearchCV(
            model,
            param_grid={"max_depth": Categorical([1, 2, 3]), "min_samples_leaf": Integer(1, 3)},
            **common,
        )
        if kind == "hpo"
        else GAFeatureSelectionCV(model, **common)
    ).fit(values, labels)

    assert np.isfinite(search.best_score_)
    if kind == "hpo":
        assert search.best_params_["max_depth"] == 3
    else:
        assert search.support_.sum() == 2
    assert any(np.isnan(score) for score in search.cv_results_["mean_test_score"])


def _checkpoint_nonfinite_score(estimator, X, y, invalid):
    objective = estimator.max_depth if estimator.max_depth is not None else X.shape[1]
    return invalid if objective == 1 else float(objective)


@pytest.mark.parametrize("kind", ["hpo", "features"])
@pytest.mark.parametrize("criteria", ["max", "min"])
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
def test_resume_normalizes_legacy_nonfinite_cached_fitness(kind, criteria, nonfinite, tmp_path):
    import pickle

    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Categorical, Integer
    from ..callbacks import ModelCheckpoint

    values, labels = load_iris(return_X_y=True)
    path = str(tmp_path / "legacy_nonfinite_fitness.pkl")
    invalid_score = nonfinite if np.isnan(nonfinite) or criteria == "max" else -nonfinite
    common = dict(
        cv=2,
        scoring=partial(_checkpoint_nonfinite_score, invalid=invalid_score),
        population_size=6,
        generations=1,
        criteria=criteria,
        random_state=3,
        n_jobs=1,
        verbose=False,
    )

    def build():
        model = DecisionTreeClassifier(random_state=0)
        if kind == "hpo":
            return GASearchCV(
                model,
                param_grid={
                    "max_depth": Categorical([1, 2, 3]),
                    "min_samples_leaf": Integer(1, 10),
                },
                **common,
            )
        return GAFeatureSelectionCV(model, **common)

    original = build().fit(values[:60], labels[:60], callbacks=ModelCheckpoint(path))
    with open(path, "rb") as file:
        checkpoint = pickle.load(file)
    cached = checkpoint["runtime_state"]["fitness_cache"]
    record_key = "current_generation_params" if kind == "hpo" else "current_generation_features"
    invalid = [item for item in cached.values() if not np.isfinite(item[record_key]["score"])]
    assert invalid
    assert all(not np.isnan(item["fitness"][0]) for item in invalid)
    for item in invalid:
        fitness = item["fitness"]
        item["fitness"] = (
            (invalid_score, *fitness[1:]) if kind == "hpo" else [invalid_score, *fitness[1:]]
        )
    with open(path, "wb") as file:
        pickle.dump(checkpoint, file)

    common["criteria"] = "min" if criteria == "max" else "max"
    resumed = build().set_params(criteria=criteria)
    resumed.fit(values[:60], labels[:60], callbacks=ModelCheckpoint(path))
    assert resumed.fit_stats_["cache_hits"] > original.fit_stats_["cache_hits"]
    assert np.isfinite(resumed.history["fitness_best"][-1])
    assert any(
        (np.isnan(score) if np.isnan(nonfinite) else score == invalid_score)
        for score in resumed.cv_results_["mean_test_score"]
    )
    if kind == "hpo":
        assert resumed.best_params_["max_depth"] == (3 if criteria == "max" else 2)
    else:
        assert resumed.support_.sum() == (values.shape[1] if criteria == "max" else 2)
        index = resumed.best_index_
        np.testing.assert_equal(resumed.cv_results_["features"][index], resumed.get_support())
        assert resumed.best_score_ == resumed.cv_results_["mean_test_score"][index]


def test_smart_population_initializer_creates_diverse_feature_masks():
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=5,
        generations=1,
        max_features=3,
        verbose=False,
    )
    estimator.n_features = 6
    estimator.features_proportion = estimator.max_features / estimator.n_features

    estimator._register()
    population = [list(individual) for individual in estimator._pop]
    selected_counts = [sum(individual) for individual in population]

    assert len(population) == estimator.population_size
    assert len({tuple(individual) for individual in population}) == len(population)
    assert max(selected_counts) <= estimator.max_features
    assert min(selected_counts) >= 1
    assert len(set(selected_counts)) > 1


def test_optimizer_telemetry_is_recorded_for_feature_selection():
    generations = 2
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring=lambda estimator, X, y: 1.0,
        population_size=4,
        generations=generations,
        algorithm="eaSimple",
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


class _ScalarAssignmentMask(list):
    def __setitem__(self, index, value):
        if isinstance(index, slice):
            raise TypeError("This mask only supports single-element assignment")
        super().__setitem__(index, value)


@pytest.mark.parametrize("mask_type", [list, partial(array, "i"), _ScalarAssignmentMask])
@pytest.mark.parametrize("values", [[0, -3, 2, 0], [0, 0, 0, 0]])
def test_feature_masks_are_repaired_before_evaluation(mask_type, values):
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        max_features=1,
        population_size=4,
        generations=0,
        random_state=42,
        n_jobs=1,
        verbose=False,
    ).fit(data.data, data.target)

    individual = mask_type(values)
    (fitness,) = estimator.evaluate_population([individual])

    assert sum(individual) == 1
    assert fitness[1] == 1
    assert 0 <= fitness[0] <= 1
    assert set(individual).issubset({0, 1})
    assert all(type(value) is int for value in individual)
    if any(values):
        assert individual[0] == individual[3] == 0


def test_feature_masks_are_repaired_when_max_features_is_missing():
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(),
        cv=3,
        scoring="accuracy",
        verbose=False,
    )
    if hasattr(estimator, "max_features"):
        delattr(estimator, "max_features")

    individual = [1, 1, 0]
    repaired = estimator._repair_individual(individual)

    assert repaired is individual
    assert sum(individual) >= 1
    assert set(individual).issubset({0, 1})


def test_feature_selection_genetic_operations_respect_max_features():
    estimator = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=42),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        max_features=2,
        verbose=False,
    )
    estimator.n_features = 6
    estimator.features_proportion = estimator.max_features / estimator.n_features

    estimator._register()

    individual_type = type(estimator._pop[0])
    first = individual_type([1, 1, 1, 0, 0, 0])
    second = individual_type([0, 0, 0, 1, 1, 1])

    offspring = estimator.mate(first, second)
    mutated = estimator.mutate(individual_type([1, 1, 1, 1, 1, 1]))

    for individual in (*offspring, *mutated, estimator.toolbox.individual()):
        assert 1 <= sum(individual) <= estimator.max_features
        assert set(individual).issubset({0, 1})


def test_feature_toolbox_clone_preserves_mask_and_metadata_independence(monkeypatch):
    selector = GAFeatureSelectionCV(DecisionTreeClassifier(), population_size=4)
    selector.n_features = 4
    selector.features_proportion = 0.5
    selector._register()
    parent = selector.toolbox.individual()
    parent.fitness.values = (0.7, sum(parent))
    canonical = selector.toolbox.clone(parent)
    assert canonical == parent and canonical.fitness.values == parent.fitness.values
    canonical[0] = 1 - canonical[0]
    del canonical.fitness.values
    assert canonical != parent and parent.fitness.valid
    parent.notes = {"owner": parent, "scores": [0.7]}
    parent.same_notes = parent.notes
    child = selector.toolbox.clone(parent)
    assert child == parent and type(child) is type(parent)
    assert child.fitness.values == parent.fitness.values
    assert child.notes is child.same_notes and child.notes["owner"] is child
    child[0] = 1 - child[0]
    del child.fitness.values
    child.notes["scores"].append(0.8)
    assert child != parent and parent.fitness.valid
    assert parent.notes["scores"] == [0.7]

    # DEAP's generic clone also supports memoized copies and mutable payloads.
    sentinel = []
    assert selector.toolbox.clone(parent, {id(parent): sentinel}) is sentinel
    parent[0] = parent.notes["scores"]
    unusual = selector.toolbox.clone(parent)
    assert unusual[0] is unusual.notes["scores"] and unusual[0] is not parent[0]
    canonical.__deepcopy__ = lambda memo: sentinel
    assert selector.toolbox.clone(canonical) is sentinel
    del canonical.__deepcopy__
    monkeypatch.setattr(type(canonical), "__deepcopy__", lambda self, memo: sentinel, raising=False)
    assert selector.toolbox.clone(canonical) is sentinel


def test_expected_ga_results():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
    )

    evolved_estimator.fit(X_train, y_train)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X.shape[1]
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
    assert "rank_n_features" in cv_result_keys
    assert "features" in cv_result_keys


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
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=2,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        verbose=True,
        algorithm=algorithm,
        n_jobs=-1,
    )

    evolved_estimator.fit(X_train, y_train, callbacks=callback)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X.shape[1]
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
    assert len(evolved_estimator.hof) == evolved_estimator.keep_top_k
    assert "gen" in evolved_estimator[0]
    assert "fitness_max" in evolved_estimator[0]
    assert "fitness" in evolved_estimator[0]
    assert "fitness_std" in evolved_estimator[0]
    assert "fitness_min" in evolved_estimator[0]


def test_negative_criteria():
    data_boston = load_diabetes()

    y_diabetes = data_boston["target"]
    X_diabetes = data_boston["data"]

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_diabetes, y_diabetes, test_size=0.33, random_state=42
    )

    clf = DecisionTreeRegressor()
    generations = 6
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="neg_mean_squared_error",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=True,
        crossover_probability=0.9,
        mutation_probability=0.05,
        criteria="min",
        n_jobs=-1,
    )

    evolved_estimator.fit(X_train_b, y_train_b)

    assert check_is_fitted(evolved_estimator) is None
    assert len(evolved_estimator.predict(X_test_b)) == len(X_test_b)


def test_wrong_criteria():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    with pytest.raises(Exception) as excinfo:
        evolved_estimator = GAFeatureSelectionCV(
            clf,
            cv=3,
            scoring="accuracy",
            population_size=5,
            generations=generations,
            tournament_size=3,
            elitism=False,
            verbose=False,
            criteria="maximization",
        )
    assert str(excinfo.value) == "Criteria must be one of ['max', 'min'], got maximization instead"


@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
def test_unlabeled_cluster_selection_scores_and_predicts_on_selected_columns(backend):
    from sklearn.datasets import make_blobs
    from sklearn.model_selection import KFold

    if backend != "deap":
        pytest.importorskip(backend)
    X, _ = make_blobs(n_samples=72, n_features=4, centers=3, random_state=17)
    train, held_out = X[:-12], X[-12:]
    cv = KFold(3, shuffle=True, random_state=17)
    clusterer = KMeans(n_clusters=3, n_init=1, random_state=17)
    selector = GAFeatureSelectionCV(
        clusterer,
        optimizer_backend=backend,
        cv=cv,
        population_size=6,
        generations=0,
        n_jobs=1,
        random_state=17,
        final_selection=True,
        final_selection_cv=2,
        verbose=False,
        error_score="raise",
    ).fit(train)
    for i, mask in enumerate(selector.cv_results_["features"]):
        expected = cross_val_score(clusterer, train[:, mask], cv=cv, error_score="raise")
        actual = [selector.cv_results_[f"split{k}_test_score"][i] for k in range(3)]
        np.testing.assert_allclose(actual, expected)
    mask = selector.get_support()
    reference = clone(clusterer).fit(train[:, mask])
    np.testing.assert_array_equal(selector.predict(held_out), reference.predict(held_out[:, mask]))
    assert selector.score(held_out) == pytest.approx(reference.score(held_out[:, mask]))
    np.testing.assert_array_equal(selector.transform(held_out), held_out[:, mask])


def test_nested_supervised_preprocessor_retains_its_target_contract():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    def metric(fitted, X, y):
        return fitted[0].score(X, y)

    X, y = load_iris(return_X_y=True)
    pipeline = make_pipeline(LinearDiscriminantAnalysis(), Pipeline([("disabled", "passthrough")]))
    selector = GAFeatureSelectionCV(
        pipeline,
        scoring=metric,
        cv=2,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    outer = GASearchCV(selector, param_grid={"max_features": Integer(1, 3)}, scoring=metric)
    with pytest.raises(ValueError, match="GAFeatureSelectionCV requires y"):
        outer.fit(X)
    selector.fit(X, y)
    mask = selector.get_support()
    expected = cross_val_score(pipeline, X[:, mask], y, cv=2, scoring=metric, error_score="raise")
    assert selector.best_score_ == pytest.approx(expected.mean())


@pytest.mark.parametrize("terminal", [None, "passthrough"])
@pytest.mark.parametrize("refit", [False, True])
def test_transformer_objective_selects_inputs_for_a_regression_pipeline(terminal, refit):
    from sklearn import config_context
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    def held_out_variance(preprocessor, X, y):
        return np.average(preprocessor.transform(X).var(axis=1), weights=np.abs(y[:, 1]) + 1)

    X, y = load_diabetes(return_X_y=True)
    X, y = X[:72], np.column_stack((y[:72], -y[:72]))
    preprocessing = Pipeline([("scale", StandardScaler()), ("optional", terminal)])
    selector = GAFeatureSelectionCV(
        preprocessing,
        scoring=held_out_variance,
        cv=2,
        refit=refit,
        max_features=3,
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=17,
        verbose=False,
        error_score="raise",
    )
    pipeline = make_pipeline(selector, Ridge()).fit(X[:-12], y[:-12])
    mask = selector.get_support()
    expected = cross_val_score(
        preprocessing, X[:-12, mask], y[:-12], cv=2, scoring=held_out_variance, error_score="raise"
    )
    assert selector.best_score_ == pytest.approx(expected.mean())
    reference = Ridge().fit(X[:-12, mask], y[:-12])
    np.testing.assert_allclose(pipeline.predict(X[-12:]), reference.predict(X[-12:, mask]))
    assert not hasattr(selector, "predict")
    if refit:
        fitted = clone(preprocessing).fit(X[:-12, mask], y[:-12])
        expected = held_out_variance(fitted, X[-12:, mask], y[-12:])
        selector.set_params(scoring=None)
        with config_context(enable_metadata_routing=True):
            selector.set_score_request(sample_weight=True)
            assert make_pipeline(selector).score(X[-12:], y[-12:]) == pytest.approx(expected)
        with pytest.raises(TypeError, match="scor"):
            selector.fit(X[:-12], y[:-12])
    else:
        assert not hasattr(selector, "score")


def test_wrong_get_item():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 8
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=False,
        verbose=False,
        criteria="max",
    )
    with pytest.raises(Exception) as excinfo:
        value = evolved_estimator[0]
    assert (
        str(excinfo.value)
        == "This GAFeatureSelectionCV instance is not fitted yet. Call 'fit' with "
        "appropriate arguments before using this estimator."
    )


def test_iterator():
    clf = DecisionTreeClassifier()
    generations = 4
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=3,
        generations=generations,
        tournament_size=3,
        elitism=True,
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
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=5,
        generations=generations,
        tournament_size=3,
        elitism=False,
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


def test_expected_ga_max_features():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    noise_train = np.random.uniform(0, 16, size=(X_train.shape[0], 16))
    noise_test = np.random.uniform(0, 16, size=(X_test.shape[0], 16))
    X_noise_train = np.hstack((X_train, noise_train))
    X_noise_test = np.hstack((X_test, noise_test))
    generations = 8
    max_features = 10
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=10,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        max_features=max_features,
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
    )

    evolved_estimator.fit(X_noise_train, y_train)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X_noise_train.shape[1]
    assert sum(features) <= max_features
    assert len(evolved_estimator) == generations + 1  # +1 random initial population
    assert len(evolved_estimator.predict(X_noise_test)) == len(X_noise_test)
    assert evolved_estimator.score(X_noise_train, y_train) >= 0
    assert len(evolved_estimator.decision_function(X_noise_test)) == len(X_noise_test)
    assert len(evolved_estimator.predict_proba(X_noise_test)) == len(X_noise_test)
    assert len(evolved_estimator.predict_log_proba(X_noise_test)) == len(X_noise_test)
    assert evolved_estimator.score(X_noise_test, y_test) == accuracy_score(
        evolved_estimator.predict(X_noise_test), y_test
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
    assert "rank_n_features" in cv_result_keys
    assert "features" in cv_result_keys


def test_expected_ga_multimetric():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }

    generations = 6
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring=scoring,
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
        refit="accuracy",
    )

    evolved_estimator.fit(X_train, y_train)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X.shape[1]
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

    assert "std_fit_time" in cv_result_keys
    assert "features" in cv_result_keys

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


@pytest.mark.parametrize(
    ("scoring", "refit"),
    [
        ("f1", True),
        (make_scorer(f1_score), True),
        ({"accuracy": "accuracy", "f1": "f1"}, "f1"),
    ],
)
def test_feature_selection_score_uses_configured_scorer(scoring, refit):
    X = np.arange(20).reshape(-1, 1)
    y = np.array([0] * 16 + [1] * 4)
    selector = GAFeatureSelectionCV(
        DummyClassifier(strategy="most_frequent"),
        cv=2,
        scoring=scoring,
        refit=refit,
        population_size=4,
        generations=1,
        n_jobs=1,
        random_state=42,
    ).fit(X, y)

    assert selector.score(X, y) == 0.0
    assert selector.best_estimator_.score(selector.transform(X), y) == 0.8


def test_feature_selection_score_supports_a_classifier_without_score():
    class PredictOnlyClassifier(DummyClassifier):
        @property
        def score(self):
            raise AttributeError("score")

    X, y = load_iris(return_X_y=True)
    selector = GAFeatureSelectionCV(
        PredictOnlyClassifier(strategy="most_frequent"),
        cv=3,
        scoring="accuracy",
        population_size=3,
        generations=0,
        n_jobs=1,
        random_state=4,
        verbose=False,
    ).fit(X, y)

    assert selector.score(X, y) == accuracy_score(y, selector.predict(X))


def test_expected_ga_callable_score():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    scoring = make_scorer(accuracy_score)
    generations = 6
    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring=scoring,
        population_size=6,
        generations=generations,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
        refit="accuracy",
    )

    evolved_estimator.fit(X_train, y_train)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X.shape[1]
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
    assert "rank_n_features" in cv_result_keys
    assert "features" in cv_result_keys


def test_expected_ga_schedulers():
    clf = SGDClassifier(loss="modified_huber", fit_intercept=True)
    generations = 6
    mutation_scheduler = ExponentialAdapter(initial_value=0.6, adaptive_rate=0.01, end_value=0.2)
    crossover_scheduler = InverseAdapter(initial_value=0.4, adaptive_rate=0.01, end_value=0.3)

    evolved_estimator = GAFeatureSelectionCV(
        clf,
        cv=3,
        scoring="accuracy",
        population_size=6,
        generations=generations,
        mutation_probability=mutation_scheduler,
        crossover_probability=crossover_scheduler,
        tournament_size=3,
        elitism=False,
        keep_top_k=4,
        verbose=False,
        algorithm="eaSimple",
        n_jobs=-1,
        return_train_score=True,
        refit="accuracy",
    )

    evolved_estimator.fit(X_train, y_train)
    features = evolved_estimator.support_

    assert check_is_fitted(evolved_estimator) is None
    assert features.shape[0] == X.shape[1]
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
    assert "rank_n_features" in cv_result_keys
    assert "features" in cv_result_keys

    assert crossover_scheduler.current_value + mutation_scheduler.current_value <= 1


def test_feature_selection_fit_with_groups_supports_group_kfold():
    """#338: GAFeatureSelectionCV.fit(..., groups=...) enables group-aware CV.

    Every materialized split must keep train and test groups disjoint, and the
    selector must still produce a valid support mask.
    """
    from sklearn.model_selection import GroupKFold

    groups = np.arange(X_train.shape[0]) % 3
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        cv=GroupKFold(n_splits=3),
        scoring="accuracy",
        population_size=4,
        generations=2,
        verbose=False,
    )

    selector.fit(X_train, y_train, groups=groups)

    assert selector.support_.shape[0] == X_train.shape[1]
    assert len(selector._cv_splits) == 3
    for train_idx, test_idx in selector._cv_splits:
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))


def test_feature_selection_forwards_sample_weight_and_slices_only_features():
    """#339: GAFeatureSelectionCV forwards sample_weight while only X is
    feature-sliced.

    Candidate fits see a feature-sliced X but per-fold sample_weight slices;
    the final refit sees the full weight vector.
    """
    recorded = []

    class WeightRecordingTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            recorded.append((X.shape[1], None if sample_weight is None else len(sample_weight)))
            return super().fit(X, y, sample_weight=sample_weight)

    n_samples, n_features_total = X_train.shape
    weights = np.linspace(0.5, 1.5, n_samples)
    selector = GAFeatureSelectionCV(
        WeightRecordingTree(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
        verbose=False,
    )

    selector.fit(X_train, y_train, sample_weight=weights)

    assert recorded, "no fit calls were recorded"
    # Every fit received weights, and X never grew beyond the original features.
    assert all(w is not None for _, w in recorded)
    assert all(f <= n_features_total for f, _ in recorded)
    # Candidate CV fits get per-fold weight slices; the refit gets all samples.
    assert all(w < n_samples for _, w in recorded[:-1])
    assert recorded[-1][1] == n_samples


@pytest.mark.parametrize("log_candidates", [False, True])
@pytest.mark.parametrize("final_selection", [False, True, "reuse_folds"])
def test_feature_search_uses_independent_fold_clones(log_candidates, final_selection):
    clones, fitted, logged = [], [], []

    class RecordingTree(DecisionTreeClassifier):
        def __sklearn_clone__(self):
            result = super().__sklearn_clone__()
            clones.append(result)
            return result

        def fit(self, X, y, sample_weight=None):
            fitted.append(self)
            return super().fit(X, y, sample_weight=sample_weight)

    class RecordLog:
        def create_run(self, parameters, score, estimator):
            logged.append(estimator)

    estimator = RecordingTree(random_state=7).fit(X_train, y_train)
    original_predictions = estimator.predict(X_test)
    fitted.clear()
    search_folds = list(StratifiedKFold(2).split(X_train, y_train))
    other_folds = list(StratifiedKFold(2, shuffle=True, random_state=3).split(X_train, y_train))
    search = GAFeatureSelectionCV(
        estimator,
        cv=search_folds,
        final_selection=final_selection,
        final_selection_cv=[search_folds[0], *other_folds],
        final_selection_top_k=2,
        scoring="accuracy",
        error_score="raise",
        population_size=4,
        generations=0,
        max_features=3,
        use_cache=False,
        n_jobs=1,
        random_state=7,
        verbose=False,
        log_config=RecordLog() if log_candidates else None,
    ).fit(X_train, y_train)

    counts = search.fit_counts_
    assert bool(counts["finalist_fold_fits"]) == bool(final_selection)
    assert bool(counts["finalist_reused_folds"]) == (final_selection == "reuse_folds")
    assert len(fitted) == counts["search_fold_fits"] + counts["finalist_fold_fits"] + 1
    assert counts["refit_fits"] == 1
    assert len(set(fitted)) == len(fitted)
    assert len(logged) == counts["search_cv_calls"] * log_candidates
    assert set(clones) == set(fitted) | set(logged)
    assert not set(fitted).intersection(logged)
    assert estimator not in fitted and estimator not in logged
    assert search.best_estimator_ is fitted[-1]
    np.testing.assert_array_equal(estimator.predict(X_test), original_predictions)


def test_feature_selection_unsupported_fit_param_raises_clearly():
    """#364: GAFeatureSelectionCV rejects unsupported metadata up front with a
    clear message naming the parameter and the wrapped estimator."""
    selector = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=1,
        error_score="raise",
        verbose=False,
    )

    with pytest.raises(TypeError) as excinfo:
        selector.fit(X_train, y_train, not_a_real_fit_param=np.ones(X_train.shape[0]))

    message = str(excinfo.value)
    assert "not_a_real_fit_param" in message
    assert "DecisionTreeClassifier" in message


@pytest.mark.parametrize(
    "method", ["predict", "predict_proba", "predict_log_proba", "decision_function", "score"]
)
@pytest.mark.parametrize("fitted_without_refit", [False, True])
def test_prediction_methods_require_refitted_winner(method, fitted_without_refit):
    from sklearn.linear_model import LogisticRegression

    selector = GAFeatureSelectionCV(
        LogisticRegression(),
        population_size=2,
        generations=0,
        cv=2,
        n_jobs=1,
        verbose=False,
        refit=not fitted_without_refit,
        random_state=0,
    )
    pipeline = make_pipeline(selector)
    if fitted_without_refit:
        assert not hasattr(pipeline, method)
        selector.fit(X_train[:40, :2], y_train[:40])
        assert not hasattr(pipeline, method)
    else:
        assert hasattr(pipeline, method)
    args = (X_test[:, :2], y_test) if method == "score" else (X_test[:, :2],)
    with pytest.raises(NotFittedError, match="GAFeatureSelectionCV instance is not fitted"):
        getattr(selector, method)(*args)


def test_search_only_selector_preserves_unsupported_probability_error():
    from sklearn.linear_model import SGDClassifier

    selector = GAFeatureSelectionCV(SGDClassifier(loss="hinge"), refit=False)
    with pytest.raises(AttributeError, match="predict_proba") as missing:
        selector.predict_proba(X_test)
    assert not isinstance(missing.value, NotFittedError)


class _UnrepairedMaskSelector(GAFeatureSelectionCV):
    def _repair_individual(self, individual):
        return individual

    def _initialize_population(self):
        return [self.toolbox._individual_type(mask) for mask in self.proposals]


@pytest.mark.parametrize("criteria", ["max", "min"])
@pytest.mark.parametrize(
    "final_selection,max_features", [(False, 1), (True, None), ("reuse_folds", 1)]
)
def test_skipped_masks_cannot_outrank_large_finite_scores(criteria, final_selection, max_features):
    proposals = [[0, 0, 0], [0, 0, 1]]
    if max_features is not None:
        proposals.insert(1, [1, 1, 0])

    def score(estimator, X, y):
        assert X.shape[1] == 1
        return -1e6 if criteria == "max" else 1e6

    X = np.arange(90).reshape(-1, 3)
    selector = _UnrepairedMaskSelector(
        DecisionTreeRegressor(random_state=7),
        cv=2,
        max_features=max_features,
        scoring=score,
        criteria=criteria,
        population_size=len(proposals),
        generations=0,
        final_selection=final_selection,
        final_selection_top_k=3,
        error_score="raise",
        n_jobs=1,
        verbose=False,
        random_state=7,
    )
    selector.proposals = proposals
    selector.fit(X, X[:, 0])

    valid = len(proposals) - 1
    assert selector.best_index_ == valid
    assert selector.best_score_ == (-1e6 if criteria == "max" else 1e6)
    np.testing.assert_array_equal(selector.get_support(), proposals[valid])
    assert selector.fit_stats_["skipped_invalid_candidates"] == valid
    assert selector.fit_counts_["search_cv_calls"] == 1
    assert selector.fit_counts_["refit_fits"] == 1
    assert selector.cv_results_["skipped_invalid_mask"].tolist() == [True] * valid + [False]
    assert np.isnan(selector.cv_results_["mean_test_score"][:-1]).all()
    assert selector.cv_results_["rank_test_score"][valid] == 1
    if final_selection:
        assert [row["index"] for row in selector.final_selection_results_["candidates"]] == [valid]
        assert selector.fit_counts_["finalist_fold_fits"] == (2 if final_selection is True else 0)


@pytest.mark.parametrize("refit,final_selection", [(False, False), (True, False), (True, True)])
def test_skipped_masks_do_not_hide_failure_of_every_attempted_mask(refit, final_selection):
    class RejectSearchFolds(DecisionTreeRegressor):
        def fit(self, X, y, **kwargs):
            if len(X) < 30:
                raise ValueError("fixture estimator needs the full training set")
            return super().fit(X, y, **kwargs)

    X = np.arange(90).reshape(-1, 3)
    selector = _UnrepairedMaskSelector(
        RejectSearchFolds(random_state=7),
        cv=2,
        max_features=1,
        refit=refit,
        final_selection=final_selection,
        population_size=4,
        generations=0,
        error_score=-1.0,
        n_jobs=1,
        verbose=False,
        random_state=7,
    )
    selector.proposals = [[0, 0, 0], [0, 0, 1], [1, 1, 0], [0, 0, 1]]
    with (
        pytest.warns(FitFailedWarning, match="fixture estimator needs the full training set"),
        pytest.raises(ValueError, match="All search candidates failed to fit"),
    ):
        selector.fit(X, X[:, 0])

    results = selector.cv_results_
    np.testing.assert_array_equal(results["all_fits_failed"], [False, True, False, True])
    np.testing.assert_array_equal(results["skipped_invalid_mask"], [True, False, True, False])
    assert np.isnan(results["mean_test_score"]).all()
    assert selector.history["finite_fitness_count"] == [0]
    assert selector.fit_counts_["search_cv_calls"] == 1
    assert selector.fit_counts_["search_fold_fits"] == 2
    assert selector.fit_counts_["finalist_cv_calls"] == 0
    assert selector.fit_counts_["refit_fits"] == 0
    assert not hasattr(selector, "best_index_")
    with pytest.raises(NotFittedError):
        check_is_fitted(selector)


@pytest.mark.parametrize("all_skipped", [False, True])
def test_skipped_masks_raise_before_an_invalid_refit(all_skipped):
    X = np.arange(90).reshape(-1, 3)
    selector = _UnrepairedMaskSelector(
        DecisionTreeRegressor(random_state=7),
        cv=2,
        max_features=1,
        refit=lambda _: 0,
        population_size=2,
        generations=0,
        n_jobs=1,
        verbose=False,
        random_state=7,
    )
    selector.proposals = [[0, 0, 0], [1, 1, 0] if all_skipped else [0, 0, 1]]
    message = (
        "Every feature mask was skipped" if all_skipped else "refit callable selected a skipped"
    )
    with pytest.raises(ValueError, match=message):
        selector.fit(X, X[:, 0])
    assert selector.fit_counts_["refit_fits"] == 0
    assert selector.cv_results_["skipped_invalid_mask"].tolist() == [True, all_skipped]


@pytest.mark.parametrize("criteria", ["max", "min"])
@pytest.mark.parametrize(
    "proxy_scores,final_scores,top_k,expected_counts,max_features",
    [
        pytest.param([2, 1], [1, 2], 3, [1, 1, 2], None, id="rank-reversal"),
        pytest.param([1, 2], [1, 1], 3, [2, 1, 1], None, id="final-tie"),
        pytest.param([1] * 5, [1, 2, 3, 4, 5], 2, [1, 5], None, id="proxy-tie"),
        pytest.param([1] * 5, [1, 2, 3, 4, 5], 1, [1], None, id="one-finalist"),
        pytest.param([2, 1, 1, 1, 1], [1, 2, 3, 4, 5], 3, [1, 2, 5], None, id="cutoff-tie"),
        pytest.param([2, 1, 1, 1, 1], [1, 2, 3, 4, 5], 2, [1, 2], None, id="single-cutoff"),
        pytest.param([2, 2, 2, 2, 1], [1, 2, 3, 4, 5], 2, [1, 4], None, id="rank-priority"),
        pytest.param([1] * 5, [1] * 5, 2, [1, 5], None, id="both-tied"),
        pytest.param([1] * 5, [1, 2, 3, 4, 5], 2, [1, 3], 3, id="bounded-mask"),
    ],
)
def test_feature_final_selection_rechecks_masks_and_refits_full_winner(
    criteria, proxy_scores, final_scores, top_k, expected_counts, max_features
):
    from sklearn.model_selection import KFold

    fits = []

    class RecordedTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            self.training_rows_ = len(X)
            np.testing.assert_array_equal(sample_weight, X[:, 0] % 100 + 1)
            fits.append((len(X), X.shape[1]))
            return super().fit(X, y, sample_weight=sample_weight)

    rows = np.arange(40)
    values = np.column_stack([rows + 100 * i for i in range(len(proxy_scores))])
    labels = rows % 2
    full_cv = list(KFold(2, shuffle=True, random_state=2).split(values))
    from sklearn_genetic import subsample_cv

    reduced_cv = subsample_cv(full_cv, 0.2, stratify=labels, random_state=2)
    sign = 1 if criteria == "max" else -1

    def learning_curve(model, X, y):
        count = model.n_features_in_
        scores = final_scores if model.training_rows_ >= 20 else proxy_scores
        return sign * scores[count - 1]

    search = GAFeatureSelectionCV(
        RecordedTree(random_state=0),
        cv=reduced_cv,
        scoring=learning_curve,
        population_size=4,
        generations=0,
        random_state=0,
        n_jobs=1,
        verbose=False,
        criteria=criteria,
        max_features=max_features,
        final_selection=True,
        final_selection_top_k=top_k,
        final_selection_cv=full_cv,
    ).fit(values, labels, sample_weight=rows + 1)
    expected_features = max(expected_counts, key=lambda count: (final_scores[count - 1], -count))
    assert search.support_.sum() == expected_features
    assert search.best_score_ == sign * final_scores[expected_features - 1]
    assert search.final_selection_results_["changed"] == (expected_features != expected_counts[0])
    candidates = search.final_selection_results_["candidates"]
    assert [sum(item["params"]["features"]) for item in candidates] == expected_counts
    assert len({tuple(item["params"]["features"]) for item in candidates}) == len(expected_counts)
    assert sum(rows == 20 for rows, _ in fits) == 2 * len(expected_counts)
    assert fits[-1] == (40, expected_features)
    assert search.predict(values).shape == labels.shape


@pytest.mark.parametrize("criteria", ["max", "min"])
def test_cached_ties_keep_the_same_feature_finalists_when_a_mask_is_repeated(criteria):
    masks = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
    X = np.tile([1, 2, 4, 8], (12, 1))
    y = np.tile([0, 1], 6)
    sign = 1 if criteria == "max" else -1

    def score(estimator, X, y):
        # Two inner folds tie. Three finalist folds distinguish the masks.
        return 1.0 if len(X) == 6 else sign * float(sum(X[0]))

    def fit(repeated):
        def optimize(problem, evaluate, report):
            report([handle for _, handle in evaluate(masks)])
            if repeated is not None:
                report([handle for _, handle in evaluate([repeated])])

        return GAFeatureSelectionCV(
            DummyClassifier(),
            cv=2,
            scoring=score,
            population_size=4,
            generations=1,
            optimizer_backend=optimize,
            max_features=2,
            final_selection=True,
            final_selection_cv=3,
            final_selection_top_k=2,
            criteria=criteria,
            random_state=9,
            verbose=False,
        ).fit(X, y)

    reference = fit(None)
    repeated = fit(masks[2])
    assert repeated.fit_stats_["cache_hits"] == 1
    assert (
        repeated.fit_stats_["cross_validate_calls"] == reference.fit_stats_["cross_validate_calls"]
    )
    assert (
        repeated.final_selection_results_["candidates"]
        == reference.final_selection_results_["candidates"]
    )
    np.testing.assert_equal(repeated.get_support(indices=True), [2, 3])
    assert repeated.best_score_ == reference.best_score_ == sign * 12.0


@pytest.mark.parametrize("criteria", ["max", "min"])
def test_feature_finalists_remain_distinct_with_uncached_score_ties(criteria):
    full_mask_scores = 0
    sign = 1 if criteria == "max" else -1

    def changing_score(model, X, y):
        nonlocal full_mask_scores
        if model.n_features_in_ == 2:
            full_mask_scores += 1
            return sign * (3 if full_mask_scores <= 2 else 2)
        return sign * 2

    search = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring=changing_score,
        criteria=criteria,
        population_size=8,
        generations=0,
        use_cache=False,
        random_state=0,
        n_jobs=1,
        verbose=False,
        final_selection=True,
        final_selection_top_k=3,
    ).fit(X_train[:40, :2], y_train[:40])
    full_proxy_scores = {
        score
        for mask, score in zip(
            search.cv_results_["features"], search.cv_results_["mean_test_score"]
        )
        if sum(mask) == 2
    }
    assert full_proxy_scores == {sign * 2, sign * 3}
    candidates = search.final_selection_results_["candidates"]
    assert len(candidates) == 3
    assert len({tuple(item["params"]["features"]) for item in candidates}) == 3
    assert search.support_.sum() == 1


@pytest.mark.parametrize("kind", ["hpo", "features"])
@pytest.mark.parametrize("all_failed", [False, True])
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_final_selection_excludes_nonfinite_scores(kind, all_failed, invalid):
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Integer

    class RowCountTree(DecisionTreeClassifier):
        def fit(self, X, y, sample_weight=None):
            self.training_rows_ = len(X)
            return super().fit(X, y, sample_weight=sample_weight)

    values = np.arange(80).reshape(40, 2)
    labels = np.arange(40) % 2
    reduced_cv = [(np.arange(4), np.arange(20, 40))]
    full_cv = [(np.arange(20), np.arange(20, 40))]

    def learning_curve(model, X, y):
        size = model.max_depth if kind == "hpo" else model.n_features_in_
        if model.training_rows_ == 20:
            return invalid if all_failed or size == 1 else 1.0
        return 3 - size

    common = dict(
        cv=reduced_cv,
        scoring=learning_curve,
        population_size=4,
        generations=0,
        random_state=0,
        n_jobs=1,
        verbose=False,
        optimization_config=OptimizationConfig(
            final_selection=True, final_selection_top_k=3, final_selection_cv=full_cv
        ),
    )
    model = RowCountTree(max_depth=1, random_state=0)
    search = (
        GASearchCV(model, param_grid={"max_depth": Integer(1, 2)}, **common)
        if kind == "hpo"
        else GAFeatureSelectionCV(model, **common)
    )
    search = clone(search)
    if all_failed:
        with pytest.raises(ValueError, match="All final-selection candidates"):
            search.fit(values, labels)
    else:
        search.fit(values, labels)
        assert search.best_score_ == 1.0
        if kind == "hpo":
            assert search.best_params_["max_depth"] == 2
        else:
            assert search.support_.tolist() == [True, True]


@pytest.mark.parametrize("kind", ["hpo", "features"])
@pytest.mark.parametrize("top_k", [True, 1.5, np.nan])
def test_final_selection_requires_a_positive_integer_budget(kind, top_k):
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Integer

    cls = GASearchCV if kind == "hpo" else GAFeatureSelectionCV
    extra = {"param_grid": {"max_depth": Integer(1, 2)}} if kind == "hpo" else {}
    with pytest.raises(ValueError, match="final_selection_top_k must be"):
        cls(DecisionTreeClassifier(), final_selection_top_k=top_k, **extra)


@pytest.mark.parametrize("fraction", [0.25, 0.99, 1.0])
def test_subsample_cv_preserves_validation_and_reproducible_training(fraction):
    from sklearn_genetic import subsample_cv
    from sklearn.model_selection import StratifiedKFold

    labels = np.tile([0, 1, 2], 40)
    splits = list(StratifiedKFold(3).split(np.zeros((120, 1)), labels))
    sampled = subsample_cv(splits, fraction, stratify=labels, random_state=4)
    repeated = subsample_cv(splits, fraction, stratify=labels, random_state=4)
    assert len(sampled) == len(splits)
    for (train, test), (small, validation), (again, _) in zip(splits, sampled, repeated):
        np.testing.assert_array_equal(validation, test)
        np.testing.assert_array_equal(small, again)
        assert len(small) == int(len(train) * fraction)
        assert len(np.unique(small)) == len(small)
        assert set(small).issubset(train)
        assert not set(small).intersection(test)
        counts = np.bincount(labels[small], minlength=3)
        assert counts.min() >= len(small) // 3
        assert counts.max() <= (len(small) + 2) // 3
        if fraction == 1:
            np.testing.assert_array_equal(small, train)


@pytest.mark.parametrize("fraction", [0, 1.1, np.nan, True])
def test_subsample_cv_rejects_invalid_training_fraction(fraction):
    from sklearn_genetic import subsample_cv

    with pytest.raises(ValueError, match="train_size must be"):
        subsample_cv([(np.arange(10), np.arange(10, 15))], fraction)


@pytest.mark.parametrize("splits", [[(np.array([True, False, True]), [1])], []])
def test_subsample_cv_rejects_invalid_splits(splits):
    from sklearn_genetic import subsample_cv

    with pytest.raises(ValueError, match="cv_splits must contain"):
        subsample_cv(splits, 0.5)


@pytest.mark.parametrize(
    "size, fraction, message",
    [
        (0, 1.0, "cv_splits fold 2 has no training rows"),
        (1, 0.25, "train_size leaves no training rows in fold 2"),
    ],
)
@pytest.mark.parametrize("stratified", [False, True])
def test_subsample_cv_identifies_folds_without_training_rows(size, fraction, message, stratified):
    from sklearn_genetic import subsample_cv

    splits = [(np.arange(8), [8, 9]), (np.arange(size), [1, 2])]
    labels = np.arange(10) % 2 if stratified else None
    with pytest.raises(ValueError, match=message):
        subsample_cv(splits, fraction, stratify=labels, random_state=4)


def test_subsample_cv_rejects_loss_of_rare_class():
    from sklearn_genetic import subsample_cv

    labels = np.array([0] * 80 + [1] * 2)
    with pytest.raises(ValueError, match="retain every class"):
        subsample_cv([(np.arange(82), np.arange(82, 90))], 0.1, stratify=labels, random_state=4)


def test_subsample_cv_rejects_multidimensional_labels():
    from sklearn_genetic import subsample_cv

    with pytest.raises(ValueError, match="one-dimensional class labels"):
        subsample_cv(
            [(np.arange(10), np.arange(10, 15))], 0.5, stratify=np.zeros((15, 2)), random_state=4
        )


@pytest.mark.parametrize("disabled_option", ["final_selection", "refit"])
def test_feature_refit_clears_inactive_finalist_results(disabled_option):
    search = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=2),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=0,
        random_state=2,
        n_jobs=1,
        verbose=False,
        final_selection=True,
        final_selection_top_k=2,
    ).fit(X_train, y_train)
    assert search.final_selection_results_["enabled"]
    search.set_params(**{disabled_option: False})
    search.fit(X_train, y_train)
    assert not hasattr(search, "final_selection_results_")
    if disabled_option == "refit":
        assert not hasattr(search, "best_estimator_")
        assert search.fit_counts_["refit_fits"] == 0
    index = search.best_index_
    np.testing.assert_equal(search.cv_results_["features"][index], search.support_)
    assert search.best_score_ == search.cv_results_["mean_test_score"][index]


@pytest.mark.parametrize(
    "algorithm,maximum,initializer,population_size",
    [
        (algorithm, maximum, "smart", 4)
        for algorithm in (
            "eaSimple",
            "eaMuPlusLambda",
            "eaMuCommaLambda",
            "eaDifferentialEvolution",
        )
        for maximum in (None, 2)
    ]
    + [("eaMuPlusLambda", maximum, "random", 4) for maximum in (None, 2)]
    + [("eaMuPlusLambda", None, "smart", 8)],
)
def test_timed_feature_search_evaluates_dense_initial_anchor(
    algorithm, maximum, initializer, population_size, monkeypatch
):
    from ..callbacks import early_stoppers

    ticks = [0]

    original_cv = genetic_search.cross_validate

    def timed_cv(*args, **kwargs):
        result = original_cv(*args, **kwargs)
        ticks[0] += 6
        return result

    monkeypatch.setattr(early_stoppers, "monotonic", lambda: ticks[0])
    monkeypatch.setattr(genetic_search, "cross_validate", timed_cv)
    values, labels = load_iris(return_X_y=True)
    settings = dict(
        population_size=population_size,
        generations=0,
        population_initializer=initializer,
        algorithm=algorithm,
        max_features=maximum,
        cv=2,
        n_jobs=1,
        random_state=31,
        verbose=False,
        error_score="raise",
    )
    reference = GAFeatureSelectionCV(DecisionTreeClassifier(random_state=0), **settings)
    reference.fit(values, labels)
    masks = reference.cv_results_["features"]
    expected = max(masks, key=np.sum) if initializer == "smart" else masks[0]
    if initializer == "smart":
        assert np.sum(masks[0]) == 1
        assert np.sum(expected) == (maximum or values.shape[1])

    timed = GAFeatureSelectionCV(DecisionTreeClassifier(random_state=0), **settings)
    timed.fit(values, labels, callbacks=TimerStopping(5))
    assert timed.fit_stats_["cross_validate_calls"] == 1
    assert len(timed.cv_results_["features"]) == 1
    np.testing.assert_array_equal(timed.support_, expected)
    assert timed.support_.any()
    assert timed.predict(values).shape == labels.shape

    # With enough time, the same candidate masks and scores are still evaluated.
    timed.fit(values, labels, callbacks=TimerStopping(1000))
    results = lambda search: sorted(
        (tuple(mask), score)
        for mask, score in zip(
            search.cv_results_["features"], search.cv_results_["mean_test_score"]
        )
    )
    assert results(timed) == results(reference)
    np.testing.assert_array_equal(timed.cv_results_["features"][0], expected)


def test_timed_feature_resume_preserves_initial_candidate_order(tmp_path):
    import shutil
    from pathlib import Path
    from ..callbacks import ModelCheckpoint

    values, labels = load_iris(return_X_y=True)
    path = str(tmp_path / "feature_order.pkl")
    settings = dict(
        population_size=4,
        generations=0,
        cv=2,
        n_jobs=1,
        random_state=31,
        use_cache=False,
        verbose=False,
        error_score="raise",
    )
    original = GAFeatureSelectionCV(DecisionTreeClassifier(random_state=0), **settings)
    original.fit(values, labels, callbacks=ModelCheckpoint(path))
    assert Path(path).is_file()
    masks = original.cv_results_["features"]
    assert np.sum(masks[0]) == 1

    reference_path = tmp_path / "untimed.pkl"
    shutil.copyfile(path, reference_path)
    reference = GAFeatureSelectionCV(DecisionTreeClassifier(random_state=0), **settings)
    reference.fit(values, labels, callbacks=ModelCheckpoint(reference_path))
    resumed = GAFeatureSelectionCV(DecisionTreeClassifier(random_state=0), **settings)
    resumed.fit(values, labels, callbacks=[ModelCheckpoint(path), TimerStopping(60)])
    assert len(resumed.cv_results_["features"]) == 2 * len(masks)
    np.testing.assert_array_equal(
        resumed.cv_results_["features"], reference.cv_results_["features"]
    )
    np.testing.assert_array_equal(
        resumed.cv_results_["mean_test_score"],
        reference.cv_results_["mean_test_score"],
    )


@pytest.mark.parametrize("features", [False, True])
@pytest.mark.parametrize("complete_overlap", [False, True])
def test_final_selection_reuse_trains_only_missing_folds(features, complete_overlap):
    from sklearn.model_selection import KFold
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Integer

    fit_sizes = []

    class RecordedTree(DecisionTreeClassifier):
        def fit(self, X, y):
            fit_sizes.append(len(y))
            self.first_row_ = X[0, 0] % 100
            return super().fit(X, y)

    def score(model, X, y):
        return (
            model.first_row_
            + X[0, 0] % 100 / 100
            + (model.max_depth or sum(X[0] // 100 + 1) ** 2 + X.shape[1])
        )

    rows = np.arange(36)
    X = np.column_stack([rows + 100 * i for i in range(4)])
    y = rows % 2
    folds = list(KFold(3).split(X))
    final = [
        (train.astype("int32"), test.astype("int32"))
        for train, test in [folds[2], folds[0], folds[1]]
    ]
    preliminary = (
        folds
        if complete_overlap
        else [folds[0], (folds[1][0][::-1], folds[1][1]), (folds[2][0], folds[2][1][::-1])]
    )
    runs = []
    for mode in [True, "reuse_folds"]:
        options = dict(
            cv=preliminary,
            final_selection_cv=final,
            scoring=score,
            n_jobs=1,
            error_score="raise",
            random_state=7,
            population_size=5,
            generations=0,
            verbose=False,
            optimization_config=OptimizationConfig(final_selection=mode),
        )
        model = RecordedTree(random_state=0)
        search = (
            GAFeatureSelectionCV(model, **options)
            if features
            else GASearchCV(model, param_grid={"max_depth": Integer(1, 4)}, **options)
        )
        fit_sizes.clear()
        search.fit(X, y)
        runs.append((search, len(fit_sizes)))

    (baseline, before), (optimized, after) = runs
    candidates = optimized.final_selection_results_["candidates"]
    reused = 3 if complete_overlap else 1
    assert len({tuple(c["cv_scores"]) for c in candidates}) > 1
    assert before - after == len(candidates) * reused > 0
    assert [c["reused_folds"] for c in candidates] == [reused] * len(candidates)
    assert [c["cv_scores"] for c in candidates] == [
        c["cv_scores"] for c in baseline.final_selection_results_["candidates"]
    ]
    for fitted, actual_fits, reused_per_finalist in (
        (baseline, before, 0),
        (optimized, after, reused),
    ):
        calls = fitted.fit_stats_["cross_validate_calls"]
        expected = {
            "search_cv_calls": calls,
            "search_fold_fits": calls * 3,
            "finalist_cv_calls": len(candidates) if reused_per_finalist < 3 else 0,
            "finalist_fold_fits": len(candidates) * (3 - reused_per_finalist),
            "finalist_reused_folds": len(candidates) * reused_per_finalist,
            "refit_fits": 1,
        }
        assert fitted.fit_counts_ == expected
        assert (
            sum(expected[key] for key in ("search_fold_fits", "finalist_fold_fits", "refit_fits"))
            == actual_fits
        )
    assert optimized.best_index_ == baseline.best_index_
    np.testing.assert_array_equal(optimized.predict(X), baseline.predict(X))


@pytest.mark.parametrize(
    ("cached_score", "expected"),
    [(0.5, (1, 1, 1)), (1.0, (2, 2, 0))],
    ids=["fractional-reuse", "integral-float-recovery"],
)
def test_finalist_fit_counts_for_mixed_scores(cached_score, expected):
    train, test = np.arange(12), np.arange(12, 24)
    preliminary = [(test, train)]
    fits = []

    class RecordedTree(DecisionTreeClassifier):
        def fit(self, X, y):
            fits.append(len(y))
            return super().fit(X, y)

    def mixed_score(model, X, y):
        return 2**53 + 1 if X[0, 0] else cached_score

    rows = np.arange(24)
    search = GAFeatureSelectionCV(
        RecordedTree(random_state=0),
        cv=preliminary,
        final_selection_cv=[*preliminary, (train, test)],
        final_selection="reuse_folds",
        final_selection_top_k=1,
        error_score="raise",
        scoring=mixed_score,
        population_size=3,
        generations=0,
        random_state=2,
        n_jobs=1,
        verbose=False,
    ).fit(np.column_stack([rows, rows]), rows % 2)

    counts = search.fit_counts_
    calls, fold_fits, reused = expected
    assert counts["finalist_cv_calls"] == calls
    assert counts["finalist_fold_fits"] == fold_fits
    assert counts["finalist_reused_folds"] == reused
    assert len(fits) == counts["search_fold_fits"] + fold_fits + counts["refit_fits"]
    (candidate,) = search.final_selection_results_["candidates"]
    assert candidate["cv_scores"] == np.asarray([cached_score, 2**53 + 1]).tolist()


def test_finalist_reuse_checks_all_indices_when_test_fold_keys_collide():
    rows = np.arange(24)
    X, y = np.column_stack([rows, rows]), rows % 2

    def split(test):
        return np.setdiff1d(rows, test), np.array(test)

    preliminary = [split([0, 1, 5]), split([0, 3, 5])]
    train, test = preliminary[1]
    final = [(train[::-1], test), (train, test), split([0, 2, 5])]
    optimized = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=2),
        cv=preliminary,
        final_selection_cv=final,
        final_selection="reuse_folds",
        final_selection_top_k=1,
        scoring="accuracy",
        error_score="raise",
        population_size=3,
        generations=0,
        random_state=2,
        n_jobs=1,
        verbose=False,
    ).fit(X, y)
    baseline = clone(optimized).set_params(final_selection=True).fit(X, y)

    assert optimized.fit_counts_["finalist_reused_folds"] == 1
    assert optimized.fit_counts_["finalist_fold_fits"] == 2
    assert optimized.best_score_ == baseline.best_score_
    np.testing.assert_equal(optimized.predict(X), baseline.predict(X))


@pytest.mark.parametrize("case", ["mutated", "malformed", "large_integer", "error_score"])
def test_final_selection_reuse_preserves_split_and_score_contracts(case):
    train, test = np.arange(12), np.arange(12, 24)
    search_folds = [(train, test), (test, train)]

    class FinalSplit:
        def split(self, X, y):
            if case == "mutated":
                test[:] = test[::-1]
            yield (train, test, test) if case == "malformed" else (train, test)

    def first_row_score(model, X, y):
        if case == "large_integer":
            return 2**53 + 1 if X[0, 0] else 0.5
        return int(X[0, 0])

    search = GAFeatureSelectionCV(
        DecisionTreeClassifier(random_state=0),
        cv=search_folds,
        final_selection_cv=FinalSplit(),
        final_selection="reuse_folds",
        error_score=np.nan if case == "error_score" else "raise",
        scoring=first_row_score,
        population_size=3,
        generations=0,
        random_state=2,
        n_jobs=1,
        verbose=False,
    )
    rows = np.arange(24)
    X = np.column_stack([rows, rows])
    if case in ("malformed", "error_score"):
        message = (
            "^final_selection_cv fold 1 must contain exactly two selectors"
            if case == "malformed"
            else "error_score"
        )
        with pytest.raises(ValueError, match=message):
            search.fit(X, rows % 2)
    else:
        search.fit(X, rows % 2)
        candidates = search.final_selection_results_["candidates"]
        expected = 2**53 + 1 if case == "large_integer" else 23
        assert candidates and all(
            c["cv_scores"] == [expected] and c["reused_folds"] == 0 for c in candidates
        )
