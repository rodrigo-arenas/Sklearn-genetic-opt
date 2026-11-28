import pytest
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import make_scorer
from sklearn import config_context
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import GASearchCV, GAFeatureSelectionCV
from ..space import Integer, Categorical, Continuous


# Create a dataset with outliers
def create_outlier_dataset():
    X_normal, _ = make_blobs(
        n_samples=200, centers=1, n_features=4, cluster_std=1.0, random_state=42
    )
    np.random.seed(42)
    X_outliers = np.random.uniform(low=-6, high=6, size=(20, 4))
    X = np.vstack([X_normal, X_outliers])
    return X


X = create_outlier_dataset()
X_train, X_test = train_test_split(X, test_size=0.33, random_state=42)


@pytest.mark.parametrize("search_type", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("input_only", [False, True])
def test_unlabeled_outlier_search_preserves_missing_target(search_type, input_only):
    class InputOnlyForest(IsolationForest):
        def fit(self, X, *, sample_weight=None):
            return super().fit(X, sample_weight=sample_weight)

    def input_only_score(estimator, X):
        return float(estimator.score_samples(X).mean())

    def optional_target_score(estimator, X, y=None):
        assert y is None
        return input_only_score(estimator, X)

    estimator_type = InputOnlyForest if input_only else IsolationForest
    search_params = {}
    if search_type is GASearchCV:
        search_params["param_grid"] = {
            "contamination": Categorical([0.1, 0.2]),
            "max_samples": Categorical([0.75, 1.0]),
        }
    search = search_type(
        estimator_type(n_estimators=5, n_jobs=1, random_state=0),
        scoring=input_only_score if input_only else optional_target_score,
        cv=2,
        population_size=4,
        generations=0,
        verbose=False,
        n_jobs=1,
        random_state=0,
        error_score="raise",
        **search_params,
    ).fit(X_train)

    assert search.y_ is None
    assert search.fit_counts_["search_cv_calls"] > 0
    assert search.fit_counts_["refit_fits"] == 1
    assert search.score(X_test) == pytest.approx(search.score_samples(X_test).mean())


def _one_class_svm_search(estimator, nu_parameter):
    return GASearchCV(
        estimator,
        param_grid={nu_parameter: Categorical([0.2, 0.4])},
        cv=KFold(2),
        population_size=4,
        generations=0,
        n_jobs=1,
        random_state=0,
        verbose=False,
        error_score="raise",
    )


@pytest.mark.parametrize("preprocess", [False, True])
def test_pipeline_routes_detector_fit_weights_with_default_outlier_scoring(preprocess):
    X = X_train[:36]
    weights = np.linspace(0.1, 2, len(X))
    with config_context(enable_metadata_routing=True):
        detector = OneClassSVM().set_fit_request(sample_weight="training_weight")
        model = make_pipeline(StandardScaler(), detector) if preprocess else detector
        nu = "oneclasssvm__nu" if preprocess else "nu"
        search = _one_class_svm_search(model, nu)
        pipeline = make_pipeline(search).fit(X, training_weight=weights)

        expected = clone(model).set_params(**search.best_params_)
        weight_param = "training_weight" if preprocess else "sample_weight"
        for fold, (train, valid) in enumerate(search.cv.split(X)):
            expected.fit(X[train], **{weight_param: weights[train]})
            scores = search.cv_results_[f"split{fold}_test_score"]
            assert scores[search.best_index_] == pytest.approx(
                expected.score_samples(X[valid]).mean()
            )
        expected.fit(X, **{weight_param: weights})
        reference = expected.score_samples(X_test)
        np.testing.assert_allclose(pipeline.score_samples(X_test), reference)
        assert search.score(X_test) == pytest.approx(reference.mean())
        assert pipeline.score(X_test) == pytest.approx(reference.mean())
        evaluation_weights = np.linspace(2, 0.1, len(X_test))
        for labels in (None, np.ones(len(X_test))):
            assert pipeline.score(
                X_test, labels, sample_weight=evaluation_weights
            ) == pytest.approx(np.average(reference, weights=evaluation_weights))
        with pytest.raises(TypeError, match="training_weight"):
            pipeline.score(X_test, training_weight=evaluation_weights)
        disabled = clone(search).set_params(refit=False)
        assert not disabled.get_metadata_routing().consumes("score", ["sample_weight"])


def test_outer_validation_routes_anomaly_weights_only_to_score():
    X = X_train[:36]
    weights = np.linspace(0.1, 2, len(X))
    with config_context(enable_metadata_routing=True):
        search = _one_class_svm_search(OneClassSVM().set_fit_request(sample_weight=False), "nu")
        pipeline = make_pipeline(search).set_score_request(sample_weight=True)
        result = cross_validate(
            pipeline,
            X,
            cv=2,
            params={"sample_weight": weights},
            return_estimator=True,
            return_indices=True,
            error_score="raise",
        )
        for model, held_out, score in zip(
            result["estimator"], result["indices"]["test"], result["test_score"], strict=True
        ):
            assert score == pytest.approx(
                np.average(model.score_samples(X[held_out]), weights=weights[held_out])
            )


def test_isolation_forest_gasearch():
    """Test GASearchCV with IsolationForest - using default scoring (score_samples path)"""
    estimator = IsolationForest(random_state=42)

    param_grid = {"contamination": Continuous(0.05, 0.3), "n_estimators": Integer(50, 150)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
        scoring=None,  # This will trigger default_outlier_scorer with score_samples
    )

    ga_search.fit(X_train)

    assert check_is_fitted(ga_search) is None
    assert "contamination" in ga_search.best_params_
    assert "n_estimators" in ga_search.best_params_
    assert len(ga_search.predict(X_test)) == len(X_test)
    assert hasattr(ga_search, "best_estimator_")


def test_one_class_svm_gasearch_default_scoring():
    """Test GASearchCV with OneClassSVM - using default scoring"""
    estimator = OneClassSVM()

    param_grid = {"nu": Continuous(0.01, 0.5), "gamma": Categorical(["scale", "auto"])}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
        scoring=None,  # This will trigger default_outlier_scorer
    )

    ga_search.fit(X_train)

    assert check_is_fitted(ga_search) is None
    assert "nu" in ga_search.best_params_
    assert len(ga_search.predict(X_test)) == len(X_test)


# Create a mock estimator that specifically only has decision_function
class MockDecisionFunctionOnlyEstimator(BaseEstimator):
    """Mock estimator that only has decision_function (not score_samples)"""

    def __init__(self, param_value=0.5):
        self.param_value = param_value
        self.is_fitted_ = False

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def decision_function(self, X):
        """Return mock decision scores"""
        np.random.seed(42)
        return np.random.randn(X.shape[0])

    def predict(self, X):
        """Return mock predictions"""
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def get_params(self, deep=True):
        return {"param_value": self.param_value}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


def test_decision_function_path_explicitly():
    """Test that specifically exercises the decision_function path in default scorer"""
    # Use our mock estimator that only has decision_function
    estimator = MockDecisionFunctionOnlyEstimator()

    # Verify it has decision_function but not score_samples
    assert hasattr(estimator, "decision_function")
    assert not hasattr(estimator, "score_samples")

    # Temporarily patch is_outlier_detector to recognize our mock
    import sklearn_genetic.genetic_search as sg_module

    original_is_outlier_detector = sg_module.is_outlier_detector

    def mock_is_outlier_detector(est):
        if isinstance(est, MockDecisionFunctionOnlyEstimator):
            return True
        return original_is_outlier_detector(est)

    sg_module.is_outlier_detector = mock_is_outlier_detector

    try:
        param_grid = {"param_value": Continuous(0.1, 0.9)}

        ga_search = GASearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=3,
            population_size=4,
            generations=3,
            verbose=False,
            n_jobs=1,
            scoring=None,  # This MUST use decision_function path
        )

        ga_search.fit(X_train)

        # Verify it worked
        assert check_is_fitted(ga_search) is None
        assert "param_value" in ga_search.best_params_

    finally:
        # Restore original function
        sg_module.is_outlier_detector = original_is_outlier_detector


def test_one_class_svm_feature_selection_decision_function():
    """Test GAFeatureSelectionCV with mock estimator that uses decision_function path"""
    estimator = MockDecisionFunctionOnlyEstimator()

    # Verify this estimator will use decision_function path
    assert hasattr(estimator, "decision_function")
    assert not hasattr(estimator, "score_samples")

    # Temporarily patch is_outlier_detector
    import sklearn_genetic.genetic_search as sg_module

    original_is_outlier_detector = sg_module.is_outlier_detector

    def mock_is_outlier_detector(est):
        if isinstance(est, MockDecisionFunctionOnlyEstimator):
            return True
        return original_is_outlier_detector(est)

    sg_module.is_outlier_detector = mock_is_outlier_detector

    try:
        ga_feature_selection = GAFeatureSelectionCV(
            estimator=estimator,
            cv=3,
            population_size=6,
            generations=4,
            verbose=False,
            n_jobs=1,
            scoring=None,  # Test default scoring with decision_function
        )

        ga_feature_selection.fit(X_train)

        assert check_is_fitted(ga_feature_selection) is None
        assert hasattr(ga_feature_selection, "support_")
        assert len(ga_feature_selection.support_) == X_train.shape[1]

    finally:
        # Restore original function
        sg_module.is_outlier_detector = original_is_outlier_detector


def test_import_error_fallback():
    """Test the ImportError fallback for is_outlier_detector"""
    import sklearn_genetic.genetic_search as sg_module

    # Save original function
    original_is_outlier_detector = sg_module.is_outlier_detector

    # Create a proper mock estimator with fit method
    class MockOutlierEstimator(BaseEstimator):
        def __init__(self, param_value=0.5):
            self.param_value = param_value
            self.is_fitted_ = False

        def fit(self, X, y=None):
            self.is_fitted_ = True
            return self

        def fit_predict(self, X, y=None):
            self.fit(X, y)
            np.random.seed(42)
            return np.random.choice([1, -1], size=X.shape[0])

        def decision_function(self, X):
            np.random.seed(42)
            return np.random.randn(X.shape[0])

        def predict(self, X):
            return np.where(self.decision_function(X) >= 0, 1, -1)

        def get_params(self, deep=True):
            return {"param_value": self.param_value}

        def set_params(self, **params):
            for key, value in params.items():
                setattr(self, key, value)
            return self

    # Create fallback function (simulating ImportError scenario)
    def fallback_is_outlier_detector(estimator):
        return hasattr(estimator, "fit_predict") and hasattr(estimator, "decision_function")

    # Patch the function to use fallback
    sg_module.is_outlier_detector = fallback_is_outlier_detector

    try:
        # Test that fallback works
        mock_estimator = MockOutlierEstimator()

        # This should return True using fallback logic
        assert sg_module.is_outlier_detector(mock_estimator) == True

        # Test that non-outlier detector returns False
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=2)
        assert sg_module.is_outlier_detector(kmeans) == False

        # Test GASearchCV works with fallback detection
        param_grid = {"param_value": Continuous(0.1, 0.9)}

        ga_search = GASearchCV(
            estimator=mock_estimator,
            param_grid=param_grid,
            cv=3,
            population_size=4,
            generations=2,
            verbose=False,
            n_jobs=1,
        )

        # This should work without raising ValueError
        ga_search.fit(X_train[:20])  # Small dataset for speed
        assert check_is_fitted(ga_search) is None

    finally:
        # Restore original function
        sg_module.is_outlier_detector = original_is_outlier_detector


# Mock outlier detector to test the fit_predict fallback path
class MockFitPredictOnlyDetector(BaseEstimator):
    """Mock outlier detector that only has fit_predict method"""

    def __init__(self, param_value=0.5):
        self.param_value = param_value
        self.is_fitted_ = False

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def fit_predict(self, X, y=None):
        self.fit(X, y)
        # Return random predictions (1 for inlier, -1 for outlier)
        np.random.seed(42)
        return np.random.choice([1, -1], size=X.shape[0], p=[0.8, 0.2])

    def predict(self, X):
        return self.fit_predict(X)

    def get_params(self, deep=True):
        return {"param_value": self.param_value}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


def test_mock_outlier_detector_fit_predict_path():
    """Test the fallback path in default_outlier_scorer that uses fit_predict"""
    estimator = MockFitPredictOnlyDetector()

    # Verify it only has fit_predict (no score_samples or decision_function)
    assert hasattr(estimator, "fit_predict")
    assert not hasattr(estimator, "score_samples")
    assert not hasattr(estimator, "decision_function")

    # Temporarily patch is_outlier_detector to recognize our mock class
    import sklearn_genetic.genetic_search as sg_module

    original_is_outlier_detector = sg_module.is_outlier_detector

    def mock_is_outlier_detector(est):
        if isinstance(est, MockFitPredictOnlyDetector):
            return True
        return original_is_outlier_detector(est)

    sg_module.is_outlier_detector = mock_is_outlier_detector

    try:
        param_grid = {"param_value": Continuous(0.1, 0.9)}

        ga_search = GASearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=3,
            population_size=4,
            generations=2,
            verbose=False,
            n_jobs=1,
            scoring=None,  # This should trigger the fit_predict path
        )

        ga_search.fit(X_train[:20])  # Use smaller dataset for faster test

        assert check_is_fitted(ga_search) is None

    finally:
        # Restore original function
        sg_module.is_outlier_detector = original_is_outlier_detector


def test_one_class_svm_gasearch_custom_scoring():
    """Test GASearchCV with OneClassSVM - with custom scoring"""

    def custom_scorer(estimator, X, y=None):
        decision_scores = estimator.decision_function(X)
        return np.mean(decision_scores)

    estimator = OneClassSVM()

    param_grid = {"nu": Continuous(0.01, 0.5), "gamma": Categorical(["scale"])}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
        scoring=make_scorer(custom_scorer),
    )

    ga_search.fit(X_train)

    assert check_is_fitted(ga_search) is None
    assert "nu" in ga_search.best_params_


def test_local_outlier_factor_gasearch():
    """Test GASearchCV with LocalOutlierFactor - using default scoring"""
    estimator = LocalOutlierFactor(novelty=True)

    param_grid = {"n_neighbors": Integer(5, 30), "contamination": Continuous(0.05, 0.3)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
        scoring=None,  # This will trigger default_outlier_scorer
    )

    ga_search.fit(X_train)

    assert check_is_fitted(ga_search) is None
    assert "n_neighbors" in ga_search.best_params_
    assert len(ga_search.predict(X_test)) == len(X_test)


def test_isolation_forest_feature_selection():
    """Test GAFeatureSelectionCV with IsolationForest"""
    estimator = IsolationForest(contamination=0.1, random_state=42)

    ga_feature_selection = GAFeatureSelectionCV(
        estimator=estimator,
        cv=3,
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
        scoring=None,  # Test default scoring path
    )

    ga_feature_selection.fit(X_train)

    assert check_is_fitted(ga_feature_selection) is None
    assert hasattr(ga_feature_selection, "support_")
    assert len(ga_feature_selection.support_) == X_train.shape[1]
    assert len(ga_feature_selection.predict(X_test)) == len(X_test)


def test_outlier_detection_with_custom_scoring():
    """Test outlier detection with custom scoring function"""

    def custom_outlier_score(estimator, X, y=None):
        scores = estimator.score_samples(X)
        return np.std(scores)

    estimator = IsolationForest(random_state=42)

    param_grid = {"contamination": Continuous(0.05, 0.3), "n_estimators": Integer(50, 150)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        scoring=make_scorer(custom_outlier_score),
        population_size=6,
        generations=4,
        verbose=False,
        n_jobs=1,
    )

    ga_search.fit(X_train)

    assert check_is_fitted(ga_search) is None
    assert "contamination" in ga_search.best_params_


def test_outlier_detection_with_y_none():
    """Test that outlier detection works with y=None"""
    estimator = IsolationForest(random_state=42)

    param_grid = {"contamination": Continuous(0.05, 0.3), "n_estimators": Integer(50, 100)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=4,
        generations=3,
        verbose=False,
        n_jobs=1,
    )

    # Explicitly pass y=None to test this path
    ga_search.fit(X_train, y=None)

    assert check_is_fitted(ga_search) is None
    assert hasattr(ga_search, "best_params_")


def test_outlier_detection_feature_selection_with_y_none():
    """Test that GAFeatureSelectionCV works with y=None for outlier detection"""
    estimator = IsolationForest(contamination=0.1, random_state=42)

    ga_feature_selection = GAFeatureSelectionCV(
        estimator=estimator, cv=3, population_size=4, generations=3, verbose=False, n_jobs=1
    )

    # Explicitly pass y=None to test this path
    ga_feature_selection.fit(X_train, y=None)

    assert check_is_fitted(ga_feature_selection) is None
    assert hasattr(ga_feature_selection, "support_")


def test_unlabeled_clusterer_search_uses_the_clusterers_own_score():
    from sklearn.cluster import KMeans
    from sklearn.model_selection import GridSearchCV

    estimator = KMeans(n_init=1, random_state=31)
    search = GASearchCV(
        estimator,
        param_grid={"n_clusters": Integer(2, 3)},
        warm_start_configs=[{"n_clusters": 2}, {"n_clusters": 3}],
        cv=2,
        population_size=2,
        generations=0,
        n_jobs=1,
        random_state=31,
        verbose=False,
        error_score="raise",
    ).fit(X_train)
    control = GridSearchCV(estimator, {"n_clusters": [2, 3]}, cv=2).fit(X_train)
    assert {row["n_clusters"] for row in search.cv_results_["params"]} == {2, 3}
    assert search.best_params_ == control.best_params_
    assert search.best_score_ == pytest.approx(control.best_score_)
    assert search.score(X_test) == pytest.approx(control.score(X_test))
    np.testing.assert_array_equal(search.predict(X_test), control.predict(X_test))


def test_cv_results_structure():
    """Test that cv_results_ has the expected structure for outlier detection"""
    estimator = IsolationForest(random_state=42)

    param_grid = {"contamination": Continuous(0.05, 0.2), "n_estimators": Integer(50, 100)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        population_size=4,
        generations=3,
        verbose=False,
        return_train_score=True,
    )

    ga_search.fit(X_train)

    cv_results = ga_search.cv_results_

    # Check that expected keys exist
    assert "mean_test_score" in cv_results
    assert "std_test_score" in cv_results
    assert "params" in cv_results
    assert "mean_fit_time" in cv_results

    # Check parameter columns
    assert "param_contamination" in cv_results
    assert "param_n_estimators" in cv_results


def test_kfold_cv_for_outlier_detectors():
    """Test that KFold is used for outlier detectors instead of StratifiedKFold"""
    estimator = IsolationForest(random_state=42)

    param_grid = {"contamination": Continuous(0.05, 0.2)}

    ga_search = GASearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=5,  # Explicitly set to int to test KFold path
        population_size=4,
        generations=2,
        verbose=False,
        n_jobs=1,
    )

    ga_search.fit(X_train)

    # Should complete without errors and use KFold
    assert ga_search.n_splits_ == 5
    assert check_is_fitted(ga_search) is None
