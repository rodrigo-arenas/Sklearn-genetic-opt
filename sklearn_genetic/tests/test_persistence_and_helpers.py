import pickle
import shutil

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from ..callbacks.base import BaseCallback
from ..callbacks.model_checkpoint import ModelCheckpoint
from ..genetic_search import GAFeatureSelectionCV, GASearchCV, _safe_estimator_check
from ..space import Integer, Space


def test_safe_estimator_check_returns_false_for_attribute_errors():
    def check(_estimator):
        raise AttributeError("missing estimator tag")

    assert _safe_estimator_check(check, DecisionTreeClassifier()) is False


def test_space_sample_warm_start_fills_missing_parameters():
    space = Space({"provided": Integer(1, 1), "sampled": Integer(2, 2)})

    # "provided" is given (and in range); "sampled" is missing and filled by sampling.
    sampled_params = space.sample_warm_start({"provided": 1})

    assert sampled_params == {"provided": 1, "sampled": 2}


def test_ga_search_save_and_load_round_trip(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO)
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    search.extra_state = "persisted"
    search.logbook = [{"generation": 0}]
    checkpoint_path = tmp_path / "ga_search.pkl"

    search.save(checkpoint_path)

    restored = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    restored.load(checkpoint_path)

    assert "GASearchCV model successfully saved" in caplog.text
    assert "GASearchCV model successfully loaded" in caplog.text
    assert restored.extra_state == "persisted"
    assert restored.logbook == [{"generation": 0}]


def test_fitted_ga_search_save_and_load_round_trip(tmp_path):
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=0,
    )

    search = GASearchCV(
        estimator=DecisionTreeClassifier(random_state=0),
        param_grid={"max_depth": Integer(1, 3)},
        cv=2,
        scoring="accuracy",
        population_size=3,
        generations=1,
        verbose=False,
    )
    search.fit(X_train, y_train)
    checkpoint_path = tmp_path / "fitted_ga_search.pkl"

    search.save(checkpoint_path)

    restored = GASearchCV(
        estimator=DecisionTreeClassifier(random_state=0),
        param_grid={"max_depth": Integer(1, 3)},
        cv=2,
        scoring="accuracy",
    )
    restored.load(checkpoint_path)

    assert restored.best_score_ == search.best_score_
    assert restored.best_params_ == search.best_params_
    assert restored.predict(X_test).shape[0] == X_test.shape[0]


@pytest.mark.parametrize(
    "build",
    [
        lambda: GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            param_grid={
                "max_depth": Integer(1, 3),
                "min_samples_split": Integer(2, 5),
            },
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=2,
        ),
        lambda: GAFeatureSelectionCV(
            estimator=DecisionTreeClassifier(random_state=0),
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=2,
        ),
    ],
    ids=["GASearchCV", "GAFeatureSelectionCV"],
)
def test_load_accepts_raw_pickled_instance(build, tmp_path):
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=0,
    )

    estimator = build()
    estimator.fit(X_train, y_train)

    checkpoint_path = tmp_path / "raw_instance.pkl"
    with open(checkpoint_path, "wb") as f:
        pickle.dump(estimator, f)

    restored = build()
    restored.load(checkpoint_path)

    assert restored.predict(X_test).shape[0] == X_test.shape[0]
    if isinstance(restored, GAFeatureSelectionCV):
        assert np.array_equal(restored.support_, estimator.support_)
        assert np.array_equal(restored.best_features_, estimator.best_features_)
    else:
        assert restored.best_score_ == estimator.best_score_
        assert restored.best_params_ == estimator.best_params_


@pytest.mark.parametrize("search_class", [GASearchCV, GAFeatureSelectionCV])
@pytest.mark.parametrize("file_format", ["saved_search", "raw_instance"])
@pytest.mark.parametrize("fitted_source", [False, True])
@pytest.mark.parametrize("backend", ["deap", "scipy", "nevergrad", "cmaes", "pymoo"])
def test_loading_a_search_replaces_previous_fitted_results(
    search_class, file_format, fitted_source, backend, tmp_path
):
    if backend != "deap":
        pytest.importorskip(backend)
    iris = load_iris(as_frame=True)
    grid = {"max_depth": Integer(1, 4), "min_samples_leaf": Integer(1, 3)}
    extra = {"param_grid": grid} if search_class is GASearchCV else {}
    target = search_class(
        DecisionTreeClassifier(random_state=7),
        cv=2,
        population_size=6,
        generations=0,
        random_state=7,
        n_jobs=1,
        optimizer_backend=backend,
        final_selection=True,
        verbose=False,
        **extra,
    ).fit(iris.data, iris.target)
    source = clone(target).set_params(final_selection=False, refit=not fitted_source)
    values = iris.data.to_numpy()[:, :-1]
    if fitted_source:
        source.fit(values, iris.target)

    path = tmp_path / "saved.pkl"
    if file_format == "raw_instance":
        path.write_bytes(pickle.dumps(source))
    else:
        source.save(path)
    target.load(path)

    for name in ("best_estimator_", "estimator_", "final_selection_results_", "feature_names_in_"):
        assert not hasattr(target, name), name
    assert not any(hasattr(target, name) for name in target._volatile_pickle_attrs)
    if fitted_source:
        assert target.fit_counts_ == source.fit_counts_
        np.testing.assert_array_equal(
            target.cv_results_["mean_test_score"], source.cv_results_["mean_test_score"]
        )
        if search_class is GAFeatureSelectionCV:
            np.testing.assert_array_equal(target.transform(values), source.transform(values))
    else:
        with pytest.raises(NotFittedError):
            check_is_fitted(target)
        for name in (
            "fit_stats_",
            "history",
            "history_",
            "logbook_",
            "hof_",
            "metrics_list_",
            "refit_metric_",
            "cv_results_",
            "support_",
            "X_",
            "y_",
        ):
            assert not hasattr(target, name), name


def test_ga_search_save_and_load_errors_are_reported(tmp_path, caplog):
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )

    with pytest.raises(OSError):
        search.save(tmp_path / "missing" / "ga_search.pkl")
    with pytest.raises(FileNotFoundError):
        search.load(tmp_path / "missing.pkl")

    assert "Error saving GASearchCV" in caplog.text
    assert "Error loading GASearchCV" in caplog.text


def test_ga_feature_selection_save_and_load_round_trip(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO)
    selector = GAFeatureSelectionCV(
        estimator=DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )
    selector.extra_state = "persisted"
    selector.logbook = [{"generation": 0}]
    checkpoint_path = tmp_path / "ga_feature_selection.pkl"

    selector.save(checkpoint_path)

    restored = GAFeatureSelectionCV(
        estimator=DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )
    restored.load(checkpoint_path)

    assert "GAFeatureSelectionCV model successfully saved" in caplog.text
    assert "GAFeatureSelectionCV model successfully loaded" in caplog.text
    assert restored.extra_state == "persisted"
    assert restored.logbook == [{"generation": 0}]


def test_ga_feature_selection_save_and_load_errors_are_reported(tmp_path, caplog):
    selector = GAFeatureSelectionCV(
        estimator=DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )

    with pytest.raises(OSError):
        selector.save(tmp_path / "missing" / "ga_feature_selection.pkl")
    with pytest.raises(FileNotFoundError):
        selector.load(tmp_path / "missing.pkl")

    assert "Error saving GAFeatureSelectionCV" in caplog.text
    assert "Error loading GAFeatureSelectionCV" in caplog.text


def test_ga_feature_selection_support_mask_requires_fit():
    selector = GAFeatureSelectionCV(
        estimator=DecisionTreeClassifier(),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )

    with pytest.raises(NotFittedError, match="not fitted yet"):
        selector._get_support_mask()


def _checkpoint_estimator():
    return GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2), "min_samples_split": Integer(2, 5)},
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )


def test_model_checkpoint_save_load_and_error_paths(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO)
    estimator = _checkpoint_estimator()
    checkpoint_path = tmp_path / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(checkpoint_path)

    checkpoint.on_step(logbook=None, estimator=estimator)
    loaded_checkpoint = checkpoint.load()

    failing_checkpoint = ModelCheckpoint(tmp_path / "missing" / "checkpoint.pkl")
    failing_checkpoint.on_step(logbook=None, estimator=estimator)

    with pytest.raises(FileNotFoundError):
        ModelCheckpoint(tmp_path / "missing.pkl").load()

    assert "Checkpoint saved to" in caplog.text
    assert "Error saving checkpoint" in caplog.text
    assert "Error loading checkpoint" in caplog.text
    assert loaded_checkpoint["estimator_state"]["scoring"] == "accuracy"
    assert loaded_checkpoint["logbook"] is None


def test_model_checkpoint_estimator_state_keys(tmp_path):
    estimator = _checkpoint_estimator()
    checkpoint_path = tmp_path / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(checkpoint_path)

    checkpoint.on_step(logbook=None, estimator=estimator)
    loaded_checkpoint = checkpoint.load()

    estimator_state = loaded_checkpoint["estimator_state"]
    expected_keys = {
        "estimator",
        "cv",
        "scoring",
        "population_size",
        "generations",
        "param_grid",
        "algorithm",
    }
    assert expected_keys.issubset(estimator_state.keys())

    assert isinstance(estimator_state["estimator"], DecisionTreeClassifier)
    assert estimator_state["cv"] == 2
    assert estimator_state["scoring"] == "accuracy"
    assert estimator_state["population_size"] == estimator.population_size
    assert estimator_state["generations"] == estimator.generations
    assert list(estimator_state["param_grid"].keys()) == ["max_depth", "min_samples_split"]
    assert estimator_state["param_grid"]["max_depth"].lower == 1
    assert estimator_state["param_grid"]["max_depth"].upper == 2
    assert estimator_state["algorithm"] == estimator.algorithm


@pytest.mark.parametrize(
    "estimator",
    [
        GASearchCV(
            estimator=DecisionTreeClassifier(),
            param_grid={"max_depth": Integer(1, 3), "min_samples_split": Integer(2, 5)},
        ),
        GAFeatureSelectionCV(estimator=DecisionTreeClassifier()),
    ],
    ids=["GASearchCV", "GAFeatureSelectionCV"],
)
def test_checkpoint_state_honors_serialization_contract(estimator):
    """#297: the checkpoint state is a constructor-compatible subset of save/load.

    Every key ModelCheckpoint persists must be an ``__init__`` parameter (so the
    checkpoint replays as ``ClassName(**state)``) and must also live in the full
    ``_serializable_state()`` used by save/load, so the two serialization paths
    cannot silently drift apart.
    """
    checkpoint = estimator._checkpoint_state()
    full = estimator._serializable_state()
    params = estimator.get_params(deep=False)

    # Constructor-compatible: every checkpoint key is an __init__ parameter...
    assert set(checkpoint).issubset(params), set(checkpoint) - set(params)
    # ...and the checkpoint actually replays through the constructor.
    type(estimator)(**checkpoint)

    # Consistent with save/load: the checkpoint is a subset of the full state.
    assert set(checkpoint).issubset(full), set(checkpoint) - set(full)


def test_model_checkpoint_supports_feature_selection_estimator(tmp_path, caplog):
    """Checkpointing and resuming a GAFeatureSelectionCV must work (#297).

    GAFeatureSelectionCV has no ``param_grid`` attribute; the checkpoint state
    builder used to read ``estimator.param_grid`` unconditionally, so every
    on_step call failed with AttributeError and the estimator state was never
    saved. ``param_grid`` is now only included when the estimator defines it, so
    the saved state is both correct and usable by the resume path.
    """
    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "fs_checkpoint.pkl")

    def build():
        return GAFeatureSelectionCV(
            estimator=DecisionTreeClassifier(random_state=0),
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=2,
        )

    build().fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    assert "Error saving checkpoint" not in caplog.text

    loaded = ModelCheckpoint(checkpoint_path=checkpoint_path).load()
    assert "estimator_state" in loaded
    # param_grid is GASearchCV-only, so it must be absent for a feature selector.
    assert "param_grid" not in loaded["estimator_state"]
    assert loaded["estimator_state"]["scoring"] == "accuracy"

    # Round trip: the real saved checkpoint must feed the resume path without
    # error and yield a fitted selector.
    resumed = build()
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    assert resumed.support_.shape[0] == X.shape[1]
    assert resumed.support_.any()


def test_feature_selection_checkpoint_resume_restores_fitness_cache(tmp_path):
    """GAFeatureSelectionCV restores its fitness cache on resume (#299).

    Covers the ``runtime_state`` restore branch in GAFeatureSelectionCV.fit,
    mirroring the GASearchCV path. The checkpoint is built directly so the test
    targets the restore branch specifically (feature-selection checkpoint
    *saving* is fixed separately).
    """
    import pickle

    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "fs_resume_checkpoint.pkl")

    # A minimal pre-existing checkpoint carrying a sentinel cache entry. The
    # sentinel is never generated during fit, so its presence afterwards proves
    # the resume path reloaded the cache onto the estimator.
    sentinel_key = ("__fs_resume_sentinel__",)
    checkpoint_data = {
        "estimator_state": {},
        "logbook": None,
        "runtime_state": {"fitness_cache": {sentinel_key: {"fitness": (0.5,)}}},
    }
    with open(checkpoint_path, "wb") as f:
        pickle.dump(checkpoint_data, f)

    resumed = GAFeatureSelectionCV(
        estimator=DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    assert sentinel_key in resumed.fitness_cache


def test_checkpoint_resume_preserves_logbook_and_fit_stats(tmp_path):
    """#299: resuming from a checkpoint must not drop prior-run history.

    ``_register()`` unconditionally rebuilds ``self.logbook`` (it also rebuilds
    the toolbox/population/hof, which are unpicklable ``deap`` objects that
    can't be checkpointed). That used to wipe out the logbook ``fit`` had just
    restored from the checkpoint, silently dropping every pre-resume candidate
    from ``cv_results_``/``history`` and resetting ``fit_stats_`` counters back
    to zero on every resume.
    """
    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "resume_history_checkpoint.pkl")

    def build():
        return GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            # Keep the space larger than both phases' proposal budgets.
            param_grid={"max_depth": Integer(1, 12), "min_samples_leaf": Integer(1, 4)},
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=1,
            random_state=0,
        )

    first = build()
    first.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    first_logbook_len = len(first.logbook.chapters["parameters"])
    first_evaluated = first.fit_stats_["evaluated_candidates"]
    assert first_logbook_len > 0
    assert first_evaluated > 0

    resumed = build()
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    # The resumed logbook must contain the first run's records plus the new
    # ones, not just the new run's (which is what the bug produced).
    assert len(resumed.logbook.chapters["parameters"]) > first_logbook_len
    # fit_stats_ counters must accumulate across the resume, not reset to 0.
    assert resumed.fit_stats_["evaluated_candidates"] > first_evaluated


def test_checkpoint_resume_continues_generation_numbering(tmp_path):
    """#299: resumed generations must continue, not restart, the gen count.

    Every algorithm variant (``eaSimple``, ``eaMuPlusLambda``,
    ``eaMuCommaLambda``) restarted its local ``gen`` counter at 0 on every
    ``fit`` call, so a resumed run's ``history``/``logbook`` used to show
    duplicate generation indices (e.g. ``0, 1`` from the first run followed by
    another ``0, 1`` after resume) instead of one increasing sequence.
    """
    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "resume_gen_checkpoint.pkl")

    def build():
        return GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            # Continuing generation numbers requires room for another generation.
            param_grid={"max_depth": Integer(1, 12), "min_samples_leaf": Integer(1, 4)},
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=1,
            random_state=0,
        )

    first = build()
    first.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    first_gens = list(first.history["gen"])

    resumed = build()
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))
    resumed_gens = list(resumed.history["gen"])

    # First run's generation indices are preserved verbatim at the front...
    assert resumed_gens[: len(first_gens)] == first_gens
    # ...the new generations continue strictly upward from there...
    assert resumed_gens[len(first_gens) :] == [g + max(first_gens) + 1 for g in first_gens]
    # ...so no generation index repeats.
    assert len(resumed_gens) == len(set(resumed_gens))


@pytest.mark.parametrize(
    "kind, initializer",
    [("hyperparameters", "random"), ("hyperparameters", "smart"), ("features", "random")],
)
def test_resume_explores_new_candidates_reproducibly(tmp_path, kind, initializer):
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=64, n_features=24, random_state=42)

    def run(path):
        options = dict(
            estimator=DecisionTreeClassifier(random_state=42),
            random_state=42,
            n_jobs=1,
            cv=2,
            population_size=6,
            population_initializer=initializer,
            generations=0 if kind == "hyperparameters" else 1,
            verbose=False,
        )
        if kind == "features":
            search = GAFeatureSelectionCV(max_features=6, **options)
        else:
            search = GASearchCV(
                param_grid={"max_depth": Integer(2, 20), "min_samples_leaf": Integer(1, 16)},
                **options,
            )
        search.fit(X, y, callbacks=[ModelCheckpoint(path)])
        return list(search.fitness_cache)

    first_path = tmp_path / "first.pkl"
    duplicate = tmp_path / "duplicate.pkl"
    first = run(first_path)
    shutil.copyfile(first_path, duplicate)
    second = run(first_path)
    assert second[: len(first)] == first and len(second) > len(first)
    assert run(duplicate) == second
    assert len(run(first_path)) > len(second)


@pytest.mark.parametrize("kind", ["hyperparameters", "features"])
@pytest.mark.parametrize("resumed_size", [1, 3])
def test_resume_keeps_tied_elites_in_order(tmp_path, kind, resumed_size):
    from sklearn.dummy import DummyClassifier

    X, y = load_iris(return_X_y=True)
    path = tmp_path / "ties.pkl"

    def archive(size):
        options = dict(
            estimator=DummyClassifier(),
            random_state=42,
            generations=0,
            population_size=6,
            keep_top_k=size,
            scoring="accuracy",
            refit=False,
            cv=2,
            n_jobs=1,
            verbose=False,
        )
        if kind == "features":
            search = GAFeatureSelectionCV(max_features=1, **options)
        else:
            search = GASearchCV(param_grid={"random_state": Integer(0, 999)}, **options)
        search.fit(X, y, callbacks=[ModelCheckpoint(path)])
        return list(map(tuple, search.hof)) if kind == "features" else list(search.hof.values())

    original = archive(3)
    assert len(original) == 3
    assert archive(resumed_size) == original[:resumed_size]


def test_resumed_selector_retains_earlier_elite(tmp_path):
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=216, n_features=24, n_informative=8, n_redundant=4, random_state=2702
    )
    path = tmp_path / "elite.pkl"
    for _ in range(2):
        selector = GAFeatureSelectionCV(
            DecisionTreeClassifier(random_state=2702),
            max_features=6,
            scoring="accuracy",
            cv=3,
            population_size=6,
            generations=1,
            random_state=2702,
            n_jobs=1,
            verbose=False,
        )
        selector.fit(X[:144], y[:144], callbacks=[ModelCheckpoint(path)])
        masks = selector.cv_results_["features"]
        scores = selector.cv_results_["mean_test_score"]
        selected = next(
            score for mask, score in zip(masks, scores) if np.array_equal(mask, selector.support_)
        )
        assert selected == max(scores)


def test_checkpoint_resume_preserves_random_state(tmp_path):
    """#299: random_state must survive checkpoint resume and actually seed it.

    ``_checkpoint_core_keys`` did not include ``random_state``, so a resumed
    estimator silently fell back to whatever its own constructor set (often
    None) instead of the value the checkpointed run was built with. Restoring
    the key alone is not enough either: seeding happened *before* the
    checkpoint's ``estimator_state`` was applied to ``self``, so it used the
    pre-resume value regardless. Both are exercised here: the restored
    attribute, and that two independent resumes from the same checkpoint (each
    built without a random_state of their own) produce identical results --
    the only source of determinism available to them is the seed restored
    from the checkpoint.
    """
    X, y = load_iris(return_X_y=True)
    base_checkpoint = tmp_path / "base_checkpoint.pkl"

    # A wide, two-parameter grid sampled by a tiny population: different random
    # trajectories are overwhelmingly likely to evaluate different candidates
    # and land on different fitness values, so this is sensitive to exactly the
    # kind of divergence an unseeded (or wrongly-seeded) resume would produce.
    def build(random_state=None):
        return GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            param_grid={
                "max_depth": Integer(1, 50),
                "min_samples_split": Integer(2, 50),
            },
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=1,
            random_state=random_state,
        )

    first = build(random_state=42)
    first.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=str(base_checkpoint)))

    def resume_from_base(name):
        checkpoint_path = tmp_path / f"resume_{name}.pkl"
        shutil.copy(base_checkpoint, checkpoint_path)
        resumed = build(random_state=None)
        resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=str(checkpoint_path)))
        return resumed

    resumed_a = resume_from_base("a")
    resumed_b = resume_from_base("b")

    assert resumed_a.random_state == 42
    assert resumed_b.random_state == 42
    assert resumed_a.best_params_ == resumed_b.best_params_
    assert resumed_a.best_score_ == resumed_b.best_score_
    assert list(resumed_a.history["fitness"]) == list(resumed_b.history["fitness"])


import pickle
from unittest.mock import patch


def test_save_raises_on_serialization_error(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    with patch("sklearn_genetic._base.pickle.dumps", side_effect=pickle.PicklingError("boom")):
        with pytest.raises(pickle.PicklingError, match="boom"):
            search.save(tmp_path / "test.pkl")
    assert "Error serializing GASearchCV" in caplog.text


def test_load_raises_on_corrupted_file(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    corrupted = tmp_path / "corrupted.pkl"
    corrupted.write_bytes(b"not a valid pickle")
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    with pytest.raises(pickle.UnpicklingError):
        search.load(corrupted)
    assert "corrupted checkpoint" in caplog.text


def test_load_raises_on_missing_key(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    incomplete = tmp_path / "incomplete.pkl"
    incomplete_data = {"estimator_state": {"best_score_": -1.0}}
    with open(incomplete, "wb") as f:
        pickle.dump(incomplete_data, f)
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=0,
        random_state=7,
        n_jobs=1,
        verbose=False,
    ).fit(*load_iris(return_X_y=True))
    before = vars(search).copy()
    with pytest.raises(KeyError):
        search.load(incomplete)
    assert vars(search).keys() == before.keys()
    assert all(vars(search)[name] is value for name, value in before.items())
    assert "missing key in checkpoint" in caplog.text


def test_load_raises_on_non_instance_payload(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    # A pickled list is neither a checkpoint dict nor an object with ``__dict__``,
    # so the raw-instance fallback has nothing to restore from.
    not_an_instance = tmp_path / "not_an_instance.pkl"
    with open(not_an_instance, "wb") as f:
        pickle.dump(["not", "an", "instance"], f)
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    with pytest.raises(AttributeError):
        search.load(not_an_instance)
    assert "invalid checkpoint payload" in caplog.text


def test_checkpoint_load_raises_on_corrupted_file(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    corrupted = tmp_path / "corrupted_checkpoint.pkl"
    corrupted.write_bytes(b"not a valid pickle")
    checkpoint = ModelCheckpoint(corrupted)
    with pytest.raises(pickle.UnpicklingError):
        checkpoint.load()
    assert "corrupted file" in caplog.text


def test_checkpoint_load_raises_on_file_not_found(tmp_path, caplog):
    import logging

    caplog.set_level(logging.ERROR)
    inaccessible = tmp_path / "no_such_dir" / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(inaccessible)
    with pytest.raises(FileNotFoundError):
        checkpoint.load()
    assert "file not found" in caplog.text


def test_checkpoint_on_step_warns_on_oserror(tmp_path, caplog):
    import logging

    caplog.set_level(logging.WARNING)
    estimator = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2), "min_samples_split": Integer(2, 5)},
        cv=2,
        scoring="accuracy",
        population_size=4,
        generations=2,
    )
    bad_path = tmp_path / "missing_dir" / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(bad_path)
    checkpoint.on_step(logbook=None, estimator=estimator)
    assert "Error saving checkpoint" in caplog.text


def test_checkpoint_on_step_warns_on_non_serializable_state(tmp_path, caplog):
    import logging

    caplog.set_level(logging.WARNING)
    estimator = _checkpoint_estimator()
    estimator.fit(*load_iris(return_X_y=True))
    path = tmp_path / "checkpoint.pkl"
    checkpoint = ModelCheckpoint(path)
    log = [{"gen": 0}]
    checkpoint.on_step(logbook=log, estimator=estimator)
    saved = path.read_bytes()
    estimator.scoring = lambda model, X, y: 0
    log.append({"gen": 1})
    checkpoint.on_step(logbook=log, estimator=estimator)
    assert "Error saving checkpoint" in caplog.text
    assert path.read_bytes() == saved
    assert checkpoint.load()["logbook"] == [{"gen": 0}]
    assert list(tmp_path.iterdir()) == [path]


class _PickleableReportValue(list):
    def __deepcopy__(self, memo):
        raise TypeError("report value supports pickle but cannot be deep-copied")


@pytest.mark.parametrize("location", ["generation", "candidate"])
def test_checkpoint_saves_pickleable_report_metadata(tmp_path, location):
    estimator = _checkpoint_estimator()
    estimator.fit(*load_iris(return_X_y=True))
    log = [{"gen": 0}]
    value = _PickleableReportValue(["saved"])
    candidate = estimator.logbook.chapters["parameters"][0]
    record = log[0] if location == "generation" else candidate
    record["details"] = value

    checkpoint = ModelCheckpoint(tmp_path / "metadata.pkl")
    checkpoint.on_step(logbook=log, estimator=estimator)
    value.append("added after the checkpoint")
    saved = checkpoint.load()
    saved_candidate = saved["runtime_state"]["candidate_logbook"].chapters["parameters"][0]
    saved_record = saved["logbook"][0] if location == "generation" else saved_candidate
    assert type(saved_record["details"]) is _PickleableReportValue
    assert saved_record["details"] == ["saved"]


@pytest.mark.parametrize("cleanup_locked", [False, True])
def test_checkpoint_preserves_snapshot_on_publish_failure(
    tmp_path, caplog, monkeypatch, cleanup_locked
):
    from pathlib import Path

    checkpoint = ModelCheckpoint(tmp_path / "checkpoint.pkl")
    estimator = _checkpoint_estimator()
    checkpoint.on_step(logbook=[{"gen": 0}], estimator=estimator)

    def denied(*args, **kwargs):
        raise PermissionError("file is locked")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", denied)
        if cleanup_locked:
            patch.setattr(Path, "unlink", denied)
        checkpoint.on_step(logbook=[{"gen": 1}], estimator=estimator)

    assert checkpoint.load()["logbook"] == [{"gen": 0}]
    assert "Error saving checkpoint" in caplog.text
    if cleanup_locked:
        assert "Error removing temporary checkpoint" in caplog.text
    else:
        assert list(tmp_path.iterdir()) == [checkpoint.checkpoint_path]


def test_load_raises_on_oserror(tmp_path, caplog):
    import logging
    from unittest.mock import mock_open, patch

    caplog.set_level(logging.ERROR)
    search = GASearchCV(
        estimator=DecisionTreeClassifier(),
        param_grid={"max_depth": Integer(1, 2)},
        cv=2,
        scoring="accuracy",
    )
    good_file = tmp_path / "good.pkl"
    search.save(good_file)
    with patch("builtins.open", side_effect=PermissionError("denied")):
        with pytest.raises(PermissionError, match="denied"):
            search.load(good_file)
    assert "Error loading GASearchCV" in caplog.text


def test_checkpoint_load_raises_on_oserror(tmp_path, caplog):
    import logging
    from unittest.mock import patch

    caplog.set_level(logging.ERROR)
    good_file = tmp_path / "checkpoint.pkl"
    good_file.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00N.")
    checkpoint = ModelCheckpoint(good_file)
    with patch("builtins.open", side_effect=PermissionError("denied")):
        with pytest.raises(PermissionError, match="denied"):
            checkpoint.load()
    assert "Error loading checkpoint from" in caplog.text


def test_checkpoint_resume_restores_adapter_state(tmp_path):
    """Adapter step counters must survive checkpoint resume.

    The crossover/mutation adapters are stateful: they track ``current_step``
    and ``current_value`` which control the probability schedule across
    generations. Before this fix the adapters were not included in the
    checkpoint's ``runtime_state``, so a resumed run restarted from step 0
    instead of continuing from where the previous run left off.
    """
    from ..schedules.schedulers import ExponentialAdapter

    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "adapter_checkpoint.pkl")

    def build():
        return GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            # Keep the space larger than the 28-proposal run so schedules advance.
            param_grid={"max_depth": Integer(1, 50)},
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=3,
            crossover_probability=ExponentialAdapter(0.8, 0.2, 0.1),
            mutation_probability=ExponentialAdapter(0.6, 0.1, 0.1),
        )

    first = build()
    first.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    cx_step_after_first = first.crossover_adapter.current_step
    mut_step_after_first = first.mutation_adapter.current_step
    cx_value_after_first = first.crossover_adapter.current_value
    mut_value_after_first = first.mutation_adapter.current_value
    assert cx_step_after_first > 0
    assert mut_step_after_first > 0

    resumed = build()
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    # After resume, the adapter must continue from the first run's final
    # state, not restart from step 0. With 3 more generations the final
    # step count should be first_run_steps + 3.
    assert resumed.crossover_adapter.current_step == cx_step_after_first + 3
    assert resumed.mutation_adapter.current_step == mut_step_after_first + 3
    # Values must continue decaying, not restart from initial values.
    assert resumed.crossover_adapter.current_value < cx_value_after_first
    assert resumed.mutation_adapter.current_value < mut_value_after_first


def test_checkpoint_resume_restores_adapter_state_feature_selection(tmp_path):
    """GAFeatureSelectionCV must also restore adapter state on resume."""
    from ..schedules.schedulers import InverseAdapter

    X, y = load_iris(return_X_y=True)
    checkpoint_path = str(tmp_path / "fs_adapter_checkpoint.pkl")

    def build():
        return GAFeatureSelectionCV(
            estimator=DecisionTreeClassifier(random_state=0),
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=3,
            crossover_probability=InverseAdapter(0.8, 0.2, 0.1),
            mutation_probability=InverseAdapter(0.6, 0.1, 0.1),
        )

    first = build()
    first.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    cx_step_after_first = first.crossover_adapter.current_step
    mut_step_after_first = first.mutation_adapter.current_step

    resumed = build()
    resumed.fit(X, y, callbacks=ModelCheckpoint(checkpoint_path=checkpoint_path))

    assert resumed.crossover_adapter.current_step == cx_step_after_first + 3
    assert resumed.mutation_adapter.current_step == mut_step_after_first + 3


def test_adapter_state_dict_round_trip():
    """BaseAdapter.state_dict/load_state_dict preserve mutable state."""
    from ..schedules.schedulers import ExponentialAdapter, InverseAdapter, PotentialAdapter

    for cls in (ExponentialAdapter, InverseAdapter, PotentialAdapter):
        adapter = cls(initial_value=0.8, end_value=0.2, adaptive_rate=0.1)
        for _ in range(5):
            adapter.step()
        state = adapter.state_dict()

        fresh = cls(initial_value=0.8, end_value=0.2, adaptive_rate=0.1)
        assert fresh.current_step == 0
        fresh.load_state_dict(state)
        assert fresh.current_step == adapter.current_step
        assert fresh.current_value == pytest.approx(adapter.current_value)


@pytest.mark.parametrize("saved_bound,constructor_bound", [(5, 1), (1, 5)])
def test_feature_checkpoint_validates_restored_bounds(tmp_path, saved_bound, constructor_bound):
    X, y = load_iris(return_X_y=True)
    path = tmp_path / "feature_bound.pkl"
    with path.open("wb") as stream:
        pickle.dump({"estimator_state": {"max_features": saved_bound}, "logbook": None}, stream)
    search = GAFeatureSelectionCV(
        DecisionTreeClassifier(),
        max_features=constructor_bound,
        cv=2,
        population_size=4,
        generations=0,
        verbose=False,
    )
    callback = ModelCheckpoint(checkpoint_path=str(path))
    if saved_bound > X.shape[1]:
        with pytest.raises(ValueError, match="max_features"):
            search.fit(X, y, callbacks=callback)
    else:
        search.fit(X, y, callbacks=callback)
        assert search.get_support().sum() == saved_bound


@pytest.mark.parametrize("search_class", [GASearchCV, GAFeatureSelectionCV])
def test_checkpoint_reconstruction_preserves_finalist_validation(tmp_path, search_class):
    from sklearn.model_selection import StratifiedKFold
    from sklearn_genetic import subsample_cv

    X, y = load_iris(return_X_y=True)
    full_cv = list(StratifiedKFold(3).split(X, y))
    search_cv = [full_cv[0], *subsample_cv(full_cv[1:2], 0.5, stratify=y, random_state=2)]
    extra = {"param_grid": {"max_depth": Integer(1, 5)}} if search_class is GASearchCV else {}
    search = search_class(
        DecisionTreeClassifier(random_state=2),
        cv=search_cv,
        scoring="accuracy",
        population_size=4,
        generations=0,
        random_state=2,
        n_jobs=1,
        verbose=False,
        final_selection="reuse_folds",
        error_score="raise",
        final_selection_top_k=2,
        final_selection_cv=full_cv,
        **extra,
    )
    callback = ModelCheckpoint(str(tmp_path / "finalists.pkl"))
    search.fit(X, y, callbacks=callback)
    reconstructed = search_class(**callback.load()["estimator_state"])
    reconstructed.fit(X, y)
    results = reconstructed.final_selection_results_
    assert results["enabled"] is True
    assert len(results["candidates"]) == 2
    assert all(len(candidate["cv_scores"]) == 3 for candidate in results["candidates"])
    assert reconstructed.predict(X).shape == y.shape
    assert all(candidate["reused_folds"] == 1 for candidate in results["candidates"])
    reconstructed.fit(X, y, callbacks=callback)
    resumed_candidates = reconstructed.final_selection_results_["candidates"]
    assert len(resumed_candidates) == 2
    assert all(candidate["reused_folds"] == 1 for candidate in resumed_candidates)
    assert reconstructed.fit_counts_["finalist_fold_fits"] == 4


class _GenerationIndexedScorer:
    """Picklable scorer returning a generation-indexed score stored in ``state_path``."""

    def __init__(self, state_path, scores):
        self.state_path = str(state_path)
        self.scores = tuple(scores)

    def __call__(self, estimator, X, y):
        from pathlib import Path

        generation = int(Path(self.state_path).read_text(encoding="utf-8"))
        return float(self.scores[min(generation, len(self.scores) - 1)])


class _AdvanceGenerationCounter(BaseCallback):
    def __init__(self, state_path):
        self.state_path = str(state_path)

    def on_step(self, record=None, logbook=None, estimator=None):
        from pathlib import Path

        path = Path(self.state_path)
        path.write_text(str(int(path.read_text(encoding="utf-8")) + 1), encoding="utf-8")
        return False


def _build_deap_telemetry_search(
    kind, algorithm, scorer, *, generations=2, diversity_control=False
):
    common = dict(
        estimator=DecisionTreeClassifier(random_state=0),
        cv=2,
        scoring=scorer,
        population_size=4,
        generations=generations,
        crossover_probability=0.5,
        mutation_probability=0.5,
        algorithm=algorithm,
        use_cache=False,
        refit=False,
        random_state=0,
        n_jobs=1,
        verbose=False,
        diversity_control=diversity_control,
        diversity_threshold=0.0,
        diversity_stagnation_generations=2,
        random_immigrants_fraction=0.25,
        offspring_diversity_retries=3,
    )
    if kind == "parameters":
        return GASearchCV(
            param_grid={"max_depth": Integer(1, 100), "min_samples_leaf": Integer(1, 50)},
            **common,
        )
    return GAFeatureSelectionCV(max_features=10, **common)


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize(
    "algorithm",
    ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda", "eaDifferentialEvolution"],
)
def test_deap_checkpoint_resume_preserves_telemetry_across_generations(tmp_path, kind, algorithm):
    """#299: DEAP resume must continue telemetry state and global generation indices."""
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=60, n_features=20, n_informative=8, random_state=0)
    checkpoint_path = tmp_path / "telemetry_checkpoint.pkl"
    state_path = tmp_path / "generation_index.txt"
    state_path.write_text("0", encoding="utf-8")

    scores = (0.5, 0.8, 0.6, 0.7, 0.9, 0.7)
    scorer = _GenerationIndexedScorer(state_path, scores)
    advance = _AdvanceGenerationCounter(state_path)
    checkpoint = ModelCheckpoint(str(checkpoint_path))

    first = _build_deap_telemetry_search(kind, algorithm, scorer, generations=2)
    first.fit(X, y, callbacks=[checkpoint, advance])
    assert first.history["gen"] == [0, 1, 2]
    assert first.history["best_generation"] == [0, 1, 1]
    assert first.history["stagnation_generations"] == [0, 0, 1]

    resumed = _build_deap_telemetry_search(kind, algorithm, scorer, generations=2)
    resumed.fit(X, y, callbacks=[checkpoint, advance])

    assert resumed.history["gen"] == [0, 1, 2, 3, 4, 5]
    assert resumed.history["fitness_best"] == [0.5, 0.8, 0.8, 0.8, 0.9, 0.9]
    assert resumed.history["fitness_improved"] == [True, True, False, False, True, False]
    assert resumed.history["fitness_improvement"] == pytest.approx([0.0, 0.3, 0.0, 0.0, 0.1, 0.0])
    assert resumed.history["best_generation"] == [0, 1, 1, 1, 4, 4]
    assert resumed.history["stagnation_generations"] == [0, 0, 1, 2, 0, 1]


@pytest.mark.parametrize("kind", ["parameters", "features"])
@pytest.mark.parametrize("algorithm", ["eaSimple", "eaMuPlusLambda", "eaMuCommaLambda"])
def test_deap_checkpoint_resume_triggers_diversity_control_after_prior_stagnation(
    tmp_path, kind, algorithm
):
    """#299: continued stagnation across resume must still trigger diversity control."""
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=60, n_features=20, n_informative=8, random_state=0)
    checkpoint_path = tmp_path / "diversity_checkpoint.pkl"
    state_path = tmp_path / "diversity_generation.txt"
    state_path.write_text("0", encoding="utf-8")

    scorer = _GenerationIndexedScorer(state_path, (0.8, 0.5, 0.5, 0.5, 0.5, 0.5))
    advance = _AdvanceGenerationCounter(state_path)
    checkpoint = ModelCheckpoint(str(checkpoint_path))

    first = _build_deap_telemetry_search(
        kind, algorithm, scorer, generations=2, diversity_control=True
    )
    first.fit(X, y, callbacks=[checkpoint, advance])
    assert first.history["stagnation_generations"] == [0, 1, 2]

    resumed = _build_deap_telemetry_search(
        kind, algorithm, scorer, generations=2, diversity_control=True
    )
    resumed.fit(X, y, callbacks=[checkpoint, advance])

    assert resumed.history["gen"] == [0, 1, 2, 3, 4, 5]
    assert resumed.history["stagnation_generations"] == [0, 1, 2, 3, 4, 5]
    assert resumed.history["diversity_control_triggered"][4] is True
    assert resumed.history["random_immigrants"][4] > 0


def test_deap_checkpoint_resume_handles_missing_telemetry_fields(tmp_path):
    """Resuming a legacy DEAP snapshot lacking telemetry fields still works (#299)."""
    X, y = load_iris(return_X_y=True)
    checkpoint_path = tmp_path / "legacy_telemetry_checkpoint.pkl"
    checkpoint = ModelCheckpoint(str(checkpoint_path))

    def build():
        return GASearchCV(
            estimator=DecisionTreeClassifier(random_state=0),
            param_grid={"max_depth": Integer(1, 10), "min_samples_leaf": Integer(1, 5)},
            cv=2,
            scoring="accuracy",
            population_size=4,
            generations=1,
            random_state=0,
            n_jobs=1,
            verbose=False,
        )

    build().fit(X, y, callbacks=checkpoint)
    saved = checkpoint.load()
    for row in saved["logbook"]:
        for key in ("fitness_best", "best_generation", "stagnation_generations"):
            row.pop(key, None)
    checkpoint_path.write_bytes(pickle.dumps(saved))

    resumed = build()
    resumed.fit(X, y, callbacks=checkpoint)
    assert resumed.history["gen"] == [0, 1, 2, 3]
    assert len(resumed.history["fitness_best"]) == 4
    assert all(np.isfinite(val) for val in resumed.history["fitness_best"][2:])
