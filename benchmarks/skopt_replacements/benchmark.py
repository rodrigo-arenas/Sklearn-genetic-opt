"""Budget-matched comparison of BayesSearchCV replacements.

Task: tune HistGradientBoostingRegressor on the California housing data
(fetch_california_housing, 20,640 rows, 8 features) with 3-fold CV.

Every method gets the same budget of 40 candidate CV evaluations (120 model fits
plus one refit). HalvingRandomSearchCV is matched on "full-data equivalents":
it evaluates more candidates, most of them on small subsamples.

Usage:
    python benchmark.py --seeds 0 1 2 3 4 --budget 40 --out results.csv
"""

import argparse
import json
import os

# One OpenMP thread per model fit: every method runs single-threaded, which keeps
# wall times comparable on a shared machine. Must be set before sklearn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    HalvingRandomSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)

import optuna
import optuna_integration
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna_integration import OptunaSearchCV

import sklearn_genetic
from sklearn_genetic import GASearchCV
from sklearn_genetic.callbacks import CVBudgetStopping
from sklearn_genetic.space import Categorical, Continuous, Integer

optuna.logging.set_verbosity(optuna.logging.WARNING)
# optuna-integration 5.1 triggers this FutureWarning on every trial; show it once.
warnings.filterwarnings("once", category=FutureWarning)

# One search space, written in each library's syntax.
# The original BayesSearchCV version (scikit-optimize) would be:
#   {"learning_rate": Real(0.01, 0.3, prior="log-uniform"),
#    "max_leaf_nodes": Integer(8, 128),
#    "min_samples_leaf": Integer(5, 200),
#    "l2_regularization": Real(1e-6, 10.0, prior="log-uniform"),
#    "max_features": Real(0.2, 1.0),
#    "loss": Categorical(["squared_error", "absolute_error"])}

SCIPY_SPACE = {  # RandomizedSearchCV / HalvingRandomSearchCV
    "learning_rate": loguniform(0.01, 0.3),
    "max_leaf_nodes": randint(8, 129),  # randint's upper bound is exclusive
    "min_samples_leaf": randint(5, 201),
    "l2_regularization": loguniform(1e-6, 10.0),
    "max_features": uniform(0.2, 0.8),  # uniform(loc, scale) -> [0.2, 1.0]
    "loss": ["squared_error", "absolute_error"],
}

OPTUNA_SPACE = {  # OptunaSearchCV
    "learning_rate": FloatDistribution(0.01, 0.3, log=True),
    "max_leaf_nodes": IntDistribution(8, 128),
    "min_samples_leaf": IntDistribution(5, 200),
    "l2_regularization": FloatDistribution(1e-6, 10.0, log=True),
    "max_features": FloatDistribution(0.2, 1.0),
    "loss": CategoricalDistribution(["squared_error", "absolute_error"]),
}

GA_SPACE = {  # GASearchCV
    "learning_rate": Continuous(0.01, 0.3, distribution="log-uniform"),
    "max_leaf_nodes": Integer(8, 128),
    "min_samples_leaf": Integer(5, 200),
    "l2_regularization": Continuous(1e-6, 10.0, distribution="log-uniform"),
    "max_features": Continuous(0.2, 1.0),
    "loss": Categorical(["squared_error", "absolute_error"]),
}


def make_estimator():
    return HistGradientBoostingRegressor(max_iter=100, early_stopping=False, random_state=0)


def build(method, seed, budget, cv, n_train):
    est = make_estimator()
    if method == "random":
        return RandomizedSearchCV(
            est, SCIPY_SPACE, n_iter=budget, cv=cv, scoring="r2", random_state=seed, n_jobs=1
        )
    if method == "halving_random":
        # factor=3 over 4 rungs: candidates x samples summed over rungs ~= budget full-data fits.
        min_resources = n_train // 27
        n_candidates = int(round(budget * 27 / 4))
        return HalvingRandomSearchCV(
            est,
            SCIPY_SPACE,
            n_candidates=n_candidates,
            factor=3,
            resource="n_samples",
            min_resources=min_resources,
            cv=cv,
            scoring="r2",
            random_state=seed,
            n_jobs=1,
        )
    if method == "optuna_tpe":
        return OptunaSearchCV(
            est, OPTUNA_SPACE, n_trials=budget, cv=cv, scoring="r2", random_state=seed, n_jobs=1
        )
    if method == "ga":
        return GASearchCV(
            est,
            param_grid=GA_SPACE,
            cv=cv,
            scoring="r2",
            population_size=8,
            generations=100,  # upper bound; CVBudgetStopping ends the search at `budget`
            n_jobs=1,
            verbose=False,
            random_state=seed,
        )
    raise ValueError(method)


def trace(method, search):
    """Best-so-far mean CV score after each candidate evaluation (full-data methods only)."""
    if method in ("random", "optuna_tpe"):
        if method == "optuna_tpe":
            scores = [t.value for t in search.trials_]
        else:
            scores = list(search.cv_results_["mean_test_score"])
        return np.maximum.accumulate(scores).tolist()
    if method == "ga":
        h = search.history
        return {"calls": list(h["cross_validate_calls"]), "best": list(h["fitness_best"])}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument(
        "--methods", nargs="+", default=["random", "halving_random", "optuna_tpe", "ga"]
    )
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "optuna": optuna.__version__,
        "optuna-integration": optuna_integration.__version__,
        "sklearn-genetic-opt": sklearn_genetic.__version__,
    }
    print(json.dumps(env, indent=2), flush=True)

    X, y = fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    cv = KFold(n_splits=3, shuffle=True, random_state=0)
    n_train = len(X_train)
    print(f"train={X_train.shape} test={X_test.shape}", flush=True)

    default = make_estimator().fit(X_train, y_train)
    print(
        f"untuned default (max_iter=100) test R2 = {default.score(X_test, y_test):.4f}", flush=True
    )

    rows, traces = [], {}
    for method in args.methods:
        for seed in args.seeds:
            search = build(method, seed, args.budget, cv, n_train)
            fit_kwargs = {"callbacks": CVBudgetStopping(args.budget)} if method == "ga" else {}
            start = time.perf_counter()
            search.fit(X_train, y_train, **fit_kwargs)
            seconds = time.perf_counter() - start
            test_r2 = search.score(X_test, y_test)

            if method == "ga":
                cv_calls = search.fit_stats_["cross_validate_calls"]
            elif method == "optuna_tpe":
                cv_calls = len(search.trials_)
            elif method == "halving_random":
                cv_calls = sum(search.n_candidates_)
            else:
                cv_calls = len(search.cv_results_["params"])
            if method == "halving_random":
                used = np.dot(search.n_candidates_, search.n_resources_)
                full_equiv = float(used / n_train)
            else:
                full_equiv = float(cv_calls)

            row = {
                "method": method,
                "seed": seed,
                "best_cv_r2": float(search.best_score_),
                "test_r2": float(test_r2),
                "seconds": seconds,
                "candidate_cv_calls": int(cv_calls),
                "full_data_equivalent_candidates": round(full_equiv, 1),
                "best_params": json.dumps(
                    {
                        k: (float(v) if isinstance(v, (float, np.floating)) else v)
                        for k, v in search.best_params_.items()
                    },
                    default=str,
                ),
            }
            rows.append(row)
            traces[f"{method}_{seed}"] = trace(method, search)
            print(json.dumps(row), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    with open(os.path.splitext(args.out)[0] + "_traces.json", "w") as fh:
        json.dump(traces, fh)
    with open(os.path.splitext(args.out)[0] + "_env.json", "w") as fh:
        json.dump(env, fh, indent=2)

    summary = df.groupby("method").agg(
        test_r2_mean=("test_r2", "mean"),
        test_r2_std=("test_r2", "std"),
        cv_r2_mean=("best_cv_r2", "mean"),
        cv_r2_std=("best_cv_r2", "std"),
        seconds_mean=("seconds", "mean"),
        seconds_std=("seconds", "std"),
        cv_calls_mean=("candidate_cv_calls", "mean"),
        full_equiv_mean=("full_data_equivalent_candidates", "mean"),
    )
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
