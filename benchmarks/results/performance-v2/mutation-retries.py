"""Compare one checkout's DEAP mutation on two datasets at matched CV budgets."""

import argparse
from contextlib import redirect_stdout
import csv
from pathlib import Path
import sys
from unittest.mock import patch

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve()))

    from sklearn_genetic import GASearchCV
    from sklearn_genetic.callbacks import CVBudgetStopping
    from sklearn_genetic.space import Categorical, Integer

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "cache",
            "seed",
            "cv_calls",
            "evaluated_rows",
            "unique_rows",
            "mutation_calls",
            "parent_copies",
            "best_cv",
            "holdout",
        ]
    )
    cases = [
        (
            "breast_cancer",
            load_breast_cancer,
            DecisionTreeClassifier,
            StratifiedKFold,
            ["gini", "entropy"],
            "balanced_accuracy",
            balanced_accuracy_score,
        ),
        (
            "diabetes",
            load_diabetes,
            DecisionTreeRegressor,
            KFold,
            ["squared_error", "poisson"],
            "neg_mean_absolute_error",
            mean_absolute_error,
        ),
    ]
    for dataset, loader, tree, folds, criteria, scoring, metric in cases:
        X, y = loader(return_X_y=True)
        train, test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=47,
            stratify=y if dataset == "breast_cancer" else None,
        )
        for cache in (True, False):
            for seed in (11, 13, 17, 19, 23):
                search = GASearchCV(
                    tree(random_state=7),
                    param_grid={
                        "criterion": Categorical(criteria, priors=[0.85, 0.15]),
                        "splitter": Categorical(["best", "random"], priors=[0.8, 0.2]),
                        "max_depth": Integer(2, 8),
                        "min_samples_leaf": Integer(1, 8),
                        "max_features": Categorical([None, 0.75]),
                    },
                    algorithm="eaMuPlusLambda",
                    population_size=6,
                    generations=80,
                    cv=folds(3, shuffle=True, random_state=29),
                    random_state=seed,
                    n_jobs=1,
                    error_score="raise",
                    verbose=False,
                    scoring=scoring,
                    use_cache=cache,
                    crossover_probability=0.0,
                    mutation_probability=1.0,
                    offspring_diversity_retries=args.retries,
                )
                mutate = GASearchCV.mutate
                mutation_calls = parent_copies = 0

                def count_mutation(estimator, child):
                    nonlocal mutation_calls, parent_copies
                    parent = estimator._individual_key(child)
                    result = mutate(estimator, child)
                    mutation_calls += 1
                    parent_copies += estimator._individual_key(result[0]) == parent
                    return result

                with (
                    patch.object(GASearchCV, "mutate", count_mutation),
                    redirect_stdout(sys.stderr),
                ):
                    search.fit(train, y_train, callbacks=CVBudgetStopping(24))
                rows = search.cv_results_["params"]
                cv_calls = search.fit_stats_["cross_validate_calls"]
                assert cv_calls == 24
                writer.writerow(
                    [
                        dataset,
                        int(cache),
                        seed,
                        cv_calls,
                        len(rows),
                        len({tuple(sorted(row.items())) for row in rows}),
                        mutation_calls,
                        parent_copies,
                        round(abs(search.best_score_), 8),
                        round(metric(y_test, search.predict(test)), 8),
                    ]
                )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
