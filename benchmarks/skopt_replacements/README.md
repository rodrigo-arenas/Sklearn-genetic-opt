# Replacing scikit-optimize's BayesSearchCV

scikit-optimize is archived, and `BayesSearchCV` 0.10.2 fails on scikit-learn
1.10.0 (`ValueError: Invalid parameter 'n_jobs' for estimator
GaussianProcessRegressor`). These scripts run the same tuning task with four
replacements under one budget: `RandomizedSearchCV`, `HalvingRandomSearchCV`,
`OptunaSearchCV` and `GASearchCV`.

- **Data:** `fetch_california_housing`, 25% held out (`random_state=0`).
- **Model:** `HistGradientBoostingRegressor(max_iter=100, early_stopping=False)`.
- **Budget:** 40 candidate evaluations of 3-fold CV per search (120 fits plus a
  refit). `HalvingRandomSearchCV` is matched on full-data equivalents instead.
- **Seeds:** search seeds 0 to 4; the data split and CV folds stay fixed.
- **Threads:** `OMP_NUM_THREADS=1` and `n_jobs=1` for every method.

## Files

- `benchmark.py` runs the searches and writes `results/results.csv`, the
  per-search score traces and the environment.
- `analyze.py` prints the summary table and draws the two figures into
  `figures/`.
- `skopt_check.py` is the `BayesSearchCV` compatibility check. The
  `results/skopt_check_sklearn-*.log` files hold its output on scikit-learn
  1.10.0 (fails), 1.9.1 and 1.8.0 (both run).
- `requirements-lock.txt` lists the exact versions used.
- `results/` holds the run reported below. Wall times come from a laptop that
  was running other jobs, so compare them with each other only.

## Run

From this directory, with Python 3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.13 .v
uv pip install --python .v -r requirements-lock.txt
.v/Scripts/python benchmark.py --seeds 0 1 2 3 4 --budget 40 --out results/results.csv
.v/Scripts/python analyze.py results/results.csv
```

On Linux or macOS, use `.v/bin/python`. The full run took 57 minutes of
search time on an Intel i7-10750H. `--budget 6 --seeds 0` finishes in a few
minutes if you only want to check that it works.

## Results

Five seeds per method. The untuned model scored a test R² of 0.8346.

| Method | Test R² (mean ± std) | Best CV R² (mean ± std) | Wall time, s |
|---|---|---|---|
| RandomizedSearchCV | 0.8411 ± 0.0024 | 0.8339 ± 0.0015 | 120 ± 29 |
| HalvingRandomSearchCV | 0.8423 ± 0.0018 | 0.8354 ± 0.0013 | 289 ± 22 |
| OptunaSearchCV (TPE) | 0.8430 ± 0.0018 | 0.8366 ± 0.0008 | 133 ± 24 |
| GASearchCV | 0.8429 ± 0.0023 | 0.8348 ± 0.0007 | 141 ± 27 |

The test-set differences are within one seed's standard deviation. TPE had
the best CV scores and improved fastest. At 40 evaluations `GASearchCV` gets
through only two generations, so this budget is small for a genetic search.
