---
title: Release Notes and Upgrade Guide
description: Upgrade to sklearn-genetic-opt 0.18 for nested scikit-learn pipelines, named-column feature selection, metadata routing, and log-uniform integer search.
---

:::warning Development version
You are reading the **latest (dev)** docs. For the stable version, see [stable](/stable/).
:::

# Release Notes

## 0.18.0

### Upgrade from 0.17

Use `GAFeatureSelectionCV(preserve_dataframe="align_named_columns")` when a
`ColumnTransformer` refers to columns by name and a candidate mask may drop
one. Each branch receives the surviving names during cross-validation and
refit. A nested search can replace the preprocessor, and downstream steps
that rename columns keep their own output names. Use `preserve_dataframe=True`
when every declared name is required. The [nested preprocessing recipe](./recipes/feature-selection/nested-column-search)
shows how to fit and evaluate this workflow on separate data.

For SciPy, Nevergrad, CatCMAwM and pymoo checkpoints, resume with the exact
package version that created the checkpoint. Finish a 0.17 run in its
original environment or start a new checkpoint for 0.18.

### Scikit-learn pipelines and validation

- Tune a transformer with `GASearchCV` and place it inside a pipeline or a
  `ColumnTransformer`. Its native `fit_transform` preserves cross-fitting
  for training encoders such as `TargetEncoder`. Output names and pandas or
  Polars containers follow the winning transformer's `set_output` configuration.
  Both genetic estimators also support `fit_predict` with clusterers such as
  `DBSCAN`. See the [search API](./api/gasearchcv).
- Select features around categorical encoders, sparse imputers, ensembles
  and multi-output estimators. With `refit=False`, a selector can transform
  the input for a downstream predictor. The wrapped estimator handles the
  selected columns inside each training fold. See the [feature selection API](./api/gafeatureselectioncv).
- Route groups, weights and validation features to the components that request
  them. Candidate and finalist splitters can request different groups.
  Pipeline validation matrices declared in `transform_input` receive the
  candidate's mask and fitted preprocessing. Prediction and scoring methods
  forward supported metadata, including `return_std` for Bayesian regression.
- Inspect fitted search results with `history_`, `logbook_` and `hof_`.
  On scikit-learn 1.9, native fit callbacks attached through `set_callbacks`
  can observe the search and final refit.

### Search spaces and repeated proposals

Pass a shared NumPy `RandomState` or `Generator` to any dimension to sample
from the same stream. This also works with NumPy 1.26.

Use `Integer(1, 256, distribution="log-uniform")` to explore a positive
integer parameter across orders of magnitude. The five built-in optimizers
use the same integer bins. Converting compatible SciPy distributions with
`from_sklearn_space` now preserves integer offsets and logarithmic scales.
See the [matched-budget comparison](./recipes/advanced/compare-integer-distributions).

Smart initialization stops retrying once it has covered the categorical values
with positive probability. Explicit warm starts can still supply zero-weight
values. With positive `offspring_diversity_retries`, DEAP can try another
parameter when mutation repeats a candidate. With caching, its single-child
mu/lambda algorithms can retain an already-generated, unscored crossover
sibling in multi-parameter searches. Across two tree datasets and five seeds,
the sum of distinct configurations per search rose from 235 to 239 for
mutation, with 240 uncached evaluations per strategy. Sibling preference
removed one cache hit and preserved every paired holdout score. Predictive
quality varied across experiments. See the [per-seed benchmark results](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/blob/master/benchmarks/PERFORMANCE_V2.md#retrying-discrete-hyperparameter-mutations).

### Documentation

The [stable documentation](/stable/) has a permanent address. The homepage
previews plots from the seeded gallery, and the [budget and resume tutorial](./tutorials/budgeted-optimizer-search)
runs against the published package.

## 0.17.0

### Upgrade from 0.16

Existing calls can keep DEAP and their existing optimizer configuration. Use
new controls explicitly where they help. Python support and the bundled
optimizer catalog are unchanged.

- Budget **search** CV with `CVBudgetStopping`. A CV call evaluates one
  candidate across its folds. Finalist validation and the full-data refit
  are separate; inspect `fit_counts_` and `plot_fit_work` for actual work.
- If you use callable scoring with multiple metrics, provide a dictionary
  of named scorers. With callable `refit` or `refit=False`, name the search
  objective with `objective_metric` in a multi-metric search.
- Use the same data, row order, CV splits, metadata-routing setting and
  compatible dependencies when resuming a trusted checkpoint. The SciPy,
  Nevergrad, CatCMAwM and pymoo checkpoints require the same exact package
  version that created them. Finish those 0.16.0 runs in their original
  environment or start a fresh checkpoint after upgrading. Do not overwrite
  the original snapshot to force a resume. Stored progress-only files are
  readable but cannot resume a search.
- A search with no successful candidate fits now stops before refit. Retain
  `cv_results_` and history to diagnose what failed; do not treat a numeric
  `error_score` as evidence of a successful fit.

### Feature selection, tuning and diagnostics

`GAFeatureSelectionCV(preserve_dataframe=True)` can pass
[named, typed columns](./examples/categorical-feature-selection#route-columns-by-dtype)
to a scikit-learn pipeline during CV and prediction.

`GAFeatureSelectionCV` can [start from known feature subsets](./examples/warm-start-feature-selection)
through `PopulationConfig(warm_start_masks=...)`. All five built-in backends
score the seeds on the current CV splits. Feature selection also supports
fold-local missing-value imputation, multi-output targets with compatible
estimators, and sparse transforms. See the
[sparse feature selection tutorial](./tutorials/sparse-feature-selection).

Search and finalist CV honor scikit-learn metadata routing for groups and
weights. Finalist fold reuse falls back to fresh evaluation when custom or
mixed selectors cannot be safely compared. The [CV guide](./guide/understand-cv)
and [finalist selection guide](./guide/advanced-optimizer-control) explain why
search and validation scores can differ.

Inspect phases in seconds or fresh fits with `plot_fit_work`, per-fold
scores with `plot_cv_fold_scores`, and search versus finalist scores with
`plot_finalist_scores`. The [plot API](./api/plots) shows inputs and
limitations, including interrupted fits.

[Saved candidate records](./api/callbacks#logbooksaver) use the row position
in `cv_results_` as their index, including proposals resolved by the cache.

### Budgeted runs and performance

Both search estimators reuse local worker threads across parallel candidate
batches, look up cached proposals with less work, and assemble `cv_results_`
in bounded batches. The [backend benchmark](./benchmarks/optimizer-catalog#compare-with-random-search-and-optuna-tpe)
compares random search and Optuna TPE at matched evaluation counts and
elapsed-time checkpoints, with a separate held-out score.

Use `CVBudgetStopping` to cap new search CV calls and
`ModelCheckpoint(every_n_generations=N)` to reduce writes. The
[budget and resume tutorial](./tutorials/budgeted-optimizer-search) shows how
to account for work from a partial generation. Checkpoint errors identify
invalid generation records and unreadable solver state before fresh CV.
SciPy and pymoo compute binary proposal signatures faster, and all four
shared-runtime engines can fingerprint plain list and tuple CV selectors directly.

With caching enabled and finalist selection off, SciPy, Nevergrad, CatCMAwM
and pymoo now stop at a generation boundary after visiting every candidate
in a finite space. Check [the stopping rules](./api/optimizer-backends) and
inspect `search_space_exhausted_` after fitting.

## 0.16.0

### Choose an optimization backend

Upgrade the base package to keep using DEAP. To switch to another engine, install
its extra and set `optimizer_backend` on either estimator. For example:

```bash
python -m pip install "sklearn-genetic-opt[pymoo]==0.16.0"
```

The optional extras are `scipy`, `nevergrad`, `cmaes` and `pymoo`. Existing
DEAP searches keep their constructor defaults.

Both search estimators accept the keyword-only `optimizer_backend` setting.
DEAP remains the default. SciPy, Nevergrad, CatCMAwM, pymoo and external
optimizer callables use estimator-owned CV, cache, history and refit. LivePlot
and early stopping work across the catalog. All five engines now support
generation checkpoints. Nevergrad and CatCMAwM restore native solver state.
SciPy and pymoo replay completed proposals using recorded results, avoiding
repeat cross-validation. Earlier progress-only snapshots remain readable.
Third-party plugins can implement continuation through the existing protocol.
See the [tutorial](./tutorials/optimizer-backends),
[backend API](./api/optimizer-backends) and [benchmarks](./benchmarks/optimizer-catalog).

The CI matrix now includes CPython 3.15 for both search estimators, plotting,
and MLflow integration. On 3.15, pip requires versions of scikit-learn, NumPy,
pandas, and SciPy with upstream wheels for that interpreter. See the
[installation requirements](./guide/installation#requirements).

## 0.15.0

### Spending and measuring the search budget

Both estimators record cumulative candidate CV evaluations per generation
in `history["cross_validate_calls"]`, including final-generation local
refinement. Each evaluation may train several folds. For deterministic
searches with `error_score="raise"`, `final_selection="reuse_folds"` reuses
current-fit scores for matching ordered train/test splits. Inspect
`final_selection_results_["candidates"]` for each finalist's `reused_folds`
when calculating fresh fold fits. See the [finalist budget example](./guide/advanced-optimizer-control).

In mixed hyperparameter grids, mutation, local refinement and the mandatory
differential-evolution donor coordinate now target variable dimensions.
Fixed integers retain their exact values, including beyond signed 64-bit
range; integer repair and refinement preserve adjacent large values.
Variable integer sampling uses NumPy directly. Equal bounds on a log-uniform
continuous dimension now produce one consistent value for initialization
and warm starts. Smart categorical initialization spreads fractional prior
allocations across seeds and samples equally weighted eligible categories
uniformly, respecting zero weights. See the [search-space reference](./api/space).

For wide feature spaces, smart initialization samples the smaller of the
selected and excluded column sets, and reuses initial masks to pad a cached
population once every possible mask is present. Diversity is computed one
row at a time; distinct masks and finalist identities use packed bits.
Feature search also reduces copying, validation and repeated scans of native
masks. Both searches skip cache keys when caching is disabled and spend less
time assembling CV results. Timings depend on the estimator and the cost of
fitting each fold. See the [benchmarks](./benchmarks/).

### Correctness and reproducibility

- `GAFeatureSelectionCV` accepts COO sparse matrices for supervised search and
  target-free outlier detection.
- `eaSimple` keeps the configured population size when duplicate initial
  candidates allow the elite archive to grow. `ConsecutiveStopping` recognizes
  improving scores in a minimizing search.
- `ModelCheckpoint` writes one snapshot per generation and preserves the
  previous readable file if serialization fails. Seeded resumes restore the
  Python and NumPy proposal streams and archived elites. Smart numeric
  initialization draws new strata on resume, and updated initialization can
  change which candidates an older seed produces. See [reproducibility](./guide/reproducibility)
  and [checkpointing](./recipes/advanced/checkpointing).

### Monitoring and upgrade notes

Ranking, candidate-score and fold plots respect optimization direction, omit
non-finite means and keep candidates with identical labels distinct. Horizontal
rankings put the best candidate first. Convergence, diversity and event plots
use the recorded generation numbers, including gaps. See the [plots API](./api/plots).

TensorFlow and TensorBoard are no longer installed by any optional extra.
`sklearn_genetic.plots.LivePlot` shows generation fitness during fitting and can
update a PNG in headless runs; `plot_generation_metrics` draws from an in-progress
logbook. The legacy `TensorBoard` callback remains importable and loads
TensorFlow only when used, if users install it separately.

Both search classes now rank candidates with non-finite cross-validation scores
last during evolution and final selection, including when only one fold fails.
The original fold scores remain visible in `cv_results_`. Fitness sharing and
resumed checkpoints preserve valid candidate ordering in maximization and
minimization searches.

### Documentation and other contributions since 0.14.0

The benchmark guide now explains how to compare held-out quality at matched
evaluation budgets and how to count fresh finalist fits. New experiments
cover sparse signals, feature interactions, filter proposals, exhaustive and
forward selection, checkpoint resumes, memory use and finalist pruning.
Their results describe measured workloads; the experimental selectors and
pruning policies are benchmark code. Documentation updates also cover stable
canonical URLs, search descriptions and post-deployment IndexNow submission.

Community contributions in this release include the following changes.

- Both fitted estimators provide `cv_results_dataframe()`. It returns a
  rank-sorted pandas DataFrame, preserves tie order and includes the selected
  mask in feature-search candidate parameters. [PR #393](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/pull/393)
- Updating `criteria` with `set_params` refreshes the optimization direction
  on the next fit. Dictionary-valued categorical choices are supported across
  candidate comparison and caching. [PR #391](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/pull/391)
  and [PR #388](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/pull/388).
- Community tutorials cover search spaces, callbacks and hyperparameter
  search. Documentation distinguishes CV and holdout MAE, corrects warm-start
  guidance and troubleshooting links, and fixes example-generation commands.
  Contributor guidance includes a focused-test quickstart. The documentation
  build updates Vite, Vue, its server renderer and source-map-js. The previous
  release's frozen pages and conda recipe were refreshed after publication.

## 0.14.0

The documentation sitemap lists released pages, `robots.txt` advertises it, and the homepage links to the current stable version. The homepage removes redundant sections and broken routes; the method guide states search trade-offs without universal performance claims.

This release improves both `GASearchCV` and `GAFeatureSelectionCV` under short
training budgets. Evolution can use smaller training folds with
[`subsample_cv`](./guide/advanced-optimizer-control) and select finalists on the
original folds. Feature selection starts timed smart searches with its largest
candidate mask, avoiding a weak one-feature result when little time remains.
Finite cached spaces stop after full coverage, and `TimerStopping` checks the
deadline between candidate batches. These are workload-dependent gains: reduced
training can change candidate rankings, and final validation and refitting add
time beyond the requested search budget.
`GASearchCV` also now honors its documented `return_train_score=False` default:
it skips train-fold scoring unless explicitly requested. A paired four-family
benchmark found identical CV winners; cheap tree, KNN and ElasticNet searches
finished 1.23–1.84× sooner, while random-forest timing did not improve.

The optional `eaDifferentialEvolution` algorithm and chained local refinement
offer additional evolutionary strategies. Regression forest `fast` presets now
use only `squared_error`; choose `balanced` or `wide` if the more robust
`absolute_error` criterion matters. Feature masks are repaired to respect
`max_features` and include at least one column. See the
[configuration](./api/config), [algorithms](./api/algorithms), and
[presets](./api/presets) references for their use and limits.

On a reused `GASearchCV`, changes to `param_grid` and warm starts through
`set_params` now apply to the next fit instead of leaving the original search
space or seed configuration active.
`GAFeatureSelectionCV.score()` now reports the configured scoring metric on
selected features, including the chosen `refit` metric in multi-metric searches.
Unsupervised feature selection with an outlier detector now accepts a pandas
DataFrame without a target, preserving its column names in
`get_feature_names_out()`. Unsupervised `GASearchCV` also accepts list input.

Benchmarks include Optuna, FLAML and AutoGluon, with reproducible settings in
[`benchmarks/PERFORMANCE_V2.md`](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/blob/master/benchmarks/PERFORMANCE_V2.md).
Several workloads improve by more than four times, while others regress in
quality or time; these results do not establish a general 4× gain or superiority
over every AutoML system.
The HPO timing comparisons in that report preceding the train-fold scoring fix
were measured with its former effective setting. They should not be read as
timings of the corrected default; the paired correction benchmark appears there.
Across six held-out splits per dataset in a five-fold SVC comparison, one-fold
evolution with eight full-CV finalists made `GASearchCV` 4.09–4.81× faster than
its full-fold search. Mean accuracy increased slightly on breast cancer and
digits, but fell by 0.00583 on synthetic data. Feature selection was 3.48–3.92×
faster and lost mean accuracy on all three datasets. Validating 24 finalists
instead of eight did not consistently recover accuracy. Optuna TPE remained
faster under matching fold policies in the earlier three-split comparison.
In a separate equal-budget, eight-split feature-mask control, the GA exceeded
random mask sampling by 0.0052, 0.0044 and 0.0263 mean held-out accuracy on
breast cancer, digits and synthetic data, respectively, at similar fitting time.
The five reserved validation splits showed a smaller 0.00044 gain on digits.
Another 24-fit trajectory check found that feature evolution improved its best
CV score in 23 runs; mean held-out accuracy rose by 0.0153 on digits and 0.0750
on synthetic data, but fell by 0.00175 on breast cancer. Search progress on CV
does not guarantee better unseen-data accuracy.
A separate 24-fit `GASearchCV` trajectory check found CV improvement in 23 runs,
with mean held-out gains of 0.00175 on breast cancer and 0.00194 on digits,
but a loss of 0.00125 on synthetic data. Evolutionary progress therefore
remains workload-dependent for both public search methods.
At the same 72-proposal budget, an additional 24-pair SVC control found that
`RandomizedSearchCV` matched or exceeded `GASearchCV` mean held-out accuracy on
all three datasets. The GA's mean deficit was 0.00175 on breast cancer,
0.00056 on digits and 0.00750 on synthetic data. This remains an open HPO
quality target for future work; the feature-mask random control above gave the
opposite result for feature selection.
A broader equal-budget feature-mask control also favored the GA on three
classifier/model families, but random masks did better on Diabetes/Ridge
regression despite the GA's higher mean CV score. These results reinforce the
need to validate both methods on the user's own model and data.
On four additional imbalanced, sparse, linear-regression and nonlinear-regression
tasks, the GA won two mean held-out scores and lost two against equal-budget
random masks. The defaults were not retuned to the earlier datasets.
An additional four-family HPO transfer check against `RandomizedSearchCV`
found three GA mean held-out wins and one loss. After the train-fold scoring
fix, the GA/random time ratio was .81× for Digits/KNN, .93× for synthetic forest,
1.05× for Diabetes/ElasticNet and 1.44× for Wine/tree. All 40 per-run quality
results and chosen parameters matched the pre-fix benchmark exactly.
These controls are documented with per-split results and reproduction scripts
in the benchmark report.
A further corrected-default comparison with Optuna TPE on three new splits of
each family tied all Wine/tree and Digits/KNN holdouts, lost the mean
Diabetes/ElasticNet negative MSE by 3.05 points, and gained .00667 mean
synthetic-forest accuracy. GA/Optuna time ratios ranged from .68× to 1.13×;
the small sample does not establish a universal winner.

The repository [changelog](https://github.com/rodrigo-arenas/Sklearn-genetic-opt/blob/master/CHANGELOG.md)
lists the remaining changes in this upcoming release.

---

## 0.13.4

### Bug Fixes and Error Messages

- **Checkpoint resume dropped prior-run history (#299)**: resuming from a `ModelCheckpoint` reset `logbook`/`cv_results_`/`history` to only the newly-run generations and zeroed `fit_stats_` counters, because `_register()` unconditionally rebuilt `self.logbook` after it was restored, and the checkpoint was saving the wrong (per-generation summary) logbook object under the restored key in the first place. `ModelCheckpoint` now also persists the real per-candidate logbook and `fit_stats_`, and the restore path re-applies them after `_register()`, so resumed runs accumulate history and counters instead of losing them.

## 0.13.3

### New Features and Behavior

- **Search-space conversion helper**: `from_sklearn_space` converts common `RandomizedSearchCV`-style spaces into native `Integer`, `Continuous`, and `Categorical` dimensions. It supports list-like categorical choices plus `scipy.stats.randint`, `uniform`, `loguniform`, and `reciprocal` frozen distributions.
- **Estimator presets**: new starter spaces for `RandomForestClassifier`, `RandomForestRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `LogisticRegression`, `SVC`, `XGBClassifier`, and `XGBRegressor`. Presets support `profile="fast"`, `"balanced"`, or `"wide"` and a `prefix` argument for sklearn pipelines.
- **Benchmark cache toggle**: `benchmarks/benchmark_fit.py` now exposes `--use-cache` / `--no-use-cache`, and threads the setting through both `GASearchCV` and `GAFeatureSelectionCV` benchmark builders. This makes it possible to measure the real impact of the fitness cache on repeated candidate evaluation.
- **Safer constructor validation**: `error_score` is now validated during estimator construction, so invalid values fail earlier with a clearer message.
- **More robust ranking utilities**: internal score ranking now handles `NaN` values consistently when ranking candidates.

### Bug Fixes and Error Messages

- **ModelCheckpoint cleanup**: removed a duplicate `param_grid` entry from `ModelCheckpoint` estimator state and added regression coverage for the core checkpoint keys.
- **Clearer checkpoint output**: `ModelCheckpoint` now reports successful saves with the clearer message `Checkpoint saved to ...`.
- **Better plotting errors**:
  - candidate plots now validate invalid `top_k` values before plotting
  - metric-column errors now list available metric names
  - `plot_history` errors now show available fields
  - plotting helpers now raise more actionable errors when called before fitting
- **Search-space validation improvements**:
  - `warm_start_configs` validation now reports clearer errors
  - feature-name count mismatch errors include the expected and received counts
  - preset `prefix` now validates its type
  - unsupported scipy distributions in `from_sklearn_space` now suggest list or `Categorical` alternatives
- **Optional dependency errors**: missing MLflow now raises a clearer error explaining how to install the optional extra.
- **Adapter validation**: scheduler adapter errors now include the received type.
- **Type annotations**: completed type annotations for the search-space parameter classes and fixed the `Categorical.random_state` annotation.

### Documentation

- **Clean canonical URLs**: docs canonical and Open Graph URLs now use clean VitePress-style URLs instead of raw `.html` targets.
- **Preset pipeline guidance**: added a guide section showing how to use preset search spaces with sklearn `Pipeline` objects via the preset `prefix` argument.
- **Community articles**:
  - added a Community Articles page for external posts, videos, tutorials, and articles
  - updated README and contributor-facing docs to point to the current community articles source file
  - added the first community article entry comparing `GASearchCV` and `RandomizedSearchCV`
- **Contributor guidance**: docs now remind contributors to check issue and PR status before starting work to avoid duplicated effort.
- Added [Estimator Presets](./api/presets) and expanded [Search Space](./api/space) with conversion examples and rules.
- **README improvements**:
  - added citation guidance
  - added a gentle GitHub star prompt and stars badge
  - updated community article contribution links
- **Docs navigation cleanup**: replaced the generic Links dropdown with direct navbar icons for GitHub, Star, Fork, Issues, Discussions, and PyPI; also removed the legacy Read the Docs link now that the RTD page is no longer available.
- **TimerStopping example**: callbacks docs now include a runnable `TimerStopping` example.
- **Troubleshooting expansion**: added error-reference and `parallel_backend` decision tables, plus refreshed stale `parallel_backend` examples.

### Tests and Maintenance

- Added direct tests for `_as_list` and extra edge cases including NumPy arrays, sets, empty strings, and falsy scalar values.
- Added `_candidate_label` tests covering hidden-parameter counts, `label_params`, truncation, and compact float formatting.
- Added `Categorical.random_state` determinism coverage and priors sampling validation.
- Added an internal Markdown link checker for versioned docs pages.
- Added `CITATION.cff` for GitHub citation support.

---

## 0.13.2

Documentation release. No changes to the Python package.

### New Documentation

**New Guides**

- **[How Hyperparameter Optimization Works](./guide/how-hyperparameter-optimization-works)** — complete conceptual guide comparing grid search, random search, Bayesian optimization, and genetic algorithms with worked Python examples and a method-selection flowchart.
- **[Common Hyperparameter Tuning Mistakes](./guide/common-mistakes)** — ten common pitfalls (data leakage, class imbalance, bad search spaces, missing seeds, premature stopping, and more) with diagnosis and fixes.
- **[Choosing the Right Search Space](./guide/choosing-search-spaces)** — when to use `Integer`, `Continuous`, `Categorical`; when to use log-uniform; per-estimator recommended parameter ranges.
- **[Feature Selection Methods Compared](./guide/feature-selection-guide)** — side-by-side comparison of filter, embedded, and wrapper methods with guidance on which to use and when `GAFeatureSelectionCV` is the right choice.

**New Tutorials**

- **[Random Forest Hyperparameter Tuning](./tutorials/tune-random-forest)** — 7-parameter joint search, which parameters matter most, classification and regression variants, baseline comparison.
- **[Gradient Boosting Hyperparameter Tuning](./tutorials/tune-gradient-boosting)** — `HistGradientBoostingClassifier` vs classic `GradientBoostingClassifier`, `max_leaf_nodes` vs `max_depth`, speed comparison.
- **[Logistic Regression Hyperparameter Tuning](./tutorials/tune-logistic-regression)** — solver/penalty compatibility table, multi-penalty search with SAGA, mandatory scaling in a Pipeline.
- **[SVM Hyperparameter Tuning (C, kernel, gamma)](./tutorials/tune-svm)** — C–gamma interaction visualization, mandatory `Pipeline` + `StandardScaler`, RBF vs linear kernel, O(n²) scaling note.

**New Comparisons Section**

- **[Comparisons overview](./comparisons/)** — new section hub for tool comparisons.
- **[Grid Search vs Random Search vs Bayesian vs Genetic Algorithms](./comparisons/grid-search-vs-genetic-algorithms)** — honest equal-budget benchmark across all four methods with code and result tables.
- **[Optuna vs sklearn-genetic-opt](./comparisons/optuna-vs-sklearn-genetic-opt)** — head-to-head on tabular benchmarks using the Bayesmark experimental design; honest about where each approach wins.

**New Recipes Section**

A new [Recipes](./recipes/) section provides 30 copy-paste ready solutions (5–10 min each) organized into seven categories:

- **[Classification](./recipes/classification/)** (8 recipes) — `RandomForestClassifier`, `LogisticRegression`, `SVC`, `XGBClassifier`, `LGBMClassifier`, `CatBoostClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier`.
- **[Regression](./recipes/regression/)** (5 recipes) — `RandomForestRegressor`, `XGBRegressor`, `LGBMRegressor`, `CatBoostRegressor`, `ElasticNet`.
- **[Feature Selection](./recipes/feature-selection/)** (4 recipes) — high-dimensional datasets, two-stage select-then-tune, custom feature-count penalty scorer, leakage-free CV selection.
- **[Pipelines](./recipes/pipelines/)** (4 recipes) — preprocessing + estimator pipeline, `ColumnTransformer` with mixed types, imputer strategy as a hyperparameter, polynomial features degree.
- **[Scoring Metrics](./recipes/metrics/)** (5 recipes) — F1 (binary), ROC-AUC, balanced accuracy, MAE, RMSE.
- **[Integrations](./recipes/integrations/)** (3 recipes) — MLflow child-run logging, Joblib parallelism modes, Jupyter notebook setup.
- **[Advanced](./recipes/advanced/)** (5 recipes) — warm-start with known-good configs, `ConsecutiveStopping` setup, `TimerStopping` for wall-clock budgets, checkpointing and resume, custom scoring functions.

### Documentation Improvements

- **SEO titles and descriptions** — titles on 15+ existing pages rewritten to answer the search query directly (e.g. "LightGBM Hyperparameter Tuning with Genetic Algorithms" instead of "Tuning LightGBM").
- **Cross-linking** — "See Also" sections added to all tutorial and guide pages linking to related tutorials, recipes, and comparison pages.
- **Difficulty and reading-time metadata** — all tutorial pages now show difficulty level (Beginner / Intermediate / Advanced) and an estimated reading time.
- **Tutorials index** — updated with difficulty column, recommended reading order, and links to all new tutorials.
- **Sidebar** — Comparisons and Recipes sections added to the `latest` sidebar as collapsible trees. The `0.13` stable sidebar is unchanged.
- **README** — complete rewrite of `README.rst` as a high-converting GitHub landing page with value proposition, when-to-use / when-not-to-use guidance, a six-tool comparison table, condensed Quick Start, visual demo section, common use cases, and learning paths.
- **Canonical URLs and Open Graph tags** — `transformPageData` in `config.ts` now injects `<link rel="canonical">`, `og:title`, `og:description`, `og:url`, `og:image`, and `twitter:*` tags on every page.

---

## 0.13.1

### New Features

- **`random_state` parameter**: `GASearchCV` and `GAFeatureSelectionCV` now accept a `random_state` argument that seeds the entire search at `fit` time — population initialisation (including Latin hypercube sampling), mutation, crossover, and random immigrants. Runs are fully reproducible without manually seeding the global `random` / `numpy` RNGs. Pass `random_state=None` (default) to keep the previous non-deterministic behaviour.

- **Expanded plotting API**: eleven new functions in `sklearn_genetic.plots` — `plot_parameter_evolution`, `plot_search_decisions`, `plot_candidate_scores`, `plot_feature_selection`, `plot_convergence`, `plot_diversity`, `plot_optimizer_events`, `plot_score_landscape`, `plot_cv_scores`, `plot_candidate_rankings`, and `plot_search_overview`. See the [Plotting Gallery](./examples/plotting-gallery) for examples.

- **Benchmarks page**: new Benchmarks section in the docs with Bayesmark-style comparisons of `GASearchCV` against Optuna and random search on tabular regression/classification tasks and CASH (combined algorithm selection and hyperparameter optimisation) scenarios.

### Bug Fixes

- Fixed Latin hypercube sampler reproducibility: the `smart` initialiser now seeds `qmc.LatinHypercube` from the global RNG so numeric-parameter searches are reproducible when `random_state` is set.

---

## 0.13.0

### Breaking Changes

- `crossover_probability` default changed from `0.2` → `0.8`; `mutation_probability` default changed from `0.8` → `0.1` for both `GASearchCV` and `GAFeatureSelectionCV`.

- `diversity_control` now defaults to `True` and `diversity_threshold` now defaults to `0.25`. Previously `diversity_control` defaulted to `False` and `diversity_threshold` defaulted to `0.1`. Set `diversity_control=False` to restore the previous behavior.

- The fitness function for `GASearchCV` is now **single-objective** (CV score only). Previously a `novelty_score` based on Hamming distance was included as a second objective. This caused Pareto-dominance comparisons to favor diverse-but-lower-scoring candidates over better candidates, reducing search quality. Fitness sharing and diversity control already maintain population diversity without corrupting the primary fitness signal. `GAFeatureSelectionCV` retains its two-objective fitness (CV score + feature count) unchanged.

### New Features

- **Parallel candidate evaluation**: candidates within a generation are de-duplicated and unique candidates are evaluated in parallel via `n_jobs`. Added `parallel_backend` (`"auto"`, `"population"`, `"cv"`) to control the parallelism strategy.

- **`fit_stats_`**: new attribute with evaluation counters — `evaluated_candidates`, `unique_candidates`, `cross_validate_calls`, `cache_hits`, `duplicate_candidates`, `skipped_invalid_candidates`, `random_immigrants`, `local_refinement_candidates`.

- **Optimizer telemetry in `history`**: new per-generation fields — `genotype_diversity`, `unique_individual_ratio`, `fitness_best`, `stagnation_generations`, `diversity_control_triggered`, and others.

- **Smart initialization**: `PopulationConfig(initializer="smart")` uses Latin hypercube sampling for numeric parameters, estimator defaults, warm-start seeds, and stratified categorical values. Set `initializer="random"` to use the previous behavior.

- **Grouped config objects**: `EvolutionConfig`, `PopulationConfig`, `RuntimeConfig`, and `OptimizationConfig` provide a cleaner API for advanced settings. The previous flat keyword parameters remain supported for backward compatibility.

- **Local search**: `OptimizationConfig(local_search=True)` runs a short neighborhood search around hall-of-fame candidates after the genetic search.

- **Fitness sharing**: `OptimizationConfig(fitness_sharing=True)` reduces the fitness of individuals in crowded niches to promote niche exploration.

- **Adaptive tournament selection**: `adaptive_selection=True` adjusts selection pressure based on population diversity and stagnation.

- **Final selection**: `final_selection=True` re-evaluates the top-K candidates after the GA and selects the best before refitting.

- **Uniform crossover**: `GASearchCV` now uses `cxUniform` (50% per-gene swap probability) instead of two-point crossover for mixed-type hyperparameter spaces.

- **Compact verbose log**: the generation log now shows `div`, `unique`, `stag`, and `events` columns.

- **Expanded plots**: `plot_fitness_evolution` supports multiple metrics and smoothing; `plot_history` can visualize arbitrary telemetry fields; `plot_search_space` adds pair-plot mode and correlation heatmap.

### Bug Fixes

- Fixed fitted estimator persistence by excluding volatile DEAP runtime objects from the saved state.
- Fixed type preservation for hyperparameter candidates across all population operations.
- Fixed smart feature-selection initialization to respect `max_features` and always select at least one feature.
- Fixed convergence telemetry so local refinement updates the final generation history row.

---

## 0.12.0

- Added compatibility for outlier detection algorithms.

## 0.11.1

- Fixed `AttributeError: 'GASearchCV' object has no attribute 'creator'`.

## 0.11.0

- Added `use_cache` parameter (default `True`) to skip re-evaluating already-seen configurations.
- Added `warm_start_configs` to `GASearchCV`.
- Introduced novelty search strategy to `GASearchCV` (later revised in 0.13.0).

## 0.10.0

- `GAFeatureSelectionCV` now mimics the scikit-learn FeatureSelection API.
- Improved candidate generation when `max_features` is set.
- Dropped Python 3.7 support; added Python 3.10+ support.

## 0.9.0

- Introduced adaptive schedulers: `ConstantAdapter`, `ExponentialAdapter`, `InverseAdapter`, `PotentialAdapter`.
- Added `random_state` parameter to `Continuous`, `Categorical`, and `Integer`.

## 0.8.0

- Added `max_features` to `GAFeatureSelectionCV`.
- Added multi-metric evaluation support.
- Training now gracefully handles `KeyboardInterrupt`, `SystemExit`, `StopIteration`.

## 0.7.0

- Added `GAFeatureSelectionCV` for wrapper-based feature selection.

## 0.6.0

- Added `ProgressBar`, `TensorBoard`, `TimerStopping` callbacks.
- Added `on_start` / `on_end` lifecycle hooks to `BaseCallback`.
- Seaborn and MLflow are now optional extras.

## 0.5.0

- Built-in MLflow integration via `MLflowConfig`.
- Added `LogbookSaver` callback.

## 0.4.0

- Added `ConsecutiveStopping`, `ThresholdStopping`, `DeltaThreshold` callbacks.
- Added `plot_search_space` function.
- Sphinx documentation on Read the Docs.

## 0.1–0.3

- Initial release of `GASearchCV`.
- Added `param_grid`, `plot_fitness_evolution`, DEAP integration.
- Added `Space`, `Integer`, `Continuous`, `Categorical` classes.
