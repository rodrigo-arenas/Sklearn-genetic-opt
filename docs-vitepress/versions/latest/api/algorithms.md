---
title: Algorithms
description: Evolutionary algorithms, alternative optimizer adapters and the extension protocol for both search estimators.
---

:::warning Development version
You are reading the **latest (dev)** docs. For the stable version, see [stable](/stable/).
:::

# Algorithms

Use the [backend API](./optimizer-backends) to select an engine, or follow the [tutorial](../tutorials/optimizer-backends) to switch engines between fits.

With the default `optimizer_backend="deap"`, the `sklearn_genetic.algorithms` module provides the DEAP-based evolutionary algorithm implementations used internally by `GASearchCV` and `GAFeatureSelectionCV`.

These are low-level functions — you typically do not call them directly. They are exposed for advanced users who want to inspect or extend the evolutionary logic.

```python
from sklearn_genetic.algorithms import eaMuPlusLambda, eaMuCommaLambda, eaSimple, eaDifferentialEvolution
```

## eaMuPlusLambda

The (μ + λ) evolutionary strategy. The next generation is selected from the union of parents and offspring. This is the default algorithm used by `GASearchCV`.

- **Pros:** Parents compete with offspring; with `elitism=True`, archived best candidates retain survivor slots.
- **Cons:** Can converge prematurely if the initial population is too small.

## eaMuCommaLambda

The (μ, λ) evolutionary strategy. The next generation is selected from offspring only. Parents do not survive directly.

- **Pros:** Better exploration — avoids stagnation around a local optimum.
- **Cons:** Without `elitism=True`, offspring-only survival can lose the best individual between generations.

## eaSimple

A generational genetic algorithm with a fixed population size. With
`elitism=True`, each distinct archived elite occupies one population slot, up
to `keep_top_k` and the size of the population. The remaining slots are available
for offspring. For example, a population of six with four archived elites has
room for two offspring. Choose `keep_top_k` below `population_size` to leave
room for variation once the archive fills. With `elitism=False`, every slot is
available for offspring.

## eaDifferentialEvolution

An optional differential-evolution strategy that generates one trial per
parent and retains the better candidate. It requires a population of at least
four. Both search classes accept `algorithm="eaDifferentialEvolution"`.
Numeric dimensions use their declared linear or log domain; categorical
choices and feature masks stay within their valid domains. It is an
alternative to benchmark for your task, not a generally faster or more
accurate replacement for the default algorithm.

## Interrupt a DEAP search

After the initial population is evaluated, pressing Ctrl+C during the DEAP
evolution loop stops further candidate generations and skips local refinement.
Both estimators use the candidate results recorded so far. Configured finalist
validation and refit still run. A [checkpoint](../recipes/advanced/checkpointing)
retains its most recently saved generation.

## SciPy backend

Install the [`scipy` extra](../guide/installation#optimization-backends) for SciPy 1.15+. The base installation already includes SciPy through scikit-learn.
Both estimators use DEAP by default. Select SciPy when a bounded, single-objective
differential evolution search fits your problem.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn_genetic import GASearchCV, GAFeatureSelectionCV
from sklearn_genetic.space import Integer, Categorical

X, y = load_iris(return_X_y=True)
options = dict(optimizer_backend="scipy", cv=3, population_size=8,
               generations=4, random_state=7, verbose=False)
tree = DecisionTreeClassifier(random_state=7)
search = GASearchCV(tree, param_grid={"max_depth": Integer(1, 8),
                    "criterion": Categorical(["gini", "entropy"])}, **options).fit(X, y)
selector = GAFeatureSelectionCV(tree, max_features=2, **options).fit(X, y)
print(search.best_params_, selector.get_support())
```

- SciPy proposes one trial per target using deferred `best1bin`, its default
  dithering scale (0.5–1.0) and the numeric `crossover_probability`. Start with at
  least five individuals. The maximum is `population_size * (generations + 1)`
  proposals. Equal population energies can stop the solver early. Polishing is off.
  Cache hits avoid CV. Final selection and refit can add work after optimization.
- The existing random/smart initializer and warm starts provide the first population.
  Continuous values and integers use linear or logarithmic coordinates. Variable
  uniform integer bounds must fit int64 and span less than `2**52`.
  [Log-uniform integers](./space#integer) use a separate precision limit.
  Fixed integers remain exact. Unweighted
  categories use equal-width bins in the supplied order, so reordering choices can
  change the trajectory. Weighted categories require DEAP.
- Feature coordinates at or above 0.5 select columns. Overflow keeps the largest
  coordinates, with ties resolved in column order. An empty mask selects the largest
  coordinate. SciPy compares scalar scores; the archive breaks score ties in favor
  of smaller masks. CV receives the decoded mask in every case.
- SciPy compares losses in double precision. Finite losses outside its range
  use the nearest finite boundary, and distinct extended-precision values can
  tie in the solver. The candidate archive, CV results, and finalist selection
  retain the original scores. See the
  [extended-precision example](../tutorials/optimizer-backends#use-extended-precision-scores-with-scipy).
- `parallel_backend` still selects fold or population evaluation. Both engines
  use the same scoring, cache, finalist selection, candidate records, plots and
  refit. Generation summaries describe survivors; the archive includes discarded
  trials. Seed the estimator, search and any shuffled splitter for repeatability
  within the same software environment.
- The legacy `algorithm`, mutation, tournament, elitism and optimization controls
  retain their constructor defaults when selecting SciPy. Changing these DEAP-only
  settings raises an error. Diversity control is inactive for SciPy under either
  Boolean setting. Final selection and fixed crossover are supported.
- LivePlot, progress loggers and stopping callbacks run at the same generation
  boundaries as external plugins. To resume from a checkpoint, SciPy rebuilds
  its solver by verifying proposals against saved evaluations. Completed
  generations reuse their recorded results without running CV again. See [callbacks and checkpoints](#callbacks-and-checkpoints).

### Continue through equal population losses

Use `scipy_optimizer(stop_on_convergence=False)` when you want SciPy to
keep proposing candidates after all its population losses become equal.
The optimizer still stops at the generation limit, complete cached coverage
when supported, or a stopping callback. `CVBudgetStopping` sets a maximum on
fresh evaluations. With caching enabled, repeated proposals can leave part
of that cap unused.

For extreme score magnitudes, the convergence check compares the original
finite losses directly. Distinct tiny losses can keep the search running,
and equal huge losses can stop it when convergence stopping is enabled.
Checkpoint replay verifies all saved generations before checking convergence.

```python
from sklearn_genetic.backends import scipy_optimizer
from sklearn_genetic.callbacks import CVBudgetStopping
from sklearn_genetic.space import Continuous

search.set_params(
    optimizer_backend=scipy_optimizer(stop_on_convergence=False),
    generations=8,
    param_grid={**search.param_grid, "ccp_alpha": Continuous(0.0, 0.05)},
)
search.fit(X, y, callbacks=CVBudgetStopping(40))
print(search.fit_counts_["search_cv_calls"])
```

This option applies to both search estimators. Its default value is `True`.
Continuing may use more CV calls and elapsed time. Use the same backend
configuration when resuming a checkpoint, and compare held-out scores at
matched budgets when evaluating either setting.

SciPy was selected because scikit-learn already installs it and its recent releases
publish Linux, macOS and Windows wheels for all four supported Python minors.
The public vectorized objective lets the estimator keep ownership of CV and
parallelism. See the [SciPy solver documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html).

## See Also

- [DEAP documentation](https://deap.readthedocs.io/en/master/api/algo.html) — upstream algorithm documentation
- [Advanced Optimizer Control](../guide/advanced-optimizer-control) — configure algorithm behavior via `EvolutionConfig`

## Diversity telemetry

`history["genotype_diversity"]` is the mean probability that two distinct population
members have different values at a gene. Identical populations score zero;
populations with distinct values at every gene score one. Balanced binary genes
score approximately 0.5 even in large populations. `unique_individual_ratio`
continues to describe the fraction of distinct complete candidates.

This corrects the older distinct-allele normalization that made large feature
populations appear collapsed. Custom diversity thresholds may need recalibration.

For wide feature masks stored as plain integer lists or tuples, the diversity
calculation converts each mask to a temporary byte buffer. It uses the
same buffer to count disagreements and pack the mask for distinct-candidate
counting.

Local integer refinement now samples directly from the bounded neighborhood,
excluding the parent's value when alternatives exist, with constant memory.

## Elites and progress

With `elitism=True`, the mu/lambda algorithms reserve up to `keep_top_k` survivor
slots for copies of the best archived candidates. With `elitism=False`, all
survivors are selected from the algorithm's candidate pool. In both cases,
`fitness_best` tracks the best evaluated candidate in the hall of fame, while
`fitness_min`, `fitness_max` and `fitness` describe the current population.

## Optimizer plugins

Pass a function as `optimizer_backend` to try a search strategy with either
estimator. This example evaluates the supplied population, then proposes new
candidates by recombining coordinates. For feature selection it repeats valid
initial masks, preserving the feature-count limit.

```python
from random import Random

from sklearn.tree import DecisionTreeClassifier
from sklearn_genetic import GASearchCV
from sklearn_genetic.space import Integer


def recombine(problem, evaluate, report):
    rng = Random(problem.seed)
    parents = problem.initial_population
    for generation in range(problem.generations + 1):
        if generation == 0:
            candidates = parents
        elif problem.task == "parameters":
            candidates = [
                [rng.choice(parents)[i] for i in range(len(parents[0]))]
                for _ in parents
            ]
        else:
            candidates = [rng.choice(parents) for _ in parents]
        scored = evaluate(candidates)
        report([handle for loss, handle in scored])
        ranked = sorted(zip(candidates, scored), key=lambda item: item[1][0])
        parents = [row for row, _ in ranked[: max(1, len(ranked) // 2)]]


search = GASearchCV(
    DecisionTreeClassifier(random_state=7), cv=3,
    param_grid={"max_depth": Integer(1, 10), "min_samples_leaf": Integer(1, 5)},
    optimizer_backend=recombine, population_size=8, generations=2, random_state=7,
)
```

The public signature is `optimize(problem, evaluate, report) -> None`.
`sklearn_genetic.backends.Optimizer` describes the callable type.
`OptimizationProblem` supplies the task, initial rows, parameter names and
dimensions in coordinate order, feature limit, generation limit, fixed crossover
probability and a per-fit seed. Treat dimensions and category values as read-only.
Use the initial rows to honor warm starts. Check any solver-specific restrictions
before calling `evaluate`.

- Pass a nonempty batch of valid decoded rows to `evaluate`. It returns ordered
  `(loss, handle)` pairs. Minimize the scalar loss for either scoring direction.
  Feature masks must be binary, nonempty and respect `max_features`.
  The standard feature selector can evaluate masks of Python integers `0` and
  `1` directly after validation. Adapters that revisit a mask can submit the
  same integer tuple object again. The runtime reuses the immutable tuple and
  validates it once per batch. Boolean and NumPy integer masks are also
  accepted and normalized before evaluation.
  The bundled pymoo adapter uses integer tuples to pass repaired masks to
  `evaluate` while retaining Boolean arrays in the solver population.
- Pass surviving handles to `report` after initialization and once per generation.
  Report between one and `population_size` survivors. A handle identifies one evaluation and may survive several generations. Keep it
  opaque. The estimator records the best candidates across all evaluated proposals.
- Stop early if appropriate. The upper limits are `problem.max_evaluations`
  proposals (including cache hits) and `problem.generations + 1` reports.
  The last evaluation must be followed by a report. Use these callbacks
  synchronously within the call. The estimator owns CV parallelism and caching.
- Predictions, refit, fitted history, post-fit plots and candidate results share
  the estimator's normal API. DEAP remains an installation dependency for the
  default engine. Plugin fits do not import it. Explicit access to the historical
  `logbook` or feature `hof` materializes the corresponding DEAP object.
  LivePlot and stopping callbacks use the shared runtime. Custom callbacks that
  access DEAP operators or the toolbox still require the DEAP engine.

To distribute this function independently, put it in a Python package and add
the following entry point to that package's `pyproject.toml`:

```toml
[project.entry-points."sklearn_genetic.optimizers"]
recombine = "my_optimizer:recombine"
```

After installation, select `optimizer_backend="recombine"` in either estimator.
Only the selected plugin is loaded. Built-in names `deap` and `scipy` are reserved. This distribution also registers `nevergrad`, `cmaes` and `pymoo`. A duplicate registered name raises an error.
Use a unique name and declare solver dependencies in the plugin package. For
serialization, use its registered name or an importable module-level callable.
See the [PyPA plugin guide](https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/).

### Callbacks and checkpoints

For either estimator, pass callbacks to `fit`. This example displays the best
observed fitness, stops on a plateau and saves progress at each reported boundary:

```python
from sklearn_genetic.callbacks import DeltaThreshold, ModelCheckpoint
from sklearn_genetic.plots import LivePlot

checkpoint = ModelCheckpoint("search-progress.pkl")  # Use a fresh path for a new search.
search.fit(X, y, callbacks=[
    LivePlot(metrics=("fitness_best_observed",)),
    DeltaThreshold(threshold=0.001, generations=3),
    checkpoint,
])
progress = checkpoint.load()
print(len(progress["candidate_records"]), progress["resumable"])
```

The example uses any of the four alternative catalog engines or a plugin. DEAP keeps its historical checkpoint format.
On the shared runtime, a custom callback receives the estimator at `on_start`,
the generation row and accumulated rows at `on_step`, and the rows at `on_end`.
The log supports indexing, iteration and `select("fitness")`. Returning `True`
from `on_step` stops after all callbacks for that row have run. The shared
runtime writes checkpoints after the other observers finish that step. A plugin can
release resources in `finally`; let exceptions from `evaluate` and `report`
propagate to the runtime.

`TimerStopping` checks between CV batches. The in-flight batch can finish and
the first batch is allowed to complete, so refit has evaluated candidates. When
a deadline interrupts a generation, its final row has `partial=True` and
summarizes the completed proposals since the last report. Refitting uses the
normal selection rules. A partial row preserves the previous complete resumable
checkpoint when one exists.

**Optional exact resume for plugins.** A callable may implement
`resume(problem, evaluate, report, state)` as described by
`sklearn_genetic.backends.ResumableOptimizer`. When
`problem.checkpoint_requested` is true, such a plugin calls
`report(survivors, state=...)` with non-None, picklable continuation state at
each completed boundary. Save everything needed to propose the **next**
generation, including the solver's RNG state, iteration number and any retained
evaluation handles. Give the solver state its own version and validate it in
`resume`. For example, an engine using a Python `random.Random` generator can
save `(1, next_generation, rng.getstate(), parents)` and reconstruct its
generator with `rng.setstate(saved_rng_state)`.

To continue, supply the same checkpoint to `fit` with the same inputs and
search settings. The runtime restores the original CV folds, remaining proposal
budget, cache, observed candidates, elites and generation numbers before calling
`resume`. Comparisons require the same software versions and reproducible
model/scoring behavior. Checkpoint-enabled exact resume requires fingerprintable
settings, including importable scorers. Callback instances start a new lifecycle
and can consult the accumulated generation log. On resuming a completed budget,
the search skips evolution. Extra finalist validation and the final model refit
take place after the checkpoint and can run again. Nevergrad and CatCMAwM restore native solver state.
SciPy and pymoo reconstruct the solver by replaying completed proposals and
checking them against the saved record. Replay takes time proportional to the
completed solver steps and reuses saved evaluations. Work after the last saved
generation may need to run again. Plugins implementing only the base protocol
and earlier progress-only files support inspection with `ModelCheckpoint.load()`.
Load pickle checkpoints only from trusted sources. See the
[checkpoint recipe](../recipes/advanced/checkpointing) for the repeat-`fit` workflow.

## Nevergrad

Install the [`nevergrad` extra](../guide/installation#optimization-backends) and pass `optimizer_backend="nevergrad"` to either
estimator. OnePlusOne adapts mutations around the best initial candidate.
Numeric and categorical parameters keep their types. Masks use a vector of
ordered binary choices. The adapter decodes each batch and repairs empty masks
and those above `max_features` using the search seed and individual mask.
TwoPointsDE is also available through the backend
callable for searches with larger budgets.
NGOpt's portfolio can select a metamodel that fails on modern NumPy in continuous
and mixed spaces. The adapter uses an explicit strategy for reproducible long runs.
The generation history summarizes each evaluated
batch. The default crossover setting leaves variation to Nevergrad. Use unweighted categories,
finite continuous intervals, uniform int64 ranges spanning less than `2**52`, or
[log-uniform integers](./space#integer). Fixed coordinates are
removed, and an entirely fixed search finishes after initialization. LivePlot, early stopping
and resumable generation checkpoints are supported, including when the strategy
is configured with `functools.partial`.

Nevergrad receives the original loss for magnitudes up to `1e5` and a
logarithmically compressed loss outside that range. Failed or non-finite
evaluations receive a higher solver loss. `cv_results_` retains the original
scores. A solver resumed from an active older checkpoint keeps its saved
loss scale for the rest of that search.

In feature selection, the first OnePlusOne proposal repeats the best initial
mask. With `use_cache=True`, repeated masks can reuse their earlier CV scores.
See the [cached evaluation example](../tutorials/optimizer-backends#compare-cached-evaluations-with-nevergrad)
for how to compare fresh CV calls and cache hits with the same search budget.

## CatCMA with Margin

Install the [`cmaes` extra](../guide/installation#optimization-backends) and set `optimizer_backend="cmaes"`.
CatCMAwM adapts a covariance matrix for numeric parameters and a categorical
distribution for unordered choices. Masks use two-category variables and avoid
a feature-by-feature covariance matrix. Numeric coordinates are normalized, with
log-scale transforms where specified. Uniform integer spans up to 255 use discrete
margins. Wider uniform integers and log-uniform integers use continuous coordinates
decoded as integers. The best quarter of initialization
sets the numeric center and biases category probabilities, mixed equally with a
uniform prior. The initial numeric step size is 0.25 of the normalized interval.
For feature selection, the adapter computes binary probabilities from the
elite masks and decodes the proposed masks in bulk.
It keeps the same elite frequencies and the same repair rules for empty
masks and masks above `max_features`. See the
[budgeted CatCMAwM example](../tutorials/optimizer-backends#run-binary-feature-selection-with-catcmawm).
Flat initial numeric batches keep sampling until the continuous boundary penalty
has a positive interquartile loss range. If a later batch has too few valid
scores to compute the lower loss quartile, its scores stay in the search
history and sampling continues with the previous distribution.

When continuous or integer proposals have very large finite losses, the
adapter rescales those losses and the saved penalty spreads by a power of
two. It can scale `numpy.longdouble` values outside the range of a Python
float on platforms with extended precision. Later batches and resumed
checkpoints continue in the same units, with a larger scale if needed.
The reported CV scores use the scorer's units. See the
[extended-range example](../tutorials/optimizer-backends#scale-large-losses-in-catcmawm).

Use at least four individuals per generation. The same domain, callback,
checkpoint and generation-history rules as Nevergrad apply. Full covariance costs
quadratic memory in the number of numeric parameters.

## pymoo

Install the [`pymoo` extra](../guide/installation#optimization-backends) and pass `optimizer_backend="pymoo"`.
MixedVariableGA uses separate crossover and mutation operators for unordered
choices, integers and real parameters. For masks, the binary GA uses uniform
crossover and bit-flip mutation. The adapter processes binary proposals as a
batch. It repairs empty or oversized masks using the search seed and the
individual mask, then passes the same valid masks to scoring and to the solver.
The generation history summarizes survivors. The estimator archive also retains discarded
trials for final selection. Adjust `crossover_probability` between 0 and 1
(default 0.8) for either estimator.

Use the same parameter domains as Nevergrad. Repeated proposals count against
the proposal budget, and the estimator cache can reuse their CV results. This
allows small discrete spaces to complete without costly duplicate-rejection
loops. LivePlot, early stopping and generation checkpoints use the common
runtime. On resume, pymoo reconstructs the solver from recorded evaluations.
On platforms without a compatible upstream wheel, pip builds pymoo from source.

### Candidate fit failures and CV budgets

With a numeric `error_score`, a candidate that fails to fit in every fold
emits `FitFailedWarning` and appears in `cv_results_` with `NaN` scores.
A candidate with a finite score ranks ahead of these failed candidates in
pymoo's survivor selection. Each attempted candidate CV still uses one call
of the [search budget](callbacks#cvbudgetstopping).

Compare `fit_counts_["search_cv_calls"]` with
`history["finite_fitness_count"]` to see how many CV calls the search used
and how many surviving candidates had finite scores in each generation.
Use `error_score="raise"` to surface the original fit exception.
