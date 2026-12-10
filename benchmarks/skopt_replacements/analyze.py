"""Summarize results/results.csv and draw the two figures used in the article.

Usage: python analyze.py results/results.csv
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = Path(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
df = pd.read_csv(csv)
traces = json.loads(csv.with_name(csv.stem + "_traces.json").read_text())
budget = int(df.loc[df.method != "halving_random", "candidate_cv_calls"].max())
fig_dir = Path("figures")
fig_dir.mkdir(exist_ok=True)

LABELS = {
    "random": "RandomizedSearchCV",
    "halving_random": "HalvingRandomSearchCV",
    "optuna_tpe": "OptunaSearchCV (TPE)",
    "ga": "GASearchCV",
}
COLORS = {
    "random": "#7f7f7f",
    "halving_random": "#9467bd",
    "optuna_tpe": "#2a6f97",
    "ga": "#e07a1f",
}
order = [m for m in LABELS if m in set(df.method)]

summary = (
    df.groupby("method")
    .agg(
        test_mean=("test_r2", "mean"),
        test_std=("test_r2", "std"),
        cv_mean=("best_cv_r2", "mean"),
        cv_std=("best_cv_r2", "std"),
        sec_mean=("seconds", "mean"),
        sec_std=("seconds", "std"),
        evals=("candidate_cv_calls", "mean"),
        full_equiv=("full_data_equivalent_candidates", "mean"),
        n=("seed", "count"),
    )
    .loc[order]
)
print(summary.round(4).to_string())
print()
print(
    "| Method | Test R² (mean ± std) | Best CV R² (mean ± std) | Wall time, s (mean ± std) | Candidates evaluated | Full-data equivalents |"
)
print("|---|---|---|---|---|---|")
for m, r in summary.iterrows():
    print(
        f"| {LABELS[m]} | {r.test_mean:.4f} ± {r.test_std:.4f} | {r.cv_mean:.4f} ± {r.cv_std:.4f} "
        f"| {r.sec_mean:.0f} ± {r.sec_std:.0f} | {r.evals:.0f} | {r.full_equiv:.1f} |"
    )
print()
print("Per-seed test R²:")
print(df.pivot(index="seed", columns="method", values="test_r2")[order].round(4).to_string())
print()
print("Best method per seed on test R²:")
wide = df.pivot(index="seed", columns="method", values="test_r2")[order]
print(wide.idxmax(axis=1).map(LABELS).value_counts().to_string())


# Figure 1: best-so-far CV score against candidate evaluations.
def curve(method, seed):
    t = traces[f"{method}_{seed}"]
    x = np.arange(1, budget + 1)
    if method == "ga":
        calls = np.asarray(t["calls"], dtype=float)
        best = np.maximum.accumulate(np.asarray(t["best"], dtype=float))
        y = np.full(budget, np.nan)
        for i, xi in enumerate(x):
            done = np.where(calls <= xi)[0]
            if len(done):
                y[i] = best[done[-1]]
        return y
    return np.asarray(t[:budget], dtype=float)


fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
x = np.arange(1, budget + 1)
seeds = sorted(df.seed.unique())
for m in ["random", "optuna_tpe", "ga"]:
    if m not in order:
        continue
    ys = np.vstack([curve(m, s) for s in seeds])
    mean = np.nanmean(ys, axis=0)
    ax.plot(
        x,
        mean,
        label=LABELS[m],
        color=COLORS[m],
        lw=1.8,
        drawstyle="steps-post" if m == "ga" else "default",
    )
if "halving_random" in order:
    h = df[df.method == "halving_random"]
    ax.errorbar(
        [h.full_data_equivalent_candidates.mean()],
        [h.best_cv_r2.mean()],
        yerr=[h.best_cv_r2.std()],
        fmt="D",
        color=COLORS["halving_random"],
        label=LABELS["halving_random"] + " (final)",
        capsize=3,
    )
ax.set_xlabel("Candidate CV evaluations (3 folds each)")
ax.set_ylabel("Best mean CV R² so far (avg. of 5 seeds)")
ax.set_xlim(1, budget + 2)
lo = np.nanmin(
    [
        np.nanmean(np.vstack([curve(m, s) for s in seeds]), axis=0)[min(7, budget - 1)]
        for m in ["random", "optuna_tpe", "ga"]
        if m in order
    ]
)
ax.set_ylim(lo - 0.005, df.best_cv_r2.max() + 0.003)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("HistGradientBoostingRegressor on California housing", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(fig_dir / "convergence.png")

# Figure 2: test R² per seed and wall time.
fig, (a1, a2) = plt.subplots(
    1, 2, figsize=(8.5, 3.6), dpi=150, gridspec_kw={"width_ratios": [1.4, 1]}
)
for i, m in enumerate(order):
    d = df[df.method == m]
    a1.scatter(
        np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d.test_r2, color=COLORS[m], s=22
    )
    a1.hlines(d.test_r2.mean(), i - 0.25, i + 0.25, color="black", lw=1)
    a2.barh(i, d.seconds.mean(), xerr=d.seconds.std(), color=COLORS[m], capsize=3)
a1.set_xticks(
    range(len(order)),
    [LABELS[m].replace("SearchCV", "").replace(" (TPE)", "") for m in order],
    fontsize=8,
)
a1.set_ylabel("Held-out test R²")
a1.set_title("Test R² per seed (line = mean)", fontsize=9, loc="left")
a2.set_yticks(
    range(len(order)),
    [LABELS[m].replace("SearchCV", "").replace(" (TPE)", "") for m in order],
    fontsize=8,
)
a2.invert_yaxis()
a2.set_xlabel("Wall time per search, s (mean ± std)")
a2.set_title("Wall time, 1 thread", fontsize=9, loc="left")
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(fig_dir / "test_r2_and_time.png")
print("\nwrote figures/convergence.png and figures/test_r2_and_time.png")
