---
title: Advanced Recipes
description: Copy-paste recipes for warm-start, early stopping, checkpointing, custom scorers, and time budgets with GASearchCV.
---

:::warning Development version
You are reading the **latest (dev)** docs. For the stable version, see [stable](/stable/).
:::

# Advanced Recipes

Use these recipes to choose candidate distributions, seed a population and control the search budget.

| Recipe | Problem | Time |
|--------|---------|------|
| [Compare Integer Search Distributions](./compare-integer-distributions) | Test two sampling policies with eight candidate evaluations per run | 5 min |
| [Warm-Start with Known-Good Configs](./warm-start) | Seed population from prior runs | 6 min |
| [ConsecutiveStopping Setup](./early-stopping-consecutive) | Stop when search converges | 5 min |
| [TimerStopping for Wall-Clock Budgets](./time-budget) | Stop after N minutes | 5 min |
| [Checkpointing and Resume](./checkpointing) | Save and continue a long search | 8 min |
| [Custom Scoring Functions](./custom-scorer) | Domain-specific objective | 7 min |

## See Also

- [All Recipes](../) — full recipe index
- [Imbalanced Classification Tutorial](../../tutorials/imbalanced-classification) — callbacks in context
- [Integration Recipes](../integrations/) — MLflow, Joblib, Jupyter
