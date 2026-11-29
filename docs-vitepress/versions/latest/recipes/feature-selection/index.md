---
title: Feature Selection Recipes
description: "Use GAFeatureSelectionCV on high-dimensional data and named DataFrame columns. Combine selection with pipeline tuning, custom scoring and held-out evaluation."
---

:::warning Development version
You are reading the **latest (dev)** docs. For the stable version, see [stable](/stable/).
:::

# Feature Selection Recipes

Use `GAFeatureSelectionCV` to select a feature subset, tune a model for that subset and evaluate it on held-out rows.

| Recipe | Problem | Time |
|--------|---------|------|
| [High-Dimensional Feature Selection](./high-dimensional) | 100+ features | 7 min |
| [Select DataFrame Columns and Tune a Pipeline Together](./nested-column-search) | Tune preprocessing and ridge regression for each candidate feature subset | 5 min |
| [Two-Stage Select-Then-Tune](./select-then-tune) | Feature selection + hyperparameter tuning | 9 min |
| [Custom Feature-Count Penalty Scorer](./custom-scorer) | Balance features vs score | 8 min |
| [Leakage-Free CV Selection](./cv-selection) | Prevent data leakage | 7 min |

## See Also

- [All Recipes](../) — full recipe index
- [Feature Selection Tutorial](../../tutorials/feature-selection) — full walkthrough
- [Feature Selection Methods Compared](../../guide/feature-selection-guide) — when to use wrapper methods
