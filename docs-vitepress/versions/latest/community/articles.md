---
title: Community Articles
description: "Community-written tutorials, external walkthroughs and published research that use sklearn-genetic-opt for hyperparameter tuning and feature selection."
---

# Community Articles

These articles, tutorials, and walkthroughs are written outside the official project
documentation by people using or contributing to `sklearn-genetic-opt`.

If you publish an article about the project, open a pull request adding it to the
bottom of this list. Entries are kept in submission order so the page recognizes
contributors fairly without ranking articles.

Please include:

- the article title
- the author name or GitHub handle
- the publication platform
- a short description of what the article teaches

Links should be relevant to `sklearn-genetic-opt`, respectful, and not primarily
promotional.

## Articles

1. [Hyperparameters Tuning: From Grid Search to Optimization](https://medium.com/data-science/hyperparameters-tuning-from-grid-search-to-optimization-a09853e4e9b8)  
   Rodrigo Arenas on Medium. Introduces hyperparameter tuning workflows and the
   motivation for moving beyond exhaustive grid search.

2. [Evolutionary Feature Selection for Machine Learning](https://medium.com/data-science/evolutionary-feature-selection-for-machine-learning-7f61af2a8c12)  
   Rodrigo Arenas on Medium. Explains how evolutionary search can be used for
   wrapper-based feature selection in machine learning projects.

3. [sklearn-genetic-opt 0.13: What Five Years of Genetic Search Taught Me](https://rodrigo-arenas.medium.com/sklearn-genetic-opt-0-13-what-five-years-of-genetic-search-taught-me-3f842fc105b2)  
   Rodrigo Arenas on Medium. Shares lessons from the 0.13 release and the
   evolution of the project over several years.

4. [GASearchCV vs RandomizedSearchCV: When Evolutionary Search Pays Off](https://github.com/andrianbalanesq/sklearn-genetic-opt-tutorials/tree/main/tutorials/01-ga-vs-random-search)  
   Andrian Balanescu (@andrianbalanesq) on GitHub. Compares `GASearchCV` against `RandomizedSearchCV` on a noisy XGBoost task with a runnable notebook.

5. [From Scratch to Streamlined: Comparing My Hand-Built Genetic Algorithm with sklearn-genetic](https://mydatascienceacademy.com/2026/03/01/from-scratch-to-streamlined-comparing-my-hand-built-genetic-algorithm-with-sklearn-genetic/)  
   William on William's Data Science Blog. Walks through building a genetic feature-selection algorithm from scratch, then shows how `sklearn-genetic-opt` replaces over a hundred lines of custom code with a single library call.

6. [Hyperparameter Tuning with GASearchCV on a Real Dataset](https://dev.to/saadgipuniwala/hyperparameter-tuning-with-gasearchcv-on-a-real-dataset-1jg9)  
   Saadgi Puniwala on dev.to. A hands-on comparison of `GASearchCV` against `GridSearchCV` on the UCI Student Performance dataset, including fitness evolution and search-space visualizations.

7. [Building ML Pipelines with sklearn-genetic-opt](https://medium.com/@hardikpandey0903/building-ml-pipelines-with-sklearn-genetic-opt-e02c0d2d3da6)  
   Hardik Pandey (@hardik0903) on Medium. A beginner-friendly walkthrough of combining `GASearchCV` with a full scikit-learn `Pipeline` and `ColumnTransformer` on the Telecom Customer Churn dataset, covering data leakage, mixed categorical/numerical preprocessing, and tuning three different model types.

8. [Mastering Search Spaces and Callbacks in sklearn-genetic-opt: Faster, Smarter Hyperparameter Tuning](https://github.com/shaw778/sklearn-genetic-opt-tutorial/blob/main/article.md)  
   Masfiquil Islam (@shaw778) on GitHub. A hands-on guide to modeling continuous, categorical, and integer parameter spaces with `sklearn_genetic.space` and cutting wasted compute using early-stopping callbacks like `ConsecutiveStopping` and `TimerStopping`.

9. [Hyperparameter Tuning Made Easy with GASearchCV](https://dev.to/shivampandey261/hyperparameter-tuning-made-easy-with-gasearchcv-26b6)  
   Shivam Pandey (@shivampandey261) on dev.to. Walks through tuning a random forest on Iris with `GASearchCV`, from defining the search space to checking test accuracy.

10. [Picking 4 of 24 robot sensors with GAFeatureSelectionCV](https://github.com/Dharun235/robot-sensor-selection)  
    Dharunkumar Senthilkumar (@Dharun235) on GitHub. A short walkthrough of feature selection with `GAFeatureSelectionCV` on robot sensor data, using time-ordered splits and imbalanced classes.

## Research use

- [Predicting Machine Activity of Forwarders Using J1939 CAN Bus Data and Machine Learning](https://crojfe.com/archive/volume-48-no-1/predicting-machine-activity-of-forwarders-using-j1939-can-bus-data-and-machine-learning/)

  Patrick Humphrey and Campbell Harvey, *Croatian Journal of Forest Engineering*.
  Section 2.4 describes tuning scikit-learn's `DecisionTreeClassifier` and
  `RandomForestClassifier` with `GASearchCV` to classify forestry forwarder
  activities from J1939 CAN bus telemetry.
