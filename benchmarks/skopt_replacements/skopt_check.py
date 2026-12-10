"""Does scikit-optimize's BayesSearchCV still run with the installed scikit-learn?"""

import platform

import sklearn
import skopt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real

print(
    "python",
    platform.python_version(),
    "| scikit-learn",
    sklearn.__version__,
    "| scikit-optimize",
    skopt.__version__,
)
X, y = load_breast_cancer(return_X_y=True)
search = BayesSearchCV(
    HistGradientBoostingClassifier(random_state=0),
    {"learning_rate": Real(0.01, 0.3, prior="log-uniform"), "max_leaf_nodes": Integer(8, 64)},
    n_iter=4,
    cv=3,
    random_state=0,
)
search.fit(X, y)
print("best_score_", search.best_score_, search.best_params_)
