"""Compare with scikit-learn and XGBoost, using the same settings and the same folds.

pip install . scikit-learn xgboost
"""

import time

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, make_classification, make_friedman1
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, root_mean_squared_error
from sklearn.model_selection import KFold
from xgboost import XGBClassifier, XGBRegressor

from leafboost import Booster

TREES, RATE, DEPTH = 150, 0.05, 4
DATA = {
    "diabetes": ("value", load_diabetes(return_X_y=True)),
    "friedman, 5,000 rows": ("value", make_friedman1(5000, noise=1.0, random_state=0)),
    "breast cancer": ("chance", load_breast_cancer(return_X_y=True)),
    "synthetic, 10,000 rows": ("chance", make_classification(10_000, 20, n_informative=8, random_state=0)),
}


def models(goal):
    number = goal == "value"
    yield "leafboost", Booster(goal, TREES, RATE, DEPTH, min_weight=5 if number else 1, rows=1, columns=1)
    yield "scikit-learn", (HistGradientBoostingRegressor if number else HistGradientBoostingClassifier)(
        max_iter=TREES, learning_rate=RATE, max_depth=DEPTH, max_leaf_nodes=None, l2_regularization=1,
        min_samples_leaf=5, early_stopping=False)
    yield "xgboost", (XGBRegressor if number else XGBClassifier)(
        n_estimators=TREES, learning_rate=RATE, max_depth=DEPTH, min_child_weight=5 if number else 1, n_jobs=4)


print(f"{'':<26}{'leafboost':>16}{'scikit-learn':>16}{'xgboost':>16}")
for name, (goal, (x, y)) in DATA.items():
    cells = []
    for _, model in models(goal):
        errors, started = [], time.perf_counter()
        for train, test in KFold(5, shuffle=True, random_state=0).split(x):
            model.fit(x[train], y[train])
            if goal == "value":
                errors.append(root_mean_squared_error(y[test], model.predict(x[test])))
            else:
                p = model.predict(x[test]) if isinstance(model, Booster) else model.predict_proba(x[test])[:, 1]
                errors.append(log_loss(y[test], p))
        cells.append(f"{np.mean(errors):.4g} ({time.perf_counter() - started:.1f}s)")
    print(f"{name:<26}" + "".join(f"{c:>16}" for c in cells))
print("\nError on unseen rows, lower is better. RMSE for the first two, log loss for the others. Time for 5 fits.")
