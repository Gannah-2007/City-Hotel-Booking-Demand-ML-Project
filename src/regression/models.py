"""Regression baselines (UNTUNED: library defaults; hyper-parameter tuning is Milestone 2)."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from src.regression.xgboost_regressor import CATALOG as _XGBOOST_CATALOG

# name -> (factory(seed), needs_scaling, description)
CATALOG = {
    "dummy_mean": (lambda s: DummyRegressor(strategy="mean"), False, "reference: always predicts the training mean"),
    "linear_regression": (lambda s: LinearRegression(), True, "Linear Regression (baseline), scaled inputs"),
    "decision_tree": (lambda s: DecisionTreeRegressor(random_state=s), False, "Decision Tree, library defaults (fully grown)"),
    "hist_gradient_boosting": (
        lambda s: HistGradientBoostingRegressor(early_stopping=False, random_state=s),
        False,
        "Gradient-boosted trees (sklearn), defaults; internal early stopping off for a deterministic baseline",
    ),
}
CATALOG.update(_XGBOOST_CATALOG)

# gamma: how far the influence of one training point reaches. High gamma = only very close points count (wiggly fit);
#        low gamma = far points also count (smoother fit).
# C:     penalty for points outside the epsilon tube (SVR) or on the wrong side of the margin (SVC).
#        Low C = tolerant, simpler fit; high C = strict, follows the training points more closely.

# SVR baseline (own module: src/regression/svm.py)
from src.regression.svm import CATALOG as _SVR_CATALOG   # noqa: E402
CATALOG.update(_SVR_CATALOG)