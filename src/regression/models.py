"""Regression baselines (UNTUNED: library defaults; hyper-parameter tuning is Milestone 2)."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

# name -> (factory(seed), needs_scaling, description)
CATALOG = {
    "dummy_mean": (lambda s: DummyRegressor(strategy="mean"), False, "reference: always predicts the training mean"),
    "linear_regression": (lambda s: LinearRegression(), True, "Linear Regression (baseline), scaled inputs"),
    "decision_tree": (lambda s: DecisionTreeRegressor(random_state=s), False, "Decision Tree, library defaults (fully grown)"),
    "hist_gradient_boosting": (lambda s: HistGradientBoostingRegressor(early_stopping=False, random_state=s), False,
                               "Gradient-boosted trees (sklearn), defaults; internal early stopping off for a deterministic baseline"),
}
