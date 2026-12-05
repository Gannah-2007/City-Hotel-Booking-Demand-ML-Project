"""SVM for regression (Task A): baseline model (SVR with an RBF kernel).

Why the TARGET is standardised: SVR's default epsilon (0.1) and C (1) are chosen for a target of about unit scale, but ADR has a
mean near 100 and a standard deviation near 40. On the raw target the validation R2 was 0.48 (8,000 rows); with a standardised
target it was 0.63. TransformedTargetRegressor scales ADR for fitting and converts predictions back to euros, so metrics are
still in euros. This is part of the MODEL definition (like scaling the inputs), not a tuning step.

Cost: SVR training time also grows roughly with the square of the number of rows (about 4 s for 8,000 rows).
"""
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

PARAM_PREFIX = "model__regressor__"       # pipeline step "model" -> TransformedTargetRegressor -> its "regressor" (the SVR)


def make_svr(**params):
    return TransformedTargetRegressor(regressor=SVR(kernel=params.pop("kernel", "rbf"), **params), transformer=StandardScaler())


# name -> (factory(seed), needs_scaling, description)
CATALOG = {
    "svr_rbf": (lambda s: make_svr(), True,
                "SVR, RBF kernel, defaults (C=1, epsilon=0.1, gamma='scale'), standardised target"),
}
