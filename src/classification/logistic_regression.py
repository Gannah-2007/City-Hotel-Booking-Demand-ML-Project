from sklearn.linear_model import LogisticRegression


CATALOG = {
    "logistic_regression": (
        lambda seed: LogisticRegression(max_iter=2000, random_state=seed),
        True,
        "Logistic Regression, defaults (C=1), scaled inputs",
    ),
}