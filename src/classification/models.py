"""Classification baselines (UNTUNED: library defaults; hyper-parameter tuning is Milestone 2)."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB


CATALOG = {
    "dummy_prior": (lambda s: DummyClassifier(strategy="prior"), False, "reference: always predicts the training base rate"),
    "gaussian_nb": (lambda s: GaussianNB(), True, "Gaussian Naive Bayes, defaults, scaled inputs"),
    "logistic_regression": (
        lambda s: LogisticRegression(max_iter=2000, random_state=s),
        True,
        "Logistic Regression, defaults (C=1), scaled inputs",
    ),
   
    "hist_gradient_boosting": (
        lambda s: HistGradientBoostingClassifier(early_stopping=False, random_state=s),
        False,
        "Gradient-boosted trees (sklearn), defaults; internal early stopping off for a deterministic baseline",
    ),
}

# SVM baseline (own module: src/classification/svm.py)
from src.classification.svm import CATALOG as _SVM_CATALOG   # noqa: E402
CATALOG.update(_SVM_CATALOG)


# Decision Tree baseline (own module: src/classification/decision_tree.py)
from src.classification.decision_tree import CATALOG as _DT_CATALOG   # noqa: E402
CATALOG.update(_DT_CATALOG)