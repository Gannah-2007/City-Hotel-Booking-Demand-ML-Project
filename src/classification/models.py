"""Classification baselines (UNTUNED: library defaults; hyper-parameter tuning is Milestone 2)."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

CATALOG = {
    "dummy_prior": (lambda s: DummyClassifier(strategy="prior"), False, "reference: always predicts the training base rate"),
    "gaussian_nb": (lambda s: GaussianNB(), True, "Gaussian Naive Bayes, defaults, scaled inputs"),
    "decision_tree": (lambda s: DecisionTreeClassifier(random_state=s), False, "Decision Tree, library defaults (fully grown)"),
    "hist_gradient_boosting": (
        lambda s: HistGradientBoostingClassifier(early_stopping=False, random_state=s),
        False,
        "Gradient-boosted trees (sklearn), defaults; internal early stopping off for a deterministic baseline",
    ),
"xgboost":(lambda s:XGBClassifier(n_estimators=100,max_depth=6,learning_rate=0.1,objective="binary:logistic",eval_metric="logloss",random_state=s,n_jobs=1),False,"XGBoost classifier,untuned baseline")
}
from src.classification.logistic_regression import CATALOG as _LOGISTIC_CATALOG
CATALOG.update(_LOGISTIC_CATALOG)
# SVM baseline (own module: src/classification/svm.py)
from src.classification.svm import CATALOG as _SVM_CATALOG   # noqa: E402
CATALOG.update(_SVM_CATALOG)


# Decision Tree baseline (own module: src/classification/decision_tree.py)
from src.classification.decision_tree import CATALOG as _DT_CATALOG   # noqa: E402
CATALOG.update(_DT_CATALOG)