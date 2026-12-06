"""Decision Tree for classification (IsCanceled): baseline model (DecisionTreeClassifier, library defaults).

Trees need no scaling, winsorising or log transform (splits only depend on the order of values), so the catalog entry has
needs_scaling=False: the pipeline does median imputation + one-hot only. The defaults grow the tree fully, so its predicted
probabilities are almost only 0 or 1 (weak ROC-AUC); the hyper-parameters are tuned with Optuna in
src/tuning/tree_tuning.py (Milestone 2).
"""
from sklearn.tree import DecisionTreeClassifier

PARAM_PREFIX = "model__"       # pipeline step "model" is the tree itself


def make_tree(seed, **params):
    return DecisionTreeClassifier(random_state=seed, **params)


# name -> (factory(seed), needs_scaling, description)
CATALOG = {
    "decision_tree": (lambda s: make_tree(s), False, "Decision Tree, library defaults (fully grown)"),
}