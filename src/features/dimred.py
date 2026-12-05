"""Dimensionality reduction (PCA, LDA) as a step INSIDE the modelling pipeline (spec Section 9).

Where it sits:

    raw row -> row-wise features -> "pre"  (impute, clip, log, scale, one-hot)   fitted on training rows only
                                 -> "dr"   (PCA or LDA)                          fitted on training rows only
                                 -> "model" (logistic, SVM, boosting, ...)       fitted on training rows only

Rules enforced by construction (each one is a leakage rule of spec Section 16):
  * "dr" is a step of a scikit-learn Pipeline, so inside cross-validation it is re-fitted on each TRAINING fold and only
    applied to the held-out fold. PCA never sees held-out rows. LDA is SUPERVISED (it uses the labels), so this matters even more.
  * The input to PCA / LDA is ALWAYS the scaled preprocessing (make_preprocessor(..., scale=True)), also for tree models:
    PCA is dominated by the largest-scale columns, so unscaled input would make the components meaningless.
  * Step names are the same as the project's standard pipeline ("pre", "dr", "model"), so the hyper-parameter prefixes
    used by the tuning code ("model__...") are unchanged.
  * The fitted reducer is part of the saved pipeline, so inference applies exactly the same transformation to a new booking.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.evaluation.runner import CATALOGS
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

KINDS = ("pca", "lda")


def make_reducer(kind, n_components, seed):
    """PCA(n_components) or LDA(n_components). LDA keeps at most (number of classes - 1) components: ONE for IsCanceled."""
    if kind == "pca":
        return PCA(n_components=n_components, random_state=seed)
    if kind == "lda":
        return LinearDiscriminantAnalysis(n_components=n_components)
    raise ValueError(f"unknown reducer '{kind}'. Choose from {KINDS}")


def build_dimred_pipeline(task, model_name, kind, n_components, cfg):
    """pre (scaled) -> dr (PCA / LDA) -> model, for any model in the project's catalog of the task."""
    if kind == "lda" and task != "classification":
        raise ValueError("LDA needs class labels: it applies to the classification task only (spec Section 9)")
    seed = cfg["project"]["seed"]
    num, cat = feature_lists(cfg, task)
    factory = CATALOGS[task][model_name][0]
    return Pipeline([("pre", make_preprocessor(num, cat, cfg, True, task=task)),
                     ("dr", make_reducer(kind, n_components, seed)),
                     ("model", factory(seed))])


def one_sd_rule(ks, means, sds):
    """Declared rule for the number of components (applied to CROSS-VALIDATION scores, higher is better):
    take the smallest k whose mean CV score is within ONE standard deviation (of the best score's folds) of the best score.
    Fewer components = simpler, faster, less overfitting, and the data cannot tell the difference above that point."""
    means, sds, ks = np.asarray(means, float), np.asarray(sds, float), np.asarray(ks)
    best = int(np.argmax(means))
    threshold = means[best] - sds[best]
    return int(ks[means >= threshold].min())


def choose_k(rule, ks, means, sds, cum=None, level=None):
    """Number of components for the comparison. `rule` (config dimred.k_rule):
         one_sd   : smallest k within one SD of the best CV score (conservative, see one_sd_rule)
         best     : the k with the best mean CV score
         variance : smallest k that explains `level` (e.g. 0.95) of the variance; needs the cumulative variance curve `cum`."""
    if rule == "one_sd":
        return one_sd_rule(ks, means, sds)
    if rule == "best":
        return int(np.asarray(ks)[int(np.argmax(means))])
    if rule == "variance":
        return int(np.searchsorted(np.asarray(cum), level) + 1)
    raise ValueError(f"unknown k_rule '{rule}'. Choose one_sd, best or variance")
