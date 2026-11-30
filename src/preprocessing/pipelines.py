"""Reusable preprocessing. Every FITTED step lives inside a scikit-learn Pipeline, so it is learned on
training rows only (and re-learned inside each cross-validation fold).

What is learned from data (and therefore only ever fitted on training rows):
  median imputation values, winsorising limits, scaler mean/std, one-hot levels, target-encoding statistics.
What is NOT learned (fixed formulas, computed row-wise before the pipeline): TotalNights, cyclical month/week, flags.
"""
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from src.features.builders import assert_no_forbidden


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise to quantiles learned on the TRAINING data only."""

    def __init__(self, lower=0.0, upper=0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        self.names_ = list(X.columns) if hasattr(X, "columns") else None
        X = np.asarray(X, float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.names_
        return np.asarray(names if names is not None else [f"x{i}" for i in range(len(self.lo_))], dtype=object)


def make_target_encoder(cfg):
    """sklearn TargetEncoder with seeded, shuffled internal k-fold. scikit-learn >= 1.9 wants the splitter passed as `cv`
    (the `shuffle` / `random_state` arguments are deprecated); older versions need the int form. Same behaviour either way."""
    k, seed = cfg["preprocessing"]["high_cardinality"].get("cv", 5), cfg["project"]["seed"]
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 9):
        return TargetEncoder(smooth="auto", cv=KFold(k, shuffle=True, random_state=seed))
    return TargetEncoder(smooth="auto", cv=k, shuffle=True, random_state=seed)


# Preprocessing chosen by MODEL FAMILY (spec Section 6: "scale or normalise where required by the selected model").
# The boolean used by the model catalogs (`scale`) selects the row; this table is exported by `python main.py analyze`
# as outputs/tables/preprocessing_by_model_family.csv so the report documents it.
FAMILY_PREPROCESSING = [
    # family, models, scale flag, numeric treatment, categorical treatment, why
    ("tree / boosting", "Decision Tree, Random Forest, XGBoost, HistGradientBoosting", False,
     "median impute only", "one-hot (levels with < min_category_frequency pooled); target encoding only where the ablation justified it",
     "splits are invariant to monotone transforms and scale; clipping/log would only discard information"),
    ("linear", "Linear / Logistic Regression", True,
     "median impute -> winsorise p99.9 (+ log1p on skewed counts) -> standardise",
     "one-hot (+ target encoding only where justified)", "coefficients and regularisation depend on scale; skew and the ADR tail distort fits"),
    ("distance / kernel / neural", "KNN, SVM (RBF), MLP", True,
     "same as linear", "same as linear",
     "distances, kernels and gradient steps are dominated by the largest-scale feature without standardisation"),
    ("probabilistic", "Gaussian Naive Bayes", True,
     "same as linear (log1p makes count features closer to Gaussian)", "same as linear",
     "per-feature Gaussian likelihood is a poor fit for raw heavy-tailed counts"),
    ("clustering", "K-Means, Agglomerative, DBSCAN, GMM", True,
     "same as linear (fitted on all cleaned rows: unsupervised, no label)", "one-hot only; NEVER target-encoded",
     "Euclidean proximity requires comparable scales; a supervised encoder would feed the outcome into the segments"),
]


def make_preprocessor(numeric, categorical, cfg, scale, task=None, te_cols=None, guard=True):
    """scale=True : linear / distance / probabilistic models and clustering.
         impute(median) -> winsorise -> [log1p on skewed columns] -> standardise ; one-hot (+ optional target encoding)
       scale=False: tree models. impute(median) ; one-hot (+ optional target encoding); monotone transforms and scaling
                    are irrelevant for trees.
       task   : selects which categorical columns are TARGET-ENCODED (config tasks.<task>.target_encode, default none)
                and, with guard=True, re-runs the leakage guard at build time.
       te_cols: explicit override of the target-encoded columns (used by the ablation study). Never used for clustering."""
    if task is not None and guard:
        assert_no_forbidden(cfg, task, list(numeric) + list(categorical), allow_temporal=True)  # direct/indirect still refused
    pp = cfg["preprocessing"]
    if te_cols is None:
        te_cols = cfg["tasks"][task].get("target_encode", []) if task else []
    if task == "clustering":
        te_cols = []                                   # unsupervised: a supervised encoder would feed the outcome in
    hc = [c for c in categorical if c in te_cols]
    low = [c for c in categorical if c not in hc]
    ohe_kw = dict(handle_unknown="infrequent_if_exist", min_frequency=pp["min_category_frequency"], sparse_output=False)
    parts = []
    if not scale:
        if numeric:
            parts.append(("num", SimpleImputer(strategy="median"), numeric))
    else:
        skew = [c for c in numeric if c in pp["skewed_for_log1p"]]
        wins = [c for c in numeric if c in pp.get("winsorize_only", []) and c not in skew]
        other = [c for c in numeric if c not in skew and c not in wins]
        if skew:
            parts.append(("skew", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clip", QuantileClipper(upper=pp["winsor_upper"])),
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("sc", StandardScaler())]), skew))
        if wins:
            parts.append(("wins", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clip", QuantileClipper(upper=pp["winsor_upper"])),
                ("sc", StandardScaler())]), wins))
        if other:
            parts.append(("oth", Pipeline([("imp", SimpleImputer(strategy="median")),
                                           ("sc", StandardScaler())]), other))
    if low:
        parts.append(("cat", OneHotEncoder(**ohe_kw), low))
    if hc:
        # Cross-fitted (internal k-fold) + smoothed: a row's own label never reaches its own encoding, and the
        # statistics come from the rows passed to .fit() only. Unseen levels fall back to the training target mean.
        parts.append(("hc", make_target_encoder(cfg), hc))
    return ColumnTransformer(parts)
