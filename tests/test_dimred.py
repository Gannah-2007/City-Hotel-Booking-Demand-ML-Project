"""Tests for the PCA / LDA experiments (fast: no model comparison runs)."""
import inspect
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from test_milestone1 import ctx                      # python tests/run_tests.py
except ImportError:
    from tests.test_milestone1 import ctx                # pytest
import src.evaluation.dimred_experiments as dx          # noqa: E402
import src.features.dimred as dm                        # noqa: E402
from src.common import load_config                      # noqa: E402
from src.evaluation.runner import CATALOGS              # noqa: E402
from src.features.builders import feature_lists         # noqa: E402
from src.features.dimred import build_dimred_pipeline, choose_k, make_reducer, one_sd_rule   # noqa: E402


def test_pipeline_order_and_scaled_input_for_every_model():
    cfg = load_config()
    for task, kinds in (("classification", ("pca", "lda")), ("regression", ("pca",))):
        for model in CATALOGS[task]:                      # tree models included: PCA/LDA must still receive SCALED input
            for kind in kinds:
                pipe = build_dimred_pipeline(task, model, kind, 1 if kind == "lda" else 10, cfg)
                assert [name for name, _ in pipe.steps] == ["pre", "dr", "model"]
                assert "skew" in [t[0] for t in pipe.named_steps["pre"].transformers]


def test_lda_is_refused_for_regression():
    try:
        build_dimred_pipeline("regression", "linear_regression", "lda", 1, load_config())
    except ValueError:
        return
    raise AssertionError("LDA must not be available for the regression task")


def test_reducers_are_fitted_on_the_rows_they_receive_only():
    cfg, c = ctx()
    sp = c.splits["classification"]
    num, cat = feature_lists(cfg, "classification")
    X, y = sp.train.iloc[:2000][num + cat], sp.train.iloc[:2000]["IsCanceled"]
    pca = build_dimred_pipeline("classification", "logistic_regression", "pca", 10, cfg).fit(X, y)
    assert pca.named_steps["dr"].n_samples_ == 2000                          # learned from the 2000 rows given, nothing else
    lda = build_dimred_pipeline("classification", "logistic_regression", "lda", 1, cfg).fit(X, y)
    assert len(lda.named_steps["dr"].classes_) == 2
    assert lda.named_steps["dr"].transform(lda.named_steps["pre"].transform(X)).shape == (2000, 1)


def test_lda_yields_at_most_one_component_for_a_binary_target():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(200, 5)); y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    assert make_reducer("lda", 1, 42).fit(X, y).transform(X).shape == (200, 1)
    try:
        make_reducer("lda", 2, 42).fit(X, y)
    except ValueError:
        return
    raise AssertionError("LDA must refuse more than (classes - 1) components")


def test_k_selection_rules():
    ks, means, sds = [5, 10, 20, 40], [0.60, 0.70, 0.79, 0.80], [0.02] * 4
    assert one_sd_rule(ks, means, sds) == 20                                 # 0.79 is within one SD of the best (0.80)
    assert choose_k("best", ks, means, sds) == 40
    assert choose_k("variance", ks, means, sds, cum=np.array([0.5, 0.8, 0.9, 0.96, 1.0]), level=0.95) == 4
    try:
        choose_k("magic", ks, means, sds)
    except ValueError:
        return
    raise AssertionError("an unknown rule must be refused")


def test_narrowest_cv_fold_is_not_wider_than_the_full_matrix():
    cfg, c = ctx()
    sp = c.splits["regression"]
    num, cat = feature_lists(cfg, "regression")
    X, y = sp.train[num + cat], sp.train["ADR"]
    from src.preprocessing.pipelines import make_preprocessor
    full = make_preprocessor(num, cat, cfg, True, task="regression").fit(X, y).transform(X.head(5)).shape[1]
    assert 0 < dx.min_fold_width("regression", cfg, X, y) <= full


def test_dimred_config_is_consistent():
    cfg = load_config()
    d = cfg["dimred"]
    assert d["k_grid"] == sorted(set(d["k_grid"])) and all(isinstance(k, int) and k > 0 for k in d["k_grid"])
    assert d["k_rule"] in ("one_sd", "best", "variance") and all(0 < v < 1 for v in d["variance_levels"])
    for task in ("classification", "regression"):
        for model in d["models"][task] + d["models_extra"][task] + [d["k_scoring"][task]["model"]]:
            assert model in CATALOGS[task], (task, model)


def test_dimred_code_never_reads_the_test_split():
    for module in (dx, dm):
        assert not re.search(r"\.(test|_test)\b", inspect.getsource(module)), module.__name__
