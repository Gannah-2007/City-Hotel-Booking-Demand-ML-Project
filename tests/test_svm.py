"""Fast tests for the SVM modules (no full-size SVM fits)."""
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classification.svm import SVCScores                                              # noqa: E402
from src.common import load_config                                                        # noqa: E402
from src.evaluation.runner import build_pipeline                                          # noqa: E402
from src.regression.svm import make_svr                                                   # noqa: E402
import src.tuning.svm_tuning as tuning                                                    # noqa: E402


def test_svc_scores_behave_like_probabilities():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 5)); y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    m = SVCScores(kernel="rbf").fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (300, 2) and np.allclose(p.sum(axis=1), 1) and ((p >= 0) & (p <= 1)).all()
    assert ((p[:, 1] >= 0.5).astype(int) == m.predict(X)).all()      # the 0.5 threshold IS the SVM decision boundary


def test_svr_standardises_the_target_and_predicts_in_original_units():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 4)); y = 100 + 40 * X[:, 0] + rng.normal(scale=5, size=300)
    pred = make_svr().fit(X, y).predict(X)
    assert abs(pred.mean() - y.mean()) < 10 and np.corrcoef(pred, y)[0, 1] > 0.9


def test_search_space_names_are_real_pipeline_parameters():
    cfg = load_config()
    for task in ("classification", "regression"):
        valid = build_pipeline(task, tuning.MODEL[task], cfg).get_params()
        for name in cfg["tuning"]["svm"][task]["space"]:
            assert tuning.PREFIX[task] + name in valid, (task, name)


def test_chronological_subsample_is_sorted_deterministic_and_aligned():
    X = pd.DataFrame({"a": range(1000)}); y = pd.Series(range(1000))
    a, ya = tuning.chronological_subsample(X, y, 200, seed=42)
    b, _ = tuning.chronological_subsample(X, y, 200, seed=42)
    assert len(a) == 200 and a.index.is_monotonic_increasing and a.index.equals(b.index) and (a.a.values == ya.values).all()
    full, _ = tuning.chronological_subsample(X, y, 5000, seed=42)
    assert len(full) == 1000                                          # asking for more rows than exist keeps all of them


def test_tuning_code_never_reads_the_test_split():
    code = inspect.getsource(tuning)
    assert not re.search(r"\.(test|_test)\b", code)                  # no `split.test` / `split._test` attribute access


# ---------------------------------------------------------------- optimiser comparison (pure helpers, no SVM fits)
from src.tuning.optimizer_comparison import at_range_edge, grid_budget, pick_recommended     # noqa: E402


def test_comparison_budget_is_the_grid_size_and_config_is_consistent():
    assert grid_budget({"C": [1, 2, 3], "gamma": [1, 2, 3, 4]}) == 12
    comp = load_config()["tuning"]["svm"]["comparison"]
    for task in ("classification", "regression"):
        assert set(comp["grid"][task]) == set(comp["ranges"][task])                    # same parameters in grid and ranges
        for name, values in comp["grid"][task].items():
            lo, hi = comp["ranges"][task][name]
            assert all(lo <= v <= hi for v in values), (task, name)                    # grid lies inside the sampled ranges


def test_edge_detection_flags_values_near_a_range_border():
    ranges = {"C": (1, 1000), "gamma": (0.0001, 0.1)}
    assert at_range_edge({"C": 900, "gamma": 0.001}, ranges) == ["C"]
    assert at_range_edge({"C": 30, "gamma": 0.001}, ranges) == []
    assert at_range_edge({"C": 1.2, "gamma": 0.099}, ranges) == ["C", "gamma"]


def test_recommendation_rule_uses_cv_only_and_prefers_the_cheapest_tie():
    df = pd.DataFrame({"optimiser": ["grid", "random", "optuna"], "best_cv_score": [0.790, 0.800, 0.700],
                       "best_cv_std": [0.02, 0.02, 0.02], "search_time_s": [50.0, 80.0, 20.0]})
    verdict, rec = pick_recommended(df)
    assert list(verdict) == ["tie", "best", "worse"] and df.optimiser[rec] == "grid"    # grid is within 1 SD and cheaper
    df.loc[0, "best_cv_score"] = 0.700                                                    # now clearly worse -> random wins
    verdict, rec = pick_recommended(df)
    assert list(verdict) == ["worse", "best", "worse"] and df.optimiser[rec] == "random"


def test_comparison_code_never_reads_the_test_split():
    import src.tuning.optimizer_comparison as oc
    assert not re.search(r"\.(test|_test)\b", inspect.getsource(oc))
