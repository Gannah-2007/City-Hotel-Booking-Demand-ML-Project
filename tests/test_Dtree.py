"""Fast tests for the decision-tree tuning (no real data, no full-size fits)."""
import inspect
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config                                                        # noqa: E402
from src.evaluation.runner import build_pipeline                                          # noqa: E402
from src.features.builders import feature_lists                                           # noqa: E402
import src.tuning.Dtree_tuning as tuning                                                   # noqa: E402

TASKS = ("classification", "regression")
RANGE_KEYS = ("max_depth", "min_samples_leaf", "min_samples_split", "ccp_alpha")


def _fake_ctx(task, cfg, n=800, seed=0):
    """Synthetic train/validation frames with the REAL feature columns. There is no `test` attribute on purpose:
    if the tuning code ever touched the test split, this test would fail with an AttributeError."""
    rng = np.random.RandomState(seed)
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]

    def frame(m):
        df = pd.DataFrame({c: rng.randint(0, 6, size=m).astype(float) for c in num})
        for c in cat:
            df[c] = rng.choice(["a", "b", "c"], size=m)
        signal = df[num[0]] + rng.normal(size=m)
        df[target] = (signal > signal.median()).astype(int) if task == "classification" else 100 + 10 * signal
        return df

    return SimpleNamespace(splits={task: SimpleNamespace(train=frame(n), val=frame(n // 2))})


def test_config_has_a_consistent_tree_block_for_both_tasks():
    tree = load_config()["tuning"]["tree"]
    assert tree["n_trials"] >= 1
    for task in TASKS:
        s = tree[task]
        for k in RANGE_KEYS:
            lo, hi = s[k]
            assert lo < hi, (task, k)                                   # a real range, lower bound first
        assert s["max_depth"][0] >= 1 and s["min_samples_leaf"][0] >= 1 and s["min_samples_split"][0] >= 2
        assert len(s["criterion"]) >= 1 and s["scoring"]
    assert "class_weight" in tree["classification"] and "class_weight" not in tree["regression"]


def test_search_space_names_are_real_pipeline_parameters():
    cfg = load_config()
    for task in TASKS:
        valid = build_pipeline(task, "decision_tree", cfg).get_params()
        space = cfg["tuning"]["tree"][task]
        for name in [k for k in space if k != "scoring"]:
            assert "model__" + name in valid, (task, name)


def test_criteria_are_valid_for_each_tree_type():
    tree = load_config()["tuning"]["tree"]
    assert set(tree["classification"]["criterion"]) <= {"gini", "entropy", "log_loss"}
    assert set(tree["regression"]["criterion"]) <= {"squared_error", "friedman_mse", "absolute_error", "poisson"}


def test_cached_fold_preprocessing_matches_the_full_pipeline():
    """_prepare_folds fits the preprocessing once per fold; the tree must see exactly what Pipeline.fit would give it."""
    cfg = load_config()
    rng = np.random.RandomState(1)
    X = pd.DataFrame({"n": rng.normal(size=500), "c": rng.choice(["x", "y", "z"], size=500)})
    X.loc[::17, "n"] = np.nan
    y = pd.Series((rng.normal(size=500) + X["n"].fillna(0) > 0).astype(int))
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), ["n"]),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["c"])])
    base = Pipeline([("pre", pre), ("model", DecisionTreeClassifier(max_depth=4, random_state=0))])
    folds = tuning._prepare_folds(base, X, y, cfg)
    assert len(folds) == cfg["split"]["cv_folds"]
    from src.data.splitting import cv_splitter
    for (A, ya, B, yb), (tr, va) in zip(folds, cv_splitter(cfg).split(X)):
        assert A.shape[0] == len(tr) and B.shape[0] == len(va) and A.shape[1] == B.shape[1]
        ref = Pipeline([("pre", clone_pre(pre)), ("model", DecisionTreeClassifier(max_depth=4, random_state=0))])
        ref.fit(X.iloc[tr], y.iloc[tr])
        tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(A, ya)
        assert np.allclose(ref.predict_proba(X.iloc[va]), tree.predict_proba(B))
        assert (ya == y.iloc[tr].to_numpy()).all() and (yb == y.iloc[va].to_numpy()).all()    # rows stay aligned


def clone_pre(pre):
    from sklearn.base import clone
    return clone(pre)


def _run_quick(task, seed_cfg=None):
    """Run the real tuning function on synthetic data; capture the tables it would save instead of writing to outputs/."""
    cfg = seed_cfg or load_config()
    saved = {}
    orig = tuning.save_table
    tuning.save_table = lambda df, c, name, index=True: saved.__setitem__(name, df)
    try:
        study = tuning._tune(task, _fake_ctx(task, cfg), cfg, quick=True)
    finally:
        tuning.save_table = orig
    return cfg, study, saved


def test_quick_tuning_runs_for_both_tasks_and_respects_the_search_ranges():
    for task in TASKS:
        cfg, study, saved = _run_quick(task)
        space = cfg["tuning"]["tree"][task]
        assert len(study.trials) == 3                                   # quick mode = 3 trials
        for k in RANGE_KEYS:
            lo, hi = space[k]
            assert lo <= study.best_params[k] <= hi, (task, k)
        assert study.best_params["criterion"] in space["criterion"]
        assert ("class_weight" in study.best_params) == (task == "classification")
        row = saved[f"tuned_decision_tree_{task}_quick"].iloc[0]       # results row for the report
        assert row["model"] == "decision_tree" and row["task"] == task
        assert any(c.startswith("val_") for c in row.index) and row["tree_depth"] >= 1 and row["tree_leaves"] >= 2
        assert row["tree_depth"] <= study.best_params["max_depth"]     # the tuned tree respects the depth limit
        assert f"tuning_decision_tree_{task}_trials_quick" in saved


def test_regression_cv_score_is_reported_as_a_positive_mae():
    _, study, saved = _run_quick("regression")
    row = saved["tuned_decision_tree_regression_quick"].iloc[0]
    assert row["cv_scoring"] == "mean_absolute_error" and row["cv_score"] > 0
    assert np.isclose(row["cv_score"], -study.best_value)              # raw Optuna value is the NEGATIVE mae


def test_tuning_is_deterministic_for_a_fixed_seed():
    for task in TASKS:
        a = _run_quick(task)[1].best_params
        b = _run_quick(task)[1].best_params
        assert a == b, task


def test_tuning_code_never_reads_the_test_split():
    code = inspect.getsource(tuning)
    assert not re.search(r"\.(test|_test)\b", code)                    # no `split.test` / `split._test` attribute access


def test_main_registers_the_decision_tree_tuner():
    import main
    assert "decision_tree" in inspect.getsource(main.cmd_tune)