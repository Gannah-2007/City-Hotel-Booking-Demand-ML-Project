"""Hyper-parameter tuning and kernel experiment for the SVM models (classification: SVC, regression: SVR).

Protocol (identical for the baseline and the tuned model, spec Sections 11-12):
  1. SEARCH      RandomizedSearchCV with expanding-window CV (config split.cv_folds) on a chronological-order SUBSAMPLE of the
                 TRAINING rows (config tuning.svm.subsample). Reason: an SVM fit costs about n^2 (33k rows = 47 s per fit).
  2. RE-EVALUATE the best setting EXACTLY like the baseline: CV on the full training set, fit on the full training set,
                 scored on the VALIDATION set. The two rows are therefore directly comparable.
  3. The TEST set is never read here (the split object refuses access while split.test_locked is true).

Outputs (outputs/tables):  tuned_<task>_results.csv, tuning_svm_<task>_trials.csv, tuning_svm_<task>_best.json,
                           svm_kernel_comparison_<task>.csv      (suffix _quick for --quick smoke tests)
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, cross_validate

from src.classification.svm import PARAM_PREFIX as CLS_PREFIX
from src.common import ROOT, artifacts_dir, save_table
from src.data.splitting import cv_splitter
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.runner import CV_SCORING, build_pipeline
from src.features.builders import feature_lists
from src.regression.svm import PARAM_PREFIX as REG_PREFIX

MODEL = {"classification": "svm_rbf", "regression": "svr_rbf"}
PREFIX = {"classification": CLS_PREFIX, "regression": REG_PREFIX}
KERNELS = [("linear", {}), ("rbf", {}), ("poly (degree 2)", {"kernel": "poly", "degree": 2})]


def chronological_subsample(X, y, n, seed):
    """n random rows of the (date-sorted) frame, returned in date order so the expanding-window CV still makes sense."""
    if n is None or n >= len(X):
        return X, y
    rows = np.sort(np.random.RandomState(seed).choice(len(X), size=n, replace=False))
    return X.iloc[rows], y.iloc[rows]


def _score_on_validation(task, pipe, Xva, yva):
    if task == "regression":
        return regression_metrics(yva, pipe.predict(Xva))
    return classification_metrics(yva, pipe.predict_proba(Xva)[:, 1])


def evaluate(task, pipe, Xtr, ytr, Xva, yva, cv, label, extra=None):
    """One row of the comparison table: same columns as the baseline table written by the shared runner."""
    t0 = time.perf_counter()
    res = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=CV_SCORING[task], n_jobs=1)
    cv_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    row = {"task": task, "model": MODEL[task], "config": label, "n_train_rows": len(Xtr), "n_features_in": Xtr.shape[1]}
    for k in CV_SCORING[task]:
        v = -res[f"test_{k}"] if (task == "regression" and k in ("MAE", "RMSE")) else res[f"test_{k}"]
        row[f"cv_{k}_mean"], row[f"cv_{k}_std"] = float(np.mean(v)), float(np.std(v))
    row.update({f"val_{k}": v for k, v in _score_on_validation(task, pipe, Xva, yva).items()})
    row["fit_time_s"], row["cv_time_s"] = fit_time, cv_time
    row.update(extra or {})
    return row, pipe


def _merge_into_table(df, cfg, name):
    """A single-model run UPDATES its row of the table instead of replacing the whole table."""
    path = ROOT / cfg["paths"]["outputs"] / "tables" / f"{name}.csv"
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old.model.isin(df.model)], df], ignore_index=True)
    save_table(df, cfg, name, index=False)
    return df


def kernel_experiment(task, ctx, cfg, n_rows, suffix=""):
    """Kernel-based experiment (spec Sections 7-8): linear vs RBF vs polynomial kernel, default C, same subsample, validation scores."""
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr, ytr = chronological_subsample(sp.train[num + cat], sp.train[target], n_rows, cfg["project"]["seed"])
    Xva, yva = sp.val[num + cat], sp.val[target]
    rows = []
    for name, params in KERNELS:
        pipe = build_pipeline(task, MODEL[task], cfg)
        kernel = params.get("kernel", name)
        pipe.set_params(**{PREFIX[task] + "kernel": kernel, **{PREFIX[task] + k: v for k, v in params.items() if k != "kernel"}})
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_time = time.perf_counter() - t0
        rows.append({"kernel": name, "n_train_rows": len(Xtr), **_score_on_validation(task, pipe, Xva, yva), "fit_time_s": fit_time})
        print(f"  [kernel] {task}: {name:16s} fit {fit_time:5.1f}s", flush=True)
    df = pd.DataFrame(rows)
    save_table(df, cfg, f"svm_kernel_comparison_{task}{suffix}", index=False)
    return df


def tune_svm(task, ctx, cfg, quick=False):
    """Kernel experiment -> randomized search on a subsample -> re-evaluate the best setting like the baseline."""
    seed = cfg["project"]["seed"]
    spec = cfg["tuning"]["svm"]
    space, scoring = spec[task]["space"], spec[task]["scoring"]
    n_sub, n_iter = (3000, 3) if quick else (spec["subsample"], spec["n_iter"])
    suffix = "_quick" if quick else ""

    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr_full, ytr_full = sp.train[num + cat], sp.train[target]
    Xva, yva = sp.val[num + cat], sp.val[target]
    cv = cv_splitter(cfg)

    print(f"[tune svm / {task}] subsample={n_sub} n_iter={n_iter} scoring={scoring}" + ("  (QUICK smoke test)" if quick else ""), flush=True)
    kernel_experiment(task, ctx, cfg, n_sub, suffix)

    # ---- 1. search on the subsample -------------------------------------------------------------------------------
    Xs, ys = chronological_subsample(Xtr_full, ytr_full, n_sub, seed)
    search = RandomizedSearchCV(build_pipeline(task, MODEL[task], cfg),
                                param_distributions={PREFIX[task] + k: v for k, v in space.items()},
                                n_iter=n_iter, scoring=scoring, cv=cv, random_state=seed, n_jobs=1,
                                refit=False, error_score="raise")
    t0 = time.perf_counter()
    search.fit(Xs, ys)
    search_time = time.perf_counter() - t0
    best = {k[len(PREFIX[task]):]: v for k, v in search.best_params_.items()}
    trials = pd.DataFrame(search.cv_results_)
    trials = trials[["rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time", "params"]].sort_values("rank_test_score")
    trials["params"] = trials["params"].map(lambda d: {k[len(PREFIX[task]):]: v for k, v in d.items()})
    save_table(trials, cfg, f"tuning_svm_{task}_trials{suffix}", index=False)
    print(f"  best (subsample CV {scoring}) = {search.best_score_:.4f}  params = {best}  [{search_time:.0f}s]", flush=True)

    # ---- 2. re-evaluate exactly like the baseline -----------------------------------------------------------------
    Xtr, ytr = chronological_subsample(Xtr_full, ytr_full, n_sub, seed) if quick else (Xtr_full, ytr_full)
    tuned = build_pipeline(task, MODEL[task], cfg).set_params(**search.best_params_)
    row, tuned = evaluate(task, tuned, Xtr, ytr, Xva, yva, cv, f"tuned (RandomizedSearchCV n_iter={n_iter}, subsample={n_sub})",
                          {"best_params": json.dumps(best), "search_time_s": search_time})
    if task == "classification":
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(yva, tuned.predict(Xva))
        save_table(pd.DataFrame(cm, index=["true_stays", "true_cancels"], columns=["pred_stays", "pred_cancels"]),
                   cfg, f"confusion_matrix_val_svm_rbf_tuned{suffix}")
    table = _merge_into_table(pd.DataFrame([row]), cfg, f"tuned_{task}_results{suffix}")

    with open(ROOT / cfg["paths"]["outputs"] / "tables" / f"tuning_svm_{task}_best{suffix}.json", "w", encoding="utf-8") as f:
        json.dump({"model": MODEL[task], "optimisation_metric": scoring, "optimiser": "RandomizedSearchCV",
                   "cv": f"expanding window, {cfg['split']['cv_folds']} folds", "search_rows": len(Xs), "n_iter": n_iter,
                   "search_space": space, "best_params": best, "best_cv_score_on_search_rows": float(search.best_score_)},
                  f, indent=2)
    if not quick:
        joblib.dump(tuned, artifacts_dir(cfg) / f"{task}_{MODEL[task]}_tuned.joblib")
    show = [c for c in table.columns if c.startswith("val_")] + ["model", "fit_time_s"]
    print(table[show].round(3).to_string(index=False), flush=True)
    return row
