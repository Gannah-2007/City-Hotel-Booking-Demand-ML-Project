"""One experimental protocol for every supervised model (fair comparison, Section 12 of the spec):
   same split, same CV folds, same metrics, preprocessing chosen only by model family (scaled vs unscaled)."""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.classification.models import CATALOG as CLS
from src.common import ROOT, artifacts_dir, save_table
from src.data.splitting import cv_splitter
from src.evaluation.metrics import classification_metrics, confusion, regression_metrics
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor
from src.regression.models import CATALOG as REG

CATALOGS = {"regression": REG, "classification": CLS}
CV_SCORING = {
    "regression": {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"},
    "classification": {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1",
                       "ROC_AUC": "roc_auc", "PR_AUC": "average_precision"},
}


def build_pipeline(task, name, cfg):
    factory, scale, _ = CATALOGS[task][name]
    num, cat = feature_lists(cfg, task)
    return Pipeline([("pre", make_preprocessor(num, cat, cfg, scale, task=task)), ("model", factory(cfg["project"]["seed"]))])


def _preprocessing_label(cfg, task, scaled):
    """Human-readable description of what the pipeline really does (target encoding only if configured for the task)."""
    base = "impute+winsor+log1p+scale+one-hot" if scaled else "impute+one-hot"
    te = cfg["tasks"][task].get("target_encode", [])
    return base + (f"+target-enc({','.join(te)})" if te else "")


def run_supervised(task, names, ctx, cfg, save_artifacts=True):
    """Fit each baseline on TRAIN, cross-validate inside train, evaluate on VALIDATION. Never touches test."""
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr, ytr = sp.train[num + cat], sp.train[target]
    Xva, yva = sp.val[num + cat], sp.val[target]
    cv = cv_splitter(cfg)
    names = list(CATALOGS[task]) if names == ["all"] else names
    rows, preds = [], {}
    for name in names:
        pipe = build_pipeline(task, name, cfg)
        t0 = time.perf_counter()
        res = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=CV_SCORING[task], n_jobs=1)
        cv_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_time = time.perf_counter() - t0
        if task == "regression":
            p = pipe.predict(Xva)
            m = regression_metrics(yva, p)
            cvm = {k: (-res[f"test_{k}"] if k in ("MAE", "RMSE") else res[f"test_{k}"]) for k in CV_SCORING[task]}
        else:
            p = pipe.predict_proba(Xva)[:, 1]
            m = classification_metrics(yva, p)
            cvm = {k: res[f"test_{k}"] for k in CV_SCORING[task]}
        row = {"task": task, "model": name, "config": "baseline (untuned)",
               "preprocessing": _preprocessing_label(cfg, task, CATALOGS[task][name][1]),
               "n_features_in": len(num + cat)}
        for k, v in cvm.items():
            row[f"cv_{k}_mean"], row[f"cv_{k}_std"] = float(np.mean(v)), float(np.std(v))
        row.update({f"val_{k}": v for k, v in m.items()})
        row["fit_time_s"], row["cv_time_s"] = fit_time, cv_time
        rows.append(row)
        preds[name] = p
        if task == "classification":
            cm = confusion(yva, p)
            save_table(pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]),
                       cfg, f"confusion_matrix_val_{name}")
        if save_artifacts:
            joblib.dump(pipe, artifacts_dir(cfg) / f"{task}_{name}_baseline.joblib")
        print(f"  [{task}] {name}: cv_time={cv_time:.0f}s fit={fit_time:.1f}s", flush=True)
    results = pd.DataFrame(rows)
    # a single-model run must UPDATE its row of the comparison table, never replace the whole table
    path = ROOT / cfg["paths"]["outputs"] / "tables" / f"baseline_{task}_results.csv"
    merged = results
    if path.exists():
        old = pd.read_csv(path)
        merged = pd.concat([old[~old.model.isin(results.model)], results], ignore_index=True)
    order = {n: i for i, n in enumerate(CATALOGS[task])}
    merged = merged.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)
    save_table(merged, cfg, f"baseline_{task}_results", index=False)
    return results, preds, yva
