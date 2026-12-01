"""Does a VALIDATION score say anything about the TEST months? (season-robustness check, Milestone 1)

Validation covers Jan-Apr 2017 and the (locked) test set covers May-Aug 2017, so the two periods have different seasons.
This module cannot remove that gap; it measures how much it matters, using validation data only:

  1. per-month validation scores  -> is performance stable across calendar months, or does it drift with the season?
  2. season-robust baselines      -> does the model beat a naive predictor in EVERY month?
        regression      : "same calendar month in training" mean ADR (seasonal-naive). Skill = 1 - MAE_model / MAE_baseline
        classification  : (a) "same calendar month in training" cancellation rate (Brier skill = 1 - Brier_model / Brier_baseline)
                          (b) LeadTime used alone as a score (AUC): the single strongest simple feature
  A model whose skill stays positive in every month is far more likely to survive the change of season than one that
  only wins on average. Baselines are built from TRAINING rows only; the test set is never read.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, r2_score, recall_score, roc_auc_score

from src.common import save_fig, save_table
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists

import matplotlib.pyplot as plt

MODELS = {"classification": ["logistic_regression", "hist_gradient_boosting"],
          "regression": ["linear_regression", "hist_gradient_boosting"]}


def month_baseline(train, val, target):
    """Per validation row: the mean of `target` over TRAINING rows with the same calendar month. Uses no validation label.
    A calendar month absent from training falls back to the overall training mean."""
    by_month = train.groupby(train.ArrivalDate.dt.month)[target].mean()
    return val.ArrivalDate.dt.month.map(by_month).fillna(train[target].mean()).to_numpy()


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def seasonal_validation(ctx, cfg, task):
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    cols = num + cat
    val = sp.val.copy()
    val["_month"] = val.ArrivalDate.dt.to_period("M").astype(str)
    base = month_baseline(sp.train, val, target)
    preds = {}
    for name in MODELS[task]:
        pipe = build_pipeline(task, name, cfg)
        pipe.fit(sp.train[cols], sp.train[target])
        preds[name] = pipe.predict(val[cols]) if task == "regression" else pipe.predict_proba(val[cols])[:, 1]

    rows = []
    groups = [("ALL validation", np.ones(len(val), bool))] + [(m, (val._month == m).to_numpy()) for m in sorted(val._month.unique())]
    for label, mask in groups:
        y = val.loc[mask, target].to_numpy()
        for name, p in preds.items():
            p = p[mask]
            if task == "regression":
                mae_b = mean_absolute_error(y, base[mask])
                rows.append({"period": label, "model": name, "bookings": int(mask.sum()), "mean_ADR": y.mean(),
                             "MAE": mean_absolute_error(y, p), "RMSE": _rmse(y, p), "R2": r2_score(y, p),
                             "baseline_MAE (same month in train)": mae_b,
                             "MAE_skill_vs_baseline": 1 - mean_absolute_error(y, p) / mae_b})
            else:
                brier_b = brier_score_loss(y, base[mask])
                rows.append({"period": label, "model": name, "bookings": int(mask.sum()), "cancel_rate": y.mean(),
                             "AUC": roc_auc_score(y, p), "AUC_LeadTime_only": roc_auc_score(y, val.loc[mask, "LeadTime"]),
                             "Recall@0.5": recall_score(y, p >= 0.5), "Brier": brier_score_loss(y, p),
                             "baseline_Brier (month rate in train)": brier_b,
                             "Brier_skill_vs_baseline": 1 - brier_score_loss(y, p) / brier_b})
    df = pd.DataFrame(rows).round(3)
    save_table(df, cfg, f"validation_by_month_{task}", index=False)
    return df


def run_seasonal(ctx, cfg):
    out = {t: seasonal_validation(ctx, cfg, t) for t in ("classification", "regression")}
    mo = lambda df: df[df.period != "ALL validation"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    c, r = mo(out["classification"]), mo(out["regression"])
    for name, g in c.groupby("model"):
        ax[0].plot(g.period, g.AUC, "o-", label=f"{name}")
    ax[0].plot(c.period.unique(), c.drop_duplicates("period").AUC_LeadTime_only, "k--", label="LeadTime alone (baseline)")
    ax[0].set_title("Classification: AUC per validation month"); ax[0].set_ylim(0.5, 0.95); ax[0].legend(fontsize=8)
    for name, g in r.groupby("model"):
        ax[1].plot(g.period, g.MAE_skill_vs_baseline, "o-", label=name)
    ax[1].axhline(0, color="k", ls="--", lw=1, label="baseline: same month in train")
    ax[1].set_title("Regression: MAE skill vs seasonal baseline (above 0 = model wins)"); ax[1].legend(fontsize=8)
    for a in ax: a.tick_params(axis="x", rotation=25)
    fig.suptitle("Is performance stable across validation months? (validation only; test months never read)")
    save_fig(fig, cfg, "fig19_validation_by_month")
    return out
