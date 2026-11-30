"""Preprocessing / feature-engineering ablation study (spec Section 6: derive features and encode only when justified).

Every candidate change is compared against the ORIGINAL Milestone-1 feature set under ONE protocol: expanding-window
cross-validation inside TRAIN plus the VALIDATION set. The locked test set is never touched. Two model families are used
so that a change must not help one family while silently hurting the other:
  tree   = HistGradientBoosting (unscaled preprocessing)      linear = Logistic / Ridge regression (scaled preprocessing)
The chosen defaults in config.yaml are the result of this table; re-run it with `python main.py ablate`."""
import copy
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from src.common import save_table
from src.data.splitting import cv_splitter
from src.preprocessing.pipelines import make_preprocessor

# The original Milestone-1 lists (before this ablation). Kept here so the study stays reproducible after defaults change.
_BASE_NUM = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
             "PreviousCancellationsAdj", "PreviousBookingsNotCanceled", "DaysInWaitingList", "TotalNights", "TotalGuests",
             "HasCompany"]
BASE = {
    "classification": (_BASE_NUM + ["ADR"], ["Meal", "Country", "MarketSegment", "DistributionChannel", "ReservedRoomType",
                                             "DepositType", "CustomerType", "Agent", "ArrivalMonth", "ArrivalDOW"]),
    "regression": (_BASE_NUM + ["ArrivalWeekOfYear"], ["Meal", "Country", "MarketSegment", "DistributionChannel",
                                                       "ReservedRoomType", "DepositType", "CustomerType", "Agent",
                                                       "ArrivalMonth", "ArrivalDOW"]),
}
_CYC_M, _CYC_W = ["MonthSin", "MonthCos"], ["WeekSin", "WeekCos"]


def candidates(task):
    """(label, numeric, categorical, target-encoded columns)."""
    n0, c0 = BASE[task]
    no_month = [c for c in c0 if c != "ArrivalMonth"]
    out = [("A  original set (one-hot Country/Agent, ArrivalMonth categorical)", n0, c0, []),
           ("B  + target-encode Country and Agent", n0, c0, ["Country", "Agent"]),
           ("C  + target-encode Agent only", n0, c0, ["Agent"]),
           ("D  + target-encode Country only", n0, c0, ["Country"]),
           ("E  ArrivalMonth categorical -> MonthSin/MonthCos", n0 + _CYC_M, no_month, []),
           ("F  + HasAgent, WeekendNightRatio", n0 + ["HasAgent", "WeekendNightRatio"], c0, []),
           ("G  + WeekSin/WeekCos (cyclical ISO week)", n0 + _CYC_W, c0, [])]
    if task == "regression":
        n_noweek = [c for c in n0 if c != "ArrivalWeekOfYear"]
        out += [("H  drop ArrivalWeekOfYear (redundant with month, poor linear numeric)", n_noweek, c0, []),
                ("I  H + target-encode Agent only", n_noweek, c0, ["Agent"]),
                ("J  H + target-encode Country and Agent", n_noweek, c0, ["Country", "Agent"]),
                ("K  H + ArrivalDateYear (booking-time price-level trend; validation is a year no training row has seen)",
                 n_noweek + ["ArrivalDateYear"], c0, [])]
    else:
        out += [("H  everything new (E+F+G), one-hot Country/Agent", n0 + _CYC_M + _CYC_W + ["HasAgent", "WeekendNightRatio"],
                 no_month, [])]
    return out


def _models(task, seed):
    if task == "classification":
        return {"tree": (HistGradientBoostingClassifier(early_stopping=False, random_state=seed), False),
                "linear": (LogisticRegression(max_iter=2000, random_state=seed), True)}
    return {"tree": (HistGradientBoostingRegressor(early_stopping=False, random_state=seed), False),
            "linear": (Ridge(alpha=1.0), True)}


def run_ablation(ctx, cfg, tasks=("classification", "regression")):
    seed = cfg["project"]["seed"]
    results = {}
    for task in tasks:
        sp, tgt = ctx.splits[task], cfg["tasks"][task]["target"]
        score = "roc_auc" if task == "classification" else "r2"
        rows = []
        for label, num, cat, te in candidates(task):
            row = {"variant": label, "n_numeric": len(num), "n_categorical": len(cat), "target_encoded": ",".join(te) or "-"}
            for fam, (model, scale) in _models(task, seed).items():
                t0 = time.perf_counter()
                pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, scale, task=task, te_cols=te)), ("m", model)])
                cols = num + cat
                cv = cross_val_score(pipe, sp.train[cols], sp.train[tgt], cv=cv_splitter(cfg), scoring=score)
                pipe.fit(sp.train[cols], sp.train[tgt])
                if task == "classification":
                    v = roc_auc_score(sp.val[tgt], pipe.predict_proba(sp.val[cols])[:, 1])
                    row.update({f"{fam}_cv_AUC": cv.mean(), f"{fam}_cv_std": cv.std(), f"{fam}_val_AUC": v})
                else:
                    p = pipe.predict(sp.val[cols])
                    row.update({f"{fam}_cv_R2": cv.mean(), f"{fam}_cv_std": cv.std(), f"{fam}_val_R2": r2_score(sp.val[tgt], p),
                                f"{fam}_val_MAE": mean_absolute_error(sp.val[tgt], p)})
            rows.append(row)
            print(f"  [ablate] {task}: {label[:60]}", flush=True)
        df = pd.DataFrame(rows).round(4)
        save_table(df, cfg, f"preprocessing_ablation_{task}", index=False)
        results[task] = df
    return results
