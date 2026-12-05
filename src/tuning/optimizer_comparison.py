"""Optimiser comparison for the SVM models: GridSearchCV vs RandomizedSearchCV vs Optuna (TPE).

Question answered: does a smarter search find a better setting than a grid or a random search, for the SAME cost?

Fairness rules (all enforced in code, none left to the reader):
  * same data      : the same chronological SUBSAMPLE of TRAIN (config tuning.svm.subsample), the same expanding-window CV
                     folds, the same metric, the same seed.
  * same budget    : the number of settings tried is the size of the grid, so the three searches get EQUAL budgets by
                     construction (config tuning.svm.comparison.grid).
  * same space     : Random search and Optuna sample the SAME continuous log-scale ranges (comparison.ranges). The grid is the
                     practitioner's coarse list of values inside those ranges (a grid cannot be continuous).
  * same final step: each optimiser's best setting is refit and scored on the VALIDATION set the same way.
  * common start    : Optuna's first random start-up trials (a quarter of the budget, at least 3) are the SAME points as the first
                     trials of the random search (same seed, same parameter order). Differences afterwards therefore come
                     from the guidance of TPE alone, not from luck in the first draws.
  * declared rule  : the winner is chosen from CROSS-VALIDATION scores only. Settings within one standard deviation of the best
                     are a TIE and the cheapest search wins (see pick_recommended). The TEST set is never read here.

Outputs (outputs/tables): optimizer_comparison_<task>.csv, optimizer_comparison_<task>_trials.csv
          (outputs/figures): optimizer_convergence_<task>.png      (suffix _quick for --quick smoke tests)
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate

from src.common import save_fig, save_table
from src.data.splitting import cv_splitter
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists
from src.tuning.svm_tuning import MODEL, PREFIX, _score_on_validation, chronological_subsample

OPTIMISERS = ["GridSearchCV", "RandomizedSearchCV", "Optuna (TPE)"]


# ------------------------------------------------------------------------------------------ small pure helpers (tested)
def grid_budget(grid):
    """Number of settings a grid search tries = product of the list lengths. This is the budget of ALL three optimisers."""
    n = 1
    for values in grid.values():
        n *= len(values)
    return n


def at_range_edge(params, ranges, margin=0.1):
    """Parameters whose best value lies in the outer `margin` of their (log-scale) range: a sign the range is too narrow."""
    edge = []
    for name, value in params.items():
        lo, hi = ranges[name]
        position = (np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo))
        if position < margin or position > 1 - margin:
            edge.append(name)
    return edge


def pick_recommended(df):
    """Declared selection rule, applied to CROSS-VALIDATION scores only (higher is better).
    best  = highest mean CV score.  tie = within one standard deviation (of the best's folds) of the best.
    Among best + ties the CHEAPEST search (lowest search_time_s) is recommended. Returns (verdict Series, recommended index)."""
    top = df.best_cv_score.idxmax()
    threshold = df.best_cv_score[top] - df.best_cv_std[top]
    verdict = pd.Series("worse", index=df.index)
    verdict[df.best_cv_score >= threshold] = "tie"
    verdict[top] = "best"
    contenders = df[verdict != "worse"]
    return verdict, contenders.search_time_s.idxmin()


# ------------------------------------------------------------------------------------------------------ the three searches
def _trials_from_sklearn(search, prefix):
    r = search.cv_results_
    return [{"trial": i + 1, "params": {k[len(prefix):]: float(v) for k, v in p.items()},
             "cv_score": float(r["mean_test_score"][i]), "cv_std": float(r["std_test_score"][i])} for i, p in enumerate(r["params"])]


def run_grid(task, base, grid, scoring, cv, X, y):
    prefix = PREFIX[task]
    search = GridSearchCV(clone(base), {prefix + k: v for k, v in grid.items()}, scoring=scoring, cv=cv, n_jobs=1,
                          refit=False, error_score="raise")
    t0 = time.perf_counter()
    search.fit(X, y)
    return _trials_from_sklearn(search, prefix), time.perf_counter() - t0


def run_random(task, base, ranges, n_trials, scoring, cv, X, y, seed):
    prefix = PREFIX[task]
    search = RandomizedSearchCV(clone(base), {prefix + k: loguniform(lo, hi) for k, (lo, hi) in ranges.items()},
                                n_iter=n_trials, scoring=scoring, cv=cv, n_jobs=1, random_state=seed,
                                refit=False, error_score="raise")
    t0 = time.perf_counter()
    search.fit(X, y)
    return _trials_from_sklearn(search, prefix), time.perf_counter() - t0


def run_optuna(task, base, ranges, n_trials, scoring, cv, X, y, seed):
    try:
        import optuna
    except ImportError as e:                                                  # optuna is only needed for this comparison
        raise SystemExit("Optuna is not installed. Run:  pip install optuna") from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    prefix = PREFIX[task]

    def objective(trial):
        # alphabetical order = the order RandomizedSearchCV samples in, so the first random start-up trials coincide (see docstring)
        params = {k: trial.suggest_float(k, ranges[k][0], ranges[k][1], log=True) for k in sorted(ranges)}
        pipe = clone(base).set_params(**{prefix + k: v for k, v in params.items()})
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)["test_score"]
        trial.set_user_attr("cv_std", float(np.std(scores)))
        return float(np.mean(scores))

    # Optuna's default is 10 purely random start-up trials, which would make it a plain random search for most of a budget of
    # 12-18. A quarter of the budget (at least 3) is used for start-up instead, so the TPE guidance really operates.
    startup = max(3, n_trials // 4)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.perf_counter() - t0
    trials = [{"trial": t.number + 1, "params": {k: float(v) for k, v in t.params.items()}, "cv_score": float(t.value),
               "cv_std": t.user_attrs["cv_std"]} for t in study.trials]
    return trials, elapsed


# --------------------------------------------------------------------------------------------------------------- the driver
def compare_svm_optimisers(task, ctx, cfg, quick=False, full=False):
    seed = cfg["project"]["seed"]
    spec = cfg["tuning"]["svm"]
    comp = spec["comparison"]
    scoring = spec[task]["scoring"]
    ranges = {k: tuple(v) for k, v in comp["ranges"][task].items()}
    grid = {k: list(v) for k, v in comp["grid"][task].items()}
    n_sub = 3000 if quick else spec["subsample"]
    if quick:                                                                  # smoke test: 2 values per parameter
        grid = {k: v[:2] for k, v in grid.items()}
    n_trials = grid_budget(grid)
    suffix = "_quick" if quick else ""
    assert set(grid) == set(ranges), "grid and ranges must cover the same parameters"

    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr_full, ytr_full = sp.train[num + cat], sp.train[target]
    Xva, yva = sp.val[num + cat], sp.val[target]
    Xs, ys = chronological_subsample(Xtr_full, ytr_full, n_sub, seed)
    cv = cv_splitter(cfg)
    base = build_pipeline(task, MODEL[task], cfg)
    print(f"[compare svm optimisers / {task}] search rows={len(Xs)} budget={n_trials} settings per optimiser, "
          f"scoring={scoring}" + ("  (QUICK)" if quick else ""), flush=True)

    searches = {OPTIMISERS[0]: lambda: run_grid(task, base, grid, scoring, cv, Xs, ys),
                OPTIMISERS[1]: lambda: run_random(task, base, ranges, n_trials, scoring, cv, Xs, ys, seed),
                OPTIMISERS[2]: lambda: run_optuna(task, base, ranges, n_trials, scoring, cv, Xs, ys, seed)}
    rows, all_trials = [], []
    for name, run in searches.items():
        trials, search_time = run()
        best = max(trials, key=lambda t: t["cv_score"])
        # refit the best setting and score it on VALIDATION (subsample by default, the full training set with --full)
        Xfit, yfit = (Xtr_full, ytr_full) if full else (Xs, ys)
        final = clone(base).set_params(**{PREFIX[task] + k: v for k, v in best["params"].items()})
        t0 = time.perf_counter()
        final.fit(Xfit, yfit)
        refit_time = time.perf_counter() - t0
        row = {"optimiser": name, "n_trials": len(trials), "search_time_s": search_time, "best_cv_score": best["cv_score"],
               "best_cv_std": best["cv_std"], "best_params": json.dumps({k: round(v, 6) for k, v in best["params"].items()}),
               "params_at_range_edge": ",".join(at_range_edge(best["params"], ranges)) or "-",
               "refit_rows": len(Xfit), "refit_time_s": refit_time, **{f"val_{k}": v for k, v in _score_on_validation(task, final, Xva, yva).items()}}
        rows.append(row)
        all_trials += [{"optimiser": name, **t, "params": json.dumps({k: round(v, 6) for k, v in t["params"].items()})} for t in trials]
        print(f"  {name:20s} best CV {scoring} = {best['cv_score']:.4f} (+/- {best['cv_std']:.4f})  {search_time:6.0f}s  "
              f"params={row['best_params']}", flush=True)

    df = pd.DataFrame(rows)
    df["verdict"], recommended = pick_recommended(df)
    df["recommended"] = df.index == recommended
    save_table(df, cfg, f"optimizer_comparison_{task}{suffix}", index=False)
    save_table(pd.DataFrame(all_trials), cfg, f"optimizer_comparison_{task}_trials{suffix}", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in OPTIMISERS:
        scores = [t["cv_score"] for t in all_trials if t["optimiser"] == name]
        ax.plot(range(1, len(scores) + 1), np.maximum.accumulate(scores), "o-", label=name)
    ax.set_xlabel("trial (settings tried)"); ax.set_ylabel(f"best CV {scoring} so far (higher is better)")
    ax.set_title(f"SVM {task}: optimiser comparison at an equal budget of {n_trials} settings")
    ax.legend()
    save_fig(fig, cfg, f"optimizer_convergence_{task}{suffix}")

    show = ["optimiser", "n_trials", "search_time_s", "best_cv_score", "best_cv_std", "params_at_range_edge", "verdict", "recommended"]
    print(df[show].round(4).to_string(index=False), flush=True)
    print(df[["optimiser"] + [c for c in df.columns if c.startswith("val_")]].round(4).to_string(index=False), flush=True)
    return df
