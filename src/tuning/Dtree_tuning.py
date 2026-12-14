"""Decision-tree tuning with Optuna for both tasks. Folds come from cv_splitter inside TRAIN; the best setting is refitted
on TRAIN and scored once on VALIDATION. The test set is never touched."""
import joblib
import numpy as np
import optuna  # type: ignore[reportMissingImports]
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, get_scorer, precision_score, recall_score

from src.common import artifacts_dir, save_table
from src.data.splitting import cv_splitter
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _prepare_folds(base, Xtr, ytr, cfg):
    """Fit the preprocessing ONCE per CV fold (it does not depend on the tree's hyper-parameters) and cache the arrays.
    Same calls as Pipeline.fit/predict: fit_transform on the fold's train rows, transform on its validation rows.
    float32 is what scikit-learn trees convert to internally anyway, so the splits are unchanged."""
    pre_proto = base.named_steps["pre"]
    folds = []
    for tr, va in cv_splitter(cfg).split(Xtr):
        pre = clone(pre_proto)
        A = pre.fit_transform(Xtr.iloc[tr], ytr.iloc[tr]).astype(np.float32)
        B = pre.transform(Xtr.iloc[va]).astype(np.float32)
        folds.append((A, ytr.iloc[tr].to_numpy(), B, ytr.iloc[va].to_numpy()))
    return folds


def _choose_threshold(tree_proto, params, folds):
    """Cut-off that maximises accuracy on the out-of-fold CV predictions (TRAIN only; validation is never used to pick it)."""
    ys, ps = [], []
    for A, ya, B, yb in folds:
        t = clone(tree_proto).set_params(**params).fit(A, ya)
        ps.append(t.predict_proba(B)[:, 1])
        ys.append(yb)
    y, p = np.concatenate(ys), np.concatenate(ps)
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[int(np.argmax([accuracy_score(y, p >= g) for g in grid]))])


def _tune(task, ctx, cfg, quick):
    tcfg = cfg["tuning"]["tree"]
    scfg = tcfg[task]
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr, ytr = sp.train[num + cat], sp.train[target]
    Xva, yva = sp.val[num + cat], sp.val[target]

    n_trials = tcfg["n_trials"]
    if quick:                                        # smoke test: ~3,000 rows, 3 trials
        step = max(1, len(Xtr) // 3000)
        Xtr, ytr, n_trials = Xtr.iloc[::step], ytr.iloc[::step], 3

    base = build_pipeline(task, "decision_tree", cfg)
    tree_proto = base.named_steps["model"]
    scorer = get_scorer(scfg["scoring"])             # roc_auc (classification) / neg_mean_absolute_error (regression)
    folds = _prepare_folds(base, Xtr, ytr, cfg)

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", *scfg["max_depth"]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", *scfg["min_samples_leaf"], log=True),
            "min_samples_split": trial.suggest_int("min_samples_split", *scfg["min_samples_split"], log=True),
            "ccp_alpha": trial.suggest_float("ccp_alpha", *scfg["ccp_alpha"], log=True),
            "criterion": trial.suggest_categorical("criterion", scfg["criterion"]),
        }
        if "class_weight" in scfg:                   # classification only
            params["class_weight"] = trial.suggest_categorical("class_weight", scfg["class_weight"])

        if "max_features" in scfg:
            params["max_features"] = trial.suggest_categorical("max_features", scfg["max_features"])

        tree = clone(tree_proto).set_params(**params)
        scores = []
        for i, (A, ya, B, yb) in enumerate(folds):
            tree.fit(A, ya)
            scores.append(scorer(tree, B, yb))
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    sign = -1 if scfg["scoring"].startswith("neg_") else 1      # show MAE as a positive number

    def progress(study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            print(f"    trial {trial.number + 1}/{n_trials}: {sign * trial.value:.4f}  (best {sign * study.best_value:.4f})", flush=True)
        else:
            print(f"    trial {trial.number + 1}/{n_trials}: pruned", flush=True)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
       # pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
         pruner=optuna.pruners.NopPruner())
    study.optimize(objective, n_trials=n_trials, callbacks=[progress])

    best = clone(base).set_params(**{f"model__{k}": v for k, v in study.best_params.items()}).fit(Xtr, ytr)

    if task == "classification":
        pv = best.predict_proba(Xva)[:, 1]
        m = classification_metrics(yva, pv)
        thr = _choose_threshold(tree_proto, study.best_params, folds)
        yhat = pv >= thr
        m.update({"threshold": thr, "Accuracy_at_thr": accuracy_score(yva, yhat),
                  "Precision_at_thr": precision_score(yva, yhat), "Recall_at_thr": recall_score(yva, yhat),
                  "F1_at_thr": f1_score(yva, yhat)})
    else:
        m = regression_metrics(yva, best.predict(Xva))

    sfx = "_quick" if quick else ""
    tree = best.named_steps["model"]
    cv_score = -study.best_value if scfg["scoring"].startswith("neg_") else study.best_value   # report MAE as a positive number
    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    row = {"task": task, "model": "decision_tree", "config": "tuned (Optuna)", "best_params": str(study.best_params),
           "cv_scoring": scfg["scoring"].replace("neg_", ""), "cv_score": cv_score,
           "tree_depth": tree.get_depth(), "tree_leaves": tree.get_n_leaves(),
           "n_trials": len(study.trials), "n_pruned": n_pruned,
           **{f"val_{k}": v for k, v in m.items()}}
    save_table(pd.DataFrame([row]), cfg, f"tuned_decision_tree_{task}{sfx}", index=False)
    save_table(study.trials_dataframe(attrs=("number", "value", "state", "params")), cfg,
               f"tuning_decision_tree_{task}_trials{sfx}", index=False)
    if not quick:
        joblib.dump(best, artifacts_dir(cfg) / f"{task}_decision_tree_tuned.joblib")
    print(f"  [{task}] best={study.best_params}  cv {row['cv_scoring']}={cv_score:.4f}  "
          f"depth={row['tree_depth']} leaves={row['tree_leaves']}  pruned {n_pruned}/{len(study.trials)}")
    print("  validation:", {k: round(float(v), 4) for k, v in m.items()})
    return study


def tune_tree_classifier(ctx, cfg, quick=False):
    """DecisionTreeClassifier on IsCanceled (ROC-AUC)."""
    return _tune("classification", ctx, cfg, quick)


def tune_tree_regressor(ctx, cfg, quick=False):
    """DecisionTreeRegressor on ADR (MAE)."""
    return _tune("regression", ctx, cfg, quick)