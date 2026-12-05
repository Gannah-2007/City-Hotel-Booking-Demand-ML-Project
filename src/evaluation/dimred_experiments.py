"""PCA and LDA experiments (spec Sections 9, 12, 16, 19). Run:  python main.py dimred [--task ...] [--include-svm] [--quick]

For each task, in this order:
  1. VARIANCE REPORT   PCA on the scaled training matrix: explained variance per component, components needed for 80/90/95/99%,
                       the features that load most on the first components.                        -> pca_*_<task>.csv
  2. CHOOSE k          cross-validated AND validation score of a probe model for each candidate k (training set, time-ordered
                       folds, the reducer re-fitted in every fold). Rule from config dimred.k_rule: one_sd | best | variance.
                                                                                                    -> pca_k_selection_<task>.csv/.json
  3. COMPARE           every model WITHOUT reduction ("original"), WITH PCA at the rule's k AND at the best-CV k, and (classification
                       only) WITH LDA(1),
                       under the same protocol as all other models: CV on the full training set, fit on the full training
                       set, scored on the VALIDATION set, with fit times.                            -> dimred_comparison_<task>.csv
  4. FIGURES           variance + k selection, PCA 2-D by class, LDA projection.

Leakage: every fitted reducer lives inside a Pipeline (see src/features/dimred.py). The TEST set is never read here.
"""
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import get_scorer, roc_auc_score
from sklearn.model_selection import cross_val_score

from src.common import artifacts_dir, ROOT, save_fig, save_table
from src.data.splitting import cv_splitter
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists
from src.features.dimred import build_dimred_pipeline, choose_k, make_reducer
from src.preprocessing.pipelines import make_preprocessor
from src.tuning.svm_tuning import chronological_subsample, evaluate

BLUE, RED, GREEN = "#4f81bd", "#c0504d", "#9bbb59"


def _data(task, ctx, cfg, n_rows=None):
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    target = cfg["tasks"][task]["target"]
    Xtr, ytr = chronological_subsample(sp.train[num + cat], sp.train[target], n_rows, cfg["project"]["seed"])
    return Xtr, ytr, sp.val[num + cat], sp.val[target]


def min_fold_width(task, cfg, Xtr, ytr):
    """Width of the preprocessed matrix in the NARROWEST cross-validation training fold. The first fold has the fewest rows, so
    fewer one-hot levels reach min_category_frequency and the matrix is narrower than on the full training set. PCA cannot keep
    more components than columns, so k must not exceed this width (otherwise that fold would fail)."""
    num, cat = feature_lists(cfg, task)
    widths = []
    for tr_idx, _ in cv_splitter(cfg).split(Xtr):
        pre = make_preprocessor(num, cat, cfg, True, task=task).fit(Xtr.iloc[tr_idx], ytr.iloc[tr_idx])
        widths.append(pre.transform(Xtr.iloc[tr_idx[:5]]).shape[1])
    return min(widths)


# ---------------------------------------------------------------------------------------------------- 1. variance report
def explained_variance_report(task, cfg, Xtr, ytr, suffix=""):
    seed = cfg["project"]["seed"]
    num, cat = feature_lists(cfg, task)
    pre = make_preprocessor(num, cat, cfg, True, task=task).fit(Xtr, ytr)
    Z = pre.transform(Xtr)
    pca = PCA(random_state=seed).fit(Z)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    n = min(60, len(evr))
    save_table(pd.DataFrame({"explained_variance_ratio": evr[:n], "cumulative": cum[:n]},
                            index=[f"PC{i + 1}" for i in range(n)]).round(4), cfg, f"pca_variance_{task}{suffix}")
    needed = {f"{int(level * 100)}%": int(np.searchsorted(cum, level) + 1) for level in cfg["dimred"]["variance_levels"]}
    needed["matrix_columns"] = Z.shape[1]
    save_table(pd.Series(needed, name="components_needed").to_frame(), cfg, f"pca_components_for_variance_{task}{suffix}")
    names = pre.get_feature_names_out()
    top = {f"PC{k + 1} ({evr[k]:.1%})": [f"{names[i]} ({pca.components_[k][i]:+.2f})" for i in np.argsort(-np.abs(pca.components_[k]))[:8]]
           for k in range(3)}
    save_table(pd.DataFrame(top), cfg, f"pca_top_loadings_{task}{suffix}", index=False)
    print(f"  [variance] {task}: {Z.shape[1]} columns; components for variance levels: {needed}", flush=True)
    return cum, Z.shape[1]


# ------------------------------------------------------------------------------------------------------------ 2. choose k
def select_k(task, ctx, cfg, Xtr, ytr, Xva, yva, cum, n_columns, suffix=""):
    """CV score (training set, reducer re-fitted in every fold) AND validation score (fit on the full training set) for every k."""
    spec = cfg["dimred"]
    probe, scoring = spec["k_scoring"][task]["model"], spec["k_scoring"][task]["scoring"]
    scorer, cv = get_scorer(scoring), cv_splitter(cfg)
    grid = [k for k in spec["k_grid"] if k <= n_columns]            # n_columns = width of the narrowest CV training fold
    rows = []
    for k in grid:
        pipe = build_dimred_pipeline(task, probe, "pca", k, cfg)
        s = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring=scoring, n_jobs=1)
        val = scorer(pipe.fit(Xtr, ytr), Xva, yva)
        rows.append({"n_components": k, "cv_score": s.mean(), "cv_std": s.std(), "val_score": val})
        print(f"  [k] {task}: k={k:3d}  CV {scoring} = {s.mean():.4f} (+/- {s.std():.4f})   validation = {val:.4f}", flush=True)
    ref_pipe = build_pipeline(task, probe, cfg)
    s = cross_val_score(ref_pipe, Xtr, ytr, cv=cv, scoring=scoring, n_jobs=1)
    reference = {"cv_score": s.mean(), "cv_std": s.std(), "val_score": scorer(ref_pipe.fit(Xtr, ytr), Xva, yva)}   # no reduction
    table = pd.DataFrame(rows)
    rule = spec.get("k_rule", "one_sd")
    chosen = choose_k(rule, table.n_components, table.cv_score, table.cv_std, cum=cum, level=spec.get("k_variance_level", 0.95))
    best_k = choose_k("best", table.n_components, table.cv_score, table.cv_std)
    override = spec["n_components"].get(task)
    final_k = int(override) if override else chosen
    if final_k > n_columns:
        raise ValueError(f"k={final_k} exceeds the {n_columns} columns of the narrowest CV training fold: choose a smaller k")
    save_table(table.round(5), cfg, f"pca_k_selection_{task}{suffix}", index=False)
    with open(ROOT / cfg["paths"]["outputs"] / "tables" / f"pca_k_selection_{task}{suffix}.json", "w", encoding="utf-8") as f:
        json.dump({"task": task, "probe_model": probe, "scoring": scoring, "folds": cfg["split"]["cv_folds"],
                   "rule": rule, "best_cv_k": best_k, "max_k_allowed_by_narrowest_fold": n_columns, "variance_level": spec.get("k_variance_level") if rule == "variance" else None,
                   "candidates": grid, "rule_choice": chosen, "config_override": override, "final_k": final_k,
                   "variance_explained_at_final_k": float(cum[final_k - 1]),
                   "reference_no_reduction": {k: round(float(v), 5) for k, v in reference.items()}}, f, indent=2)
    print(f"  [k] {task}: no reduction -> CV {reference['cv_score']:.4f}, validation {reference['val_score']:.4f}; rule '{rule}' picks k={chosen}"
          + (f"; config override -> k={final_k}" if override else "") + f" ({cum[final_k - 1]:.1%} of the variance)", flush=True)
    return final_k, best_k, table, reference


# ------------------------------------------------------------------------------------------------------------- 3. compare
def compare_variants(task, cfg, ks, Xtr, ytr, Xva, yva, include_svm, quick, suffix=""):
    spec = cfg["dimred"]
    models = list(spec["models"][task]) + (list(spec["models_extra"][task]) if include_svm else [])
    if quick:
        models = models[:1]
    variants = [("original", None)] + [("pca", k) for k in ks] + ([("lda", 1)] if task == "classification" else [])
    cv = cv_splitter(cfg)
    rows = []
    for model in models:
        for variant, n_comp in variants:
            pipe = build_pipeline(task, model, cfg) if variant == "original" else build_dimred_pipeline(task, model, variant, n_comp, cfg)
            label = "original features (standard preprocessing)" if variant == "original" else f"{variant.upper()}({n_comp}) on scaled features"
            row, pipe = evaluate(task, pipe, Xtr, ytr, Xva, yva, cv, label,
                                 {"model": model, "variant": variant, "n_components": n_comp or "-"})
            row["columns_into_model"] = pipe[:-1].transform(Xva.head(5)).shape[1]
            if variant == "pca":
                row["variance_explained"] = float(pipe.named_steps["dr"].explained_variance_ratio_.sum())
            rows.append(row)
            if variant != "original" and not quick:
                joblib.dump(pipe, artifacts_dir(cfg) / f"{task}_{model}_{variant}{n_comp if variant == 'pca' else ''}.joblib")      # reducer + model, ready for inference
            print(f"  [compare] {task}: {model:24s} {variant:8s} CV done, fit {row['fit_time_s']:6.1f}s", flush=True)
    df = pd.DataFrame(rows)
    headline = ["val_ROC_AUC", "val_PR_AUC"] if task == "classification" else ["val_MAE", "val_R2"]
    for h in headline:                                                          # effect of the reduction on each model
        base = df[df.variant == "original"].set_index("model")[h]
        df[f"delta_{h}"] = df[h] - df.model.map(base)
    base_t = df[df.variant == "original"].set_index("model")["fit_time_s"]
    df["fit_time_vs_original"] = df.fit_time_s / df.model.map(base_t)
    lead = ["task", "model", "variant", "n_components", "columns_into_model", "variance_explained"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    save_table(df.round(4), cfg, f"dimred_comparison_{task}{suffix}", index=False)
    return df


# ---------------------------------------------------------------------------------------------------------------- 4. figures
def figure_variance_and_k(task, cfg, cum, k_table, reference, chosen_k, suffix=""):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(range(1, len(cum) + 1), cum, color=GREEN)
    for level in cfg["dimred"]["variance_levels"]:
        kk = int(np.searchsorted(cum, level) + 1)
        ax[0].axhline(level, color="k", ls=":", lw=.8); ax[0].text(len(cum), level, f" {kk}", va="bottom", ha="right", fontsize=8)
    ax[0].axvline(chosen_k, color=RED, ls="--", label=f"chosen k = {chosen_k}"); ax[0].legend()
    ax[0].set_xlabel("principal components kept"); ax[0].set_ylabel("cumulative explained variance")
    ax[0].set_title("PCA on the scaled training matrix")
    ax[1].errorbar(k_table.n_components, k_table.cv_score, yerr=k_table.cv_std, fmt="o-", color=BLUE, capsize=3, label="PCA(k) + probe model")
    ax[1].plot(k_table.n_components, k_table.val_score, "s--", color=GREEN, label="validation (fit on full train)")
    ax[1].axhline(reference["cv_score"], color="k", ls="--", lw=1, label="no reduction (CV)")
    ax[1].axvline(chosen_k, color=RED, ls="--")
    ax[1].set_xlabel("n_components"); ax[1].set_ylabel(f"CV {cfg['dimred']['k_scoring'][task]['scoring']} (higher is better)")
    ax[1].set_title("Choosing k: time-ordered CV (bars = 1 SD) and validation"); ax[1].legend(fontsize=8)
    save_fig(fig, cfg, f"pca_variance_and_k_{task}{suffix}")


def figures_classification(cfg, Xtr, ytr, Xva, yva, suffix=""):
    """PCA 2-D coloured by class (the classes overlap: PCA ignores the labels) and the LDA axis (built to separate them)."""
    seed = cfg["project"]["seed"]
    num, cat = feature_lists(cfg, "classification")
    pre = make_preprocessor(num, cat, cfg, True, task="classification").fit(Xtr, ytr)
    Ztr = pre.transform(Xtr)
    idx = np.random.RandomState(seed).choice(len(Ztr), size=min(5000, len(Ztr)), replace=False)
    pca2 = make_reducer("pca", 2, seed).fit(Ztr)
    P = pca2.transform(Ztr[idx]); y = np.asarray(ytr)[idx]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for cls, col, name in ((0, BLUE, "stays"), (1, RED, "cancels")):
        ax.scatter(P[y == cls, 0], P[y == cls, 1], s=5, alpha=.35, color=col, label=name)
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.1%})"); ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.1%})")
    ax.set_title("PCA, first two components (training sample): classes overlap, PCA does not use labels"); ax.legend()
    save_fig(fig, cfg, f"pca_2d_by_class_classification{suffix}")

    lda = make_reducer("lda", 1, seed).fit(Ztr, ytr)
    z = lda.transform(pre.transform(Xva)).ravel()
    auc = roc_auc_score(yva, z)
    if auc < 0.5:                                                                # the sign of an LDA axis is arbitrary
        z, auc = -z, 1 - auc
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for cls, col, name in ((0, BLUE, "stays"), (1, RED, "cancels")):
        ax.hist(z[np.asarray(yva) == cls], bins=50, alpha=.55, density=True, color=col, label=name)
    ax.set_xlabel("LDA axis (the single component for a binary target)"); ax.set_ylabel("density")
    ax.set_title(f"LDA projection of the VALIDATION set (fitted on training only): AUC of the axis alone = {auc:.3f}"); ax.legend()
    save_fig(fig, cfg, f"lda_projection_classification{suffix}")
    save_table(pd.DataFrame([{"n_components": 1, "val_auc_of_lda_axis": auc,
                              "explained_variance_ratio": float(lda.explained_variance_ratio_[0])}]).round(4),
               cfg, f"lda_summary_classification{suffix}", index=False)
    print(f"  [lda] validation AUC of the single LDA axis = {auc:.3f}", flush=True)


# ------------------------------------------------------------------------------------------------------------------ driver
def run_dimred(task, ctx, cfg, quick=False, include_svm=False):
    suffix = "_quick" if quick else ""
    n_rows = 4000 if quick else None
    Xtr, ytr, Xva, yva = _data(task, ctx, cfg, n_rows)
    print(f"[dimred / {task}] train rows={len(Xtr)}" + ("  (QUICK smoke test)" if quick else ""), flush=True)
    if quick:
        cfg = {**cfg, "dimred": {**cfg["dimred"], "k_grid": cfg["dimred"]["k_grid"][:3]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                          # LDA warns about collinear one-hot columns
        cum, n_columns = explained_variance_report(task, cfg, Xtr, ytr, suffix)
        width = min_fold_width(task, cfg, Xtr, ytr)
        k, best_k, k_table, reference = select_k(task, ctx, cfg, Xtr, ytr, Xva, yva, cum, min(n_columns, width), suffix)
        figure_variance_and_k(task, cfg, cum, k_table, reference, k, suffix)
        df = compare_variants(task, cfg, sorted({k, best_k}), Xtr, ytr, Xva, yva, include_svm, quick, suffix)
        if task == "classification":
            figures_classification(cfg, Xtr, ytr, Xva, yva, suffix)
    show = [c for c in df.columns if c.startswith("val_") or c.startswith("delta_")]
    print(df[["model", "variant", "n_components", "columns_into_model", "fit_time_s"] + show].round(3).to_string(index=False), flush=True)
    return df
