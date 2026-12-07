"""Task C tuned K-Means: hyper-parameter search with Optuna (default) or grid search.

Selection uses INTERNAL criteria only (silhouette on a fixed sample as the objective; Davies-Bouldin and
Calinski-Harabasz are logged). IsCanceled is never used to fit or choose parameters; it appears post-hoc in the
cluster profile only, exactly like the baseline.

Optional config (all keys have defaults, so config.yaml need not change):
tasks:
  clustering:
    tuning:
      method: optuna          # "optuna" or "grid"
      n_trials: 40
      k_range: [2, 12]
      min_cluster_share: 0.02 # reject configs with a cluster smaller than 2% of rows
      stability_seeds: 5
"""
import itertools
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from src.common import artifacts_dir, save_fig, save_table
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

DEFAULTS = {"method": "optuna", "n_trials": 40, "k_range": [2, 12],
            "min_cluster_share": 0.02, "stability_seeds": 5}

# grid used when method == "grid"
GRID = {"n_clusters": [2, 3, 4, 5, 6, 8, 10, 12],
        "init": ["k-means++", "random"],
        "n_init": [10, 20],
        "algorithm": ["lloyd", "elkan"],
        "max_iter": [300, 600]}


def _evaluate(X, sil_idx, params, seed, min_share):
    """Fit one configuration and return its metrics, or None if it yields a degenerate clustering."""
    t0 = time.perf_counter()
    km = KMeans(random_state=seed, **params).fit(X)
    fit_time = time.perf_counter() - t0
    labels = km.labels_
    share = np.bincount(labels).min() / len(labels)
    if share < min_share or len(np.unique(labels[sil_idx])) < 2:
        return None
    return {"km": km, "labels": labels, "min_cluster_share": share, "fit_time_s": fit_time,
            "silhouette": silhouette_score(X[sil_idx], labels[sil_idx]),
            "davies_bouldin": davies_bouldin_score(X, labels),
            "calinski_harabasz": calinski_harabasz_score(X, labels),
            "inertia": km.inertia_}


def _row(params, res):
    return {**params, **{k: res[k] for k in ("silhouette", "davies_bouldin", "calinski_harabasz",
                                             "inertia", "min_cluster_share", "fit_time_s")}}


def _search_optuna(X, sil_idx, seed, t):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []

    def objective(trial):
        params = {"n_clusters": trial.suggest_int("n_clusters", *t["k_range"]),
                  "init": trial.suggest_categorical("init", ["k-means++", "random"]),
                  "n_init": trial.suggest_int("n_init", 3, 20),
                  "algorithm": trial.suggest_categorical("algorithm", ["lloyd", "elkan"]),
                  "max_iter": trial.suggest_int("max_iter", 100, 600, step=100),
                  "tol": trial.suggest_float("tol", 1e-6, 1e-2, log=True)}
        res = _evaluate(X, sil_idx, params, seed, t["min_cluster_share"])
        if res is None:
            raise optuna.TrialPruned()
        rows.append(_row(params, res))
        print(f"  [tuning] trial {trial.number}: k={params['n_clusters']} sil={res['silhouette']:.3f} "
              f"DB={res['davies_bouldin']:.3f}", flush=True)
        return res["silhouette"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=t["n_trials"])
    return pd.DataFrame(rows)


def _search_grid(X, sil_idx, seed, t):
    rows = []
    keys = list(GRID)
    for i, combo in enumerate(itertools.product(*GRID.values())):
        params = dict(zip(keys, combo))
        res = _evaluate(X, sil_idx, params, seed, t["min_cluster_share"])
        if res is None:
            continue
        rows.append(_row(params, res))
        print(f"  [tuning] grid {i}: k={params['n_clusters']} sil={res['silhouette']:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_kmeans_tuned(ctx, cfg):
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    t = {**DEFAULTS, **ccfg.get("tuning", {})}
    num, cat = feature_lists(cfg, "clustering")
    d = ctx.d
    pre = make_preprocessor(num, cat, cfg, scale=True, task="clustering")
    X = pre.fit_transform(d[num + cat])
    rng = np.random.RandomState(seed)
    sil_idx = rng.choice(len(X), size=min(ccfg["silhouette_sample"], len(X)), replace=False)
    print(f"  [tuning] matrix {X.shape}, method={t['method']}", flush=True)

    # --- search ---
    trials = (_search_optuna if t["method"] == "optuna" else _search_grid)(X, sil_idx, seed, t)
    trials = trials.sort_values("silhouette", ascending=False).reset_index(drop=True)
    save_table(trials, cfg, "kmeans_tuning_trials", index=False)

    # --- refit the best configuration ---
    param_cols = [c for c in ("n_clusters", "init", "n_init", "algorithm", "max_iter", "tol") if c in trials]
    best = trials.iloc[0][param_cols].to_dict()
    for c in ("n_clusters", "n_init", "max_iter"):
        if c in best:
            best[c] = int(best[c])
    res = _evaluate(X, sil_idx, best, seed, 0.0)
    km, labels = res["km"], res["labels"]

    # --- stability: agreement (ARI) of the best config across different seeds ---
    ref = labels
    aris = [adjusted_rand_score(ref, KMeans(random_state=seed + s, **best).fit(X).labels_)
            for s in range(1, t["stability_seeds"] + 1)]

    summary = pd.DataFrame([{"algorithm": "kmeans", "config": f"tuned ({t['method']})", **best,
                             "silhouette": res["silhouette"], "davies_bouldin": res["davies_bouldin"],
                             "calinski_harabasz": res["calinski_harabasz"],
                             "min_cluster_share": res["min_cluster_share"],
                             "stability_ari_mean": float(np.mean(aris)),
                             "stability_ari_min": float(np.min(aris)),
                             "n_rows": len(X), "n_matrix_columns": X.shape[1],
                             "fit_time_s": res["fit_time_s"]}])
    save_table(summary, cfg, "tuned_clustering_results", index=False)

    # --- plots: search landscape + PCA view ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sc = ax[0].scatter(trials.n_clusters, trials.silhouette, c=trials.davies_bouldin, cmap="viridis_r", s=25)
    ax[0].set_xlabel("number of clusters k"); ax[0].set_ylabel("silhouette")
    ax[0].set_title("Tuning trials (colour = Davies-Bouldin, lower is better)")
    fig.colorbar(sc, ax=ax[0])
    ax[1].plot(trials.silhouette.cummax().values, "o-")
    ax[1].set_xlabel("ranked trial"); ax[1].set_title("Best silhouette so far")
    save_fig(fig, cfg, "cluster_tuning_search")

    pca = PCA(n_components=2, random_state=seed).fit(X)
    Z = pca.transform(X[sil_idx])
    fig, ax = plt.subplots(figsize=(7, 6))
    s = ax.scatter(Z[:, 0], Z[:, 1], c=labels[sil_idx], cmap="tab10", s=5, alpha=.6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title(f"Tuned K-Means (k={best['n_clusters']}) in PCA space")
    ax.legend(*s.legend_elements(), title="cluster", loc="best", fontsize=7)
    save_fig(fig, cfg, "cluster_pca_tuned")

    # --- profile in ORIGINAL units; cancellation rate POST-HOC only ---
    prof = d.copy(); prof["cluster"] = labels
    g = prof.groupby("cluster")
    profile = pd.DataFrame({"size": g.size(), "share_%": (g.size() / len(prof) * 100).round(1)})
    for c in num:
        profile[f"mean_{c}"] = g[c].mean().round(2)
    for c in cat:
        profile[f"top_{c}"] = g[c].agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})")
    profile["posthoc_cancel_rate"] = g["IsCanceled"].mean().round(3)
    save_table(profile, cfg, "kmeans_tuned_cluster_profile")

    joblib.dump({"preprocessor": pre, "kmeans": km, "pca_2d": pca, "best_params": best},
                artifacts_dir(cfg) / "clustering_kmeans_tuned.joblib")
    return summary, trials, profile