"""Tuned K-Means: hyper-parameter search with Optuna or grid search (set in config.yaml).
The best configuration is the one with the best silhouette among those without a tiny cluster.
Only internal metrics are used (silhouette on a fixed sample; Davies-Bouldin and Calinski-Harabasz logged).
IsCanceled is never used to fit or choose parameters; it appears post-hoc in the cluster profile only.

All settings come from config.yaml -> tasks.clustering.tuning (method, n_trials, min_k, min_cluster_share,
split_big_cluster, stability_runs, fixed_params, grid) and tasks.clustering (k_sweep, silhouette_sample).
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

PARAM_KEYS = ("n_clusters", "init", "n_init", "algorithm", "max_iter", "tol")


def _evaluate(X, labels, sil_idx):
    """Silhouette, Davies-Bouldin, Calinski-Harabasz, all on the same fixed sample."""
    Xs, ls = X[sil_idx], labels[sil_idx]
    if len(np.unique(ls)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": silhouette_score(Xs, ls),
            "davies_bouldin": davies_bouldin_score(Xs, ls),
            "calinski_harabasz": calinski_harabasz_score(Xs, ls)}


def _fit_eval(X, sil_idx, params, seed):
    """Fit one configuration; return its row of parameters + metrics and the fitted model."""
    t0 = time.perf_counter()
    km = KMeans(random_state=seed, **params).fit(X)
    labels = km.labels_
    row = {**params, **_evaluate(X, labels, sil_idx), "inertia": km.inertia_,
           "min_cluster_share": np.bincount(labels).min() / len(labels),
           "fit_time_s": time.perf_counter() - t0}
    print(f"  [tuning] k={params['n_clusters']} sil={row['silhouette']:.3f} DB={row['davies_bouldin']:.3f} "
          f"smallest cluster={row['min_cluster_share']:.1%}", flush=True)
    return row, km


def _sweep(X, sil_idx, ks, seed, t):
    """Plain k sweep with the fixed settings (used inside the largest cluster)."""
    rows, models = [], {}
    for k in ks:
        row, models[k] = _fit_eval(X, sil_idx, {"n_clusters": k, **t["fixed_params"]}, seed)
        rows.append(row)
    return pd.DataFrame(rows), models


def _search_grid(X, sil_idx, ks, seed, t):
    """Try every combination of k and the settings in the config grid."""
    rows = []
    for k, *rest in itertools.product(ks, *t["grid"].values()):
        params = {"n_clusters": k, **dict(zip(t["grid"], rest)), "max_iter": t["fixed_params"]["max_iter"]}
        rows.append(_fit_eval(X, sil_idx, params, seed)[0])
    return pd.DataFrame(rows)


def _search_optuna(X, sil_idx, ks, seed, t):
    """Optuna (TPE) maximises silhouette; configurations with a tiny cluster score -1 so it learns to avoid them."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []

    def objective(trial):
        params = {"n_clusters": trial.suggest_int("n_clusters", min(ks), max(ks)),
                  "init": trial.suggest_categorical("init", ["k-means++", "random"]),
                  "n_init": trial.suggest_int("n_init", 5, 20),
                  "algorithm": trial.suggest_categorical("algorithm", ["lloyd", "elkan"]),
                  "max_iter": t["fixed_params"]["max_iter"]}
        row, _ = _fit_eval(X, sil_idx, params, seed)
        rows.append(row)
        sil = row["silhouette"]
        return sil if row["min_cluster_share"] >= t["min_cluster_share"] and not np.isnan(sil) else -1.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=t["n_trials"])
    return pd.DataFrame(rows)


def _stability(X, ref_labels, params, seed, runs):
    """Mean / min ARI between the final labels and refits on 80% subsamples (different seeds).
    ARI = 1 means identical grouping, ~0 means no better than random."""
    rng = np.random.RandomState(seed)
    scores = []
    for i in range(1, runs + 1):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        km = KMeans(random_state=seed + i, **params).fit(X[idx])
        scores.append(adjusted_rand_score(ref_labels, km.predict(X)))
    return float(np.mean(scores)), float(np.min(scores))


def _plots(X, sil_idx, labels, trials, k, seed, cfg):
    """Silhouette-vs-k, inertia-vs-k (one dot per tried configuration), and a 2D PCA view. Returns the fitted PCA."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(trials.n_clusters, trials.silhouette, s=25)
    ax[0].set_xlabel("number of clusters k"); ax[0].set_ylabel("silhouette")
    ax[0].set_title("Silhouette vs k (higher is better)")
    ax[1].scatter(trials.n_clusters, trials.inertia, s=25)
    ax[1].set_xlabel("number of clusters k"); ax[1].set_ylabel("inertia")
    ax[1].set_title("Elbow plot")
    save_fig(fig, cfg, "cluster_tuning_search")

    pca = PCA(n_components=2, random_state=seed).fit(X)
    Z = pca.transform(X[sil_idx])
    fig, ax = plt.subplots(figsize=(7, 6))
    s = ax.scatter(Z[:, 0], Z[:, 1], c=labels[sil_idx], cmap="tab10", s=5, alpha=.6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title(f"Tuned K-Means (k={k}) in PCA space")
    ax.legend(*s.legend_elements(), title="cluster", loc="best", fontsize=7)
    save_fig(fig, cfg, "cluster_pca_tuned")
    return pca


def _profile(d, labels, num, cat):
    """Cluster profile in ORIGINAL units; cancellation rate POST-HOC only."""
    prof = d.copy()
    prof["cluster"] = labels
    g = prof.groupby("cluster")
    profile = pd.DataFrame({"size": g.size(), "share_%": (g.size() / len(prof) * 100).round(1)})
    for c in num:
        profile[f"mean_{c}"] = g[c].mean().round(2)
    for c in cat:
        profile[f"top_{c}"] = g[c].agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})")
    profile["posthoc_cancel_rate"] = g["IsCanceled"].mean().round(3)
    return profile


def _sizes_and_categories(d, labels, cat, cfg):
    """Cluster sizes (table + bar chart) and the % split of each categorical feature per cluster."""
    sizes = pd.Series(labels).value_counts().sort_index().rename_axis("cluster").reset_index(name="NumberOfBookings")
    sizes["share_%"] = (sizes.NumberOfBookings / len(labels) * 100).round(1)
    save_table(sizes, cfg, "kmeans_tuned_cluster_sizes", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(sizes.cluster.astype(str), sizes.NumberOfBookings)
    ax.set_xlabel("cluster"); ax.set_ylabel("number of bookings")
    ax.set_title("Tuned K-Means: bookings per cluster")
    save_fig(fig, cfg, "kmeans_tuned_cluster_sizes")

    tmp = d[cat].copy()
    tmp["cluster"] = labels
    parts = []
    for c in cat:
        f = tmp.groupby("cluster")[c].value_counts(normalize=True).mul(100).round(1).rename("Percentage").reset_index()
        f = f.rename(columns={c: "Category"})
        f.insert(0, "Feature", c)
        parts.append(f)
    save_table(pd.concat(parts, ignore_index=True), cfg, "kmeans_tuned_categorical_profile", index=False)


def _split_largest(X, d, labels, num, cat, ccfg, cfg, seed):
    """If one cluster holds most of the data, run the same k sweep inside it (extra output only)."""
    t = ccfg["tuning"]
    big = np.bincount(labels).argmax()
    rows = np.where(labels == big)[0]
    Xb, db = X[rows], d.iloc[rows]
    idx = np.random.RandomState(seed).choice(len(Xb), size=min(ccfg["silhouette_sample"], len(Xb)), replace=False)
    print(f"  [tuning] cluster {big} holds {len(rows) / len(X):.0%} of the rows, sweeping k inside it", flush=True)
    trials, models = _sweep(Xb, idx, ccfg["k_sweep"], seed, t)
    save_table(trials, cfg, "kmeans_tuned_subcluster_trials", index=False)
    ok = trials[trials.min_cluster_share >= t["min_cluster_share"]]
    if ok.empty:
        print("  [tuning] no k inside the big cluster passed min_cluster_share; no sub-segments saved", flush=True)
        return
    k = int(ok.loc[ok.silhouette.idxmax(), "n_clusters"])
    save_table(_profile(db, models[k].labels_, num, cat), cfg, "kmeans_tuned_subcluster_profile")


def run_kmeans_tuned(ctx, cfg):
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    t = ccfg["tuning"]
    num, cat = feature_lists(cfg, "clustering")
    d = ctx.d
    pre = make_preprocessor(num, cat, cfg, scale=True, task="clustering")
    X = pre.fit_transform(d[num + cat])
    sil_idx = np.random.RandomState(seed).choice(len(X), size=min(ccfg["silhouette_sample"], len(X)), replace=False)
    print(f"  [tuning] matrix {X.shape}, method={t['method']}", flush=True)

    # 1) search, 2) keep the best silhouette among configurations without a tiny cluster
    ks = [k for k in ccfg["k_sweep"] if k >= t["min_k"]]
    search = _search_optuna if t["method"] == "optuna" else _search_grid
    trials = search(X, sil_idx, ks, seed, t)
    trials = trials.sort_values("silhouette", ascending=False).reset_index(drop=True)
    save_table(trials, cfg, "kmeans_tuning_trials", index=False)
    ok = trials[trials.min_cluster_share >= t["min_cluster_share"]]
    if ok.empty:
        raise RuntimeError("Every configuration has a cluster smaller than min_cluster_share; check the clustering features.")
    best = ok.iloc[0]
    params = {c: best[c] for c in PARAM_KEYS if c in best.index}
    for c in ("n_clusters", "n_init", "max_iter"):
        if c in params:
            params[c] = int(params[c])
    k = params["n_clusters"]
    km = KMeans(random_state=seed, **params).fit(X)
    labels = km.labels_

    # 3) stability, summary, plots, profile
    ari_mean, ari_min = _stability(X, labels, params, seed, t["stability_runs"])
    summary = pd.DataFrame([{"algorithm": "kmeans", "config": f"tuned ({t['method']})", **best.to_dict(), "n_clusters": k,
                             "stability_ari_mean": ari_mean, "stability_ari_min": ari_min,
                             "n_rows": len(X), "n_matrix_columns": X.shape[1]}])
    save_table(summary, cfg, "tuned_clustering_results", index=False)
    pca = _plots(X, sil_idx, labels, trials, k, seed, cfg)
    profile = _profile(d, labels, num, cat)
    save_table(profile, cfg, "kmeans_tuned_cluster_profile")
    _sizes_and_categories(d, labels, cat, cfg)
    if np.bincount(labels).max() / len(labels) > t["split_big_cluster"]:
        _split_largest(X, d, labels, num, cat, ccfg, cfg, seed)

    joblib.dump({"preprocessor": pre, "kmeans": km, "pca_2d": pca, "best_params": params},
                artifacts_dir(cfg) / "clustering_kmeans_tuned.joblib")
    return summary, trials, profile
