"""Task C baseline: K-Means on booking-time attributes. No outcome is used to fit or choose parameters.

The clustering is fitted on all cleaned booking rows (it is unsupervised and uses no label), which the spec allows
('K-Means should use the full dataset'). If cluster ids were ever used as an input feature of a supervised model,
the clustering would have to be re-fitted on the training split only (see the leakage audit)."""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.common import artifacts_dir, save_fig, save_table
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor


def run_kmeans(ctx, cfg):
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    num, cat = feature_lists(cfg, "clustering")
    d = ctx.d
    pre = make_preprocessor(num, cat, cfg, scale=True, task="clustering")
    X = pre.fit_transform(d[num + cat])
    rng = np.random.RandomState(seed)
    sil_idx = rng.choice(len(X), size=min(ccfg["silhouette_sample"], len(X)), replace=False)
    print(f"  [clustering] matrix {X.shape} from {len(num)} numeric + {len(cat)} categorical source features", flush=True)

    # --- preliminary investigation of the number of clusters (internal criteria only) ---
    sweep = []
    for k in ccfg["k_sweep"]:
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sweep.append({"k": k, "inertia": km.inertia_,
                      "silhouette": silhouette_score(X[sil_idx], km.labels_[sil_idx]),
                      "davies_bouldin": davies_bouldin_score(X, km.labels_),
                      "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
                      "time_s": time.perf_counter() - t0})
        print(f"  [clustering] k={k}: silhouette={sweep[-1]['silhouette']:.3f} DB={sweep[-1]['davies_bouldin']:.3f}", flush=True)
    sweep = pd.DataFrame(sweep)
    save_table(sweep, cfg, "kmeans_k_sweep", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(sweep.k, sweep.inertia, "o-"); ax[0].set_title("Elbow: inertia")
    ax[1].plot(sweep.k, sweep.silhouette, "o-", color="#9bbb59"); ax[1].set_title("Silhouette (higher is better)")
    ax[2].plot(sweep.k, sweep.davies_bouldin, "o-", color="#c0504d"); ax[2].set_title("Davies-Bouldin (lower is better)")
    for a in ax: a.set_xlabel("number of clusters k")
    save_fig(fig, cfg, "cluster_k_selection")

    # --- baseline configuration: scikit-learn default k, not tuned ---
    k0 = ccfg["baseline_k"]
    t0 = time.perf_counter()
    km = KMeans(n_clusters=k0, n_init=10, random_state=seed).fit(X)
    fit_time = time.perf_counter() - t0
    labels = km.labels_
    base = pd.DataFrame([{"algorithm": "kmeans", "config": f"baseline (k={k0}, n_init=10)", "n_clusters": k0,
                          "silhouette": silhouette_score(X[sil_idx], labels[sil_idx]),
                          "davies_bouldin": davies_bouldin_score(X, labels),
                          "calinski_harabasz": calinski_harabasz_score(X, labels),
                          "n_rows": len(X), "n_matrix_columns": X.shape[1], "fit_time_s": fit_time}])
    save_table(base, cfg, "baseline_clustering_results", index=False)

    # --- 2-D PCA view (for visualisation only) ---
    pca = PCA(n_components=2, random_state=seed).fit(X)
    Z = pca.transform(X[sil_idx])
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels[sil_idx], cmap="tab10", s=5, alpha=.6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title(f"K-Means baseline (k={k0}) in PCA space (10k-row sample)")
    ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7)
    save_fig(fig, cfg, "cluster_pca_baseline")

    # --- interpretation: profile in ORIGINAL units. Cancellation rate is shown POST-HOC only (never used to fit). ---
    prof = d.copy(); prof["cluster"] = labels
    g = prof.groupby("cluster")
    profile = pd.DataFrame({"size": g.size(), "share_%": (g.size() / len(prof) * 100).round(1)})
    for c in num:
        profile[f"mean_{c}"] = g[c].mean().round(2)
    for c in cat:
        profile[f"top_{c}"] = g[c].agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})")
    profile["posthoc_cancel_rate"] = g["IsCanceled"].mean().round(3)
    save_table(profile, cfg, "kmeans_baseline_cluster_profile")

    joblib.dump({"preprocessor": pre, "kmeans": km, "pca_2d": pca}, artifacts_dir(cfg) / "clustering_kmeans_baseline.joblib")
    return base, sweep, profile
