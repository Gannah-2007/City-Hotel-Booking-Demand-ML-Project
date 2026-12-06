from sklearn.mixture import GaussianMixture
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from src.common import save_fig, save_table

def build_gmm_baseline(seed):
    return GaussianMixture(
        n_components=2,
        covariance_type="diag",
        n_init=2,
        random_state=seed,
    )
def prepare_clustering_data(ctx, cfg):
    numeric, categorical = feature_lists(cfg, "clustering")
    bookings = ctx.d[numeric + categorical]

    preprocessor = make_preprocessor(
        numeric, categorical, cfg, scale=True, task="clustering"
    )
    X = preprocessor.fit_transform(bookings)

    return X, preprocessor
def run_gmm_baseline(ctx, cfg):
    X, preprocessor = prepare_clustering_data(ctx, cfg)
    model = build_gmm_baseline(cfg["project"]["seed"])
    labels = model.fit_predict(X)

    print("Number of bookings:", len(labels))
    for cluster_id in range(model.n_components):
        count = (labels == cluster_id).sum()
        print(f"Cluster {cluster_id}: {count} bookings")

    sample_size = min(cfg["tasks"]["clustering"]["silhouette_sample"], len(X))
    silhouette = silhouette_score(
        X,
        labels,
        sample_size=sample_size,
        random_state=cfg["project"]["seed"],
    )
    db_score = davies_bouldin_score(X, labels)

    print(f"Silhouette score: {silhouette:.3f}")
    print(f"Davies-Bouldin score: {db_score:.3f}")

        # Fit PCA on all prepared bookings, then plot a sample for readability.
    pca = PCA(n_components=2, random_state=cfg["project"]["seed"])
    pca.fit(X)

    rng = np.random.default_rng(cfg["project"]["seed"])
    sample = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    points = pca.transform(X[sample])

    fig, ax = plt.subplots()
    for cluster_id in range(model.n_components):
        mask = labels[sample] == cluster_id
        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            s=8,
            alpha=0.4,
            label=f"Cluster {cluster_id}",
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title("City Hotel bookings grouped by GMM")
    ax.legend()
    save_fig(fig, cfg, "gmm_clusters_pca")

    profile = ctx.d.assign(cluster=labels).groupby("cluster").agg(
        bookings=("LeadTime", "size"),
        mean_lead_time_days=("LeadTime", "mean"),
        mean_stay_nights=("TotalNights", "mean"),
        mean_ADR=("ADR", "mean"),
        most_common_segment=("MarketSegment", lambda values: values.mode().iloc[0]),
    )

    profile = profile.round(2)
    print(profile.to_string())
    save_table(profile, cfg, "gmm_cluster_profiles")
    