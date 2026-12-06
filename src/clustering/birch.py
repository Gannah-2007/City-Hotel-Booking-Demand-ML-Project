from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from sklearn.metrics import ( silhouette_score,  davies_bouldin_score, calinski_harabasz_score,)
from src.common import ROOT
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

def prepare_clustering_data(ctx,cfg):
    num,cat=feature_lists(cfg,"clustering")
    preprocessor=make_preprocessor(num,cat,cfg,scale=True,task="clustering",)
    X=preprocessor.fit_transform(ctx.d[num+cat])
    return X,num,cat,preprocessor

def evaluate_clustering(X,labels,sample_indices):
    X_sample = X[sample_indices]
    labels_sample = labels[sample_indices]
    number_of_clusters = len(np.unique(labels_sample))

    if number_of_clusters < 2 or number_of_clusters >= len(labels_sample):
        return {"n_clusters": number_of_clusters,"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,}

    return { "n_clusters": number_of_clusters,"silhouette": silhouette_score(X_sample, labels_sample),"davies_bouldin": davies_bouldin_score(X_sample, labels_sample),
             "calinski_harabasz": calinski_harabasz_score(X_sample, labels_sample),}

def run_birch(ctx, cfg):
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]

    X, num, cat, preprocessor = prepare_clustering_data(ctx, cfg)

    rng = np.random.RandomState(seed)
    sample_size = min(ccfg["silhouette_sample"], len(X))
    sample_indices = rng.choice( len(X),size=sample_size,replace=False,)

    model = Birch(threshold=0.5,branching_factor=50,n_clusters=ccfg["baseline_k"],)

    labels = model.fit_predict(X)

    metrics = evaluate_clustering(X, labels, sample_indices)

    base = pd.DataFrame([{ "algorithm": "BIRCH","threshold": 0.5,"branching_factor": 50,"requested_clusters": ccfg["baseline_k"], **metrics, }])

    clustered_data = ctx.d.copy()
    clustered_data["Cluster"] = labels

    cluster_sizes = (clustered_data["Cluster"].value_counts().sort_index() .rename_axis("Cluster")
        .reset_index(name="NumberOfBookings"))

    profile_columns = [
        column for column in num + cat
        if column in clustered_data.columns
    ]
    profile = clustered_data.groupby("Cluster")[profile_columns].mean( numeric_only=True )
    categorical_profiles = []
    for column in cat:
        frequencies = (clustered_data.groupby("Cluster")[column].value_counts(normalize=True).mul(100)
                       .rename("Percentage").reset_index())

        frequencies["Feature"] = column
        categorical_profiles.append(frequencies)

    categorical_profile = pd.concat( categorical_profiles,ignore_index=True,)



    if "IsCanceled" in clustered_data.columns:
        cancellation_rate = (clustered_data.groupby("Cluster")["IsCanceled"].mean().rename("CancellationRate"))
        profile = profile.join(cancellation_rate)

    output_dir = ROOT / cfg["paths"]["outputs"]
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    artifacts_dir = ROOT / cfg["paths"]["artifacts"]

    for directory in (tables_dir, figures_dir, artifacts_dir):
        directory.mkdir(parents=True, exist_ok=True)

    base.to_csv(tables_dir / "birch_baseline_results.csv", index=False)
    cluster_sizes.to_csv( tables_dir / "birch_cluster_sizes.csv", index=False, )
    profile.to_csv(tables_dir / "birch_cluster_profile.csv")
    categorical_profile.to_csv(tables_dir / "birch_categorical_profile.csv",index=False, )

    plt.figure(figsize=(9, 5))
    plt.bar(
        cluster_sizes["Cluster"].astype(str),
        cluster_sizes["NumberOfBookings"],
    )
    plt.title("BIRCH Baseline - Number of Bookings per Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig(figures_dir / "birch_cluster_sizes.png", dpi=300)
    plt.close()

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "numeric_features": num,
            "categorical_features": cat,
        },
        artifacts_dir / "birch_baseline.joblib",
    )

    return base, cluster_sizes, profile
