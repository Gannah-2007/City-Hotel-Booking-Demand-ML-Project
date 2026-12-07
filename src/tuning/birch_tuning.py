from itertools import product
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from src.common import ROOT
from src.clustering.birch import (prepare_clustering_data,evaluate_clustering,)

def tune_birch(ctx, cfg):
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    X, num, cat, preprocessor = prepare_clustering_data(ctx, cfg)
    rng = np.random.RandomState(seed)

    sample_size = min(ccfg["silhouette_sample"], len(X),)

    sample_indices = rng.choice( len(X),size=sample_size,replace=False,)

    thresholds = [0.3, 0.5, 0.7, 1.0]
    branching_factors = [25, 50]
    cluster_counts = ccfg.get("k_sweep",[4, 6, 8, 10],)
    results = []

    best_model = None
    best_params = None
    best_score = -np.inf
    best_db_score = np.inf

    for threshold, branching_factor, n_clusters in product( thresholds,branching_factors, cluster_counts,):
        print(f"Testing threshold={threshold}, "
            f"branching_factor={branching_factor}, "
            f"n_clusters={n_clusters}"
        )

        model = Birch(threshold=threshold, branching_factor=branching_factor, n_clusters=n_clusters,)

        try:
            labels = model.fit_predict(X)
            metrics = evaluate_clustering(X,labels,sample_indices,)
            result = {
                "algorithm": "BIRCH",
                "threshold": threshold,
                "branching_factor": branching_factor,
                "requested_clusters": n_clusters,
                "actual_clusters": len(np.unique(labels)),
                "subclusters": len(model.subcluster_centers_),
                **metrics,
            }
            results.append(result)

            silhouette = metrics["silhouette"]
            db_score = metrics["davies_bouldin"]

            if not np.isnan(silhouette):
                if np.isnan(db_score):
                    db_score = np.inf

                if ( silhouette > best_score or (np.isclose(silhouette, best_score)and db_score < best_db_score)):
                    best_score = silhouette
                    best_db_score = db_score
                    best_model = model
                    best_params = { "threshold": threshold,"branching_factor": branching_factor,"n_clusters": n_clusters,}

        except ValueError as error:
            results.append({"algorithm": "BIRCH","threshold": threshold,"branching_factor": branching_factor,"requested_clusters": n_clusters,
                            "actual_clusters": np.nan,"subclusters": np.nan,"n_clusters": np.nan,"silhouette": np.nan,"davies_bouldin": np.nan,
                            "calinski_harabasz": np.nan,"error": str(error),})

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values( by="silhouette", ascending=False, na_position="last",).reset_index(drop=True)

    output_dir = ROOT / cfg["paths"]["outputs"]
    tables_dir = output_dir / "tables"
    artifacts_dir = ROOT / cfg["paths"]["artifacts"]

    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv( tables_dir / "birch_tuning_results.csv",index=False,)
    if best_model is None:
        raise RuntimeError("BIRCH tuning did not find a valid configuration.")

    joblib.dump(
        {"model": best_model,"preprocessor": preprocessor,"best_params": best_params,"numeric_features": num,
         "categorical_features": cat,},artifacts_dir / "birch_tuned_best.joblib",)
    print("\nBest BIRCH parameters:")
    print(best_params)

    print(f"Best Silhouette Score: {best_score:.4f}")
    print(f"Best Davies-Bouldin Index: {best_db_score:.4f}")

    return results_df, best_model
