import time

import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.clustering.gmm import build_gmm_baseline, prepare_clustering_data
from src.common import save_table


def tune_gmm(ctx, cfg):
    # Prepare the same bookings once for all 12 experiments.
    X, _ = prepare_clustering_data(ctx, cfg)
    seed = cfg["project"]["seed"]
    sample_size = min(cfg["tasks"]["clustering"]["silhouette_sample"], len(X))
    rows = []

    for n_components in [2, 3, 4, 5, 6, 8]:
        for covariance_type in ["diag", "tied"]:
            model = build_gmm_baseline(seed)
            model.set_params(
                n_components=n_components,
                covariance_type=covariance_type,
            )

            start = time.perf_counter()
            labels = model.fit_predict(X)
            fit_seconds = time.perf_counter() - start

            silhouette = silhouette_score(
                X,
                labels,
                sample_size=sample_size,
                random_state=seed,
            )
            db_score = davies_bouldin_score(X, labels)

            rows.append({
                "n_components": n_components,
                "covariance_type": covariance_type,
                "silhouette": silhouette,
                "davies_bouldin": db_score,
                "converged": model.converged_,
                "fit_seconds": fit_seconds,
            })

            print(
                f"k={n_components}, covariance={covariance_type}: "
                f"Silhouette={silhouette:.3f}, DB={db_score:.3f}",
                flush=True,
            )

    results = pd.DataFrame(rows)
    completed = results[results["converged"]]
    if completed.empty:
        raise RuntimeError("No GMM configuration converged.")

    best_index = completed["silhouette"].idxmax()
    results["selected"] = results.index == best_index
    save_table(results, cfg, "gmm_tuning_results", index=False)

    print("\nSelected configuration:")
    print(results.loc[[best_index]].round(3).to_string(index=False))