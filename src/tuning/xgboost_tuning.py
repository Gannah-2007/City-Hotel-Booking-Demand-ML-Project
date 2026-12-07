import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.common import save_table
from src.data.splitting import cv_splitter
from src.evaluation.metrics import regression_metrics
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists


def tune_xgboost(ctx, cfg):
    # 1. Use the same features and data split as the XGBoost baseline.
    task = "regression"
    model = "xgboost_regressor"
    split = ctx.splits[task]

    numeric, categorical = feature_lists(cfg, task)
    features = numeric + categorical
    target = cfg["tasks"][task]["target"]

    # 2. Try four combinations of tree depth and number of trees.
    search = GridSearchCV(
        estimator=build_pipeline(task, model, cfg),
        param_grid={
            "model__max_depth": [3, 6],
            "model__n_estimators": [100, 300],
        },
        scoring="neg_mean_absolute_error",
        cv=cv_splitter(cfg),
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(split.train[features], split.train[target])

    # 3. Compare training and chronological CV errors for all four trials.
    results = search.cv_results_
    trials = pd.DataFrame({
        "max_depth": results["param_model__max_depth"],
        "n_estimators": results["param_model__n_estimators"],
        "mean_train_MAE": -results["mean_train_score"],
        "mean_cv_MAE": -results["mean_test_score"],
        "std_cv_MAE": results["std_test_score"],
        "rank": results["rank_test_score"],
    }).sort_values("rank")

    # 4. Evaluate the selected model on the separate validation set.
    predictions = search.predict(split.val[features])
    metrics = regression_metrics(split.val[target], predictions)

    best = pd.DataFrame([{
        "model": model,
        "max_depth": search.best_params_["model__max_depth"],
        "n_estimators": search.best_params_["model__n_estimators"],
        "mean_cv_MAE": -search.best_score_,
        **{f"val_{name}": value for name, value in metrics.items()},
    }])

    # 5. Save both tables for the report and print them in the terminal.
    save_table(trials, cfg, "xgboost_tuning_trials", index=False)
    save_table(best, cfg, "xgboost_tuned_results", index=False)
    print(trials.round(3).to_string(index=False))
    print(best.round(3).to_string(index=False))
    return best