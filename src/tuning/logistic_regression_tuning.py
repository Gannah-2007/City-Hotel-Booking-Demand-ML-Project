import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.common import artifacts_dir, save_table
from src.data.splitting import cv_splitter
from src.evaluation.metrics import classification_metrics, confusion
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists


PARAM_GRID = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__class_weight": [None, "balanced"],
}


def tune_logistic_regression(task, ctx, cfg, quick=False):
    if task != "classification":
        raise ValueError("Logistic Regression is registered for classification only.")
    if quick:
        raise ValueError("Run this tuner without --quick to use all training rows.")

    # 1. Use the same features and data split as the baseline.
    split = ctx.splits[task]
    numeric, categorical = feature_lists(cfg, task)
    features = numeric + categorical
    target = cfg["tasks"][task]["target"]

    X_train = split.train[features]
    y_train = split.train[target]
    X_val = split.val[features]
    y_val = split.val[target]

    # 2. Try the eight settings using chronological folds inside training.
    pipeline = build_pipeline(task, "logistic_regression", cfg)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring="roc_auc",
        cv=cv_splitter(cfg),
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    # 3. Evaluate the selected model on the separate validation period.
    best_model = search.best_estimator_
    probabilities = best_model.predict_proba(X_val)[:, 1]
    scores = classification_metrics(y_val, probabilities)

    # 4. Save the trials, the validation result, and the fitted pipeline.
    trials = pd.DataFrame(search.cv_results_)
    save_table(trials, cfg, "logistic_regression_tuning_trials", index=False)

    summary = {
        "model": "logistic_regression",
        "best_C": search.best_params_["model__C"],
        "best_class_weight": str(search.best_params_["model__class_weight"]),
        "cv_ROC_AUC": search.best_score_,
        **{f"val_{name}": value for name, value in scores.items()},
    }
    result = pd.DataFrame([summary])
    save_table(result, cfg, "logistic_regression_tuned_results", index=False)

    matrix = pd.DataFrame(
        confusion(y_val, probabilities),
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"],
    )
    save_table(matrix, cfg, "confusion_matrix_val_logistic_regression_tuned")
    joblib.dump(best_model, artifacts_dir(cfg) / "classification_logistic_regression_tuned.joblib")

    print(result.round(3).to_string(index=False))